"""Block recursive Green's-function (RGF) forward solver in PyTorch.

Problem (one energy, normalised FV basis)::

    A = z_dev I - H - Sigma_L - Sigma_R,   H block tridiagonal,
    H_{i,i} = K_i + diag(u_i),   H_{i,i+1} = B_i = diag(b_i)  (diagonal for orthogonal FV)

Left-connected recursion (block Gaussian elimination from the left)::

    S_0 = D_0,                      g_0 = S_0^{-1}
    S_i = D_i - B_{i-1}^H g_{i-1} B_{i-1},  g_i = S_i^{-1}      (1 <= i <= Nx-2)
    R   = D_{n-1} - B_{n-2}^H g_{n-2} B_{n-2},  q = R^{-1} = G_{n-1,n-1}
    X   = G_{0,n-1} = g_0 B_0 g_1 ... g_{n-2} B_{n-2} q

with ``D_i = A_{i,i}``. Diagonal ``B`` turns every ``B^H g B`` into an O(M^2)
elementwise scaling ``conj(b)[:,None] * g * b[None,:]``. The block ``g_i`` is
itself the dense Schur-complement inverse needed by the recursion. It is computed
by an LU-based ``torch.linalg.solve(S_i, I)``; the global ``N x N`` inverse is
never formed.

Memory (per energy, complex128 M x M blocks):

* transmission only: O(1) blocks live (``g``, running product ``P``, ``S``);
* ``return_diagonal=True``: stores all ``g_i`` (Nx blocks) and runs the standard
  backward sweep ``G_ii = g_i + g_i B_i G_{i+1,i+1} B_i^H g_i``;
* autograd: PyTorch stores whatever the graph needs (roughly O(Nx) blocks).

All operations are batched over energies (leading dimension ``NE``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch

from .discretization import FVDiscretization
from .leads import contact_self_energy

__all__ = ["TorchFVModel", "RGFResult", "rgf_core", "transmission_from_x"]


def _scale_bhgb(g: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``B^H g B`` for ``B = diag(b)``, batched over leading dims of ``g``."""
    return b.conj()[:, None] * g * b[None, :]


def transmission_from_x(x: torch.Tensor, gamma_l: torch.Tensor, gamma_r: torch.Tensor) -> torch.Tensor:
    """Batched ``Re Tr[Gamma_L X Gamma_R X^H]``."""
    return torch.real(torch.einsum("eab,ebc,ecd,ead->e", gamma_l, x, gamma_r, x.conj()))


@dataclass
class RGFResult:
    energies: np.ndarray
    transmission: torch.Tensor
    x: torch.Tensor | None = None
    diagonal_blocks: torch.Tensor | None = None
    info: dict = field(default_factory=dict)


def rgf_core(
    d_block: Callable[[int], torch.Tensor],
    b: torch.Tensor,
    nx: int,
    *,
    return_diagonal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """Generic left-connected RGF.

    Parameters
    ----------
    d_block: ``i -> D_i`` with shape ``(NE, M, M)``. Contact self-energies must already
        be included in ``D_0`` and ``D_{nx-1}``.
    b: ``(nx-1, M)`` complex diagonals of ``B_i = A``-convention ``H_{i,i+1}``.
    nx: number of slices (>= 1).

    Returns ``(X, diag_blocks or None, n_solves)`` with ``X = G_{0,nx-1}`` and
    ``diag_blocks`` of shape ``(NE, nx, M, M)``.
    """
    if nx < 1:
        raise ValueError("nx must be >= 1")
    if b.shape[0] != nx - 1:
        raise ValueError("b must have nx-1 rows")
    d0 = d_block(0)
    eye = torch.eye(d0.shape[-1], dtype=d0.dtype, device=d0.device).expand_as(d0)
    n_solves = 0
    if nx == 1:
        q = torch.linalg.solve(d0, eye)
        return q, (q.unsqueeze(1) if return_diagonal else None), 1

    gs: list[torch.Tensor] = []
    g = torch.linalg.solve(d0, eye)
    n_solves += 1
    p = g
    if return_diagonal:
        gs.append(g)
    for i in range(1, nx - 1):
        s = d_block(i) - _scale_bhgb(g, b[i - 1])
        g = torch.linalg.solve(s, eye)
        n_solves += 1
        p = (p * b[i - 1]) @ g  # P_i = P_{i-1} B_{i-1} g_i
        if return_diagonal:
            gs.append(g)
    r = d_block(nx - 1) - _scale_bhgb(g, b[nx - 2])
    q = torch.linalg.solve(r, eye)
    n_solves += 1
    x = (p * b[nx - 2]) @ q

    diag = None
    if return_diagonal:
        blocks = [q]
        gnext = q
        for i in range(nx - 2, -1, -1):
            gi = gs[i]
            bi = b[i]
            # G_ii = g_i + g_i B_i G_{i+1,i+1} B_i^H g_i
            gnext = gi + (gi * bi) @ (gnext * bi.conj()) @ gi
            blocks.append(gnext)
        diag = torch.stack(blocks[::-1], dim=1)
    return x, diag, n_solves


class TorchFVModel:
    """Torch view of an open-boundary :class:`FVDiscretization` for RGF transport.

    Parameters
    ----------
    disc: assembled discretisation with ``boundary_x='open'``.
    eta_lead: broadening used only in lead surface GFs (> 0).
    eta_device: imaginary part of the device ``zI`` (>= 0, default 0; a finite value biases T, see dense.py).
    """

    def __init__(
        self,
        disc: FVDiscretization,
        *,
        eta_lead: float = 1e-8,
        eta_device: float = 0.0,
        dtype: torch.dtype = torch.complex128,
        device: str | torch.device = "cpu",
    ) -> None:
        if disc.left is None or disc.right is None:
            raise ValueError("TorchFVModel requires open x boundaries with leads")
        if not eta_lead > 0:
            raise ValueError("eta_lead must be > 0")
        if eta_device < 0:
            raise ValueError("eta_device must be >= 0")
        if dtype != torch.complex128:
            raise ValueError("complex128 is the verified baseline; other dtypes are not yet supported")
        self.disc = disc
        self.mesh = disc.mesh
        self.eta_lead = float(eta_lead)
        self.eta_device = float(eta_device)
        self.dtype = dtype
        self.device = torch.device(device)
        self.kinetic = torch.as_tensor(np.stack(disc.kinetic_blocks), dtype=dtype, device=self.device)
        self.b = torch.as_tensor(disc.coupling, dtype=dtype, device=self.device)
        self._lead_cache: dict[tuple[float, float], tuple[np.ndarray, ...]] = {}
        self.lead_info: dict[float, dict] = {}

    # ----------------------------------------------------------------- leads
    def lead_terms(self, energies: Sequence[float]):
        """Return ``(Sigma_L, Sigma_R, Gamma_L, Gamma_R)`` stacked over energies.

        Fixed (potential-independent), cached on ``(energy, eta_lead)``.
        """
        sl, sr, gl, gr = [], [], [], []
        for e in energies:
            key = (float(e), self.eta_lead)
            if key not in self._lead_cache:
                left = contact_self_energy(self.disc.left, float(e), self.eta_lead)
                right = contact_self_energy(self.disc.right, float(e), self.eta_lead)
                self._lead_cache[key] = (left.sigma, right.sigma, left.gamma, right.gamma)
                self.lead_info[float(e)] = {"left": left.info, "right": right.info}
            a, b, c, d = self._lead_cache[key]
            sl.append(a)
            sr.append(b)
            gl.append(c)
            gr.append(d)

        def t(xs):
            return torch.as_tensor(np.stack(xs), dtype=self.dtype, device=self.device)

        return t(sl), t(sr), t(gl), t(gr)

    # -------------------------------------------------------------- potential
    def potential_slices(self, potential) -> torch.Tensor:
        """(Nx,Ny,Nz) potential -> (Nx, M) with ``r = j + Ny*k``; keeps autograd."""
        u = torch.as_tensor(potential, dtype=torch.float64, device=self.device)
        if u.ndim == 0:
            u = u.expand(self.mesh.shape)
        if tuple(u.shape) != self.mesh.shape:
            raise ValueError(f"potential shape {tuple(u.shape)} != mesh shape {self.mesh.shape}")
        if not torch.isfinite(u).all():
            raise ValueError("potential must be finite")
        return u.transpose(1, 2).reshape(self.mesh.nx, self.mesh.m)

    def gradient_to_mesh(self, grad_slices: torch.Tensor) -> torch.Tensor:
        """Inverse of :meth:`potential_slices` for (Nx, M) arrays."""
        return grad_slices.reshape(self.mesh.nx, self.mesh.nz, self.mesh.ny).transpose(1, 2)

    # ----------------------------------------------------------------- solver
    def transmission(
        self,
        potential,
        energies: Sequence[float],
        *,
        return_x: bool = False,
        return_diagonal: bool = False,
    ) -> RGFResult:
        """Batched RGF transmission ``T(E)``; differentiable w.r.t. ``potential``."""
        energies = np.atleast_1d(np.asarray(energies, dtype=np.float64))
        u = self.potential_slices(potential).to(self.dtype)
        sig_l, sig_r, gam_l, gam_r = self.lead_terms(energies)
        z = torch.as_tensor(energies + 1j * self.eta_device, dtype=self.dtype, device=self.device)
        m, nx = self.mesh.m, self.mesh.nx
        eye = torch.eye(m, dtype=self.dtype, device=self.device)

        def d_block(i: int) -> torch.Tensor:
            d = z[:, None, None] * eye - self.kinetic[i] - torch.diag(u[i])
            if i == 0:
                d = d - sig_l
            if i == nx - 1:
                d = d - sig_r
            return d

        x, diag, n_solves = rgf_core(d_block, self.b, nx, return_diagonal=return_diagonal)
        t = transmission_from_x(x, gam_l, gam_r)
        return RGFResult(
            energies,
            t,
            x if return_x else None,
            diag,
            {"n_solves_per_energy": n_solves, "n_energies": int(energies.size)},
        )

    def ldos(self, potential, energies: Sequence[float]) -> torch.Tensor:
        """Local density of states per volume, ``-Im G_pp / (pi V_p)`` (1/(eV nm^3)),
        shape ``(NE, Nx, Ny, Nz)``."""
        res = self.transmission(potential, energies, return_diagonal=True)
        g = torch.diagonal(res.diagonal_blocks, dim1=-2, dim2=-1)  # (NE, Nx, M)
        vol = torch.as_tensor(
            self.mesh.volumes().transpose(0, 2, 1).reshape(self.mesh.nx, self.mesh.m),
            dtype=torch.float64,
            device=self.device,
        )
        dens = -torch.imag(g) / (np.pi * vol)
        return dens.reshape(len(res.energies), self.mesh.nx, self.mesh.nz, self.mesh.ny).transpose(2, 3)
