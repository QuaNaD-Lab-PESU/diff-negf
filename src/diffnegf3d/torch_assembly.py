"""Differentiable (PyTorch) finite-volume assembly.

Maps physical parameters to the normalised slice operators used by RGF::

    theta = (dx, dy, dz, mx, my, mz, U, lead_L, lead_R)
        -> Hd_i (Nx, M, M) real symmetric,  b (Nx-1, M) real,
           per lead: h0 (M, M), t (scalar, hop = -t I), delta (M,), w (M,)

with exactly the formulas of :mod:`diffnegf3d.discretization` /
:mod:`diffnegf3d.leads` (regression-tested against them). Every map is a local,
O(N) composition of elementwise operations, so ordinary autograd differentiates
it exactly. The expensive transport part is handled by custom adjoints in
:mod:`diffnegf3d.adjoint`.

Restriction: differentiable leads require a uniform lead x-mass (scalar ``mx``),
so that ``hop = -t I`` and the exact mode-space surface GF applies. The
transverse lead masses and potential may vary over the cross-section.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import torch

from .discretization import FVDiscretization

__all__ = ["LeadParams", "FVParams", "AssembledFV", "LeadTorch", "assemble", "to_discretization", "pattern_to_dense"]

_F64 = torch.float64


def _t(x, requires_grad: bool = False) -> torch.Tensor:
    out = torch.tensor(np.array(x, dtype=np.float64), dtype=_F64)
    return out.requires_grad_(requires_grad)


def _flat_slices(f: torch.Tensor) -> torch.Tensor:
    """(..., Ny, Nz) -> (..., M) with r = j + Ny*k."""
    return f.transpose(-1, -2).reshape(*f.shape[:-2], -1)


@dataclass
class LeadParams:
    """Differentiable lead parameters (torch float64 tensors).

    ``dx`` is a scalar; ``mx`` is a scalar (uniform lead x-mass; exact mode-space lead at ``E + i eta``)
    or ``(Ny, Nz)`` (transverse-varying, e.g. core-clad; exact retarded-limit lead ``E + i0+``);
    ``my``, ``mz`` and ``potential`` are ``(Ny, Nz)``.
    """

    dx: torch.Tensor
    mx: torch.Tensor
    my: torch.Tensor
    mz: torch.Tensor
    potential: torch.Tensor


@dataclass
class FVParams:
    """All differentiable parameters of an open-boundary FV device."""

    dx: torch.Tensor
    dy: torch.Tensor
    dz: torch.Tensor
    mx: torch.Tensor
    my: torch.Tensor
    mz: torch.Tensor
    potential: torch.Tensor
    left: LeadParams
    right: LeadParams
    boundary_y: str = "dirichlet"
    boundary_z: str = "dirichlet"
    hbar2_over_2m0: float = 0.0380998212

    @classmethod
    def from_discretization(cls, disc: FVDiscretization, potential=0.0, requires_grad: bool = True) -> FVParams:
        """Copy a NumPy :class:`FVDiscretization` into differentiable leaf tensors."""
        mesh, mass = disc.mesh, disc.mass
        if mesh.boundary_x != "open":
            raise ValueError("differentiable transport needs open x boundaries")
        u = np.broadcast_to(np.asarray(potential, dtype=np.float64), mesh.shape)

        def lead(spec):
            res = spec.resolve(mesh.ny, mesh.nz)
            uniform = np.allclose(res["mx"], res["mx"].flat[0], rtol=0, atol=0)
            return LeadParams(
                _t(spec.dx, requires_grad),
                _t(res["mx"].flat[0] if uniform else res["mx"], requires_grad),
                _t(res["my"], requires_grad),
                _t(res["mz"], requires_grad),
                _t(res["potential"], requires_grad),
            )

        return cls(
            _t(mesh.dx, requires_grad),
            _t(mesh.dy, requires_grad),
            _t(mesh.dz, requires_grad),
            _t(mass.mx, requires_grad),
            _t(mass.my, requires_grad),
            _t(mass.mz, requires_grad),
            _t(u, requires_grad),
            lead(disc.left_lead),
            lead(disc.right_lead),
            mesh.boundary_y,
            mesh.boundary_z,
            mass.hbar2_over_2m0,
        )

    def leaves(self) -> dict[str, torch.Tensor]:
        """Flat name -> tensor map (``left.mx`` etc.) of all parameter tensors."""
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, torch.Tensor):
                out[f.name] = v
            elif isinstance(v, LeadParams):
                for g in fields(v):
                    out[f"{f.name}.{g.name}"] = getattr(v, g.name)
        return out

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.mx.shape)


@dataclass
class LeadTorch:
    h0: torch.Tensor
    t: torch.Tensor
    delta: torch.Tensor
    w: torch.Tensor


@dataclass
class AssembledFV:
    """Assembled operators. ``hd`` is the dense ``(Nx, M, M)`` form (``None`` for sparse
    assembly); ``diag (Nx, M)``, ``off (Nx, F)`` and ``p_idx``/``q_idx`` give the same slice
    blocks in pattern form."""

    hd: torch.Tensor | None
    b: torch.Tensor  # (Nx-1, M) real
    left: LeadTorch
    right: LeadTorch
    volumes: torch.Tensor  # (Nx, Ny, Nz)
    diag: torch.Tensor | None = None
    off: torch.Tensor | None = None
    p_idx: torch.Tensor | None = None
    q_idx: torch.Tensor | None = None


def _face(area, dp, gp, dq, gq):
    return area / (dp / gp + dq / gq)


def _transverse(lx, dy, dz, gy, gz, by, bz):
    """Batched transverse face terms of slabs with x-thickness ``lx`` (B,).

    Returns ``(diag_sum (B,Ny,Nz), [(tau (B,..), p_idx, q_idx), ...])`` (unnormalised).
    """
    nb, ny, nz = gy.shape
    diag = torch.zeros((nb, ny, nz), dtype=_F64)
    pairs = []
    lx3 = lx[:, None, None]
    if ny > 1:
        tau = _face(
            lx3 * dz[None, None, :], dy[None, :-1, None] / 2, gy[:, :-1, :], dy[None, 1:, None] / 2, gy[:, 1:, :]
        )
        diag = diag + torch.nn.functional.pad(tau, (0, 0, 0, 1)) + torch.nn.functional.pad(tau, (0, 0, 1, 0))
        jj, kk = np.meshgrid(np.arange(ny - 1), np.arange(nz), indexing="ij")
        p = jj + ny * kk
        pairs.append((tau, p, p + 1))
    if nz > 1:
        tau = _face(
            lx3 * dy[None, :, None], dz[None, None, :-1] / 2, gz[:, :, :-1], dz[None, None, 1:] / 2, gz[:, :, 1:]
        )
        diag = diag + torch.nn.functional.pad(tau, (0, 1)) + torch.nn.functional.pad(tau, (1, 0))
        jj, kk = np.meshgrid(np.arange(ny), np.arange(nz - 1), indexing="ij")
        p = jj + ny * kk
        pairs.append((tau, p, p + ny))
    if by == "dirichlet":
        lo = gy[:, 0, :] * lx[:, None] * dz[None, :] / (dy[0] / 2)
        hi = gy[:, -1, :] * lx[:, None] * dz[None, :] / (dy[-1] / 2)
        diag = diag + torch.nn.functional.pad(lo[:, None, :], (0, 0, 0, ny - 1))
        diag = diag + torch.nn.functional.pad(hi[:, None, :], (0, 0, ny - 1, 0))
    if bz == "dirichlet":
        lo = gz[:, :, 0] * lx[:, None] * dy[None, :] / (dz[0] / 2)
        hi = gz[:, :, -1] * lx[:, None] * dy[None, :] / (dz[-1] / 2)
        diag = diag + torch.nn.functional.pad(lo[:, :, None], (0, nz - 1))
        diag = diag + torch.nn.functional.pad(hi[:, :, None], (nz - 1, 0))
    return diag, pairs


def _slab_sparse(lx, dy, dz, gy, gz, by, bz, diag_extra, vol):
    """Normalised transverse operator of slabs in *pattern* form.

    Returns ``(diag (B, M), off (B, F), p_idx (F,), q_idx (F,))`` with
    ``H[p_f, q_f] = H[q_f, p_f] = off[:, f]`` (``-tau/sqrt(Vp Vq)``) and
    ``H[r, r] = diag[:, r]`` (``(sum of face coefficients + extra)/V``). The pattern is
    identical for every slab of a mesh.
    """
    nb = gy.shape[0]
    diag, pairs = _transverse(lx, dy, dz, gy, gz, by, bz)
    vflat = _flat_slices(vol)
    dvals = _flat_slices(diag + diag_extra) / vflat
    offs, ps, qs = [], [], []
    for tau, p, q in pairs:
        # tau is indexed (B, j, k), consistent with the (j, k) grids p, q
        pf = torch.as_tensor(p.reshape(-1))
        qf = torch.as_tensor(q.reshape(-1))
        offs.append(-tau.reshape(nb, -1) / torch.sqrt(vflat[:, pf] * vflat[:, qf]))
        ps.append(pf)
        qs.append(qf)
    if offs:
        return dvals, torch.cat(offs, dim=1), torch.cat(ps), torch.cat(qs)
    empty = torch.zeros(0, dtype=torch.long)
    return dvals, torch.zeros((nb, 0), dtype=_F64), empty, empty


def pattern_to_dense(diag: torch.Tensor, off: torch.Tensor, p_idx: torch.Tensor, q_idx: torch.Tensor) -> torch.Tensor:
    """(..., M) diagonal + (..., F) symmetric off-diagonal pattern -> dense (..., M, M)."""
    m = diag.shape[-1]
    lead_shape = diag.shape[:-1]
    flat = torch.zeros((*lead_shape, m * m), dtype=diag.dtype)
    if off.shape[-1]:
        flat = flat.index_add(-1, p_idx * m + q_idx, off)
        flat = flat.index_add(-1, q_idx * m + p_idx, off)
    return torch.diag_embed(diag) + flat.reshape(*lead_shape, m, m)


def _slab_matrices(lx, dy, dz, gy, gz, by, bz, diag_extra, vol):
    """Dense normalised transverse matrices (B, M, M)."""
    return pattern_to_dense(*_slab_sparse(lx, dy, dz, gy, gz, by, bz, diag_extra, vol))


def assemble(p: FVParams, sparse: bool = False) -> AssembledFV:
    """Differentiable assembly; formulas identical to :class:`FVDiscretization`.

    ``sparse=True`` returns only the pattern form (no dense ``(Nx, M, M)`` tensor),
    which keeps the autograd graph of the assembly O(N) in memory.
    """
    h = p.hbar2_over_2m0
    nx, ny, nz = p.shape
    dx, dy, dz = p.dx, p.dy, p.dz
    gx, gy, gz = h / p.mx, h / p.my, h / p.mz
    vol = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
    area_x = dy[:, None] * dz[None, :]  # (Ny, Nz)

    # interior x faces
    tau_x = _face(area_x[None], dx[:-1, None, None] / 2, gx[:-1], dx[1:, None, None] / 2, gx[1:])  # (Nx-1,Ny,Nz)
    xdiag = torch.zeros((nx, ny, nz), dtype=_F64)
    if nx > 1:
        xdiag = (
            xdiag
            + torch.nn.functional.pad(tau_x, (0, 0, 0, 0, 0, 1))
            + torch.nn.functional.pad(tau_x, (0, 0, 0, 0, 1, 0))
        )
    # contact faces
    gxl, gxr = h / p.left.mx, h / p.right.mx
    tau_cl = _face(area_x, dx[0] / 2, gx[0], p.left.dx / 2, gxl)
    tau_cr = _face(area_x, dx[-1] / 2, gx[-1], p.right.dx / 2, gxr)
    xdiag = xdiag + torch.nn.functional.pad(tau_cl[None], (0, 0, 0, 0, 0, nx - 1))
    xdiag = xdiag + torch.nn.functional.pad(tau_cr[None], (0, 0, 0, 0, nx - 1, 0))

    dvals, off, p_idx, q_idx = _slab_sparse(dx, dy, dz, gy, gz, p.boundary_y, p.boundary_z, xdiag, vol)
    dvals = dvals + _flat_slices(p.potential)
    hd = None if sparse else pattern_to_dense(dvals, off, p_idx, q_idx)
    vflat = _flat_slices(vol)
    b = _flat_slices(-tau_x) / torch.sqrt(vflat[:-1] * vflat[1:]) if nx > 1 else torch.zeros((0, ny * nz), dtype=_F64)

    def lead(lp: LeadParams, tau_c: torch.Tensor, v_term: torch.Tensor) -> LeadTorch:
        gxl = h / lp.mx
        vl = lp.dx * area_x  # (Ny,Nz)
        tau_ll = area_x * gxl / lp.dx  # gxl scalar or (Ny, Nz)
        h0 = _slab_matrices(
            lp.dx.reshape(1),
            dy,
            dz,
            (h / lp.my)[None],
            (h / lp.mz)[None],
            p.boundary_y,
            p.boundary_z,
            (2.0 * tau_ll)[None],
            vl[None],
        )[0]
        h0 = h0 + torch.diag(_flat_slices(lp.potential))
        t = gxl / lp.dx**2 if lp.mx.ndim == 0 else _flat_slices(gxl / lp.dx**2)
        delta = _flat_slices((tau_c - tau_ll) / vl)
        w = _flat_slices(-tau_c / torch.sqrt(v_term * vl))
        return LeadTorch(h0, t, delta, w)

    return AssembledFV(
        hd, b, lead(p.left, tau_cl, vol[0]), lead(p.right, tau_cr, vol[-1]), vol, dvals, off, p_idx, q_idx
    )


def to_discretization(p: FVParams):
    """Detached NumPy :class:`FVDiscretization` + potential (independent oracle path)."""
    from .leads import LeadSpec
    from .materials import EffectiveMassField
    from .mesh import CartesianFVMesh

    def n(x):
        return x.detach().cpu().numpy().copy()

    mesh = CartesianFVMesh(n(p.dx), n(p.dy), n(p.dz), boundary_y=p.boundary_y, boundary_z=p.boundary_z)
    mass = EffectiveMassField(n(p.mx), n(p.my), n(p.mz), hbar2_over_2m0=p.hbar2_over_2m0)

    def lead(lp):
        mx = float(lp.mx.detach()) if lp.mx.ndim == 0 else n(lp.mx)
        return LeadSpec(float(lp.dx.detach()), mx, n(lp.my), n(lp.mz), n(lp.potential))

    return FVDiscretization(mesh, mass, lead(p.left), lead(p.right)), n(p.potential)
