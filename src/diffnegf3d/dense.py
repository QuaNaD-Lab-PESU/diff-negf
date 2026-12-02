"""Dense small-system NEGF reference for :class:`FVDiscretization` (NumPy).

This is an *oracle* for tests, not a production solver: it materialises the
global ``N x N`` matrix ``A = z_dev I - H - Sigma_L - Sigma_R``.

Broadening convention
---------------------------------------------
``eta_lead`` (> 0) regularises only the lead surface Green's functions.
``eta_device`` (>= 0, default 0) is the imaginary part added to the device
``zI``. A finite ``eta_device`` acts as absorption and biases T linearly in eta.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .discretization import FVDiscretization
from .leads import SelfEnergy, contact_self_energy


@dataclass
class DenseResult:
    energies: np.ndarray
    transmission: np.ndarray
    diagnostics: list[dict[str, float]] = field(default_factory=list)


def self_energies(disc: FVDiscretization, energy: float, eta_lead: float, **kw):
    if disc.left is None or disc.right is None:
        raise ValueError("transport requires open x boundaries with leads")
    return (
        contact_self_energy(disc.left, energy, eta_lead, **kw),
        contact_self_energy(disc.right, energy, eta_lead, **kw),
    )


def device_matrix(
    disc: FVDiscretization,
    potential,
    energy: float,
    sig_l: SelfEnergy,
    sig_r: SelfEnergy,
    eta_device: float = 0.0,
) -> np.ndarray:
    if eta_device < 0:
        raise ValueError("eta_device must be >= 0")
    m, n = disc.mesh.m, disc.mesh.n
    h = disc.hamiltonian(potential).toarray().astype(np.complex128)
    a = complex(energy, eta_device) * np.eye(n, dtype=np.complex128) - h
    a[:m, :m] -= sig_l.sigma
    a[n - m :, n - m :] -= sig_r.sigma
    return a


def transmission_dense(
    disc: FVDiscretization,
    potential,
    energies: Sequence[float],
    *,
    eta_device: float = 0.0,
    eta_lead: float = 1e-8,
) -> DenseResult:
    """Caroli transmission ``T = Tr[Gamma_L G_{0,last} Gamma_R G_{0,last}^H]``."""
    energies = np.atleast_1d(np.asarray(energies, dtype=np.float64))
    m, n = disc.mesh.m, disc.mesh.n
    out = np.zeros(energies.size)
    diags = []
    for e_idx, e in enumerate(energies):
        sl, sr = self_energies(disc, e, eta_lead)
        a = device_matrix(disc, potential, e, sl, sr, eta_device)
        rhs = np.zeros((n, m), dtype=np.complex128)
        rhs[n - m :, :] = np.eye(m)
        g_col = np.linalg.solve(a, rhs)  # G[:, last block]
        x = g_col[:m, :]
        out[e_idx] = np.real(np.trace(sl.gamma @ x @ sr.gamma @ x.conj().T))
        diags.append({"left_" + k: v for k, v in sl.info.items()} | {"right_" + k: v for k, v in sr.info.items()})
    return DenseResult(energies, out, diags)


def plane_currents(
    disc: FVDiscretization,
    potential,
    energy: float,
    *,
    eta_device: float = 0.0,
    eta_lead: float = 1e-8,
):
    """Probability current through every interior x plane, for unit left injection.

    The scattering states injected from the left lead are ``Phi = G[:,0] Gamma_L^{1/2}``.
    The current from slice i to slice i+1, summed over injected states, is

        J_i = -2 Im sum_r conj(Phi_{i,r}) b_{i,r} Phi_{i+1,r}

    (hbar = 1 units, consistent with the Caroli T). For a coherent, absorption-free
    device (``eta_device = 0``), ``J_i = T`` for every plane.

    Returns ``(T, J)`` with ``J`` of length ``Nx-1``.
    """
    m, n, nx = disc.mesh.m, disc.mesh.n, disc.mesh.nx
    sl, sr = self_energies(disc, energy, eta_lead)
    a = device_matrix(disc, potential, energy, sl, sr, eta_device)
    rhs = np.zeros((n, 2 * m), dtype=np.complex128)
    rhs[:m, :m] = np.eye(m)
    rhs[n - m :, m:] = np.eye(m)
    cols = np.linalg.solve(a, rhs)
    g_first = cols[:, :m]  # G[:, first block]
    x = cols[:m, m:]  # G[first, last]
    t = float(np.real(np.trace(sl.gamma @ x @ sr.gamma @ x.conj().T)))
    w, v = np.linalg.eigh(sl.gamma)
    sqrt_gl = (v * np.sqrt(np.clip(w, 0.0, None))) @ v.conj().T
    phi = (g_first @ sqrt_gl).reshape(nx, m, m)  # [slice, r, injected column]
    j = np.array(
        [-2.0 * np.imag(np.sum(phi[i].conj() * disc.coupling[i][:, None] * phi[i + 1])) for i in range(nx - 1)]
    )
    return t, j


def transmission_sensitivity_dense(
    disc: FVDiscretization,
    potential,
    energy: float,
    *,
    eta_device: float = 0.0,
    eta_lead: float = 1e-8,
) -> np.ndarray:
    """Closed-form ``dT/dU_p`` (Gasparian-Christen-Buttiker sensitivity), shape (Nx,Ny,Nz).

    With ``A = zI - H - Sigma`` and ``dA = -dU_p e_p e_p^T``,

        dT/dU_p = 2 Re[ G_{p,last} Gamma_R X^H Gamma_L G_{first,p} ],   X = G_{first,last}.

    Holds for fixed leads and is independent of any recursion, so it is a
    reference for autograd and adjoint gradients.
    """
    m, n = disc.mesh.m, disc.mesh.n
    sl, sr = self_energies(disc, energy, eta_lead)
    a = device_matrix(disc, potential, energy, sl, sr, eta_device)
    rhs = np.zeros((n, 2 * m), dtype=np.complex128)
    rhs[:m, :m] = np.eye(m)
    rhs[n - m :, m:] = np.eye(m)
    cols = np.linalg.solve(a, rhs)  # G[:, first], G[:, last]
    # G[first, :] = (G^T[:, first])^T; solve with A^T for the first block row.
    rows_t = np.linalg.solve(a.T, rhs[:, :m])  # = (G[first, :])^T
    g_last = cols[:, m:]  # (n, m): G[p, last]
    g_first_row = rows_t  # (n, m): G[first, p] transposed -> row index p
    x = cols[:m, m:]
    core = sr.gamma @ x.conj().T @ sl.gamma
    sens = 2.0 * np.real(np.einsum("pa,ab,pb->p", g_last, core, g_first_row))
    return disc.mesh.unflatten(sens)
