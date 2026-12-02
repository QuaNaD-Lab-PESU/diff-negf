"""Exact reflection-symmetry (parity) block decomposition for transport.

If the device, its leads and the mesh are mirror symmetric in y and/or z, every slice block,
the diagonal inter-slice couplings and the lead blocks commute with the reflections. The
transverse space then splits into orthogonal parity sectors ``Q_s`` (M x M_s), and

    T(E) = sum_s T_s(E)

with ``T_s`` computed entirely inside sector ``s``. The cost per dense solve drops by roughly
the number of sectors cubed. The decomposition is checked numerically (off-sector coupling
norms) and must be verified against a full calculation before use.
"""

from __future__ import annotations

import numpy as np
import torch

from .discretization import FVDiscretization
from .leads import surface_gf_diag_hop_retarded
from .rgf import rgf_core

__all__ = ["parity_sectors", "check_sectors", "sector_transmission"]


def _reflection_1d(n: int) -> list[np.ndarray]:
    """Orthonormal even/odd bases (n x n_even, n x n_odd) under i -> n-1-i."""
    even, odd = [], []
    for i in range(n // 2):
        e = np.zeros(n)
        e[i] = e[n - 1 - i] = 1 / np.sqrt(2)
        even.append(e)
        o = np.zeros(n)
        o[i], o[n - 1 - i] = 1 / np.sqrt(2), -1 / np.sqrt(2)
        odd.append(o)
    if n % 2:
        e = np.zeros(n)
        e[n // 2] = 1.0
        even.append(e)
    return [np.array(even).T, np.array(odd).T]


def parity_sectors(ny: int, nz: int, sym_y: bool = True, sym_z: bool = True) -> list[np.ndarray]:
    """Sector bases ``Q_s`` (M x M_s) in the flattened ``r = j + Ny*k`` ordering."""
    by = _reflection_1d(ny) if sym_y else [np.eye(ny)]
    bz = _reflection_1d(nz) if sym_z else [np.eye(nz)]
    out = []
    for qz in bz:
        for qy in by:
            if qy.shape[1] and qz.shape[1]:
                out.append(np.kron(qz, qy))  # r = j + Ny*k  ->  kron(z-basis, y-basis)
    return out


def check_sectors(disc: FVDiscretization, potential, sectors: list[np.ndarray]) -> float:
    """Largest off-sector coupling over slice blocks, couplings and lead blocks (should be ~0)."""
    blocks, coupling = disc.slice_blocks(potential)
    mats = list(blocks) + [np.diag(c) for c in coupling]
    for lb in (disc.left, disc.right):
        mats += [lb.h0, lb.hop, np.diag(lb.delta), np.diag(lb.w)]
    worst = 0.0
    for a, qa in enumerate(sectors):
        for b, qb in enumerate(sectors):
            if a != b:
                for mat in mats:
                    worst = max(worst, float(np.abs(qa.T @ mat @ qb).max()))
    return worst


def _sector_sigma(lb, q, energies):
    """Retarded self-energy of a diagonal-hop lead projected on one sector (E + i0+)."""
    h0 = q.T @ lb.h0 @ q
    tvec = np.diag(q.T @ np.diag(lb.diagonal_hop) @ q)
    delta = np.diag(q.T @ np.diag(lb.delta) @ q)
    w = np.diag(q.T @ np.diag(lb.w) @ q)
    out = []
    for e in energies:
        gs, _ = surface_gf_diag_hop_retarded(float(e), h0, tvec)
        g = np.linalg.solve(np.eye(len(w)) - gs * delta[None, :], gs)
        out.append(w[:, None] * g * w[None, :])
    return np.stack(out)


def sector_transmission(
    disc: FVDiscretization,
    potential,
    energies,
    sectors: list[np.ndarray],
    *,
    eta_device: float = 0.0,
) -> np.ndarray:
    """Per-sector transmissions, shape ``(n_sectors, NE)``; the total is the sum over sectors.

    Leads use the exact diagonal-hop retarded solver (E + i0+); requires ``hop = -diag(t)``.
    """
    if disc.left.diagonal_hop is None or disc.right.diagonal_hop is None:
        raise ValueError("sector_transmission needs diagonal-hop leads")
    energies = np.atleast_1d(np.asarray(energies, dtype=np.float64))
    blocks, coupling = disc.slice_blocks(potential)
    nx = len(blocks)
    z = torch.as_tensor(energies + 1j * eta_device, dtype=torch.complex128)
    out = np.zeros((len(sectors), energies.size))
    for s_idx, q in enumerate(sectors):
        hs = torch.as_tensor(np.stack([q.T @ h @ q for h in blocks]), dtype=torch.complex128)
        bs = torch.as_tensor(np.stack([np.diag(q.T @ np.diag(c) @ q) for c in coupling]), dtype=torch.complex128)
        sl = torch.as_tensor(_sector_sigma(disc.left, q, energies))
        sr = torch.as_tensor(_sector_sigma(disc.right, q, energies))
        m = q.shape[1]
        eye = torch.eye(m, dtype=torch.complex128)

        def d(i, hs=hs, sl=sl, sr=sr, eye=eye):
            dd = z[:, None, None] * eye - hs[i]
            if i == 0:
                dd = dd - sl
            if i == nx - 1:
                dd = dd - sr
            return dd

        x, _, _ = rgf_core(d, bs.reshape(max(nx - 1, 0), m), nx)
        gl = 1j * (sl - sl.mH)
        gr = 1j * (sr - sr.mH)
        out[s_idx] = torch.real(torch.einsum("eab,ebc,ecd,ead->e", gl, x, gr, x.conj())).numpy()
    return out
