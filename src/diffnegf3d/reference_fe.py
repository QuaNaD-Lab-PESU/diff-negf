"""Independent Q1 (bi/tri-linear) finite-element eigen reference for verification.

Solves the closed-domain BenDaniel–Duke problem with homogeneous Dirichlet walls::

    -div(diag(g_1, ..., g_d) grad psi) + U psi = E psi,    g_a = hbar^2 / (2 m_a)

on a tensor-product grid (2D or 3D) with element-wise constant ``g_a`` and ``U``. Weak
form with consistent mass matrix: ``(K + M_U) c = E M c``. It shares no code with the
finite-volume discretisation; it is used only to cross-check FV eigenvalues and published
FE values.
"""

from __future__ import annotations

import itertools

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

__all__ = ["q1_eigenvalues", "q1_matrices"]


def q1_matrices(nodes: list[np.ndarray], gamma: list[np.ndarray], potential: np.ndarray):
    """Assemble interior-node ``(A = K + M_U, M)`` for Q1 elements.

    ``nodes``: per-axis increasing node coordinates (length ``n_a + 1``).
    ``gamma``: per-axis element arrays of shape ``(n_1, ..., n_d)`` (eV nm^2).
    ``potential``: element array ``(n_1, ..., n_d)`` (eV).
    """
    d = len(nodes)
    h = [np.diff(np.asarray(x, dtype=np.float64)) for x in nodes]
    ne = tuple(len(hh) for hh in h)
    nn = tuple(n + 1 for n in ne)
    if any(np.any(hh <= 0) for hh in h):
        raise ValueError("node coordinates must be strictly increasing")
    for g in gamma:
        if g.shape != ne:
            raise ValueError("gamma arrays must have the element shape")
    if potential.shape != ne:
        raise ValueError("potential must have the element shape")
    grids = np.meshgrid(*[np.arange(n) for n in ne], indexing="ij")
    hgrid = np.meshgrid(*h, indexing="ij")
    strides = np.cumprod((1,) + nn[::-1][:-1])[::-1]  # C order node numbering

    def node_index(offsets):
        idx = np.zeros(ne, dtype=np.int64)
        for a in range(d):
            idx += (grids[a] + offsets[a]) * strides[a]
        return idx.ravel()

    def m1(a, i, j, hh):  # 1D mass factor
        return hh * (2.0 if i == j else 1.0) / 6.0

    def k1(i, j, hh):  # 1D stiffness factor
        return (1.0 if i == j else -1.0) / hh

    locs = list(itertools.product((0, 1), repeat=d))
    rows, cols, kv, mv = [], [], [], []
    for lo_i in locs:
        ri = node_index(lo_i)
        for lo_j in locs:
            cj = node_index(lo_j)
            mass = np.ones(ne)
            for a in range(d):
                mass = mass * m1(a, lo_i[a], lo_j[a], hgrid[a])
            stiff = np.zeros(ne)
            for a in range(d):
                term = gamma[a] * k1(lo_i[a], lo_j[a], hgrid[a])
                for b in range(d):
                    if b != a:
                        term = term * m1(b, lo_i[b], lo_j[b], hgrid[b])
                stiff = stiff + term
            rows.append(ri)
            cols.append(cj)
            kv.append((stiff + potential * mass).ravel())
            mv.append(mass.ravel())
    ntot = int(np.prod(nn))
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    a_mat = sp.coo_matrix((np.concatenate(kv), (rows, cols)), shape=(ntot, ntot)).tocsr()
    m_mat = sp.coo_matrix((np.concatenate(mv), (rows, cols)), shape=(ntot, ntot)).tocsr()
    # interior nodes (homogeneous Dirichlet on the whole boundary)
    node_grids = np.meshgrid(*[np.arange(n) for n in nn], indexing="ij")
    interior = np.ones(nn, dtype=bool)
    for a in range(d):
        interior &= (node_grids[a] > 0) & (node_grids[a] < nn[a] - 1)
    keep = np.flatnonzero(interior.ravel())
    return a_mat[keep][:, keep], m_mat[keep][:, keep]


def q1_eigenvalues(nodes, gamma, potential, k: int = 7, sigma: float = 0.0) -> np.ndarray:
    """Lowest ``k`` eigenvalues above ``sigma`` (shift-invert) of the Q1 problem, sorted."""
    a_mat, m_mat = q1_matrices(nodes, gamma, potential)
    vals = spla.eigsh(a_mat.tocsc(), k=k, M=m_mat.tocsc(), sigma=sigma, which="LM", return_eigenvectors=False)
    return np.sort(vals)
