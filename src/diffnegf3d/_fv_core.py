"""Low-level two-point-flux finite-volume helpers shared by device and leads."""

from __future__ import annotations

import numpy as np


def face_conductance(area, d_p, gamma_p, d_q, gamma_q):
    """Series-resistance face coefficient ``tau = A / (d_p/gamma_p + d_q/gamma_q)``.

    ``d_p`` and ``d_q`` are the distances from the two cell centres to the shared
    face; ``gamma = hbar^2/(2 m*)`` is the kinetic coefficient normal to the face.
    With equal half-distances this is ``A * harmonic_mean(gamma) / (d_p + d_q)``.
    Broadcasts over NumPy arrays.
    """
    return np.asarray(area) / (np.asarray(d_p) / gamma_p + np.asarray(d_q) / gamma_q)


def wall_conductance(area, d_p, gamma_p):
    """Dirichlet (psi=0 at the face) boundary coefficient ``gamma A / d_p``."""
    return np.asarray(gamma_p) * np.asarray(area) / np.asarray(d_p)


def transverse_face_terms(
    lx: float,
    dy: np.ndarray,
    dz: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    bc_y: str,
    bc_z: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unnormalised y/z face coefficients of one transverse slab of x-thickness ``lx``.

    Returns ``(p, q, tau, wall_diag)``: interior faces couple local indices
    ``p`` and ``q`` (``r = j + Ny*k``) with coefficient ``tau``, and
    ``wall_diag[r]`` collects Dirichlet wall contributions.
    """
    ny, nz = dy.size, dz.size
    m = ny * nz
    jj, kk = np.meshgrid(np.arange(ny), np.arange(nz), indexing="ij")
    ps, qs, taus = [], [], []
    wall = np.zeros(m)

    if ny > 1:
        j = jj[:-1, :]
        k = kk[:-1, :]
        tau = face_conductance(lx * dz[k], dy[j] / 2, gy[:-1, :], dy[j + 1] / 2, gy[1:, :])
        p = j + ny * k
        ps.append(p.ravel())
        qs.append((p + 1).ravel())
        taus.append(tau.ravel())
    if nz > 1:
        j = jj[:, :-1]
        k = kk[:, :-1]
        tau = face_conductance(lx * dy[j], dz[k] / 2, gz[:, :-1], dz[k + 1] / 2, gz[:, 1:])
        p = j + ny * k
        ps.append(p.ravel())
        qs.append((p + ny).ravel())
        taus.append(tau.ravel())

    if bc_y == "dirichlet":
        for j in (0, ny - 1):
            r = j + ny * np.arange(nz)
            # np.add.at handles ny == 1, where both walls belong to the same cell.
            np.add.at(wall, r, wall_conductance(lx * dz, dy[j] / 2, gy[j, :]))
    if bc_z == "dirichlet":
        for k in (0, nz - 1):
            r = np.arange(ny) + ny * k
            np.add.at(wall, r, wall_conductance(lx * dy, dz[k] / 2, gz[:, k]))

    if ps:
        return np.concatenate(ps), np.concatenate(qs), np.concatenate(taus), wall
    empty_i = np.zeros(0, dtype=np.int64)
    return empty_i, empty_i, np.zeros(0), wall


def transverse_stiffness(lx, dy, dz, gy, gz, bc_y, bc_z) -> np.ndarray:
    """Dense unnormalised transverse stiffness matrix (M x M) of one slab."""
    p, q, tau, wall = transverse_face_terms(lx, dy, dz, gy, gz, bc_y, bc_z)
    k = np.diag(wall)
    np.add.at(k, (p, p), tau)
    np.add.at(k, (q, q), tau)
    np.add.at(k, (p, q), -tau)
    np.add.at(k, (q, p), -tau)
    return k
