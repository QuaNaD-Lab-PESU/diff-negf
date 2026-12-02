"""Independent Q1-FE eigen reference and exact parity-sector transport decomposition."""

import numpy as np
import pytest

pytest.importorskip("torch")

from diffnegf3d import HBAR2_OVER_2M0 as H  # noqa: E402
from diffnegf3d import CartesianFVMesh, EffectiveMassField, FVDiscretization, LeadSpec  # noqa: E402
from diffnegf3d.dense import transmission_dense  # noqa: E402
from diffnegf3d.reference_fe import q1_eigenvalues  # noqa: E402
from diffnegf3d.symmetry import check_sectors, parity_sectors, sector_transmission  # noqa: E402


def test_q1_fe_2d_box_second_order():
    errs = []
    for n in [12, 24, 48]:
        x = np.linspace(0, 3, n + 1)
        y = np.linspace(0, 2, 2 * n // 3 + 1)
        ne = (n, 2 * n // 3)
        ev = q1_eigenvalues([x, y], [np.full(ne, H / 0.2), np.full(ne, H / 0.9)], np.zeros(ne), k=4)
        ex = sorted(
            H / 0.2 * (p * np.pi / 3) ** 2 + H / 0.9 * (q * np.pi / 2) ** 2 for p in range(1, 6) for q in range(1, 6)
        )[:4]
        errs.append(np.max(np.abs(ev - ex) / ex))
    assert np.log2(errs[1] / errs[2]) > 1.9


def test_fe_and_fv_agree_on_heterostructure_cross_section():
    """Core-clad cross-section: FV and Q1-FE eigenvalues converge to the same limit."""

    def fields(n):
        w = 6.0 / n
        c = (np.arange(n) + 0.5) * w
        core = (np.abs(c - 3) < 1)[:, None] & (np.abs(c - 3) < 1)[None, :]
        my = np.where(core, 0.2, 0.5)
        mz = np.where(core, 0.9, 0.5)
        u = np.where(core, 0.0, 3.1)
        return w, my, mz, u

    res = {}
    for n in [30, 60]:
        w, my, mz, u = fields(n)
        mesh = CartesianFVMesh(
            [1.0], np.full(n, w), np.full(n, w), boundary_y="dirichlet", boundary_z="dirichlet", boundary_x="neumann"
        )
        disc = FVDiscretization(mesh, EffectiveMassField(1.0, my[None], mz[None]))
        fv = np.sort(np.linalg.eigvalsh(disc.hamiltonian(u[None]).toarray()))[:4]
        nodes = np.linspace(0, 6, n + 1)
        fe = q1_eigenvalues([nodes, nodes], [H / my, H / mz], u, k=4)
        res[n] = (fv, fe)
    gap_coarse = np.max(np.abs(res[30][0] - res[30][1]))
    gap_fine = np.max(np.abs(res[60][0] - res[60][1]))
    assert gap_fine < gap_coarse / 3  # both second order, opposite sides of the limit
    assert np.all(res[60][0] < res[60][1])  # FV from below, FE from above here
    fv_r = (4 * res[60][0] - res[30][0]) / 3  # Richardson (2nd order)
    fe_r = (4 * res[60][1] - res[30][1]) / 3
    assert np.max(np.abs(fv_r - fe_r)) < 5e-3


def symmetric_device(n_cross=6):
    w = 1.0
    c = (np.arange(n_cross) + 0.5) * w
    mid = n_cross * w / 2
    core = (np.abs(c - mid) < n_cross * w / 4)[:, None] & (np.abs(c - mid) < n_cross * w / 4)[None, :]
    my = np.where(core, 0.2, 0.5)
    mz = np.where(core, 0.9, 0.5)
    mx = np.where(core, 0.2, 0.5)
    ul = np.where(core, 0.0, 1.0)
    nx = 5
    mesh = CartesianFVMesh(
        [0.3, 0.2, 0.25, 0.2, 0.3],
        np.full(n_cross, w),
        np.full(n_cross, w),
        boundary_y="dirichlet",
        boundary_z="dirichlet",
    )
    b = lambda f: np.broadcast_to(f, (nx, n_cross, n_cross)).copy()  # noqa: E731
    mass = EffectiveMassField(b(mx), b(my), b(mz))
    u = b(ul)
    u[2] = 1.0  # barrier slab over the full cross-section
    lead = LeadSpec(0.3, mx, my, mz, ul)
    return FVDiscretization(mesh, mass, lead, lead), u


@pytest.mark.parametrize("n_cross", [6, 7])
def test_parity_sectors_exact_decomposition(n_cross):
    disc, u = symmetric_device(n_cross)
    sectors = parity_sectors(n_cross, n_cross)
    assert len(sectors) == 4
    q = np.hstack(sectors)
    np.testing.assert_allclose(q.T @ q, np.eye(n_cross * n_cross), atol=1e-14)
    assert check_sectors(disc, u, sectors) < 1e-12
    energies = np.linspace(0.3, 2.5, 12)
    t_s = sector_transmission(disc, u, energies, sectors)
    t_full = transmission_dense(disc, u, energies, eta_lead=1e-12).transmission
    np.testing.assert_allclose(t_s.sum(0), t_full, atol=1e-8)
    assert t_full.max() > 1.0
