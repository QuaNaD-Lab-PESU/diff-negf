"""Physical/independent checks of the generalised FV model through the dense oracle."""

import sys
from pathlib import Path

import numpy as np
import pytest

from diffnegf3d import (
    HBAR2_OVER_2M0_UPSTREAM,
    CartesianFVMesh,
    EffectiveMassField,
    FVDiscretization,
    LeadSpec,
)
from diffnegf3d.dense import plane_currents, transmission_dense

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import negf_numpy as upstream  # noqa: E402  (upstream 1D reference, unmodified)


def chain_1d(dx, mx, lead_left, lead_right, hbar=None):
    """Ny=Nz=1 Neumann chain with arbitrary dx, mx(x)."""
    dx = np.asarray(dx, float)
    mesh = CartesianFVMesh(dx, [1.0], [1.0], boundary_y="neumann", boundary_z="neumann")
    kw = {} if hbar is None else {"hbar2_over_2m0": hbar}
    mass = EffectiveMassField(np.asarray(mx, float).reshape(-1, 1, 1) * np.ones(mesh.shape), 1.0, 1.0, **kw)
    return FVDiscretization(mesh, mass, lead_left, lead_right)


def test_reproduces_upstream_1d_double_barrier():
    """eta_device = 0 reproduces the upstream (real-E, analytic-lead) 1D solver."""
    a, m = 0.1, 0.067
    u = np.concatenate([np.zeros(20), np.full(10, 0.3), np.zeros(40), np.full(10, 0.3), np.zeros(20)])
    e = np.linspace(0.02, 0.4, 40)
    t_up = upstream.negf_transmission(e, u, a, m)
    lead = LeadSpec(a, m, 1.0, 1.0)
    disc = chain_1d(np.full(u.size, a), np.full(u.size, m), lead, lead, hbar=HBAR2_OVER_2M0_UPSTREAM)
    res = transmission_dense(disc, u.reshape(-1, 1, 1), e, eta_device=0.0, eta_lead=1e-12)
    assert np.max(np.abs(res.transmission - t_up)) < 1e-9
    # The prototype default eta=1e-3 eV in the device biases T strongly.
    biased = transmission_dense(disc, u.reshape(-1, 1, 1), e, eta_device=1e-3, eta_lead=1e-3)
    assert np.max(np.abs(biased.transmission - t_up)) > 1e-2


def bdd_step_T(e, m1, m2, hbar):
    k1, k2 = np.sqrt(e * m1 / hbar), np.sqrt(e * m2 / hbar)
    v1, v2 = k1 / m1, k2 / m2
    return 4 * v1 * v2 / (v1 + v2) ** 2


@pytest.mark.parametrize("ratio", [1.0, 0.6])
def test_mass_step_converges_to_bendaniel_duke(ratio):
    """Abrupt mass step: T -> continuum BenDaniel-Duke result under refinement.

    ``ratio`` scales the cell width to the right of the interface (nonuniform mesh).
    """
    m1, m2, e = 0.067, 0.25, 0.08
    hbar = EffectiveMassField(1.0, 1.0, 1.0).hbar2_over_2m0
    exact = bdd_step_T(e, m1, m2, hbar)
    errors = []
    for h in [0.4, 0.2, 0.1, 0.05]:
        n = 8
        dx = np.concatenate([np.full(n, h), np.full(n, ratio * h)])
        mx = np.concatenate([np.full(n, m1), np.full(n, m2)])
        disc = chain_1d(dx, mx, LeadSpec(h, m1, 1, 1), LeadSpec(ratio * h, m2, 1, 1))
        t = transmission_dense(disc, 0.0, [e], eta_lead=1e-12).transmission[0]
        errors.append(abs(t - exact))
    errors = np.array(errors)
    assert np.all(np.diff(errors) < 0), errors
    orders = np.log2(errors[:-1] / errors[1:])
    assert orders[-1] > 1.8, (errors, orders)  # observed second order
    assert errors[-1] < 1e-4


def test_current_conserved_heterogeneous_nonuniform(rng):
    """Probability current through every x plane equals T (eta_device = 0)."""
    shape = (6, 3, 2)
    mesh = CartesianFVMesh(
        0.3 + rng.random(6), 0.6 + rng.random(3), 0.6 + rng.random(2), boundary_y="dirichlet", boundary_z="neumann"
    )
    mass = EffectiveMassField(
        0.05 + 0.1 * rng.random(shape), 0.05 + 0.1 * rng.random(shape), 0.05 + 0.1 * rng.random(shape)
    )
    disc = FVDiscretization(mesh, mass, LeadSpec(0.8, 0.1, 0.07, 0.07, 0.0), LeadSpec(0.4, 0.05, 0.09, 0.06, 0.02))
    u = 0.1 * rng.random(shape)
    for e in [1.0, 1.6, 2.4]:
        t, j = plane_currents(disc, u, e, eta_lead=1e-12)
        assert t > 1e-3
        np.testing.assert_allclose(j, t, rtol=1e-8, atol=1e-12)


def test_separable_mode_decomposition(rng):
    """T_3D(E) = sum over transverse modes of T_1D(E - eps_nu), mismatched leads, nonuniform mesh."""
    nx, ny, nz = 5, 3, 2
    dx, dy, dz = 0.4 + 0.3 * rng.random(nx), 0.6 + rng.random(ny), 0.6 + rng.random(nz)
    by, bz = "dirichlet", "neumann"
    mx = 0.05 + 0.05 * rng.random(nx)
    my, mz = 0.05 + 0.1 * rng.random((ny, nz)), 0.05 + 0.1 * rng.random((ny, nz))
    ux = 0.15 * rng.random(nx)
    uperp = 0.1 * rng.random((ny, nz))
    mx_l, mx_r, dx_l, dx_r, ul, ur = 0.067, 0.04, 0.5, 0.35, 0.0, 0.03

    mesh = CartesianFVMesh(dx, dy, dz, boundary_y=by, boundary_z=bz)
    shape = mesh.shape
    mass = EffectiveMassField(
        np.broadcast_to(mx[:, None, None], shape), np.broadcast_to(my, shape), np.broadcast_to(mz, shape)
    )
    disc3 = FVDiscretization(
        mesh, mass, LeadSpec(dx_l, mx_l, my, mz, ul + uperp), LeadSpec(dx_r, mx_r, my, mz, ur + uperp)
    )
    u3 = ux[:, None, None] + uperp[None, :, :]

    hp = (
        FVDiscretization(
            CartesianFVMesh([1.0], dy, dz, boundary_y=by, boundary_z=bz, boundary_x="neumann"),
            EffectiveMassField(1.0, my[None], mz[None]),
        )
        .hamiltonian(uperp[None])
        .toarray()
    )
    eps = np.linalg.eigvalsh(hp)
    disc1 = chain_1d(dx, mx, LeadSpec(dx_l, mx_l, 1, 1, ul), LeadSpec(dx_r, mx_r, 1, 1, ur))

    energies = eps[0] + np.array([0.05, 0.3, 0.8, 1.6])
    t3 = transmission_dense(disc3, u3, energies, eta_lead=1e-12).transmission
    t_sum = np.zeros_like(energies)
    for e_nu in eps:
        t_sum += transmission_dense(disc1, ux.reshape(-1, 1, 1), energies - e_nu, eta_lead=1e-12).transmission
    np.testing.assert_allclose(t3, t_sum, atol=1e-8)
    assert t3.max() > 1.0  # genuinely multi-channel


@pytest.mark.parametrize("bc,first_mode", [("dirichlet", 1), ("neumann", 0)])
@pytest.mark.parametrize("stretch", [1.0, 1.15])
def test_transverse_eigenvalues_converge(bc, first_mode, stretch):
    """Closed transverse box: eigenvalues -> gamma (q pi / W)^2 under refinement."""
    width, m = 5.0, 0.2
    hbar = EffectiveMassField(1.0, 1.0, 1.0).hbar2_over_2m0
    errs = []
    for n in [10, 20, 40, 80]:
        # smooth mapped (refinable) nonuniform mesh: y = W (e^{bs}-1)/(e^b-1)
        s_ = np.linspace(0.0, 1.0, n + 1)
        b = np.log(stretch) * 10
        faces = width * s_ if b == 0 else width * np.expm1(b * s_) / np.expm1(b)
        w = np.diff(faces)
        mesh = CartesianFVMesh([1.0], w, [1.0], boundary_y=bc, boundary_z="neumann", boundary_x="neumann")
        h = FVDiscretization(mesh, EffectiveMassField(1.0, np.full(mesh.shape, m), 1.0)).hamiltonian(0.0)
        ev = np.sort(np.linalg.eigvalsh(h.toarray()))[:3]
        q = np.arange(first_mode, first_mode + 3)
        exact = hbar / m * (q * np.pi / width) ** 2
        errs.append(np.max(np.abs(ev - exact) / np.maximum(exact, 1e-3)))
    errs = np.array(errs)
    assert np.all(np.diff(errs) < 0), errs
    assert np.log2(errs[-2] / errs[-1]) > 1.5, errs  # observed ~2nd order
