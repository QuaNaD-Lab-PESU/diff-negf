"""Stage 2: RGF forward solver verification."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from diffnegf3d import CartesianFVMesh, EffectiveMassField, FVDiscretization, LeadSpec  # noqa: E402
from diffnegf3d.dense import (  # noqa: E402
    device_matrix,
    self_energies,
    transmission_dense,
    transmission_sensitivity_dense,
)
from diffnegf3d.rgf import TorchFVModel, rgf_core  # noqa: E402


def hetero_device(rng, shape=(6, 3, 2), by="dirichlet", bz="neumann"):
    nx, ny, nz = shape
    mesh = CartesianFVMesh(
        0.3 + rng.random(nx), 0.6 + rng.random(ny), 0.6 + rng.random(nz), boundary_y=by, boundary_z=bz
    )
    mass = EffectiveMassField(*(0.05 + 0.1 * rng.random((3, *shape))))
    return FVDiscretization(
        mesh,
        mass,
        LeadSpec(0.8, 0.1, 0.07 + 0.02 * rng.random((ny, nz)), 0.07, 0.0),
        LeadSpec(0.4, 0.05, 0.09, 0.06, 0.02 * rng.random((ny, nz))),
    )


@pytest.mark.parametrize("nx", [1, 2, 3, 7])
@pytest.mark.parametrize("m", [1, 4])
def test_core_matches_dense_on_random_block_tridiagonal(rng, nx, m):
    """Algebraic check on random complex blocks (not FV-specific), incl. diag blocks."""
    ne = 3
    d = torch.tensor(rng.standard_normal((ne, nx, m, m)) + 1j * rng.standard_normal((ne, nx, m, m)))
    d = d + 4.0 * torch.eye(m)  # keep well-conditioned
    b = torch.tensor(rng.standard_normal((nx - 1, m)) + 1j * rng.standard_normal((nx - 1, m)))
    x, diag, n_solves = rgf_core(lambda i: d[:, i], b, nx, return_diagonal=True)
    assert n_solves == nx
    for e in range(ne):
        a = torch.zeros((nx * m, nx * m), dtype=torch.complex128)
        for i in range(nx):
            a[i * m : (i + 1) * m, i * m : (i + 1) * m] = d[e, i]
        for i in range(nx - 1):
            a[i * m : (i + 1) * m, (i + 1) * m : (i + 2) * m] = -torch.diag(b[i])
            a[(i + 1) * m : (i + 2) * m, i * m : (i + 1) * m] = -torch.diag(b[i]).mH
        g = torch.linalg.inv(a)
        torch.testing.assert_close(x[e], g[:m, -m:], atol=1e-12, rtol=1e-10)
        for i in range(nx):
            torch.testing.assert_close(diag[e, i], g[i * m : (i + 1) * m, i * m : (i + 1) * m], atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize("by,bz", [("dirichlet", "neumann"), ("neumann", "neumann"), ("dirichlet", "dirichlet")])
@pytest.mark.parametrize("eta_device", [0.0, 1e-3])
def test_rgf_matches_dense_heterogeneous(rng, by, bz, eta_device):
    disc = hetero_device(rng, by=by, bz=bz)
    u = 0.15 * rng.random(disc.mesh.shape)
    e = np.linspace(0.2, 2.6, 9)
    model = TorchFVModel(disc, eta_lead=1e-10, eta_device=eta_device)
    t_rgf = model.transmission(u, e).transmission.numpy()
    t_dense = transmission_dense(disc, u, e, eta_device=eta_device, eta_lead=1e-10).transmission
    np.testing.assert_allclose(t_rgf, t_dense, atol=1e-11, rtol=1e-9)
    assert t_dense.max() > 0.5


def test_x_block_and_diagonal_blocks_match_dense(rng):
    disc = hetero_device(rng)
    u = 0.1 * rng.random(disc.mesh.shape)
    model = TorchFVModel(disc, eta_lead=1e-9)
    res = model.transmission(u, [1.3], return_x=True, return_diagonal=True)
    sl, sr = self_energies(disc, 1.3, 1e-9)
    g = np.linalg.inv(device_matrix(disc, u, 1.3, sl, sr))
    m = disc.mesh.m
    np.testing.assert_allclose(res.x[0].numpy(), g[:m, -m:], atol=1e-11)
    for i in range(disc.mesh.nx):
        np.testing.assert_allclose(
            res.diagonal_blocks[0, i].numpy(), g[i * m : (i + 1) * m, i * m : (i + 1) * m], atol=1e-11
        )
    ldos = model.ldos(u, [1.3])[0].numpy()
    ref = -np.imag(np.diag(g)) / (np.pi * disc.volumes_flat)
    np.testing.assert_allclose(ldos, disc.mesh.unflatten(ref), rtol=1e-9)
    assert ldos.min() > 0


def test_matched_wire_counts_open_channels():
    """Uniform wire identical to its leads, U=0: T(E) = number of open lattice channels."""
    shape, a, m = (5, 3, 4), (0.5, 1.0, 0.8), (0.067, 0.1, 0.08)
    mesh = CartesianFVMesh.uniform(shape, a, boundary_y="dirichlet", boundary_z="neumann")
    lead = LeadSpec(a[0], *m)
    disc = FVDiscretization(mesh, EffectiveMassField.constant(shape, m), lead, lead)
    tx = disc.mass.hbar2_over_2m0 / (m[0] * a[0] ** 2)
    hperp = disc.kinetic_blocks[2] - 2 * tx * np.eye(mesh.m)
    eps = np.linalg.eigvalsh(hperp)
    e = np.linspace(eps[0] + 0.01, eps[-1] + 0.5, 23)
    open_ch = np.array([np.sum((ee - eps > 0) & (ee - eps < 4 * tx)) for ee in e])
    dist = np.array([np.min(np.abs(np.concatenate([ee - eps, ee - eps - 4 * tx]))) for ee in e])
    keep = dist > 1e-3  # avoid exact thresholds
    t = TorchFVModel(disc, eta_lead=1e-12).transmission(0.0, e[keep]).transmission.numpy()
    np.testing.assert_allclose(t, open_ch[keep], atol=1e-6)
    assert open_ch[keep].max() >= 5


def test_separable_double_barrier_resonance_through_rgf(rng):
    """3D separable double barrier: T_3D = sum_nu T_1D(E-eps_nu), including the resonance peak."""
    a, mr = 0.25, 0.067
    ux = np.concatenate([np.zeros(4), np.full(4, 0.3), np.zeros(16), np.full(4, 0.3), np.zeros(4)])
    nx, ny, nz = ux.size, 3, 2
    dy, dz = np.array([0.9, 1.3, 1.0]), np.array([1.1, 0.8])
    uperp = 0.05 * rng.random((ny, nz))
    mesh = CartesianFVMesh(np.full(nx, a), dy, dz, boundary_y="dirichlet", boundary_z="dirichlet")
    disc3 = FVDiscretization(
        mesh,
        EffectiveMassField.constant(mesh.shape, mr),
        LeadSpec(a, mr, mr, mr, uperp),
        LeadSpec(a, mr, mr, mr, uperp),
    )
    hp = (
        FVDiscretization(
            CartesianFVMesh([1.0], dy, dz, boundary_y="dirichlet", boundary_z="dirichlet", boundary_x="neumann"),
            EffectiveMassField.constant((1, ny, nz), mr),
        )
        .hamiltonian(uperp[None])
        .toarray()
    )
    eps = np.linalg.eigvalsh(hp)
    mesh1 = CartesianFVMesh(np.full(nx, a), [1.0], [1.0], boundary_y="neumann", boundary_z="neumann")
    disc1 = FVDiscretization(
        mesh1, EffectiveMassField(np.full(mesh1.shape, mr), 1.0, 1.0), LeadSpec(a, mr, 1, 1), LeadSpec(a, mr, 1, 1)
    )
    m1 = TorchFVModel(disc1, eta_lead=1e-12)
    # locate the 1D ground resonance on a fine grid
    e1 = np.linspace(0.01, 0.25, 2001)
    t1 = m1.transmission(ux.reshape(-1, 1, 1), e1).transmission.numpy()
    e_res = e1[np.argmax(t1)]
    assert t1.max() > 0.95
    e3 = eps[0] + np.array([e_res - 0.02, e_res, e_res + 0.02, 0.4])
    u3 = ux[:, None, None] + uperp[None]
    t3 = TorchFVModel(disc3, eta_lead=1e-12).transmission(u3, e3).transmission.numpy()
    t_sum = sum(m1.transmission(ux.reshape(-1, 1, 1), e3 - ev).transmission.numpy() for ev in eps)
    np.testing.assert_allclose(t3, t_sum, atol=1e-8)


def test_autograd_through_rgf_matches_closed_form_and_fd(rng):
    disc = hetero_device(rng, shape=(5, 3, 2))
    u0 = 0.1 * rng.random(disc.mesh.shape)
    model = TorchFVModel(disc, eta_lead=1e-10)
    energies = [1.0, 1.6, 2.4]
    u = torch.tensor(u0, requires_grad=True)
    t = model.transmission(u, energies).transmission
    for k, e in enumerate(energies):
        (g,) = torch.autograd.grad(t[k], u, retain_graph=True)
        ref = transmission_sensitivity_dense(disc, u0, e, eta_lead=1e-10)
        np.testing.assert_allclose(g.numpy(), ref, atol=1e-12, rtol=1e-9)
        # the closed form itself vs directional central differences
        d = rng.standard_normal(u0.shape)
        d /= np.linalg.norm(d)
        h = 1e-5
        fd = (
            transmission_dense(disc, u0 + h * d, [e], eta_lead=1e-10).transmission[0]
            - transmission_dense(disc, u0 - h * d, [e], eta_lead=1e-10).transmission[0]
        ) / (2 * h)
        assert np.sum(ref * d) == pytest.approx(fd, rel=1e-6, abs=1e-9)


def test_lead_cache_and_diagnostics(rng):
    disc = hetero_device(rng)
    model = TorchFVModel(disc)
    model.transmission(0.0, [1.0, 1.5])
    model.transmission(0.1, [1.0])
    assert len(model._lead_cache) == 2
    for side in ("left", "right"):
        info = model.lead_info[1.0][side]
        assert info["surface_residual"] < 1e-8 and info["gamma_min_eig"] > -1e-10


def test_validation(rng):
    disc = hetero_device(rng)
    with pytest.raises(ValueError):
        TorchFVModel(disc, eta_lead=0.0)
    with pytest.raises(ValueError):
        TorchFVModel(disc, eta_device=-1.0)
    with pytest.raises(ValueError):
        TorchFVModel(disc, dtype=torch.complex64)
    model = TorchFVModel(disc)
    with pytest.raises(ValueError):
        model.transmission(np.zeros((2, 2, 2)), [1.0])
    closed = FVDiscretization(
        CartesianFVMesh.uniform((2, 1, 1), boundary_x="neumann", boundary_y="neumann", boundary_z="neumann"),
        EffectiveMassField.constant((2, 1, 1)),
    )
    with pytest.raises(ValueError):
        TorchFVModel(closed)
