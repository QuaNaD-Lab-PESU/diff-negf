"""Stage 3: differentiable assembly, lead self-energy adjoint, RGF adjoints, and
finite-difference verification for every parameter class."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from diffnegf3d import CartesianFVMesh, EffectiveMassField, FVDiscretization, LeadSpec  # noqa: E402
from diffnegf3d.adjoint import (  # noqa: E402
    RGFTransmission,
    self_energy_torch,
    surface_gf_modes_torch,
    transmission_from_params,
)
from diffnegf3d.dense import transmission_dense  # noqa: E402
from diffnegf3d.leads import contact_self_energy  # noqa: E402
from diffnegf3d.rgf import rgf_core  # noqa: E402
from diffnegf3d.torch_assembly import FVParams, assemble, to_discretization  # noqa: E402

CONFIGS = [
    ((5, 3, 2), "dirichlet", "neumann"),
    ((3, 1, 4), "dirichlet", "dirichlet"),
    ((2, 1, 1), "neumann", "neumann"),
    ((1, 2, 3), "neumann", "dirichlet"),
]


def hetero(rng, shape, by="dirichlet", bz="neumann"):
    nx, ny, nz = shape
    mesh = CartesianFVMesh(
        0.3 + rng.random(nx), 0.6 + rng.random(ny), 0.6 + rng.random(nz), boundary_y=by, boundary_z=bz
    )
    mass = EffectiveMassField(*(0.05 + 0.1 * rng.random((3, *shape))))
    left = LeadSpec(0.8, 0.1, 0.07 + 0.02 * rng.random((ny, nz)), 0.07, 0.01 * rng.random((ny, nz)))
    right = LeadSpec(0.4, 0.05, 0.09, 0.06, 0.02)
    return FVDiscretization(mesh, mass, left, right), 0.1 * rng.random(shape)


def safe_energies(disc, lo, hi, n):
    """``n`` energies in [lo, hi] far from every lead channel threshold (band bottom/top
    of each transverse mode), where T has square-root kinks that spoil finite differences."""
    thr = []
    for blk in (disc.left, disc.right):
        eps = np.linalg.eigvalsh(blk.h0)
        t = blk.scalar_hop
        # h0 contains 2t on the diagonal; mode bands are [eps - 2t, eps + 2t]
        thr += list(eps - 2 * t) + list(eps + 2 * t)
    thr = np.array(thr)
    grid = np.linspace(lo, hi, 4001)
    dist = np.min(np.abs(grid[:, None] - thr[None, :]), axis=1)
    out = []
    for _ in range(n):
        k = int(np.argmax(dist))
        out.append(float(grid[k]))
        dist = np.minimum(dist, np.abs(grid - grid[k]))
    return sorted(out)


def grads(t, w, leaves):
    out = torch.autograd.grad((t * w).sum(), list(leaves.values()), allow_unused=True)
    return {k: (g if g is not None else torch.zeros_like(v)) for (k, v), g in zip(leaves.items(), out, strict=True)}


@pytest.mark.parametrize("shape,by,bz", CONFIGS)
def test_torch_assembly_matches_numpy(rng, shape, by, bz):
    disc, u = hetero(rng, shape, by, bz)
    a = assemble(FVParams.from_discretization(disc, u, requires_grad=False))
    blocks, coupling = disc.slice_blocks(u)
    for i in range(shape[0]):
        np.testing.assert_allclose(a.hd[i].numpy(), blocks[i], atol=1e-14)
    if shape[0] > 1:
        np.testing.assert_allclose(a.b.numpy(), coupling, atol=1e-14)
    for side in ("left", "right"):
        lt, ln = getattr(a, side), getattr(disc, side)
        np.testing.assert_allclose(lt.h0.numpy(), ln.h0, atol=1e-13)
        np.testing.assert_allclose(lt.delta.numpy(), ln.delta, atol=1e-13)
        np.testing.assert_allclose(lt.w.numpy(), ln.w, atol=1e-14)
        assert float(lt.t) == pytest.approx(ln.scalar_hop, rel=1e-14)


def test_self_energy_torch_matches_numpy(rng):
    disc, u = hetero(rng, (3, 3, 2))
    a = assemble(FVParams.from_discretization(disc, u, requires_grad=False))
    energies = np.array([-0.3, 0.2, 1.0, 2.5, 8.0])
    for side in ("left", "right"):
        sig = self_energy_torch(getattr(a, side), energies, 1e-9).numpy()
        for k, e in enumerate(energies):
            ref = contact_self_energy(getattr(disc, side), e, 1e-9, method="modes").sigma
            np.testing.assert_allclose(sig[k], ref, atol=1e-12)


def test_mode_surface_gf_adjoint_fd_with_degenerate_modes():
    """Square uniform cross-section -> degenerate transverse modes; adjoint must stay exact."""
    disc = FVDiscretization(
        CartesianFVMesh.uniform((2, 3, 3), (0.5, 1.0, 1.0)),
        EffectiveMassField.constant((2, 3, 3), 0.067),
        LeadSpec(0.5),
        LeadSpec(0.5),
    )
    h0 = torch.tensor(disc.left.h0, requires_grad=True)
    t = torch.tensor(disc.left.scalar_hop, dtype=torch.float64, requires_grad=True)
    eps = np.linalg.eigvalsh(disc.left.h0)
    assert np.min(np.diff(eps)) < 1e-10  # genuinely degenerate
    tt0 = disc.left.scalar_hop
    # energies inside propagating bands (eps - 2t, eps + 2t) and one evanescent
    z = torch.tensor([eps[0] - 1.3 * tt0 + 1e-9j, eps[4] + 0.37 * tt0 + 1e-9j, eps[0] - 3.0 * tt0 + 1e-9j])
    rng = np.random.default_rng(0)
    wre = torch.tensor(rng.standard_normal((3, 9, 9)) + 1j * rng.standard_normal((3, 9, 9)))

    def loss(h, tt):
        return torch.real((surface_gf_modes_torch(h, tt, z) * wre.conj()).sum())

    gh, gt = torch.autograd.grad(loss(h0, t), [h0, t])
    dsym = torch.tensor(rng.standard_normal((9, 9)))
    dsym = 0.5 * (dsym + dsym.T)
    hstep = 1e-6
    with torch.no_grad():
        fd_h = (loss(h0 + hstep * dsym, t) - loss(h0 - hstep * dsym, t)) / (2 * hstep)
        fd_t = (loss(h0, t + hstep) - loss(h0, t - hstep)) / (2 * hstep)
    assert float((gh * dsym).sum()) == pytest.approx(float(fd_h), rel=1e-6)
    assert float(gt) == pytest.approx(float(fd_t), rel=1e-6)


@pytest.mark.parametrize("nx,m", [(1, 3), (2, 2), (3, 4), (6, 3)])
@pytest.mark.parametrize("method", ["reverse", "sensitivity"])
def test_rgf_adjoints_match_autograd_generic(rng, nx, m, method):
    """Generic (non-symmetric) self-energies: no complex-symmetry assumption is used."""
    ne = 2
    a = rng.standard_normal((nx, m, m))
    hd = torch.tensor(a + a.transpose(0, 2, 1), requires_grad=True)
    b = torch.tensor(rng.standard_normal((nx - 1, m)), requires_grad=True)

    def sig():
        x = rng.standard_normal((ne, m, m)) + 1j * rng.standard_normal((ne, m, m))
        s = x @ x.conj().transpose(0, 2, 1)
        return torch.tensor(0.3 * x - 0.5j * s - 2j * np.eye(m), requires_grad=True)

    sl, sr = sig(), sig()
    z = torch.tensor([0.3 + 0j, 1.1 + 0j])
    w = torch.tensor([0.7, -1.3])
    eye = torch.eye(m, dtype=torch.complex128)

    def d(i):
        out = z[:, None, None] * eye - hd[i].to(torch.complex128)
        if i == 0:
            out = out - sl
        if i == nx - 1:
            out = out - sr
        return out

    x, _, _ = rgf_core(d, b.to(torch.complex128), nx)
    gl = 1j * (sl - sl.mH)
    gr = 1j * (sr - sr.mH)
    gl, gr = 0.5 * (gl + gl.mH), 0.5 * (gr + gr.mH)
    t_ref = torch.real(torch.einsum("eab,ebc,ecd,ead->e", gl, x, gr, x.conj()))
    leaves = {"hd": hd, "b": b, "sl": sl, "sr": sr}
    g_ref = grads(t_ref, w, leaves)
    t = RGFTransmission.apply(hd, b, sl, sr, z, method)
    torch.testing.assert_close(t, t_ref, atol=1e-13, rtol=1e-12)
    g = grads(t, w, leaves)
    for k in leaves:
        torch.testing.assert_close(g[k], g_ref[k], atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize("eta_device", [0.0, 1e-3])
def test_end_to_end_methods_agree_all_parameters(rng, eta_device):
    disc, u = hetero(rng, (5, 3, 2))
    p = FVParams.from_discretization(disc, u)
    energies, w = [1.0, 1.7], torch.tensor([1.0, 0.6])
    res = {}
    for method in ("autograd", "reverse", "sensitivity"):
        t = transmission_from_params(p, energies, eta_lead=1e-10, eta_device=eta_device, method=method)
        res[method] = (t.detach(), grads(t, w, p.leaves()))
    t_dense = transmission_dense(disc, u, energies, eta_device=eta_device, eta_lead=1e-10).transmission
    np.testing.assert_allclose(res["autograd"][0].numpy(), t_dense, atol=1e-11)
    for method in ("reverse", "sensitivity"):
        for k, g in res["autograd"][1].items():
            scale = max(1.0, float(g.abs().max()))
            assert float((res[method][1][k] - g).abs().max()) < 1e-12 * scale, (method, k)


def test_every_parameter_class_against_finite_differences(rng):
    """Directional central FD (Richardson) through the independent NumPy dense path."""
    disc, u = hetero(rng, (4, 3, 2))
    p = FVParams.from_discretization(disc, u)
    energies, w = safe_energies(disc, 0.8, 2.5, 2), np.array([1.0, 0.6])
    t = transmission_from_params(p, energies, eta_lead=1e-10, method="sensitivity")
    g = grads(t, torch.tensor(w), p.leaves())

    def objective():
        d, uu = to_discretization(p)
        return float(np.sum(w * transmission_dense(d, uu, energies, eta_lead=1e-10).transmission))

    for name, leaf in p.leaves().items():
        direction = torch.tensor(rng.standard_normal(leaf.shape))
        direction /= direction.norm()
        h = 1e-4 * max(1.0, float(leaf.detach().abs().max()))

        def shifted(s, leaf=leaf, direction=direction):
            with torch.no_grad():
                leaf.add_(s * direction)
            val = objective()
            with torch.no_grad():
                leaf.sub_(s * direction)
            return val

        d1 = (shifted(h) - shifted(-h)) / (2 * h)
        d2 = (shifted(h / 2) - shifted(-h / 2)) / h
        fd = (4 * d2 - d1) / 3
        adj = float((g[name] * direction).sum())
        assert adj == pytest.approx(fd, rel=1e-6, abs=1e-8), name


def test_interface_position_gradient(rng):
    """Moving a heterointerface on face i|i+1 at fixed total length:
    dT/dx_f = dT/d(dx_i) - dT/d(dx_{i+1})."""
    nx = 8
    mx = np.where(np.arange(nx) < 4, 0.067, 0.12)
    mesh = CartesianFVMesh(np.full(nx, 0.5), [1.0, 1.2], [0.9], boundary_y="dirichlet", boundary_z="neumann")
    mass = EffectiveMassField(np.broadcast_to(mx[:, None, None], mesh.shape).copy(), 0.067, 0.067)
    disc = FVDiscretization(mesh, mass, LeadSpec(0.5, 0.067), LeadSpec(0.5, 0.12, 0.067, 0.067))
    u = np.zeros(mesh.shape)
    u[2:6] = 0.1
    p = FVParams.from_discretization(disc, u)
    e = safe_energies(disc, 1.4, 2.4, 1)
    t = transmission_from_params(p, e, eta_lead=1e-10)
    assert float(t.detach()) > 0.1
    (gdx,) = torch.autograd.grad(t.sum(), [p.dx])
    analytic = float(gdx[3] - gdx[4])

    def t_at(shift):
        dx = np.full(nx, 0.5)
        dx[3] += shift
        dx[4] -= shift
        m2 = CartesianFVMesh(dx, [1.0, 1.2], [0.9], boundary_y="dirichlet", boundary_z="neumann")
        d2 = FVDiscretization(m2, mass, LeadSpec(0.5, 0.067), LeadSpec(0.5, 0.12, 0.067, 0.067))
        return transmission_dense(d2, u, e, eta_lead=1e-10).transmission[0]

    h = 1e-4
    fd = (t_at(h) - t_at(-h)) / (2 * h)
    assert analytic == pytest.approx(fd, rel=1e-6)
    assert abs(analytic) > 1e-3


def test_mass_gradient_converges_to_continuum_bendaniel_duke():
    """Discretise-then-differentiate consistency: dT/dm2 of a 1D mass step converges
    to the derivative of the continuum BenDaniel-Duke transmission."""
    m1, m2, e = 0.067, 0.25, 0.08
    hbar = EffectiveMassField(1.0, 1.0, 1.0).hbar2_over_2m0

    def t_cont(mm):
        k1, k2 = np.sqrt(e * m1 / hbar), np.sqrt(e * mm / hbar)
        v1, v2 = k1 / m1, k2 / mm
        return 4 * v1 * v2 / (v1 + v2) ** 2

    exact = (t_cont(m2 + 1e-6) - t_cont(m2 - 1e-6)) / 2e-6
    errs = []
    for h in [0.2, 0.1, 0.05]:
        n = 8
        mesh = CartesianFVMesh(np.full(2 * n, h), [1.0], [1.0], boundary_y="neumann", boundary_z="neumann")
        mx = np.concatenate([np.full(n, m1), np.full(n, m2)]).reshape(-1, 1, 1)
        disc = FVDiscretization(mesh, EffectiveMassField(mx, 1.0, 1.0), LeadSpec(h, m1, 1, 1), LeadSpec(h, m2, 1, 1))
        p = FVParams.from_discretization(disc, 0.0)
        t = transmission_from_params(p, [e], eta_lead=1e-12)
        gmx, gl = torch.autograd.grad(t.sum(), [p.mx, p.right.mx])
        dtdm2 = float(gmx[n:].sum() + gl)  # all m2 material: right half of device + right lead
        errs.append(abs(dtdm2 - exact))
    assert errs[0] > errs[1] > errs[2]
    assert np.log2(errs[1] / errs[2]) > 1.8
    assert errs[-1] < 1e-3 * abs(exact)


def test_validation(rng):
    disc, u = hetero(rng, (3, 2, 2))
    p = FVParams.from_discretization(disc, u)
    with pytest.raises(ValueError):
        transmission_from_params(p, [1.0], method="magic")
    with pytest.raises(ValueError):
        transmission_from_params(p, [1.0], eta_lead=0.0)
    mesh = CartesianFVMesh.uniform((2, 2, 1))
    bad = FVDiscretization(
        mesh, EffectiveMassField.constant(mesh.shape), LeadSpec(1.0, np.array([[0.067], [0.1]])), LeadSpec(1.0)
    )
    # transverse-varying lead x-mass is supported since Stage 5 (diagonal-hop lead adjoint)
    assert FVParams.from_discretization(bad).left.mx.shape == (2, 1)


@pytest.mark.parametrize("shape,by,bz", CONFIGS)
def test_pattern_assembly_roundtrip(rng, shape, by, bz):
    from diffnegf3d.torch_assembly import pattern_to_dense

    disc, u = hetero(rng, shape, by, bz)
    p = FVParams.from_discretization(disc, u, requires_grad=False)
    dense = assemble(p)
    sparse = assemble(p, sparse=True)
    assert sparse.hd is None
    rebuilt = pattern_to_dense(sparse.diag, sparse.off, sparse.p_idx, sparse.q_idx)
    torch.testing.assert_close(rebuilt, dense.hd, atol=0, rtol=0)
    # pattern = exactly the nonzero off-diagonal transverse entries, each pair once
    m = disc.mesh.m
    nnz_upper = int((np.triu(np.abs(dense.hd[0].numpy()), 1) > 0).sum())
    assert sparse.off.shape[1] == nnz_upper
    assert sparse.off.shape[1] <= 2 * m


@pytest.mark.parametrize("method", ["reverse", "sensitivity"])
def test_pattern_and_dense_block_adjoints_identical(rng, method):
    disc, u = hetero(rng, (5, 3, 3), "dirichlet", "dirichlet")
    p = FVParams.from_discretization(disc, u)
    energies, w = [1.2, 2.0], torch.tensor([0.4, 1.0])
    out = {}
    for dense_blocks in (False, True):
        t = transmission_from_params(p, energies, eta_lead=1e-10, method=method, dense_blocks=dense_blocks)
        out[dense_blocks] = (t.detach(), grads(t, w, p.leaves()))
    torch.testing.assert_close(out[False][0], out[True][0], atol=1e-14, rtol=0)
    for k, g in out[True][1].items():
        scale = max(1.0, float(g.abs().max()))
        assert float((out[False][1][k] - g).abs().max()) < 1e-12 * scale, k


@pytest.mark.parametrize("nx", [2, 3, 5, 10, 17])
@pytest.mark.parametrize("k", [1, 2, 3, 4, "sqrt", 100])
def test_checkpointed_reverse_identical_and_counts(rng, nx, k):
    """Checkpointing changes storage, never results; solve counts follow the schedule."""
    import math

    from diffnegf3d import adjoint as adj

    disc, u = hetero(rng, (nx, 2, 2), "dirichlet", "neumann")
    p = FVParams.from_discretization(disc, u)
    energies, w = [1.4, 2.2], torch.tensor([1.0, 0.5])
    t0 = transmission_from_params(p, energies, eta_lead=1e-10, method="reverse")
    g0 = grads(t0, w, p.leaves())
    t1 = transmission_from_params(p, energies, eta_lead=1e-10, method="reverse", checkpoint=k)
    g1 = grads(t1, w, p.leaves())
    stats = dict(adj.LAST_BACKWARD_STATS)
    torch.testing.assert_close(t1, t0, atol=0, rtol=0)
    for name in g0:
        torch.testing.assert_close(g1[name], g0[name], atol=1e-14, rtol=1e-13)
    kk = adj._resolve_checkpoint(k, nx)
    n_states = nx - 1  # left-connected states g_0..g_{n-2}
    n_ckpt = math.ceil(n_states / kk)
    assert stats["n_recomputed"] == n_states - n_ckpt
    assert stats["n_solves"] == nx + n_states - n_ckpt
    assert stats["max_live_states"] <= n_ckpt + max(kk - 1, 0)


def test_checkpoint_argument_validation(rng):
    disc, u = hetero(rng, (3, 2, 1))
    p = FVParams.from_discretization(disc, u)
    with pytest.raises(ValueError):
        transmission_from_params(p, [1.0], method="sensitivity", checkpoint=2)
    with pytest.raises(ValueError):
        transmission_from_params(p, [1.0], method="reverse", checkpoint=0)


def _coreclad(nx=4):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_leads import coreclad_lead_disc

    return coreclad_lead_disc(nx=nx)


def _far_from_thresholds(blocks, lo, hi, n):
    """Energies far from channel thresholds of a diagonal-hop lead (|kappa_nu| = 2)."""
    t = blocks.diagonal_hop
    s_inv = 1 / np.sqrt(t)
    grid = np.linspace(lo, hi, 801)
    dist = []
    for e in grid:
        k = s_inv[:, None] * (blocks.h0 - e * np.eye(len(t))) * s_inv[None, :]
        dist.append(np.min(np.abs(np.abs(np.linalg.eigvalsh(k)) - 2.0)))
    dist = np.array(dist)
    out = []
    for _ in range(n):
        i = int(np.argmax(dist))
        out.append(float(grid[i]))
        dist = np.minimum(dist, 50 * np.abs(grid - grid[i]))
    return sorted(out)


def test_diag_hop_surface_gf_adjoint_fd():
    from diffnegf3d.adjoint import DiagHopSurfaceGF
    from diffnegf3d.leads import surface_gf_diag_hop_retarded

    disc, _ = _coreclad()
    blk = disc.left
    energies = _far_from_thresholds(blk, 0.5, 6.0, 3)
    h0 = torch.tensor(blk.h0, requires_grad=True)
    t = torch.tensor(blk.diagonal_hop, requires_grad=True)
    e_t = torch.tensor(energies)
    g = DiagHopSurfaceGF.apply(h0, t, e_t)
    for k, e in enumerate(energies):
        # torch vs NumPy LAPACK eigh differ at roundoff level (observed <= 5e-11 absolute)
        np.testing.assert_allclose(
            g[k].detach().numpy(), surface_gf_diag_hop_retarded(e, blk.h0, blk.diagonal_hop)[0], atol=1e-9
        )
    rng = np.random.default_rng(1)
    w = torch.tensor(rng.standard_normal(g.shape) + 1j * rng.standard_normal(g.shape))

    def loss(hh, tt):
        return torch.real((DiagHopSurfaceGF.apply(hh, tt, e_t) * w.conj()).sum())

    gh, gt = torch.autograd.grad(loss(h0, t), [h0, t])
    d = torch.tensor(rng.standard_normal(h0.shape))
    d = 0.5 * (d + d.T)
    dt = torch.tensor(rng.standard_normal(t.shape))
    hs = 1e-6
    with torch.no_grad():
        fh = (loss(h0 + hs * d, t) - loss(h0 - hs * d, t)) / (2 * hs)
        ft = (loss(h0, t + hs * dt) - loss(h0, t - hs * dt)) / (2 * hs)
    assert float((gh * d).sum()) == pytest.approx(float(fh), rel=1e-6)
    assert float((gt * dt).sum()) == pytest.approx(float(ft), rel=1e-6)


def test_coreclad_device_all_parameters_fd():
    """Transverse-varying lead x-mass: full differentiable path (incl. lead mx array) vs FD."""
    rng = np.random.default_rng(7)
    disc, u = _coreclad(nx=4)
    u = u + 0.05 * rng.random(u.shape) * (u == 0)
    p = FVParams.from_discretization(disc, u)
    assert p.left.mx.ndim == 2
    energies = _far_from_thresholds(disc.left, 1.0, 5.0, 2)
    w = np.array([1.0, 0.7])
    t = transmission_from_params(p, energies, eta_lead=1e-10, method="sensitivity")
    np.testing.assert_allclose(
        t.detach().numpy(), transmission_dense(disc, u, energies, eta_lead=1e-10).transmission, atol=1e-10
    )
    g = grads(t, torch.tensor(w), p.leaves())
    t_auto = transmission_from_params(p, energies, eta_lead=1e-10, method="autograd")
    g_auto = grads(t_auto, torch.tensor(w), p.leaves())
    for k in g:
        assert float((g[k] - g_auto[k]).abs().max()) < 1e-11 * max(1.0, float(g_auto[k].abs().max())), k

    def objective():
        d, uu = to_discretization(p)
        return float(np.sum(w * transmission_dense(d, uu, energies, eta_lead=1e-10).transmission))

    for name, leaf in p.leaves().items():
        direction = torch.tensor(rng.standard_normal(leaf.shape))
        direction /= direction.norm()
        h = 1e-5 * max(1.0, float(leaf.detach().abs().max()))

        def shifted(s, leaf=leaf, direction=direction):
            with torch.no_grad():
                leaf.add_(s * direction)
            val = objective()
            with torch.no_grad():
                leaf.sub_(s * direction)
            return val

        fd = (4 * (shifted(h / 2) - shifted(-h / 2)) / h - (shifted(h) - shifted(-h)) / (2 * h)) / 3
        assert float((g[name] * direction).sum()) == pytest.approx(fd, rel=1e-5, abs=1e-8), name
