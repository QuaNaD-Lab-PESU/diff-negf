"""Lead surface Green's functions, orientation, surface correction, self-energies."""

import numpy as np
import pytest

from diffnegf3d import CartesianFVMesh, EffectiveMassField, FVDiscretization, LeadSpec
from diffnegf3d.leads import contact_self_energy, surface_gf


def explicit_lead_surface(z, h0_surface, h0, hop, side, n_layers):
    """Surface block of a long *explicit* lead (dense inverse), increasing-x order.

    Independent of the decimation algorithm and of orientation conventions.
    ``hop = H_{l,l+1}``. Left lead: layers -L..-1, surface is the last block.
    Right lead: layers 0..L-1, surface is the first block.
    """
    m = h0.shape[0]
    n = n_layers * m
    h = np.zeros((n, n), dtype=np.complex128)
    for layer in range(n_layers):
        s = slice(layer * m, (layer + 1) * m)
        h[s, s] = h0
        if layer < n_layers - 1:
            s1 = slice((layer + 1) * m, (layer + 2) * m)
            h[s, s1] = hop
            h[s1, s] = hop.conj().T
    surf = slice(n - m, n) if side == "left" else slice(0, m)
    h[surf, surf] = h0_surface
    g = np.linalg.inv(z * np.eye(n) - h)
    return g[surf, surf]


@pytest.mark.parametrize("side", ["left", "right"])
def test_orientation_with_complex_hopping(rng, side):
    """A complex, non-Hermitian-symmetric hop distinguishes left from right leads."""
    h0 = np.array([[1.0, 0.3], [0.3, 1.4]])
    hop = np.array([[-0.5 * np.exp(0.7j), 0.1], [0.05j, -0.4]])
    z = complex(1.1, 0.08)
    alpha = hop.conj().T if side == "left" else hop
    g, info = surface_gf(z, h0, alpha)
    ref = explicit_lead_surface(z, h0, h0, hop, side, 400)
    np.testing.assert_allclose(g, ref, atol=1e-10)
    assert info["surface_residual"] < 1e-10
    # The wrong orientation gives a different answer.
    wrong = hop if side == "left" else hop.conj().T
    g_wrong, _ = surface_gf(z, h0, wrong)
    assert np.max(np.abs(g_wrong - ref)) > 1e-3


def mismatched_device():
    mesh = CartesianFVMesh([0.5, 0.4, 0.6], [0.8, 1.2], [1.0], boundary_y="dirichlet", boundary_z="neumann")
    mass = EffectiveMassField(np.full(mesh.shape, 0.067), 0.067, 0.067)
    # left lead: different mass and cell length -> tau_c != tau_LL
    left = LeadSpec(0.9, mx=0.12, my=np.array([[0.067], [0.09]]), mz=0.067, potential=0.01)
    right = LeadSpec(0.3, mx=0.05, my=0.067, mz=0.067, potential=0.0)
    return FVDiscretization(mesh, mass, left, right)


@pytest.mark.parametrize("side", ["left", "right"])
def test_surface_correction_matches_explicit_lead(side):
    """The mismatched surface layer must be corrected."""
    disc = mismatched_device()
    blocks = disc.left if side == "left" else disc.right
    assert np.max(np.abs(blocks.delta)) > 1e-2  # genuinely mismatched
    e, eta = 0.35, 0.05
    se = contact_self_energy(blocks, e, eta)
    g_ref = explicit_lead_surface(complex(e, eta), blocks.h0 + np.diag(blocks.delta), blocks.h0, blocks.hop, side, 1500)
    sigma_ref = blocks.w[:, None] * g_ref * blocks.w[None, :]
    np.testing.assert_allclose(se.sigma, sigma_ref, atol=1e-10)
    # The uncorrected periodic-surface formula is measurably wrong.
    se_bad = contact_self_energy(blocks, e, eta, apply_surface_correction=False)
    assert np.max(np.abs(se_bad.sigma - sigma_ref)) > 1e-3


def test_gamma_psd_and_sigma_retarded(rng):
    disc = mismatched_device()
    for e in np.linspace(-0.1, 3.0, 13):
        for blocks in (disc.left, disc.right):
            se = contact_self_energy(blocks, e, 1e-6)
            assert se.info["gamma_min_eig"] > -1e-10
            assert se.info["surface_residual"] < 1e-8
            # anti-Hermitian part of Sigma^r is -i Gamma/2 (negative semidefinite imag part)
            np.testing.assert_allclose(se.sigma - se.sigma.conj().T, -1j * se.gamma, atol=1e-12)


def test_analytic_1d_chain_self_energy():
    a, m = 0.25, 0.067
    mesh = CartesianFVMesh.uniform((2, 1, 1), a, boundary_y="neumann", boundary_z="neumann")
    lead = LeadSpec(a, m, m, m)
    disc = FVDiscretization(mesh, EffectiveMassField.constant(mesh.shape, m), lead, lead)
    t = disc.mass.hbar2_over_2m0 / (m * a * a)
    for e in [0.05, 0.4, 1.5 * t, 3.9 * t]:
        se = contact_self_energy(disc.left, e, 1e-10)
        k = np.arccos(1 - e / (2 * t))
        assert se.sigma[0, 0] == pytest.approx(-t * np.exp(1j * k), abs=1e-7 * t)
    # below the band: decaying evanescent branch, Gamma = 0
    e = -0.3
    se = contact_self_energy(disc.left, e, 1e-10)
    ca = 1 - e / (2 * t)
    assert se.sigma[0, 0].real == pytest.approx(-t * (ca - np.sqrt(ca * ca - 1)), rel=1e-7)
    assert abs(se.gamma[0, 0]) < 1e-8


def test_surface_gf_rejects_advanced_argument():
    with pytest.raises(ValueError):
        surface_gf(1.0 + 0j, np.eye(1), np.eye(1))


def uniform_mx_disc(rng, ny=4, nz=3):
    mesh = CartesianFVMesh(
        [0.5, 0.6], 0.6 + rng.random(ny), 0.6 + rng.random(nz), boundary_y="dirichlet", boundary_z="neumann"
    )
    mass = EffectiveMassField(np.full(mesh.shape, 0.067), 0.067, 0.08)
    lead = LeadSpec(0.5, 0.067, 0.05 + 0.1 * rng.random((ny, nz)), 0.08, 0.05 * rng.random((ny, nz)))
    return FVDiscretization(mesh, mass, lead, LeadSpec(0.7, 0.1, 0.067, 0.08, 0.02))


def test_mode_space_lead_matches_sancho_small_m(rng):
    """Exact mode-space surface GF vs decimation where decimation is well conditioned
    (moderate eta), plus self-consistency at tiny eta where decimation degrades."""
    disc = uniform_mx_disc(rng)
    for blocks in (disc.left, disc.right):
        assert blocks.scalar_hop is not None
        for e in np.linspace(-0.2, 6.0, 15):  # below, inside and above the lead bands
            a = contact_self_energy(blocks, e, 1e-2, method="sancho")
            b = contact_self_energy(blocks, e, 1e-2, method="modes")
            np.testing.assert_allclose(b.sigma, a.sigma, atol=1e-11)
            c = contact_self_energy(blocks, e, 1e-10, method="modes")
            assert c.info["surface_residual"] < 1e-11
            assert c.info["gamma_min_eig"] > -1e-12


def test_mode_space_needs_scalar_hop_and_auto_falls_back(rng):
    disc = mismatched_device()  # right lead has uniform mx -> modes; build a nonuniform-mx lead:
    mesh = CartesianFVMesh([0.5], [0.8, 1.2], [1.0], boundary_y="dirichlet", boundary_z="neumann")
    d2 = FVDiscretization(
        mesh,
        EffectiveMassField(np.full(mesh.shape, 0.067), 0.067, 0.067),
        LeadSpec(0.5, np.array([[0.067], [0.1]])),
        LeadSpec(0.5),
    )
    assert d2.left.scalar_hop is None and d2.right.scalar_hop is not None
    with pytest.raises(ValueError):
        contact_self_energy(d2.left, 0.3, 1e-6, method="modes")
    # auto: nonuniform lead x-mass -> exact diagonal-hop solver at small eta, decimation otherwise
    assert contact_self_energy(d2.left, 0.3, 1e-6).info["method_modes"] == 2.0
    assert contact_self_energy(d2.left, 0.3, 1e-3).info["method_modes"] == 0.0
    assert contact_self_energy(d2.right, 0.3, 1e-6).info["method_modes"] == 1.0
    assert disc.right.scalar_hop is not None


def test_sancho_large_cross_section_residual_warns():
    """Stage 2 finding: decimation loses accuracy for M=400 at small eta; it must warn."""
    mesh = CartesianFVMesh.uniform((1, 20, 20), (0.5, 1.0, 1.0))
    lead = LeadSpec(0.5)
    disc = FVDiscretization(mesh, EffectiveMassField.constant(mesh.shape, 0.067), lead, lead)
    with pytest.warns(RuntimeWarning, match="residual"):
        a = contact_self_energy(disc.left, 3.0, 1e-8, method="sancho")
    b = contact_self_energy(disc.left, 3.0, 1e-8, method="modes")
    assert b.info["surface_residual"] < 1e-11
    assert np.max(np.abs(a.sigma - b.sigma)) > 1e-7  # decimation error is real, not a false alarm


def coreclad_lead_disc(nx=2, ny=5, nz=5):
    """Small core-clad cross-section: Si-like core (0.2/0.2/0.9, U=0), oxide-like shell (0.5, U=3.1)."""
    mx = np.full((ny, nz), 0.5)
    mx[1:-1, 1:-1] = 0.2
    my = mx.copy()
    mz = mx.copy()
    mz[1:-1, 1:-1] = 0.9
    u = np.full((ny, nz), 3.1)
    u[1:-1, 1:-1] = 0.0
    mesh = CartesianFVMesh.uniform((nx, ny, nz), (0.3, 0.4, 0.4))
    b = lambda f: np.broadcast_to(f, mesh.shape).copy()  # noqa: E731
    mass = EffectiveMassField(b(mx), b(my), b(mz))
    lead = LeadSpec(0.3, mx, my, mz, u)
    return FVDiscretization(mesh, mass, lead, lead), b(u)


def test_diag_hop_lead_exact_and_matches_sancho_where_accurate():
    disc, _ = coreclad_lead_disc()
    blk = disc.left
    assert blk.scalar_hop is None and blk.diagonal_hop is not None
    for e in np.linspace(-0.5, 9.0, 23):
        b = contact_self_energy(blk, e, 1e-10, method="diagmodes")
        assert b.info["surface_residual"] < 1e-12
        assert b.info["gamma_min_eig"] > -1e-12
        with __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            a = contact_self_energy(blk, e, 1e-10, method="sancho")
        if a.info["surface_residual"] < 1e-9:  # compare only where decimation is itself accurate
            np.testing.assert_allclose(b.sigma, a.sigma, atol=1e-8)


def test_diag_hop_lead_equals_scalar_modes_for_uniform_mass(rng):
    disc = uniform_mx_disc(rng)
    for e in np.linspace(-0.2, 6.0, 9):
        a = contact_self_energy(disc.left, e, 1e-12, method="modes")
        b = contact_self_energy(disc.left, e, 1e-12, method="diagmodes")
        np.testing.assert_allclose(b.sigma, a.sigma, atol=1e-9)


def test_matched_coreclad_wire_transmission_is_integer_channel_count():
    from diffnegf3d.dense import transmission_dense

    disc, u = coreclad_lead_disc(nx=4)
    energies = np.linspace(0.2, 8.5, 40)
    res = transmission_dense(disc, u, energies, eta_lead=1e-12)
    n_open = np.array([contact_self_energy(disc.left, e, 1e-12).info["n_open_modes"] for e in energies])
    ok = np.abs(res.transmission - np.round(res.transmission)) < 1e-6
    # every energy away from a threshold gives an integer equal to the open-channel count
    assert ok.mean() > 0.9
    np.testing.assert_allclose(res.transmission[ok], n_open[ok], atol=1e-6)
    assert n_open.max() >= 10
