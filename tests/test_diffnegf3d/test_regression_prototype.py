"""Regression: the generalised FV code must reproduce the original prototype exactly
in its domain (uniform mesh, constant diagonal mass, matched leads), and the
prototype's own verification suite must keep passing unchanged."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

# The original single-file prototype is not part of the public release (no licence assigned).
# If research/prototype_3d/ is present, these regression tests run; otherwise they are skipped.
proto = pytest.importorskip("diff_negf_3d")
proto_verify = pytest.importorskip("verify_prototype")

from diffnegf3d import CartesianFVMesh, EffectiveMassField, FVDiscretization, LeadSpec  # noqa: E402
from diffnegf3d.dense import device_matrix, self_energies, transmission_dense  # noqa: E402

CASES = [
    ((4, 3, 3), "dirichlet", "dirichlet", (1.0, 1.0, 1.0), (0.067, 0.067, 0.067)),
    ((2, 1, 1), "neumann", "neumann", (0.5, 1.0, 1.0), (0.067, 0.067, 0.067)),
    ((3, 2, 1), "dirichlet", "neumann", (0.7, 0.9, 1.3), (0.067, 0.1, 0.2)),
    ((5, 2, 3), "neumann", "dirichlet", (1.0, 0.8, 0.6), (0.08, 0.067, 0.1)),
    ((3, 2, 2), "dirichlet", "dirichlet", (0.4, 0.5, 0.6), (0.2, 0.1, 0.067)),
]


def build_pair(shape, by, bz, spacing, masses, eta, lead_u=0.0):
    p = proto.UniformFV3DModel(
        shape=shape,
        spacing_nm=spacing,
        mass_rel=masses,
        boundary_y=by,
        boundary_z=bz,
        lead_potential_ev=lead_u,
        eta_ev=eta,
    )
    mesh = CartesianFVMesh.uniform(shape, spacing, boundary_y=by, boundary_z=bz)
    lead = LeadSpec(spacing[0], *masses, potential=lead_u)
    d = FVDiscretization(mesh, EffectiveMassField.constant(shape, masses), lead, lead)
    return p, d


@pytest.mark.parametrize("shape,by,bz,spacing,masses", CASES)
def test_blocks_match_prototype(shape, by, bz, spacing, masses, rng):
    p, d = build_pair(shape, by, bz, spacing, masses, 1e-3)
    u = 0.05 * rng.random(shape)
    hb, bb = p.build_slice_blocks(torch.tensor(u))
    blocks, coupling = d.slice_blocks(u)
    for i in range(shape[0]):
        np.testing.assert_allclose(blocks[i], hb[i].real.numpy(), rtol=0, atol=1e-13)
        assert np.abs(hb[i].imag.numpy()).max() == 0
    for i in range(shape[0] - 1):
        np.testing.assert_allclose(np.diag(coupling[i]), bb[i].real.numpy(), rtol=0, atol=1e-14)
    np.testing.assert_allclose(d.left.h0, p.hlead, atol=1e-13)
    np.testing.assert_allclose(d.left.hop, p.hopping, atol=1e-14)


@pytest.mark.parametrize("shape,by,bz,spacing,masses", CASES)
def test_self_energy_and_transmission_match_prototype(shape, by, bz, spacing, masses, rng):
    eta = 1e-3
    p, d = build_pair(shape, by, bz, spacing, masses, eta, lead_u=0.01)
    u = 0.06 * rng.random(shape)
    ut = torch.tensor(u)
    for e in [0.3, 0.9, 1.4]:
        sig_p = p.lead_data(e)[0].numpy()
        sl, sr = self_energies(d, e, eta)
        np.testing.assert_allclose(sl.sigma, sig_p, atol=1e-11)
        np.testing.assert_allclose(sr.sigma, sig_p, atol=1e-11)
        # Same eta in device and leads as the prototype -> same dense A and same T.
        a_new = device_matrix(d, u, e, sl, sr, eta_device=eta)
        dp, bp, _, _ = p._d_blocks(ut, e)
        a_old = proto._assemble_dense_a(dp, bp).numpy()
        np.testing.assert_allclose(a_new, a_old, atol=1e-11)
        t_new = transmission_dense(d, u, [e], eta_device=eta, eta_lead=eta).transmission[0]
        t_old = proto.dense_transmission_torch(ut, e, p).item()
        t_rgf = proto.rgf_transmission_torch(ut, e, p).item()
        assert t_new == pytest.approx(t_old, abs=1e-11)
        assert t_new == pytest.approx(t_rgf, abs=1e-11)


def test_prototype_verification_suite_still_passes():
    torch.set_default_dtype(torch.float64)
    proto_verify.test_hermiticity_and_1d_reduction()
    proto_verify.test_lead_surface()
    proto_verify.test_dense_vs_rgf()
    proto_verify.test_gradient_agreement()
