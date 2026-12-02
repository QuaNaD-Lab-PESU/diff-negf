"""The 3D mode-filter design model: differentiable material map == NumPy verification path."""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "inverse_design_3d"))
import mode_filter as MF  # noqa: E402

from diffnegf3d.torch_assembly import assemble  # noqa: E402


def test_design_assembly_matches_numpy_path():
    rng = np.random.default_rng(0)
    des = MF.Design(np.array([0.7]))
    theta = torch.tensor(rng.normal(0, 2, (12, MF.NY, MF.NZ)))
    with torch.no_grad():
        rho_d = des.rho_design(theta, 4.0)
        a = assemble(des.params(rho_d))
    disc, u = MF.disc_from_rho(MF.full_rho_np(rho_d.numpy()))
    blocks, coupling = disc.slice_blocks(u)
    np.testing.assert_allclose(a.hd.numpy(), np.stack(blocks), atol=1e-12)
    np.testing.assert_allclose(a.b.numpy(), coupling, atol=1e-12)
    np.testing.assert_allclose(a.left.h0.numpy(), disc.left.h0, atol=1e-12)


def test_projection_and_interpolation_limits():
    des = MF.Design(np.array([0.7]))
    theta = torch.tensor(MF.wire_theta(scale=30.0))
    rho = des.rho_design(theta, 64.0).numpy()
    core = np.broadcast_to(MF.coreclad_rho_slice(), rho.shape)
    # deep inside the core/cladding the projected design recovers pure Si / SiO2
    assert rho[core == 1].max() > 0.999 and rho[core == 0].min() < 0.001
    f = MF.rho_to_fields_np(np.array([0.0, 1.0]))
    assert f["mz"][1] == pytest.approx(0.9) and f["mz"][0] == pytest.approx(0.5) and f["u"][0] == pytest.approx(3.1)
