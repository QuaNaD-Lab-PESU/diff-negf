"""Regression tests for the Mosallanejad 2025 benchmark geometry (benchmarks/mosallanejad2025)."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "mosallanejad2025"))
import geometry as G  # noqa: E402

from diffnegf3d.symmetry import check_sectors, parity_sectors  # noqa: E402


@pytest.mark.parametrize("widths", [G.widths_uniform(30), G.widths_interface_graded(), G.widths_graded(20, 5)])
def test_cross_section_meshes(widths):
    assert len(widths) == 30 and widths.sum() == pytest.approx(G.WIDTH)
    faces = np.concatenate([[0], np.cumsum(widths)])
    assert np.min(np.abs(faces - G.CORE_LO)) < 1e-12 and np.min(np.abs(faces - G.CORE_HI)) < 1e-12
    np.testing.assert_allclose(widths, widths[::-1])  # mirror symmetric
    f = G.cross_section_fields(widths, widths)
    core_area = np.sum(np.outer(widths, widths)[f["u"] == 0.0])
    assert core_area == pytest.approx(4.0)
    assert set(np.unique(f["mz"])) == {0.5, 0.9}


def test_ex2_layout_and_symmetry():
    dx, mask = G.ex2_x_mesh()
    assert dx.sum() == pytest.approx(7.0) and len(dx) == 40
    assert np.sum(dx[mask]) == pytest.approx(1.0)
    w = G.widths_uniform(10)  # coarse for speed
    disc, u = G.ex2_device(w, w)
    assert check_sectors(disc, u, parity_sectors(10, 10)) < 1e-12
    assert disc.left.diagonal_hop is not None and disc.left.scalar_hop is None


def test_isolated_dot_degeneracy_pattern_coarse():
    """Coarse FV dot (h = 0.4 nm): E4 = E5 (x/y equivalence), as reported in the paper. The full
    E6 = E7 pattern needs h <= 0.2 nm (a different state drops below it at 0.4 nm); it is verified
    in benchmarks/results/mosallanejad2025/ex2_bound_states.csv rather than here, to keep tests fast."""
    import eigen_references as ER

    ev = ER.fv_dot(15)
    assert abs(ev[3] - ev[4]) < 1e-8
    assert ev[2] < ev[3] - 1e-3  # E3 non-degenerate
