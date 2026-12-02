"""Mesh, material and indexing conventions."""

import numpy as np
import pytest

from diffnegf3d import CartesianFVMesh, EffectiveMassField


def test_flatten_convention_matches_spec(rng):
    mesh = CartesianFVMesh.uniform((3, 4, 2))
    f = rng.random(mesh.shape)
    v = mesh.flatten(f)
    for i in range(3):
        for j in range(4):
            for k in range(2):
                assert v[i * 8 + j + 4 * k] == f[i, j, k]
                assert mesh.global_index(i, j, k) == i * 8 + j + 4 * k
    np.testing.assert_array_equal(mesh.unflatten(v), f)
    s = rng.random((4, 2))
    np.testing.assert_array_equal(mesh.unflatten_slice(mesh.flatten_slice(s)), s)


def test_from_faces_and_volumes():
    mesh = CartesianFVMesh.from_faces([0, 1, 3], [0, 0.5], [0, 2, 2.5])
    np.testing.assert_allclose(mesh.dx, [1, 2])
    np.testing.assert_allclose(mesh.volumes()[1, 0, 1], 2 * 0.5 * 0.5)
    np.testing.assert_allclose(mesh.x_centers(), [0.5, 2.0])


@pytest.mark.parametrize(
    "kw",
    [
        dict(dx=[1, -1], dy=[1], dz=[1]),
        dict(dx=[1, np.nan], dy=[1], dz=[1]),
        dict(dx=[], dy=[1], dz=[1]),
        dict(dx=[1], dy=[1], dz=[1], boundary_y="periodic"),
        dict(dx=[1], dy=[1], dz=[1], boundary_x="robin"),
    ],
)
def test_mesh_validation(kw):
    with pytest.raises(ValueError):
        CartesianFVMesh(**kw)


def test_mass_validation_and_gamma():
    with pytest.raises(ValueError):
        EffectiveMassField(np.ones((2, 1, 1)), -1.0, 1.0)
    m = EffectiveMassField.constant((2, 1, 1), (0.067, 0.1, 0.2))
    np.testing.assert_allclose(m.gamma("y"), m.hbar2_over_2m0 / 0.1)
