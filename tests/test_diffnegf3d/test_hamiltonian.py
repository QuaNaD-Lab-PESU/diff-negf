"""Generalised FV Hamiltonian: structure, stencil, normalisation, reductions."""

import numpy as np
import pytest
import scipy.linalg as sla

from diffnegf3d import (
    HBAR2_OVER_2M0,
    CartesianFVMesh,
    EffectiveMassField,
    FVDiscretization,
    LeadSpec,
    face_conductance,
)


def random_device(rng, shape=(4, 3, 3), by="dirichlet", bz="neumann", bx="open"):
    nx, ny, nz = shape
    mesh = CartesianFVMesh(
        0.4 + rng.random(nx),
        0.5 + rng.random(ny),
        0.5 + rng.random(nz),
        boundary_y=by,
        boundary_z=bz,
        boundary_x=bx,
    )
    mass = EffectiveMassField(
        0.05 + 0.1 * rng.random(shape), 0.05 + 0.1 * rng.random(shape), 0.05 + 0.1 * rng.random(shape)
    )
    leads = {}
    if bx == "open":
        leads = dict(
            left_lead=LeadSpec(0.7, 0.067, 0.08 + 0.02 * rng.random((ny, nz)), 0.09, 0.0),
            right_lead=LeadSpec(0.5, 0.1, 0.067, 0.07, 0.02 * rng.random((ny, nz))),
        )
    return FVDiscretization(mesh, mass, **leads)


@pytest.mark.parametrize("by,bz", [("dirichlet", "dirichlet"), ("neumann", "dirichlet"), ("neumann", "neumann")])
@pytest.mark.parametrize("bx", ["open", "dirichlet", "neumann"])
def test_hermitian_and_real_symmetric(rng, by, bz, bx):
    disc = random_device(rng, by=by, bz=bz, bx=bx)
    u = 0.3 * rng.standard_normal(disc.mesh.shape)
    h = disc.hamiltonian(u).toarray()
    assert np.isrealobj(h)
    np.testing.assert_allclose(h, h.T, atol=1e-14, rtol=0)
    k = disc.stiffness.toarray()
    np.testing.assert_allclose(k, k.T, atol=1e-14, rtol=0)
    # K is positive semidefinite (sum of squared face differences + walls)
    assert np.linalg.eigvalsh(k).min() > -1e-12


def test_sparsity_pattern_has_no_row_wrap(rng):
    disc = random_device(rng, shape=(3, 4, 3), by="neumann", bz="neumann")
    mesh = disc.mesh
    h = disc.hamiltonian(0.0).toarray()
    expected = np.zeros_like(h, dtype=bool)
    for i in range(mesh.nx):
        for j in range(mesh.ny):
            for k in range(mesh.nz):
                p = mesh.global_index(i, j, k)
                expected[p, p] = True
                for di, dj, dk in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]:
                    a, b, c = i + di, j + dj, k + dk
                    if 0 <= a < mesh.nx and 0 <= b < mesh.ny and 0 <= c < mesh.nz:
                        expected[p, mesh.global_index(a, b, c)] = True
    np.testing.assert_array_equal(h != 0, expected)


def test_offdiagonal_entries_follow_face_formula(rng):
    disc = random_device(rng)
    mesh, mass = disc.mesh, disc.mass
    h = disc.hamiltonian(0.0).toarray()
    v = mesh.volumes()
    gx, gy, gz = mass.gamma("x"), mass.gamma("y"), mass.gamma("z")
    i, j, k = 1, 1, 1
    p = mesh.global_index(i, j, k)
    # +x neighbour
    q = mesh.global_index(i + 1, j, k)
    tau = face_conductance(mesh.dy[j] * mesh.dz[k], mesh.dx[i] / 2, gx[i, j, k], mesh.dx[i + 1] / 2, gx[i + 1, j, k])
    assert h[p, q] == pytest.approx(-tau / np.sqrt(v[i, j, k] * v[i + 1, j, k]), rel=1e-13)
    # +y neighbour
    q = mesh.global_index(i, j + 1, k)
    tau = face_conductance(mesh.dx[i] * mesh.dz[k], mesh.dy[j] / 2, gy[i, j, k], mesh.dy[j + 1] / 2, gy[i, j + 1, k])
    assert h[p, q] == pytest.approx(-tau / np.sqrt(v[i, j, k] * v[i, j + 1, k]), rel=1e-13)
    # -z neighbour
    q = mesh.global_index(i, j, k - 1)
    tau = face_conductance(mesh.dx[i] * mesh.dy[j], mesh.dz[k] / 2, gz[i, j, k], mesh.dz[k - 1] / 2, gz[i, j, k - 1])
    assert h[p, q] == pytest.approx(-tau / np.sqrt(v[i, j, k] * v[i, j, k - 1]), rel=1e-13)


def test_harmonic_mean_for_equal_half_cells():
    tau = face_conductance(2.0, 0.5, 1.0, 0.5, 3.0)
    assert tau == pytest.approx(2.0 * (2 * 1.0 * 3.0 / (1.0 + 3.0)) / 1.0)


def test_uniform_seven_point_stencil():
    shape, h_ = (4, 4, 3), (0.5, 0.7, 0.9)
    m_ = (0.067, 0.1, 0.2)
    mesh = CartesianFVMesh.uniform(shape, h_, boundary_y="dirichlet", boundary_z="dirichlet")
    lead = LeadSpec(h_[0], *m_)
    disc = FVDiscretization(mesh, EffectiveMassField.constant(shape, m_), lead, lead)
    t = [HBAR2_OVER_2M0 / (m * a * a) for m, a in zip(m_, h_, strict=True)]
    h = disc.hamiltonian(0.0).toarray()
    # interior cell: 2tx + 2ty + 2tz, neighbours -t
    p = mesh.global_index(1, 1, 1)
    assert h[p, p] == pytest.approx(2 * sum(t), rel=1e-13)
    assert h[p, mesh.global_index(2, 1, 1)] == pytest.approx(-t[0], rel=1e-13)
    assert h[p, mesh.global_index(1, 2, 1)] == pytest.approx(-t[1], rel=1e-13)
    assert h[p, mesh.global_index(1, 1, 2)] == pytest.approx(-t[2], rel=1e-13)
    # Dirichlet wall cell (j=0) gets t (inner face) + 2t (wall face) = 3t in y
    p = mesh.global_index(1, 0, 1)
    assert h[p, p] == pytest.approx(2 * t[0] + 3 * t[1] + 2 * t[2], rel=1e-13)
    np.testing.assert_allclose(disc.coupling, -t[0])


def test_contact_face_counted_once_uniform():
    """Matched uniform contact: terminal-slice x diagonal is 2 t_x, lead coupling -t_x."""
    shape, a, m = (3, 2, 2), 0.5, 0.067
    mesh = CartesianFVMesh.uniform(shape, a, boundary_y="neumann", boundary_z="neumann")
    lead = LeadSpec(a, m, m, m)
    disc = FVDiscretization(mesh, EffectiveMassField.constant(shape, m), lead, lead)
    tx = HBAR2_OVER_2M0 / (m * a * a)
    # Neumann transverse with uniform cells: transverse part of the diagonal is 2ty per
    # interior face count; subtract it with a closed-x copy that has no contacts
    closed = FVDiscretization(
        CartesianFVMesh.uniform(shape, a, boundary_y="neumann", boundary_z="neumann", boundary_x="neumann"),
        EffectiveMassField.constant(shape, m),
    )
    d_open = np.diag(disc.kinetic_blocks[0])
    d_closed = np.diag(closed.kinetic_blocks[0])  # one internal x face only -> tx
    np.testing.assert_allclose(d_open - d_closed, tx, rtol=1e-13)  # contact adds exactly one tx
    np.testing.assert_allclose(np.diag(disc.kinetic_blocks[0]) - np.diag(disc.kinetic_blocks[1]), 0, atol=1e-12)
    np.testing.assert_allclose(disc.left.w, -tx, rtol=1e-13)
    np.testing.assert_allclose(disc.left.delta, 0.0, atol=1e-12)


def test_contact_face_nonuniform_mismatched(rng):
    disc = random_device(rng)
    mesh, mass = disc.mesh, disc.mass
    lres = disc.left_lead.resolve(mesh.ny, mesh.nz)
    j, k = 1, 2
    area = mesh.dy[j] * mesh.dz[k]
    g0 = mass.gamma("x")[0, j, k]
    tau_c = face_conductance(area, mesh.dx[0] / 2, g0, disc.left_lead.dx / 2, HBAR2_OVER_2M0 / lres["mx"][j, k])
    tau_i = face_conductance(area, mesh.dx[0] / 2, g0, mesh.dx[1] / 2, mass.gamma("x")[1, j, k])
    closed = FVDiscretization(
        CartesianFVMesh(
            mesh.dx, mesh.dy, mesh.dz, boundary_y=mesh.boundary_y, boundary_z=mesh.boundary_z, boundary_x="neumann"
        ),
        mass,
    )
    r = mesh.transverse_index(j, k)
    v = mesh.volumes()[0, j, k]
    xdiag = disc.kinetic_blocks[0][r, r] - closed.kinetic_blocks[0][r, r] + tau_i / v
    assert xdiag == pytest.approx((tau_i + tau_c) / v, rel=1e-12)
    vl = disc.left_lead.dx * area
    assert disc.left.w[r] == pytest.approx(-tau_c / np.sqrt(v * vl), rel=1e-13)


def test_volume_normalisation_generalised_eigenproblem(rng):
    disc = random_device(rng, shape=(3, 3, 2), bx="dirichlet")
    u = 0.2 * rng.random(disc.mesh.shape)
    e_gen = sla.eigh(disc.fv_matrix(u).toarray(), disc.overlap().toarray(), eigvals_only=True)
    e_h = np.linalg.eigvalsh(disc.hamiltonian(u).toarray())
    np.testing.assert_allclose(e_gen, e_h, rtol=1e-11, atol=1e-12)


def test_1d_reduction_neumann_matches_upstream_chain():
    a, m = 0.1, 0.067
    u = np.array([0.02, 0.03, 0.04, 0.01, 0.0])
    mesh = CartesianFVMesh.uniform((5, 1, 1), (a, 0.37, 2.1), boundary_y="neumann", boundary_z="neumann")
    lead = LeadSpec(a, m, 0.3, 0.4)
    disc = FVDiscretization(mesh, EffectiveMassField(np.full((5, 1, 1), m), 0.3, 0.4), lead, lead)
    t0 = HBAR2_OVER_2M0 / (m * a * a)
    expected = np.diag(2 * t0 + u) - t0 * (np.eye(5, k=1) + np.eye(5, k=-1))
    np.testing.assert_allclose(disc.hamiltonian(u.reshape(5, 1, 1)).toarray(), expected, rtol=1e-13)


def test_separable_kronecker_structure(rng):
    """mx = mx(x), (my,mz) = f(y,z): H = Hx (x) I + I (x) Hperp exactly, nonuniform mesh."""
    nx, ny, nz = 4, 3, 2
    mesh = CartesianFVMesh(
        0.4 + rng.random(nx),
        0.5 + rng.random(ny),
        0.5 + rng.random(nz),
        boundary_y="dirichlet",
        boundary_z="neumann",
        boundary_x="dirichlet",
    )
    mx = np.broadcast_to((0.05 + 0.1 * rng.random(nx))[:, None, None], mesh.shape)
    myz = 0.05 + 0.1 * rng.random((2, ny, nz))
    mass = EffectiveMassField(mx, np.broadcast_to(myz[0], mesh.shape), np.broadcast_to(myz[1], mesh.shape))
    disc = FVDiscretization(mesh, mass)
    hx = (
        FVDiscretization(
            CartesianFVMesh(mesh.dx, [1.0], [1.0], boundary_y="neumann", boundary_z="neumann", boundary_x="dirichlet"),
            EffectiveMassField(mx[:, :1, :1], 1.0, 1.0),
        )
        .hamiltonian(0.0)
        .toarray()
    )
    hp = (
        FVDiscretization(
            CartesianFVMesh(
                [0.77], mesh.dy, mesh.dz, boundary_y="dirichlet", boundary_z="neumann", boundary_x="neumann"
            ),
            EffectiveMassField(1.0, myz[0][None], myz[1][None]),
        )
        .hamiltonian(0.0)
        .toarray()
    )
    expected = np.kron(hx, np.eye(ny * nz)) + np.kron(np.eye(nx), hp)
    np.testing.assert_allclose(disc.hamiltonian(0.0).toarray(), expected, rtol=1e-12, atol=1e-12)


def test_input_validation(rng):
    mesh = CartesianFVMesh.uniform((2, 1, 1))
    mass = EffectiveMassField.constant((2, 1, 1))
    with pytest.raises(ValueError):
        FVDiscretization(mesh, mass)  # open without leads
    with pytest.raises(ValueError):
        FVDiscretization(mesh, EffectiveMassField.constant((3, 1, 1)), LeadSpec(1.0), LeadSpec(1.0))
    disc = FVDiscretization(mesh, mass, LeadSpec(1.0), LeadSpec(1.0))
    with pytest.raises(ValueError):
        disc.hamiltonian(np.zeros((3, 1, 1)))
    with pytest.raises(ValueError):
        disc.hamiltonian(np.full((2, 1, 1), np.inf))
