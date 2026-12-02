"""Generalised cell-centred finite-volume effective-mass discretisation.

Continuous operator::

    -div( diag(gx, gy, gz)(r) grad psi ) + U psi = E psi,   g_a = hbar^2/(2 m_a*)

Integrated over each control volume with two-point fluxes, this gives the
generalised problem ``(K + diag(U V)) psi = E S psi`` with ``S = diag(V)``.
Here ``K`` is the real symmetric stiffness matrix with

* interior face ``p|q`` normal to axis a: ``tau = A / (d_pf/g_a,p + d_qf/g_a,q)``,
  contributing ``+tau`` to ``K_pp, K_qq`` and ``-tau`` to ``K_pq, K_qp``;
* transverse Dirichlet wall: ``tau = g A / d_pf`` on the diagonal only;
* Neumann wall: no contribution;
* open x contact: ``tau_c = A / (d_dev/g_dev + d_lead/g_lead)`` on the diagonal
  (the lead side is eliminated later through the self-energy).

The Hermitian volume-normalised Hamiltonian is ``H = S^{-1/2} (K + D_U) S^{-1/2}``:

    H_pp = U_p + (sum of face coefficients of p)/V_p,   H_pq = -tau_pq/sqrt(V_p V_q).

Slicing along x gives block-tridiagonal ``H`` with dense/sparse ``M x M``
diagonal blocks and *diagonal* inter-slice blocks ``B_i = diag(b_i)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from ._fv_core import face_conductance, transverse_face_terms, wall_conductance
from .leads import LeadBlocks, LeadSpec, build_lead_blocks
from .materials import EffectiveMassField
from .mesh import CartesianFVMesh

__all__ = ["FVDiscretization", "face_conductance"]


@dataclass
class FVDiscretization:
    """Assembled FV operators for a mesh, a mass field and (optionally) two leads.

    Parameters
    ----------
    mesh:
        :class:`CartesianFVMesh`. With ``boundary_x="open"`` both leads are required.
    mass:
        :class:`EffectiveMassField` whose shape equals ``mesh.shape``.
    left_lead, right_lead:
        :class:`LeadSpec` objects for the open x contacts.

    Attributes (all in the normalised basis unless stated)
    ------------------------------------------------------
    stiffness: scipy CSR ``K`` (unnormalised, eV nm), N x N.
    volumes_flat: length-N cell volumes ``V_p`` (nm^3).
    kinetic: scipy CSR ``S^{-1/2} K S^{-1/2}`` (eV).
    kinetic_blocks: list of Nx dense ``M x M`` diagonal blocks of ``kinetic``.
    coupling: array (Nx-1, M); ``B_i = diag(coupling[i])`` couples slice i -> i+1.
    left, right: :class:`LeadBlocks` (``None`` for closed x boundaries).
    """

    mesh: CartesianFVMesh
    mass: EffectiveMassField
    left_lead: LeadSpec | None = None
    right_lead: LeadSpec | None = None

    stiffness: sp.csr_matrix = field(init=False, repr=False)
    volumes_flat: np.ndarray = field(init=False, repr=False)
    kinetic: sp.csr_matrix = field(init=False, repr=False)
    _kinetic_blocks: list[np.ndarray] | None = field(init=False, repr=False, default=None)
    coupling: np.ndarray = field(init=False, repr=False)
    left: LeadBlocks | None = field(init=False, repr=False, default=None)
    right: LeadBlocks | None = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        mesh = self.mesh
        if tuple(self.mass.shape) != mesh.shape:
            raise ValueError(f"mass shape {self.mass.shape} != mesh shape {mesh.shape}")
        if mesh.boundary_x == "open":
            if self.left_lead is None or self.right_lead is None:
                raise ValueError("boundary_x='open' requires left_lead and right_lead")
        elif self.left_lead is not None or self.right_lead is not None:
            raise ValueError("leads given but boundary_x is closed")
        self._assemble()

    # ------------------------------------------------------------------ helpers
    @property
    def hbar2_over_2m0(self) -> float:
        return self.mass.hbar2_over_2m0

    def _flat_slice(self, a: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.asarray(a).T).reshape(-1)

    # ----------------------------------------------------------------- assembly
    def _assemble(self) -> None:
        mesh, mass = self.mesh, self.mass
        nx, ny, nz, m = mesh.nx, mesh.ny, mesh.nz, mesh.m
        n = mesh.n
        dx, dy, dz = mesh.dx, mesh.dy, mesh.dz
        gx, gy, gz = mass.gamma("x"), mass.gamma("y"), mass.gamma("z")

        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        vals: list[np.ndarray] = []
        diag = np.zeros(n)

        def add_pair(p: np.ndarray, q: np.ndarray, tau: np.ndarray) -> None:
            rows.extend([p, q, p, q])
            cols.extend([p, q, q, p])
            vals.extend([tau, tau, -tau, -tau])

        # transverse faces, slice by slice
        for i in range(nx):
            p, q, tau, wall = transverse_face_terms(dx[i], dy, dz, gy[i], gz[i], mesh.boundary_y, mesh.boundary_z)
            off = i * m
            if p.size:
                add_pair(p + off, q + off, tau)
            diag[off : off + m] += wall

        # interior x faces
        area_x = self._flat_slice(dy[:, None] * dz[None, :])  # length M
        for i in range(nx - 1):
            tau = face_conductance(
                area_x,
                dx[i] / 2,
                self._flat_slice(gx[i]),
                dx[i + 1] / 2,
                self._flat_slice(gx[i + 1]),
            )
            r = np.arange(m)
            add_pair(i * m + r, (i + 1) * m + r, tau)

        # x boundaries
        vol = mesh.volumes()
        vterm_l = self._flat_slice(vol[0])
        vterm_r = self._flat_slice(vol[-1])
        if mesh.boundary_x == "open":
            lres = self.left_lead.resolve(ny, nz)
            rres = self.right_lead.resolve(ny, nz)
            h = self.hbar2_over_2m0
            tau_cl = face_conductance(
                area_x,
                dx[0] / 2,
                self._flat_slice(gx[0]),
                self.left_lead.dx / 2,
                self._flat_slice(h / lres["mx"]),
            )
            tau_cr = face_conductance(
                area_x,
                dx[-1] / 2,
                self._flat_slice(gx[-1]),
                self.right_lead.dx / 2,
                self._flat_slice(h / rres["mx"]),
            )
            diag[:m] += tau_cl
            diag[(nx - 1) * m :] += tau_cr
            self.left = build_lead_blocks(
                self.left_lead,
                "left",
                dy,
                dz,
                mesh.boundary_y,
                mesh.boundary_z,
                h,
                tau_cl,
                vterm_l,
            )
            self.right = build_lead_blocks(
                self.right_lead,
                "right",
                dy,
                dz,
                mesh.boundary_y,
                mesh.boundary_z,
                h,
                tau_cr,
                vterm_r,
            )
        elif mesh.boundary_x == "dirichlet":
            diag[:m] += wall_conductance(area_x, dx[0] / 2, self._flat_slice(gx[0]))
            diag[(nx - 1) * m :] += wall_conductance(area_x, dx[-1] / 2, self._flat_slice(gx[-1]))

        rows.append(np.arange(n))
        cols.append(np.arange(n))
        vals.append(diag)
        k = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
        k.sum_duplicates()
        self.stiffness = k

        self.volumes_flat = mesh.flatten(vol)
        dinv = sp.diags(1.0 / np.sqrt(self.volumes_flat))
        self.kinetic = (dinv @ k @ dinv).tocsr()

        self._kinetic_blocks = None  # dense M x M slice blocks are built lazily (see property)
        coupling = np.zeros((max(nx - 1, 0), m))
        for i in range(nx - 1):
            blk = self.kinetic[i * m : (i + 1) * m, (i + 1) * m : (i + 2) * m]
            d = blk.diagonal()
            offdiag = blk - sp.diags(d)
            if offdiag.count_nonzero():
                raise AssertionError("inter-slice block is not diagonal: mesh not orthogonal?")
            coupling[i] = d
        self.coupling = coupling

    @property
    def kinetic_blocks(self) -> list[np.ndarray]:
        """Dense ``M x M`` diagonal slice blocks of ``kinetic`` (built on first access).

        Lazy, so closed-box eigenproblems and sparse workflows with large ``M`` never allocate
        Nx dense ``M x M`` arrays.
        """
        if self._kinetic_blocks is None:
            m = self.mesh.m
            self._kinetic_blocks = [
                self.kinetic[i * m : (i + 1) * m, i * m : (i + 1) * m].toarray() for i in range(self.mesh.nx)
            ]
        return self._kinetic_blocks

    # ----------------------------------------------------------------- operators
    def _potential_flat(self, potential) -> np.ndarray:
        u = np.asarray(potential, dtype=np.float64)
        if u.ndim == 0:
            u = np.full(self.mesh.shape, float(u))
        if u.shape != self.mesh.shape:
            raise ValueError(f"potential shape {u.shape} != mesh shape {self.mesh.shape}")
        if not np.all(np.isfinite(u)):
            raise ValueError("potential must be finite")
        return self.mesh.flatten(u)

    def fv_matrix(self, potential=0.0) -> sp.csr_matrix:
        """Unnormalised ``H_FV = K + diag(U V)`` (pair with ``S = diag(V)``)."""
        u = self._potential_flat(potential)
        return (self.stiffness + sp.diags(u * self.volumes_flat)).tocsr()

    def overlap(self) -> sp.dia_matrix:
        return sp.diags(self.volumes_flat)

    def hamiltonian(self, potential=0.0) -> sp.csr_matrix:
        """Volume-normalised Hermitian ``H = S^{-1/2} H_FV S^{-1/2}`` (closed device)."""
        u = self._potential_flat(potential)
        return (self.kinetic + sp.diags(u)).tocsr()

    def slice_blocks(self, potential=0.0) -> tuple[list[np.ndarray], np.ndarray]:
        """Return ``([H_0..H_{Nx-1}], coupling)`` with ``B_i = diag(coupling[i])``."""
        u = self._potential_flat(potential)
        m = self.mesh.m
        blocks = [self.kinetic_blocks[i] + np.diag(u[i * m : (i + 1) * m]) for i in range(self.mesh.nx)]
        return blocks, self.coupling.copy()
