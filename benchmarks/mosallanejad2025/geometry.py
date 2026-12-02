"""Geometry and material model for Mosallanejad, Chiu & Dou, J. Phys.: Condens. Matter 37,
265301 (2025), arXiv:2504.05788 ("space-averaged NEGF in 3D").

Stated in the paper (Sec. 3):
* Si core 2x2 nm^2 in yz, SiO2 cladding 2 nm thick; transport along x.
* Si [100] along z: m*_z = 0.9, m*_x = m*_y = 0.2; SiO2 isotropic 0.5; band offset 3.1 eV.
* Example 1: wire from 0 to 12 nm, 40 grid spaces along x, 900 cross-section cells, zero Dirichlet on
  the four transverse faces, open x faces.
* Example 2: two 0.5 nm SiO2 separator layers (full yz slabs), 2 nm wires on each side, 2 nm dot,
  x grid 0.125 nm "in the area between the two barriers".

Inferred here (NOT stated; recorded as assumptions):
* A1: the cladding surrounds the core on all four sides, giving a 6x6 nm cross-section; 900 cells = 30x30.
* A2: the cross-section mesh is either uniform (0.2 nm) or nonuniform (both are run). The paper's
  Fig. 3(a) shows "boundary dots" only, so the cell distribution is unknown.
* A3: leads are semi-infinite copies of the core-clad wire.
* A4 (Ex. 2): wires use dx = 0.25 nm; barrier+dot+barrier use 0.125 nm.
* A5 (Ex. 2): the "isolated 0DEG" for the bound states is the 2x2x2 nm Si dot inside a 6x6x6 nm
  SiO2 box with Dirichlet walls. This gives the x/y degeneracy E4 = E5 reported in the paper.
* eta is not stated in the paper; we use eta_device = 0 with exact retarded leads (E + i0+).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from diffnegf3d import CartesianFVMesh, EffectiveMassField, FVDiscretization, LeadSpec  # noqa: E402

SI = {"mx": 0.2, "my": 0.2, "mz": 0.9, "u": 0.0}
OX = {"mx": 0.5, "my": 0.5, "mz": 0.5, "u": 3.1}
WIDTH = 6.0  # nm (assumption A1)
CORE_LO, CORE_HI = 2.0, 4.0

# Values printed in the paper's figures (pdftotext of arXiv:2504.05788v1, Figs. 3(c), 4(c), 4(d))
PAPER_EX1_MODES = [0.33, 0.59, 1.02, 1.10, 1.36, 1.60, 1.79]  # 2D FE cross-section modes (eV)
PAPER_EX2_BOUND = [0.57, 0.84, 1.28, 1.33, 1.33, 1.60]  # 3D FE dot bound states (eV)
PAPER_EX2_PEAKS = [0.549, 0.806, 1.221, 1.280, 1.290, 1.540, 1.551]  # FV-NEGF resonance peaks (eV)


def widths_uniform(n: int) -> np.ndarray:
    return np.full(n, WIDTH / n)


def widths_graded(n_core: int, n_clad: int) -> np.ndarray:
    """Core cells of 2/n_core nm; each 2 nm cladding layer with n_clad cells."""
    clad = np.full(n_clad, 2.0 / n_clad)
    return np.concatenate([clad, np.full(n_core, 2.0 / n_core), clad])


def widths_interface_graded() -> np.ndarray:
    """30 cells/direction (900 total): core 20 x 0.1 nm; each 2 nm cladding layer graded
    (0.05, 0.1, 0.25, 0.6, 1.0 nm from the interface outward)."""
    clad_out = np.array([1.0, 0.6, 0.25, 0.1, 0.05])
    return np.concatenate([clad_out, np.full(20, 0.1), clad_out[::-1]])


def cross_section_fields(wy: np.ndarray, wz: np.ndarray) -> dict:
    """Cell-centred (Ny, Nz) material fields of the core-clad cross-section."""
    cy = np.cumsum(wy) - wy / 2
    cz = np.cumsum(wz) - wz / 2
    core = ((cy > CORE_LO) & (cy < CORE_HI))[:, None] & ((cz > CORE_LO) & (cz < CORE_HI))[None, :]
    return {k: np.where(core, SI[k], OX[k]) for k in ("mx", "my", "mz", "u")}


def lead_spec(wy, wz, dx: float) -> LeadSpec:
    f = cross_section_fields(wy, wz)
    return LeadSpec(dx, f["mx"], f["my"], f["mz"], f["u"])


def device(dx: np.ndarray, wy: np.ndarray, wz: np.ndarray, barrier_mask: np.ndarray | None = None):
    """Core-clad wire along x; slices with ``barrier_mask[i]`` are full SiO2 slabs."""
    f = cross_section_fields(wy, wz)
    nx = len(dx)
    fields = {k: np.broadcast_to(v, (nx, *v.shape)).copy() for k, v in f.items()}
    if barrier_mask is not None:
        for k in fields:
            fields[k][barrier_mask] = OX[k]
    mesh = CartesianFVMesh(dx, wy, wz, boundary_y="dirichlet", boundary_z="dirichlet")
    mass = EffectiveMassField(fields["mx"], fields["my"], fields["mz"])
    disc = FVDiscretization(mesh, mass, lead_spec(wy, wz, dx[0]), lead_spec(wy, wz, dx[-1]))
    return disc, fields["u"]


def ex1_device(wy, wz):
    return device(np.full(40, 12.0 / 40), wy, wz)


def ex2_x_mesh(h_wire: float = 0.25, h_fine: float = 0.125):
    """Wire 2 nm | SiO2 0.5 | dot 2 | SiO2 0.5 | wire 2 (assumption A4 for h_wire)."""
    segs = [(2.0, h_wire, False), (0.5, h_fine, True), (2.0, h_fine, False), (0.5, h_fine, True), (2.0, h_wire, False)]
    dx, mask = [], []
    for length, h, barrier in segs:
        n = int(round(length / h))
        dx += [length / n] * n
        mask += [barrier] * n
    return np.array(dx), np.array(mask)


def ex2_device(wy, wz, h_wire=0.25, h_fine=0.125):
    dx, mask = ex2_x_mesh(h_wire, h_fine)
    return device(dx, wy, wz, mask)
