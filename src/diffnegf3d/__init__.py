"""diffnegf3d: generalised 3D finite-volume effective-mass NEGF building blocks.

Developed at the Quantum and Nano Devices Laboratory (QuaNaD), PES University (EC-Campus).

Contents:

* :class:`~diffnegf3d.mesh.CartesianFVMesh` -- nonuniform orthogonal cell-centred mesh.
* :class:`~diffnegf3d.materials.EffectiveMassField` -- spatially varying diagonal mass.
* :class:`~diffnegf3d.leads.LeadSpec` -- x-invariant semi-infinite lead description.
* :class:`~diffnegf3d.discretization.FVDiscretization` -- conservative two-point-flux
  assembly, volume normalisation, slice blocks and normalised contact couplings.
* :mod:`~diffnegf3d.leads` -- surface Green's functions (with mismatched-interface
  surface correction) and contact self-energies.
* :mod:`~diffnegf3d.dense` -- small-system dense NEGF reference (NumPy).

Conventions: transport axis x; arrays shaped ``(Nx, Ny, Nz)``; transverse index
``r = j + Ny*k``; global index ``p = i*M + r`` with ``M = Ny*Nz``.
"""

from . import metadata
from .discretization import FVDiscretization, face_conductance
from .leads import LeadSpec
from .materials import EffectiveMassField
from .mesh import CartesianFVMesh
from .units import HBAR2_OVER_2M0, HBAR2_OVER_2M0_UPSTREAM

__all__ = [
    "HBAR2_OVER_2M0",
    "HBAR2_OVER_2M0_UPSTREAM",
    "CartesianFVMesh",
    "EffectiveMassField",
    "LeadSpec",
    "FVDiscretization",
    "face_conductance",
    "metadata",
]
