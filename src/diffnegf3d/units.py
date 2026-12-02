"""Physical constants and unit conventions for :mod:`diffnegf3d`.

Units used throughout the package
---------------------------------
* length: nm
* energy: eV
* effective mass: multiples of the free-electron mass ``m0``
* kinetic coefficient ``gamma = hbar^2 / (2 m*)``: eV nm^2
"""

from __future__ import annotations

#: hbar^2 / (2 m0) in eV nm^2 (CODATA-consistent value, as used by the 3D prototype).
HBAR2_OVER_2M0: float = 0.0380998212

#: The truncated value used by the upstream 1D solver (``src/negf_numpy.py``).
#: Use it only for bitwise-comparable regression tests against the upstream code.
HBAR2_OVER_2M0_UPSTREAM: float = 0.0380998
