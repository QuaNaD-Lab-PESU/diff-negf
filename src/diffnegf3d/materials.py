"""Spatially varying diagonal effective-mass fields."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .units import HBAR2_OVER_2M0

MassSpec = float | tuple[float, float, float]


def _positive_field(values, shape, name: str) -> np.ndarray:
    arr = np.array(np.broadcast_to(np.asarray(values, dtype=np.float64), shape))
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must be finite and strictly positive")
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class EffectiveMassField:
    """Diagonal effective-mass tensor ``diag(mx, my, mz)(r)`` in units of m0.

    Each component is a cell-centred array with the mesh shape ``(Nx,Ny,Nz)``;
    scalars broadcast. Off-diagonal tensors are out of scope: the two-point flux
    discretisation assumes principal axes aligned with the mesh.
    """

    mx: np.ndarray
    my: np.ndarray
    mz: np.ndarray
    hbar2_over_2m0: float = HBAR2_OVER_2M0

    def __post_init__(self) -> None:
        mx = np.asarray(self.mx, dtype=np.float64)
        shape = np.broadcast_shapes(mx.shape, np.shape(self.my), np.shape(self.mz))
        object.__setattr__(self, "mx", _positive_field(self.mx, shape, "mx"))
        object.__setattr__(self, "my", _positive_field(self.my, shape, "my"))
        object.__setattr__(self, "mz", _positive_field(self.mz, shape, "mz"))
        if not (np.isfinite(self.hbar2_over_2m0) and self.hbar2_over_2m0 > 0):
            raise ValueError("hbar2_over_2m0 must be positive")

    @classmethod
    def constant(cls, shape: tuple[int, int, int], mass_rel: MassSpec = 0.067, **kwargs) -> EffectiveMassField:
        m = np.broadcast_to(np.asarray(mass_rel, dtype=np.float64), (3,))
        return cls(np.full(shape, m[0]), np.full(shape, m[1]), np.full(shape, m[2]), **kwargs)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.mx.shape

    def gamma(self, axis: str) -> np.ndarray:
        """Kinetic coefficient ``hbar^2/(2 m_axis)`` (eV nm^2) per cell."""
        m = {"x": self.mx, "y": self.my, "z": self.mz}[axis]
        return self.hbar2_over_2m0 / m
