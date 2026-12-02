"""Orthogonal, possibly nonuniform, cell-centred Cartesian finite-volume mesh."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

ArrayLike1D = Sequence[float] | np.ndarray

_TRANSVERSE_BCS = ("dirichlet", "neumann")
_X_BCS = ("open", "dirichlet", "neumann")


def _widths(values: ArrayLike1D, name: str) -> np.ndarray:
    arr = np.array(values, dtype=np.float64).reshape(-1)
    if arr.size < 1:
        raise ValueError(f"{name} must contain at least one cell width")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"{name} must contain finite, strictly positive widths (nm)")
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class CartesianFVMesh:
    """Cell-centred orthogonal mesh with cell widths ``dx[i], dy[j], dz[k]`` in nm.

    Parameters
    ----------
    dx, dy, dz:
        Cell widths along x (transport), y and z.
    boundary_y, boundary_z:
        Transverse wall condition: ``"dirichlet"`` (hard wall, psi=0 at the face)
        or ``"neumann"`` (zero normal flux).
    boundary_x:
        ``"open"`` (default; requires left/right leads) or a closed-box
        ``"dirichlet"`` / ``"neumann"`` condition, used for closed-system tests.

    Index convention
    ----------------
    ``r(j,k) = j + Ny*k`` (y fastest) and ``p(i,j,k) = i*M + r(j,k)``.
    """

    dx: ArrayLike1D
    dy: ArrayLike1D
    dz: ArrayLike1D
    boundary_y: str = "dirichlet"
    boundary_z: str = "dirichlet"
    boundary_x: str = "open"

    def __post_init__(self) -> None:
        object.__setattr__(self, "dx", _widths(self.dx, "dx"))
        object.__setattr__(self, "dy", _widths(self.dy, "dy"))
        object.__setattr__(self, "dz", _widths(self.dz, "dz"))
        if self.boundary_y not in _TRANSVERSE_BCS:
            raise ValueError(f"boundary_y must be one of {_TRANSVERSE_BCS}")
        if self.boundary_z not in _TRANSVERSE_BCS:
            raise ValueError(f"boundary_z must be one of {_TRANSVERSE_BCS}")
        if self.boundary_x not in _X_BCS:
            raise ValueError(f"boundary_x must be one of {_X_BCS}")

    # ------------------------------------------------------------------ factories
    @classmethod
    def uniform(
        cls,
        shape: tuple[int, int, int],
        spacing_nm: float | tuple[float, float, float] = 1.0,
        **kwargs,
    ) -> CartesianFVMesh:
        """Uniform mesh with ``shape=(Nx,Ny,Nz)`` and scalar or per-axis spacing."""
        if len(shape) != 3 or any(int(n) < 1 for n in shape):
            raise ValueError("shape must be (Nx, Ny, Nz) with positive entries")
        sp = np.broadcast_to(np.asarray(spacing_nm, dtype=np.float64), (3,))
        nx, ny, nz = (int(n) for n in shape)
        return cls(np.full(nx, sp[0]), np.full(ny, sp[1]), np.full(nz, sp[2]), **kwargs)

    @classmethod
    def from_faces(
        cls,
        x_faces: ArrayLike1D,
        y_faces: ArrayLike1D,
        z_faces: ArrayLike1D,
        **kwargs,
    ) -> CartesianFVMesh:
        """Mesh from strictly increasing face coordinates (nm)."""
        widths = []
        for name, faces in (("x_faces", x_faces), ("y_faces", y_faces), ("z_faces", z_faces)):
            f = np.asarray(faces, dtype=np.float64).reshape(-1)
            if f.size < 2:
                raise ValueError(f"{name} needs at least two face coordinates")
            widths.append(np.diff(f))
        return cls(*widths, **kwargs)

    # ---------------------------------------------------------------- dimensions
    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.dx.size, self.dy.size, self.dz.size)

    @property
    def nx(self) -> int:
        return self.dx.size

    @property
    def ny(self) -> int:
        return self.dy.size

    @property
    def nz(self) -> int:
        return self.dz.size

    @property
    def m(self) -> int:
        """Transverse block size ``M = Ny*Nz``."""
        return self.ny * self.nz

    @property
    def n(self) -> int:
        """Total number of cells ``N = Nx*M``."""
        return self.nx * self.m

    # ---------------------------------------------------------------- geometry
    def volumes(self) -> np.ndarray:
        """Cell volumes ``V[i,j,k] = dx[i] dy[j] dz[k]`` (nm^3), shape (Nx,Ny,Nz)."""
        return self.dx[:, None, None] * self.dy[None, :, None] * self.dz[None, None, :]

    def x_faces(self) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum(self.dx)])

    def x_centers(self) -> np.ndarray:
        f = self.x_faces()
        return 0.5 * (f[:-1] + f[1:])

    def y_centers(self) -> np.ndarray:
        f = np.concatenate([[0.0], np.cumsum(self.dy)])
        return 0.5 * (f[:-1] + f[1:])

    def z_centers(self) -> np.ndarray:
        f = np.concatenate([[0.0], np.cumsum(self.dz)])
        return 0.5 * (f[:-1] + f[1:])

    # ---------------------------------------------------------------- indexing
    def transverse_index(self, j: int, k: int) -> int:
        return j + self.ny * k

    def global_index(self, i: int, j: int, k: int) -> int:
        return i * self.m + j + self.ny * k

    def flatten(self, field: np.ndarray) -> np.ndarray:
        """(Nx,Ny,Nz) cell field -> length-N vector in global ordering ``p``."""
        field = np.asarray(field)
        if field.shape != self.shape:
            raise ValueError(f"field shape {field.shape} != mesh shape {self.shape}")
        return np.ascontiguousarray(field.transpose(0, 2, 1)).reshape(-1)

    def unflatten(self, vec: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`flatten`."""
        vec = np.asarray(vec).reshape(-1)
        if vec.size != self.n:
            raise ValueError(f"vector length {vec.size} != N={self.n}")
        return vec.reshape(self.nx, self.nz, self.ny).transpose(0, 2, 1)

    def flatten_slice(self, field2d: np.ndarray) -> np.ndarray:
        """(Ny,Nz) transverse field -> length-M vector with ``r = j + Ny*k``."""
        field2d = np.asarray(field2d)
        if field2d.shape != (self.ny, self.nz):
            raise ValueError(f"slice shape {field2d.shape} != {(self.ny, self.nz)}")
        return np.ascontiguousarray(field2d.T).reshape(-1)

    def unflatten_slice(self, vec: np.ndarray) -> np.ndarray:
        return np.asarray(vec).reshape(self.nz, self.ny).T
