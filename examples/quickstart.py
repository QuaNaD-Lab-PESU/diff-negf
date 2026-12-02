"""diff-negf 3D, Quantum and Nano Devices Laboratory (QuaNaD), PES University (EC-Campus).

Quickstart: transmission of a 3D GaAs/AlGaAs-like wire and its gradient with respect to
the potential, the effective-mass field and the cell widths, in a few lines.

    python examples/quickstart.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from diffnegf3d import CartesianFVMesh, EffectiveMassField, FVDiscretization, LeadSpec  # noqa: E402
from diffnegf3d.adjoint import transmission_from_params  # noqa: E402
from diffnegf3d.torch_assembly import FVParams  # noqa: E402

# 1. Mesh: 16 slices of 0.5 nm along x (transport); a 10 nm x 10 nm cross-section of 1 nm cells; hard walls.
nx, ny, nz, h, hyz = 16, 10, 10, 0.5, 1.0
mesh = CartesianFVMesh(np.full(nx, h), np.full(ny, hyz), np.full(nz, hyz), boundary_y="dirichlet", boundary_z="dirichlet")

# 2. Materials: m* = 0.067 everywhere except a heavier-mass barrier in slices 6-9 (any (nx, ny, nz) field works).
m = np.full((nx, ny, nz), 0.067)
m[6:10] = 0.092
mass = EffectiveMassField(m, m, m)
lead = LeadSpec(h, 0.067, 0.067, 0.067, 0.0)  # semi-infinite leads, same cross-section
disc = FVDiscretization(mesh, mass, lead, lead)

# 3. Potential: a 0.25 eV barrier in the same slices.
u = np.zeros((nx, ny, nz))
u[6:10] = 0.25

# 4. Differentiable parameters (every field becomes a torch leaf tensor with requires_grad=True).
p = FVParams.from_discretization(disc, potential=u)

# 5. Transmission over a few energies, via the recursive Green's function with a custom adjoint.
energies = np.linspace(0.15, 0.55, 8)  # the lowest subband opens near 0.11 eV
T = transmission_from_params(p, energies, method="reverse", checkpoint="sqrt")
print("E (eV):", np.round(energies, 3))
print("T(E):  ", np.round(T.detach().numpy(), 4))

# 6. Any scalar objective; one backward pass gives the gradient for every parameter at once.
J = T.mean()
J.backward()
print("dJ/dU   (sum over barrier) :", float(p.potential.grad[6:10].sum()))
print("dJ/dm_x (sum over barrier) :", float(p.mx.grad[6:10].sum()))
print("dJ/d(dx) per slice         :", np.round(p.dx.grad.numpy(), 4))

# 7. Check against a central finite difference: raise the whole barrier by +-eps.
eps = 1e-5
J_pm = []
for sgn in (+1, -1):
    u2 = u.copy()
    u2[6:10] += sgn * eps
    with torch.no_grad():
        J_pm.append(float(transmission_from_params(FVParams.from_discretization(disc, u2, False), energies).mean()))
fd = (J_pm[0] - J_pm[1]) / (2 * eps)
print(f"finite difference: {fd:.8f}   adjoint: {float(p.potential.grad[6:10].sum()):.8f}")
