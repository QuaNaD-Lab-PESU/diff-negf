# diffnegf3d — Equations and API Conventions (Stage 1)

This document specifies exactly what `src/diffnegf3d/` implements. If code and
document disagree, that is a bug. Tests referenced as `T:` live in
`tests/test_diffnegf3d/`.

## 1. Units

| Quantity | Unit |
|---|---|
| length | nm |
| energy, potential | eV |
| mass | m0 (relative effective mass) |
| `gamma = hbar^2/(2m*)` | eV nm^2 |
| `HBAR2_OVER_2M0` | 0.0380998212 eV nm^2 (default); the upstream truncated value 0.0380998 is available as `HBAR2_OVER_2M0_UPSTREAM` for bitwise-comparable regressions |

The constant is a field of `EffectiveMassField` (`hbar2_over_2m0`), so device
and leads always share it.

## 2. Mesh and indexing (`CartesianFVMesh`)

* Cell widths `dx[i]`, `dy[j]`, `dz[k]` (strictly positive). The volume is `V_p = dx_i dy_j dz_k`.
* Field arrays have shape `(Nx, Ny, Nz)`. Transport is along x.
* Transverse index `r = j + Ny*k` (y fastest). Global index `p = i*M + r`, `M = Ny*Nz`.
  `mesh.flatten` / `mesh.unflatten` implement this (T: `test_flatten_convention_matches_spec`).
* `boundary_y`, `boundary_z` ∈ {`dirichlet`, `neumann`}; `boundary_x` ∈ {`open`
  (leads required), `dirichlet`, `neumann`} (closed boxes are for tests and eigenproblems).

## 3. Discretisation (`FVDiscretization`)

Operator: `-div(diag(gx,gy,gz) grad psi) + U psi = E psi`.

**Face coefficient** (orthogonal two-point flux, series resistance), for cells p, q
sharing a face of area `A` normal to axis a, with centre-to-face distances `d_p`, `d_q`:

    tau_pq = A / (d_p/g_a,p + d_q/g_a,q)

(T: `test_offdiagonal_entries_follow_face_formula`, `test_harmonic_mean_for_equal_half_cells`).

**Boundaries**

* Dirichlet wall: `tau = g A / d_p` (`d_p` = half cell), diagonal only. Uniform → `2t`.
* Neumann wall: 0.
* Open x contact: `tau_c = A / (d_dev/g_x,dev + d_lead/g_x,lead)` with
  `d_dev = dx_terminal/2` and `d_lead = dx_lead/2`. It goes on the device diagonal
  **once**; the lead side is eliminated through the self-energy
  (T: `test_contact_face_counted_once_uniform`, `test_contact_face_nonuniform_mismatched`).

**Matrices**

    K_pp = Σ_faces tau,  K_pq = -tau_pq,  S = diag(V),  H_FV = K + diag(U V)
    H = S^{-1/2} H_FV S^{-1/2}:   H_pp = U_p + K_pp/V_p,   H_pq = -tau_pq / sqrt(V_p V_q)

`H` is real symmetric, and `K` is positive semidefinite
(T: `test_hermitian_and_real_symmetric`, `test_volume_normalisation_generalised_eigenproblem`).

**Slices.** `slice_blocks(U)` returns `[H_0 … H_{Nx-1}]` (dense M×M) and
`coupling` with `B_i = diag(coupling[i]) = H_{i,i+1}` (always diagonal for an
orthogonal mesh; assembly asserts this). The potential enters only `diag(H_i)`:
`∂H_i/∂U_{i,r} = e_r e_r^T` in the normalised basis on *any* mesh. This is why
the existing potential adjoint carries over to nonuniform meshes unchanged.

**Assumptions:** orthogonal Cartesian mesh, diagonal mass tensor aligned with the
axes, cell-centred quadrature for `∫U psi` and `∫psi`. A mass discontinuity is
represented exactly when it lies on a cell face.

## 4. Leads (`LeadSpec`, `leads.py`)

* A lead is x-invariant, one FV cell (`dx_lead`) per principal layer, and shares the
  device's transverse mesh and transverse BCs. Its masses and potential may be
  `(Ny, Nz)` arrays.
* Periodic layer: `h0 = S_L^{-1/2} K_perp S_L^{-1/2} + diag(2 tau_LL/V_L + U_L)`,
  `hop = H_{l,l+1} = -diag(tau_LL/V_L)`, `tau_LL = A g_x,L / dx_L`.
* **Surface correction**: the surface layer onsite is `h0 + diag(Δ)`,
  `Δ = (tau_c - tau_LL)/V_L`, so `g_surface = (I - g_s Δ)^{-1} g_s`
  (T: `test_surface_correction_matches_explicit_lead`).
* Coupling: `W = diag(w)`, `w = -tau_c / sqrt(V_dev,terminal V_L)`; `Σ = W g_surface W`.
* `surface_gf(z, h0, alpha)` solves `g = (z - h0 - α g α^H)^{-1}` with
  `α = H_{surface, deeper}`. The left lead uses `α = hop^H`, the right lead `α = hop`
  (T: `test_orientation_with_complex_hopping`). It reports the iteration count, the
  decimation residual and the surface-equation residual.
* **Surface-GF method** (`contact_self_energy(method=...)`, default `"auto"`):
  - `"modes"` (exact): if `hop = -t I`, which holds whenever the lead x-mass is uniform
    over the cross-section (the cell area cancels, so nonuniform dy/dz and arbitrary
    transverse masses and potential are allowed), then `h0 = V diag(ε) V^H` and each
    mode is a semi-infinite chain with `g_ν = [w - sqrt(w² - 4t²)]/(2t²)`, `w = z - ε_ν`.
    The root with `|t g_ν| ≤ 1` is taken; on a tie the retarded root `Im g_ν < 0`.
    The eigendecomposition is cached once per lead.
  - `"sancho"`: Lopez Sancho–Rubio decimation for general leads. **Its accuracy
    degrades with cross-section size**: the measured surface residual reaches up to 6e-4
    and |ΔΣ| 9e-6 at M=400, η=1e-8
    (`benchmarks/results/stage2_lead_accuracy/`). A `RuntimeWarning` is raised
    when the residual exceeds `residual_warn` (default 1e-8).
  - `"diagmodes"` (exact retarded limit E + i0⁺): for any `hop = -diag(t)` with `t > 0`, which holds for
    every orthogonal FV lead, including transverse-varying x-mass (for example Si/SiO₂ core–clad). With
    `S = diag(√t)`, `K = S⁻¹(h0 − E)S⁻¹` (real symmetric) decouples the lead into unit-hopping chains:
    `γ² + κγ + 1 = 0`. For `|κ| > 2` take the root with `|γ| < 1`; for `|κ| < 2` take the one with `Im γ < 0`.
    One real `eigh` per energy. `auto` uses it when `eta_lead < 1e-5`; `eta_lead` enters only the reported
    residual, which is evaluated at real E (T: `test_diag_hop_lead_*`, `test_matched_coreclad_wire_*`).
* `Γ = i(Σ - Σ^H)`, symmetrised for roundoff only. PSD is reported via eigenvalues
  (T: `test_gamma_psd_and_sigma_retarded`).

## 5. Broadening

* `eta_lead > 0` is used only inside lead surface GFs (default 1e-8 eV).
* `eta_device >= 0` is the imaginary part of the device `zI`; default **0**.
  A finite `eta_device` biases T linearly: 7.1e-2 at 1e-3 eV on the upstream
  double barrier (`benchmarks/results/stage1_fv_verification/E1_eta_sweep.csv`).
* Exception: at isolated energies of bound states that are decoupled from the
  propagating lead channels, `A` is singular when `eta_device = 0`.

## 6. Dense oracle (`dense.py`)

`transmission_dense` uses `T = Tr[Γ_L X Γ_R X^H]` with `X = G[first, last]`.
`plane_currents` returns `J_i = -2 Im Σ_r conj(Φ_i,r) b_i,r Φ_{i+1,r}`, where
`Φ = G[:, first] Γ_L^{1/2}`. With `eta_device = 0`, `J_i = T` for every plane
(T: `test_current_conserved_heterogeneous_nonuniform`). It materialises N×N
matrices, so use it for small systems only.

## 7. RGF forward solver (`rgf.py`)

`TorchFVModel(disc, eta_lead, eta_device)` converts the slice blocks to complex128
torch tensors. `transmission(U, energies)` is batched over energies and
differentiable with respect to `U` through ordinary autograd.

    S_0 = D_0,  g_i = S_i^{-1},  S_i = D_i - B_{i-1}^H g_{i-1} B_{i-1},  q = R^{-1},
    X = G_{0,n-1} = g_0 B_0 g_1 … g_{n-2} B_{n-2} q   (running product, never stored)

* `D_i = z_dev I - K_i - diag(u_i)` (minus `Σ_L` at i=0 and `Σ_R` at i=n-1); Nx = 1 is allowed.
* Diagonal `B`: `B^H g B = conj(b)[:,None] * g * b[None,:]` and `P B = P * b`, both O(M²).
* Exactly `Nx` LU solves `torch.linalg.solve(S, I)` per energy (the M×M Schur
  inverses `g_i` are needed as dense matrices; the global inverse is never formed).
* `return_diagonal=True` stores all `g_i` and runs
  `G_ii = g_i + g_i B_i G_{i+1,i+1} B_i^H g_i`; `ldos()` returns `-Im G_pp/(π V_p)`.
* Lead self-energies are fixed with respect to U and cached on `(E, eta_lead)`.

Reference gradient: `dense.transmission_sensitivity_dense` (Gasparian–Christen–Büttiker form)
`dT/dU_p = 2 Re[G_{p,last} Γ_R X^H Γ_L G_{first,p}]`.

## 8. Differentiable transport (`torch_assembly.py`, `adjoint.py`) — Stage 3

**Parameters** (`FVParams`, all float64 leaf tensors): `dx (Nx)`, `dy (Ny)`, `dz (Nz)`,
`mx, my, mz, potential (Nx,Ny,Nz)`, and per lead `dx`, `mx` (scalars), `my, mz, potential (Ny,Nz)`.
The transverse widths `dy, dz` are shared by the device and the leads.

**Assembly** `assemble(params)` reproduces `FVDiscretization` exactly
(T: `test_torch_assembly_matches_numpy`, ≤1e-13). It is local and O(N), and is differentiated
by autograd.

**Gradient convention:** `dL = Re Tr(Ybar^H dY)` (PyTorch's); for a real input the gradient is `Re(Ybar)`.

**Lead self-energy** `Σ = W (I - g_s Δ)^{-1} g_s W` with the mode-space `g_s`. Its custom
backward solves the adjoint Stein equation `Y - t² g^H Y g^H = ḡ` in the `h0` eigenbasis:
`h̄0 = Re(g^H Y g^H)`, `t̄ = 2t Re Tr(Y^H g³)`. It never differentiates `eigh`, so it is exact for
degenerate modes (T: `test_mode_surface_gf_adjoint_fd_with_degenerate_modes`).
Requires a uniform lead x-mass.
For transverse-varying lead x-mass, `DiagHopSurfaceGF` gives the exact retarded limit (E + i0⁺) and its adjoint:
the Stein equation `Y − T g^H Y g^H T = ḡ` becomes diagonal in the eigenbasis of `K = S⁻¹(h0 − E)S⁻¹`
(`S = diag √t`); `h̄0 = Re(g^H Y g^H)`, `t̄_r = Re[(gTg Y^H g)_rr + (g Y^H gTg)_rr]`
(T: `test_diag_hop_surface_gf_adjoint_fd`, `test_coreclad_device_all_parameters_fd`).

**RGF adjoints** (`RGFTransmission`, cotangents for `Hd_i`, `b_i`, `Σ_L`, `Σ_R`):

* `"reverse"`: reverse sweep of the left-connected recursion; stores `g_i`, `P_i`.
* `"sensitivity"`: `dT = 2Re Tr[C dX] + Γ-terms`, `C = Γ_R X^H Γ_L`,
  `H̄d_i = 2Re[(G_{i,n-1} C G_{0,i})^T]`,
  `b̄_i = 2Re diag(G_{i+1,n-1} C G_{0,i} + G_{i,n-1} C G_{0,i+1})`,
  `Σ̄_L = 2(X C G_00)^H - 2i X Γ_R X^H`, `Σ̄_R = 2(G_{n-1,n-1} C X)^H - 2i X^H Γ_L X`.
  The first block row comes from a right-connected sweep and the last block column from a
  left-connected sweep. No complex-symmetry assumption is made.
* `"autograd"`: reference path.

All three agree to ≤1e-12 and match directional finite differences through the
independent NumPy dense path for every parameter class
(T: `test_every_parameter_class_against_finite_differences`).

**Pattern form (Stage 3b, default for the custom adjoints).** `assemble(params, sparse=True)` returns
`diag (Nx, M)` and the symmetric off-diagonal transverse values `off (Nx, F)` on a pattern
`(p_idx, q_idx)` that is shared by all slices (`F ≤ 2M`). `RGFTransmissionPattern` builds each dense slice
block on demand inside the solver, so no `(Nx, M, M)` tensor is stored, and returns only pattern cotangents:
`d̄_r = 2Re diag(L_i W_i)_r`, `ō_f = 2Re[(L_i)_{q,:}(W_i)_{:,p} + (L_i)_{p,:}(W_i)_{:,q}]` with
`W_i = C G_{0,i}`, `L_i = G_{i,n-1}` (O(F·M) per slice beyond `W_i`). Storage: about 2 Nx M×M blocks
(the last block column overwrites the left-connected `g_i`; the right-connected `gR_i` are released as
the first block row is consumed on the fly). `dense_blocks=True` keeps the Stage-3 dense variant.

**Segment checkpointing (Stage 3c)** — `transmission_from_params(..., method="reverse", checkpoint=k)`
with `k` an int or `"sqrt"` (`k = round(sqrt(Nx-1))`). The reverse adjoint needs the left-connected
states `(g_i, P_i)`, `i = 0..Nx-2`, in decreasing order. Only states with `i % k == 0` are kept during
the forward sweep. When the reverse sweep first requests a non-checkpoint index, its segment
`[a+1, a+k-1]` is recomputed once from checkpoint `a`, and states are released as consumed.
Results are bitwise identical in T and ≤1e-14 in gradients
(T: `test_checkpointed_reverse_identical_and_counts`, 30 (Nx, k) cases).

    live states ≤ ceil((Nx-1)/k) + (k-1)        (each state = 2 M×M blocks)
    backward solves = Nx + (Nx-1) - ceil((Nx-1)/k)

This is generic one-level checkpointing (Griewank–Walther) applied to the RGF reverse sweep.
Multi-level/binomial (revolve, O(log Nx) states) is not implemented.

**Memory measurement protocol:** each run is a fresh subprocess, a 0.5 ms RSS sampler, and the baseline
taken after warm-up + `malloc_trim`, with `MALLOC_MMAP_THRESHOLD_=131072`, so freed large blocks are
returned to the OS. Without the fixed threshold, glibc retained freed blocks and RSS varied by up to
~25% between identical runs.

**Interface position:** for an interface on face `i|i+1` moved at fixed total length,
`dT/dx_f = ∂T/∂dx_i - ∂T/∂dx_{i+1}` (T: `test_interface_position_gradient`).

**Verification pitfall:** T has square-root kinks at lead channel thresholds. Finite-difference
checks must use energies away from every lead mode band edge (`safe_energies` in the tests),
otherwise the truncation error near a threshold looks like an adjoint error.

## 9. Verification utilities

* `reference_fe.q1_eigenvalues`: an independent tensor-product Q1 FE eigen solver (2D/3D, element-wise
  anisotropic mass and potential, Dirichlet walls, consistent mass). It shares no code with the FV
  path and converges at second order (T: `test_reference_and_symmetry.py`).
* `symmetry.parity_sectors / sector_transmission`: exact y/z mirror-parity block decomposition of
  RGF transport (`T = Σ_s T_s`); `check_sectors` reports the off-sector coupling, which must be about 0.
* `FVDiscretization.kinetic_blocks` is **lazy**: dense M×M slice blocks are only built when a solver
  requests them, so closed-box eigenproblems with M ≈ 6·10⁴ are possible.

## 10. Not yet supported (explicitly rejected or absent)

Nonorthogonal meshes, off-diagonal mass tensors, x-varying leads, multi-cell
principal layers, magnetic fields in the FV assembly (the lead GF routine itself
supports complex hops), sparse/structured slice factorisation, GPU benchmarks, gradients for leads with transverse-varying x-mass, sparse (pattern-only) cotangents for Hd, checkpointed adjoint.
