# Reproduction: Mosallanejad, Chiu & Dou (2025), FV-NEGF in 3D

Paper: V. Mosallanejad, K.-L. Chiu, W. Dou, *Space-averaged non-equilibrium Green's function approach
for quantum transport in 3D*, J. Phys.: Condens. Matter 37, 265301 (2025), arXiv:2504.05788v1.
Reference values were read from the figure annotations of the arXiv PDF (pdftotext). The text gives no
numerical results, η, or mesh distribution.

Run order (CPU, 2 cores; about 1.5 h in total):

```
python benchmarks/mosallanejad2025/eigen_references.py --part ex1
python benchmarks/mosallanejad2025/eigen_references.py --part ex2      # ~5 min
python benchmarks/mosallanejad2025/transport.py --case ex1-uniform     # ~2.5 min
python benchmarks/mosallanejad2025/transport.py --case ex1-graded
python benchmarks/mosallanejad2025/transport.py --case ex2-uniform     # ~15 min (scan + refinement)
python benchmarks/mosallanejad2025/transport.py --case ex2-graded      # ~14 min
python benchmarks/mosallanejad2025/transport.py --case ex2-uniform-xfine   # resumable
python benchmarks/mosallanejad2025/transport.py --case ex2-uniform45       # ~25 min, resumable
python benchmarks/mosallanejad2025/analyze.py
python benchmarks/mosallanejad2025/figures.py
```

Raw data, metadata and figures: `benchmarks/results/mosallanejad2025/`.

## Model and assumptions

As stated in the paper: Si core 2×2 nm, SiO₂ cladding 2 nm; Si m*=(0.2, 0.2, 0.9) with [100] along z;
SiO₂ 0.5; offset 3.1 eV; Dirichlet on the transverse faces; Ex. 1 wire of 12 nm with 40 x-cells and 900
cross-section cells; Ex. 2 with 0.5 nm SiO₂ slabs, 2 nm wires, a 2 nm dot and 0.125 nm x-cells between
the barriers.

Inferred (see `geometry.py`): A1, a 6×6 nm cross-section (900 = 30×30); A2, the cell distribution is
unknown, so both a uniform 0.2 nm mesh and an interface-graded 900-cell mesh are run; A3, the leads are
the core–clad wire; A4, Ex. 2 wires use 0.25 nm cells; A5, the "isolated 0DEG" is a 2×2×2 nm Si dot in a
6×6×6 nm SiO₂ box. η is not stated; we use η_device = 0 with exact retarded leads.

Methods used here, all verified in `tests/test_diffnegf3d/`:
* exact diagonal-hopping lead solver, needed because the lead x-mass differs between Si and SiO₂
  (`leads.surface_gf_diag_hop_retarded`);
* exact parity-sector decomposition, with off-sector coupling ≤3.4e-15 and the sector sum checked
  against the full dense calculation (`symmetry.py`);
* an independent Q1 finite-element eigen reference (`reference_fe.py`).

## Results

### Ex. 1: cross-section modes (eV)

| | E1 | E2 | E3 | E4 | E5 | E6 | E7 |
|---|---|---|---|---|---|---|---|
| Converged reference (FV and FE, Richardson at 0.05/0.025 nm; FV–FE gap < 0.1 meV) | 0.335 | 0.600 | 1.035 | 1.105 | 1.374 | 1.626 | 1.811 |
| Paper FE (Fig. 3c) | 0.33 | 0.59 | 1.02 | 1.10 | 1.36 | 1.60 | 1.79 |
| FV, uniform 900 cells (0.2 nm) | 0.311 | 0.559 | 0.945 | 1.040 | 1.290 | 1.432 | 1.677 |
| FV, interface-graded 900 cells | 0.326 | 0.585 | 1.006 | 1.078 | 1.341 | 1.567 | 1.763 |

* The paper's FE values are 5–26 meV (0.5–1.6%) **below** the converged reference. Conforming Q1 FE is
  variational (an upper bound), and FV here approaches from below; both converge at observed second order to
  the same limit. So the paper's 2D FE values look slightly low; we cannot resolve why from the text.
* **Transport (FV-RGF):** T(E) of the matched wire has exact integer plateaus (0…7, plus 8 just below 2 eV on the uniform mesh) (deviation from integers
  below 1e-45 away from thresholds). Each step lies within 5 meV (the scan half-spacing) of the FV mode energy of the
  same 900-cell mesh, which reproduces the paper's verification logic. The 900-cell FV mode energies
  themselves are 9–199 meV below the converged values, depending on the cell distribution, so step-to-FE
  alignment is only as good as the cross-section mesh.

### Ex. 2: isolated-dot bound states (eV)

| | E1 | E2 | E3 | E4=E5 | E6=E7 |
|---|---|---|---|---|---|
| Reference (FV and FE at h = 0.2/0.133 nm, Richardson; ±3–5 meV) | 0.576 | 0.843 | 1.279 | 1.329 | 1.599 |
| Paper FE (Fig. 4c) | 0.57 | 0.84 | 1.28 | 1.33 | 1.60 |

Agreement is within 6 meV, inside the paper's 2-decimal rounding and our uncertainty, and both degenerate
pairs reproduce. This supports assumption A5 and the material parameters.

### Ex. 2: resonance peaks (eV); every refined peak has T_peak = 1.000 to within 0.3% (HWHM 0.3–4 meV)

| State (parity) | A: 30×30, x 0.125 | B: 45×45 | C: 30×30, x 0.0625 | D: graded 900 | Extrapolated (±) | Dot ref. | Paper |
|---|---|---|---|---|---|---|---|
| E1 (1,1,1) | 0.5445 | 0.5567 | 0.5509 | 0.5586 | 0.575 (12 meV) | 0.576 | 0.549 |
| E2 (1,1,2) | 0.7943 | 0.8156 | 0.8010 | 0.8201 | 0.842 (19) | 0.843 | 0.806 |
| E3 (1,1,3) | 1.1825 | 1.2300 | 1.1896 | 1.2423 | 1.278 (40) | 1.279 | 1.221 |
| E4/5 y-excited | 1.2609 | 1.2938 | 1.2663 | 1.2966 | 1.327 (28) | 1.329 | 1.280 |
| E4/5 x-excited | 1.2868 | 1.2974 | 1.3048 | 1.2981 | 1.330 (14) | 1.329 | 1.290 |
| E6/7 y-excited | 1.5129 | 1.5556 | 1.5186 | 1.5610 | 1.597 (36) | 1.599 | 1.540 |
| E6/7 x-excited | 1.5396 | 1.5591 | 1.5586 | 1.5618 | 1.600 (22) | 1.599 | 1.551 |

(Paper peaks are matched in sorted order; the paper does not say which state each peak belongs to.)

* **Qualitative reproduction:** seven unit-height resonances near the dot states; both degenerate pairs
  split once the dot couples to the wires; broader peaks for the x-excited states, which couple most
  strongly along x (HWHM ≈ 4 meV vs 0.3–0.8 meV).
* **Quantitative:** with 900-cell cross-sections the peak energies depend on the cell distribution by
  up to 60 meV (mesh A vs D). The paper's peaks lie between our meshes A and D for all seven states.
* **Mesh-extrapolated** peaks (second-order, additive cross-section + x corrections) coincide with the
  isolated-dot bound states to ≤2.1 meV. The paper interprets its 20–60 meV peak-vs-bound-state differences
  as resonance shifts. Our results suggest that, at this barrier thickness, the physical shift is small
  (a few meV) and much of the reported difference may come from comparing a 900-cell FV transport mesh with
  a converged FE eigenproblem. **Caveat:** the extrapolation uncertainty (12–40 meV, heuristic) is larger
  than the central shift, so this is a hypothesis; a fully converged 3D transport calculation (finer
  cross-section, which is costly) would be needed to state it firmly.
* Degenerate-pair splittings: ≈2.5 meV extrapolated vs ≈26 meV on mesh A and 10–11 meV in the paper,
  which is likewise strongly mesh dependent.

### Known limitations of this reproduction

* The paper's mesh, η and plotting grid are unknown, so the quantitative comparisons carry assumptions A1–A5.
* The cross-section study uses two uniform levels (30, 45); h = 0.1 nm (60×60) was not affordable on this
  machine in 3D transport, and the 3D dot at h = 0.1 nm exceeded 7 GB RAM.
* An 8th resonance (y-even,z-odd, ≈1.67 eV on mesh A) lies above the paper's range. On mesh B its search
  window drifted onto the 1.559 eV peak (duplicate row in `ex2-uniform45_peaks.csv`); it is excluded.
* The x-fine run initially failed to locate the two broad x-excited peaks (window too narrow). They were
  re-refined after adding automatic window expansion, and their half-widths were not recomputed on that mesh.
