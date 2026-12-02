# 3D inverse design: single-mode filter in a Si/SiO₂ core–clad nanowire

Script: `mode_filter.py` (full description in its docstring). Results: `benchmarks/results/inverse_design_3d/`.

```
python benchmarks/inverse_design_3d/mode_filter.py setup        # window, uniform wire, 45-design parametric sweep (~4 min)
python benchmarks/inverse_design_3d/mode_filter.py gradcheck    # design-gradient FD check + mass-path ablation
python benchmarks/inverse_design_3d/mode_filter.py optimize --seed S --mode exact|nomass [--init wire|random] [--schedule v1|v2]
python benchmarks/inverse_design_3d/mode_filter.py random --samples 300
python benchmarks/inverse_design_3d/mode_filter.py verify [--only _v2]
python benchmarks/inverse_design_3d/summarize.py
python benchmarks/inverse_design_3d/figures.py
```

## Problem

A core–clad wire (3×3 nm cross-section on 10×10 cells of 0.3 nm; 1.8 nm Si core, m* = 0.2/0.2/0.9; SiO₂ cladding,
m* = 0.5, offset 3.1 eV; Dirichlet outer walls) carries **two** channels for 0.609–0.991 eV (lead band bottoms
0.337, 0.609, 0.991 eV). Design the Si/SiO₂ layout of a 3.6 nm × 3 nm × 3 nm central region (12 × 10 × 10 = 1200
cells) so that **exactly one channel** is transmitted across the window W = [0.666, 0.838] eV:
J = mean_k (T(E_k) − 1)² over 12 energies. The design changes the local effective mass and band offset together
(linear interpolation in 1/m and in U), so the optimisation runs through the mass gradients (claim B7) of a
fully 3D model. The leads are core–clad wires with transverse-varying x-mass, using the exact retarded lead
solver and its new adjoint.

## Verification of the gradient

At a representative design (the wire plus noise, β = 4), the adjoint dJ/dθ matches directional central FD through
the independent NumPy dense path to **2.0e-9** relative. Dropping the mass path (masses detached; forward
identical) gives a gradient with **8.0%** relative norm error (cosine 0.997) and a directional derivative 15% off.

## Results (all J values: binarised designs, ρ > 0.5, re-evaluated with the NumPy dense oracle)

| Design | n | median J | range | beats best parametric |
|---|---|---|---|---|
| Plain wire | – | 1.0 (T = 2.000) | – | – |
| Best of 45 parametric constrictions (10 slices, core 6×4 cells) | – | **2.2e-4** | – | – |
| Random search around the wire, 300 samples (best) | – | 0.83 | – | no |
| Exact gradient, schedule v1 (β 1→16) | 5 | 4.3e-4 | 2.9e-4 – 8.7e-4 | 0/5 |
| Exact gradient, **schedule v2** (β 1→64 + gray penalty) | 5 | **7.1e-5** | 4.2e-5 – 2.3e-4 | **4/5** |
| Mass path dropped, schedule v2 | 5 | 7.6e-5 | 2.9e-5 – 1.3e-4 | 5/5 |
| Exact gradient, uninformed random start, v1 | 2 | – | 1.0e-5, 3.4e-4 | 1/2 |

Worst-case |T − 1| in W: parametric 2.1%; best exact v2 1.6%; best mass-dropped v2 1.2%; best overall (random start,
v1) 0.9%.

## Findings (honest)

1. **The optimiser finds physically sensible 3D designs.** The blocked channel is the z-excited mode, and every
   successful design narrows the Si core in z within the design region, raising that mode's cutoff above W while
   keeping the fundamental mode open. The mass-dropped designs converge to a *tapered* version of the hand-designed
   6×4 constriction, and tapering explains their lower reflection. The exact-gradient designs are less regular and
   contain isolated Si cells next to the outer walls, a "don't-care" region with negligible effect (non-uniqueness).
   Designs are ≥92% mirror symmetric without imposing symmetry.
2. **Binarisation matters (protocol change, reported).** Schedule v1 left the designs ~9% gray. After binarisation
   J degraded 5–20× and *no* v1 wire-start design beat the parametric baseline. Schedule v2 (longer β continuation
   plus a grayness penalty), introduced after seeing v1, reduced grayness to 0.6–2.3%, and 9 of 10 v2 designs beat
   the baseline after binarisation. Both are reported; v1 is not hidden.
3. **Against a strong baseline the gain is modest.** The best parametric constriction already reaches J = 2.2e-4.
   The inverse designs improve the median about 3× (worst-case |T−1| from 2.1% to 1.2–1.6%). Random search in the
   same parametrisation fails (best J = 0.83), so gradient information is essential in this 1200-variable space.
4. **The exact mass gradient did not yield better designs here.** With the mass path dropped (8% gradient error),
   the v2 runs reached the same quality (median 7.6e-5 vs 7.1e-5; 5/5 vs 4/5 beating the baseline) but converged to a
   different design family (~320 vs ~420 Si cells). For this task the value of the exact mass gradient is
   *correctness* (verified to 2e-9), not a demonstrated design advantage. Claims about design benefits of B7 need a
   task where the omitted terms dominate (e.g. objectives sensitive to effective-mass contrast, or designs of mass
   rather than material).
5. **Initialisation:** contrary to my expectation, both uninformed random starts also converged (1 of 2 beat the
   baseline after binarisation), so starting from the wire was not essential here.

## Limitations

* Small cross-section (10×10 cells) because of the 2-core / 7 GB machine; 12 energies only; no fabrication
  constraints beyond the density filter (minimum feature 1 cell); no robustness to geometry variations; no
  independent physical validation beyond the dense re-evaluation of the same model.
* The comparison with a parametric family is fair in physics but the family was chosen by me after knowing that
  the second mode is z-excited.
* Statistics: 5 seeds per group; differences between exact and mass-dropped are within seed-to-seed spread.
