# E6 — interface/composition design of a resonant-tunnelling filter (protocol fixed before any optimisation run; 2026-11-19)

Purpose: referee issue 1 — a design task whose variables are interface positions and alloy composition.
Setup, target (E* = 0.3374 eV, HWHM 10 meV) and energies were fixed by `rtd_design.py setup` before any run
(the first target choice, above the nominal peak, put the fit window into the two-channel region and was replaced
before any optimisation). Gradient check done before runs (exact vs FD 2.3e-10).

* Arms: exact, nomass, nogeom, potonly (20 seeds each, seeds 0–19); fd (5 seeds, 0–4; cost reference).
* Optimiser: Adam, lr 0.05, 150 iterations, init z ~ N(0, 1) (seed-specific, identical across arms).
* Endpoint: J of the final design re-evaluated with the dense NumPy oracle. Secondary: fraction J < 1e-4 and < 1e-3.
* Tests: two-sided Mann–Whitney U, exact vs each other arm. All runs reported; none excluded.

## Amendment after review round 2 (2026-11-19, after all runs)
Arms share seeds, so the unpaired Mann–Whitney test named above is not the right primary analysis. Re-analysed with
paired methods (`benchmarks/paired_stats.py`): Wilcoxon signed-rank on per-seed log ratios, exact sign test, median
paired ratio with bootstrap 95% CI, Holm over planned comparisons. Mann–Whitney p values are still reported.
