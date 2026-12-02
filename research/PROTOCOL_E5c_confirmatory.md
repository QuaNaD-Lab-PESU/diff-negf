# E5c — confirmatory mode-filter runs (protocol fixed before any run; 2026-11-19)

Purpose: referee issue 1 (the v2 schedule was chosen after seeing v1). This is an independent confirmation with
the schedule frozen as it was in E5 v2; no change to code, objective, energies, filter, projection, lr, penalty.

* Seeds: 100–119 (never used before), init = wire, schedule = v2.
* Arms: exact gradient; mass path dropped. 20 runs each.
* Primary endpoint: J of the binarised design (rho > 0.5) re-evaluated with the NumPy dense oracle.
* Reported: median and IQR per arm; fraction beating the best parametric constriction (J = 2.2187e-4);
  two-sided Mann–Whitney U test exact vs nomass (no claim if p > 0.05). All runs reported; none excluded.

## Amendment after review round 2 (2026-11-19, after all runs)
Arms share seeds, so the unpaired Mann–Whitney test named above is not the right primary analysis. Re-analysed with
paired methods (`benchmarks/paired_stats.py`): Wilcoxon signed-rank on per-seed log ratios, exact sign test, median
paired ratio with bootstrap 95% CI, Holm over planned comparisons. Mann–Whitney p values are still reported.
