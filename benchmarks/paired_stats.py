"""Paired re-analysis of E6 (Study B) and E5c (Study A confirmatory), requested in review round 2.

Both experiments share each seed's initial design across arms, so arms are paired by seed. For each planned
comparison (other arm vs exact) we report, on the per-seed log ratio r_s = log(J_other,s / J_exact,s):
  * group medians of J and their ratio (not the same as the median paired ratio),
  * median paired ratio exp(median r_s) with a paired bootstrap 95% CI (10 000 resamples of seeds, rng seed 0),
  * Wilcoxon signed-rank test (two-sided) on r_s,
  * exact two-sided sign test,
  * Holm correction over the three E6 comparisons (E5c is a single planned comparison).
The original protocols named a two-sided Mann-Whitney test; those p values are kept in the output for transparency.
Usage: python benchmarks/paired_stats.py   -> benchmarks/results/paired_stats.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, mannwhitneyu, wilcoxon

RES = Path(__file__).resolve().parent / "results"


def compare(exact: dict, other: dict, rng: np.random.Generator) -> dict:
    seeds = sorted(set(exact) & set(other))
    a = np.array([exact[s] for s in seeds])
    b = np.array([other[s] for s in seeds])
    r = np.log(b / a)
    boot = np.array([np.median(r[rng.integers(0, len(r), len(r))]) for _ in range(10000)])
    wins = int((a < b).sum())
    losses = int((a > b).sum())
    return {
        "n_pairs": len(seeds),
        "median_J_exact": float(np.median(a)),
        "median_J_other": float(np.median(b)),
        "ratio_of_group_medians": float(np.median(b) / np.median(a)),
        "median_paired_ratio": float(np.exp(np.median(r))),
        "median_paired_ratio_CI95": [float(np.exp(np.quantile(boot, 0.025))), float(np.exp(np.quantile(boot, 0.975)))],
        "exact_better": wins,
        "other_better": losses,
        "wilcoxon_p": float(wilcoxon(r, alternative="two-sided").pvalue),
        "sign_test_p": float(binomtest(wins, wins + losses, 0.5, alternative="two-sided").pvalue),
        "mann_whitney_p_protocol": float(mannwhitneyu(a, b, alternative="two-sided").pvalue),
    }


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def main():
    rng = np.random.default_rng(0)
    e6 = {}
    for p in (RES / "heterostructure_design" / "runs").glob("*.json"):
        r = json.loads(p.read_text())
        e6.setdefault(r["arm"], {})[r["seed"]] = r["J_final_dense"]
    out = {"E6": {}, "E5c": {}}
    for other in ("nomass", "nogeom", "potonly"):
        out["E6"][f"{other}_vs_exact"] = compare(e6["exact"], e6[other], rng)
    for kind in ("wilcoxon_p", "sign_test_p"):
        adj = holm({k: v[kind] for k, v in out["E6"].items()})
        for k, v in adj.items():
            out["E6"][k][f"{kind}_holm"] = v
    out["E6"]["fd_vs_exact"] = {
        "n_pairs": len(e6["fd"]),
        "max_rel_diff_J": float(max(abs(e6["fd"][s] - e6["exact"][s]) / e6["exact"][s] for s in e6["fd"])),
    }
    conf = json.loads((RES / "inverse_design_3d" / "confirmatory.json").read_text())
    ex = {r["seed"]: r["J_binarized"] for r in conf["arms"]["exact"]["runs"]}
    nm = {r["seed"]: r["J_binarized"] for r in conf["arms"]["nomass"]["runs"]}
    out["E5c"]["nomass_vs_exact"] = compare(ex, nm, rng)
    (RES / "paired_stats.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
