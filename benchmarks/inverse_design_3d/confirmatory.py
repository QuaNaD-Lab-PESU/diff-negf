"""E5c analysis (protocol: research/PROTOCOL_E5c_confirmatory.md).

Binarises every confirmatory design (seeds 100-119, schedule v2, exact and nomass), re-evaluates J with the NumPy
dense oracle at the 12 objective energies, and writes confirmatory.json with per-arm statistics and a two-sided
Mann-Whitney U test. Usage: python benchmarks/inverse_design_3d/confirmatory.py
"""

from __future__ import annotations

import json

import numpy as np
from mode_filter import OUT, j_of_rho_np
from scipy.stats import mannwhitneyu

SEEDS = range(100, 120)


def main():
    setup = json.loads((OUT / "setup.json").read_text())
    energies = np.array(setup["energies"])
    baseline = setup["parametric_best"]["J"]
    res = {"baseline_J": baseline, "arms": {}}
    for mode in ("exact", "nomass"):
        rows = []
        for s in SEEDS:
            p = OUT / f"rho_{mode}_wire_seed{s}_v2.npy"
            if not p.exists():
                continue
            rho = np.load(p)
            j_bin, t = j_of_rho_np((rho > 0.5).astype(float), energies)
            run = json.loads((OUT / f"opt_{mode}_wire_seed{s}_v2.json").read_text())
            rows.append(
                {
                    "seed": s,
                    "J_binarized": j_bin,
                    "max_abs_T_minus_1": float(np.abs(t - 1).max()),
                    "J_continuous": run["J_final_continuous"],
                    "grayness": run["grayness"],
                    "n_si": int((rho > 0.5).sum()),
                }
            )
        js = np.array([r["J_binarized"] for r in rows])
        res["arms"][mode] = {
            "n": len(rows),
            "J_median": float(np.median(js)),
            "J_q25": float(np.quantile(js, 0.25)),
            "J_q75": float(np.quantile(js, 0.75)),
            "J_min": float(js.min()),
            "J_max": float(js.max()),
            "n_beat_baseline": int((js < baseline).sum()),
            "grayness_median": float(np.median([r["grayness"] for r in rows])),
            "n_si_median": float(np.median([r["n_si"] for r in rows])),
            "runs": rows,
        }
    a = [r["J_binarized"] for r in res["arms"]["exact"]["runs"]]
    b = [r["J_binarized"] for r in res["arms"]["nomass"]["runs"]]
    res["mann_whitney_p_two_sided"] = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    (OUT / "confirmatory.json").write_text(json.dumps(res, indent=2))
    for m, v in res["arms"].items():
        print(m, {k: v[k] for k in v if k != "runs"})
    print("p =", res["mann_whitney_p_two_sided"])


if __name__ == "__main__":
    main()
