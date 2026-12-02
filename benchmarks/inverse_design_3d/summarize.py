"""Summary statistics of the verified (binarised, NumPy-dense) mode-filter designs -> summary.json."""

import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2] / "benchmarks" / "results" / "inverse_design_3d"
v = json.loads((R / "verify.json").read_text())["results"]
par = v["parametric_best"]["J_binarized"]
groups = {}
for name, r in v.items():
    if name in ("parametric_best", "uniform", "random_best"):
        continue
    sched = "v2" if name.endswith("_v2") else "v1"
    key = "_".join(name.split("_")[:2]) + "_" + sched  # e.g. exact_wire_v2
    groups.setdefault(key, []).append((name, r))
out = {
    "reference": {
        "uniform_J": v["uniform"]["J_binarized"],
        "parametric_best_J": par,
        "random_search_best_J": v["random_best"]["J_binarized"],
    },
    "groups": {},
}
for key, items in sorted(groups.items()):
    js = np.array([r["J_binarized"] for _, r in items])
    cont = []
    for name, _ in items:
        p = R / f"opt_{name}.json"
        if p.exists():
            d = json.loads(p.read_text())
            cont.append((d["J_final_continuous"], d["grayness"]))
    out["groups"][key] = {
        "n": len(js),
        "J_bin_median": float(np.median(js)),
        "J_bin_min": float(js.min()),
        "J_bin_max": float(js.max()),
        "beats_parametric": int((js < par).sum()),
        "median_improvement_vs_parametric": float(par / np.median(js)),
        "si_cells": [r["n_si_cells"] for _, r in items],
        "J_continuous_median": float(np.median([c[0] for c in cont])) if cont else None,
        "grayness_median": float(np.median([c[1] for c in cont])) if cont else None,
        "T_window_range": [
            float(min(min(r["T_window_binarized"]) for _, r in items)),
            float(max(max(r["T_window_binarized"]) for _, r in items)),
        ],
    }
(R / "summary.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
