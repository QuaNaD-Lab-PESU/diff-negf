"""Stage 2: accuracy and cost of lead surface GFs, Sancho-Rubio vs exact mode space.

Uniform-mass lead (hop = -t I) with Dirichlet walls, square cross-sections.
For each (M, eta) pair, 12 energies in 0.05..9 eV:
max surface-equation residual, max |Sigma_sancho - Sigma_modes|, and mean time per call.
Writes ``benchmarks/results/stage2_lead_accuracy/``.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

import warnings  # noqa: E402

from stage2_rgf_scaling import build  # noqa: E402

from diffnegf3d import metadata  # noqa: E402
from diffnegf3d.leads import contact_self_energy  # noqa: E402

OUT = ROOT / "benchmarks" / "results" / "stage2_lead_accuracy"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    energies = np.linspace(0.05, 9.0, 12)
    for side in [6, 12, 20]:
        disc = build(2, side, side)
        for eta in [1e-4, 1e-6, 1e-8]:
            res_s, res_m, dsig, ts, tm = [], [], [], [], []
            for e in energies:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    t0 = time.perf_counter()
                    a = contact_self_energy(disc.left, e, eta, method="sancho")
                    ts.append(time.perf_counter() - t0)
                    t0 = time.perf_counter()
                    b = contact_self_energy(disc.left, e, eta, method="modes")
                    tm.append(time.perf_counter() - t0)
                res_s.append(a.info["surface_residual"])
                res_m.append(b.info["surface_residual"])
                dsig.append(float(np.max(np.abs(a.sigma - b.sigma))))
            rows.append([side * side, eta, max(res_s), max(res_m), max(dsig), float(np.mean(ts)), float(np.mean(tm))])
            print(rows[-1], flush=True)
    with open(OUT / "lead_accuracy.csv", "w", newline="") as f:
        csv.writer(f).writerows(
            [
                [
                    "M",
                    "eta_lead",
                    "max_residual_sancho",
                    "max_residual_modes",
                    "max_abs_dSigma",
                    "mean_s_sancho",
                    "mean_s_modes",
                ],
                *rows,
            ]
        )
    (OUT / "metadata.json").write_text(
        json.dumps(metadata.collect(ROOT, experiment="stage2_lead_accuracy", energies=energies.tolist()), indent=2)
    )


if __name__ == "__main__":
    main()
