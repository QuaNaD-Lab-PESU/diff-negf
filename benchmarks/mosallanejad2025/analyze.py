"""Combine the Ex. 2 mesh studies into extrapolated resonance energies and compare with the paper.

Meshes (all with the Ex. 2 layout):
  A: cross-section 30x30 (0.2 nm),   x 0.25/0.125 nm   (ex2-uniform)
  B: cross-section 45x45 (0.133 nm), x 0.25/0.125 nm   (ex2-uniform45)
  C: cross-section 30x30 (0.2 nm),   x 0.125/0.0625 nm (ex2-uniform-xfine)
  D: cross-section interface-graded 900 cells, x as A    (ex2-graded)

Assuming second-order, additive cross-section and x errors:
  E_inf ~= E_A + (E_B - E_A) * r^2/(r^2-1) [r = 1.5] + (E_C - E_A) * 4/3.
Uncertainty is estimated as the sum of the two extrapolation increments beyond the finest
meshes, |E_B - E_A|/1.25 + |E_C - E_A|/3. This is a heuristic, not a rigorous bound.
Peaks are matched across meshes by parity sector and order within the sector.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as G  # noqa: E402

RES = G.ROOT / "benchmarks" / "results" / "mosallanejad2025"
LABELS = {  # (sector, index within sector) -> isolated-dot state (from parity of the dot eigenstates)
    ("y-even,z-even", 0): "E1 (1,1,1)",
    ("y-even,z-odd", 0): "E2 (1,1,2)",
    ("y-even,z-even", 1): "E3 (1,1,3)",
    ("y-odd,z-even", 0): "E4/5 y-excited (1,2,1)",
    ("y-even,z-even", 2): "E4/5 x-excited (2,1,1)",
    ("y-odd,z-odd", 0): "E6/7 y-excited (1,2,2)",
    ("y-even,z-odd", 1): "E6/7 x-excited (2,1,2)",
}
# The 8th peak (sector y-even,z-odd, ~1.67 eV on mesh A) lies above the paper's plotted range and is not compared.
# On mesh B its expanding search window drifted onto the 1.559 eV peak and recorded a duplicate there
# (see ex2-uniform45_peaks.csv, last row); it is excluded here.
DOT_REF = {"E1": 0, "E2": 1, "E3": 2, "E4/5": 3, "E6/7": 5}


def load(case):
    rows = list(csv.DictReader(open(RES / f"{case}_peaks.csv")))
    by = {}
    for r in sorted(rows, key=lambda r: float(r["E_peak_eV"])):
        by.setdefault(r["sector"], []).append(float(r["E_peak_eV"]))
    return {(s, i): e for s, es in by.items() for i, e in enumerate(es)}


def main():
    a, b, c, d = (load(k) for k in ("ex2-uniform", "ex2-uniform45", "ex2-uniform-xfine", "ex2-graded"))
    dot = json.load(open(RES / "eigen_summary.json"))["ex2_bound"]["reference"]
    rows = []
    for key, label in LABELS.items():
        if key not in a:
            continue
        ea, eb, ec = a[key], b.get(key), c.get(key)
        inc_x = (ec - ea) * 4 / 3 if ec is not None else np.nan
        inc_c = (eb - ea) * 2.25 / 1.25 if eb is not None else np.nan
        e_inf = ea + inc_c + inc_x
        unc = abs(eb - ea) / 1.25 + abs(ec - ea) / 3 if (eb is not None and ec is not None) else np.nan
        tag = label.split()[0]
        e_dot = dot[DOT_REF[tag]] if tag in DOT_REF else np.nan
        rows.append(
            {
                "state": label,
                "sector": key[0],
                "E_A_30x30": ea,
                "E_B_45x45": eb,
                "E_C_xfine": ec,
                "E_D_graded": d.get(key),
                "E_extrapolated": e_inf,
                "uncertainty": unc,
                "dot_bound_state_ref": e_dot,
                "shift_vs_dot_meV": 1e3 * (e_inf - e_dot),
            }
        )
    in_range = sorted(rows, key=lambda r: r["E_A_30x30"])
    for r, p in zip(in_range, G.PAPER_EX2_PEAKS, strict=True):
        r["paper_peak_sorted_match"] = p
    paper_sorted = np.array(G.PAPER_EX2_PEAKS)
    summary = {
        "max_abs_shift_vs_dot_meV": max(abs(r["shift_vs_dot_meV"]) for r in rows),
        "uncertainty_range_meV": [1e3 * min(r["uncertainty"] for r in rows), 1e3 * max(r["uncertainty"] for r in rows)],
        "paper_minus_extrapolated_meV_sorted": (1e3 * (paper_sorted - np.sort([r["E_extrapolated"] for r in rows])))
        .round(1)
        .tolist(),
        "paper_between_meshA_and_meshD": bool(
            all(
                min(r["E_A_30x30"], r["E_D_graded"]) - 0.002
                <= r["paper_peak_sorted_match"]
                <= max(r["E_A_30x30"], r["E_D_graded"]) + 0.002
                for r in rows
            )
        ),
    }
    (RES / "ex2_resonance_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    with open(RES / "ex2_resonance_summary.csv", "w", newline="") as f:
        keys = list(rows[0].keys()) + ["paper_peak_sorted_match"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    fmt = "{:24s} {:>8} {:>8} {:>8} {:>8} {:>9} {:>7} {:>8} {:>8} {:>7}"
    print(fmt.format("state", "A30", "B45", "Cxfine", "Dgraded", "E_inf", "+-", "dotref", "shift", "paper"))
    for r in rows:
        print(
            fmt.format(
                r["state"][:24],
                *[
                    f"{r[k]:.4f}" if r[k] is not None else "-"
                    for k in ("E_A_30x30", "E_B_45x45", "E_C_xfine", "E_D_graded", "E_extrapolated")
                ],
                f"{1e3 * r['uncertainty']:.1f}m",
                f"{r['dot_bound_state_ref']:.4f}",
                f"{r['shift_vs_dot_meV']:+.1f}m",
                f"{r.get('paper_peak_sorted_match', float('nan')):.3f}",
            )
        )


if __name__ == "__main__":
    main()
