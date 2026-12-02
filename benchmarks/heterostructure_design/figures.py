"""E6 figure: (a) T(E) of the best design per arm vs the Lorentzian target, (b) final J per seed and arm,
(c) median objective history per arm. Reads runs/ and setup.json; dense re-evaluation only for panel (a).
Usage: python benchmarks/heterostructure_design/figures.py OUTDIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # benchmarks/ (paperstyle)
import paperstyle  # noqa: E402

paperstyle.apply()
import numpy as np  # noqa: E402
from rtd_design import OUT, t_dense, target  # noqa: E402

BLUE, ORANGE, AQUA, VIOLET, INK, MUTED, GRID = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#8f5bd6",
    "#0b0b0b",
    "#52514e",
    "#e6e5e0",
)
ARMS = [
    ("exact", "exact", BLUE),
    ("nomass", "mass dropped", ORANGE),
    ("nogeom", "geometry frozen", AQUA),
    ("potonly", "potential only", VIOLET),
]
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "legend.fontsize": 7.5})


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def main(outdir: Path):
    s = json.loads((OUT / "setup.json").read_text())
    runs = {a: [json.loads(p.read_text()) for p in sorted((OUT / "runs").glob(f"{a}_seed*.json"))] for a, _, _ in ARMS}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.55), dpi=200, gridspec_kw={"width_ratios": [1.35, 1, 1]})
    ax = axs[0]
    style(ax)
    lo, hi = s["single_channel_window_eV"]
    grid = np.linspace(lo, hi, 401)
    ax.plot(grid, target(grid, s["E_star"], s["Gamma_star"]), color=INK, lw=1.2, ls="--", label="target")
    for a, lab, col in ARMS:  # noqa: B007
        best = min(runs[a], key=lambda r: r["J_final_dense"])
        ax.plot(grid, t_dense(np.array(best["z_final"]), grid), color=col, lw=1.4, label=lab)
    ax.set_xlabel("$E$ (eV)")
    ax.set_ylabel("$T(E)$")
    ax.set_title("(a) best design per arm", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=6.5)
    ax = axs[1]
    style(ax)
    for i, (a, _lab, col) in enumerate(ARMS):
        js = np.array([r["J_final_dense"] for r in runs[a]])
        x = i + np.linspace(-0.18, 0.18, len(js))
        ax.semilogy(x, np.sort(js), "o", color=col, ms=3)
        ax.hlines(np.median(js), i - 0.3, i + 0.3, color=INK, lw=1.4)
    ax.set_xticks(range(len(ARMS)), ["exact", "mass\ndropped", "geom.\nfrozen", "pot.\nonly"], fontsize=6.5)
    ax.set_ylabel("final $J$ (dense re-evaluation)")
    ax.set_title("(b) all seeds (bar = median)", loc="left")
    ax = axs[2]
    style(ax)
    for a, lab, col in ARMS:
        h = np.array([r["history"] for r in runs[a]])
        ax.semilogy(np.median(h, axis=0), color=col, lw=1.5, label=lab)
    ax.set_xlabel("iteration")
    ax.set_ylabel("median $J$")
    ax.set_title("(c) convergence", loc="left")
    fig.tight_layout(w_pad=1.0)
    outdir.mkdir(parents=True, exist_ok=True)
    paperstyle.save(fig, outdir / "fig_rtd_design.png")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
