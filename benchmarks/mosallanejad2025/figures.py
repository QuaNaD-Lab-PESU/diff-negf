"""Comparison figures for the Mosallanejad 2025 reproduction (static PNG for the research log).

Fig. A: Ex. 1 T(E) staircase (uniform 0.2 nm cross-section) with converged mode energies
        (solid ticks) and the paper's FE mode energies (dashed ticks).
Fig. B: Ex. 2 T(E) on a log scale with our refined peaks and the paper's peaks marked.
Palette: validated categorical slots 1-2 (blue #2a78d6 = this work, orange #eb6834 = paper).
"""

from __future__ import annotations

import csv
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as G  # noqa: E402

RES = G.ROOT / "benchmarks" / "results" / "mosallanejad2025"
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e0"


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def _scan(name):
    rows = list(csv.DictReader(open(RES / name)))
    e = np.array([float(r["E_eV"]) for r in rows])
    t = np.array([float(r["T_total"]) for r in rows])
    o = np.argsort(e)
    return e[o], t[o]


def fig_ex1():
    e, t = _scan("ex1-uniform_scan.csv")
    ref = json.load(open(RES / "eigen_summary.json"))["ex1"]["reference"]
    fig, ax = plt.subplots(figsize=(7, 4.05), dpi=150)
    _style(ax)
    ax.step(e, t, where="mid", color=BLUE, linewidth=2, label="This work: FV-RGF, 30×30 uniform 0.2 nm")
    for i, (r, p) in enumerate(zip(ref, G.PAPER_EX1_MODES, strict=True)):
        ax.axvline(
            r, ymin=0, ymax=0.06, color=INK, linewidth=1.5, label="Converged mode energy (FV+FE)" if i == 0 else None
        )
        ax.axvline(
            p,
            ymin=0.94,
            ymax=1.0,
            color=ORANGE,
            linewidth=2,
            linestyle="--",
            label="Paper FE mode energy (Fig. 3c)" if i == 0 else None,
        )
    ax.set_xlabel("E (eV)", color=INK)
    ax.set_ylabel("T(E)", color=INK)
    ax.set_xlim(0, 2)
    ax.set_title("Ex. 1: core–clad Si/SiO$_2$ wire, transmission steps", color=INK, loc="left", fontsize=11)
    # legend in its own rows below the axes, clear of the mode markers
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    paperstyle.save(fig, RES / "fig_ex1_steps.png")


def fig_ex2():
    e, t = _scan("ex2-uniform_scan.csv")
    peaks = list(csv.DictReader(open(RES / "ex2-uniform_peaks.csv")))
    fig, ax = plt.subplots(figsize=(7, 4.1), dpi=150)
    _style(ax)
    ax.semilogy(e, np.maximum(t, 1e-6), color=BLUE, linewidth=2, label="This work: T(E), 2 meV scan")
    ax.plot(
        [float(p["E_peak_eV"]) for p in peaks],
        [float(p["T_peak"]) for p in peaks],
        "o",
        color=BLUE,
        markersize=7,
        markeredgecolor="white",
        markeredgewidth=2,
        label="This work: refined peaks",
    )
    for i, p in enumerate(G.PAPER_EX2_PEAKS):
        ax.axvline(p, color=ORANGE, linewidth=1.5, linestyle="--", label="Paper peaks (Fig. 4d)" if i == 0 else None)
    ax.set_xlabel("E (eV)", color=INK)
    ax.set_ylabel("T(E) (log)", color=INK)
    ax.set_ylim(1e-6, 2)
    ax.set_title("Ex. 2: 1DEG–0DEG–1DEG resonances", color=INK, loc="left", fontsize=11)
    # legend in its own row below the axes, clear of the dashed peak markers
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout()
    paperstyle.save(fig, RES / "fig_ex2_resonances.png")


if __name__ == "__main__":
    fig_ex1()
    fig_ex2()
