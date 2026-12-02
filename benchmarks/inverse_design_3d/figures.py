"""Figures for the 3D mode-filter inverse design (static PNG for the research log).

F1: T(E) of the plain wire, the best parametric constriction and the best inverse design (binarised,
    re-evaluated with the NumPy dense oracle), with the design window shaded.
F2: the best inverse design, slice by slice (12 x-slices; blue = Si, light grey = SiO2).
F3: J vs iteration for exact vs mass-path-dropped gradients (one line per seed, log scale).
Palette: validated categorical slots 1-3 (blue, orange, aqua). Aqua is below 3:1 on the surface, so every curve
also carries a direct text label.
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

RES = Path(__file__).resolve().parents[2] / "benchmarks" / "results" / "inverse_design_3d"
BLUE, ORANGE, AQUA, INK, MUTED, GRID, OXIDE = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#0b0b0b",
    "#52514e",
    "#e6e5e0",
    "#e6e5e0",
)


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def best_exact(verify):
    cands = {k: v for k, v in verify["results"].items() if k.startswith("exact_wire") and k.endswith("_v2")}
    return min(cands.items(), key=lambda kv: kv[1]["J_binarized"])


def fig_t(setup, verify):
    e = np.array(verify["fine_energies"])
    res = verify["results"]
    name, best = best_exact(verify)
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=200)
    _style(ax)
    lo, hi = setup["window_eV"]
    ax.axvspan(lo, hi, color=GRID, alpha=0.7, linewidth=0)
    ax.text((lo + hi) / 2, 2.35, "design window", ha="center", color=MUTED, fontsize=11)
    series = [
        ("uniform", "Plain core–clad wire", BLUE),
        ("parametric_best", "Best parametric constriction", ORANGE),
        (name, f"Inverse design ({name.replace('exact_wire_', '')})", AQUA),
    ]
    for key, label, color in series:
        ax.plot(e, res[key]["T_fine"], color=color, linewidth=2, label=label)
    ax.set_xlabel("E (eV)", color=INK, fontsize=12)
    ax.set_ylabel("T(E)", color=INK, fontsize=12)
    ax.tick_params(labelsize=11)
    ax.set_ylim(-0.05, 2.5)
    ax.set_xlim(e[0], e[-1])
    ax.set_title(
        "3D mode filter: transmission of binarised designs (dense re-evaluation)", color=INK, loc="left", fontsize=12
    )
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    fig.tight_layout()
    paperstyle.save(fig, RES / "fig_T.png")


def fig_design(verify):
    name, _ = best_exact(verify)
    rho = (np.load(RES / f"rho_{name}.npy") > 0.5).astype(float)
    fig, axes = plt.subplots(2, 6, figsize=(9, 4.4), dpi=200, gridspec_kw={"hspace": 0.6, "wspace": 0.18})
    cmap = matplotlib.colors.ListedColormap([OXIDE, BLUE])
    for s, ax in enumerate(axes.ravel()):
        ax.imshow(rho[s].T, origin="lower", cmap=cmap, vmin=0, vmax=1, extent=(0, 3, 0, 3))
        ax.set_title(f"x = {1.2 + 0.3 * s + 0.15:.2f} nm", fontsize=11, color=INK, pad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
    axes[1, 0].set_xlabel("y (3 nm)", fontsize=11, color=INK)
    axes[1, 0].set_ylabel("z (3 nm)", fontsize=11, color=INK)
    fig.suptitle(
        f"Best inverse design ({name}): Si (blue) / SiO$_2$ (grey) per x-slice of the design region",
        fontsize=12,
        color=INK,
        x=0.01,
        ha="left",
        y=0.99,
    )
    fig.subplots_adjust(left=0.05, right=0.99, top=0.84, bottom=0.08)
    paperstyle.save(fig, RES / "fig_design_slices.png")


def fig_convergence():
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=200)
    _style(ax)
    for mode, color, label in [("exact", BLUE, "Exact gradient"), ("nomass", ORANGE, "Mass path dropped")]:
        # exploratory seeds 0-4 only (the confirmatory seeds 100-119 are summarised in Table 9)
        runs = [p for p in sorted(RES.glob(f"opt_{mode}_wire_seed*_v2.json")) if int(p.stem.split("seed")[1][:-3]) < 100]
        for i, p in enumerate(runs):
            h = json.loads(p.read_text())["history"]
            ax.semilogy([r["J"] for r in h], color=color, linewidth=1.5, alpha=0.9, label=label if i == 0 else None)
    for k in range(1, 7):
        ax.axvline(60 * k, color=MUTED, linewidth=0.8, linestyle=":")
    ax.set_xlabel(r"iteration (dotted: $\beta$ doubles)", color=INK, fontsize=12)
    ax.set_ylabel(r"$J$ (continuous design)", color=INK, fontsize=12)
    ax.set_title(
        r"Convergence (schedule v2; 5 seeds each; gray penalty from $\beta = 16$)", color=INK, loc="left", fontsize=12
    )
    ax.tick_params(labelsize=11)
    ax.legend(frameon=False, fontsize=10.5)
    fig.tight_layout()
    paperstyle.save(fig, RES / "fig_convergence.png")


if __name__ == "__main__":
    setup = json.loads((RES / "setup.json").read_text())
    verify = json.loads((RES / "verify.json").read_text())
    fig_t(setup, verify)
    fig_design(verify)
    fig_convergence()
