"""Paper figures built only from the raw CSVs in benchmarks/results/ (no new computation).

fig_verification.png : (a) eta_device bias vs upstream 1D, (b) mass-step convergence vs BenDaniel-Duke,
                       (c) lead surface-GF residual: decimation vs exact mode-space.
fig_memory.png       : (a) gradient peak memory vs Nx (M=256), (b) checkpoint-interval trade-off at Nx=128.
Usage: python benchmarks/paper_figures.py OUTDIR
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import paperstyle  # noqa: E402

paperstyle.apply()
import numpy as np  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e6e5e0"
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5})


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def fig_verification(out: Path):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), dpi=200)
    # (a) eta sweep
    ax = axs[0]
    style(ax)
    r = rows(RES / "stage1_fv_verification/E1_eta_sweep.csv")
    key = list(r[0].keys())
    eta = np.array([float(x[key[0]]) for x in r])
    dt = np.array([float(x[key[1]]) for x in r])
    m = eta > 0
    ax.loglog(eta[m], dt[m], "o-", color=BLUE, ms=3.5, lw=1.6)
    ax.loglog(eta[m], 70.0 * eta[m], ":", color=MUTED, lw=1)
    ax.text(1.5e-6, 2.5e-3, "slope 1", color=MUTED, fontsize=7)
    ax.axhline(dt[~m][0], color=ORANGE, lw=1.2, ls="--")
    ax.text(1.2e-7, dt[~m][0] * 6, r"$\eta_{\rm dev}=0$: $2.7\times10^{-12}$", color=INK, fontsize=7)
    ax.set_xlabel(r"$\eta_{\rm dev}$ (eV)")
    ax.set_ylabel(r"max $|T-T_{\rm 1D}|$")
    ax.set_title("(a) device broadening bias", loc="left")
    # (b) mass step
    ax = axs[1]
    style(ax)
    r = rows(RES / "stage1_fv_verification/E1_mass_step.csv")
    for ratio, col, lab in (("1.0", BLUE, "uniform"), ("0.6", ORANGE, "stretched (0.6)")):
        h = np.array([float(x["h_nm"]) for x in r if x["right_cell_ratio"] == ratio])
        e = np.array([float(x["abs_err"]) for x in r if x["right_cell_ratio"] == ratio])
        ax.loglog(h, e, "o-", color=col, ms=3.5, lw=1.6, label=lab)
    hh = np.array([0.025, 0.4])
    ax.loglog(hh, 0.012 * hh**2, ":", color=MUTED, lw=1)
    ax.text(0.16, 2.2e-6, "dotted: slope 2", color=MUTED, fontsize=7)
    ax.set_xlabel("cell width $h$ (nm)")
    ax.set_ylabel(r"$|T_{\rm FV}-T_{\rm BDD}|$")
    ax.set_title("(b) mass step 0.067→0.25 $m_0$", loc="left")
    ax.set_xticks([0.025, 0.05, 0.1, 0.2, 0.4], ["0.025", "0.05", "0.1", "0.2", "0.4"], minor=False)
    ax.minorticks_off()
    ax.legend(frameon=False, loc="upper left")
    # (c) leads
    ax = axs[2]
    style(ax)
    r = rows(RES / "stage2_lead_accuracy/lead_accuracy.csv")
    for e_l, col, mk, tex in (("1e-08", BLUE, "o", "-8"), ("0.0001", ORANGE, "s", "-4")):
        mm = np.array([int(x["M"]) for x in r if x["eta_lead"] == e_l])
        rs = np.array([float(x["max_residual_sancho"]) for x in r if x["eta_lead"] == e_l])
        ax.loglog(mm, rs, mk + "-", color=col, ms=3.5, lw=1.6, label=rf"decimation, $\eta=10^{{{tex}}}$")
    mm = np.array([int(x["M"]) for x in r if x["eta_lead"] == "1e-08"])
    rm = np.array([float(x["max_residual_modes"]) for x in r if x["eta_lead"] == "1e-08"])
    ax.loglog(mm, rm, "^-", color=AQUA, ms=3.5, lw=1.6, label="exact mode space")
    ax.set_xlabel("cross-section cells $M$")
    ax.set_ylabel("surface-equation residual")
    ax.set_title("(c) lead surface GF", loc="left")
    ax.set_ylim(1e-14, 3e-3)
    ax.set_xticks([36, 144, 400], ["36", "144", "400"])
    ax.minorticks_off()
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.02), fontsize=6.5)
    fig.tight_layout(w_pad=1.2)
    paperstyle.save(fig, out / "fig_verification.png")
    plt.close(fig)


def fig_memory(out: Path):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), dpi=200)
    ax = axs[0]
    style(ax)
    r = rows(RES / "stage3c_checkpoint/S1_nx_scaling.csv")
    series = [
        ("autograd", "None", ORANGE, "o", "autograd"),
        ("reverse", "None", BLUE, "s", "custom adjoint"),
        ("reverse", "sqrt", AQUA, "^", r"custom + $\sqrt{N_x}$ checkpoints"),
    ]
    for meth, ck, col, mk, lab in series:
        sel = [x for x in r if x["method"] == meth and x["checkpoint"] == ck]
        nx = np.array([int(x["nx"]) for x in sel])
        mem = np.array([float(x["peak_rss_increase_MiB"]) for x in sel])
        ax.loglog(nx, mem, mk + "-", color=col, ms=4, lw=1.6, label=lab)
        ax.annotate(
            f"{mem[-1]:.0f}", (nx[-1], mem[-1]), xytext=(4, -2), textcoords="offset points", fontsize=7, color=INK
        )
    ax.set_xlabel("slices $N_x$ ($M=256$)")
    ax.set_ylabel("peak memory increase (MiB)")
    ax.set_title("(a) gradient memory", loc="left")
    ax.set_xlim(26, 400)
    ax.set_ylim(40, 9000)
    ax.set_xticks([32, 64, 128, 256], ["32", "64", "128", "256"])
    ax.set_yticks([64, 128, 256, 512, 1024, 2048, 4096], ["64", "128", "256", "512", "1024", "2048", "4096"])
    ax.minorticks_off()
    ax.legend(frameon=False, loc="upper left")
    ax = axs[1]
    style(ax)
    r = rows(RES / "stage3c_checkpoint/S2_interval_tradeoff.csv")
    k = np.array([int(x["checkpoint"]) for x in r])
    mem = np.array([float(x["peak_rss_increase_MiB"]) for x in r])
    live = np.array([int(x["max_live_states"]) for x in r])
    ax.semilogx(k, mem, "o-", color=BLUE, ms=4, lw=1.6, label="measured")
    ax.semilogx(k, 42 + 2 * live, "x", color=INK, ms=5, label=r"model $42+2\times$live states")
    ax.axvline(np.sqrt(127), color=MUTED, ls=":", lw=1)
    ax.text(np.sqrt(127) * 1.08, 120, r"$k=\sqrt{127}$", color=MUTED, fontsize=7)
    ax.set_xlabel("checkpoint interval $k$ ($N_x=128$, $M=256$)")
    ax.set_ylabel("peak memory increase (MiB)")
    ax.set_title("(b) interval trade-off", loc="left")
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 127], ["1", "2", "4", "8", "16", "32", "64", "127"])
    ax.minorticks_off()
    ax.legend(frameon=True, facecolor="white", edgecolor="none", loc="upper center", bbox_to_anchor=(0.5, 0.92))
    fig.tight_layout(w_pad=1.5)
    paperstyle.save(fig, out / "fig_memory.png")
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    fig_verification(out)
    fig_memory(out)
