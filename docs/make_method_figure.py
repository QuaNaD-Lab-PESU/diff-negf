"""Overview graphic for the README (docs/method_overview.png).

Every data panel uses real output from this repository:
  * the 3D device is the best confirmed mode-filter design (benchmarks/results/inverse_design_3d);
  * T(E) curves are the dense-oracle re-evaluations stored in verify.json;
  * the gradient map is dJ/dtheta of the plain wire at the first optimiser step, computed here
    by the differentiable RGF (mass path included).
Run:  python docs/make_method_figure.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks" / "inverse_design_3d"))
import mode_filter as mf  # noqa: E402

RES = ROOT / "benchmarks" / "results" / "inverse_design_3d"
OUT = ROOT / "docs" / "method_overview.png"

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, OXIDE, PANEL = "#0b0b0b", "#52514e", "#e6e5e0", "#c9c7c0", "#f6f5f1"
DIVERGE = LinearSegmentedColormap.from_list("div", [BLUE, "#f2f1ec", ORANGE])


def best_design():
    verify = json.loads((RES / "verify.json").read_text())
    cands = {k: v for k, v in verify["results"].items() if k.startswith("exact_wire") and k.endswith("_v2")}
    name = min(cands, key=lambda k: cands[k]["J_binarized"])
    rho = (np.load(RES / f"rho_{name}.npy") > 0.5)
    return name, rho, verify


def first_gradient():
    energies = np.array(json.loads((RES / "setup.json").read_text())["energies"])
    des = mf.Design(energies)
    theta = torch.tensor(mf.wire_theta(), requires_grad=True)
    j, _ = des.objective(theta, 1.0)
    (g,) = torch.autograd.grad(j, theta)
    return g.numpy()


def panel_box(fig, rect, number, title):
    ax = fig.add_axes(rect)
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.03",
                                transform=ax.transAxes, facecolor=PANEL, edgecolor="none", zorder=-5))
    ax.text(0.035, 0.955, number, transform=ax.transAxes, fontsize=13, fontweight="bold", color="white",
            ha="center", va="center", bbox=dict(boxstyle="circle,pad=0.25", facecolor=INK, edgecolor="none"))
    ax.text(0.035 + 0.042 * 0.31 / rect[2], 0.955, title, transform=ax.transAxes, fontsize=13.5, fontweight="bold", color=INK, va="center")
    return ax


def draw_device(fig, rect, rho_design):
    ax = fig.add_axes(rect, projection="3d")
    nx = mf.NX
    full = np.zeros((nx, mf.NY, mf.NZ), bool)
    full[:, mf.CORE, mf.CORE] = True
    full[mf.DESIGN] = rho_design
    lead = np.zeros_like(full)
    lead[: mf.DESIGN.start] = full[: mf.DESIGN.start]
    lead[mf.DESIGN.stop:] = full[mf.DESIGN.stop:]
    des = np.zeros_like(full)
    des[mf.DESIGN] = full[mf.DESIGN]
    colors = np.empty(full.shape, object)
    colors[lead] = "#9fc1ea"
    colors[des] = BLUE
    ax.voxels(full, facecolors=colors, edgecolor="#ffffff", linewidth=0.25)
    # oxide cladding as a wireframe box
    for (a, b) in [((0, 0, 0), (nx, 0, 0)), ((0, 10, 0), (nx, 10, 0)), ((0, 0, 10), (nx, 0, 10)),
                   ((0, 10, 10), (nx, 10, 10))]:
        ax.plot(*zip(a, b), color=OXIDE, lw=1.0)
    for x in (0, mf.DESIGN.start, mf.DESIGN.stop, nx):
        sq = np.array([(x, 0, 0), (x, 10, 0), (x, 10, 10), (x, 0, 10), (x, 0, 0)])
        ax.plot(sq[:, 0], sq[:, 1], sq[:, 2], color=OXIDE if x in (0, nx) else MUTED,
                lw=1.0 if x in (0, nx) else 1.3, ls="-" if x in (0, nx) else "--")
    ax.set_box_aspect((nx, 10, 10))
    ax.view_init(elev=22, azim=-58)
    ax.set_axis_off()
    ax.set_facecolor((0, 0, 0, 0))
    ax.patch.set_alpha(0)
    ax.set_xlim(0, nx)
    ax.set_ylim(0, 10)
    ax.set_zlim(0, 10)
    return ax


def main():
    name, rho, verify = best_design()
    grad = first_gradient()

    fig = plt.figure(figsize=(16, 9.4), dpi=170)
    fig.patch.set_facecolor("white")
    fig.text(0.02, 0.965, "diff-negf 3D: gradients of quantum transmission with respect to the device itself",
             fontsize=18, fontweight="bold", color=INK)
    fig.text(0.02, 0.932, "Potential, effective mass and interface positions are all differentiable; "
             "one reverse sweep gives the gradient for every voxel.", fontsize=12.5, color=MUTED)

    # ---------- panel 1: the device ----------
    a1 = panel_box(fig, [0.02, 0.47, 0.31, 0.44], "1", "Describe the 3D device")
    draw_device(fig, [0.015, 0.50, 0.32, 0.36], rho)
    a1.text(0.06, 0.135, "Si core (blue), SiO$_2$ cladding (box outline)", transform=a1.transAxes,
            fontsize=10.5, color=MUTED)
    a1.text(0.06, 0.05, "design variables per voxel:  $U(\\mathbf{r})$,  $m^*_{x,y,z}(\\mathbf{r})$,  "
            "interface positions", transform=a1.transAxes, fontsize=10.5, color=INK)
    a1.text(0.07, 0.66, "lead L", transform=a1.transAxes, fontsize=10.5, color=MUTED)
    a1.text(0.875, 0.36, "lead R", transform=a1.transAxes, fontsize=10.5, color=MUTED)
    a1.text(0.36, 0.86, "design region", transform=a1.transAxes, fontsize=10.5, color=INK, fontweight="bold")

    # ---------- panel 2: slices + sweeps ----------
    a2 = panel_box(fig, [0.345, 0.47, 0.32, 0.44], "2", "Slice it and sweep along x")
    a2.set_xlim(0, 1)
    a2.set_ylim(0, 1)
    n_show = 6
    xs = np.linspace(0.17, 0.83, n_show)
    w = 0.075
    for i, x0 in enumerate(xs):
        s = mf.DESIGN.start + 2 * i
        img = np.zeros((mf.NY, mf.NZ))
        full = np.zeros((mf.NX, mf.NY, mf.NZ))
        full[:, mf.CORE, mf.CORE] = 1
        full[mf.DESIGN] = rho
        img = full[s].T
        sub = a2.inset_axes([x0 - w / 2, 0.47, w, w * 16 / 7 * 0.44 / 0.44 * 0.95])
        sub.imshow(img, origin="lower", cmap=matplotlib.colors.ListedColormap([OXIDE, BLUE]), vmin=0, vmax=1)
        sub.set_xticks([])
        sub.set_yticks([])
        for sp in sub.spines.values():
            sp.set_color(MUTED)
        a2.text(x0, 0.43, f"$H_{{{i + 1}}}$" if i < n_show - 1 else "$H_{N}$", ha="center", fontsize=11, color=INK)
    a2.text(0.055, 0.56, "$\\Sigma_L$", fontsize=14, color=INK, ha="center")
    a2.text(0.945, 0.56, "$\\Sigma_R$", fontsize=14, color=INK, ha="center")
    for i in range(n_show - 1):
        a2.add_patch(FancyArrowPatch((xs[i] + 0.035, 0.78), (xs[i + 1] - 0.035, 0.78), arrowstyle="-|>",
                                     mutation_scale=13, color=BLUE, lw=2))
        a2.add_patch(FancyArrowPatch((xs[i + 1] - 0.035, 0.33), (xs[i] + 0.035, 0.33), arrowstyle="-|>",
                                     mutation_scale=13, color=ORANGE, lw=2))
    a2.text(0.5, 0.835, "forward RGF:  $g_i = (E - H_i - \\Sigma_i)^{-1}$  →  $T(E)$", ha="center",
            fontsize=11.5, color=BLUE)
    a2.text(0.5, 0.235, "reverse (adjoint) sweep  ←  $\\partial J/\\partial H_i$ for every slice",
            ha="center", fontsize=11.5, color=ORANGE)
    a2.text(0.5, 0.10, "cost $O(N_x M^3)$ both ways · leads by a Stein-equation adjoint\n"
            "· checkpointed slices keep memory low", ha="center", fontsize=10.2, color=MUTED, linespacing=1.4)

    # ---------- panel 3: transmission ----------
    a3 = panel_box(fig, [0.68, 0.47, 0.30, 0.44], "3", "Score the transmission")
    ax3 = fig.add_axes([0.725, 0.6, 0.235, 0.255])
    e = np.array(verify["fine_energies"])
    res = verify["results"]
    setup = json.loads((RES / "setup.json").read_text())
    lo, hi = setup["window_eV"]
    ax3.axvspan(lo, hi, color=GRID, lw=0)
    ax3.text((lo + hi) / 2, 2.32, "target: T = 1", ha="center", fontsize=10, color=MUTED)
    ax3.plot(e, res["uniform"]["T_fine"], color=BLUE, lw=2, label="plain wire")
    ax3.plot(e, res[name]["T_fine"], color=AQUA, lw=2.2, label="inverse design")
    ax3.set_ylim(-0.05, 2.55)
    ax3.set_xlim(e[0], e[-1])
    ax3.set_xlabel("E (eV)", fontsize=11, color=INK)
    ax3.set_ylabel("T(E)", fontsize=11, color=INK)
    ax3.tick_params(labelsize=9.5, colors=MUTED)
    for sd in ("top", "right"):
        ax3.spines[sd].set_visible(False)
    ax3.grid(True, color=GRID, lw=0.7)
    ax3.legend(frameon=False, fontsize=9.5, loc="lower right")
    a3.text(0.5, 0.05, "$J = \\langle (T(E_k) - 1)^2 \\rangle_k$  over the window", transform=a3.transAxes,
            ha="center", fontsize=11.5, color=INK)

    # ---------- panel 4: gradient ----------
    a4 = panel_box(fig, [0.345, 0.04, 0.635, 0.39], "4", "Get the gradient for every voxel, then update")
    gs = [0, 3, 6, 9, 11]
    vmax = np.abs(grad).max()
    for k, s in enumerate(gs):
        sub = fig.add_axes([0.372 + k * 0.08, 0.15, 0.07, 0.07 * 16 / 9.4])
        sub.imshow(grad[s].T, origin="lower", cmap=DIVERGE, vmin=-vmax, vmax=vmax)
        sub.set_xticks([])
        sub.set_yticks([])
        for sp in sub.spines.values():
            sp.set_color(GRID)
        sub.set_title(f"slice {s + 1}", fontsize=10, color=MUTED, pad=3)
    cax = fig.add_axes([0.372, 0.095, 0.39, 0.012])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=DIVERGE, norm=plt.Normalize(-1, 1)), cax=cax,
                      orientation="horizontal")
    cb.set_ticks([-1, 0, 1])
    cb.set_ticklabels(["add Si here", "0", "add oxide here"])
    cb.ax.tick_params(labelsize=9.5, colors=MUTED, length=0)
    cb.outline.set_visible(False)
    a4.text(0.75, 0.80, "$\\partial J / \\partial \\theta$ of the plain wire\n(first optimiser step)",
            transform=a4.transAxes, fontsize=11.5, color=INK, va="top", linespacing=1.4)
    a4.text(0.75, 0.56, "Adam step + density filter\nand projection; repeat until\nthe design is binary.",
            transform=a4.transAxes, fontsize=11, color=MUTED, va="top", linespacing=1.4)
    a4.text(0.75, 0.10, "one reverse sweep covers all voxels;\nup to 16× less memory than autograd\n(with $\\sqrt{N_x}$ checkpoints, $N_x$ = 256)",
            transform=a4.transAxes, fontsize=10.2, color=MUTED, va="bottom", linespacing=1.4)

    # ---------- panel 5: the result, small ----------
    a5 = panel_box(fig, [0.02, 0.04, 0.31, 0.39], "", "")
    a5.texts[0].set_visible(False)
    a5.text(0.06, 0.86, "What you get", transform=a5.transAxes, fontsize=13.5, fontweight="bold", color=INK)
    lines = [
        ("Exact gradients", "checked against finite differences and an\nindependent dense NumPy oracle"),
        ("Geometry derivatives pay off", "moving interfaces beat the frozen-geometry\narm in 20/20 paired seeds (median 3.3×)"),
        ("Material derivatives too", "effective-mass fields enter the same\nadjoint, at no extra sweep"),
    ]
    for i, (h, t) in enumerate(lines):
        y = 0.72 - i * 0.25
        a5.add_patch(Rectangle((0.06, y - 0.15), 0.012, 0.19, transform=a5.transAxes,
                               color=[BLUE, ORANGE, AQUA][i], lw=0))
        a5.text(0.10, y, h, transform=a5.transAxes, fontsize=11.5, fontweight="bold", color=INK, va="bottom")
        a5.text(0.10, y - 0.02, t, transform=a5.transAxes, fontsize=10, color=MUTED, va="top",
                linespacing=1.35)

    # ---------- arrows between panels ----------
    for (x0, y0), (x1, y1), rad in [((0.333, 0.69), (0.345, 0.69), 0), ((0.667, 0.69), (0.68, 0.69), 0),
                                    ((0.83, 0.47), (0.83, 0.43), 0)]:
        fig.add_artist(FancyArrowPatch((x0, y0), (x1, y1), transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=22, color=INK, lw=2.2, connectionstyle=f"arc3,rad={rad}"))
    fig.add_artist(FancyArrowPatch((0.345, 0.30), (0.20, 0.47), transform=fig.transFigure, arrowstyle="-|>",
                                   mutation_scale=22, color=AQUA, lw=2.6, connectionstyle="arc3,rad=-0.35"))
    fig.text(0.233, 0.455, "update the device", fontsize=11, color=AQUA, fontweight="bold", ha="left")

    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print("wrote", OUT, "| design:", name, "| |grad| max:", vmax)


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


# ----------------------------------------------------------------------------------------------
# Paper version: 2x2 panels, Latin Modern type, no headline or summary panel.
# python docs/make_method_figure.py --paper OUTDIR   ->  OUTDIR/fig_overview.pdf
# ----------------------------------------------------------------------------------------------
def main_paper(outdir: Path):
    """Four panels stacked (a) to (d) at the SIAM text width, one update arrow from (d) back to (a)."""
    from mpl_toolkits.mplot3d import proj3d

    sys.path.insert(0, str(ROOT / "benchmarks"))
    import paperstyle

    paperstyle.apply()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.linewidth": 0.7})
    name, rho, verify = best_design()
    grad = first_gradient()
    full = np.zeros((mf.NX, mf.NY, mf.NZ))
    full[:, mf.CORE, mf.CORE] = 1
    full[mf.DESIGN] = rho

    W, H = 5.125, 6.25  # SIAM text width
    fig = plt.figure(figsize=(W, H), dpi=300)
    fig.patch.set_facecolor("white")
    X0 = 0.075  # left gutter holds the update arrow
    ROW = {"a": 0.995, "b": 0.745, "c": 0.5, "d": 0.22}  # heading baselines (tops)

    def head(letter, text):
        y = ROW[letter]
        fig.text(X0, y, f"({letter})", fontsize=8.5, fontweight="bold", color=INK, va="top")
        fig.text(X0 + 0.05, y, text, fontsize=8.5, color=INK, va="top")

    def down(y0, y1, label):
        x = 0.9
        fig.add_artist(FancyArrowPatch((x, y0), (x, y1), transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=9, color=INK, lw=0.9, shrinkA=0, shrinkB=0))
        fig.text(x - 0.015, (y0 + y1) / 2, label, fontsize=7, color=INK, ha="right", va="center")

    # (a) device ----------------------------------------------------------------------------------
    head("a", "Device and design variables")
    ax_dev = draw_device(fig, [X0 + 0.04, 0.77, 0.46, 0.2], rho)
    fig.canvas.draw()

    def fig_xy(x, y, z):
        xs_, ys_, _ = proj3d.proj_transform(x, y, z, ax_dev.get_proj())
        return fig.transFigure.inverted().transform(ax_dev.transData.transform((xs_, ys_)))

    nx = mf.NX
    corners = np.array([fig_xy(x, y, z) for x in (0, nx) for y in (0, 10) for z in (0, 10)])
    lm, rm = fig_xy(0, 5, 5), fig_xy(nx, 5, 5)
    fig.text(corners[:, 0].min() - 0.006, lm[1], "lead L", fontsize=7, color=MUTED, ha="right", va="center")
    fig.text(corners[:, 0].max() + 0.006, rm[1], "lead R", fontsize=7, color=MUTED, ha="left", va="center")
    top = fig_xy((mf.DESIGN.start + mf.DESIGN.stop) / 2, 5, 10)
    fig.text(top[0], corners[:, 1].max() + 0.006, "design region (dashed)", fontsize=7, color=INK, ha="center",
             va="bottom")
    tx = 0.66
    fig.text(tx, 0.92, "design variables per cell:", fontsize=7.5, color=INK)
    fig.text(tx, 0.888, r"potential $U(\mathbf{r})$", fontsize=7.5, color=INK)
    fig.text(tx, 0.861, r"effective masses $m^*_{x,y,z}(\mathbf{r})$", fontsize=7.5, color=INK)
    fig.text(tx, 0.834, "interface positions (cell widths)", fontsize=7.5, color=INK)
    fig.text(tx, 0.795, "Si core (blue), SiO$_2$ cladding (outline)", fontsize=7, color=MUTED)

    # (b) slices and sweeps --------------------------------------------------------------------------
    head("b", "Slice-wise forward and adjoint sweeps")
    ab = fig.add_axes([X0, 0.575, 1 - X0, 0.15])
    ab.set_axis_off()
    ab.set_xlim(0, 1)
    ab.set_ylim(0, 1)
    n_show = 6
    xs = np.linspace(0.14, 0.78, n_show)
    w = 0.075
    cmap01 = matplotlib.colors.ListedColormap([OXIDE, BLUE])
    for i, x0 in enumerate(xs):
        sl = mf.DESIGN.start + 2 * i
        sub = ab.inset_axes([x0 - w / 2, 0.36, w, w * ((1 - X0) * W) / (0.15 * H)])
        sub.imshow(full[sl].T, origin="lower", cmap=cmap01, vmin=0, vmax=1)
        sub.set_xticks([])
        sub.set_yticks([])
        for sp in sub.spines.values():
            sp.set_color(MUTED)
            sp.set_linewidth(0.6)
        ab.text(x0, 0.24, f"$H_{{{i + 1}}}$" if i < n_show - 1 else "$H_{N_x}$", ha="center", fontsize=7.5,
                color=INK)
    ab.text(0.05, 0.47, r"$\Sigma_L$", fontsize=8.5, color=INK, ha="center")
    ab.text(0.87, 0.47, r"$\Sigma_R$", fontsize=8.5, color=INK, ha="center")
    ab.add_patch(FancyArrowPatch((xs[0] - 0.04, 0.8), (xs[-1] + 0.04, 0.8), arrowstyle="-|>", mutation_scale=9,
                                 color=BLUE, lw=1.2))
    ab.add_patch(FancyArrowPatch((xs[-1] + 0.04, 0.08), (xs[0] - 0.04, 0.08), arrowstyle="-|>",
                                 mutation_scale=9, color=ORANGE, lw=1.2))
    ab.text(0.46, 0.88, r"forward RGF: $g_i=(E-H_i-\Sigma_i)^{-1}$, then $T(E)$", ha="center", fontsize=7.5,
            color=BLUE)
    ab.text(0.46, -0.04, r"reverse sweep: $\partial J/\partial H_i$, then $\partial J/\partial\theta$; "
            r"both $O(N_x M^3)$", ha="center", va="top", fontsize=7.5, color=ORANGE)

    # (c) transmission -----------------------------------------------------------------------------------
    head("c", r"Objective $J=\langle (T(E_k)-1)^2\rangle_k$ over the energy window")
    ac = fig.add_axes([X0 + 0.085, 0.3, 0.47, 0.155])
    e = np.array(verify["fine_energies"])
    res = verify["results"]
    setup = json.loads((RES / "setup.json").read_text())
    lo, hi = setup["window_eV"]
    ac.axvspan(lo, hi, color=GRID, lw=0)
    ac.text((lo + hi) / 2, 2.25, "window", ha="center", fontsize=7, color=MUTED)
    ac.plot(e, res["uniform"]["T_fine"], color=BLUE, lw=1.2, label="plain wire")
    ac.plot(e, res[name]["T_fine"], color=AQUA, lw=1.4, label="optimised design")
    ac.set_ylim(-0.05, 2.5)
    ac.set_xlim(e[0], e[-1])
    ac.set_xlabel(r"$E$ (eV)", labelpad=1)
    ac.set_ylabel(r"$T(E)$")
    for sd in ("top", "right"):
        ac.spines[sd].set_visible(False)
    ac.legend(frameon=False, loc="center left", bbox_to_anchor=(1.03, 0.5), handlelength=1.6)

    # (d) gradient ------------------------------------------------------------------------------------------
    head("d", r"Gradient $\partial J/\partial\theta$ of the plain wire, first optimiser step")
    gs = [0, 3, 6, 9, 11]
    vmax = np.abs(grad).max()
    pw = 0.105
    for k, sl in enumerate(gs):
        sub = fig.add_axes([X0 + 0.02 + k * 0.122, 0.065, pw, pw * W / H])
        sub.imshow(grad[sl].T, origin="lower", cmap=DIVERGE, vmin=-vmax, vmax=vmax)
        sub.set_xticks([])
        sub.set_yticks([])
        for sp in sub.spines.values():
            sp.set_color(MUTED)
            sp.set_linewidth(0.6)
        sub.set_title(f"slice {sl + 1}", fontsize=7, color=MUTED, pad=2)
    cax = fig.add_axes([0.725, 0.07, 0.014, 0.075])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=DIVERGE, norm=plt.Normalize(-1, 1)), cax=cax)
    cb.set_ticks([-1, 0, 1])
    cb.set_ticklabels([r"$<0$: favours Si", "0", r"$>0$: favours SiO$_2$"])
    cb.ax.tick_params(labelsize=7, colors=INK, length=0)
    cb.outline.set_visible(False)
    fig.text(X0 + 0.02, 0.012, "Adam step with density filter and projection, then repeat", fontsize=7,
             color=MUTED)

    # arrows: a -> b -> c -> d down the right, one update arrow from d back up to a on the left -----------
    down(0.77, 0.74, "assemble")
    down(0.535, 0.5, r"$T(E)$")
    down(0.255, 0.22, "adjoint")
    xl, ya, yd = 0.022, 0.87, 0.105
    fig.add_artist(plt.Line2D([X0 + 0.005, xl, xl], [yd, yd, ya], transform=fig.transFigure, color=INK, lw=0.9))
    fig.add_artist(FancyArrowPatch((xl, ya), (X0 + 0.03, ya), transform=fig.transFigure, arrowstyle="-|>",
                                   mutation_scale=9, color=INK, lw=0.9, shrinkA=0, shrinkB=0))
    fig.text(xl - 0.006, (ya + yd) / 2, r"update $\theta$ and repeat", fontsize=7, color=INK, rotation=90,
             ha="right", va="center")

    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / "fig_overview.pdf"
    fig.savefig(out, facecolor="white")
    fig.savefig(outdir / "fig_overview_check.png", facecolor="white", dpi=200)
    print("wrote", out)


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "--paper":
    main_paper(Path(sys.argv[2]))
