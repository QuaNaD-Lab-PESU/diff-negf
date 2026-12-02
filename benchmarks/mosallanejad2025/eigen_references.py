"""Ex. 1 cross-section modes and Ex. 2 isolated-dot bound states: FV and independent Q1-FE,
with mesh refinement and Richardson extrapolation, compared with the paper's FE values.

Writes ``benchmarks/results/mosallanejad2025/{ex1_modes.csv, ex2_bound_states.csv, eigen_summary.json}``.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as G  # noqa: E402

from diffnegf3d import HBAR2_OVER_2M0 as H  # noqa: E402
from diffnegf3d import CartesianFVMesh, EffectiveMassField, FVDiscretization, metadata  # noqa: E402
from diffnegf3d.reference_fe import q1_eigenvalues  # noqa: E402

OUT = G.ROOT / "benchmarks" / "results" / "mosallanejad2025"


def fv_cross_section(wy, wz, k=7):
    f = G.cross_section_fields(wy, wz)
    mesh = CartesianFVMesh([1.0], wy, wz, boundary_y="dirichlet", boundary_z="dirichlet", boundary_x="neumann")
    h = FVDiscretization(mesh, EffectiveMassField(1.0, f["my"][None], f["mz"][None])).hamiltonian(f["u"][None])
    return np.sort(spla.eigsh(h.tocsc(), k=k, sigma=0.0, which="LM", return_eigenvectors=False))


def fe_cross_section(n, k=7):
    nodes = np.linspace(0, G.WIDTH, n + 1)
    f = G.cross_section_fields(np.diff(nodes), np.diff(nodes))
    return q1_eigenvalues([nodes, nodes], [H / f["my"], H / f["mz"]], f["u"], k=k)


def dot_fields(n):
    """6x6x6 nm SiO2 box with a 2x2x2 nm Si dot at the centre (assumption A5), uniform n^3 cells."""
    w = G.WIDTH / n
    c = (np.arange(n) + 0.5) * w
    inside = (c > G.CORE_LO) & (c < G.CORE_HI)
    core = inside[:, None, None] & inside[None, :, None] & inside[None, None, :]
    return w, {k: np.where(core, G.SI[k], G.OX[k]) for k in ("mx", "my", "mz", "u")}


def fv_dot(n, k=7):
    w, f = dot_fields(n)
    mesh = CartesianFVMesh(
        np.full(n, w),
        np.full(n, w),
        np.full(n, w),
        boundary_y="dirichlet",
        boundary_z="dirichlet",
        boundary_x="dirichlet",
    )
    h = FVDiscretization(mesh, EffectiveMassField(f["mx"], f["my"], f["mz"])).hamiltonian(f["u"])
    return np.sort(spla.eigsh(h.tocsc(), k=k, sigma=0.0, which="LM", return_eigenvectors=False))


def fe_dot(n, k=7):
    nodes = np.linspace(0, G.WIDTH, n + 1)
    _, f = dot_fields(n)
    return q1_eigenvalues([nodes, nodes, nodes], [H / f["mx"], H / f["my"], H / f["mz"]], f["u"], k=k)


def richardson(coarse, fine, ratio=2.0, order=2.0):
    r = ratio**order
    return (r * np.asarray(fine) - np.asarray(coarse)) / (r - 1)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["ex1", "ex2"], required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summary_path = OUT / "eigen_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if args.part == "ex1":
        run_ex1(summary)
    else:
        run_ex2(summary)
    summary_path.write_text(json.dumps(summary, indent=2))
    (OUT / f"metadata_eigen_{args.part}.json").write_text(
        json.dumps(metadata.collect(G.ROOT, experiment=f"mosallanejad2025_eigen_{args.part}"), indent=2)
    )
    print(json.dumps(summary, indent=1))


def run_ex1(summary):
    # ---------------- Ex. 1: cross-section modes
    rows = []
    fv, fe = {}, {}
    for n in [30, 60, 120, 240]:
        t0 = time.perf_counter()
        fv[n] = fv_cross_section(G.widths_uniform(n), G.widths_uniform(n))
        fe[n] = fe_cross_section(n)
        rows += [["FV-uniform", n, 6.0 / n, *np.round(fv[n], 6)], ["Q1-FE-uniform", n, 6.0 / n, *np.round(fe[n], 6)]]
        print("ex1", n, np.round(fv[n], 4), np.round(fe[n], 4), f"{time.perf_counter() - t0:.1f}s", flush=True)
    graded = G.widths_graded(20, 5)  # 30 cells/direction = 900 cells: core 0.1 nm, cladding 0.4 nm
    fv_g = fv_cross_section(graded, graded)
    rows.append(["FV-graded-900 (core 0.1, clad 0.4)", 30, -1, *np.round(fv_g, 6)])
    fv_r, fe_r = richardson(fv[120], fv[240]), richardson(fe[120], fe[240])
    ref = 0.5 * (fv_r + fe_r)
    rows += [
        ["FV-Richardson(120,240)", -1, -1, *np.round(fv_r, 6)],
        ["FE-Richardson(120,240)", -1, -1, *np.round(fe_r, 6)],
        ["reference=mean", -1, -1, *np.round(ref, 6)],
        ["paper FE (Fig. 3c)", -1, -1, *G.PAPER_EX1_MODES],
    ]
    with open(OUT / "ex1_modes.csv", "w", newline="") as f:
        csv.writer(f).writerows([["method", "cells_per_direction", "h_nm", *[f"E{i + 1}_eV" for i in range(7)]], *rows])
    summary["ex1"] = {
        "reference": ref.tolist(),
        "reference_uncertainty": np.abs(fv_r - fe_r).tolist(),
        "paper": G.PAPER_EX1_MODES,
        "paper_minus_reference": (np.array(G.PAPER_EX1_MODES) - ref).tolist(),
        "fv_uniform_900_minus_reference": (fv[30] - ref).tolist(),
        "fv_graded_900_minus_reference": (fv_g - ref).tolist(),
    }


def run_ex2(summary):
    # ---------------- Ex. 2: isolated dot bound states (h = 0.2 and 0.1333 nm; h = 0.1 exceeds 7 GB RAM)
    rows = []
    fvd, fed = {}, {}
    for n in [30, 45]:
        t0 = time.perf_counter()
        fvd[n] = fv_dot(n)
        fed[n] = fe_dot(n)
        rows += [["FV", n, 6.0 / n, *np.round(fvd[n], 6)], ["Q1-FE", n, 6.0 / n, *np.round(fed[n], 6)]]
        print("ex2 dot", n, np.round(fvd[n], 4), np.round(fed[n], 4), f"{time.perf_counter() - t0:.1f}s", flush=True)
    fvd_r, fed_r = richardson(fvd[30], fvd[45], ratio=1.5), richardson(fed[30], fed[45], ratio=1.5)
    refd = 0.5 * (fvd_r + fed_r)
    rows += [
        ["FV-Richardson(30,45)", -1, -1, *np.round(fvd_r, 6)],
        ["FE-Richardson(30,45)", -1, -1, *np.round(fed_r, 6)],
        ["reference=mean", -1, -1, *np.round(refd, 6)],
        ["paper FE (Fig. 4c)", -1, -1, *G.PAPER_EX2_BOUND, ""],
    ]
    with open(OUT / "ex2_bound_states.csv", "w", newline="") as f:
        csv.writer(f).writerows([["method", "cells_per_direction", "h_nm", *[f"E{i + 1}_eV" for i in range(7)]], *rows])
    summary["ex2_bound"] = {
        "reference": refd.tolist(),
        "reference_uncertainty": np.abs(fvd_r - fed_r).tolist(),
        "paper": G.PAPER_EX2_BOUND,
        "fv_h0.2": fvd[30].tolist(),
        "fe_h0.2": fed[30].tolist(),
        "fv_h0.1333": fvd[45].tolist(),
        "fe_h0.1333": fed[45].tolist(),
    }


if __name__ == "__main__":
    main()
