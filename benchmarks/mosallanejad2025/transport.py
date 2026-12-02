"""Ex. 1 and Ex. 2 transmission via exact parity-sector RGF + peak refinement.

Cases (cross-section mesh / x mesh):
  ex1-uniform, ex1-graded       : core-clad wire, 12 nm, 40 x-cells, T(E) on 0..2 eV (10 meV)
  ex2-uniform, ex2-graded       : 1DEG-0DEG-1DEG, scan 0.45..1.70 eV (2 meV), then refine every
                                  local maximum of each parity sector (bounded golden search, 1e-7 eV)
  ex2-uniform-xfine             : as ex2-uniform with x grid halved (wires 0.125, fine region 0.0625 nm),
                                  refining only near the ex2-uniform peaks (x-convergence check)
  ex2-uniform45                 : 45x45 uniform cross-section (0.1333 nm), refining near the ex2-uniform peaks
                                  (+-40 meV windows) for cross-section convergence / Richardson extrapolation

Cross-section meshes: "uniform" = 30x30 cells of 0.2 nm; "graded" = interface-graded 30x30 (geometry.py).
Leads: exact retarded diagonal-hop solver (E + i0+); eta_device = 0.
Output: ``benchmarks/results/mosallanejad2025/<case>_scan.csv`` and ``<case>_peaks.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as G  # noqa: E402

from diffnegf3d import metadata  # noqa: E402
from diffnegf3d.symmetry import check_sectors, parity_sectors, sector_transmission  # noqa: E402

OUT = G.ROOT / "benchmarks" / "results" / "mosallanejad2025"
SECTOR_NAMES = ["y-even,z-even", "y-odd,z-even", "y-even,z-odd", "y-odd,z-odd"]


def build(case: str):
    if case == "ex2-uniform45":
        w = G.widths_uniform(45)
        return G.ex2_device(w, w)
    w = G.widths_uniform(30) if "uniform" in case else G.widths_interface_graded()
    if case.startswith("ex1"):
        return G.ex1_device(w, w)
    if case.endswith("xfine"):
        return G.ex2_device(w, w, h_wire=0.125, h_fine=0.0625)
    return G.ex2_device(w, w)


def scan(disc, u, sectors, energies, path: Path, chunk: int = 20):
    done = {}
    if path.exists():
        for row in csv.DictReader(open(path)):
            done[round(float(row["E_eV"]), 9)] = row
    todo = [e for e in energies if round(e, 9) not in done]
    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["E_eV", "T_total", *[f"T_{n}" for n in SECTOR_NAMES]])
        for i in range(0, len(todo), chunk):
            es = np.array(todo[i : i + chunk])
            ts = sector_transmission(disc, u, es, sectors)
            for k, e in enumerate(es):
                w.writerow([f"{e:.9f}", f"{ts[:, k].sum():.12g}", *[f"{v:.12g}" for v in ts[:, k]]])
            f.flush()
            print(f"  {path.name}: {min(i + chunk, len(todo))}/{len(todo)}", flush=True)
    rows = list(csv.DictReader(open(path)))
    e = np.array([float(r["E_eV"]) for r in rows])
    t = np.array([[float(r[f"T_{n}"]) for n in SECTOR_NAMES] for r in rows])
    order = np.argsort(e)
    return e[order], t[order]


def refine_peaks(disc, u, sectors, e, t, min_height=1e-3, windows=None, hwhm=True, partial_path=None):
    """Refine local maxima of each sector's T(E) to 1e-7 eV with a bounded scalar search.

    ``partial_path``: CSV of already refined peaks (resumable); a window whose sector already has a
    finished peak inside it is skipped. ``hwhm=False`` skips the half-width bisection.
    """
    peaks = []
    done = []
    if partial_path is not None and Path(partial_path).exists():
        done = list(csv.DictReader(open(partial_path)))
        peaks = [{k: (v if k == "sector" else float(v)) for k, v in r.items()} for r in done]
    cands = []
    if windows is None:
        de = np.median(np.diff(e)) if len(e) > 1 else 2e-3
        for s in range(len(sectors)):
            ts = t[:, s]
            for i in range(1, len(e) - 1):
                if ts[i] > ts[i - 1] and ts[i] >= ts[i + 1] and ts[i] > min_height:
                    cands.append((s, e[i] - de, e[i] + de))
    else:
        cands = windows
    for s, lo, hi in cands:
        if any(
            r["sector"] == SECTOR_NAMES[s] and lo <= float(r["E_peak_eV"]) <= hi and r["HWHM_meV"] != "nan"
            for r in done
        ):
            continue

        def neg(x, s=s):
            return -float(sector_transmission(disc, u, [x], [sectors[s]])[0, 0])

        for _ in range(4):  # expand the window if the maximum sits on its edge
            res = minimize_scalar(neg, bounds=(lo, hi), method="bounded", options={"xatol": 1e-7})
            span = hi - lo
            if res.x - lo < 0.02 * span:
                lo, hi = lo - span / 2, hi - span / 2
            elif hi - res.x < 0.02 * span:
                lo, hi = lo + span / 2, hi + span / 2
            else:
                break
        e0 = float(res.x)
        # half-width at half maximum by bisection on each side (within +-20 meV)
        tmax = -res.fun

        def half(direction, e0=e0, tmax=tmax, neg=neg):
            a, b = e0, e0 + direction * 0.02
            if -neg(b) > tmax / 2:
                return np.nan
            for _ in range(30):
                mid = 0.5 * (a + b)
                if -neg(mid) > tmax / 2:
                    a = mid
                else:
                    b = mid
            return abs(0.5 * (a + b) - e0)

        hw = 0.5 * (half(-1) + half(+1)) if hwhm else -1.0
        peaks.append({"sector": SECTOR_NAMES[s], "E_peak_eV": e0, "T_peak": tmax, "HWHM_meV": 1e3 * hw})
        if partial_path is not None:
            _write_peaks(partial_path, sorted(peaks, key=lambda p: p["E_peak_eV"]))
        print(f"  peak {SECTOR_NAMES[s]:14s} E={e0:.6f} T={tmax:.4f} HWHM={1e3 * hw:.3f} meV", flush=True)
    return sorted(peaks, key=lambda p: p["E_peak_eV"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--case",
        required=True,
        choices=["ex1-uniform", "ex1-graded", "ex2-uniform", "ex2-graded", "ex2-uniform-xfine", "ex2-uniform45"],
    )
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    disc, u = build(args.case)
    sectors = parity_sectors(disc.mesh.ny, disc.mesh.nz)
    off = check_sectors(disc, u, sectors)
    print(f"{args.case}: Nx={disc.mesh.nx} M={disc.mesh.m} off-sector={off:.1e}", flush=True)
    assert off < 1e-12
    info = {"case": args.case, "nx": disc.mesh.nx, "M": disc.mesh.m, "off_sector_coupling": off}
    if args.case.startswith("ex1"):
        e, t = scan(disc, u, sectors, list(np.round(np.arange(0.005, 2.0, 0.01), 6)), OUT / f"{args.case}_scan.csv")
        info["n_energies"] = len(e)
    elif args.case in ("ex2-uniform-xfine", "ex2-uniform45"):
        ref = list(csv.DictReader(open(OUT / "ex2-uniform_peaks.csv")))
        half = 0.01 if args.case.endswith("xfine") else 0.04
        lo_shift = 0.0 if args.case.endswith("xfine") else 0.01  # finer cross-section raises energies
        windows = [
            (
                SECTOR_NAMES.index(r["sector"]),
                float(r["E_peak_eV"]) - half + lo_shift,
                float(r["E_peak_eV"]) + half + lo_shift,
            )
            for r in ref
        ]
        if args.case.endswith("xfine"):  # broad peaks shift ~10 meV: widen their windows
            windows = [(s_, lo - 0.01, hi + 0.01) for s_, lo, hi in windows]
        ppath = OUT / f"{args.case}_peaks.csv"
        if ppath.exists():  # drop failed (edge-trapped, nan width) entries before resuming
            keep = [r for r in csv.DictReader(open(ppath)) if r["HWHM_meV"] != "nan"]
            _write_peaks(ppath, keep)
        peaks = refine_peaks(disc, u, sectors, None, None, windows=windows, hwhm=False, partial_path=ppath)
        _write_peaks(ppath, sorted(peaks, key=lambda p: p["E_peak_eV"]))
        info["peaks"] = peaks
    else:
        e, t = scan(disc, u, sectors, list(np.round(np.arange(0.45, 1.7001, 0.002), 6)), OUT / f"{args.case}_scan.csv")
        peaks = refine_peaks(disc, u, sectors, e, t)
        _write_peaks(OUT / f"{args.case}_peaks.csv", peaks)
        info["peaks"] = peaks
    info["wall_s"] = time.perf_counter() - t0
    info["metadata"] = metadata.collect(G.ROOT, experiment=f"mosallanejad2025_{args.case}")
    (OUT / f"{args.case}_info.json").write_text(json.dumps(info, indent=2, default=float))
    print(f"done {args.case} in {info['wall_s']:.0f} s", flush=True)


def _write_peaks(path, peaks):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sector", "E_peak_eV", "T_peak", "HWHM_meV"])
        w.writeheader()
        w.writerows(peaks)


if __name__ == "__main__":
    main()
