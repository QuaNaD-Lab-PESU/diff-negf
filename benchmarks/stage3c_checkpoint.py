"""Stage 3c: memory/recompute trade-off of the checkpointed reverse adjoint.

Full gradient (all parameters, pattern assembly) of T at NE energies for a uniform wire
(M = 16x16 = 256 unless stated). Two protocols per configuration, each in a fresh subprocess:

* ``mem``: peak RSS increase with ``MALLOC_MMAP_THRESHOLD_=131072`` (see stage3_adjoint_cost.py).
* ``time``: median wall time of 3 forward+backward runs with the default allocator.

Sweeps:
  S1: Nx in {32, 64, 128, 256}: autograd, reverse, reverse+sqrt checkpointing, sensitivity.
  S2: Nx = 128, checkpoint interval k in {1, 2, 4, 8, 11, 16, 32, 64, 127}.

Usage: ``python benchmarks/stage3c_checkpoint.py --sweeps S1`` (or S2). Writes
``benchmarks/results/stage3c_checkpoint/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "results" / "stage3c_checkpoint"

SNIPPET = r"""
import sys, gc, ctypes, threading, time, os, numpy as np, torch
sys.path.insert(0, {src!r})
from diffnegf3d import CartesianFVMesh, EffectiveMassField, FVDiscretization, LeadSpec
from diffnegf3d.torch_assembly import FVParams
from diffnegf3d import adjoint as adj
PAGE = os.sysconf("SC_PAGE_SIZE")
def rss():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * PAGE
def build(nx, ny, nz):
    mesh = CartesianFVMesh.uniform((nx, ny, nz), (0.5, 1.0, 1.0))
    lead = LeadSpec(0.5)
    return FVDiscretization(mesh, EffectiveMassField.constant(mesh.shape, 0.067), lead, lead)
nx, side, ne, method, ckpt, mode = {nx}, {side}, {ne}, {method!r}, {ckpt!r}, {mode!r}
e = np.linspace(0.6, 1.4, ne)
u = 0.1*np.random.default_rng(0).random((nx, side, side))
def run(disc, uu):
    p = FVParams.from_discretization(disc, uu)
    t = adj.transmission_from_params(p, e, method=method, checkpoint=ckpt)
    t.sum().backward()
run(build(3, side, side), np.zeros((3, side, side)))
disc = build(nx, side, side)
if mode == "mem":
    gc.collect(); ctypes.CDLL("libc.so.6").malloc_trim(0)
    base = rss(); peak = [base]; stop = [False]
    def sampler():
        while not stop[0]:
            peak[0] = max(peak[0], rss()); time.sleep(0.0005)
    th = threading.Thread(target=sampler); th.start()
    run(disc, u)
    stop[0] = True; th.join()
    st = adj.LAST_BACKWARD_STATS
    print("RESULT", peak[0] - base, st.get("n_solves", -1), st.get("n_recomputed", -1), st.get("max_live_states", -1))
else:
    ts = []
    for _ in range(3):
        t0 = time.perf_counter(); run(disc, u); ts.append(time.perf_counter() - t0)
    print("RESULT", float(np.median(ts)))
"""


def measure(nx, side, ne, method, ckpt, mode):
    code = SNIPPET.format(src=str(ROOT / "src"), nx=nx, side=side, ne=ne, method=method, ckpt=ckpt, mode=mode)
    env = dict(os.environ)
    if mode == "mem":
        env["MALLOC_MMAP_THRESHOLD_"] = "131072"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("RESULT")][-1].split()[1:]
    return [float(x) for x in line]


HEADER = [
    "nx",
    "M",
    "NE",
    "method",
    "checkpoint",
    "peak_rss_increase_MiB",
    "median_fwd_bwd_s",
    "backward_solves",
    "recomputed_states",
    "max_live_states",
]


def row(nx, side, ne, method, ckpt):
    mem, solves, recomp, live = measure(nx, side, ne, method, ckpt, "mem")
    (t,) = measure(nx, side, ne, method, ckpt, "time")
    r = [
        nx,
        side * side,
        ne,
        method,
        str(ckpt),
        round(mem / 2**20, 2),
        round(t, 4),
        int(solves),
        int(recomp),
        int(live),
    ]
    print(r, flush=True)
    return r


def main():
    sys.path.insert(0, str(ROOT / "src"))
    from diffnegf3d import metadata

    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", default="S1")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if "S1" in args.sweeps:
        rows = []
        for nx in [32, 64, 128, 256]:
            for method, ckpt in [("autograd", None), ("reverse", None), ("reverse", "sqrt"), ("sensitivity", None)]:
                rows.append(row(nx, 16, 1, method, ckpt))
        with open(OUT / "S1_nx_scaling.csv", "w", newline="") as f:
            csv.writer(f).writerows([HEADER, *rows])
    if "S2" in args.sweeps:
        rows = []
        for k in [1, 2, 4, 8, 11, 16, 32, 64, 127]:
            rows.append(row(128, 16, 1, "reverse", k))
        with open(OUT / "S2_interval_tradeoff.csv", "w", newline="") as f:
            csv.writer(f).writerows([HEADER, *rows])
    (OUT / f"metadata_{args.sweeps}.json").write_text(
        json.dumps(metadata.collect(ROOT, experiment="stage3c_checkpoint", sweeps=args.sweeps), indent=2)
    )


if __name__ == "__main__":
    main()
