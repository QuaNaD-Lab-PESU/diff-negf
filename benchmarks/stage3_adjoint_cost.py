"""Stage 3: time and peak memory of gradient methods (all parameters, incl. assembly).

Methods: ``autograd`` (PyTorch through RGF, dense assembly), ``reverse`` /
``sensitivity`` (custom adjoints with pattern-form assembly and pattern-only
cotangents; default since Stage 3b), and ``reverse:dense`` / ``sensitivity:dense``
(the Stage 3 dense-block variants, kept for comparison). Uniform-mass wire, random potential, M = Ny*Nz,
NE energies. Peak RSS increase is measured as in Stage 2 (fresh subprocess, 0.5 ms
sampler, relative to RSS after warm-up + malloc_trim), **with**
``MALLOC_MMAP_THRESHOLD_=131072``: this disables glibc's dynamic mmap threshold so that
freed large blocks are returned to the OS immediately and RSS tracks live memory.
Without it, retained free blocks inflated RSS by up to ~25% run to run (Stage 3b log). Writes
``benchmarks/results/stage3_adjoint_cost/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "results" / "stage3_adjoint_cost"

SNIPPET = r"""
import sys, gc, ctypes, threading, time, os, numpy as np, torch
sys.path.insert(0, {src!r})
from diffnegf3d import CartesianFVMesh, EffectiveMassField, FVDiscretization, LeadSpec
from diffnegf3d.torch_assembly import FVParams
from diffnegf3d.adjoint import transmission_from_params
PAGE = os.sysconf("SC_PAGE_SIZE")
def rss():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * PAGE
def build(nx, ny, nz):
    mesh = CartesianFVMesh.uniform((nx, ny, nz), (0.5, 1.0, 1.0))
    lead = LeadSpec(0.5)
    return FVDiscretization(mesh, EffectiveMassField.constant(mesh.shape, 0.067), lead, lead)
nx, ny, nz, ne, method, reps = {nx}, {ny}, {nz}, {ne}, {method!r}, {reps}
e = np.linspace(0.6, 1.4, ne)
u = 0.1*np.random.default_rng(0).random((nx, ny, nz))
meth, _, flag = method.partition(":")
def run(disc, uu):
    p = FVParams.from_discretization(disc, uu)
    t = transmission_from_params(p, e, method=meth, dense_blocks=(flag == "dense"))
    t.sum().backward()
    return p
run(build(2, ny, nz), np.zeros((2, ny, nz)))  # warm-up
disc = build(nx, ny, nz)
gc.collect(); ctypes.CDLL("libc.so.6").malloc_trim(0)
base = rss(); peak = [base]; stop = [False]
def sampler():
    while not stop[0]:
        peak[0] = max(peak[0], rss()); time.sleep(0.0005)
th = threading.Thread(target=sampler); th.start()
t0 = time.perf_counter(); run(disc, u); t1 = time.perf_counter()
stop[0] = True; th.join()
times = [t1 - t0]
for _ in range(reps - 1):
    t0 = time.perf_counter(); run(disc, u); times.append(time.perf_counter() - t0)
print(peak[0] - base, float(np.median(times)))
"""


def measure(nx, side, ne, method, reps):
    code = SNIPPET.format(src=str(ROOT / "src"), nx=nx, ny=side, nz=side, ne=ne, method=method, reps=reps)
    import os

    env = {**os.environ, "MALLOC_MMAP_THRESHOLD_": "131072"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    mem, t = out.stdout.strip().splitlines()[-1].split()
    return int(mem), float(t)


def main():
    sys.path.insert(0, str(ROOT / "src"))
    from diffnegf3d import metadata

    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    configs = [(16, 16, 1), (32, 16, 1), (64, 16, 1), (128, 16, 1), (32, 8, 8)]
    if args.quick:
        configs = configs[:1]
    for nx, side, ne in configs:
        for method in ["autograd", "reverse:dense", "sensitivity:dense", "reverse", "sensitivity"]:
            mems, ts = [], []
            for _ in range(2):
                mem, t = measure(nx, side, ne, method, 3)
                mems.append(mem)
                ts.append(t)
            rows.append([nx, side * side, ne, method, min(mems), max(mems), min(ts), 16 * (side * side) ** 2])
            print(rows[-1], flush=True)
    with open(OUT / "adjoint_cost_v2.csv", "w", newline="") as f:
        csv.writer(f).writerows(
            [
                [
                    "nx",
                    "M",
                    "NE",
                    "method",
                    "peak_rss_increase_min_B",
                    "peak_rss_increase_max_B",
                    "median_fwd_bwd_s",
                    "bytes_per_MxM_complex128_block",
                ],
                *rows,
            ]
        )
    (OUT / "metadata_v2.json").write_text(
        json.dumps(metadata.collect(ROOT, experiment="stage3_adjoint_cost_v2"), indent=2)
    )


if __name__ == "__main__":
    main()
