"""Stage 2 RGF forward scaling measurements (CPU).

Writes raw CSV + metadata to ``benchmarks/results/stage2_rgf_scaling/``.

Sweeps (uniform GaAs-like wire, random potential, Dirichlet walls):
  A  Nx scaling   : M=36, NE=8, Nx in 8..128; RGF no-grad, RGF autograd fwd+bwd, dense.
  B  M scaling    : Nx=16, NE=4, M in 16..400.
  C  energy batch : Nx=32, M=64, NE in 1,4,16; batched vs per-energy loop.
  D  peak memory  : M=256, NE=1, Nx in 16..64; peak-RSS increase measured in a fresh
                    subprocess per run (ru_maxrss delta over a warmed-up baseline).
Lead self-energies are precomputed and timed separately (preprocessing).
Timings: median and IQR of repeated runs, wall clock via time.perf_counter.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "benchmarks" / "results" / "stage2_rgf_scaling"


def build(nx, ny, nz):
    from diffnegf3d import CartesianFVMesh, EffectiveMassField, FVDiscretization, LeadSpec

    mesh = CartesianFVMesh.uniform((nx, ny, nz), (0.5, 1.0, 1.0), boundary_y="dirichlet", boundary_z="dirichlet")
    lead = LeadSpec(0.5, 0.067, 0.067, 0.067)
    return FVDiscretization(mesh, EffectiveMassField.constant(mesh.shape, 0.067), lead, lead)


def energies_for(ne):
    return np.linspace(0.3, 1.2, ne)


def timeit(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts)
    return float(np.median(ts)), float(np.percentile(ts, 75) - np.percentile(ts, 25))


def run_timing(nx, ny, nz, ne, methods, reps, rng):
    import torch

    from diffnegf3d.dense import device_matrix, self_energies
    from diffnegf3d.rgf import TorchFVModel

    disc = build(nx, ny, nz)
    model = TorchFVModel(disc, eta_lead=1e-8)
    e = energies_for(ne)
    t0 = time.perf_counter()
    model.lead_terms(e)
    t_lead = time.perf_counter() - t0
    u = 0.1 * rng.random(disc.mesh.shape)
    rows = []
    t_ref = model.transmission(u, e).transmission.numpy()
    for meth in methods:
        if meth == "rgf_nograd":

            def f():
                with torch.no_grad():
                    model.transmission(u, e)
        elif meth == "rgf_loop_nograd":

            def f():
                with torch.no_grad():
                    for ee in e:
                        model.transmission(u, [ee])
        elif meth == "rgf_autograd_fwd_bwd":

            def f():
                ut = torch.tensor(u, requires_grad=True)
                model.transmission(ut, e).transmission.sum().backward()
        elif meth == "dense":
            ses = [self_energies(disc, ee, 1e-8) for ee in e]
            m, n = disc.mesh.m, disc.mesh.n
            t_d = []

            def f(ses=ses, m=m, n=n, t_d=t_d):
                t_d.clear()
                for ee, (sl, sr) in zip(e, ses, strict=True):
                    a = device_matrix(disc, u, ee, sl, sr)
                    rhs = np.zeros((n, m), complex)
                    rhs[n - m :] = np.eye(m)
                    x = np.linalg.solve(a, rhs)[:m]
                    t_d.append(np.real(np.trace(sl.gamma @ x @ sr.gamma @ x.conj().T)))
        else:
            raise ValueError(meth)
        med, iqr = timeit(f, reps)
        err = ""
        if meth == "dense":
            err = float(np.max(np.abs(np.array(t_d) - t_ref)))
        rows.append([nx, ny * nz, ne, meth, med, iqr, reps, t_lead, err])
    return rows


MEM_SNIPPET = r"""
import sys, gc, ctypes, threading, time, os, numpy as np, torch
sys.path.insert(0, {src!r}); sys.path.insert(0, {bench!r})
from stage2_rgf_scaling import build, energies_for
from diffnegf3d.rgf import TorchFVModel
PAGE = os.sysconf("SC_PAGE_SIZE")
def rss():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * PAGE
nx, ny, nz, mode = {nx}, {ny}, {nz}, {mode!r}
disc = build(nx, ny, nz); model = TorchFVModel(disc); e = energies_for(1); model.lead_terms(e)
u = 0.1*np.random.default_rng(0).random(disc.mesh.shape)
small = build(2, ny, nz); ms = TorchFVModel(small); ms.lead_terms(e)
ut = torch.tensor(0.1*np.ones(small.mesh.shape), requires_grad=True)
ms.transmission(ut, e).transmission.sum().backward()   # warm kernels
del ms, small, ut
gc.collect(); ctypes.CDLL("libc.so.6").malloc_trim(0)
base = rss(); peak = [base]; stop = [False]
def sampler():
    while not stop[0]:
        peak[0] = max(peak[0], rss()); time.sleep(0.0005)
th = threading.Thread(target=sampler); th.start()
if mode == "nograd":
    with torch.no_grad(): model.transmission(u, e)
else:
    ut = torch.tensor(u, requires_grad=True); model.transmission(ut, e).transmission.sum().backward()
peak[0] = max(peak[0], rss()); stop[0] = True; th.join()
print(peak[0] - base)
"""


def run_memory(nx, ny, nz, mode):
    code = MEM_SNIPPET.format(src=str(ROOT / "src"), bench=str(ROOT / "benchmarks"), nx=nx, ny=ny, nz=nz, mode=mode)
    import os

    # Fixed mmap threshold: freed large blocks go back to the OS, so RSS tracks live memory
    # (see benchmarks/stage3_adjoint_cost.py). Added 2026-11-18 after Stage 3b.
    env = {**os.environ, "MALLOC_MMAP_THRESHOLD_": "131072"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    return int(out.stdout.strip().splitlines()[-1])


HEADER = ["nx", "M", "NE", "method", "median_s", "iqr_s", "reps", "lead_precompute_s", "max_abs_dT_vs_rgf"]


def write(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])


def sweep_a(rng):
    rows = []
    for nx in [8, 16, 32, 64, 128]:
        meths = ["rgf_nograd", "rgf_autograd_fwd_bwd"] + (["dense"] if nx <= 64 else [])
        rows += run_timing(nx, 6, 6, 8, meths, 5, rng)
        print("A", rows[-1], flush=True)
    write("A_nx_scaling.csv", HEADER, rows)


def sweep_b(rng):
    rows = []
    for side in [4, 8, 12, 16, 20]:
        meths = ["rgf_nograd", "rgf_autograd_fwd_bwd"] + (["dense"] if side <= 8 else [])
        rows += run_timing(16, side, side, 4, meths, 3, rng)
        print("B", rows[-1], flush=True)
    write("B_m_scaling.csv", HEADER, rows)


def sweep_c(rng):
    rows = []
    for ne in [1, 4, 16]:
        rows += run_timing(32, 8, 8, ne, ["rgf_nograd", "rgf_loop_nograd"], 5, rng)
        print("C", rows[-1], flush=True)
    write("C_energy_batching.csv", HEADER, rows)


def sweep_d(rng):
    rows = []
    for nx in [16, 32, 64]:
        for mode in ["nograd", "autograd_fwd_bwd"]:
            vals = [run_memory(nx, 16, 16, mode) for _ in range(3)]
            rows.append([nx, 256, 1, mode, min(vals), int(np.median(vals)), max(vals), 16 * 256 * 256])
            print("D", rows[-1], flush=True)
    write(
        "D_peak_memory_mmapfixed.csv",
        ["nx", "M", "NE", "mode", "peak_rss_increase_min_B", "median_B", "max_B", "bytes_per_MxM_complex128_block"],
        rows,
    )


def main():
    import argparse

    import torch

    from diffnegf3d import metadata

    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", default="ABCD")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for key, fn in zip("ABCD", (sweep_a, sweep_b, sweep_c, sweep_d), strict=True):
        if key in args.sweeps:
            fn(rng)
    meta = metadata.collect(
        ROOT,
        experiment="stage2_rgf_scaling",
        sweeps=args.sweeps,
        torch_threads=torch.get_num_threads(),
        dtype="complex128",
        device="cpu",
        seed=0,
    )
    (OUT / f"metadata_{args.sweeps}.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
