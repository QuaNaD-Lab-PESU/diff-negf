"""3D inverse design: a single-mode filter in a Si/SiO2 core-clad nanowire.

Physical question
-----------------
A core-clad wire (1.8x1.8 nm Si core, 0.6 nm SiO2 cladding, 3x3 nm cross-section, Dirichlet outer walls) carries
two transverse channels in an energy window W. Design the 3D Si/SiO2 layout of a 3.6 nm long central section
so that exactly one channel is transmitted throughout W (T ~ 1), i.e. a mode filter. Nothing restricts the
layout to be separable or x-invariant.

Model
-----
* Mesh: 20 slices x 10 x 10 cells, 0.3 nm cubes; leads are semi-infinite core-clad wires (transverse-varying
  x-mass: exact retarded diagonal-hop lead and its adjoint).
* Design cells: slices 4..15, all 100 transverse cells (1200 variables). rho = 1 is Si, rho = 0 is SiO2.
* Material interpolation (per cell, per axis): gamma_a = rho*gamma_a(Si) + (1-rho)*gamma_a(SiO2) (linear in inverse
  mass), U = (1-rho)*3.1 eV. The effective mass therefore depends on the design, which exercises the mass-gradient path.
* Parametrisation: rho_raw = sigmoid(theta); 3x3x3 density filter (cone weights, replicate padding inside the design
  region); tanh projection with beta continuation 1, 2, 4, 8, 16 (eta = 0.5).
* Objective: J = mean_k (T(E_k) - 1)^2 over K = 12 energies uniformly spread in W.
* Gradient: exact custom adjoint (method="sensitivity").

Runs (subcommands)
------------------
setup       lead thresholds, window, uniform-wire T, parametric-constriction baseline sweep
gradcheck   directional FD check of dJ/dtheta through the independent NumPy dense path
optimize    --seed S --mode exact|nomass  (nomass: gradient with the mass path detached; the forward is identical)
random      random search with the same parametrisation (beta = 16), same number of forward evaluations
verify      binarise (rho > 0.5) every final design and re-evaluate with the NumPy dense oracle on a fine grid
figures     summary figures
Outputs: benchmarks/results/inverse_design_3d/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from diffnegf3d import CartesianFVMesh, EffectiveMassField, FVDiscretization, LeadSpec, metadata  # noqa: E402
from diffnegf3d.adjoint import transmission_from_params  # noqa: E402
from diffnegf3d.dense import transmission_dense  # noqa: E402
from diffnegf3d.torch_assembly import FVParams, LeadParams  # noqa: E402
from diffnegf3d.units import HBAR2_OVER_2M0 as H  # noqa: E402

OUT = ROOT / "benchmarks" / "results" / "inverse_design_3d"
SI = {"mx": 0.2, "my": 0.2, "mz": 0.9, "u": 0.0}
OX = {"mx": 0.5, "my": 0.5, "mz": 0.5, "u": 3.1}
NX, NY, NZ, H_CELL = 20, 10, 10, 0.3
CORE = slice(2, 8)
DESIGN = slice(4, 16)
BETAS = [1.0, 2.0, 4.0, 8.0, 16.0]  # schedule v1 (results v1: designs stayed ~9% gray; binarisation degraded J 5-20x)
# schedule v2 (added after v1 verification): longer continuation + grayness penalty w * mean(4 rho (1 - rho))
BETAS_V2 = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
GRAY_W_V2 = {16.0: 1e-4, 32.0: 1e-3, 64.0: 1e-3}
ITERS_PER_BETA = 60
K_ENERGIES = 12


def coreclad_rho_slice() -> np.ndarray:
    r = np.zeros((NY, NZ))
    r[CORE, CORE] = 1.0
    return r


def lead_spec() -> LeadSpec:
    r = coreclad_rho_slice()
    f = {k: r * SI[k] + (1 - r) * OX[k] for k in ("mx", "my", "mz", "u")}
    return LeadSpec(H_CELL, f["mx"], f["my"], f["mz"], f["u"])


def rho_to_fields_np(rho: np.ndarray) -> dict:
    """Material interpolation (NumPy): linear in gamma = hbar^2/2m and in U."""
    out = {}
    for a in ("mx", "my", "mz"):
        gamma = rho * (H / SI[a]) + (1 - rho) * (H / OX[a])
        out[a] = H / gamma
    out["u"] = (1 - rho) * OX["u"]
    return out


def full_rho_np(design_rho: np.ndarray) -> np.ndarray:
    rho = np.broadcast_to(coreclad_rho_slice(), (NX, NY, NZ)).copy()
    rho[DESIGN] = design_rho
    return rho


def disc_from_rho(rho_full: np.ndarray):
    f = rho_to_fields_np(rho_full)
    mesh = CartesianFVMesh(
        np.full(NX, H_CELL), np.full(NY, H_CELL), np.full(NZ, H_CELL), boundary_y="dirichlet", boundary_z="dirichlet"
    )
    lead = lead_spec()
    return FVDiscretization(mesh, EffectiveMassField(f["mx"], f["my"], f["mz"]), lead, lead), f["u"]


# ------------------------------------------------------------------------------------------ setup / window
def lead_thresholds(n=4):
    disc, _ = disc_from_rho(full_rho_np(np.broadcast_to(coreclad_rho_slice(), (12, NY, NZ))))
    h0 = disc.left.h0
    # band bottoms of lead subbands = eigenvalues of the transverse operator (k_x = 0: x faces carry no flux)
    tvec = disc.left.diagonal_hop
    return np.sort(np.linalg.eigvalsh(h0 - np.diag(2 * tvec)))[:n], disc


def window():
    eps, _ = lead_thresholds()
    lo = eps[1] + 0.15 * (eps[2] - eps[1])
    hi = eps[1] + 0.60 * (eps[2] - eps[1])
    return np.linspace(lo, hi, K_ENERGIES), eps


# ------------------------------------------------------------------------------------------ torch model
class Design:
    def __init__(self, energies, mass_grad: bool = True):
        self.energies = energies
        self.mass_grad = mass_grad
        t = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float64))  # noqa: E731
        self.dx, self.dy, self.dz = t(np.full(NX, H_CELL)), t(np.full(NY, H_CELL)), t(np.full(NZ, H_CELL))
        self.fixed = torch.as_tensor(full_rho_np(np.zeros((12, NY, NZ))))
        self.mask = torch.zeros((NX, NY, NZ), dtype=torch.float64)
        self.mask[DESIGN] = 1.0
        ls = lead_spec()
        lp = LeadParams(t(ls.dx), t(ls.mx), t(ls.my), t(ls.mz), t(ls.potential))
        self.lead = lp
        k = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float64)
        w = k[:, None, None] * k[None, :, None] * k[None, None, :]
        self.kernel = (w / w.sum())[None, None]

    def rho_design(self, theta: torch.Tensor, beta: float) -> torch.Tensor:
        raw = torch.sigmoid(theta)[None, None]
        padded = torch.nn.functional.pad(raw, (1, 1, 1, 1, 1, 1), mode="replicate")
        filt = torch.nn.functional.conv3d(padded, self.kernel)[0, 0]
        eta = 0.5
        num = torch.tanh(torch.tensor(beta * eta)) + torch.tanh(beta * (filt - eta))
        den = torch.tanh(torch.tensor(beta * eta)) + torch.tanh(torch.tensor(beta * (1 - eta)))
        return num / den

    def params(self, rho_d: torch.Tensor) -> FVParams:
        rho = self.fixed * (1 - self.mask)
        rho = rho + torch.nn.functional.pad(rho_d, (0, 0, 0, 0, DESIGN.start, NX - DESIGN.stop))
        rho_m = rho if self.mass_grad else rho.detach()
        mass = {}
        for a in ("mx", "my", "mz"):
            gamma = rho_m * (H / SI[a]) + (1 - rho_m) * (H / OX[a])
            mass[a] = H / gamma
        u = (1 - rho) * OX["u"]
        return FVParams(
            self.dx,
            self.dy,
            self.dz,
            mass["mx"],
            mass["my"],
            mass["mz"],
            u,
            self.lead,
            self.lead,
            "dirichlet",
            "dirichlet",
            H,
        )

    def objective(self, theta, beta):
        t = transmission_from_params(self.params(self.rho_design(theta, beta)), self.energies, eta_lead=1e-10)
        return torch.mean((t - 1.0) ** 2), t


def parametric_constriction(nl: int, wy: int, wz: int) -> np.ndarray:
    """Design-region rho: central constriction of nl slices with a wy x wz Si core (centered); core-clad elsewhere."""
    d = np.broadcast_to(coreclad_rho_slice(), (12, NY, NZ)).copy()
    s0 = (12 - nl) // 2
    d[s0 : s0 + nl] = 0.0
    y0, z0 = (NY - wy) // 2, (NZ - wz) // 2
    d[s0 : s0 + nl, y0 : y0 + wy, z0 : z0 + wz] = 1.0
    return d


def j_of_rho_np(design_rho, energies):
    disc, u = disc_from_rho(full_rho_np(design_rho))
    t = transmission_dense(disc, u, energies, eta_lead=1e-10).transmission
    return float(np.mean((t - 1) ** 2)), t


# ------------------------------------------------------------------------------------------ subcommands
def cmd_setup():
    energies, eps = window()
    j_u, t_u = j_of_rho_np(np.broadcast_to(coreclad_rho_slice(), (12, NY, NZ)), energies)
    rows = []
    for nl in [4, 6, 8, 10, 12]:
        for wy in [2, 4, 6]:
            for wz in [2, 4, 6]:
                j, t = j_of_rho_np(parametric_constriction(nl, wy, wz), energies)
                rows.append({"nl": nl, "wy": wy, "wz": wz, "J": j, "T_min": float(t.min()), "T_max": float(t.max())})
    best = min(rows, key=lambda r: r["J"])
    info = {
        "lead_band_bottoms_eV": eps.tolist(),
        "window_eV": [float(energies[0]), float(energies[-1])],
        "energies": energies.tolist(),
        "uniform": {"J": j_u, "T": t_u.tolist()},
        "parametric_sweep": rows,
        "parametric_best": best,
    }
    (OUT / "setup.json").write_text(json.dumps(info, indent=2))
    print(
        json.dumps({k: info[k] for k in ("lead_band_bottoms_eV", "window_eV", "uniform", "parametric_best")}, indent=1)
    )


def cmd_gradcheck():
    energies = np.array(json.loads((OUT / "setup.json").read_text())["energies"])
    rng = np.random.default_rng(0)
    des = Design(energies)
    theta = torch.tensor(wire_theta() + rng.normal(0, 1.0, (12, NY, NZ)), requires_grad=True)
    beta = 4.0
    j, _ = des.objective(theta, beta)
    (g,) = torch.autograd.grad(j, theta)
    d = torch.tensor(rng.standard_normal(theta.shape))
    d /= d.norm()

    def j_np(th):
        with torch.no_grad():
            rho = des.rho_design(th, beta).numpy()
        return j_of_rho_np(rho, energies)[0]

    rows = []
    for h in [1e-3, 1e-4, 1e-5]:
        fd = (j_np(theta.detach() + h * d) - j_np(theta.detach() - h * d)) / (2 * h)
        rows.append({"h": h, "fd": fd})
    adj = float((g * d).sum())
    # gradient with the mass path detached, same point/direction (ablation)
    des_nm = Design(energies, mass_grad=False)
    j2, _ = des_nm.objective(theta, beta)
    (g2,) = torch.autograd.grad(j2, theta)
    out = {
        "adjoint": adj,
        "fd": rows,
        "rel_err_best": min(abs(adj - r["fd"]) / abs(r["fd"]) for r in rows),
        "nomass_directional": float((g2 * d).sum()),
        "nomass_vs_exact_cosine": float((g2 * g).sum() / (g2.norm() * g.norm())),
        "nomass_rel_norm_error": float((g2 - g).norm() / g.norm()),
    }
    (OUT / "gradcheck.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


def wire_theta(scale: float = 2.0) -> np.ndarray:
    """theta of the unmodified core-clad wire (sigmoid ~ 0.88 in core, 0.12 in cladding)."""
    return scale * (2 * np.broadcast_to(coreclad_rho_slice(), (12, NY, NZ)) - 1)


def cmd_optimize(seed: int, mode: str, init: str = "wire", schedule: str = "v1"):
    energies = np.array(json.loads((OUT / "setup.json").read_text())["energies"])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    des = Design(energies, mass_grad=(mode == "exact"))
    if init == "wire":  # feasible start: the plain wire (T = 2) plus seed-dependent noise
        theta0 = wire_theta() + rng.normal(0.0, 1.0, (12, NY, NZ))
    else:  # uninformed start (expected to stall: a gray region is nearly opaque)
        theta0 = rng.normal(0.0, 0.5, (12, NY, NZ))
    theta = torch.tensor(theta0, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=0.15)
    hist = []
    t0 = time.perf_counter()
    n_eval = 0
    betas = BETAS if schedule == "v1" else BETAS_V2
    for beta in betas:
        w_gray = 0.0 if schedule == "v1" else GRAY_W_V2.get(beta, 0.0)
        for _ in range(ITERS_PER_BETA):
            opt.zero_grad()
            j, t = des.objective(theta, beta)
            loss = j
            if w_gray:
                rd = des.rho_design(theta, beta)
                loss = j + w_gray * torch.mean(4 * rd * (1 - rd))
            loss.backward()
            opt.step()
            n_eval += 1
            hist.append(
                {
                    "beta": beta,
                    "J": float(j.detach()),
                    "T_min": float(t.detach().min()),
                    "T_max": float(t.detach().max()),
                }
            )
    with torch.no_grad():
        rho = des.rho_design(theta, betas[-1]).numpy()
        j_final, t_final = des.objective(theta, betas[-1])
    gray = float(np.mean(4 * rho * (1 - rho)))
    res = {
        "seed": seed,
        "mode": mode,
        "init": init,
        "schedule": schedule,
        "J_final_continuous": float(j_final),
        "T_final": t_final.tolist(),
        "grayness": gray,
        "n_gradient_evals": n_eval,
        "wall_s": time.perf_counter() - t0,
        "history": hist,
    }
    tag = f"{mode}_{init}_seed{seed}" + ("" if schedule == "v1" else f"_{schedule}")
    (OUT / f"opt_{tag}.json").write_text(json.dumps(res))
    np.save(OUT / f"rho_{tag}.npy", rho)
    print(
        f"{tag}: J={float(j_final):.4e} gray={gray:.3f} T in [{t_final.min():.3f},{t_final.max():.3f}] "
        f"{res['wall_s']:.0f}s",
        flush=True,
    )


def cmd_random(n_samples: int, seed: int = 123):
    """Random search around the plain wire (same parametrisation and start distribution as the gradient runs,
    with larger perturbations), one forward evaluation per sample."""
    energies = np.array(json.loads((OUT / "setup.json").read_text())["energies"])
    rng = np.random.default_rng(seed)
    des = Design(energies)
    best = (np.inf, None)
    js = []
    t0 = time.perf_counter()
    for _ in range(n_samples):
        theta = torch.tensor(wire_theta() + rng.normal(0.0, 2.0, (12, NY, NZ)))
        with torch.no_grad():
            j, _ = des.objective(theta, BETAS[-1])
            rho = des.rho_design(theta, BETAS[-1]).numpy()
        js.append(float(j))
        if float(j) < best[0]:
            best = (float(j), rho)
    np.save(OUT / "rho_random_best.npy", best[1])
    out = {
        "n_samples": n_samples,
        "J_best": best[0],
        "J_median": float(np.median(js)),
        "wall_s": time.perf_counter() - t0,
    }
    (OUT / "random_search.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out))


def cmd_verify(only: str | None = None):
    setup = json.loads((OUT / "setup.json").read_text())
    energies = np.array(setup["energies"])
    fine = np.linspace(setup["lead_band_bottoms_eV"][0] + 0.02, setup["lead_band_bottoms_eV"][2] + 0.1, 81)
    results = {}
    designs = {p.stem.replace("rho_", ""): np.load(p) for p in sorted(OUT.glob("rho_*.npy"))}
    if only:
        designs = {k: v for k, v in designs.items() if only in k}
    previous = json.loads((OUT / "verify.json").read_text())["results"] if (OUT / "verify.json").exists() else {}
    best_par = setup["parametric_best"]
    designs["parametric_best"] = parametric_constriction(best_par["nl"], best_par["wy"], best_par["wz"])
    designs["uniform"] = np.broadcast_to(coreclad_rho_slice(), (12, NY, NZ)).copy()
    for name, rho in designs.items():
        binary = (rho > 0.5).astype(float)
        j_bin, t_bin = j_of_rho_np(binary, energies)
        disc, u = disc_from_rho(full_rho_np(binary))
        t_fine = transmission_dense(disc, u, fine, eta_lead=1e-10).transmission
        n_si = int(binary.sum())
        si_per_slice = binary.reshape(12, -1).sum(1).astype(int).tolist()
        # constriction descriptors: Si extent along y and z per slice
        ext = []
        for s in range(12):
            ys, zs = np.nonzero(binary[s])
            ext.append([int(ys.max() - ys.min() + 1) if ys.size else 0, int(zs.max() - zs.min() + 1) if zs.size else 0])
        results[name] = {
            "J_binarized": j_bin,
            "T_window_binarized": t_bin.tolist(),
            "n_si_cells": n_si,
            "si_cells_per_slice": si_per_slice,
            "si_extent_y_z_per_slice": ext,
            "T_fine": t_fine.tolist(),
            "max_abs_change_binarization": float(np.abs(rho - binary).max()),
        }
        print(f"{name:22s} J_bin={j_bin:.4e} T_win=[{t_bin.min():.3f},{t_bin.max():.3f}] Si={n_si}", flush=True)
    previous.update(results)
    (OUT / "verify.json").write_text(json.dumps({"fine_energies": fine.tolist(), "results": previous}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["setup", "gradcheck", "optimize", "random", "verify"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=["exact", "nomass"], default="exact")
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--init", choices=["wire", "random"], default="wire")
    ap.add_argument("--schedule", choices=["v1", "v2"], default="v1")
    ap.add_argument("--only", default=None, help="verify: substring filter on design names")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"setup": cmd_setup, "gradcheck": cmd_gradcheck}.get(args.cmd, lambda: None)()
    if args.cmd == "verify":
        cmd_verify(args.only)
    if args.cmd == "optimize":
        cmd_optimize(args.seed, args.mode, args.init, args.schedule)
    if args.cmd == "random":
        cmd_random(args.samples)
    (OUT / f"metadata_{args.cmd}.json").write_text(
        json.dumps(metadata.collect(ROOT, experiment=f"mode_filter_{args.cmd}"), indent=2)
    )


if __name__ == "__main__":
    main()
