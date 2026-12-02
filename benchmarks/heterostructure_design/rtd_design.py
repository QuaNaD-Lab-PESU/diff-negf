"""E6: interface-position and alloy-composition design of a resonant-tunnelling filter in a 3D core-shell nanowire.

Why this experiment: in E5 (voxel mode filter) the exact mass gradient gave no design advantage. Here the design
variables are *continuous interface positions* (layer thicknesses, reached only through cell-width derivatives) and
*alloy compositions* (which set mass and band offset together). The arms isolate which derivative classes matter.

Model (illustrative parameters, not a calibrated device):
  Al_x Ga_{1-x} As, isotropic m*(x) = 0.067 + 0.083 x, conduction-band offset U(x) = 0.6 * 1.247 x eV (x <= 0.45).
  Cross-section 8 x 8 cells of 1 nm, Dirichlet outer walls; GaAs core 4 x 4 nm, Al0.3Ga0.7As shell.
  Leads: the core-shell wire (transverse-varying m_x -> exact diagonal-hop lead and its adjoint).
  Device along x: spacer (2 cells, 1 nm) | barrier 1 (3 cells, full cross-section, x_b1) | well (5 cells, core
  composition graded per cell x_w[0..4], shell 0.3) | barrier 2 (3 cells, x_b2) | spacer (2 cells).
  Variables (10): thicknesses L_b1, L_w, L_b2 (cells uniform within a layer) and x_b1, x_b2, x_w[0..4].
  Bounds by sigmoids: L_b in [1.5, 6] nm, L_w in [3, 10] nm, x in [0, 0.45].
Objective: least-squares match of a Lorentzian T*(E) = G^2 / ((E - E*)^2 + G^2) on 16 energies in E* +- 5G plus
  8 energies elsewhere in the single-channel window (target ~ 0).

Arms (fixed before running, see research/PROTOCOL_E6.md):
  exact     all variables, full gradient
  nomass    all variables, mass path detached
  nogeom    thicknesses frozen at their initial values, exact gradient for compositions
  potonly   thicknesses frozen and mass detached (classical potential sensitivity only)
  fd        all variables, central finite differences through the same torch forward model (cost reference)

Subcommands: setup | gradcheck | optimize --arm A --seed S | verify | summarize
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
from diffnegf3d import metadata  # noqa: E402
from diffnegf3d.adjoint import transmission_from_params  # noqa: E402
from diffnegf3d.dense import transmission_dense  # noqa: E402
from diffnegf3d.discretization import FVDiscretization  # noqa: E402
from diffnegf3d.leads import LeadSpec  # noqa: E402
from diffnegf3d.materials import EffectiveMassField  # noqa: E402
from diffnegf3d.mesh import CartesianFVMesh  # noqa: E402
from diffnegf3d.torch_assembly import FVParams, LeadParams  # noqa: E402

torch.set_default_dtype(torch.float64)
OUT = ROOT / "benchmarks" / "results" / "heterostructure_design"
H = 0.0380998212
NY = NZ = 8
HT = 1.0
CORE = slice(2, 6)
X_SHELL = 0.3
N_SP, N_B, N_W = 2, 3, 5
NX = 2 * N_SP + 2 * N_B + N_W
L_B, L_W, X_MAX = (1.5, 6.0), (3.0, 10.0), 0.45
ITERS, LR = 150, 0.05
ETA_LEAD = 1e-10


def m_of_x(x):
    return 0.067 + 0.083 * x


def u_of_x(x):
    return 0.6 * 1.247 * x


def core_mask_np():
    m = np.zeros((NY, NZ))
    m[CORE, CORE] = 1.0
    return m


def lead_fields_np():
    c = core_mask_np()
    x = (1 - c) * X_SHELL
    return m_of_x(x), u_of_x(x)


def lead_spec():
    m, u = lead_fields_np()
    return LeadSpec(HT, m, m, m, u)


# -------------------------------------------------------------------------------- variables -> physical fields
def physical(z: torch.Tensor):
    """Unconstrained z (10,) -> (L_b1, L_w, L_b2, x_b1, x_b2, x_w[5])."""
    s = torch.sigmoid(z)
    lb1 = L_B[0] + (L_B[1] - L_B[0]) * s[0]
    lw = L_W[0] + (L_W[1] - L_W[0]) * s[1]
    lb2 = L_B[0] + (L_B[1] - L_B[0]) * s[2]
    xs = X_MAX * s[3:]
    return lb1, lw, lb2, xs[0], xs[1], xs[2:]


def fields(z: torch.Tensor):
    """Return dx (NX,), composition x(NX,NY,NZ) as torch tensors."""
    lb1, lw, lb2, xb1, xb2, xw = physical(z)
    one = torch.ones((), dtype=torch.float64)
    dx = torch.cat(
        [one.repeat(N_SP), (lb1 / N_B).repeat(N_B), (lw / N_W).repeat(N_W), (lb2 / N_B).repeat(N_B), one.repeat(N_SP)]
    )
    core = torch.as_tensor(core_mask_np())
    shell_x = (1 - core) * X_SHELL
    sl = []
    for _ in range(N_SP):
        sl.append(shell_x)
    for _ in range(N_B):
        sl.append(xb1 * torch.ones((NY, NZ)))
    for k in range(N_W):
        sl.append(core * xw[k] + shell_x)
    for _ in range(N_B):
        sl.append(xb2 * torch.ones((NY, NZ)))
    for _ in range(N_SP):
        sl.append(shell_x)
    return dx, torch.stack(sl)


def lead_params():
    t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64))  # noqa: E731
    m, u = lead_fields_np()
    return LeadParams(t(HT), t(m), t(m), t(m), t(u))


def params_from(z: torch.Tensor, mass_grad=True, geom_grad=True) -> FVParams:
    dx, x = fields(z)
    if not geom_grad:
        dx = dx.detach()
    xm = x if mass_grad else x.detach()
    m = m_of_x(xm)
    lead = lead_params()
    dy = torch.full((NY,), HT)
    dz = torch.full((NZ,), HT)
    return FVParams(dx, dy, dz, m, m, m, u_of_x(x), lead, lead, "dirichlet", "dirichlet", H)


def disc_from(z: np.ndarray):
    with torch.no_grad():
        dx, x = fields(torch.as_tensor(z))
    dx, x = dx.numpy(), x.numpy()
    m = m_of_x(x)
    mesh = CartesianFVMesh(dx, np.full(NY, HT), np.full(NZ, HT), boundary_y="dirichlet", boundary_z="dirichlet")
    ls = lead_spec()
    return FVDiscretization(mesh, EffectiveMassField(m, m, m), ls, ls), u_of_x(x)


def t_dense(z: np.ndarray, energies):
    disc, u = disc_from(z)
    return transmission_dense(disc, u, np.asarray(energies), eta_lead=ETA_LEAD).transmission


# -------------------------------------------------------------------------------- setup
def lead_thresholds(n=3):
    ls = lead_spec()
    disc, _ = disc_from(np.zeros(10))
    h0 = disc.left.h0
    tvec = disc.left.diagonal_hop
    del ls
    return np.sort(np.linalg.eigvalsh(h0 - np.diag(2 * tvec)))[:n]


def cmd_setup():
    eps = lead_thresholds()

    # nominal design: L_b = 3 nm (x = 0.3), L_w = 5 nm (GaAs): z = logit of the fractions
    def logit(p):
        return float(np.log(p / (1 - p)))

    z_nom = np.array(
        [logit((3 - 1.5) / 4.5), logit((5 - 3) / 7), logit((3 - 1.5) / 4.5)]
        + [logit(0.3 / X_MAX)] * 2
        + [logit(0.01 / X_MAX)] * 5
    )
    lo, hi = eps[0] + 0.005, eps[1] - 0.005
    grid = np.linspace(lo, hi, 2001)
    t = t_dense(z_nom, grid)
    ip = int(np.argmax(t))
    half = t[ip] / 2
    left = ip
    while left > 0 and t[left] > half:
        left -= 1
    right = ip
    while right < len(t) - 1 and t[right] > half:
        right += 1
    info = {
        "lead_band_bottoms_eV": eps.tolist(),
        "single_channel_window_eV": [lo, hi],
        "nominal": {
            "peak_E": float(grid[ip]),
            "peak_T": float(t[ip]),
            "hwhm_eV": float((grid[right] - grid[left]) / 2),
        },
    }
    # target (set once, before any optimisation): resonance moved down by 40% of the distance to the lower window
    # edge, HWHM 10 meV (the nominal design has 35 meV); all target energies stay in the single-channel window
    e_star = float(grid[ip] - 0.4 * (grid[ip] - lo))
    g_star = 0.010
    near = np.linspace(e_star - 5 * g_star, e_star + 5 * g_star, 16)
    far_lo = np.linspace(lo, e_star - 8 * g_star, 4)
    far_hi = np.linspace(e_star + 8 * g_star, hi, 4)
    energies = np.sort(np.concatenate([near, far_lo, far_hi]))
    info.update({"E_star": e_star, "Gamma_star": g_star, "energies": energies.tolist(), "z_nominal": z_nom.tolist()})
    (OUT / "setup.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: v for k, v in info.items() if k != "energies"}, indent=1))


def target(energies, e_star, g_star):
    return g_star**2 / ((energies - e_star) ** 2 + g_star**2)


def load_setup():
    s = json.loads((OUT / "setup.json").read_text())
    e = np.array(s["energies"])
    return s, e, torch.as_tensor(target(e, s["E_star"], s["Gamma_star"]))


def objective(z, energies, tgt, mass_grad=True, geom_grad=True):
    t = transmission_from_params(params_from(z, mass_grad, geom_grad), energies, eta_lead=ETA_LEAD)
    return torch.mean((t - tgt) ** 2), t


def j_dense(z, energies, tgt):
    return float(np.mean((t_dense(z, energies) - tgt.numpy()) ** 2))


# -------------------------------------------------------------------------------- gradient check
def cmd_gradcheck():
    s, e, tgt = load_setup()
    rng = np.random.default_rng(0)
    z = torch.tensor(rng.normal(0, 1, 10), requires_grad=True)
    out = {}
    j, _ = objective(z, e, tgt)
    (g,) = torch.autograd.grad(j, z)
    fd = np.zeros(10)
    h = 1e-5
    for i in range(10):
        zp = z.detach().numpy().copy()
        zm = zp.copy()
        zp[i] += h
        zm[i] -= h
        fd[i] = (j_dense(zp, e, tgt) - j_dense(zm, e, tgt)) / (2 * h)
    out["exact_vs_fd_rel"] = float(np.linalg.norm(g.numpy() - fd) / np.linalg.norm(fd))
    for name, mg, gg in [("nomass", False, True), ("nogeom", True, False), ("potonly", False, False)]:
        j2, _ = objective(z, e, tgt, mg, gg)
        (g2,) = torch.autograd.grad(j2, z)
        g2 = g2.numpy()
        out[name] = {
            "rel_norm_error_vs_exact": float(np.linalg.norm(g2 - g.numpy()) / np.linalg.norm(g.numpy())),
            "cosine_vs_exact": float(g2 @ g.numpy() / (np.linalg.norm(g2) * np.linalg.norm(g.numpy()) + 1e-300)),
            "rel_error_on_composition_components": float(
                np.linalg.norm(g2[3:] - g.numpy()[3:]) / np.linalg.norm(g.numpy()[3:])
            ),
        }
    out["exact_grad"] = g.numpy().tolist()
    out["fd_grad"] = fd.tolist()
    (OUT / "gradcheck.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if "grad" not in k}, indent=1))


# -------------------------------------------------------------------------------- optimisation
def cmd_optimize(arm: str, seed: int):
    s, e, tgt = load_setup()
    rng = np.random.default_rng(1000 + seed)
    z0 = rng.normal(0, 1, 10)
    z = torch.tensor(z0, requires_grad=True)
    mg = arm not in ("nomass", "potonly")
    gg = arm not in ("nogeom", "potonly")
    opt = torch.optim.Adam([z], lr=LR)
    hist = []
    n_fwd = 0
    t0 = time.perf_counter()
    for _ in range(ITERS):
        opt.zero_grad()
        if arm == "fd":
            with torch.no_grad():
                j, _ = objective(z, e, tgt)
                zz = z.detach().clone()
                g = torch.zeros(10)
                h = 1e-5
                for i in range(10):
                    zp, zm = zz.clone(), zz.clone()
                    zp[i] += h
                    zm[i] -= h
                    g[i] = (objective(zp, e, tgt)[0] - objective(zm, e, tgt)[0]) / (2 * h)
                n_fwd += 21
            z.grad = g
        else:
            j, _ = objective(z, e, tgt, mg, gg)
            j.backward()
            n_fwd += 1
            if not gg:  # thickness variables are not design variables in these arms
                z.grad[:3] = 0.0
        opt.step()
        hist.append(float(j.detach()))
    zf = z.detach().numpy()
    res = {
        "arm": arm,
        "seed": seed,
        "z0": z0.tolist(),
        "z_final": zf.tolist(),
        "physical_final": [
            float(v) for v in torch.cat([torch.stack(physical(z.detach())[:5]), physical(z.detach())[5]])
        ],
        "J_final_torch": hist[-1],
        "J_final_dense": j_dense(zf, e, tgt),
        "n_forward_equivalents": n_fwd,
        "wall_s": time.perf_counter() - t0,
        "history": hist,
    }
    (OUT / "runs").mkdir(exist_ok=True)
    (OUT / "runs" / f"{arm}_seed{seed}.json").write_text(json.dumps(res))
    print(f"{arm} seed{seed}: J_dense={res['J_final_dense']:.3e} {res['wall_s']:.0f}s", flush=True)


def resonance(z, s):
    lo, hi = s["single_channel_window_eV"]
    grid = np.linspace(lo, hi, 1201)
    t = t_dense(np.asarray(z), grid)
    ip = int(np.argmax(t))
    return float(grid[ip]), float(t[ip])


def cmd_summarize():
    s, e, tgt = load_setup()
    runs = [json.loads(p.read_text()) for p in sorted((OUT / "runs").glob("*.json"))]
    arms = {}
    for r in runs:
        arms.setdefault(r["arm"], []).append(r)
    summary = {"E_star": s["E_star"], "Gamma_star": s["Gamma_star"], "arms": {}}
    for arm, rs in arms.items():
        js = np.array([r["J_final_dense"] for r in rs])
        summary["arms"][arm] = {
            "n": len(rs),
            "J_median": float(np.median(js)),
            "J_q25": float(np.quantile(js, 0.25)),
            "J_q75": float(np.quantile(js, 0.75)),
            "J_min": float(js.min()),
            "J_max": float(js.max()),
            "frac_J_below_1e-4": float(np.mean(js < 1e-4)),
            "frac_J_below_1e-3": float(np.mean(js < 1e-3)),
            "wall_s_median": float(np.median([r["wall_s"] for r in rs])),
            "forward_equivalents": int(rs[0]["n_forward_equivalents"]),
            "J_by_seed": {r["seed"]: r["J_final_dense"] for r in rs},
        }
    try:
        from scipy.stats import mannwhitneyu

        a = [r["J_final_dense"] for r in arms["exact"]]
        tests = {}
        for other in ("nomass", "nogeom", "potonly"):
            if other in arms:
                b = [r["J_final_dense"] for r in arms[other]]
                tests[f"exact_vs_{other}"] = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
        summary["mann_whitney_p"] = tests
    except Exception as exc:  # pragma: no cover
        summary["mann_whitney_p"] = str(exc)
    best = {arm: min(rs, key=lambda r: r["J_final_dense"]) for arm, rs in arms.items()}
    summary["best_resonance"] = {
        arm: dict(zip(["E_peak", "T_peak"], resonance(r["z_final"], s), strict=True), physical=r["physical_final"])
        for arm, r in best.items()
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items()}, indent=1, default=str)[:4000])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["setup", "gradcheck", "optimize", "summarize"])
    ap.add_argument("--arm", choices=["exact", "nomass", "nogeom", "potonly", "fd"], default="exact")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "setup":
        cmd_setup()
    elif a.cmd == "gradcheck":
        cmd_gradcheck()
    elif a.cmd == "optimize":
        cmd_optimize(a.arm, a.seed)
    else:
        cmd_summarize()
    (OUT / f"metadata_{a.cmd}.json").write_text(json.dumps(metadata.collect(ROOT, experiment=f"rtd_{a.cmd}"), indent=2))


if __name__ == "__main__":
    main()
