"""Stage 1 verification experiments for the generalised FV discretisation.

Writes raw data + metadata to ``benchmarks/results/stage1_fv_verification/``.

Experiments
-----------
E1-eta   : eta sweep vs upstream 1D double barrier.
E1-step  : abrupt mass-step transmission vs BenDaniel-Duke continuum, uniform
           and nonuniform (0.6x right cells) refinement.
E1-eig   : closed transverse box eigenvalues vs gamma (q pi/W)^2, uniform and
           smoothly stretched meshes, Dirichlet and Neumann.
E1-flux  : plane-current conservation residual on random heterogeneous devices.

Usage: ``python benchmarks/stage1_fv_verification.py``
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import negf_numpy as upstream  # noqa: E402
from diffnegf3d import (  # noqa: E402
    HBAR2_OVER_2M0,
    HBAR2_OVER_2M0_UPSTREAM,
    CartesianFVMesh,
    EffectiveMassField,
    FVDiscretization,
    LeadSpec,
    metadata,
)
from diffnegf3d.dense import plane_currents, transmission_dense  # noqa: E402

OUT = ROOT / "benchmarks" / "results" / "stage1_fv_verification"


def chain(dx, mx, ll, lr, hbar=HBAR2_OVER_2M0):
    mesh = CartesianFVMesh(np.asarray(dx, float), [1.0], [1.0], boundary_y="neumann", boundary_z="neumann")
    mass = EffectiveMassField(np.asarray(mx, float).reshape(-1, 1, 1), 1.0, 1.0, hbar2_over_2m0=hbar)
    return FVDiscretization(mesh, mass, ll, lr)


def write_csv(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def e1_eta():
    a, m = 0.1, 0.067
    u = np.concatenate([np.zeros(20), np.full(10, 0.3), np.zeros(40), np.full(10, 0.3), np.zeros(20)])
    e = np.linspace(0.02, 0.4, 60)
    t_up = upstream.negf_transmission(e, u, a, m)
    lead = LeadSpec(a, m, 1.0, 1.0)
    disc = chain(np.full(u.size, a), np.full(u.size, m), lead, lead, HBAR2_OVER_2M0_UPSTREAM)
    rows = []
    for eta in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 0.0]:
        t = transmission_dense(disc, u.reshape(-1, 1, 1), e, eta_device=eta, eta_lead=max(eta, 1e-12)).transmission
        rows.append([eta, float(np.max(np.abs(t - t_up)))])
    write_csv("E1_eta_sweep.csv", ["eta_device_ev(=eta_lead,min 1e-12)", "max_abs_dT_vs_upstream"], rows)
    return rows


def e1_step():
    m1, m2, e = 0.067, 0.25, 0.08
    k1, k2 = np.sqrt(e * m1 / HBAR2_OVER_2M0), np.sqrt(e * m2 / HBAR2_OVER_2M0)
    v1, v2 = k1 / m1, k2 / m2
    exact = 4 * v1 * v2 / (v1 + v2) ** 2
    rows = []
    for ratio in [1.0, 0.6]:
        for h in [0.4, 0.2, 0.1, 0.05, 0.025]:
            n = 8
            dx = np.concatenate([np.full(n, h), np.full(n, ratio * h)])
            mx = np.concatenate([np.full(n, m1), np.full(n, m2)])
            disc = chain(dx, mx, LeadSpec(h, m1, 1, 1), LeadSpec(ratio * h, m2, 1, 1))
            t = transmission_dense(disc, 0.0, [e], eta_lead=1e-12).transmission[0]
            rows.append([ratio, h, t, exact, abs(t - exact)])
    write_csv("E1_mass_step.csv", ["right_cell_ratio", "h_nm", "T_fv", "T_bdd_exact", "abs_err"], rows)
    return rows


def e1_eig():
    width, m = 5.0, 0.2
    rows = []
    for bc, q0 in [("dirichlet", 1), ("neumann", 0)]:
        for stretch in [1.0, 1.15]:
            for n in [10, 20, 40, 80, 160]:
                s_ = np.linspace(0, 1, n + 1)
                b = np.log(stretch) * 10
                faces = width * s_ if b == 0 else width * np.expm1(b * s_) / np.expm1(b)
                mesh = CartesianFVMesh(
                    [1.0], np.diff(faces), [1.0], boundary_y=bc, boundary_z="neumann", boundary_x="neumann"
                )
                h = FVDiscretization(mesh, EffectiveMassField(1.0, np.full(mesh.shape, m), 1.0)).hamiltonian(0.0)
                ev = np.sort(np.linalg.eigvalsh(h.toarray()))[:3]
                exact = HBAR2_OVER_2M0 / m * (np.arange(q0, q0 + 3) * np.pi / width) ** 2
                err = float(np.max(np.abs(ev - exact) / np.maximum(exact, 1e-3)))
                rows.append([bc, stretch, n, err])
    write_csv("E1_transverse_eigs.csv", ["bc", "stretch_param", "n_cells", "max_rel_err_lowest3"], rows)
    return rows


def e1_flux():
    rows = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        shape = (6, 3, 2)
        mesh = CartesianFVMesh(
            0.3 + rng.random(6), 0.6 + rng.random(3), 0.6 + rng.random(2), boundary_y="dirichlet", boundary_z="neumann"
        )
        mass = EffectiveMassField(*(0.05 + 0.1 * rng.random((3, *shape))))
        disc = FVDiscretization(mesh, mass, LeadSpec(0.8, 0.1, 0.07, 0.07), LeadSpec(0.4, 0.05, 0.09, 0.06, 0.02))
        u = 0.1 * rng.random(shape)
        for e in [1.0, 1.6, 2.4]:
            t, j = plane_currents(disc, u, e, eta_lead=1e-12)
            rows.append([seed, e, t, float(np.max(np.abs(j - t)) / max(t, 1e-300))])
    write_csv("E1_flux_conservation.csv", ["seed", "energy_ev", "T", "max_rel_plane_current_dev"], rows)
    return rows


def orders(errs):
    errs = np.asarray(errs, float)
    return list(np.log2(errs[:-1] / errs[1:]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    eta = e1_eta()
    step = e1_step()
    eig = e1_eig()
    flux = e1_flux()
    summary = {
        "eta_sweep": eta,
        "mass_step_orders": {str(r): orders([row[4] for row in step if row[0] == r]) for r in (1.0, 0.6)},
        "transverse_eig_orders": {
            f"{bc}-{s}": orders([row[3] for row in eig if row[0] == bc and row[1] == s])
            for bc in ("dirichlet", "neumann")
            for s in (1.0, 1.15)
        },
        "flux_max_rel_dev": max(r[3] for r in flux),
    }
    meta = metadata.collect(ROOT, experiment="stage1_fv_verification", seeds=list(range(5)), dtype="float64/complex128")
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
