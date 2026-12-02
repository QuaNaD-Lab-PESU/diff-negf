# diff-negf 3D

<sub>A project of the <a href="https://github.com/QuaNaD-Lab-PESU">Quantum and Nano Devices Laboratory (QuaNaD)</a>, PES University (EC-Campus), Bengaluru.</sub>

Code and data for the paper **"Differentiable 3D Quantum Transport Beyond Potentials"**
([PDF](paper/diff-negf-3d-paper.pdf))
by Eshwar R A (Department of Computer Science and Engineering, PES University, Bengaluru) and
Shreyus Goutham Kumar (Department of Electronics and Communication Engineering, PES University, Bengaluru).
This research was conducted as part of the Quantum and Nano Devices Laboratory (QuaNaD), PES University (EC-Campus).

This is a three-dimensional, finite-volume, effective-mass NEGF solver whose transmission T(E) can be
differentiated exactly with respect to the things a device designer actually changes: the potential,
the effective-mass field (anisotropic, voxel by voxel), the cell widths and interface positions, the lead
parameters and the device–lead coupling. Gradients come from hand-written adjoints of the recursive
Green's function (RGF) sweep, so one backward pass gives the gradient for every voxel at once.

![Method overview](docs/method_overview.png)

*How it works. (1) The device is a voxel grid with semi-infinite leads at both ends; the picture is the
best mode-filter design from the paper. (2) The Hamiltonian is cut into x-slices; a forward RGF sweep
gives T(E), and a reverse (adjoint) sweep carries ∂J/∂H back through every slice and into the leads.
(3) A loss J scores the transmission over an energy window. (4) The gradient map shown is the real
∂J/∂θ of the plain wire at the first optimiser step. All panels are generated from this repository by
`python docs/make_method_figure.py`.*

## What is new compared with existing differentiable transport codes

Earlier differentiable NEGF work (including the 1D code this repository grew from) differentiates with
respect to a potential or tight-binding matrix elements. Here the derivatives go through the
finite-volume assembly itself, which is what makes material and geometry design possible:

| | this code |
|---|---|
| Dimensions | full 3D, non-uniform orthogonal mesh, Dirichlet or Neumann side walls |
| Differentiable inputs | potential U(r), effective masses m*ₓ, m*ᵧ, m*_z (r), cell widths / interface positions, lead masses and potentials, contact coupling |
| Leads | exact multichannel leads, including leads whose mass varies across the cross-section (core–clad wires), differentiated through a Stein-equation adjoint |
| Mismatched contacts | a surface correction for leads that differ from the first device slice |
| Memory | pattern-form adjoints use 3.1× less memory than autograd without checkpointing; with √Nₓ segment checkpoints, 16× less at Nₓ = 256 |
| Verification | every derivative class checked against central finite differences through an independent NumPy dense solver (relative errors ≤ 1e-6, typically 1e-12 to 1e-10) |

## Install

Python 3.10 or newer (the paper used 3.13). Everything runs on a CPU.

```bash
git clone https://github.com/eshwarRA/diff-negf-3d.git
cd diff-negf-3d
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-3d.txt        # exact versions used for the paper
```

`requirements-3d.txt` pins the versions used for every number in the paper (NumPy, SciPy, PyTorch, Matplotlib).
Looser versions (NumPy ≥ 1.26, PyTorch ≥ 2.0) work for the library itself.

## Quickstart

```bash
python examples/quickstart.py
```

The example builds a 10 nm × 10 nm wire with a 2 nm barrier that is both higher in energy and heavier in mass,
computes T(E) at eight energies, backpropagates the mean transmission, and checks the potential gradient
against a finite difference:

```
T(E):   [0.1922 0.3641 0.4765 1.2295 1.6453 1.9315 2.6209 3.819 ]
dJ/dU   (sum over barrier) : -7.6064473907637105
dJ/dm_x (sum over barrier) : -11.39685435555886
finite difference: -7.60644739   adjoint: -7.60644739
```

The core of it is three calls:

```python
from diffnegf3d import CartesianFVMesh, EffectiveMassField, FVDiscretization, LeadSpec
from diffnegf3d.torch_assembly import FVParams
from diffnegf3d.adjoint import transmission_from_params

disc = FVDiscretization(mesh, EffectiveMassField(mx, my, mz), left_lead, right_lead)
p = FVParams.from_discretization(disc, potential=u)            # every field becomes a torch leaf
T = transmission_from_params(p, energies, method="reverse", checkpoint="sqrt")
T.mean().backward()                                            # p.potential.grad, p.mx.grad, p.dx.grad, ...
```

`method` can be `"sensitivity"` (default), `"reverse"` or `"autograd"` (plain PyTorch through the RGF graph,
kept as a reference). `checkpoint` (`None`, an interval `k`, or `"sqrt"`) turns on segment checkpointing
for the reverse adjoint. Array and index conventions are in [`docs/diffnegf3d/CONVENTIONS.md`](docs/diffnegf3d/CONVENTIONS.md).

## Tests

```bash
python -m pytest -q
```

139 tests pass in about half a minute, covering the 3D package and the upstream 1D suite. One module
(`test_regression_prototype.py`) compares against the original single-file 3D prototype, which is not
part of this release; it is skipped automatically.

## Reproducing the paper

Every table and figure has one command; raw outputs are already in `benchmarks/results/`, so the figures can be
redrawn without rerunning anything. The full mapping, with runtimes, is in [`REPRODUCE_3D.md`](REPRODUCE_3D.md).

| Paper | What | Command |
|---|---|---|
| Fig. 1 | method overview | `python docs/make_method_figure.py --paper OUTDIR` |
| Fig. 2, Table 4 | forward verification, lead accuracy | `python benchmarks/stage1_fv_verification.py`, `python benchmarks/stage2_lead_accuracy.py` |
| Sec. 4.3 | RGF scaling | `python benchmarks/stage2_rgf_scaling.py` |
| Tables 5–6, Fig. 3 | gradient memory and checkpointing | `python benchmarks/stage3_adjoint_cost.py`, `python benchmarks/stage3c_checkpoint.py` |
| Figs. 2–3 (rendering) | | `python benchmarks/paper_figures.py OUTDIR` |
| Sec. 5.3, Tables 7–8, Fig. 4 | reconstruction of published 3D FV-NEGF examples | see `benchmarks/mosallanejad2025/README.md` |
| Sec. 5.4.1, Table 9, Figs. 5–7 | Study A: Si/SiO₂ voxel mode filter | see `benchmarks/inverse_design_3d/README.md` |
| Sec. 5.4.2–5.4.3, Tables 10–11, Fig. 8 | Study B: core–shell resonant-tunnelling wire with movable interfaces | `benchmarks/heterostructure_design/rtd_design.py`, `figures.py`, then `benchmarks/paired_stats.py` |

The confirmatory runs followed protocols written before they started:
[`research/PROTOCOL_E5c_confirmatory.md`](research/PROTOCOL_E5c_confirmatory.md) and
[`research/PROTOCOL_E6.md`](research/PROTOCOL_E6.md). Each run writes a metadata JSON next to its output
(versions, command, timing).

## Main results in one paragraph

The solver agrees with dense inversion to 1e-11 or better, conserves current to 5e-15, and its derivatives
match finite differences for every parameter class. In Study A (a 1200-voxel Si/SiO₂ mode filter), all 40
confirmatory designs beat the best of 45 parametric constrictions (median J = 5.1e-5 against 2.2e-4). In Study B (an AlGaAs core–shell resonant-tunnelling
wire), letting the optimiser move interfaces gave better designs than freezing the geometry in all 20 paired
seeds (median paired ratio 3.3, Holm-corrected p = 5.7e-6), and finite differences reached the same designs
at 5.7× the time. The exact mass derivatives are needed for correct gradients (dropping them gives an 8% gradient error), but
they did not buy better designs here: in Study B the exact arm won 16 of 20 pairs by only 2%, and in Study A the
mass-dropped arm was slightly better in 15 of 20. The paper reports this as is.

## Repository layout

```
src/diffnegf3d/            the 3D library
  mesh.py, materials.py      non-uniform FV mesh; anisotropic effective-mass fields
  discretization.py          conservative two-point-flux assembly, volume normalisation, slice blocks
  leads.py                   surface Green's functions (mode-space, diagonal-hop, decimation), surface correction
  rgf.py                     recursive Green's function sweep
  torch_assembly.py          differentiable assembly (FVParams, LeadParams)
  adjoint.py                 lead adjoints (Stein equation) and RGF adjoints (sensitivity, reverse, checkpointed)
  dense.py, reference_fe.py  independent NumPy dense oracle; Q1 finite-element reference
src/negf_numpy.py, negf_torch.py   the upstream 1D solvers
tests/                     test suite (3D package + upstream 1D)
examples/quickstart.py     the example above
benchmarks/                one script per paper experiment; raw results in benchmarks/results/
research/                  protocols fixed before the confirmatory runs, and their run logs
paper/                     the paper (PDF)
docs/                      method figure and its script, conventions, the original 1D README
verification/, surrogate/, inverse_design/, figures/, data/, figs/   upstream 1D study (see docs/README_1D.md)
```

## Acknowledgement

This research was conducted as part of the Quantum and Nano Devices Laboratory (QuaNaD), PES University (EC-Campus). The 3D solver builds directly on QuaNaD's
[diff-negf](https://github.com/QuaNaD-Lab-PESU/diff-negf) 1D code. If you use this code, please credit QuaNaD
along with the authors (see [Citation](#citation)).

## The 1D code underneath

This work extends QuaNaD's [diff-negf](https://github.com/QuaNaD-Lab-PESU/diff-negf), a benchmark-validated
differentiable 1D NEGF solver with a neural-operator surrogate and an inverse-design protocol, by Shreyus
Goutham Kumar. Its code, data and README are kept unchanged in this repository
([`docs/README_1D.md`](docs/README_1D.md)).

## Limitations

Coherent, single-band, effective-mass transport only: no self-consistent electrostatics, no scattering, no
magnetic field. Meshes are orthogonal with diagonal mass tensors, and leads are x-periodic with one cell per
period. Dense slice factorisations cost O(Nₓ M³), so the results here use cross-sections up to M = 400 cells;
device-scale cross-sections need structured slice solvers or GPUs. Section 6 of the paper lists these in full.

## Citation

If you use this code, please cite the paper and the 1D software it builds on (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{eshwar2026diff3d,
  title   = {Differentiable 3D Quantum Transport Beyond Potentials},
  author  = {Eshwar R A and Goutham Kumar, Shreyus},
  year    = {2026},
  note    = {Preprint. Quantum and Nano Devices Laboratory (QuaNaD), PES University (EC-Campus)},
  url     = {https://github.com/eshwarRA/diff-negf-3d}
}

@software{gouthamkumar2026diffnegf,
  author  = {Goutham Kumar, Shreyus},
  title   = {diff-negf: a benchmark-validated differentiable NEGF solver for inverse design of quantum transport},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/QuaNaD-Lab-PESU/diff-negf}
}
```

## Licence

The upstream 1D code is MIT licensed ([`LICENSE`](LICENSE)). The licence for the 3D additions
(`src/diffnegf3d/`, `tests/test_diffnegf3d/`, `benchmarks/`, `examples/`, `docs/`) is to be set by the authors
before release.

## Contact

Eshwar R A and Shreyus Goutham Kumar (shreyasgouatham@pes.edu), Quantum and Nano Devices Laboratory (QuaNaD),
PES University. Issues and pull requests are welcome.
