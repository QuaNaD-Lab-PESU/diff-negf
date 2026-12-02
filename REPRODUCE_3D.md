# Reproducing "Differentiable 3D Quantum Transport Beyond Potentials"

This research was conducted as part of the Quantum and Nano Devices Laboratory (QuaNaD), PES University (EC-Campus).

## Environment
`pip install -r requirements-3d.txt` (CPU only). All results use complex128. Runtimes below are for a small two-core machine.
Memory experiments additionally use `MALLOC_MMAP_THRESHOLD_=131072` (set by the scripts' subprocess launcher).

## Tests
`python -m pytest -q` (3D package and the upstream 1D suite; the prototype-regression module is skipped when `research/prototype_3d/` is absent).

## Every table and figure
| Manuscript item | Command | Raw output (`benchmarks/results/...`) | Runtime |
|---|---|---|---|
| Fig. 2(a,b), Table 4 (forward) | `python benchmarks/stage1_fv_verification.py` | `stage1_fv_verification/` | ~5 min |
| Fig. 2(c), lead accuracy and timings (Sec. 5.2) | `python benchmarks/stage2_lead_accuracy.py` | `stage2_lead_accuracy/` | ~10 min |
| Forward scaling (Sec. 4.3, 5.2) | `python benchmarks/stage2_rgf_scaling.py` | `stage2_rgf_scaling/` | ~10 min |
| Table 5 | `python benchmarks/stage3_adjoint_cost.py` | `stage3_adjoint_cost/` | ~20 min |
| Fig. 3, Table 6 | `python benchmarks/stage3c_checkpoint.py` | `stage3c_checkpoint/` | ~30 min |
| Figs. 2–3 rendering | `python benchmarks/paper_figures.py OUTDIR` | – | seconds |
| Sec. 5.3, Tables 7–8, Fig. 4 (reconstruction study) | see `benchmarks/mosallanejad2025/README.md` | `mosallanejad2025/` | ~3 h |
| Sec. 5.4.1 mode filter, exploratory (E5), Figs. 5–7 | `benchmarks/inverse_design_3d/README.md` | `inverse_design_3d/` | ~2 h |
| Sec. 5.4.1, Table 9, confirmatory (E5c, 20+20 seeds) | `mode_filter.py optimize --seed S --mode {exact, nomass} --schedule v2` for S = 100..119; then `confirmatory.py` | `inverse_design_3d/` | ~4 h |
| Sec. 5.4.2–5.4.3, Tables 10–11, Fig. 8 (E6) | `heterostructure_design/rtd_design.py setup / gradcheck / optimize --arm A --seed S / summarize`; `figures.py` | `heterostructure_design/` | ~2 h |
| Paired statistics (Tables 10–11) | `python benchmarks/paired_stats.py` | `paired_stats.json` | seconds |
| Method overview graphic (README) | `python docs/make_method_figure.py` | `docs/method_overview.png` | ~15 s |
| Fig. 1 (method overview, paper version) | `python docs/make_method_figure.py --paper OUTDIR` | `OUTDIR/fig_overview.pdf` | ~15 s |
| Library quickstart | `python examples/quickstart.py` | stdout | ~2 s |

Protocols fixed before the confirmatory runs: `research/PROTOCOL_E5c_confirmatory.md`, `research/PROTOCOL_E6.md`.
Every run writes a metadata JSON (git commit, versions, host, command).
