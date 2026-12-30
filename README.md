# gauge-explainability-topological-phases

Code and result summaries for

> N. L. Holanda and I. E. Cunha, *What machine learning learns about topological phases: gauge structure and principles of explainability*, arXiv (2027).

The paper studies explanations of machine-learned classifiers on a case with a known ground truth: real-space eigenvectors of Su-Schrieffer-Heeger (SSH) chains, whose input manifold is a bundle with the physics as base and a gauge (the basis inside each degenerate ±k subspace) as fibre. It re-tests the resulting principles on a Chern insulator (anisotropic QWZ) and on Laplacian positional encodings of graphs, and treats a longer-range chain (SSH-2) in an appendix.

This repository holds what is needed to reproduce the paper:
- the `sshgauge` package (models, datasets, gauges, features, the training protocol);
- the scripts that generate the data, one script per experiment, and one per figure;
- the numerical checks of the paper's closed-form results, and the tests;
- the pinned environment;
- small summaries of every run (`results/`), from which every figure can be redrawn in seconds.

`PREDICTIONS.md` lists, for each experiment, the predictions registered before it was run and how they were scored.

## Setup

```bash
uv sync                 # Python >= 3.12 (tested with 3.13); versions pinned in pyproject.toml / uv.lock
uv run pytest
```

Run with single-threaded BLAS (the scripts set it themselves): on 100 × 100 matrices multithreading only slows each run down. Parallelize across independent runs instead (some scripts also take `--jobs`).

**Solver-default eigenvectors depend on the LAPACK build and the CPU.** Inside degenerate subspaces the solver's basis is not fixed by any rule. Most of the paper uses stated gauge rules, which reproduce on any machine:
- inversion about a cell;
- random rotation inside degenerate subspaces;
- the anchor rule;
- disorder, open boundaries and the projector.

The exceptions are results computed in the solver's basis or in variants derived from it by sign flips or translations:
- the NumPy, LAPACK, shifted, random-sign and random-shift rows of Table I;
- Fig. 3(a)–(c);
- the corresponding rows of Fig. 4;
- the clean random-sign curves of Fig. 5.

On another machine these can differ in detail; in one comparison, per-eigenvector accuracy changed by up to two points. The shipped summaries are the paper's values.

## Data

Datasets are generated, not shipped: 0.5 GB per copy at 50 cells, 2.5 GB at 110. The default is the paper's setup: SSH-1, 50 cells, periodic, 81 × 81 grid on [−2, 2]².

```bash
uv run scripts/generate_dataset.py                          # SSH-1, NumPy solver
uv run scripts/generate_dataset.py --driver evr             # another LAPACK driver
uv run scripts/generate_dataset.py --n-cells 70             # other sizes: 51, 70, 90, 110
uv run scripts/generate_dataset.py --boundary open          # open chains
uv run scripts/generate_dataset.py --disorder 1 --disorder-pattern fresh   # chiral bond disorder
uv run scripts/generate_dataset.py --model ssh2             # SSH-2
uv run scripts/generate_dataset.py --model qwz              # QWZ Chern insulator, L = 10
```

Gauge variants are derived from a dataset by a stated rule and saved next to it, for example:

```bash
uv run scripts/derive_gauge.py random_rotation --seed 0
uv run scripts/derive_gauge.py parity --cell 0            # inversion about cell 0
uv run scripts/derive_gauge.py random_sign --seed 0
uv run scripts/derive_gauge.py shift --cells 7
uv run scripts/derive_gauge.py anchor --site 0
uv run scripts/derive_gauge.py random_rotation --seed 0 --model ssh2
```

Each experiment script's docstring lists the datasets and gauge variants it reads, and gives its command line. Scripts take the generator's options (`--model`, `--n-cells`, `--disorder`, …), not paths.

## Figures

All figures are redrawn into `figures/` from the shipped summaries in `results/`:

| Figure | Script | Inputs |
|---|---|---|
| 1 Phase diagrams of SSH-1 and SSH-2 | `experiments/fig1_phase_diagrams.py` | none (exact windings) |
| 2 The bundle at one wavenumber | `experiments/fig2_bundle.py` | none (computes eigenvectors) |
| 3 Entropy signatures across gauges | `experiments/fig3_signatures.py` | `results/e0`, `results/e1` |
| 4 Attribution methods × gauges | `experiments/fig4_methods_gauges.py` | `results/e12a` |
| 5 Difficulty curves | `experiments/fig5_difficulty.py` | `results/e10` |
| 6 QWZ parity selection rule | `experiments/fig6_qwz.py` | `results/e13d`, plus projector rows written by `e13d_parity_rule.py` |
| 7 Graph positional encodings | `experiments/fig7_graphs.py` | `results/e17` |
| 8 Data topology | `experiments/fig8_topology.py` | `results/e14` (recomputes the clouds) |

For example, `uv run experiments/fig3_signatures.py`.

## Tables and sections

| Paper | What | Scripts (in `experiments/` unless stated) |
|---|---|---|
| Sec. II A | Training protocol: ray split, near-boundary test set, vote | `sshgauge/ensembling.py`, `e0_reproduce.py` |
| Sec. II B | Exact rules, invariants, projector | `sshgauge/features.py`, `checks/t1_t6_ssh1_checks.py` |
| Sec. III, Table I, Fig. 3 | Signatures across gauges and solvers | `e0_reproduce.py --source data/<gauge variant> --features X` (100 rounds, about 6 min) |
| Sec. III, Fig. 4 | Several attribution methods: impurity, permutation, TreeSHAP, on-manifold Shapley, gradients | `e12a_attribution.py`, `e12b_nets.py`, `t8_onmanifold_shap.py` |
| Sec. III | Momentum-space positive control | `e15_facts.py`, `e15_momentum.py`, `e15_score.py`, `e15_posthoc.py` |
| Sec. IV, Table III | What one eigenvector's tree uses; windows | `e3_where.py`, `e3b_learned.py` |
| Sec. IV | Does the vote compute a winding? | `e4_votes.py` |
| Sec. IV, Fig. 5 | Difficulty curves (several hours) | `e10_difficulty.py` |
| Sec. V A, Table II | Where the peaks come from; lattice sizes | `t3_mechanism.py`, `e0_reproduce.py --n-cells {51,70,90,110}` |
| Sec. V B, Table IV | Disorder, the local chiral marker, attributions under disorder | `e7b_disorder.py`, `e12c_disorder.py` |
| Sec. V B | Open boundaries | `e6_facts.py`, `e0_reproduce.py --boundary open`, `e6_score.py` |
| Sec. V C, Table IV | The projector as input | `e9_projector.py` |
| Sec. VI | On-manifold attributions; projected integrated gradients | `t8_onmanifold_shap.py`, `e12d_projected_ig.py` |
| Sec. VII, Fig. 6 | QWZ Chern insulator | `e13_chern.py`, `e13b_nets.py`, `e13c_gauge_fixing.py`, `e13d_facts.py`, `e13d_parity_rule.py`, `checks/t7_qwz_checks.py`, `checks/t7_addendum_checks.py` |
| Sec. VIII, Fig. 7 | Graph positional encodings | `e17_facts.py`, `e17_graph_pe.py`, `e17b_orbit.py` |
| Sec. X, Fig. 8 | Persistent homology of the inputs | `e14_topology.py` |
| Appendix A | SSH-2 | `e8_facts.py`, `e8_score.py`, `e8_posthoc.py`, `e8b_*.py`, `e8c_*.py`, `e8d_distance.py` |
| Appendix B | Geometry of the eigenvector data; blind feature subsets | `fig2_bundle.py`, `checks/blind_dst_checks.py` |
| Appendix D, Table V | Intrinsic dimension; nearest-neighbour learners | `e11_manifold.py` |

The `checks/` scripts verify the paper's closed-form statements numerically against independent computations. Each takes minutes, and `checks/t7_addendum_checks.py` reads 4 GB memory-mapped.

## Predictions

Each experiment was registered before its code was written or run, with predictions, thresholds, a falsifier and the date. `PREDICTIONS.md` gives them as registered, along with the scored outcomes (failures included) and the analyses made afterwards, which are labelled post hoc. Smoke tests were run on scratch output and inspected only for timings, memory and file structure.

## Use of AI

The code in this repository was written and run with an AI coding agent (Claude Code, Anthropic) under the authors' direction, as described in the paper's AI Use Disclosure. It is verified by the test suite, by the numerical checks, and by exact rules that give the correct label for every input.

## Licence

MIT; see `LICENSE`. If you use this code, please cite the paper.
