"""E0: reproduce the original paper (Table I, Figs. 4-6) with its protocol.

Runs the bootstrap of sshgauge/ensembling.py for each feature set and prints the
accuracies next to the paper's. Examples (from the repository root):

    uv run experiments/e0_reproduce.py                          # SSH-1, all 8 feature sets
    uv run experiments/e0_reproduce.py --model ssh2 --jobs 4    # SSH-2, forest on 4 cores
    uv run experiments/e0_reproduce.py --features X --rounds 10 # quick look
    uv run experiments/e0_reproduce.py --n-cells 110 --features X
    uv run experiments/e0_reproduce.py --test-rule winding      # paper's integer test instead
    uv run experiments/e0_reproduce.py --source data/ssh1_L50_periodic_numpy_g81__parity_cell10

The test set is the paper's size, chosen as the Hamiltonians with the smallest
relative gap, and all sets are unions of whole rays of (t1, t2), which share their
eigenvectors (sshgauge/ensembling.py explains why). The dataset is found from the generator's options (standard names), or given with
--source (e.g. a gauge variant, for E1). Results go to
results/e0/<dataset>/<feature set>[<protocol suffix>]/: config.json, state.npz
(updated after every round, so an interrupted run resumes where it stopped, and a
later run with more --rounds extends it), summary.json, probabilities.npy (mean
phase probabilities per Hamiltonian, the heatmaps) and signature.npy (mean
normalized feature importances, the entropy signature).
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sshgauge import dataset, ensembling, features, models, naming  # noqa: E402

RESULTS = ROOT / "results" / "e0"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    naming.add_base_arguments(p, models.MODELS, dataset.DRIVERS)
    p.add_argument("--source", type=Path, help="dataset folder (overrides the dataset options)")
    p.add_argument("--features", nargs="+", choices=features.FEATURE_SETS,
                   help="feature sets (default: all that apply to this lattice size)")
    p.add_argument("--rounds", type=int, default=100, help="bootstrap rounds (paper: 100)")
    p.add_argument("--jobs", type=int, default=1, help="cores for the random forest")
    g = p.add_argument_group("protocol (defaults: the paper's for the model)")
    g.add_argument("--classifier", choices=("tree", "forest"))
    g.add_argument("--train-fraction", type=float)
    g.add_argument("--n-estimators", type=int)
    g.add_argument("--test-rule", choices=("relgap", "margin", "gap", "winding"),
                   help="relgap: smallest relative gaps (SSH-1 default); gap: smallest bulk gaps "
                        "(SSH-2 default); margin: smallest |mean ln|t2_n| - mean ln|t1_n|| "
                        "(disordered SSH-1); winding: paper's integer test")
    g.add_argument("--group", choices=("ray", "point"),
                   help="split by eigenvector set (ray, SSH-1 default) or by grid point")
    g.add_argument("--test-fraction", type=float, help="gap rule: test size as a fraction of the grid")
    g.add_argument("--test-eps", type=float, help="winding rule: threshold (paper: 0.01)")
    g.add_argument("--test-nk", type=int, help="winding rule: k points (default: dataset's)")
    g.add_argument("--seed", type=int)
    g.add_argument("--transforms", choices=features.TRANSFORMS,
                   help="DCT/DST definitions: paper (Eqs. 5-11, default) or original-code (to explain Table I)")
    p.add_argument("--results", type=Path, default=RESULTS, help="results folder")
    a = naming.resolve(p.parse_args())

    source = a.source or a.data_dir / naming.base_name_from_args(a)
    if not (source / "metadata.json").exists():
        hint = "" if a.source else ("; generate it with: uv run scripts/generate_dataset.py "
                                    + naming.base_options(a)).rstrip()
        p.error(f"no dataset at {source}{hint}")
    data = dataset.load(source)
    model, n_sites = data["metadata"]["model"], data["metadata"]["n_sites"]

    proto = ensembling.PAPER[model]
    changes = {k: v for k, v in {"classifier": a.classifier, "train_fraction": a.train_fraction,
                                  "n_estimators": a.n_estimators, "test_rule": a.test_rule,
                                  "test_fraction": a.test_fraction, "test_eps": a.test_eps,
                                  "test_nk": a.test_nk, "seed": a.seed, "transforms": a.transforms,
                                  "group": a.group}.items() if v is not None}
    proto = replace(proto, **changes)
    sets = a.features or [f for f in features.FEATURE_SETS
                          if not features.needs_subsets(f) or n_sites == features.SUBSET_N_SITES]

    rows = []
    for fs in sets:
        out = a.results / source.name / (fs + ensembling.protocol_suffix(proto, model))
        print(f"{source.name} / {fs}: {a.rounds} rounds -> {out}", flush=True)
        s = ensembling.run(data, fs, proto, out, n_rounds=a.rounds, jobs=a.jobs)
        rows.append(s)

    s0 = rows[0]["split"]
    ps = ensembling.PAPER_SPLIT.get(model, {})
    print(f"\nSplit ({s0['test_rule']} rule): test {s0['test']} (paper {ps.get('test')}), "
          f"pool {s0['pool']} (paper {ps.get('pool')}), train/round {s0['train']} (paper {ps.get('train')}); "
          f"gapless excluded {s0['gapless_excluded']}; test gaps <= {s0['test_gap_max']}, "
          f"pool gaps >= {s0['pool_gap_min']}; test baseline {s0['test_baseline']} (paper {ps.get('baseline')})")
    print(f"Pool composition {s0['pool_composition']}, test composition {s0['test_composition']}")
    print(f"\n{'features':8s} {'rounds':>6s}   {'val eig':>15s} {'test eig':>15s} {'val ham':>15s} {'test ham':>15s}   top-6")
    for s in rows:
        m, sd, pp = s["accuracy_mean"], s["accuracy_std"], s["paper"]
        cells = []
        for key, pkey in (("eig_val", "eig_val"), ("eig_test", "eig_test"), ("ham_val", "ham_val"), ("ham_test", "ham_test")):
            ref = "  -   " if pp[pkey] is None else f"{pp[pkey]:.4f}"
            cells.append(f"{m[key]:.4f}±{sd[key]:.3f}|{ref}")
        print(f"{s['feature_set']:8s} {s['rounds']:6d}   " + " ".join(f"{c:>15s}" for c in cells)
              + f"   {s['top6_share']:.2f}")
    print("(each cell: ours mean ± std over rounds | paper)")


if __name__ == "__main__":
    main()
