"""E7b: moderate and strong chiral bond disorder (SSH-1, periodic, fresh pattern per Hamiltonian).

The accuracies and signatures at each strength come from the paper's protocol,
run with the disorder-aware test set:

    uv run experiments/e0_reproduce.py --source data/<dataset> --features X \\
        --test-rule margin --results results/e7

This script adds what that protocol cannot measure. For each strength:

labels     label changes against the clean chain and where they sit; an independent
           check of the labels on a sample (winding of det D(theta) with a twisted
           boundary bond, models.twisted_winding, vs mean ln|t2_n| > mean ln|t1_n|)
localize   participation ratio PR = 1 / (N sum |psi|^4) of every eigenvector (1:
           extended over the N sites, 1/N: on one site); per-eigenvector validation
           accuracy of the protocol's tree by PR quartile, and their Spearman correlation
cross      a tree trained on the clean chain (same sign rule, ray split) applied to
           the disordered Hamiltonians: per-Hamiltonian agreement with the disordered
           labels and with the clean labels, overall and on the Hamiltonians whose
           label the disorder changed

Examples (from the repository root):

    uv run experiments/e7b_disorder.py --strengths 0.3 1 2 4
    uv run experiments/e7b_disorder.py --strengths 2 --only cross

Datasets: data/ssh1_L50_periodic_numpy_g81_dis<strength>_fresh_seed0__random_sign_seed0
(and the clean ..._g81__random_sign_seed0 for cross); results go to
results/e7b/<dataset>/<analysis>.json.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sshgauge import dataset, ensembling, models, naming  # noqa: E402

PROTO = replace(ensembling.PAPER["ssh1"], test_rule="margin")
CLEAN = naming.DATA_DIR / "ssh1_L50_periodic_numpy_g81__random_sign_seed0"


def name(strength: float) -> str:
    return naming.base_name(disorder=strength, disorder_pattern="fresh") + "__random_sign_seed0"


def labels(d: dict, seed: int, n_check: int) -> dict:
    we, wc = np.asarray(d["winding_exact"]), np.asarray(d["winding_clean"])
    prm = np.asarray(d["params"])
    both = np.isfinite(we) & np.isfinite(wc)
    ch = both & (we != wc)
    r = np.hypot(prm[:, 0], prm[:, 1])
    rel = models.relative_gap("ssh1", prm[:, 0], prm[:, 1], 256)
    idx = np.random.default_rng(seed).choice(np.flatnonzero(np.isfinite(we)), n_check, replace=False)
    agree = sum(models.twisted_winding(dataset.hamiltonian(d, i)) == we[i] for i in idx)
    out = {"labelled": int(np.isfinite(we).sum()), "nan": int(np.isnan(we).sum()),
           "changed": int(ch.sum()), "changed_fraction": round(float(ch.sum() / both.sum()), 4),
           "changed_median_abs_t": round(float(np.median(r[ch])), 3) if ch.any() else None,
           "changed_median_clean_relgap": round(float(np.median(rel[ch])), 3) if ch.any() else None,
           "twisted_winding_check": f"{agree}/{n_check}"}
    print(f"  labels: changed {out['changed']} ({out['changed_fraction']}), at median |t| "
          f"{out['changed_median_abs_t']}; twisted-boundary winding agrees on {out['twisted_winding_check']}")
    return out


def participation(v: np.ndarray) -> np.ndarray:
    """PR per eigenvector (rows), normalized by the number of sites."""
    return 1.0 / (v.shape[-1] * np.sum(v ** 4, axis=-1))


def train_tree(d: dict, x: np.ndarray, sets: dict, rng: np.random.Generator):
    pool = np.flatnonzero(sets["pool"])
    n_train = int(round(PROTO.train_fraction * len(pool)))
    tr = ensembling.group_split(sets["groups"], pool, [n_train], rng)[0]
    clf = ensembling.make_classifier(PROTO, random_state=int(rng.integers(2**31)))
    clf.fit(x[tr].reshape(-1, x.shape[-1]), np.repeat(sets["labels"][tr], x.shape[1]))
    val = np.setdiff1d(pool, tr)
    return clf, val


def localize(d: dict, x: np.ndarray, rounds: int) -> dict:
    sets = ensembling.split_sets(d, PROTO)
    pr = participation(np.asarray(d["eigenvectors"]))
    hits, prs = [], []
    for r in range(rounds):
        clf, val = train_tree(d, x, sets, np.random.default_rng([PROTO.seed, r]))
        pred = clf.predict(x[val].reshape(-1, x.shape[-1])).reshape(len(val), -1)
        hits.append((pred == sets["labels"][val][:, None]).ravel())
        prs.append(pr[val].ravel())
    hits, prs = np.concatenate(hits), np.concatenate(prs)
    q = np.quantile(prs, [0.25, 0.5, 0.75])
    bins = np.digitize(prs, q)
    rho = spearmanr(prs, hits).statistic
    out = {"pr_quartiles": [round(float(v), 4) for v in q], "pr_median_all": round(float(np.median(pr)), 4),
           "val_eig_by_pr_quartile": [round(float(hits[bins == b].mean()), 4) for b in range(4)],
           "spearman_pr_vs_correct": round(float(rho), 4), "rounds": rounds}
    print(f"  localization: median PR {out['pr_median_all']}; val eig by PR quartile (most localized first) "
          f"{out['val_eig_by_pr_quartile']}; Spearman {out['spearman_pr_vs_correct']}")
    return out


def cross(d: dict, x: np.ndarray, rounds: int) -> dict:
    c = dataset.load(CLEAN)
    xc = ensembling.feature_array(c, "X")
    sets_c = ensembling.split_sets(c, ensembling.PAPER["ssh1"])
    we, wc = np.asarray(d["winding_exact"]), np.asarray(d["winding_clean"])
    ok = np.isfinite(we) & np.isfinite(wc)
    ch = ok & (we != wc)
    votes = np.zeros(len(we))
    for r in range(rounds):
        rng = np.random.default_rng([PROTO.seed, r])
        pool = np.flatnonzero(sets_c["pool"])
        tr = ensembling.group_split(sets_c["groups"], pool, [int(round(0.1 * len(pool)))], rng)[0]
        clf = ensembling.make_classifier(PROTO, random_state=int(rng.integers(2**31)))
        clf.fit(xc[tr].reshape(-1, xc.shape[-1]), np.repeat(sets_c["labels"][tr], xc.shape[1]))
        for s in range(0, len(we), 500):
            votes[s:s + 500] += clf.predict(x[s:s + 500].reshape(-1, x.shape[-1])).reshape(-1, x.shape[1]).mean(1)
    pred = (votes / rounds > 0.5).astype(float)
    out = {"rounds": rounds,
           "agree_disordered_all": round(float(np.mean(pred[ok] == we[ok])), 4),
           "agree_clean_all": round(float(np.mean(pred[ok] == wc[ok])), 4),
           "n_changed": int(ch.sum()),
           "agree_disordered_on_changed": round(float(np.mean(pred[ch] == we[ch])), 4) if ch.any() else None,
           "agree_clean_on_changed": round(float(np.mean(pred[ch] == wc[ch])), 4) if ch.any() else None}
    print(f"  clean-trained tree: agrees with disordered labels {out['agree_disordered_all']}, clean labels "
          f"{out['agree_clean_all']}; on the {out['n_changed']} changed labels: disordered "
          f"{out['agree_disordered_on_changed']}, clean {out['agree_clean_on_changed']}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--strengths", type=float, nargs="+", default=[0.3, 1.0, 2.0, 4.0])
    p.add_argument("--only", nargs="+", choices=("labels", "localize", "cross"),
                   default=["labels", "localize", "cross"])
    p.add_argument("--rounds", type=int, default=10, help="localize and cross: training rounds")
    p.add_argument("--check", type=int, default=200, help="labels: Hamiltonians checked by twisted winding")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--results", type=Path, default=ROOT / "results" / "e7b")
    a = p.parse_args()
    for s in a.strengths:
        src = naming.DATA_DIR / name(s)
        if not (src / "metadata.json").exists():
            print(f"strength {s:g}: no dataset {src.name}, skipped")
            continue
        print(f"strength {s:g}: {src.name}")
        d = dataset.load(src)
        x = ensembling.feature_array(d, "X") if {"localize", "cross"} & set(a.only) else None
        out = a.results / src.name
        out.mkdir(parents=True, exist_ok=True)
        for an in a.only:
            res = {"labels": lambda: labels(d, a.seed, a.check), "localize": lambda: localize(d, x, a.rounds),
                   "cross": lambda: cross(d, x, a.rounds)}[an]()
            (out / f"{an}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
