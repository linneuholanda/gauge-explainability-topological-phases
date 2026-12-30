"""E10: difficulty curves, accuracy against the distance to the boundary and the training size.

Predictions D1-D4 were registered in PREDICTIONS.md before this script existed.

Data: SSH-1, 50 cells, periodic, 81 x 81; delta = 0 (the random-sign variant of the
default dataset, so that signs are neutral at every delta) and the E7b sets
delta = 0.3, 1, 2, 4 (fresh pattern, random signs; the E9 datasets).

Distance to the boundary: Lambda = mean_n ln|t2_n| - mean_n ln|t1_n| (models.log_ratio),
W = [Lambda > 0]. Eligible Hamiltonians: gapped (finite exact winding), finite Lambda,
and, without disorder, t1 t2 != 0 (the flat-band rays). Bins of |Lambda|: EDGES.

Split: no held-out near-boundary set. Each round draws a training set of whole rays
(ensembling.group_split, group = "ray") of about f times the eligible Hamiltonians and
evaluates on all other eligible Hamiltonians. Round r and fraction f use the same rays
for every input and learner (rng seeded with (seed, 10, r, index of f)).

Inputs and learners:
  X    the 100 amplitudes per eigenvector   tree (all eigenvectors of the training
                                            Hamiltonians), majority vote per Hamiltonian
  INV  (c, p, q) per eigenvector            tree and 1-NN (kd-tree), vote
  P    A-B block of the projector, 2500     tree and 1-NN (brute), one input per Hamiltonian
  H    signed bond amplitudes, 100          tree and 1-NN (brute), one input per Hamiltonian
  Vote ties count as errors. Tree = the paper's (entropy, unlimited depth).
Reference rules (no training), on the same evaluation sets: H one cell (|t2_n| > |t1_n|,
accuracy averaged over n), P summed and H summed (as in E9).

Reported per (dataset, input, learner, f): per-Hamiltonian accuracy per bin and overall
(mean, std over rounds), mean evaluated Hamiltonians per bin; per-eigenvector accuracy
for X and INV. Summary (results/e10/summary.json): Lambda_1/2 per cell (lower edge of
the lowest bin from which every bin with >= 50 evaluated Hamiltonians per round has
accuracy >= 0.75; inf if none) and N_0.9 per bin (smallest f with accuracy >= 0.9).

Examples (from the repository root):

    uv run experiments/e10_difficulty.py
    uv run experiments/e10_difficulty.py --datasets clean dis2 --inputs P H
    uv run experiments/e10_difficulty.py --only summary

Results: results/e10/<dataset>.json (saved after every cell; finished cells with the
requested rounds are skipped on a rerun) and results/e10/summary.json.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from sshgauge import dataset, ensembling, models, naming  # noqa: E402
from e3_where import invariants  # noqa: E402
from e9_projector import DATASETS, STRENGTHS, bonds, projector  # noqa: E402

PROTO = ensembling.PAPER["ssh1"]
SETS = {"clean": naming.base_name() + "__random_sign_seed0",
        **{k: DATASETS[k] for k in STRENGTHS}}
FRACTIONS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
EDGES = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, np.inf)
LEARNERS = {"X": ("tree",), "INV": ("tree", "1nn"), "P": ("tree", "1nn"), "H": ("tree", "1nn")}
PER_EIGENVECTOR = ("X", "INV")
MIN_BIN = 50
HALF, HIGH = 0.75, 0.9


# ---------------------------------------------------------------- data

def load(key: str) -> dict:
    d = dataset.load(naming.DATA_DIR / SETS[key])
    meta = d["metadata"]
    strength = (meta.get("disorder") or {}).get("strength", 0.0)
    prm = np.asarray(d["params"])
    lam = models.log_ratio("ssh1", prm[:, 0], prm[:, 1], d.get("disorder"), strength)
    we = np.asarray(d["winding_exact"])
    ok = np.isfinite(we) & np.isfinite(lam)
    if not strength:
        ok &= np.abs(prm[:, 0] * prm[:, 1]) > 1e-12
    labels = np.where(np.isfinite(we), we, 0).astype(int)
    assert np.all(labels[ok] == (lam[ok] > 0)), "label != [Lambda > 0]"
    abs_lam = np.abs(np.where(ok, lam, 0.0))
    return {"d": d, "eligible": ok, "labels": labels, "bin": np.digitize(abs_lam, EDGES[1:-1]),
            "groups": ensembling.eigenvector_groups(d, "ray"), "strength": strength}


def build_input(name: str, s: dict) -> np.ndarray:
    d = s["d"]
    if name == "X":
        return d["eigenvectors"]  # memory-mapped (n_ham, N, N) float32; rows = eigenvectors
    if name == "INV":
        return invariants(d).astype(np.float32)
    if name == "P":
        return projector(d).reshape(len(s["labels"]), -1)
    if name == "H":
        return bonds(d)
    raise ValueError(name)


def split(s: dict, r: int, fi: int) -> tuple[np.ndarray, np.ndarray, np.random.Generator]:
    elig = np.flatnonzero(s["eligible"])
    rng = np.random.default_rng([PROTO.seed, 10, r, fi])
    train = np.zeros(len(s["labels"]), bool)
    train[ensembling.group_split(s["groups"], elig, [int(round(FRACTIONS[fi] * len(elig)))], rng)[0]] = True
    return train, s["eligible"] & ~train, rng


# ---------------------------------------------------------------- learners

def make(learner: str, inp: str, rng: np.random.Generator):
    if learner == "tree":
        return ensembling.make_classifier(PROTO, random_state=int(rng.integers(2**31)))
    if learner == "1nn":
        return KNeighborsClassifier(n_neighbors=1, algorithm="kd_tree" if inp == "INV" else "brute")
    raise ValueError(learner)


def predict_hamiltonians(clf, x, idx: np.ndarray, per_eig: bool, chunk: int = 200):
    """Per-Hamiltonian prediction (vote, ties = -1) and, per eigenvector, the fraction correct."""
    if not per_eig:
        return clf.predict(np.asarray(x[idx])), None
    votes = np.empty(len(idx))
    for s in range(0, len(idx), chunk):
        xi = np.asarray(x[idx[s:s + chunk]])
        n, n_eig, n_feat = xi.shape
        pred = clf.predict(xi.reshape(-1, n_feat)).reshape(n, n_eig)
        votes[s:s + chunk] = pred.mean(axis=1)
    ham = np.where(votes > 0.5, 1, np.where(votes < 0.5, 0, -1))
    return ham, votes


def fit(clf, x, train_idx: np.ndarray, labels: np.ndarray, per_eig: bool):
    xt = np.asarray(x[train_idx])
    if per_eig:
        n, n_eig, n_feat = xt.shape
        clf.fit(xt.reshape(-1, n_feat), np.repeat(labels[train_idx], n_eig))
    else:
        clf.fit(xt, labels[train_idx])
    return clf


def binned(ok: np.ndarray, b: np.ndarray) -> tuple[list, list]:
    acc, cnt = [], []
    for i in range(len(EDGES) - 1):
        m = b == i
        cnt.append(int(m.sum()))
        acc.append(float(ok[m].mean()) if m.any() else np.nan)
    return acc, cnt


def summarize_rounds(rows: list[dict]) -> dict:
    out = {"rounds": len(rows)}
    for key in rows[0]:
        a = np.asarray([r[key] for r in rows], float)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean, std = np.nanmean(a, 0), np.nanstd(a, 0)
        rnd = lambda v: None if not np.isfinite(v) else round(float(v), 4)  # noqa: E731
        out[key] = [rnd(v) for v in np.atleast_1d(mean)] if a.ndim > 1 else rnd(mean)
        out[key + "_std"] = [rnd(v) for v in np.atleast_1d(std)] if a.ndim > 1 else rnd(std)
    return out


def run_cell(s: dict, x, inp: str, learner: str, fi: int, rounds: int) -> dict:
    labels, per_eig = s["labels"], inp in PER_EIGENVECTOR
    rows = []
    for r in range(rounds):
        train, ev, rng = split(s, r, fi)
        clf = fit(make(learner, inp, rng), x, np.flatnonzero(train), labels, per_eig)
        idx = np.flatnonzero(ev)
        ham, votes = predict_hamiltonians(clf, x, idx, per_eig)
        ok = ham == labels[idx]
        acc, cnt = binned(ok, s["bin"][idx])
        row = {"ham": float(ok.mean()), "ham_bins": acc, "count_bins": cnt,
               "n_train": int(train.sum()), "train_classes": int(len(np.unique(labels[train])))}
        if per_eig:  # fraction of eigenvectors voting for the true label
            eig_ok = np.where(labels[idx] == 1, votes, 1 - votes)
            row["eig"] = float(eig_ok.mean())
            row["eig_bins"] = [float(eig_ok[s["bin"][idx] == i].mean()) if np.any(s["bin"][idx] == i) else np.nan
                               for i in range(len(EDGES) - 1)]
        rows.append(row)
    return summarize_rounds(rows)


def rule_predictions(s: dict, p: np.ndarray, h: np.ndarray) -> dict:
    """Per-Hamiltonian correctness of the reference rules (no training)."""
    labels = s["labels"]
    t1, t2 = np.abs(h[:, 0::2]), np.abs(h[:, 1::2])
    pr = p.reshape(len(labels), int(np.sqrt(p.shape[1])), -1)
    return {"H_one_cell": ((t2 > t1).astype(int) == labels[:, None]).mean(axis=1),
            "H_summed": ((t2.sum(1) > t1.sum(1)).astype(int) == labels).astype(float),
            "P_summed": ((np.abs(pr[:, :, 1]).sum(1) > np.abs(pr[:, :, 0]).sum(1)).astype(int) == labels).astype(float)}


def run_rules(s: dict, correct: dict, fi: int, rounds: int) -> dict:
    out = {}
    for name, c in correct.items():
        rows = []
        for r in range(rounds):
            _, ev, _ = split(s, r, fi)
            idx = np.flatnonzero(ev)
            acc, cnt = binned(c[idx], s["bin"][idx])
            rows.append({"ham": float(c[idx].mean()), "ham_bins": acc, "count_bins": cnt})
        out[name] = summarize_rounds(rows)
    return out


# ---------------------------------------------------------------- driver

def run_dataset(key: str, a, out: Path) -> None:
    path = out / f"{key}.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    res.update({"dataset": SETS[key], "fractions": list(FRACTIONS), "edges": [float(e) for e in EDGES],
                "cells": res.get("cells", {}), "rules": res.get("rules", {})})
    s = load(key)
    elig_counts = [int(np.sum(s["eligible"] & (s["bin"] == i))) for i in range(len(EDGES) - 1)]
    res["eligible"] = int(s["eligible"].sum())
    res["eligible_bins"] = elig_counts
    print(f"{key}: {SETS[key]}, delta {s['strength']}, eligible {res['eligible']}, per bin {elig_counts}", flush=True)
    save = lambda: path.write_text(json.dumps(res, indent=1))  # noqa: E731

    cache = {}
    def get(inp):
        if inp not in cache:
            t = time.time()
            cache[inp] = build_input(inp, s)
            print(f"  input {inp} ready ({time.time() - t:.0f} s)", flush=True)
        return cache[inp]

    if "rules" in a.only:
        if not all(f"{f}" in res["rules"] and res["rules"][f"{f}"]["H_one_cell"]["rounds"] == a.rounds
                   for f in a.fractions):
            correct = rule_predictions(s, get("P"), get("H"))
            for f in a.fractions:
                res["rules"][f"{f}"] = run_rules(s, correct, FRACTIONS.index(f), a.rounds)
            save()
        print("  rules done", flush=True)

    if "cells" in a.only:
        for inp in a.inputs:
            for learner in LEARNERS[inp]:
                if learner not in a.learners:
                    continue
                for f in a.fractions:
                    name = f"{inp}/{learner}/{f}"
                    if res["cells"].get(name, {}).get("rounds") == a.rounds:
                        continue
                    t = time.time()
                    res["cells"][name] = run_cell(s, get(inp), inp, learner, FRACTIONS.index(f), a.rounds)
                    save()
                    c = res["cells"][name]
                    print(f"  {name:16s} ham {c['ham']:.4f} ± {c['ham_std']:.4f}, n_train {c['n_train']:.0f} "
                          f"({time.time() - t:.0f} s)", flush=True)
    del cache


def lambda_half(acc: list, cnt: list) -> float:
    ok = [i for i in range(len(acc)) if acc[i] is not None and cnt[i] is not None and cnt[i] >= MIN_BIN]
    best = np.inf
    for i in reversed(ok):
        if acc[i] < HALF:
            break
        best = EDGES[i]
    return float(best)


def summarize(out: Path) -> dict:
    summ = {"edges": [float(e) for e in EDGES], "min_bin": MIN_BIN, "lambda_half": {}, "n_0p9": {}, "overall": {}}
    for key in SETS:
        path = out / f"{key}.json"
        if not path.exists():
            continue
        res = json.loads(path.read_text())
        entries = {name: c for name, c in res["cells"].items()}
        entries.update({f"rule:{rname}/-/{f}": rv for f, rules in res["rules"].items() for rname, rv in rules.items()})
        lh, n9, ov = {}, {}, {}
        for name, c in entries.items():
            inp, learner, f = name.rsplit("/", 2)
            lh.setdefault(f"{inp}/{learner}", {})[f] = lambda_half(c["ham_bins"], c["count_bins"])
            ov.setdefault(f"{inp}/{learner}", {})[f] = c["ham"]
        for il, by_f in ov.items():
            fs = sorted(by_f, key=float)
            n9[il] = []
            for i in range(len(EDGES) - 1):
                hit = [float(f) for f in fs
                       if entries[f"{il}/{f}"]["ham_bins"][i] is not None
                       and entries[f"{il}/{f}"]["count_bins"][i] >= MIN_BIN
                       and entries[f"{il}/{f}"]["ham_bins"][i] >= HIGH]
                n9[il].append(min(hit) if hit else None)
        summ["lambda_half"][key], summ["n_0p9"][key], summ["overall"][key] = lh, n9, ov
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=lambda v: str(v)))
    for key, lh in summ["lambda_half"].items():
        print(f"{key}: Lambda_1/2 at f = 0.1: " + ", ".join(f"{il} {v.get('0.1')}" for il, v in lh.items()))
    return summ


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", choices=list(SETS), default=list(SETS))
    p.add_argument("--inputs", nargs="+", choices=list(LEARNERS), default=list(LEARNERS))
    p.add_argument("--learners", nargs="+", choices=("tree", "1nn"), default=["tree", "1nn"])
    p.add_argument("--fractions", nargs="+", type=float, choices=FRACTIONS, default=list(FRACTIONS))
    p.add_argument("--only", nargs="+", choices=("rules", "cells", "summary"), default=["rules", "cells", "summary"])
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--results", type=Path, default=ROOT / "results" / "e10")
    a = p.parse_args()
    a.results.mkdir(parents=True, exist_ok=True)
    for key in a.datasets:
        if "rules" in a.only or "cells" in a.only:
            if not (naming.DATA_DIR / SETS[key] / "metadata.json").exists():
                print(f"{key}: no dataset {SETS[key]}, skipped")
                continue
            run_dataset(key, a, a.results)
    if "summary" in a.only:
        summarize(a.results)


if __name__ == "__main__":
    main()
