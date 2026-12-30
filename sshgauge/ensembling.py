"""Eigenvector ensembling with bootstrap rounds: the protocol of the original paper.

Sec. II-III of Holanda & Griffith (2020):

1. Test set: Hamiltonians whose numerical winding (Eq. 24) is more than eps = 0.01
   from an integer ("near-boundary"); never used for training. (E0 replaces this
   rule by default; see below.)
2. Each round, the remaining Hamiltonians (the pool) are split at random into
   training and validation sets: 10% training for SSH-1 (556 of 5556 in the paper),
   50% for SSH-2.
3. A classifier is trained on every eigenvector of the training Hamiltonians, each
   labelled with its Hamiltonian's winding number: an entropy-criterion decision tree
   for SSH-1, a random forest of 25 entropy-criterion trees for SSH-2.
4. Eigenvector ensembling: each Hamiltonian's phase probabilities are the fractions
   of its eigenvectors classified in each phase; its predicted phase is the most
   frequent one (ties go to the lower winding number).
5. Bootstrap: repeat for n_rounds = 100 rounds with new random splits; average the
   probabilities (heatmaps, Figs. 4-5) and the normalized feature importances
   (entropy signatures, Fig. 6).

Differences from the paper, by design:

* Splits by eigenvector set (group = "ray", the SSH-1 default since 2026-11-25). SSH-1
  eigenvectors depend only on the ray of (t1, t2): scaling H, or flipping its sign,
  leaves them unchanged, so the 6400 gapped points of the 81 x 81 grid hold only 1939
  distinct eigenvector sets. A split by grid point puts identical inputs on both
  sides (with the earlier gap rule, 43% of test points and ~32% of validation points
  had their exact eigenvectors in training). Training, validation and test sets are
  therefore unions of whole rays. The paper's own test rule (integer test of Eq. 24)
  is a function of t2 / t1 and does not leak; its random train/validation split does.
  SSH-2 (fixed unit hoppings plus T1, T2) is not scale invariant: group = "point".

* Labels are the exact winding numbers (sshgauge.models.winding_exact). Points where
  the exact winding is undefined (gapless) are left out of training, validation and
  scoring; they still get predictions for the heatmaps. Some of them pass the
  paper's integer test (SSH-2 line T1 + T2 = 1), so the paper may have trained on them.
* Test set (test_rule = "margin", for disordered SSH-1 data): the Hamiltonians with the
  smallest |Lambda| = |mean ln|t2_n| - mean ln|t1_n|| (models.log_ratio), the distance
  to the disordered phase boundary; with ray groups a ray counts as near the boundary
  if any of its Hamiltonians is. Without disorder it selects the same rays as relgap.
* Test set (test_rule = "relgap", the SSH-1 default since 2026-11-25): as below, but
  measured by the relative gap min_k |h(k)| / max_k |h(k)| (models.relative_gap),
  which is scale invariant, so the test set is made of whole rays.
* Test set (test_rule = "gap", the SSH-2 default): the Hamiltonians closest to a phase
  boundary, measured by the bulk gap min_k |h(k)| (sshgauge.models.bulk_gap), as
  many as the paper's test set (test_fraction of the grid: 1005 / 6561 for SSH-1,
  1040 / 6561 for SSH-2), gapless points excluded. Gaps come in levels on the grid,
  and whole levels are taken: the size is the closest the levels allow (on 81 x 81,
  924 for SSH-1, whose gap ||t1| - |t2|| moves in steps of 0.05). The paper's integer test cannot be reproduced: its counts (1005 / 1040)
  and class mix match no k grid of the exact Eq. (24), and with the dataset's k grid
  only 144 non-gapless SSH-1 points fail it. The
  gap rule gives a near-boundary set of the paper's size, the same for both models
  and independent of any k grid. test_rule = "winding" keeps the paper's rule
  (test_eps, on test_nk k points, default the dataset's).

Accuracies are reported per eigenvector and per Hamiltonian (after ensembling), on
the training, validation (pool, away from the boundary) and test (near-boundary) sets.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from . import features, models

SETS = ("train", "val", "test")
METRICS = tuple(f"{kind}_{s}" for kind in ("eig", "ham") for s in SETS)


@dataclass(frozen=True)
class Protocol:
    classifier: str            # "tree" or "forest"
    train_fraction: float      # of the pool, each round
    n_estimators: int = 25     # forest only
    test_rule: str = "gap"     # "relgap", "gap" (smallest relative / bulk gaps) or "winding" (paper's integer test)
    test_fraction: float = 0.0  # gap rule: test-set size as a fraction of the grid
    test_eps: float = 0.01     # winding rule: paper's near-boundary threshold
    test_nk: int | None = None  # winding rule: k points (None: the dataset's)
    seed: int = 0
    transforms: str = "paper"  # DCT/DST: "paper" (Eqs. 5-11) or "original-code" (sshgauge/features.py)
    group: str = "point"       # "ray" (whole eigenvector sets, SSH-1) or "point" (grid points)


PAPER_GRID = 81 * 81
PAPER = {
    "ssh1": Protocol(classifier="tree", train_fraction=0.1, test_fraction=1005 / PAPER_GRID,
                     test_rule="relgap", group="ray"),
    "ssh2": Protocol(classifier="forest", train_fraction=0.5, n_estimators=25,
                     test_fraction=1040 / PAPER_GRID),
    # QWZ (E13 registration, 2026-12-20): SSH-1's protocol with symmetry-orbit groups
    "qwz": Protocol(classifier="tree", train_fraction=0.1, test_fraction=1005 / PAPER_GRID,
                    test_rule="relgap", group="orbit"),
}

# Table I and Sec. III of the paper: (val eig, test eig, val ham, test ham).
PAPER_TABLE = {
    ("ssh1", "X"): (0.9639, 0.7897, 1.000, 0.9919),
    ("ssh1", "XS"): (0.9444, 0.7763, 0.9853, 0.9853),
    ("ssh1", "DCT"): (0.9521, 0.7374, 0.9976, 0.9916),
    ("ssh1", "DCT_E"): (0.8280, 0.6067, 0.9979, 0.9191),
    ("ssh1", "DCT_SE"): (0.9444, 0.8176, 0.9853, 0.9934),
    ("ssh1", "DST"): (0.9533, 0.7314, 0.9906, 0.9856),
    ("ssh1", "DST_O"): (0.6942, 0.5420, 0.7088, 0.4798),
    ("ssh1", "DST_SO"): (0.9456, 0.7818, 0.9854, 0.9399),
    ("ssh2", "X"): (0.9709, 0.6634, 0.9972, 0.8797),
    ("ssh2", "XS"): (0.9590, 0.6168, 0.9961, 0.9961),
    ("ssh2", "DCT"): (0.9740, 0.6895, 0.9976, 0.8862),
    ("ssh2", "DCT_E"): (0.8990, 0.5357, 0.9955, 0.7897),
    ("ssh2", "DCT_SE"): (0.8999, 0.5030, 0.9956, 0.7671),
    ("ssh2", "DST"): (0.9735, 0.6878, 0.9971, 0.8899),
    ("ssh2", "DST_O"): (0.9042, 0.5527, 0.9918, 0.7427),
    ("ssh2", "DST_SO"): (0.8204, 0.4127, 0.9942, 0.5903),
}
PAPER_SPLIT = {  # test size, pool size, train size per round, test baseline
    "ssh1": {"test": 1005, "pool": 5556, "train": 556, "baseline": 0.5521},
    "ssh2": {"test": 1040, "pool": 5521, "train": 2761, "baseline": 0.3993},
}


def protocol_suffix(p: Protocol, model: str) -> str:
    ref = PAPER[model]
    out = ""
    if p.classifier != ref.classifier:
        out += f"_{p.classifier}"
    if p.classifier == "forest" and p.n_estimators != ref.n_estimators:
        out += f"_trees{p.n_estimators}"
    if p.train_fraction != ref.train_fraction:
        out += f"_train{p.train_fraction:g}".replace(".", "p")
    if p.test_rule != ref.test_rule:
        out += f"_{p.test_rule}"
    if p.test_rule == "winding":
        if p.test_eps != ref.test_eps:
            out += f"_eps{p.test_eps:g}".replace(".", "p").replace("-", "m")
        if p.test_nk is not None:
            out += f"_nk{p.test_nk}"
    elif p.test_fraction != ref.test_fraction:
        out += f"_testfrac{p.test_fraction:g}".replace(".", "p")
    if p.group != ref.group:
        out += f"_group{p.group}"
    if p.transforms != ref.transforms:
        out += "_codetransforms"
    if p.seed != ref.seed:
        out += f"_seed{p.seed}"
    return out


def eigenvector_groups(data: dict, group: str) -> np.ndarray:
    """Group id per Hamiltonian; Hamiltonians in one group have the same eigenvectors.

    "ray": SSH-1, the ray of (t1, t2) through the origin, (t1, t2) ~ (-t1, -t2)
    (exact without disorder; with weak disorder the eigenvectors agree to O(delta)).
    "orbit": QWZ, the symmetry orbit {(+-m, +-t)} (paper Sec. VII and the split rule of Sec. II A): the maps
    H(-m, t) = -S H S and H(m, -t) = S_y I H* I S_y relate the eigenvectors (and keep
    their moduli) while flipping C, so an orbit is kept within one set.
    "point": every Hamiltonian is its own group.
    """
    prm = np.asarray(data["params"])
    if group == "point":
        return np.arange(len(prm))
    if group == "orbit":
        if data["metadata"]["model"] != "qwz":
            raise ValueError("group='orbit' is the QWZ symmetry orbit {(+-m, +-t)}")
        key = np.round(np.abs(prm), 9) + 0.0
        return np.unique(key, axis=0, return_inverse=True)[1].ravel()
    if group != "ray":
        raise ValueError(f"unknown group {group!r}")
    if data["metadata"]["model"] != "ssh1":
        raise ValueError("group='ray' needs a model whose eigenvectors are scale invariant (ssh1)")
    # canonical unit direction: first component clearly nonzero made positive; values
    # within 1e-12 of zero count as zero (linspace grids give 0 as about +-1e-16)
    p = np.where(np.abs(prm) < 1e-12, 0.0, prm)
    norm = np.linalg.norm(p, axis=1)
    u = np.divide(p, norm[:, None], out=np.zeros_like(p), where=norm[:, None] > 0)
    flip = (u[:, 0] < 0) | ((u[:, 0] == 0) & (u[:, 1] < 0))
    u[flip] *= -1
    key = np.round(u, 9) + 0.0  # + 0.0 turns -0.0 into 0.0
    return np.unique(key, axis=0, return_inverse=True)[1].ravel()


def group_split(groups: np.ndarray, candidates: np.ndarray, sizes: list[int],
                rng: np.random.Generator) -> list[np.ndarray]:
    """Disjoint sets of whole groups drawn from `candidates`, each of about `sizes[i]` points.

    Groups are visited in random order; each set takes groups until its size is the
    closest it can get to the target (at least one group).
    """
    candidates = np.asarray(candidates)
    ug = rng.permutation(np.unique(groups[candidates]))
    members = {g: candidates[groups[candidates] == g] for g in ug}
    out, pos = [], 0
    for target in sizes:
        cum = np.cumsum([len(members[g]) for g in ug[pos:]])
        if len(cum) == 0:
            raise ValueError("not enough groups for the requested set sizes")
        take = int(np.argmin(np.abs(cum - target))) + 1
        out.append(np.sort(np.concatenate([members[g] for g in ug[pos:pos + take]])))
        pos += take
    return out


def split_sets(data: dict, p: Protocol) -> dict:
    """Test / pool / excluded masks, labels (exact winding numbers) and groups."""
    meta = data["metadata"]
    we = np.asarray(data["winding_exact"])
    prm = np.asarray(data["params"])
    gapless = ~np.isfinite(we)
    groups = eigenvector_groups(data, p.group)
    if p.test_rule == "relgap":
        gap = models.relative_gap(meta["model"], prm[:, 0], prm[:, 1])
    elif p.test_rule == "margin":
        dis = data.get("disorder")
        strength = (meta.get("disorder") or {}).get("strength", 0.0)
        gap = np.abs(models.log_ratio(meta["model"], prm[:, 0], prm[:, 1], dis, strength))
        gap = np.where(np.isnan(gap), 0.0, gap)  # +inf (a vanishing hopping, flat band): far from the boundary
        if p.group != "point":  # a group is as close to the boundary as its closest member
            gmin = np.full(groups.max() + 1, np.inf)
            np.minimum.at(gmin, groups[~gapless], gap[~gapless])
            gap = np.where(gapless, gap, gmin[groups])
    else:
        gap = models.bulk_gap(meta["model"], prm[:, 0], prm[:, 1])
    if p.test_rule in ("gap", "relgap", "margin"):
        n_test = int(round(p.test_fraction * len(we)))
        if not 0 < n_test < np.sum(~gapless):
            raise ValueError(f"test_fraction {p.test_fraction} gives {n_test} test points")
        # gaps come in levels on a regular grid (SSH-1: steps of 0.05 on 81 x 81): take
        # whole levels, the cut whose size is closest to n_test
        levels, counts = np.unique(np.round(gap[~gapless], 9), return_counts=True)
        cum = np.cumsum(counts)
        threshold = levels[np.argmin(np.abs(cum - n_test))]
        near = np.round(gap, 9) <= threshold
    elif p.test_rule == "winding":
        if p.test_nk is None:
            wn = np.asarray(data["winding_numeric"])
        else:
            wn = models.winding_numeric(meta["model"], prm[:, 0], prm[:, 1], p.test_nk)
        near = ~np.isfinite(wn) | (np.abs(wn - np.round(wn)) > p.test_eps)
    else:
        raise ValueError(f"unknown test_rule {p.test_rule!r}")
    test = near & ~gapless
    if p.group != "point":
        # a group must not straddle test and pool (with relgap it never does without disorder)
        mixed = np.intersect1d(groups[test], groups[~near & ~gapless])
        if len(mixed):
            test = test & ~np.isin(groups, mixed)
            near = near | np.isin(groups, mixed)
    return {"test": test, "pool": ~near & ~gapless, "gapless": gapless, "groups": groups,
            "gapless_passing_test": gapless & ~near, "labels": np.where(gapless, 0, we).astype(int),
            "test_gap_max": float(gap[test].max()) if test.any() else float("nan"),
            "pool_gap_min": float(gap[~near & ~gapless].min())}


def make_classifier(p: Protocol, random_state: int, jobs: int = 1):
    if p.classifier == "tree":
        return DecisionTreeClassifier(criterion="entropy", random_state=random_state)
    if p.classifier == "forest":
        return RandomForestClassifier(n_estimators=p.n_estimators, criterion="entropy",
                                      random_state=random_state, n_jobs=jobs)
    raise ValueError(f"unknown classifier {p.classifier!r}")


def feature_array(data: dict, feature_set: str, chunk: int = 500, transforms: str = "paper") -> np.ndarray:
    """(n_ham, N, F) float32 features of every eigenvector, computed chunk by chunk."""
    meta = data["metadata"]
    vecs = data["eigenvectors"]
    n_ham, n = vecs.shape[:2]
    out = np.empty((n_ham, n, features.n_features(feature_set, meta["model"], n)), np.float32)
    for s in range(0, n_ham, chunk):
        out[s:s + chunk] = features.compute(feature_set, np.asarray(vecs[s:s + chunk]), meta["model"], transforms)
    return out


def run(data: dict, feature_set: str, p: Protocol, out_dir: Path, n_rounds: int = 100,
        jobs: int = 1, progress: bool = True) -> dict:
    """Run (or resume) the bootstrap; state is saved after every round in out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = data["metadata"]
    config = {"dataset": meta, "feature_set": feature_set, "protocol": asdict(p)}
    cfg_file, state_file = out_dir / "config.json", out_dir / "state.npz"
    if cfg_file.exists():
        old = json.loads(cfg_file.read_text())
        if {k: old.get(k) for k in ("feature_set", "protocol")} != {k: config[k] for k in ("feature_set", "protocol")} \
                or old["dataset"].get("created") != meta.get("created"):
            raise ValueError(f"{out_dir} holds a run with a different configuration or dataset")
    else:
        cfg_file.write_text(json.dumps(config, indent=2))

    sets = split_sets(data, p)
    labels = sets["labels"]
    pool, test = np.flatnonzero(sets["pool"]), sets["test"]
    classes = np.unique(labels[pool])
    n_train = int(round(p.train_fraction * len(pool)))
    x = feature_array(data, feature_set, transforms=p.transforms)
    n_ham, n_eig, n_feat = x.shape

    if state_file.exists():
        st = dict(np.load(state_file))
        done = int(st["rounds_done"])
    else:
        st = {"metrics": np.full((0, len(METRICS)), np.nan), "importances": np.zeros((0, n_feat)),
              "prob_sum": np.zeros((n_ham, len(classes))), "rounds_done": 0}
        done = 0
    start = time.time()
    for r in range(done, n_rounds):
        rng = np.random.default_rng([p.seed, r])
        train = np.zeros(n_ham, bool)
        if p.group == "point":
            train[rng.choice(pool, n_train, replace=False)] = True
        else:
            train[group_split(sets["groups"], pool, [n_train], rng)[0]] = True
        val = sets["pool"] & ~train
        clf = make_classifier(p, random_state=int(rng.integers(2**31)), jobs=jobs)
        clf.fit(x[train].reshape(-1, n_feat), np.repeat(labels[train], n_eig))
        pred = np.empty((n_ham, n_eig), np.int64)
        for s in range(0, n_ham, 500):
            pred[s:s + 500] = clf.predict(x[s:s + 500].reshape(-1, n_feat)).reshape(-1, n_eig)
        frac = np.stack([(pred == c).mean(axis=1) for c in classes], axis=1)
        ham_pred = classes[np.argmax(frac, axis=1)]
        row = []
        for kind in ("eig", "ham"):
            for m in (train, val, test):
                ok = (pred[m] == labels[m][:, None]) if kind == "eig" else (ham_pred[m] == labels[m])
                row.append(float(ok.mean()))
        imp = np.zeros(n_feat)
        imp[:] = clf.feature_importances_
        st["metrics"] = np.vstack([st["metrics"], row])
        st["importances"] = np.vstack([st["importances"], imp])
        st["prob_sum"] = st["prob_sum"] + frac
        st["rounds_done"] = r + 1
        np.savez(out_dir / "state.tmp.npz", **st)
        (out_dir / "state.tmp.npz").replace(state_file)
        if progress:
            print(f"  round {r + 1}/{n_rounds}: val ham {row[4]:.4f}, test ham {row[5]:.4f}, "
                  f"test eig {row[2]:.4f}  ({time.time() - start:.0f} s)", flush=True)

    summary = summarize(data, feature_set, p, st, sets, classes, n_train)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    np.save(out_dir / "probabilities.npy", st["prob_sum"] / max(1, st["rounds_done"]))
    np.save(out_dir / "signature.npy", st["importances"].mean(axis=0))
    return summary


def summarize(data, feature_set, p, st, sets, classes, n_train) -> dict:
    labels, test, pool = sets["labels"], sets["test"], sets["pool"]
    m = st["metrics"]
    model = data["metadata"]["model"]
    sig = st["importances"].mean(axis=0)
    order = np.argsort(sig)[::-1]
    cols = features.feature_labels(feature_set, model, data["eigenvectors"].shape[1])
    comp = lambda mask: {int(c): round(float(np.mean(labels[mask] == c)), 4) for c in classes}  # noqa: E731
    test_counts = np.array([np.sum(labels[test] == c) for c in classes])
    return {
        "model": model, "n_cells": data["metadata"]["n_cells"], "feature_set": feature_set,
        "rounds": int(st["rounds_done"]),
        "accuracy_mean": dict(zip(METRICS, np.round(m.mean(axis=0), 4).tolist())),
        "accuracy_std": dict(zip(METRICS, np.round(m.std(axis=0), 4).tolist())),
        "paper": dict(zip(("eig_val", "eig_test", "ham_val", "ham_test"),
                          PAPER_TABLE.get((model, feature_set), (None,) * 4))),
        "split": {"test": int(test.sum()), "pool": int(pool.sum()), "train": n_train,
                  "group": p.group, "test_groups": int(len(np.unique(sets["groups"][test]))),
                  "pool_groups": int(len(np.unique(sets["groups"][pool]))),
                  "test_rule": p.test_rule, "test_gap_max": round(sets["test_gap_max"], 6),
                  "pool_gap_min": round(sets["pool_gap_min"], 6),
                  "gapless_excluded": int(sets["gapless"].sum()),
                  "gapless_passing_test_criterion": int(sets["gapless_passing_test"].sum()),
                  "test_baseline": round(float(test_counts.max() / max(1, test.sum())), 4),
                  "pool_composition": comp(pool), "test_composition": comp(test)},
        "paper_split": PAPER_SPLIT.get(model),
        "signature_top": [[int(cols[i]), round(float(sig[i]), 4)] for i in order[:12]],
        "top6_share": round(float(sig[order[:6]].sum()), 4),
    }
