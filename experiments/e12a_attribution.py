"""E12a: multi-method attribution for trees and forests (predictions M1-M5, registered
2026-12-05 in PREDICTIONS.md before this script was written).

Inputs: X (the 100 eigenvector amplitudes, per eigenvector, majority vote per Hamiltonian)
in six gauges (numpy, numpy shifted by 7 cells, random signs, parity about cells 0 and
10, random rotation), and P (the E9 projector features, 2500 per Hamiltonian, one input
per Hamiltonian). Clean SSH-1, 50 cells, the paper's protocol with the ray split and the
relgap test set. Round r uses exactly E0's split and random_state (seed [0, r]), so the
numpy-gauge tree of round r is E0's tree of round r (checked: impurity importances equal
results/e0/.../X/state.npz).

Learners: the paper's tree; a 25-tree forest (same criterion, same random_state); 1-NN
(Euclidean, brute force) only for permutation importance and on-manifold values (X).

Methods, per round:
  impurity       feature_importances_
  permutation    drop in accuracy when one feature is permuted across the evaluation
                 sample (3 repeats, negative drops set to 0; features used in no split of
                 a tree or forest are 0 exactly and are not evaluated). X: per-eigenvector accuracy
                 on 20 000 validation eigenvectors (k != 0, pi; 500 of them for 1-NN, reported only);
                 P: per-Hamiltonian accuracy on all validation Hamiltonians
  shap_path      TreeSHAP, path-dependent; mean |phi| (class 1) over 2000 validation inputs
  shap_int       TreeSHAP, interventional, background 200 training inputs (shap's
                 default masker would keep only 100); same inputs
  onmanifold     (X only) Shapley values over the 50 cells with the empirical conditional
                 of the T8 check (experiments/t8_onmanifold_shap.py): v(S) = mean model
                 output (class-1 probability) over the 25 nearest of 60 000 reference
                 eigenvectors in the coordinates of S; 300 explained validation
                 eigenvectors (k != 0, pi; t1 t2 != 0), 10 permutations each; the same
                 neighbours serve every learner and the exact label. Credit shares are
                 phi / (f(x) - v(empty)); explained points with |f(x) - v(empty)| < 0.1
                 are skipped for that learner (unstable normalization; the count is saved).
                 Two reference sets: "train_ref" (all eligible eigenvectors of the training
                 rays, about 53 000: fewer than the 60 000 registered, which do not exist; the
                 registered variant) and "val_ref" (from the validation rays, excluding the explained
                 eigenvectors' Hamiltonians; exploratory, not scored: on training rays a
                 fully grown tree and 1-NN reproduce the labels, so train_ref mostly
                 measures the data, while val_ref also sees the models' errors).

Profiles are normalized to sum 1 (site level for X, feature level for P). Results per
input in results/e12a/<input>.json, saved after every round (resumable); scoring of
M1-M5 in results/e12a/summary.json (--only summary).

    uv run experiments/e12a_attribution.py                      # all inputs, 5 rounds
    uv run experiments/e12a_attribution.py --inputs parity0 P   # a subset (run several in parallel)
    uv run experiments/e12a_attribution.py --only summary
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("TQDM_DISABLE", "1")  # shap's progress bars

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import shap  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from sshgauge import dataset, ensembling, features, naming  # noqa: E402
from e9_projector import projector  # noqa: E402

PROTO = ensembling.PAPER["ssh1"]
FOREST = replace(PROTO, classifier="forest")
GAUGES = {"numpy": {}, "shift7": dict(gauge="shift", param=7),
          "random_sign": dict(gauge="random_sign", seed=0),
          "parity0": dict(gauge="parity", param=0), "parity10": dict(gauge="parity", param=10),
          "random_rotation": dict(gauge="random_rotation", seed=0)}
INPUTS = tuple(GAUGES) + ("P",)
N_PERM, N_PERM_NN, N_SHAP, N_BG = 20000, 500, 2000, 200
N_REF, N_EXPLAIN, K_NN, OM_PERMS, PERM_REPEATS = 60000, 300, 25, 10, 3
MIN_SPAN = 0.1
METHODS_X = ("impurity", "permutation", "shap_path", "shap_int")
TREE_LEARNERS = ("tree", "forest")
OM_LEARNERS = ("exact", "tree", "forest", "1nn")


# ----------------------------------------------------------------------------- helpers

def normalize(v: np.ndarray) -> list:
    v = np.clip(np.asarray(v, float), 0, None)
    s = v.sum()
    return (v / s if s > 0 else v).tolist()


def round_split(sets: dict, n_ham: int, r: int) -> tuple[np.ndarray, np.ndarray, int]:
    """E0's split of round r: training rays, validation mask, classifier random_state."""
    pool = np.flatnonzero(sets["pool"])
    n_train = int(round(PROTO.train_fraction * len(pool)))
    rng = np.random.default_rng([PROTO.seed, r])
    train = np.zeros(n_ham, bool)
    train[ensembling.group_split(sets["groups"], pool, [n_train], rng)[0]] = True
    return train, sets["pool"] & ~train, int(rng.integers(2**31))


def proba1(clf, x: np.ndarray, chunk: int = 50000) -> np.ndarray:
    col = list(clf.classes_).index(1) if 1 in clf.classes_ else None
    if col is None:
        return np.zeros(len(x))
    return np.concatenate([clf.predict_proba(x[s:s + chunk])[:, col] for s in range(0, len(x), chunk)])


def knn_predict(nn: KNeighborsClassifier, x: np.ndarray, chunk: int = 2000) -> np.ndarray:
    return np.concatenate([nn.predict(x[s:s + chunk]) for s in range(0, len(x), chunk)]).astype(float)


def wave_numbers(x: np.ndarray, n_cells: int, chunk: int = 500) -> np.ndarray:
    """q = round(arccos(c) L / 2 pi) per eigenvector, from the invariant c = cos k."""
    q = np.empty(x.shape[:2], int)
    for s in range(0, len(x), chunk):
        c = features.bilinear_invariants(np.asarray(x[s:s + chunk], np.float64))[..., 0]
        q[s:s + chunk] = np.rint(np.arccos(np.clip(c, -1, 1)) * n_cells / (2 * np.pi))
    return q


def used_features(clf) -> np.ndarray:
    """Features that appear in at least one split (permuting any other leaves the output unchanged)."""
    trees = clf.estimators_ if hasattr(clf, "estimators_") else [clf]
    f = np.concatenate([t.tree_.feature for t in trees])
    return np.unique(f[f >= 0])


def permutation_drop(predict, xs: np.ndarray, ys: np.ndarray, rng, repeats: int,
                     features_to_test: np.ndarray | None = None) -> np.ndarray:
    """Mean accuracy drop per feature (columns of xs) when that column is permuted.

    Features outside `features_to_test` get 0 without being evaluated (exact for trees:
    a feature used in no split cannot change the output). The random draws are still
    made for every feature, so the result does not depend on which features are skipped.
    """
    acc0 = float((predict(xs) == ys).mean())
    drop = np.zeros(xs.shape[1])
    test = np.zeros(xs.shape[1], bool)
    test[np.arange(xs.shape[1]) if features_to_test is None else features_to_test] = True
    xp = xs.copy()
    for j in range(xs.shape[1]):
        if not test[j]:
            for _ in range(repeats):
                rng.permutation(len(xs))
            continue
        for _ in range(repeats):
            xp[:, j] = xs[rng.permutation(len(xs)), j]
            drop[j] += acc0 - float((predict(xp) == ys).mean())
        xp[:, j] = xs[:, j]
    return drop / repeats


def permutation_drop_1nn(ref: np.ndarray, yref: np.ndarray, xs: np.ndarray, ys: np.ndarray,
                         rng, repeats: int, chunk: int = 250) -> np.ndarray:
    """Permutation importance of 1-NN, updating squared distances one column at a time."""
    n, f = xs.shape
    perms = [[rng.permutation(n) for _ in range(repeats)] for _ in range(f)]
    ref64 = np.asarray(ref, np.float64)
    rn = (ref64 ** 2).sum(1)
    correct0, correct = 0, np.zeros((f, repeats))
    for s in range(0, n, chunk):
        xc = np.asarray(xs[s:s + chunk], np.float64)
        d = (xc ** 2).sum(1)[:, None] + rn[None, :] - 2 * xc @ ref64.T
        correct0 += int((yref[np.argmin(d, 1)] == ys[s:s + chunk]).sum())
        for j in range(f):
            old = (xc[:, j:j + 1] - ref64[None, :, j]) ** 2
            for t in range(repeats):
                new_col = np.asarray(xs[perms[j][t][s:s + chunk], j], np.float64)
                dp = d - old + (new_col[:, None] - ref64[None, :, j]) ** 2
                correct[j, t] += int((yref[np.argmin(dp, 1)] == ys[s:s + chunk]).sum())
    return (correct0 - correct.mean(1)) / n


def treeshap_mean_abs(clf, xs: np.ndarray, background: np.ndarray | None) -> np.ndarray:
    if background is None:
        e = shap.TreeExplainer(clf)
    else:
        masker = shap.maskers.Independent(background, max_samples=len(background))  # default keeps only 100
        e = shap.TreeExplainer(clf, data=masker, feature_perturbation="interventional")
    v = np.asarray(e.shap_values(xs, check_additivity=False))
    col = list(clf.classes_).index(1)
    return np.abs(v[..., col]).mean(0)


def onmanifold(xs: np.ndarray, fx: np.ndarray, ref: np.ndarray, fref: np.ndarray, rng,
               perms: int = OM_PERMS, k: int = K_NN) -> tuple[np.ndarray, np.ndarray]:
    """Cell Shapley values for several value functions at once.

    xs (n, 2L) explained inputs; fx (m, n) each function's value at them; ref (R, 2L);
    fref (m, R). Returns phi (m, n, L) and v_empty (m,).
    """
    n, L = len(xs), xs.shape[1] // 2
    v0 = fref.mean(1)
    phi = np.zeros((len(fref), n, L))
    for i in range(n):
        diff2 = ((ref - xs[i]) ** 2).reshape(len(ref), L, 2).sum(-1)
        for _ in range(perms):
            order = rng.permutation(L)
            dist = np.zeros(len(ref))
            prev = v0.copy()
            for j, c in enumerate(order):
                dist += diff2[:, c]
                cur = fx[:, i] if j == L - 1 else fref[:, np.argpartition(dist, k)[:k]].mean(1)
                phi[:, i, c] += cur - prev
                prev = cur
    return phi / perms, v0


def credit_shares(phi: np.ndarray, fx: np.ndarray, v0: np.ndarray) -> tuple[list, list, list]:
    """Mean normalized credit per cell for each function, skipping unstable points."""
    shares, ses, used = [], [], []
    for m in range(len(phi)):
        span = fx[m] - v0[m]
        ok = np.abs(span) >= MIN_SPAN
        norm = phi[m][ok] / span[ok, None]
        shares.append(norm.mean(0).tolist() if ok.any() else [float("nan")] * phi.shape[2])
        ses.append((norm.std(0, ddof=1) / np.sqrt(ok.sum())).tolist() if ok.sum() > 1 else [float("nan")] * phi.shape[2])
        used.append(int(ok.sum()))
    return shares, ses, used


def load_state(path: Path, config: dict) -> dict:
    if path.exists():
        st = json.loads(path.read_text())
        if st["config"] != config:
            raise ValueError(f"{path} holds a run with another configuration")
        return st
    return {"config": config, "rounds": []}


def save(path: Path, st: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(st))
    tmp.replace(path)


# ----------------------------------------------------------------------------- X inputs

def run_x(name: str, rounds: int, jobs: int, out: Path) -> None:
    d = dataset.load(naming.path(**GAUGES[name]))
    L = d["metadata"]["n_cells"]
    config = {"input": name, "dataset": d["metadata"].get("created"), "rounds_planned": rounds,
              "n_perm": N_PERM, "n_perm_nn": N_PERM_NN, "n_shap": N_SHAP, "n_bg": N_BG,
              "n_ref": N_REF, "n_explain": N_EXPLAIN, "k": K_NN, "om_perms": OM_PERMS,
              "perm_repeats": PERM_REPEATS, "min_span": MIN_SPAN}
    path = out / f"{name}.json"
    st = load_state(path, config)
    sets = ensembling.split_sets(d, PROTO)
    labels = sets["labels"]
    x = ensembling.feature_array(d, "X")  # float32, as in E0
    n_ham, n_eig, nf = x.shape
    q = wave_numbers(x, L)
    t = np.asarray(d["params"])
    good_ham = (t[:, 0] != 0) & (t[:, 1] != 0)
    elig = (q != 0) & (q != L // 2) & good_ham[:, None]  # (n_ham, n_eig)
    print(f"{name}: {n_ham} Hamiltonians, eligible eigenvectors {int(elig.sum())}", flush=True)

    for r in range(len(st["rounds"]), rounds):
        t0 = time.time()
        train, val, rs = round_split(sets, n_ham, r)
        xtr = x[train].reshape(-1, nf)
        ytr = np.repeat(labels[train], n_eig)
        tree = ensembling.make_classifier(PROTO, random_state=rs).fit(xtr, ytr)
        forest = ensembling.make_classifier(FOREST, random_state=rs, jobs=jobs).fit(xtr, ytr)
        nn = KNeighborsClassifier(n_neighbors=1, algorithm="brute").fit(xtr, ytr)
        rec = {"round": r, "n_train_ham": int(train.sum()), "seconds": {}}

        # accuracies (per eigenvector and per Hamiltonian; validation and test)
        acc = {}
        for lname, clf in (("tree", tree), ("forest", forest)):
            for sname, m in (("val", val), ("test", sets["test"])):
                pred = (proba1(clf, x[m].reshape(-1, nf)) > 0.5).astype(int).reshape(-1, n_eig)
                acc[f"{lname}_{sname}_eig"] = float((pred == labels[m][:, None]).mean())
                frac1 = pred.mean(1)
                ham = np.where(frac1 > 0.5, 1, 0)  # ties (0.5) go to the lower winding, as in E0
                acc[f"{lname}_{sname}_ham"] = float((ham == labels[m]).mean())
        rec["accuracy"] = acc
        rec["seconds"]["fit_acc"] = round(time.time() - t0, 1)

        # samples (gauge-independent: same (Hamiltonian, eigenvector) pairs in every gauge)
        rng = np.random.default_rng([PROTO.seed, 12, r])
        vh, ve = np.nonzero(elig & val[:, None])
        th, te = np.nonzero(elig & train[:, None])
        pick = rng.choice(len(vh), N_PERM, replace=False)
        xs = x[vh[pick], ve[pick]]
        ys = labels[vh[pick]]
        bg_h, bg_e = np.nonzero(np.broadcast_to(train[:, None], (n_ham, n_eig)))
        bgi = rng.choice(len(bg_h), N_BG, replace=False)
        background = x[bg_h[bgi], bg_e[bgi]]
        ex = rng.choice(len(vh), N_EXPLAIN, replace=False)
        ex_h, ex_e = vh[ex], ve[ex]
        tref = rng.choice(len(th), min(N_REF, len(th)), replace=False)  # ~53 000 exist (registered 60 000)
        vpool = np.flatnonzero(~np.isin(vh, ex_h))
        vref = rng.choice(vpool, N_REF, replace=False)

        prof = {}
        prof["impurity"] = {"tree": normalize(tree.feature_importances_),
                            "forest": normalize(forest.feature_importances_)}
        t1 = time.time()
        prng = np.random.default_rng([PROTO.seed, 13, r])
        prof["permutation"] = {
            "tree": normalize(permutation_drop(tree.predict, xs, ys, prng, PERM_REPEATS, used_features(tree))),
            "forest": normalize(permutation_drop(forest.predict, xs, ys, prng, PERM_REPEATS, used_features(forest))),
            "1nn": normalize(permutation_drop_1nn(xtr, ytr, xs[:N_PERM_NN], ys[:N_PERM_NN], prng, PERM_REPEATS)),
        }
        rec["seconds"]["permutation"] = round(time.time() - t1, 1)
        t1 = time.time()
        prof["shap_path"] = {ln: normalize(treeshap_mean_abs(c, xs[:N_SHAP], None))
                             for ln, c in (("tree", tree), ("forest", forest))}
        rec["seconds"]["shap_path"] = round(time.time() - t1, 1)
        t1 = time.time()
        prof["shap_int"] = {ln: normalize(treeshap_mean_abs(c, xs[:N_SHAP], background))
                            for ln, c in (("tree", tree), ("forest", forest))}
        rec["seconds"]["shap_int"] = round(time.time() - t1, 1)
        rec["sample_acc_1nn"] = float((knn_predict(nn, xs[:N_PERM_NN]) == ys[:N_PERM_NN]).mean())

        # on-manifold Shapley values over cells
        t1 = time.time()
        xe = np.asarray(x[ex_h, ex_e], np.float64)
        fx = np.stack([labels[ex_h].astype(float), proba1(tree, xe), proba1(forest, xe),
                       knn_predict(nn, xe)])
        om = {}
        for vname, (rh, re_) in (("train_ref", (th[tref], te[tref])), ("val_ref", (vh[vref], ve[vref]))):
            ref = np.asarray(x[rh, re_], np.float64)
            fref = np.stack([labels[rh].astype(float), proba1(tree, ref), proba1(forest, ref),
                             knn_predict(nn, ref)])
            phi, v0 = onmanifold(xe, fx, ref, fref, np.random.default_rng([PROTO.seed, 14, r]))
            shares, ses, used = credit_shares(phi, fx, v0)
            om[vname] = {ln: {"share": shares[i], "se": ses[i], "used": used[i], "v_empty": float(v0[i])}
                         for i, ln in enumerate(OM_LEARNERS)}
        prof["onmanifold"] = om
        rec["seconds"]["onmanifold"] = round(time.time() - t1, 1)
        rec["n_ref"] = {"train_ref": int(len(tref)), "val_ref": int(len(vref))}
        rec["profiles"] = prof
        rec["seconds"]["total"] = round(time.time() - t0, 1)
        st["rounds"].append(rec)
        save(path, st)
        print(f"  {name} round {r + 1}/{rounds}: {rec['seconds']}", flush=True)


# ----------------------------------------------------------------------------- P input

def run_p(rounds: int, jobs: int, out: Path) -> None:
    d = dataset.load(naming.path())
    L = d["metadata"]["n_cells"]
    config = {"input": "P", "dataset": d["metadata"].get("created"), "rounds_planned": rounds,
              "n_shap": N_SHAP, "n_bg": N_BG, "perm_repeats": PERM_REPEATS}
    path = out / "P.json"
    st = load_state(path, config)
    sets = ensembling.split_sets(d, PROTO)
    labels = sets["labels"]
    p = projector(d).reshape(len(labels), L * L)
    n_ham, nf = p.shape
    print(f"P: {n_ham} Hamiltonians, {nf} features", flush=True)
    for r in range(len(st["rounds"]), rounds):
        t0 = time.time()
        train, val, rs = round_split(sets, n_ham, r)
        tree = ensembling.make_classifier(PROTO, random_state=rs).fit(p[train], labels[train])
        forest = ensembling.make_classifier(FOREST, random_state=rs, jobs=jobs).fit(p[train], labels[train])
        rec = {"round": r, "n_train_ham": int(train.sum()), "seconds": {}}
        rec["accuracy"] = {f"{ln}_{sn}_ham": float((c.predict(p[m]) == labels[m]).mean())
                           for ln, c in (("tree", tree), ("forest", forest))
                           for sn, m in (("val", val), ("test", sets["test"]))}
        rng = np.random.default_rng([PROTO.seed, 12, r])
        vi = np.flatnonzero(val)
        xs = p[vi]
        ys = labels[vi]
        shap_idx = rng.choice(len(vi), min(N_SHAP, len(vi)), replace=False)
        background = p[rng.choice(np.flatnonzero(train), N_BG, replace=False)]
        prng = np.random.default_rng([PROTO.seed, 13, r])
        prof = {"impurity": {"tree": normalize(tree.feature_importances_),
                             "forest": normalize(forest.feature_importances_)}}
        t1 = time.time()
        prof["permutation"] = {ln: normalize(permutation_drop(c.predict, xs, ys, prng, PERM_REPEATS, used_features(c)))
                               for ln, c in (("tree", tree), ("forest", forest))}
        rec["seconds"]["permutation"] = round(time.time() - t1, 1)
        t1 = time.time()
        prof["shap_path"] = {ln: normalize(treeshap_mean_abs(c, xs[shap_idx], None))
                             for ln, c in (("tree", tree), ("forest", forest))}
        prof["shap_int"] = {ln: normalize(treeshap_mean_abs(c, xs[shap_idx], background))
                            for ln, c in (("tree", tree), ("forest", forest))}
        rec["seconds"]["shap"] = round(time.time() - t1, 1)
        rec["profiles"] = prof
        rec["seconds"]["total"] = round(time.time() - t0, 1)
        st["rounds"].append(rec)
        save(path, st)
        print(f"  P round {r + 1}/{rounds}: {rec['seconds']}", flush=True)


# ----------------------------------------------------------------------------- scoring

def cos(a, b) -> float:
    """Cosine; NaN if either vector is zero (a method that gave no attribution at all)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def ge(v: float, bound: float) -> bool:
    """v >= bound; NaN (no attribution mass) counts as failing."""
    return bool(np.isfinite(v) and v >= bound)


def mean_profile(st: dict, method: str, learner: str, variant: str | None = None) -> np.ndarray:
    rows = []
    for rec in st["rounds"]:
        v = rec["profiles"][method]
        v = v[variant][learner]["share"] if variant else v[learner]
        rows.append(v)
    return np.nanmean(np.asarray(rows, float), 0)


def cells(site_profile: np.ndarray) -> np.ndarray:
    return site_profile.reshape(-1, 2).sum(1)


def top6(p: np.ndarray) -> float:
    return float(np.sort(p)[-6:].sum() / p.sum())


def summarize(out: Path) -> dict:
    st = {n: json.loads((out / f"{n}.json").read_text()) for n in INPUTS if (out / f"{n}.json").exists()}
    s: dict = {"rounds": {n: len(v["rounds"]) for n, v in st.items()}}
    mx = [(m, ln) for m in METHODS_X for ln in TREE_LEARNERS]

    # M1 covariance
    m1 = {}
    for a, b, sh in (("numpy", "shift7", 14), ("parity0", "parity10", 20)):
        if a in st and b in st:
            for m, ln in mx:
                m1[f"{b}_vs_{a}/{m}/{ln}"] = cos(mean_profile(st[b], m, ln), np.roll(mean_profile(st[a], m, ln), sh))
            for ln in OM_LEARNERS[1:]:
                m1[f"{b}_vs_{a}/onmanifold/{ln}"] = cos(mean_profile(st[b], "onmanifold", ln, "train_ref"),
                                                        np.roll(mean_profile(st[a], "onmanifold", ln, "train_ref"), sh // 2))
    s["M1"] = {"values": m1, "holds": bool(m1) and all(ge(v, 0.9) for v in m1.values())}

    # M2 flat under random rotation
    if "random_rotation" in st:
        m2 = {f"{m}/{ln}": top6(mean_profile(st["random_rotation"], m, ln)) if mean_profile(st["random_rotation"], m, ln).sum() > 0
              else float("nan") for m, ln in mx}
        s["M2"] = {"top6": m2, "holds": all(np.isfinite(v) and v <= 0.15 for v in m2.values()),
                   "falsifier_any_above_0.3": any(v > 0.3 for v in m2.values())}

    # M3 location in the parity gauge
    if "parity0" in st:
        top = {f"{m}/{ln}": int(np.argmax(mean_profile(st["parity0"], m, ln))) for m, ln in mx}
        low = {}
        for ln in OM_LEARNERS[1:]:
            c = mean_profile(st["parity0"], "onmanifold", ln, "train_ref")
            low[ln] = int(np.where(np.argsort(c) == 0)[0][0])  # rank of cell 0 from the bottom (0 = lowest)
        s["M3"] = {"top_site": top, "cell0_rank_from_bottom": low,
                   "holds": all(v == 0 for v in top.values()) and all(v < 5 for v in low.values())}
    if "random_sign" in st:
        s["M3_random_sign_report"] = {f"{m}/{ln}": int(np.argmax(mean_profile(st["random_sign"], m, ln))) for m, ln in mx}

    # M4 learner independence of on-manifold values
    m4 = {}
    holds = True
    for g in ("parity0", "random_sign"):
        if g not in st:
            continue
        cen = {ln: mean_profile(st[g], "onmanifold", ln, "train_ref") - 1 / 50 for ln in OM_LEARNERS}
        pairs = {f"{a}-{b}": cos(cen[a], cen[b]) for i, a in enumerate(OM_LEARNERS[1:]) for b in OM_LEARNERS[2 + i:]}
        vs_exact = {ln: cos(cen[ln], cen["exact"]) for ln in OM_LEARNERS[1:]}
        off = {m: cos(cells(mean_profile(st[g], m, "tree")) - 1 / 50, cells(mean_profile(st[g], m, "forest")) - 1 / 50)
               for m in ("permutation", "shap_int")}
        cen_v = {ln: mean_profile(st[g], "onmanifold", ln, "val_ref") - 1 / 50 for ln in OM_LEARNERS}
        m4[g] = {"pairs": pairs, "vs_exact": vs_exact, "offmanifold_tree_forest": off,
                 "val_ref_report": {"pairs": {f"{a}-{b}": cos(cen_v[a], cen_v[b]) for i, a in enumerate(OM_LEARNERS[1:])
                                              for b in OM_LEARNERS[2 + i:]},
                                    "vs_exact": {ln: cos(cen_v[ln], cen_v["exact"]) for ln in OM_LEARNERS[1:]}}}
        holds &= all(ge(v, 0.8) for v in pairs.values()) and all(ge(v, 0.8) for v in vs_exact.values())
        holds &= all(np.isfinite(v) and v < pairs["tree-forest"] for v in off.values())
    if m4:
        s["M4"] = {"values": m4, "holds": bool(holds)}

    # M5 agreement on P
    if "P" in st:
        L = 50
        frac, rng_prof, no_mass = {}, {}, {}
        for m in METHODS_X:
            for ln in TREE_LEARNERS:
                per_round = [np.asarray(rec["profiles"][m][ln]).reshape(L, L).sum(0) for rec in st["P"]["rounds"]]
                fr = [pr[:2].sum() / pr.sum() if pr.sum() > 0 else np.nan for pr in per_round]
                no_mass[f"{m}/{ln}"] = int(np.sum(np.isnan(fr)))  # rounds with no attribution at all
                frac[f"{m}/{ln}"] = float(np.nanmean(fr)) if not np.all(np.isnan(fr)) else float("nan")
                rng_prof[(m, ln)] = np.mean(per_round, 0)
        pair = {}
        for ln in TREE_LEARNERS:
            for i, a in enumerate(METHODS_X):
                for b in METHODS_X[i + 1:]:
                    pair[f"{ln}:{a}-{b}"] = cos(rng_prof[(a, ln)], rng_prof[(b, ln)])
        s["M5"] = {"fraction_r01": frac, "method_cosines": pair, "rounds_without_mass": no_mass,
                   "holds": all(ge(v, 0.8) for v in frac.values()) and all(ge(v, 0.9) for v in pair.values())
                   and not any(no_mass.values())}

    s["accuracy"] = {n: {k: float(np.mean([rec["accuracy"][k] for rec in v["rounds"]]))
                         for k in v["rounds"][0]["accuracy"]} for n, v in st.items() if v["rounds"]}
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inputs", nargs="+", choices=INPUTS, default=list(INPUTS))
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=1, help="cores for the forest's trees")
    ap.add_argument("--only", choices=("run", "summary"))
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "e12a")
    a = ap.parse_args()
    a.results.mkdir(parents=True, exist_ok=True)
    if a.only != "summary":
        for name in a.inputs:
            if name == "P":
                run_p(a.rounds, a.jobs, a.results)
            else:
                run_x(name, a.rounds, a.jobs, a.results)
    if a.only != "run":
        summarize(a.results)
        print(f"summary written to {a.results / 'summary.json'}")


if __name__ == "__main__":
    main()
