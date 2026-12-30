"""E13a: the QWZ Chern insulator (predictions Q1-Q9 and K3, registered 2026-12-20 in
PREDICTIONS.md before this script was written).

Data: data/qwz_L10_periodic_numpy_g81 and its gauge copies (scripts/derive_gauge.py):
numpy, random_phase, random_rotation (Haar U(d)), plane_wave at sites 0 and 46, and
plane_wave at site 0 followed by random_phase. Label C in {-1, 0, 1}. Split: the
registered QWZ protocol (ensembling.PAPER["qwz"]: whole symmetry orbits, relgap test set
of 1005 / 6561 of the grid, training 10% of the pool, rounds seeded [0, r] as E0).

Inputs:
  X    per eigenvector, (Re psi, Im psi), 400 features (feature f: state f % 200)
  I    per eigenvector, (cos kx, cos ky, <sigma_z>, <O_x>), gauge invariant off the
       merged points (see merged()) (computed from the numpy dataset; checked against plane_wave)
  I_H  per Hamiltonian, I of the 200 eigenvectors in (descending) energy order
  P    per Hamiltonian, the blocks P(0, delta) of the ground-state projector (rows of
       site 0, all 200 columns), (Re, Im), 800 features (P is translation invariant;
       checked)

Parts (run in parallel; each writes results/e13/<part>.json, resumable per round):
  reference   ceilings per set (validation per round, test), exact rules (two-eigenvector
              rule on I, Fukui-Hatsugai on P(k)), checks; no training
  x:<gauge>   X in one gauge: tree, forest, 1-NN (20 000-eigenvector subsample);
              accuracies, hard and soft votes; impurity, permutation, TreeSHAP profiles
  inv         I (tree, forest, 1-NN), I_H and P (tree, forest, 1-NN); P attributions
  marker      K3: local Chern marker on open 20 x 20 lattices, every 4th grid point
  summary     scores Q1-Q9, K3 (results/e13/summary.json)

    uv run experiments/e13_chern.py --part reference
    uv run experiments/e13_chern.py --part x:plane_wave0
    uv run experiments/e13_chern.py --part summary
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("TQDM_DISABLE", "1")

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

from sshgauge import dataset, ensembling, gauges, models, naming  # noqa: E402
from e12a_attribution import load_state, normalize, permutation_drop, save, used_features  # noqa: E402

PROTO = ensembling.PAPER["qwz"]
FOREST = replace(PROTO, classifier="forest")
L = 10
N = 2 * L * L
CLASSES = np.array([-1, 0, 1])
BASE = naming.base_name("qwz")
GAUGES = {"numpy": BASE, "random_phase": BASE + "__random_phase_seed0",
          "random_rotation": BASE + "__random_rotation_seed0",
          "plane_wave0": BASE + "__plane_wave_site0", "plane_wave46": BASE + "__plane_wave_site46",
          "plane_wave0_phase": BASE + "__plane_wave_site0__random_phase_seed0"}
PARTS = ("reference", "inv", "marker", "summary") + tuple(f"x:{g}" for g in GAUGES)
N_PERM, N_SHAP, N_NN, PERM_REPEATS = 5000, 2000, 20000, 3
SHIFT = (3, 2)  # plane_wave46: anchor moved from site (0, 0) to (3, 2)
NEAR = np.array([0, 1, L - 1, L, L * (L - 1)])  # site / displacement indices (0,0), (+-1,0), (0,+-1)
CACHE = ROOT / "data" / "e13_cache"


# ----------------------------------------------------------------------------- data

def load(gauge: str = "numpy") -> dict:
    return dataset.load(naming.DATA_DIR / GAUGES[gauge])


GENERIC_BLOCKS = {1: 8, 2: 32, 4: 32}  # mirror orbits of the 10 x 10 k grid, per band 4 / 16 / 16


def merged(d: dict) -> np.ndarray:
    """Hamiltonians where a degenerate subspace merges different mirror orbits.

    Stated by rule: the block-size histogram of the eigenvalues (gauges' tolerance 1e-8)
    differs from GENERIC_BLOCKS. This covers the registered doubling lines m = 0, t = 0,
    t = +-1, the flat-row lines |m| = |t| and isolated accidental coincidences of |d|
    between orbits (found at implementation, paper Sec. VII, recorded in PREDICTIONS.md
    before any learner was run). There one eigenvector can carry more than one line and
    the invariants I are block averages.
    """
    w = np.asarray(d["eigenvalues"])
    out = np.zeros(len(w), bool)
    for h in range(len(w)):
        sizes = np.diff([b.start for b in gauges.degenerate_blocks(w[h], 1e-8)] + [w.shape[1]])
        u, c = np.unique(sizes, return_counts=True)
        out[h] = dict(zip(u.tolist(), c.tolist())) != GENERIC_BLOCKS
    return out


def x_features(v: np.ndarray) -> np.ndarray:
    return np.concatenate([v.real, v.imag], -1).astype(np.float32)


def invariants(v: np.ndarray) -> np.ndarray:
    """(cos kx, cos ky, <sigma_z>, <O_x>) of rows v (..., 200); O_x as in t7_qwz_checks (e)."""
    px, py = gauges.translation_permutations(L)
    cx = np.real(np.sum(v.conj() * v[..., px], -1))
    cy = np.real(np.sum(v.conj() * v[..., py], -1))
    a, b = v[..., 0::2], v[..., 1::2]
    vx = v[..., px]
    sz = np.sum(np.abs(a) ** 2 - np.abs(b) ** 2, -1)
    ox = 2 * np.real(-0.5j * np.sum(a.conj() * vx[..., 1::2] + b.conj() * vx[..., 0::2], -1))
    return np.stack([cx, cy, sz, ox], -1)


def projector_blocks(v: np.ndarray) -> np.ndarray:
    """P(0, delta) for all delta: rows of site 0 of P = sum over the lower 100 rows (n_ham, 2, 200)."""
    occ = v[:, N // 2:]
    return np.einsum("hni,hnj->hij", occ[:, :, :2], occ.conj())


def cached_inputs(d: dict) -> tuple[np.ndarray, np.ndarray]:
    """I (n_ham, 200, 4) and P blocks (n_ham, 2, 200), from the numpy dataset (cached in data/)."""
    CACHE.mkdir(exist_ok=True)
    fi, fp = CACHE / "invariants.npy", CACHE / "projector_blocks.npy"
    if not (fi.exists() and fp.exists()):
        vecs = d["eigenvectors"]
        inv = np.empty((len(vecs), N, 4))
        blk = np.empty((len(vecs), 2, N), complex)
        for s in range(0, len(vecs), 200):
            v = np.asarray(vecs[s:s + 200])
            inv[s:s + 200] = invariants(v)
            blk[s:s + 200] = projector_blocks(v)
        np.save(fi, inv)
        np.save(fp, blk)
    return np.load(fi), np.load(fp)


def p_features(blk: np.ndarray) -> np.ndarray:
    return np.concatenate([blk.real.reshape(len(blk), -1), blk.imag.reshape(len(blk), -1)], 1).astype(np.float32)


def p_displacement(f: np.ndarray) -> np.ndarray:
    """Displacement (site index dx + L dy) of each P feature."""
    return (np.asarray(f) % (2 * N)) % N // 2


def x_site(f: np.ndarray) -> np.ndarray:
    return (np.asarray(f) % N) // 2


def profile(values: np.ndarray, where: np.ndarray, n: int = L * L) -> list:
    out = np.zeros(n)
    np.add.at(out, where, np.clip(np.asarray(values, float), 0, None))
    return normalize(out)


def round_split(sets: dict, n_ham: int, r: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Round r: training orbits, validation mask, classifier random_state (as E0 / E12a)."""
    pool = np.flatnonzero(sets["pool"])
    n_train = int(round(PROTO.train_fraction * len(pool)))
    rng = np.random.default_rng([PROTO.seed, r])
    train = np.zeros(n_ham, bool)
    train[ensembling.group_split(sets["groups"], pool, [n_train], rng)[0]] = True
    return train, sets["pool"] & ~train, int(rng.integers(2**31))


# ----------------------------------------------------------------------------- votes and scores

def votes(pred: np.ndarray, proba_sum: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Hard majority vote per Hamiltonian (ties: the first class, -1) and the soft vote."""
    counts = np.stack([(pred == c).sum(1) for c in CLASSES], 1)
    hard = CLASSES[np.argmax(counts, 1)]
    soft = None if proba_sum is None else CLASSES[np.argmax(proba_sum, 1)]
    return hard, soft


def scores(pred: np.ndarray, labels: np.ndarray, masks: dict, proba_sum: np.ndarray | None = None) -> dict:
    """Per-eigenvector, hard-vote and soft-vote accuracies for each named mask of Hamiltonians."""
    hard, soft = votes(pred, proba_sum)
    out = {}
    for name, m in masks.items():
        if not m.any():
            continue
        out[f"{name}_eig"] = float((pred[m] == labels[m][:, None]).mean())
        out[f"{name}_hard"] = float((hard[m] == labels[m]).mean())
        if soft is not None:
            out[f"{name}_soft"] = float((soft[m] == labels[m]).mean())
    return out


def set_masks(val: np.ndarray, test: np.ndarray, dbl: np.ndarray) -> dict:
    return {"val": val, "test": test, "val_off": val & ~dbl, "test_off": test & ~dbl}


def shap_multiclass(clf, xs: np.ndarray) -> np.ndarray:
    """TreeSHAP path-dependent: mean over inputs of sum over classes of |phi| (per feature)."""
    v = np.asarray(shap.TreeExplainer(clf).shap_values(xs, check_additivity=False))
    if v.ndim == 3 and v.shape[0] == len(clf.classes_) and v.shape[1] == len(xs):
        v = np.moveaxis(v, 0, -1)
    return np.abs(v).sum(-1).mean(0) if v.ndim == 3 else np.abs(v).mean(0)


def shap_per_input(clf, xs: np.ndarray) -> np.ndarray:
    v = np.asarray(shap.TreeExplainer(clf).shap_values(xs, check_additivity=False))
    if v.ndim == 3 and v.shape[0] == len(clf.classes_) and v.shape[1] == len(xs):
        v = np.moveaxis(v, 0, -1)
    return np.abs(v).sum(-1) if v.ndim == 3 else np.abs(v)


# ----------------------------------------------------------------------------- reference

def line_posteriors(params: np.ndarray, region: np.ndarray, grid_index_of, n_t: int = 4001) -> np.ndarray:
    """Posterior class frequencies along each eigenvector line, per distinct cos ky.

    params (n, 2) points (m, t); region (81, 81) bool: grid points of the set (gapped).
    The line of an eigenvector at wave number qy is m' + t' cos ky = m + t cos ky; the
    prior is uniform in t' on [-2, 2] restricted to |m'| <= 3 and to points whose
    nearest grid point lies in the region; labels from Eq. (qwz-chern).
    Returns (n, L, 3) indexed by qy.
    """
    if len(params) > 500:
        return np.concatenate([line_posteriors(params[s:s + 500], region, grid_index_of, n_t)
                               for s in range(0, len(params), 500)])
    tp = np.linspace(-2, 2, n_t)
    out = np.zeros((len(params), L, 3))
    for qy in range(L // 2 + 1):
        c = np.cos(2 * np.pi * qy / L)
        mp = params[:, :1] + (params[:, 1:] - tp[None, :]) * c
        tpb = np.broadcast_to(tp, mp.shape)
        i, j = grid_index_of(mp, tpb)
        ok = (np.abs(mp) <= 3 + 1e-12) & (i >= 0) & (i < 81)
        ok &= region[np.clip(i, 0, 80), np.clip(j, 0, 80)]
        lab = models.chern(mp, tpb)
        ok &= np.isfinite(lab)
        cnt = np.stack([(ok & (lab == k)).sum(1) for k in CLASSES], 1).astype(float)
        post = cnt / np.maximum(cnt.sum(1, keepdims=True), 1)
        out[:, qy] = post
        out[:, (L - qy) % L] = post
    return out


def ceilings(params: np.ndarray, labels: np.ndarray, members: np.ndarray, region: np.ndarray,
             grid_index_of, eval_masks: dict) -> dict:
    """Per-eigenvector, hard-vote and soft-vote ceilings for the Hamiltonians `members`.

    Each eigenvector's Bayes prediction is the argmax of its line posterior; the 8 TRIM
    eigenvectors (both components in {0, pi}) carry nothing and get the set's prior.
    Vote ties are credited if the true class is among the tied (optimistic: an upper bound).
    """
    idx = np.flatnonzero(members)
    post = line_posteriors(params[idx], region, grid_index_of)  # (n, L, 3) by qy
    prior = np.array([np.mean(labels[idx] == k) for k in CLASSES])
    trim = np.isin(np.arange(L), (0, L // 2))
    n_k = np.full((L, L), 2.0)  # (qx, qy): two bands each
    correct = np.zeros(len(idx))
    hard_votes = np.zeros((len(idx), 3))
    soft = np.zeros((len(idx), 3))
    for qx in range(L):
        for qy in range(L):
            p = np.broadcast_to(prior, (len(idx), 3)) if (trim[qx] and trim[qy]) else post[:, qy]
            best = np.argmax(p, 1)
            correct += n_k[qx, qy] * (CLASSES[best] == labels[idx])
            hard_votes[np.arange(len(idx)), best] += n_k[qx, qy]
            soft += n_k[qx, qy] * p
    true = np.searchsorted(CLASSES, labels[idx])

    def credited(sc):
        top = sc >= sc.max(1, keepdims=True) - 1e-9
        return top[np.arange(len(idx)), true]

    out = {}
    eig, hard_ok, soft_ok = correct / N, credited(hard_votes), credited(soft)
    for name, m in eval_masks.items():
        sel = m[idx]
        if sel.any():
            out[name] = {"eig": float(eig[sel].mean()), "hard": float(hard_ok[sel].mean()),
                         "soft": float(soft_ok[sel].mean()), "n": int(sel.sum())}
    return out


def two_eigenvector_rule(inv: np.ndarray) -> np.ndarray:
    """(m, t) from I by least squares over the lines m + t cos ky = M - cos kx, M = sz sin^2 kx / ox."""
    cx, cy, sz, ox = np.moveaxis(inv, -1, 0)
    s2 = 1 - cx ** 2
    ok = (s2 > 1e-6) & (np.abs(ox) > 1e-12)
    M = np.where(ok, sz * s2 / np.where(ok, ox, 1), 0)
    out = np.empty((len(inv), 2))
    for h in range(len(inv)):
        o = ok[h]
        a = np.stack([np.ones(o.sum()), cy[h, o]], 1)
        out[h] = np.linalg.lstsq(a, M[h, o] - cx[h, o], rcond=None)[0]
    return out


def fukui_from_blocks(blk: np.ndarray) -> np.ndarray:
    """Lattice Chern number from P(k) = sum_delta e^{i k.delta} P(0, delta) (gauge-invariant links)."""
    b = blk.reshape(len(blk), 2, L, L, 2).transpose(0, 2, 3, 1, 4)  # (h, dy, dx, o, o')
    pk = np.fft.ifft2(b, axes=(1, 2)) * L * L  # [h, qy, qx]: sum e^{+i k.delta}
    px_ = np.roll(pk, -1, axis=2)
    pxy = np.roll(px_, -1, axis=1)
    py_ = np.roll(pk, -1, axis=1)
    prod = pk @ px_ @ pxy @ py_
    f = np.angle(np.trace(prod, axis1=-2, axis2=-1))
    return np.rint(f.sum(axis=(1, 2)) / (2 * np.pi)) + 0.0


def run_reference(out: Path, rounds: int) -> None:
    d = load()
    prm = np.asarray(d["params"])
    gi = np.asarray(d["grid_index"])
    sets = ensembling.split_sets(d, PROTO)
    labels = sets["labels"]
    dbl = merged(d)
    gapped = ~sets["gapless"]
    inv, blk = cached_inputs(d)
    rec = {"n_gapped": int(gapped.sum()), "n_test": int(sets["test"].sum()), "n_pool": int(sets["pool"].sum()),
           "n_merged_gapped": int((dbl & gapped).sum()), "test_relgap_max": sets["test_gap_max"],
           "pool_relgap_min": sets["pool_gap_min"]}
    rec["class_fractions"] = {s: [float(np.mean(labels[m] == k)) for k in CLASSES]
                              for s, m in (("test", sets["test"]), ("pool", sets["pool"]))}

    # checks: I gauge invariant off the merged points; P translation invariant
    pw = load("plane_wave0")
    rng = np.random.default_rng(0)
    off = np.flatnonzero(gapped & ~dbl)
    chk = rng.choice(off, 200, replace=False)
    inv_pw = invariants(np.asarray(pw["eigenvectors"][np.sort(chk)]))
    rec["check_I_gauge_invariance_max"] = float(np.abs(inv_pw - inv[np.sort(chk)]).max())
    px, py = gauges.translation_permutations(L)
    err = 0.0
    for h in rng.choice(off, 5, replace=False):
        v = np.asarray(d["eigenvectors"][h])[N // 2:]
        p_full = v.T @ v.conj()
        s = 2 * (SHIFT[0] + L * SHIFT[1])
        cols = np.arange(N)
        for _ in range(SHIFT[0]):
            cols = cols[px]
        for _ in range(SHIFT[1]):
            cols = cols[py]
        err = max(err, float(np.abs(p_full[s:s + 2][:, cols] - blk[h]).max()))
    rec["check_P_translation_max"] = err

    # exact rules
    mt = two_eigenvector_rule(inv)
    c2 = models.chern(mt[:, 0], mt[:, 1])
    cf = fukui_from_blocks(blk)
    for name, c in (("two_eigenvector", c2), ("fukui_P", cf)):
        rec[f"rule_{name}"] = {s: float(np.mean(c[m] == labels[m])) for s, m in
                               (("val_pool", sets["pool"]), ("test", sets["test"]),
                                ("pool_off", sets["pool"] & ~dbl), ("test_off", sets["test"] & ~dbl))}
    rec["rule_two_eigenvector"]["max_param_error_off"] = float(np.abs(mt[off] - prm[off]).max())

    # ceilings
    grid_m = np.linspace(-3, 3, 81)
    grid_t = np.linspace(-2, 2, 81)

    def grid_index_of(m, t):
        return (np.rint((m - grid_m[0]) / (grid_m[1] - grid_m[0])).astype(int),
                np.rint((t - grid_t[0]) / (grid_t[1] - grid_t[0])).astype(int))

    def region_of(mask):
        reg = np.zeros((81, 81), bool)
        reg[gi[mask, 0], gi[mask, 1]] = True
        return reg

    masks_test = {"test": sets["test"], "test_off": sets["test"] & ~dbl}
    rec["ceiling_test"] = ceilings(prm, labels, sets["test"], region_of(sets["test"]), grid_index_of, masks_test)
    rec["ceiling_val"] = []
    for r in range(rounds):
        _, val, _ = round_split(sets, len(prm), r)
        rec["ceiling_val"].append(ceilings(prm, labels, val, region_of(val), grid_index_of,
                                           {"val": val, "val_off": val & ~dbl}))
    allg = gapped.copy()
    rec["ceiling_whole_grid"] = ceilings(prm, labels, allg, region_of(allg), grid_index_of, {"all": allg})
    (out / "reference.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != "ceiling_val"}, indent=1))


# ----------------------------------------------------------------------------- X per gauge

def run_x(gauge: str, rounds: int, jobs: int, out: Path) -> None:
    d = load(gauge)
    vecs = d["eigenvectors"]
    prm = np.asarray(d["params"])
    config = {"input": f"x:{gauge}", "dataset": d["metadata"].get("created"), "gauges": d["metadata"].get("gauges"),
              "rounds_planned": rounds, "n_perm": N_PERM, "n_shap": N_SHAP, "n_nn": N_NN,
              "perm_repeats": PERM_REPEATS}
    path = out / f"x_{gauge}.json"
    st = load_state(path, config)
    sets = ensembling.split_sets(d, PROTO)
    labels = sets["labels"]
    n_ham = len(labels)
    dbl = merged(d)
    sites = x_site(np.arange(2 * N))
    for r in range(len(st["rounds"]), rounds):
        t0 = time.time()
        train, val, rs = round_split(sets, n_ham, r)
        xtr = x_features(np.asarray(vecs[train])).reshape(-1, 2 * N)
        ytr = np.repeat(labels[train], N)
        tree = ensembling.make_classifier(PROTO, random_state=rs).fit(xtr, ytr)
        forest = ensembling.make_classifier(FOREST, random_state=rs, jobs=jobs).fit(xtr, ytr)
        rec = {"round": r, "n_train_ham": int(train.sum()), "seconds": {"fit": round(time.time() - t0, 1)}}

        evalh = np.flatnonzero(val | sets["test"])
        p_tree = np.zeros((n_ham, N), np.int8)
        p_forest = np.zeros((n_ham, N), np.int8)
        prob = np.zeros((n_ham, 3))
        for s in range(0, len(evalh), 100):
            h = evalh[s:s + 100]
            xc = x_features(np.asarray(vecs[h])).reshape(-1, 2 * N)
            p_tree[h] = tree.predict(xc).reshape(-1, N)
            pf = forest.predict_proba(xc)
            p_forest[h] = forest.classes_[np.argmax(pf, 1)].reshape(-1, N)
            prob[h] = pf.reshape(len(h), N, -1).sum(1)
        masks = set_masks(val, sets["test"], dbl)
        rec["accuracy"] = {"tree": scores(p_tree, labels, masks), "forest": scores(p_forest, labels, masks, prob)}
        rec["seconds"]["predict"] = round(time.time() - t0, 1)

        # samples of validation eigenvectors (the same (Hamiltonian, eigenvector) pairs in every gauge)
        rng = np.random.default_rng([PROTO.seed, 12, r])
        vh = np.repeat(np.flatnonzero(val), N)
        ve = np.tile(np.arange(N), int(val.sum()))
        pick = rng.choice(len(vh), N_NN, replace=False)
        order = np.argsort(vh[pick], kind="stable")
        ph, pe = vh[pick][order], ve[pick][order]
        xs = np.empty((N_NN, 2 * N), np.float32)
        for hh in np.unique(ph):
            sel = ph == hh
            xs[sel] = x_features(np.asarray(vecs[hh])[pe[sel]])
        ys = labels[ph]
        perm_order = rng.permutation(N_NN)  # attribution subsamples: random order, first N_PERM / N_SHAP
        xs, ys, ph = xs[perm_order], ys[perm_order], ph[perm_order]
        nn = KNeighborsClassifier(n_neighbors=1, algorithm="brute").fit(xtr, ytr)
        pn = np.concatenate([nn.predict(xs[s:s + 500]) for s in range(0, N_NN, 500)])
        rec["accuracy"]["1nn_subsample"] = {"val_eig": float((pn == ys).mean()),
                                           "val_off_eig": float((pn == ys)[~dbl[ph]].mean())}
        rec["seconds"]["1nn"] = round(time.time() - t0, 1)

        prof = {"impurity": {ln: profile(c.feature_importances_, sites) for ln, c in (("tree", tree), ("forest", forest))}}
        prng = np.random.default_rng([PROTO.seed, 13, r])
        prof["permutation"] = {ln: profile(permutation_drop(c.predict, xs[:N_PERM], ys[:N_PERM], prng, PERM_REPEATS,
                                                            used_features(c)), sites)
                               for ln, c in (("tree", tree), ("forest", forest))}
        rec["seconds"]["permutation"] = round(time.time() - t0, 1)
        prof["shap_path"] = {ln: profile(shap_multiclass(c, xs[:N_SHAP]), sites)
                             for ln, c in (("tree", tree), ("forest", forest))}
        rec["seconds"]["shap"] = round(time.time() - t0, 1)
        rec["profiles"] = prof
        rec["tree_leaves"] = int(tree.get_n_leaves())
        st["rounds"].append(rec)
        save(path, st)
        print(f"  x:{gauge} round {r + 1}/{rounds}: {rec['seconds']}", flush=True)


# ----------------------------------------------------------------------------- invariant and per-Hamiltonian inputs

def run_inv(rounds: int, jobs: int, out: Path) -> None:
    d = load()
    prm = np.asarray(d["params"])
    config = {"input": "inv", "dataset": d["metadata"].get("created"), "rounds_planned": rounds,
              "n_perm": N_PERM, "n_shap": N_SHAP, "perm_repeats": PERM_REPEATS}
    path = out / "inv.json"
    st = load_state(path, config)
    sets = ensembling.split_sets(d, PROTO)
    labels = sets["labels"]
    n_ham = len(labels)
    dbl = merged(d)
    inv, blk = cached_inputs(d)
    inv32 = inv.astype(np.float32)
    ih = inv32.reshape(n_ham, -1)
    pf = p_features(blk)
    relgap = models.relative_gap("qwz", prm[:, 0], prm[:, 1])
    disp = p_displacement(np.arange(pf.shape[1]))
    for r in range(len(st["rounds"]), rounds):
        t0 = time.time()
        train, val, rs = round_split(sets, n_ham, r)
        masks = set_masks(val, sets["test"], dbl)
        rec = {"round": r, "n_train_ham": int(train.sum()), "seconds": {}, "accuracy": {}}

        # I per eigenvector
        xtr, ytr = inv32[train].reshape(-1, 4), np.repeat(labels[train], N)
        learners = {"tree": ensembling.make_classifier(PROTO, random_state=rs).fit(xtr, ytr),
                    "forest": ensembling.make_classifier(FOREST, random_state=rs, jobs=jobs).fit(xtr, ytr),
                    "1nn": KNeighborsClassifier(n_neighbors=1, algorithm="kd_tree").fit(xtr, ytr)}
        evalh = np.flatnonzero(val | sets["test"])
        xe = inv32[evalh].reshape(-1, 4)
        accI = {}
        for ln, c in learners.items():
            pred = np.zeros((n_ham, N), np.int8)
            prob = None
            if ln == "forest":
                pp = c.predict_proba(xe)
                pred[evalh] = c.classes_[np.argmax(pp, 1)].reshape(-1, N)
                prob = np.zeros((n_ham, 3))
                prob[evalh] = pp.reshape(len(evalh), N, -1).sum(1)
            else:
                pred[evalh] = c.predict(xe).reshape(-1, N)
            accI[ln] = scores(pred, labels, masks, prob)
        rec["accuracy"]["I"] = accI
        rec["seconds"]["I"] = round(time.time() - t0, 1)

        # per-Hamiltonian inputs
        for name, feats in (("I_H", ih), ("P", pf)):
            lrn = {"tree": ensembling.make_classifier(PROTO, random_state=rs).fit(feats[train], labels[train]),
                   "forest": ensembling.make_classifier(FOREST, random_state=rs, jobs=jobs).fit(feats[train], labels[train]),
                   "1nn": KNeighborsClassifier(n_neighbors=1, algorithm="brute").fit(feats[train], labels[train])}
            rec["accuracy"][name] = {ln: {mn: float((c.predict(feats[m]) == labels[m]).mean()) for mn, m in masks.items()}
                                     for ln, c in lrn.items()}
            if name == "P":
                vi = np.flatnonzero(val)
                prng = np.random.default_rng([PROTO.seed, 13, r])
                rng = np.random.default_rng([PROTO.seed, 12, r])
                sh = rng.choice(len(vi), min(N_SHAP, len(vi)), replace=False)
                prof = {"impurity": {ln: profile(lrn[ln].feature_importances_, disp) for ln in ("tree", "forest")},
                        "permutation": {ln: profile(permutation_drop(lrn[ln].predict, feats[vi], labels[vi], prng,
                                                                     PERM_REPEATS, used_features(lrn[ln])), disp)
                                        for ln in ("tree", "forest")}}
                prof["shap_path"], terc = {}, {}
                cut = np.quantile(relgap[vi[sh]], [1 / 3, 2 / 3])
                tbin = np.digitize(relgap[vi[sh]], cut)
                for ln in ("tree", "forest"):
                    phi = shap_per_input(lrn[ln], feats[vi[sh]])
                    prof["shap_path"][ln] = profile(phi.mean(0), disp)
                    terc[ln] = [float(np.asarray(profile(phi[tbin == b].mean(0), disp))[NEAR].sum()) for b in range(3)]
                rec["P_profiles"] = prof
                rec["P_shap_near_mass_by_relgap_tercile"] = terc
                rec["P_relgap_tercile_cuts"] = cut.tolist()
            rec["seconds"][name] = round(time.time() - t0, 1)
        st["rounds"].append(rec)
        save(path, st)
        print(f"  inv round {r + 1}/{rounds}: {rec['seconds']}", flush=True)


# ----------------------------------------------------------------------------- K3 marker

def run_marker(out: Path) -> None:
    Lo = 20
    grid_m, grid_t = np.linspace(-3, 3, 81), np.linspace(-2, 2, 81)
    pts = [(i, j) for i in range(0, 81, 4) for j in range(0, 81, 4)]
    idx = np.arange(2 * Lo * Lo)
    xs = ((idx // 2) % Lo).astype(float)
    ys = (idx // (2 * Lo)).astype(float)
    central = np.flatnonzero((xs >= 7) & (xs <= 12) & (ys >= 7) & (ys <= 12))
    rows = []
    t0 = time.time()
    for i, j in pts:
        m, t = grid_m[i], grid_t[j]
        c = float(models.chern(m, t))
        if not np.isfinite(c):
            continue
        e, v = np.linalg.eigh(models.qwz_hamiltonian(m, t, Lo, "open"))
        occ = v[:, e < 0]
        p = occ @ occ.conj().T
        q = np.eye(len(p)) - p
        b = (p * xs[None, :]) @ q
        cm = 4 * np.pi * np.imag(np.einsum("ij,j,ji->i", b, ys, p))
        site = cm.reshape(-1, 2).sum(1)
        mean = float(site[central[::2] // 2].mean())
        rows.append({"m": float(m), "t": float(t), "C": c, "marker": mean,
                     "relgap": float(models.relative_gap("qwz", m, t))})
    (out / "marker.json").write_text(json.dumps({"points": rows, "seconds": round(time.time() - t0, 1)}))
    print(f"marker: {len(rows)} points, {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------- scoring

def cos(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def top6(p) -> float:
    return float(np.sort(np.asarray(p))[-6:].sum())


def mean_prof(st: dict, method: str, learner: str, key: str = "profiles") -> np.ndarray:
    return np.mean([rd[key][method][learner] for rd in st["rounds"]], 0)


def mean_acc(st: dict, *keys) -> float:
    vals = []
    for rd in st["rounds"]:
        v = rd["accuracy"]
        for k in keys:
            v = v[k]
        vals.append(v)
    return float(np.mean(vals))


def summarize(out: Path) -> dict:
    ref = json.loads((out / "reference.json").read_text())
    ceil_val = {k: float(np.mean([c["val_off"][k] for c in ref["ceiling_val"]])) for k in ("eig", "hard", "soft")}
    ceil_test = ref["ceiling_test"]["test_off"]
    xs = {g: json.loads((out / f"x_{g}.json").read_text()) for g in GAUGES if (out / f"x_{g}.json").exists()}
    inv = json.loads((out / "inv.json").read_text()) if (out / "inv.json").exists() else None
    s = {"ceilings": {"val_off": ceil_val, "test_off": ceil_test}, "rules": {k: ref[k] for k in ref if k.startswith("rule_")},
         "checks": {k: ref[k] for k in ref if k.startswith("check_")}}

    # Q1
    q1, worst = {}, 0.0
    entries = [(f"X/{g}/{ln}", st, (ln,)) for g, st in xs.items() for ln in ("tree", "forest")]
    if inv:
        entries += [(f"I/{ln}", inv, ("I", ln)) for ln in ("tree", "forest", "1nn")]
    for name, st, keys in entries:
        row = {}
        for sname, ceil in (("val_off", ceil_val), ("test_off", ceil_test)):
            for kind in ("eig", "hard"):
                a = mean_acc(st, *keys, f"{sname}_{kind}")
                row[f"{sname}_{kind}"] = round(a, 4)
                row[f"{sname}_{kind}_excess"] = round(a - ceil[kind], 4)
                worst = max(worst, a - ceil[kind])
        q1[name] = row
    s["Q1"] = {"rows": q1, "max_excess": round(worst, 4), "holds": worst <= 0.02, "falsified": worst > 0.05}

    # Q2
    q2 = {}
    if inv:
        q2["I/forest"] = mean_acc(inv, "I", "forest", "val_off_soft") - mean_acc(inv, "I", "forest", "val_off_hard")
    if "plane_wave0" in xs:
        q2["X/plane_wave0/forest"] = mean_acc(xs["plane_wave0"], "forest", "val_soft") - mean_acc(xs["plane_wave0"], "forest", "val_hard")
    s["Q2"] = {"soft_minus_hard": q2, "holds": bool(q2) and all(v >= 0.05 for v in q2.values())}

    # Q3, Q4, Q9
    if inv:
        q3 = {f"{name}/{ln}": mean_acc(inv, name, ln, "val_off") for name in ("I_H", "P") for ln in ("tree", "forest", "1nn")}
        ok = all(q3[f"{n}/{ln}"] >= (0.93 if ln == "tree" else 0.97) for n in ("I_H", "P") for ln in ("tree", "forest", "1nn"))
        ti = mean_acc(inv, "I", "tree", "val_off_eig")
        contrast = ceil_val["eig"] - 0.05 <= ti <= ceil_val["eig"] + 0.02
        s["Q3"] = {"val_off": q3, "tree_I_eig": ti, "ceiling_eig": ceil_val["eig"], "contrast_holds": contrast,
                   "holds": ok and contrast}
        tp = mean_acc(inv, "P", "tree", "test")
        s["Q4"] = {"tree_P_test": tp, "forest_P_test": mean_acc(inv, "P", "forest", "test"),
                   "rule_fukui_test": ref["rule_fukui_P"]["test"], "holds": tp <= 0.95 and ref["rule_fukui_P"]["test"] == 1.0}
        q9 = {f"{m}/{ln}": float(mean_prof(inv, m, ln, "P_profiles")[NEAR].sum())
              for m in ("impurity", "shap_path") for ln in ("tree", "forest")}
        s["Q9"] = {"near_mass": q9, "holds": all(v >= 0.5 for v in q9.values()),
                   "shap_near_mass_by_relgap_tercile": {ln: np.mean([rd["P_shap_near_mass_by_relgap_tercile"][ln]
                                                                    for rd in inv["rounds"]], 0).tolist()
                                                        for ln in ("tree", "forest")},
                   "permutation_reported": {ln: float(mean_prof(inv, "permutation", ln, "P_profiles")[NEAR].sum())
                                            for ln in ("tree", "forest")}}

    # Q5, Q6
    if "plane_wave0" in xs and "plane_wave46" in xs:
        q5 = {}
        for m in ("impurity", "shap_path"):
            for ln in ("tree", "forest"):
                a = mean_prof(xs["plane_wave0"], m, ln).reshape(L, L)
                b = mean_prof(xs["plane_wave46"], m, ln).reshape(L, L)
                q5[f"{m}/{ln}"] = cos(b.ravel(), np.roll(a, (SHIFT[1], SHIFT[0]), axis=(0, 1)).ravel())
        s["Q5"] = {"cosine": q5, "holds": all(v >= 0.9 for v in q5.values())}
    if "plane_wave0" in xs:
        q6 = {}
        for m in ("impurity", "shap_path"):
            for ln in ("tree", "forest"):
                p = mean_prof(xs["plane_wave0"], m, ln)
                q6[f"{m}/{ln}"] = {"top_site": int(np.argmax(p)), "near_share": float(p[NEAR].sum())}
        s["Q6"] = {"rows": q6, "holds": all(v["top_site"] == 0 and v["near_share"] >= 0.25 for v in q6.values())}

    # Q7, Q8
    tops = {g: {f"{m}/{ln}": top6(mean_prof(st, m, ln)) for m in ("impurity", "shap_path", "permutation")
                for ln in ("tree", "forest")} for g, st in xs.items()}
    s["top6"] = tops
    if all(g in xs for g in ("random_rotation", "plane_wave0_phase", "plane_wave0")):
        ref_acc = mean_acc(xs["plane_wave0"], "forest", "val_eig")
        q7 = {g: {"top6_impurity": tops[g]["impurity/forest"], "top6_shap": tops[g]["shap_path/forest"],
                  "acc_gap": ref_acc - mean_acc(xs[g], "forest", "val_eig")} for g in ("random_rotation", "plane_wave0_phase")}
        s["Q7"] = {"rows": q7, "holds": all(v["top6_impurity"] <= 0.15 and v["top6_shap"] <= 0.15 and v["acc_gap"] <= 0.05
                                            for v in q7.values())}
    if all(g in xs for g in ("numpy", "random_phase")):
        sparse = tops["numpy"]["impurity/forest"] >= 0.2
        c8 = cos(mean_prof(xs["numpy"], "impurity", "forest"), mean_prof(xs["random_phase"], "impurity", "forest"))
        s["Q8"] = {"numpy_top6_forest": tops["numpy"]["impurity/forest"], "void": not sparse, "cosine": c8,
                   "holds": (c8 >= 0.7 and s.get("Q7", {}).get("holds", False)) if sparse else None}

    # K3
    if (out / "marker.json").exists():
        pts = json.loads((out / "marker.json").read_text())["points"]
        ok = [round(p["marker"]) == p["C"] for p in pts if p["relgap"] >= 0.1]
        bins = [0, 0.02, 0.05, 0.1, 0.2, 1.0]
        by = {f"[{lo}, {hi})": float(np.mean([round(p["marker"]) == p["C"] for p in pts if lo <= p["relgap"] < hi]))
              for lo, hi in zip(bins[:-1], bins[1:]) if any(lo <= p["relgap"] < hi for p in pts)}
        s["K3"] = {"agreement": float(np.mean(ok)), "n": len(ok), "holds": float(np.mean(ok)) >= 0.98, "by_relgap": by}

    s["accuracies"] = {f"x:{g}": {ln: {k: mean_acc(st, ln, k) for k in st["rounds"][0]["accuracy"][ln]}
                                  for ln in ("tree", "forest")} for g, st in xs.items()}
    if inv:
        s["accuracies"]["inv"] = {name: {ln: {k: mean_acc(inv, name, ln, k) for k in inv["rounds"][0]["accuracy"][name][ln]}
                                         for ln in inv["rounds"][0]["accuracy"][name]} for name in ("I", "I_H", "P")}
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", choices=PARTS, required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=1, help="cores for the forest's trees")
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "e13")
    a = ap.parse_args()
    a.results.mkdir(parents=True, exist_ok=True)
    if a.part == "reference":
        run_reference(a.results, a.rounds)
    elif a.part == "inv":
        run_inv(a.rounds, a.jobs, a.results)
    elif a.part == "marker":
        run_marker(a.results)
    elif a.part == "summary":
        summarize(a.results)
        print(f"summary written to {a.results / 'summary.json'}")
    else:
        run_x(a.part[2:], a.rounds, a.jobs, a.results)


if __name__ == "__main__":
    main()
