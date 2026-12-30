"""E12c: attribution under disorder, and E7c: the local chiral marker (predictions R1-R5
and K1, registered 2026-12-16 in PREDICTIONS.md before this script was written).

Data: SSH-1, 50 cells, periodic, 81 x 81, chiral bond disorder delta = 1 and 2, a fresh
pattern per Hamiltonian, random signs (the E7b/E9 datasets; P and H do not depend on the
signs). Splits as E9: whole rays, the margin test set, 10% of the pool; round r uses E9's
training rays and random_state.

E12c inputs (one per Hamiltonian): P (the E9 projector features, feature j = n L + r) and
H (the 100 signed bond amplitudes, 2n = t1_n, 2n+1 = t2_n). Learners: the paper's tree and
a 25-tree forest; 1-NN for permutation importance only (reported). Methods as E12a:
impurity, permutation (per-Hamiltonian validation accuracy drop, 3 repeats, on all
validation Hamiltonians), TreeSHAP path-dependent and interventional (200 training inputs
as background), mean |phi| over 2000 validation inputs. Reference ("rule"): the exact
interventional Shapley values of the additive rule scores, on the same inputs and
background, |x_j - E_bg x_j| / L per feature with x_j = ln|t| (H: Lambda = mean_n ln|t2_n|
- mean_n ln|t1_n|, the label) or x_j = |P(A_n, B_{n+r})| for r = 0, 1 (P: P_summed; zero
elsewhere). Profiles are normalized to sum 1 per feature and aggregated per cell, per
hopping family (H) and per bond range (P) at scoring time.

E7c: open chains with the same hoppings and disorder patterns (bonds leaving the chain
removed), the marker of Mondragon-Shem et al., PRL 113, 046802 (2014),
    nu(n) = -1/2 sum_{a in cell n} [Q_BA [X, Q_AB] + Q_AB [Q_BA, X]]_{aa},
Q = 1 - 2P, Q_AB = Gamma_A Q Gamma_B, X the cell index. The overall minus sign makes
nu = W in our hopping convention (t2 on A_n-B_{n+1}): checked on clean open chains
(t1, t2) = (0.5, 1), (1, 2): bulk -1 before the sign; (1, 0.5): 0. Averaged over the
central 25 cells (12-36).

    uv run experiments/e12c_disorder.py                 # both strengths, 5 rounds, marker, summary
    uv run experiments/e12c_disorder.py --strengths 1 --only run
    uv run experiments/e12c_disorder.py --only summary

Results: results/e12c/{dis1,dis2}_{P,H}.json (per round, resumable), marker_{dis1,dis2}.json,
summary.json.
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
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from sshgauge import dataset, ensembling, models, naming  # noqa: E402
from e9_projector import bonds, projector, protocol  # noqa: E402
from e12a_attribution import (FOREST, PERM_REPEATS, PROTO, cos, load_state, normalize,  # noqa: E402
                              permutation_drop, permutation_drop_1nn, round_split, save,
                              treeshap_mean_abs, used_features)

STRENGTHS = {"dis1": 1.0, "dis2": 2.0}
N_SHAP, N_BG = 2000, 200
METHODS = ("impurity", "permutation", "shap_path", "shap_int")
LEARNERS = ("tree", "forest")
CENTRE = slice(12, 37)  # central 25 cells for the marker
BINS = (0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, np.inf)  # E10's |Lambda| bins


def load(key: str) -> dict:
    return dataset.load(naming.path(disorder=STRENGTHS[key], disorder_pattern="fresh",
                                    gauge="random_sign", seed=0))


def rule_features(name: str, x: np.ndarray, L: int) -> np.ndarray:
    """Per-feature terms of the additive rule score (columns that do not enter it are 0)."""
    if name == "H":
        with np.errstate(divide="ignore"):
            return np.log(np.abs(x))
    z = np.zeros_like(x, dtype=np.float64)
    r = np.arange(x.shape[1]) % L
    sel = r <= 1
    z[:, sel] = np.abs(x[:, sel])
    return z


def rule_shap(name: str, xs: np.ndarray, background: np.ndarray, L: int) -> np.ndarray:
    """Mean |phi| of the additive rule under the interventional definition (up to the factor 1/L)."""
    zs, zb = rule_features(name, xs, L), rule_features(name, background, L)
    return np.abs(zs - zb.mean(0)).mean(0)


def run(key: str, name: str, rounds: int, jobs: int, out: Path) -> None:
    d = load(key)
    L = d["metadata"]["n_cells"]
    sets = ensembling.split_sets(d, protocol(d))
    labels = sets["labels"]
    x = (projector(d).reshape(len(labels), L * L) if name == "P" else bonds(d)).astype(np.float32)
    config = {"input": name, "dataset": d["metadata"].get("created"), "strength": STRENGTHS[key],
              "rounds_planned": rounds, "n_shap": N_SHAP, "n_bg": N_BG, "perm_repeats": PERM_REPEATS}
    path = out / f"{key}_{name}.json"
    st = load_state(path, config)
    n_ham = len(labels)
    print(f"{key} {name}: {n_ham} Hamiltonians, {x.shape[1]} features", flush=True)
    for r in range(len(st["rounds"]), rounds):
        t0 = time.time()
        train, val, rs = round_split(sets, n_ham, r)
        tree = ensembling.make_classifier(PROTO, random_state=rs).fit(x[train], labels[train])
        forest = ensembling.make_classifier(FOREST, random_state=rs, jobs=jobs).fit(x[train], labels[train])
        rec = {"round": r, "n_train_ham": int(train.sum()), "seconds": {},
               "tree_leaves": int(tree.get_n_leaves())}
        rec["accuracy"] = {f"{ln}_{sn}_ham": float((c.predict(x[m]) == labels[m]).mean())
                           for ln, c in (("tree", tree), ("forest", forest))
                           for sn, m in (("val", val), ("test", sets["test"]))}
        rng = np.random.default_rng([PROTO.seed, 12, r])
        vi = np.flatnonzero(val)
        xs, ys = x[vi], labels[vi]
        shap_idx = rng.choice(len(vi), min(N_SHAP, len(vi)), replace=False)
        background = x[rng.choice(np.flatnonzero(train), N_BG, replace=False)]
        prof = {"impurity": {ln: normalize(c.feature_importances_) for ln, c in (("tree", tree), ("forest", forest))}}
        prng = np.random.default_rng([PROTO.seed, 13, r])
        t1 = time.time()
        prof["permutation"] = {ln: normalize(permutation_drop(c.predict, xs, ys, prng, PERM_REPEATS, used_features(c)))
                               for ln, c in (("tree", tree), ("forest", forest))}
        prof["permutation"]["1nn"] = normalize(permutation_drop_1nn(x[train], labels[train], xs, ys, prng, PERM_REPEATS))
        rec["seconds"]["permutation"] = round(time.time() - t1, 1)
        t1 = time.time()
        prof["shap_path"] = {ln: normalize(treeshap_mean_abs(c, xs[shap_idx], None))
                             for ln, c in (("tree", tree), ("forest", forest))}
        prof["shap_int"] = {ln: normalize(treeshap_mean_abs(c, xs[shap_idx], background))
                            for ln, c in (("tree", tree), ("forest", forest))}
        rec["seconds"]["shap"] = round(time.time() - t1, 1)
        prof["rule"] = normalize(rule_shap(name, np.asarray(xs[shap_idx], np.float64),
                                           np.asarray(background, np.float64), L))
        rec["profiles"] = prof
        rec["seconds"]["total"] = round(time.time() - t0, 1)
        st["rounds"].append(rec)
        save(path, st)
        print(f"  {key} {name} round {r + 1}/{rounds}: {rec['seconds']}", flush=True)


# ----------------------------------------------------------------------------- marker (E7c)

def chiral_marker(h: np.ndarray) -> np.ndarray:
    """Local chiral marker per cell of an open chain (sites A_0, B_0, A_1, ...); = W in the bulk."""
    n = len(h)
    e, v = np.linalg.eigh(h)
    occ = v[:, e < 0]
    q = np.eye(n) - 2 * occ @ occ.T
    a = np.arange(n) % 2 == 0
    qab = np.where(a[:, None] & ~a[None, :], q, 0.0)
    qba = np.where(~a[:, None] & a[None, :], q, 0.0)
    xc = np.arange(n) // 2
    xqab = xc[:, None] * qab - qab * xc[None, :]  # [X, Q_AB]
    qbax = qba * xc[None, :] - xc[:, None] * qba  # [Q_BA, X]
    diag = np.einsum("ij,ji->i", qba, xqab) + np.einsum("ij,ji->i", qab, qbax)
    return -0.5 * diag.reshape(-1, 2).sum(1)


def run_marker(key: str, out: Path) -> None:
    d = load(key)
    meta = d["metadata"]
    L, strength = meta["n_cells"], meta["disorder"]["strength"]
    prm = np.asarray(d["params"], np.float64)
    dis = np.asarray(d["disorder"], np.float64)
    lam = models.log_ratio("ssh1", prm[:, 0], prm[:, 1], dis, strength)
    w = models.winding_disordered("ssh1", prm[:, 0], prm[:, 1], dis, strength)
    ok = np.isfinite(w)
    t0 = time.time()
    nu = np.full((len(prm), L), np.nan)
    for i in np.flatnonzero(ok):
        h = models.real_space_hamiltonian("ssh1", prm[i, 0], prm[i, 1], L, "open", dis[i], strength)
        nu[i] = chiral_marker(h)
    avg = nu[:, CENTRE].mean(1)
    agree = np.rint(avg) == w
    far = ok & (np.abs(lam) >= 0.2)
    bins = {}
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = ok & (np.abs(lam) >= lo) & (np.abs(lam) < hi)
        bins[f"[{lo}, {hi})"] = {"n": int(m.sum()), "agreement": float(agree[m].mean()) if m.any() else None}
    res = {"strength": strength, "n_defined": int(ok.sum()), "n_far": int(far.sum()),
           "agreement_far": float(agree[far].mean()), "agreement_all": float(agree[ok].mean()),
           "agreement_by_bin": bins,
           "profile_mean_by_phase": {str(k): np.nanmean(nu[ok & (w == k)], 0).round(4).tolist() for k in (0, 1)},
           "centre_avg_quantiles_by_phase": {str(k): np.quantile(avg[ok & (w == k)], [0.01, 0.5, 0.99]).round(4).tolist()
                                             for k in (0, 1)},
           "seconds": round(time.time() - t0, 1)}
    (out / f"marker_{key}.json").write_text(json.dumps(res, indent=1))
    print(f"  marker {key}: done ({res['seconds']} s)", flush=True)


# ----------------------------------------------------------------------------- scoring

def profiles(st: dict, method: str, learner: str | None) -> list[np.ndarray]:
    return [np.asarray(rec["profiles"][method] if learner is None else rec["profiles"][method][learner], float)
            for rec in st["rounds"]]


def by_cell(p: np.ndarray, name: str, L: int = 50) -> np.ndarray:
    return p.reshape(L, L).sum(1) if name == "P" else p.reshape(L, 2).sum(1)


def share_max(v: np.ndarray) -> float:
    return float(v.max() / v.sum()) if v.sum() > 0 else float("nan")


def summarize(out: Path) -> dict:
    L = 50
    s: dict = {}
    st = {(k, n): json.loads((out / f"{k}_{n}.json").read_text())
          for k in STRENGTHS for n in ("P", "H") if (out / f"{k}_{n}.json").exists()}
    s["rounds"] = {f"{k}_{n}": len(v["rounds"]) for (k, n), v in st.items()}
    combos = [(m, ln) for m in METHODS for ln in LEARNERS]

    # R1: mean-over-rounds cell profile, largest share <= 0.07 (falsifier > 0.10)
    r1 = {}
    for (k, n), v in st.items():
        for m, ln in combos:
            per = profiles(v, m, ln)
            mean = np.mean(per, 0)
            r1[f"{k}/{n}/{m}/{ln}"] = share_max(by_cell(mean, n)) if mean.sum() > 0 else float("nan")
        r1[f"{k}/{n}/rule"] = share_max(by_cell(np.mean(profiles(v, "rule", None), 0), n))
    scored = {kk: vv for kk, vv in r1.items() if not kk.endswith("/rule")}
    s["R1"] = {"max_cell_share": r1, "holds": all(np.isfinite(x) and x <= 0.07 for x in scored.values()),
               "falsifier_any_above_0.10": any(x > 0.10 for x in scored.values() if np.isfinite(x))}

    # R2: H tree local per round, varying top cell; forest spread
    r2, ok2 = {}, True
    for k in STRENGTHS:
        if (k, "H") not in st:
            continue
        v = st[(k, "H")]
        tc = [by_cell(p, "H") for p in profiles(v, "impurity", "tree")]
        fc = [by_cell(p, "H") for p in profiles(v, "impurity", "forest")]
        t_sh = [share_max(c) for c in tc]
        f_sh = [share_max(c) for c in fc]
        tops = [int(np.argmax(c)) for c in tc]
        r2[k] = {"tree_max_cell_share": t_sh, "tree_top_cell": tops, "forest_max_cell_share": f_sh,
                 "leaves": [rec["tree_leaves"] for rec in v["rounds"]]}
        ok2 &= sum(x >= 0.15 for x in t_sh) >= 4 and len(set(tops)) > 1 and sum(x <= 0.08 for x in f_sh) >= 4
    s["R2"] = {"values": r2, "holds": bool(ok2) and bool(r2)}

    # R3: P mass on r = 0, 1
    r3, ok3 = {}, True
    for k, bound in (("dis1", 0.6), ("dis2", 0.45)):
        if (k, "P") not in st:
            continue
        for m, ln in combos:
            fr = [p.reshape(L, L).sum(0)[:2].sum() / p.sum() if p.sum() > 0 else np.nan
                  for p in profiles(st[(k, "P")], m, ln)]
            val = float(np.nanmean(fr)) if not np.all(np.isnan(fr)) else float("nan")
            r3[f"{k}/{m}/{ln}"] = {"fraction_r01": val, "rounds_without_mass": int(np.sum(np.isnan(fr)))}
            ok3 &= np.isfinite(val) and val >= bound and not np.any(np.isnan(fr))
        rp = np.mean(profiles(st[(k, "P")], "rule", None), 0).reshape(L, L).sum(0)
        r3[f"{k}/rule"] = {"fraction_r01": float(rp[:2].sum() / rp.sum())}
    s["R3"] = {"values": r3, "holds": bool(ok3) and bool(r3)}

    # R4: H t2 family share in [0.4, 0.6]
    r4, ok4 = {}, True
    for k in STRENGTHS:
        if (k, "H") not in st:
            continue
        for m, ln in combos:
            mean = np.mean(profiles(st[(k, "H")], m, ln), 0)
            sh = float(mean.reshape(L, 2)[:, 1].sum() / mean.sum()) if mean.sum() > 0 else float("nan")
            r4[f"{k}/{m}/{ln}"] = sh
            ok4 &= np.isfinite(sh) and 0.4 <= sh <= 0.6
        rm = np.mean(profiles(st[(k, "H")], "rule", None), 0)
        r4[f"{k}/rule"] = float(rm.reshape(L, 2)[:, 1].sum() / rm.sum())
    s["R4"] = {"t2_share": r4, "holds": bool(ok4) and bool(r4)}

    # R5: tree on H, per-round cell-profile cosines between methods (median >= 0.8);
    #     P bond-range cosines (mean over rounds) >= 0.9, tree and forest
    r5, ok5, ok5h = {}, True, True
    for k in STRENGTHS:
        if (k, "H") in st:
            per = {m: [by_cell(p, "H") for p in profiles(st[(k, "H")], m, "tree")] for m in METHODS}
            for i, a in enumerate(METHODS):
                for b in METHODS[i + 1:]:
                    c = [cos(x, y) for x, y in zip(per[a], per[b])]
                    med = float(np.median(c)) if np.all(np.isfinite(c)) else float("nan")
                    r5[f"{k}/H/tree/{a}-{b}"] = med
                    ok5h &= np.isfinite(med) and med >= 0.8
        if (k, "P") in st:
            for ln in LEARNERS:
                rng_prof = {m: np.mean([p.reshape(L, L).sum(0) for p in profiles(st[(k, "P")], m, ln)], 0) for m in METHODS}
                for i, a in enumerate(METHODS):
                    for b in METHODS[i + 1:]:
                        c = cos(rng_prof[a], rng_prof[b])
                        r5[f"{k}/P/{ln}/{a}-{b}"] = c
                        ok5 &= np.isfinite(c) and c >= 0.9
    s["R5"] = {"values": r5, "holds": bool(ok5 and ok5h) and bool(r5), "falsifier_H_disagree": not ok5h}

    # 1-NN permutation importance (reported): max cell share of the mean profile
    s["report_1nn_permutation_max_cell_share"] = {
        f"{k}/{n}": share_max(by_cell(np.mean(profiles(v, "permutation", "1nn"), 0), n)) for (k, n), v in st.items()}
    s["accuracy"] = {f"{k}_{n}": {a: float(np.mean([rec["accuracy"][a] for rec in v["rounds"]]))
                                  for a in v["rounds"][0]["accuracy"]} for (k, n), v in st.items() if v["rounds"]}

    # K1: marker
    k1 = {k: json.loads((out / f"marker_{k}.json").read_text()) for k in STRENGTHS if (out / f"marker_{k}.json").exists()}
    if k1:
        s["K1"] = {"agreement_far": {k: v["agreement_far"] for k, v in k1.items()},
                   "holds": all(v["agreement_far"] >= 0.98 for v in k1.values())}
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strengths", nargs="+", choices=list(STRENGTHS), default=list(STRENGTHS))
    ap.add_argument("--inputs", nargs="+", choices=("P", "H"), default=["P", "H"])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=1, help="cores for the forest's trees")
    ap.add_argument("--only", choices=("run", "marker", "summary"))
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "e12c")
    a = ap.parse_args()
    a.results.mkdir(parents=True, exist_ok=True)
    if a.only in (None, "run"):
        for k in a.strengths:
            for n in a.inputs:
                run(k, n, a.rounds, a.jobs, a.results)
    if a.only in (None, "marker"):
        for k in a.strengths:
            run_marker(k, a.results)
    if a.only in (None, "summary"):
        summarize(a.results)
        print(f"summary written to {a.results / 'summary.json'}")


if __name__ == "__main__":
    main()
