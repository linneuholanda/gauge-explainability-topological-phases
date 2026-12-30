"""E13d: registered test of the parity selection rule on QWZ projector rows at L = 12 (predictions R0-R3
registered 2026-12-27 in PREDICTIONS.md, after the facts of e13d_facts.py and before this script).

Sign task: C = +1 vs -1 on the 3200 points with C != 0. Splits by symmetry orbit {(+-m, +-t)}; test = the
15% of orbits with the smallest relative gap; training = 10% of the other orbits; validation = the rest.
Learners: tree (entropy), 25-tree forest, 1-NN (Euclidean on features standardized with training
statistics). Feature sets from the facts: carriers, blind union S0, B-invariant, C'-invariant, all.
Attributions on 'all': impurity and TreeSHAP (path-dependent, class 1, all validation points).
Reported: the three-class task (C in {-1, 0, 1}) on all features, same split rule over all gapped points.

    uv run experiments/e13d_parity_rule.py            # 5 rounds and the summary
    uv run experiments/e13d_parity_rule.py --rounds 1 --out <scratch>
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NG = 81
SETS = ("carriers", "blind_union", "B_invariant", "Cprime_invariant", "all")


def load():
    D = dict(np.load(ROOT / "data" / "e13d" / "P_L12.npz"))
    keep = ~D["const"]
    F = D["F"].reshape(NG * NG, -1)[:, keep]
    invB, invC, car = D["invB"][keep], D["invC"][keep], D["carrier"][keep]
    masks = {"carriers": car, "blind_union": ~car, "B_invariant": invB, "Cprime_invariant": invC,
             "all": np.ones_like(car)}
    im, it = np.meshgrid(np.arange(NG), np.arange(NG), indexing="ij")
    orbit = (np.abs(im - NG // 2) * NG + np.abs(it - NG // 2)).ravel()
    dx, dy = D["dx"][keep], D["dy"][keep]
    return F, D["C"].ravel(), D["relgap"].ravel(), orbit, masks, dx, dy


def split(points, orbit, relgap, rnd, test_frac=0.15, train_frac=0.10):
    orbs = np.unique(orbit[points])
    og = np.array([relgap[points & (orbit == o)].min() for o in orbs])
    test_orbs = orbs[np.argsort(og)[: int(round(test_frac * len(orbs)))]]
    rest = np.setdiff1d(orbs, test_orbs)
    rng = np.random.default_rng(rnd)
    tr_orbs = rng.choice(rest, int(round(train_frac * len(rest))), replace=False)
    tr = points & np.isin(orbit, tr_orbs)
    te = points & np.isin(orbit, test_orbs)
    va = points & ~tr & ~te
    return tr, va, te


def learners(rnd):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    return {"tree": lambda: DecisionTreeClassifier(criterion="entropy", random_state=rnd),
            "forest": lambda: RandomForestClassifier(25, criterion="entropy", random_state=rnd, n_jobs=1),
            "1nn": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(1))}


def treeshap(clf, X):
    import shap
    v = np.asarray(shap.TreeExplainer(clf).shap_values(X, check_additivity=False))
    if v.ndim == 3:
        v = v[..., 1] if v.shape[-1] == 2 else v[1]
    return np.abs(v).mean(0)


def shares(prof, masks, diag):
    p = np.asarray(prof) / np.sum(prof)
    return {"carriers": float(p[masks["carriers"]].sum()),
            "B_only": float(p[masks["B_invariant"] & ~masks["Cprime_invariant"]].sum()),
            "Cprime_only": float(p[masks["Cprime_invariant"] & ~masks["B_invariant"]].sum()),
            "both_invariant": float(p[masks["B_invariant"] & masks["Cprime_invariant"]].sum()),
            "diagonal_(+-1,+-1)": float(p[diag].sum())}


def run_round(rnd, data):
    F, C, gap, orbit, masks, dx, dy = data
    diag = (np.abs(dx) == 1) & (np.abs(dy) == 1)
    ok = np.isfinite(C)
    sign_pts = ok & (C != 0)
    tr, va, te = split(sign_pts, orbit, gap, rnd)
    y = (C > 0).astype(int)
    L = learners(rnd)
    res = {"round": rnd, "sizes": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())}, "acc": {},
           "attr": {}}
    for sname in SETS:
        X = F[:, masks[sname]]
        for lname, make in L.items():
            clf = make().fit(X[tr], y[tr])
            p = clf.predict(X)
            res["acc"][f"{sname}/{lname}"] = {"val": float((p[va] == y[va]).mean()),
                                              "test": float((p[te] == y[te]).mean())}
            if sname == "all" and lname in ("tree", "forest"):
                res["attr"][f"{lname}/impurity"] = shares(clf.feature_importances_, masks, diag)
                res["attr"][f"{lname}/treeshap"] = shares(treeshap(clf, X[va]), masks, diag)
    # reported: three-class task on all features
    tr3, va3, te3 = split(ok, orbit, gap, rnd)
    y3 = np.nan_to_num(C).astype(int)
    for lname in ("tree", "forest"):
        clf = L[lname]().fit(F[tr3], y3[tr3])
        p = clf.predict(F)
        res["acc"][f"threeclass_all/{lname}"] = {"val": float((p[va3] == y3[va3]).mean()),
                                                 "test": float((p[te3] == y3[te3]).mean())}
        res["attr"][f"threeclass_{lname}/impurity"] = shares(clf.feature_importances_, masks, diag)
    return res


def summary(R, out):
    m = lambda fn: float(np.mean([fn(r) for r in R]))  # noqa: E731
    A = {k: {s: m(lambda r, k=k, s=s: r["acc"][k][s]) for s in ("val", "test")} for k in R[0]["acc"]}
    T = {k: {s: m(lambda r, k=k, s=s: r["attr"][k][s]) for s in R[0]["attr"][k]} for k in R[0]["attr"]}
    P = {}
    r0 = {k: [v for r in R for v in (r["acc"][k]["val"], r["acc"][k]["test"])]
          for k in A if k.split("/")[0] in ("B_invariant", "Cprime_invariant")}
    P["R0"] = {"values": {k: sorted(set(round(x, 12) for x in v)) for k, v in r0.items()},
               "pass": all(abs(x - 0.5) < 1e-12 for v in r0.values() for x in v)}
    r1 = {k: A[f"carriers/{k}"] for k in ("tree", "forest")}
    P["R1"] = {"acc": r1, "pass": all(v["val"] >= 0.98 and v["test"] >= 0.98 for v in r1.values())}
    r2 = {k: T[k]["carriers"] for k in ("tree/impurity", "tree/treeshap", "forest/impurity", "forest/treeshap")}
    P["R2"] = {"carrier_share": r2, "pass": all(v >= 0.90 for v in r2.values())}
    nn, fo, tr = (A[f"blind_union/{k}"]["val"] for k in ("1nn", "forest", "tree"))
    P["R3"] = {"1nn": nn, "forest": fo, "tree": tr,
               "a": nn >= 0.95, "b": fo >= 0.70, "c": tr <= nn - 0.10, "pass": nn >= 0.95 and fo >= 0.70 and tr <= nn - 0.10}
    P["falsifier_fired"] = (not P["R1"]["pass"]) or all(v < 0.5 for v in r2.values())
    S = {"accuracy": A, "attribution_shares": T, "scores": P, "rounds": len(R)}
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    for k, v in P.items():
        print(k, json.dumps(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "e13d")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = load()
    R = []
    for rnd in range(args.rounds):
        t0 = time.time()
        r = run_round(rnd, data)
        r["seconds"] = round(time.time() - t0, 1)
        (args.out / f"r{rnd}.json").write_text(json.dumps(r, indent=1))
        print(f"round {rnd} {r['seconds']} s", flush=True)
        R.append(r)
    summary(R, args.out)


if __name__ == "__main__":
    main()
