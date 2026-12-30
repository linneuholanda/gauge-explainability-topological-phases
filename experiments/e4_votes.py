"""E4: does eigenvector voting compute a winding, or is each eigenvector a full vote?

Every SSH-1 eigenvector with k != 0, pi determines W on its own: from
h(k) = t1 + t2 e^{ik} = |h| e^{i phi}, t2 / t1 = sin(phi) / sin(k - phi), and W = 1 iff
|t2 / t1| > 1. Two tests on the near-boundary test set (whole rays; predictions
registered in PREDICTIONS.md before the data existed), with x = ln|t2 / t1|:

p1   Vote transition vs lattice size. The mean vote for W = 1 of each test ray is
     fitted with v(x) = 1 / (1 + exp(-(x - x0) / w)) at every L. If the vote computed
     the discretized winding (H2), w would shrink like 1/L; if each eigenvector votes on
     its own, w does not depend on L. Reference: the winding of Eq. (24) on L k points
     overshoots near the boundary (it is not monotone, so it is not fitted); its mean
     deviation from the exact label over the test rays shrinks like exp(-L|x|), and the
     same statistic is reported for the votes. Reads probabilities.npy of the E0 / E1 runs.
p2   Which eigenvectors decide. Trains the paper's tree (ray split, as in
     sshgauge/ensembling.py) and records every test eigenvector's prediction with its
     |k| (from |E| = |h(k)|). The local picture predicts the highest accuracy near the
     k where the gap closes (k = pi for t1 t2 > 0, k = 0 for t1 t2 < 0) and none at
     k = 0, pi.

Examples (from the repository root):

    uv run experiments/e4_votes.py --only p2 --rounds 20
    uv run experiments/e4_votes.py --only p1
    uv run experiments/e4_votes.py --only p2 --source data/ssh1_L50_periodic_numpy_g81__parity_cell0

Results go to results/e4/<dataset>/<analysis>.json; the numbers are printed too.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sshgauge import dataset, ensembling, models, naming  # noqa: E402

SIZES = (50, 51, 70, 90, 110)
GAUGES = {"numpy": ("results/e0", ""), "parity_cell0": ("results/e1", "__parity_cell0")}


def logistic(x, x0, w):
    return 1.0 / (1.0 + np.exp(-(x - x0) / w))


def fit_width(x: np.ndarray, v: np.ndarray) -> dict:
    (x0, w), cov = curve_fit(logistic, x, v, p0=(0.0, 0.05), maxfev=20000)
    return {"x0": round(float(x0), 5), "w": round(float(abs(w)), 5),
            "w_err": round(float(np.sqrt(cov[1, 1])), 5), "n_rays": int(len(x))}


def test_rays(data: dict) -> dict:
    """x, sign sector and representative index of each test ray (one Hamiltonian per ray)."""
    s = ensembling.split_sets(data, ensembling.PAPER["ssh1"])
    prm = np.asarray(data["params"])
    idx = np.flatnonzero(s["test"])
    _, first = np.unique(s["groups"][idx], return_index=True)
    rep = idx[first]
    t1, t2 = prm[rep, 0], prm[rep, 1]
    return {"index": rep, "x": np.log(np.abs(t2 / t1)), "sector": np.sign(t1 * t2), "t1": t1, "t2": t2}


def p1(a: argparse.Namespace) -> dict:
    out: dict = {"registered": "w(110)/w(50) ~ 0.45 under H2; in [0.75, 1.33] if local"}
    for gauge, (root, suffix) in GAUGES.items():
        rows = {}
        for L in SIZES:
            base = naming.base_name(n_cells=L)
            f = ROOT / root / (base + suffix) / "X" / "probabilities.npy"
            if not f.exists():
                print(f"  {gauge} L={L}: no ray-split run at {f}, skipped")
                continue
            d = dataset.load(naming.DATA_DIR / base)
            r = test_rays(d)
            v = np.load(f)[r["index"], 1]  # mean vote for W = 1 (classes 0, 1)
            ok = np.isfinite(r["x"]) & (r["t1"] * r["t2"] != 0)
            wn = models.winding_numeric("ssh1", r["t1"], r["t2"], L)
            w_exact = (np.abs(r["t2"]) > np.abs(r["t1"])).astype(float)
            rows[L] = {"votes": fit_width(r["x"][ok], v[ok]),
                       "mean_dev_votes": round(float(np.mean(np.abs(v[ok] - w_exact[ok]))), 4),
                       "mean_dev_winding_on_L_points": round(float(np.mean(np.abs(wn[ok] - w_exact[ok]))), 4)}
            for sec in (1, -1):
                m = ok & (r["sector"] == sec)
                rows[L][f"votes_sector{'+' if sec > 0 else '-'}"] = fit_width(r["x"][m], v[m])
            print(f"  {gauge:12s} L={L:3d}: vote width {rows[L]['votes']['w']:.4f} ± {rows[L]['votes']['w_err']:.4f} "
                  f"(x0 {rows[L]['votes']['x0']:+.4f}); mean |deviation from W|: votes "
                  f"{rows[L]['mean_dev_votes']:.4f}, winding on L points {rows[L]['mean_dev_winding_on_L_points']:.4f}")
        if 50 in rows and 110 in rows:
            ratio = rows[110]["votes"]["w"] / rows[50]["votes"]["w"]
            ref = rows[110]["mean_dev_winding_on_L_points"] / rows[50]["mean_dev_winding_on_L_points"]
            dv = rows[110]["mean_dev_votes"] / rows[50]["mean_dev_votes"]
            print(f"  {gauge}: w(110)/w(50) = {ratio:.3f}; mean deviation ratio 110/50: votes {dv:.3f}, "
                  f"discretized winding {ref:.3f}")
            rows["mean_dev_ratio_votes_110_50"] = round(float(dv), 4)
            rows["ratio_110_50"] = round(float(ratio), 4)
            rows["winding_ratio_110_50"] = round(float(ref), 4)
        out[gauge] = {str(k): v for k, v in rows.items()}
    return out


def wavenumber_index(t1: float, t2: float, energies: np.ndarray, n_cells: int) -> np.ndarray:
    """q in 0..L/2 of each eigenvalue, from |E| = |h(k)| (t1 t2 != 0)."""
    c = (energies ** 2 - t1 ** 2 - t2 ** 2) / (2 * t1 * t2)
    k = np.arccos(np.clip(c, -1, 1))
    return np.rint(k * n_cells / (2 * np.pi)).astype(int)


def p2(a: argparse.Namespace, data: dict) -> dict:
    meta = data["metadata"]
    L = meta["n_cells"]
    proto = ensembling.PAPER["ssh1"]
    s = ensembling.split_sets(data, proto)
    labels, pool, test = s["labels"], np.flatnonzero(s["pool"]), np.flatnonzero(s["test"])
    prm = np.asarray(data["params"])
    test = test[prm[test, 0] * prm[test, 1] != 0]
    x = ensembling.feature_array(data, "X")
    n_train = int(round(proto.train_fraction * len(pool)))
    qmax = L // 2
    hits = np.zeros((2, qmax + 1))
    count = np.zeros((2, qmax + 1))
    q_test = np.stack([wavenumber_index(*prm[i], np.asarray(data["eigenvalues"][i]), L) for i in test])
    sector = (prm[test, 0] * prm[test, 1] < 0).astype(int)  # 0: t1 t2 > 0, 1: t1 t2 < 0
    for r in range(a.rounds):
        rng = np.random.default_rng([proto.seed, r])
        tr = ensembling.group_split(s["groups"], pool, [n_train], rng)[0]
        clf = ensembling.make_classifier(proto, random_state=int(rng.integers(2**31)))
        clf.fit(x[tr].reshape(-1, x.shape[-1]), np.repeat(labels[tr], x.shape[1]))
        pred = clf.predict(x[test].reshape(-1, x.shape[-1])).reshape(len(test), -1)
        ok = pred == labels[test][:, None]
        for sec in (0, 1):
            m = sector == sec
            np.add.at(hits[sec], q_test[m].ravel(), ok[m].ravel())
            np.add.at(count[sec], q_test[m].ravel(), 1)
        print(f"  round {r + 1}/{a.rounds}: test eig {ok.mean():.4f}", flush=True)
    acc = hits / np.maximum(count, 1)
    out = {"rounds": a.rounds, "n_test": int(len(test)), "accuracy_by_q": {}, "quarters": {}}
    for sec, name in ((0, "t1t2>0 (gap closes at k=pi)"), (1, "t1t2<0 (gap closes at k=0)")):
        out["accuracy_by_q"][name] = [round(float(v), 4) for v in acc[sec]]
        q = np.arange(qmax + 1)
        inner = (q > 0) & (q < qmax) if L % 2 == 0 else (q > 0)
        lo = inner & (q <= qmax / 4)          # |k| in (0, pi/4]
        hi = inner & (q >= 3 * qmax / 4)      # |k| in [3pi/4, pi)
        near, far = (hi, lo) if sec == 0 else (lo, hi)
        w = lambda m: float(hits[sec][m].sum() / max(1, count[sec][m].sum()))  # noqa: E731
        out["quarters"][name] = {"near_gap_closing": round(w(near), 4), "far": round(w(far), 4),
                                 "k0": round(float(acc[sec][0]), 4),
                                 "kpi": round(float(acc[sec][qmax]), 4) if L % 2 == 0 else None}
        qq = out["quarters"][name]
        print(f"  {name}: near the gap closing {qq['near_gap_closing']:.3f}, far {qq['far']:.3f}, "
              f"k=0 {qq['k0']:.3f}, k=pi {qq['kpi']}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    naming.add_base_arguments(p, ("ssh1",), dataset.DRIVERS)
    p.add_argument("--source", type=Path, help="dataset for p2 (overrides the dataset options)")
    p.add_argument("--only", nargs="+", choices=("p1", "p2"), default=["p1", "p2"])
    p.add_argument("--rounds", type=int, default=20, help="p2: training rounds")
    p.add_argument("--results", type=Path, default=ROOT / "results" / "e4")
    a = naming.resolve(p.parse_args())
    if "p1" in a.only:
        print("p1: vote transition width vs lattice size")
        res = p1(a)
        out = a.results / "lattice_sizes"
        out.mkdir(parents=True, exist_ok=True)
        (out / "p1.json").write_text(json.dumps(res, indent=2))
        print(f"  -> {out / 'p1.json'}")
    if "p2" in a.only:
        source = a.source or a.data_dir / naming.base_name_from_args(a)
        print(f"p2: per-eigenvector test accuracy by |k|, {source.name}")
        res = p2(a, dataset.load(source))
        out = a.results / source.name
        out.mkdir(parents=True, exist_ok=True)
        (out / "p2.json").write_text(json.dumps(res, indent=2))
        print(f"  -> {out / 'p2.json'}")


if __name__ == "__main__":
    main()
