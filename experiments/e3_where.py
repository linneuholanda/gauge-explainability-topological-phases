"""E3: what a single eigenvector's tree uses (SSH-1, 50 cells, periodic, clean).

Predictions S1-S5 were registered in PREDICTIONS.md before this script existed.
Each standing wave psi_A(n) = r cos(kn + beta), psi_B(n) = eps r cos(kn + beta - phi)
has three gauge-invariant bilinears (features.bilinear_invariants):
c = cos k, p = eps cos phi, q = eps cos(k - phi), with t2/t1 = (q - c p) / (p - c q).

inv       trees on INV = (c, p, q) and on PQ = (p, q)                    (S1, S2)
windows   trees on the 2w amplitudes of cells c0 .. c0 + w - 1,
          w = 1, 2, 3, 5, 10, 25, c0 = 0 and 12                          (S3, S4)
margin    trees on X (the paper's input); for every validation Hamiltonian,
          the percentile of each misclassified eigenvector in that
          Hamiltonian's ranking by the invariant margin
          m = | |q| - |p| | / (|q| + |p|) (k = 0, pi states and the
          flat-band rays t1 t2 = 0 excluded); 0.5 if errors ignore m      (S5)

Protocol as in sshgauge/ensembling.py (paper's tree, 10% of the pool per round,
ray split, relgap test set, majority vote per Hamiltonian); round r uses the same
training rays as round r of experiments/e0_reproduce.py, so the X trees of `margin`
are the E0/E1 trees.

Examples (from the repository root):

    uv run experiments/e3_where.py
    uv run experiments/e3_where.py --only inv --gauges random_rotation_seed0
    uv run experiments/e3_where.py --only windows --gauges parity_cell0 --rounds-windows 5

Datasets: data/ssh1_L50_periodic_numpy_g81__<gauge> (derive with scripts/derive_gauge.py);
results go to results/e3/<dataset>/<analysis>.json (windows resumes where it stopped).
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sshgauge import dataset, ensembling, features, naming  # noqa: E402

PROTO = ensembling.PAPER["ssh1"]
GAUGES = ("random_rotation_seed0", "random_sign_seed0", "parity_cell0")
WIDTHS = (1, 2, 3, 5, 10, 25)
STARTS = (0, 12)
K_TOL = 1e-6


def invariants(d: dict, chunk: int = 500) -> np.ndarray:
    v = d["eigenvectors"]
    out = np.empty(v.shape[:2] + (3,), np.float64)
    for s in range(0, v.shape[0], chunk):
        out[s:s + chunk] = features.bilinear_invariants(np.asarray(v[s:s + chunk], np.float64))
    return out


def evaluate(x: np.ndarray, sets: dict, rounds: int, keep: bool = False, label: str = "") -> dict:
    """Mean and std of per-eigenvector / per-Hamiltonian accuracy on val and test.

    keep: also return each round's validation indices and per-eigenvector predictions.
    """
    labels, pool, test = sets["labels"], np.flatnonzero(sets["pool"]), sets["test"]
    n_ham, n_eig, n_feat = x.shape
    n_train = int(round(PROTO.train_fraction * len(pool)))
    classes = np.unique(labels[pool])
    rows, kept = [], []
    start = time.time()
    for r in range(rounds):
        rng = np.random.default_rng([PROTO.seed, r])
        train = np.zeros(n_ham, bool)
        train[ensembling.group_split(sets["groups"], pool, [n_train], rng)[0]] = True
        val = sets["pool"] & ~train
        clf = ensembling.make_classifier(PROTO, random_state=int(rng.integers(2**31)))
        clf.fit(x[train].reshape(-1, n_feat), np.repeat(labels[train], n_eig))
        pred = np.empty((n_ham, n_eig), np.int64)
        for s in range(0, n_ham, 500):
            pred[s:s + 500] = clf.predict(x[s:s + 500].reshape(-1, n_feat)).reshape(-1, n_eig)
        frac = np.stack([(pred == c).mean(axis=1) for c in classes], axis=1)
        ham = classes[np.argmax(frac, axis=1)]
        rows.append([float((pred[m] == labels[m][:, None]).mean()) for m in (val, test)]
                    + [float((ham[m] == labels[m]).mean()) for m in (val, test)])
        if keep:
            kept.append((np.flatnonzero(val), pred[val]))
        if label:
            print(f"    {label} round {r + 1}/{rounds}: val eig {rows[-1][0]:.4f}, val ham {rows[-1][2]:.4f} "
                  f"({time.time() - start:.0f} s)", flush=True)
    a = np.asarray(rows)
    keys = ("eig_val", "eig_test", "ham_val", "ham_test")
    out = {"rounds": rounds, "mean": dict(zip(keys, np.round(a.mean(0), 4).tolist())),
           "std": dict(zip(keys, np.round(a.std(0), 4).tolist()))}
    return (out, kept) if keep else out


def fmt(res: dict) -> str:
    m, s = res["mean"], res["std"]
    return (f"val eig {m['eig_val']:.4f} ± {s['eig_val']:.4f}, test eig {m['eig_test']:.4f}, "
            f"val ham {m['ham_val']:.4f}, test ham {m['ham_test']:.4f}")


def run_inv(d: dict, sets: dict, inv: np.ndarray, a) -> dict:
    out = {}
    k_ok = np.abs(np.abs(inv[..., 0]) - 1) > K_TOL
    lab = sets["labels"][:, None]
    m = sets["pool"] | sets["test"]
    rule = features.invariant_rule(inv)
    out["exact_rule_eig_all"] = round(float((rule[m] == lab[m]).mean()), 4)
    out["exact_rule_eig_k_not_0_pi"] = round(float((rule[m] == lab[m])[k_ok[m]].mean()), 4)
    print(f"  exact rule on pool + test: {out['exact_rule_eig_all']} (k != 0, pi: {out['exact_rule_eig_k_not_0_pi']})")
    for name, cols in (("INV", [0, 1, 2]), ("PQ", [1, 2])):
        out[name] = evaluate(inv[..., cols].astype(np.float32), sets, a.rounds_inv)
        print(f"  {name:3s}: {fmt(out[name])}")
    return out


def run_windows(d: dict, sets: dict, a, path: Path) -> dict:
    out = json.loads(path.read_text()) if path.exists() else {}
    v = d["eigenvectors"]
    for w in WIDTHS:
        for c0 in STARTS:
            key = f"w{w}_c{c0}"
            if key in out and out[key]["rounds"] == a.rounds_windows:
                print(f"  {key}: {fmt(out[key])} (saved)")
                continue
            x = np.empty(v.shape[:2] + (2 * w,), np.float32)
            for s in range(0, v.shape[0], 500):
                x[s:s + 500] = features.window(np.asarray(v[s:s + 500]), c0, w)
            out[key] = evaluate(x, sets, a.rounds_windows)
            print(f"  {key}: {fmt(out[key])}", flush=True)
            path.write_text(json.dumps(out, indent=2))
    return out


def run_margin(d: dict, sets: dict, inv: np.ndarray, a) -> dict:
    x = ensembling.feature_array(d, "X")
    res, kept = evaluate(x, sets, a.rounds_margin, keep=True, label="X")
    del x
    prm = np.asarray(d["params"])
    labels = sets["labels"]
    c, p, q = inv[..., 0], inv[..., 1], inv[..., 2]
    margin = np.abs(np.abs(q) - np.abs(p)) / np.maximum(np.abs(q) + np.abs(p), 1e-300)
    k_ok = np.abs(np.abs(c) - 1) > K_TOL
    pct, round_means, m_all, err_all = [], [], [], []
    for val, pred in kept:
        keep = prm[val, 0] * prm[val, 1] != 0
        this = []
        for i, pr in zip(val[keep], pred[keep]):
            ok = k_ok[i]
            mi, wrong = margin[i][ok], pr[ok] != labels[i]
            m_all.append(mi)
            err_all.append(wrong)
            if wrong.any():
                this.append((rankdata(mi)[wrong] - 0.5) / len(mi))
        this = np.concatenate(this) if this else np.zeros(0)
        pct.append(this)
        round_means.append(float(this.mean()) if len(this) else float("nan"))
    pct = np.concatenate(pct)
    m_all, err_all = np.concatenate(m_all), np.concatenate(err_all)
    qs = np.quantile(m_all, [0.25, 0.5, 0.75])
    bins = np.digitize(m_all, qs)
    out = {"X": res,
           "n_errors": int(len(pct)),
           "error_rate_k_not_0_pi": round(float(err_all.mean()), 4),
           "mean_error_margin_percentile": round(float(pct.mean()), 4),
           "mean_error_margin_percentile_round_std": round(float(np.nanstd(round_means)), 4),
           "margin_quartiles": [round(float(v), 4) for v in qs],
           "error_rate_by_margin_quartile": [round(float(err_all[bins == b].mean()), 4) for b in range(4)]}
    print(f"  X: {fmt(res)}")
    print(f"  errors (k != 0, pi; flat bands excluded): {out['n_errors']}, rate {out['error_rate_k_not_0_pi']}; "
          f"mean margin percentile within their Hamiltonian {out['mean_error_margin_percentile']} "
          f"(± {out['mean_error_margin_percentile_round_std']} over rounds); error rate by margin quartile "
          f"(smallest first) {out['error_rate_by_margin_quartile']}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gauges", nargs="+", default=list(GAUGES))
    p.add_argument("--only", nargs="+", choices=("inv", "windows", "margin"), default=["inv", "windows", "margin"])
    p.add_argument("--window-gauges", nargs="+", default=["random_rotation_seed0", "parity_cell0"],
                   help="windows: gauges to run (subset of --gauges)")
    p.add_argument("--rounds-inv", type=int, default=100)
    p.add_argument("--rounds-windows", type=int, default=20)
    p.add_argument("--rounds-margin", type=int, default=20)
    p.add_argument("--results", type=Path, default=ROOT / "results" / "e3")
    a = p.parse_args()
    base = naming.base_name()
    for g in a.gauges:
        src = naming.DATA_DIR / f"{base}__{g}"
        if not (src / "metadata.json").exists():
            print(f"{g}: no dataset {src.name}, skipped")
            continue
        print(f"{src.name}", flush=True)
        d = dataset.load(src)
        sets = ensembling.split_sets(d, PROTO)
        out = a.results / src.name
        out.mkdir(parents=True, exist_ok=True)
        inv = invariants(d) if {"inv", "margin"} & set(a.only) else None
        if "inv" in a.only:
            (out / "inv.json").write_text(json.dumps(run_inv(d, sets, inv, a), indent=2))
        if "windows" in a.only and g in a.window_gauges:
            run_windows(d, sets, a, out / "windows.json")
        if "margin" in a.only:
            (out / "margin.json").write_text(json.dumps(run_margin(d, sets, inv, a), indent=2))


if __name__ == "__main__":
    main()
