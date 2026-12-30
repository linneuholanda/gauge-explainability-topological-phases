"""E11: manifold checks of the bundle picture (SSH-1, 50 cells, periodic).

Predictions I1-I4 and G1-G3 were registered in PREDICTIONS.md before this script
existed (plus the grid-bias addendum on I3's H clause).

dimension  intrinsic dimension (sshgauge/manifold.py: TwoNN primary; MLE k = 10..20
           secondary; MLE k = 50..100 reported, not scored)
           - eigenvectors per (q, band), clean, in four gauges: q from the gauge-
             invariant c = cos k, band = sign(E), both members of a +-k pair pooled,
             gapless points and flat-band rays excluded, duplicates removed   (I1, I2)
           - P and H, clean, gapped points, duplicates removed                 (I3)
           - disorder delta = 0.3, 1, 2, 4 (E7b, random signs): P, H, and the
             eigenvectors with energy index n = 10, 25, 40                     (I4)
knn        k-nearest neighbours (k = 1, 15), same ray splits as E9 / E3b
           - clean H and P, one input per Hamiltonian, 100 rounds              (G1)
           - parity plane (psi_A(0), psi_A(12)), trained on all eigenvectors of the
             training Hamiltonians, scored on k != 0, pi, flat-band rays excluded,
             20 rounds (as E3b's decision test)                                (G2)
           - P under disorder, 100 rounds (exploratory)                        (G3)

Examples (from the repository root):

    uv run experiments/e11_manifold.py
    uv run experiments/e11_manifold.py --only dimension --gauges parity_cell0
    uv run experiments/e11_manifold.py --only knn --rounds 10

Results: results/e11/dimension.json and results/e11/knn.json; finished entries are
kept and skipped when the script is run again.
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
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from sshgauge import dataset, ensembling, features, manifold, naming  # noqa: E402
from e9_projector import DATASETS, STRENGTHS, bonds, projector, protocol  # noqa: E402

PROTO = ensembling.PAPER["ssh1"]
GAUGES = {"numpy": "", "random_sign": "__random_sign_seed0", "parity": "__parity_cell0",
          "random_rotation": "__random_rotation_seed0"}
CONSISTENT = ("numpy", "random_sign", "parity")
ENERGY_INDEX = (10, 25, 40)
KS = (1, 15)
PARTNER = 12
K_TOL = 1e-6


# ---------------------------------------------------------------- helpers

def load(name: str) -> tuple[dict, dict]:
    d = dataset.load(naming.DATA_DIR / name)
    sets = ensembling.split_sets(d, protocol(d))
    prm = np.asarray(d["params"])
    sets["flat"] = (prm[:, 0] * prm[:, 1] == 0) & ~sets["gapless"]
    return d, sets


def cos_k(d: dict, chunk: int = 500) -> np.ndarray:
    v = d["eigenvectors"]
    c = np.empty(v.shape[:2])
    for s in range(0, v.shape[0], chunk):
        c[s:s + chunk] = features.bilinear_invariants(np.asarray(v[s:s + chunk], np.float64))[..., 0]
    return c


def estimate(x: np.ndarray) -> dict:
    x = manifold.unique_rows(x)
    out = {"n": int(len(x))}
    for key, f in (("twonn", manifold.twonn), ("mle", manifold.mle),
                   ("mle_50_100", lambda y: manifold.mle(y, 50, 100))):
        try:
            out[key] = round(f(x), 3)
        except ValueError:  # too few points
            out[key] = None
    return out


def save(path: Path, res: dict) -> None:
    path.write_text(json.dumps(res, indent=2))


# ---------------------------------------------------------------- dimension

def dim_gauge(gauge: str) -> dict:
    d, sets = load(DATASETS["clean"] + GAUGES[gauge])
    L = d["metadata"]["n_cells"]
    keep = np.flatnonzero(~sets["gapless"] & ~sets["flat"])
    c = cos_k(d)[keep]
    q = np.rint(np.arccos(np.clip(c, -1, 1)) * L / (2 * np.pi)).astype(int)
    band = (np.asarray(d["eigenvalues"])[keep] > 0).astype(int)
    v = d["eigenvectors"]
    groups = {}
    start = time.time()
    for qq in range(L // 2 + 1):
        for b in (0, 1):
            rows, cols = np.nonzero((q == qq) & (band == b))
            pts = np.empty((len(rows), v.shape[2]))
            for s in range(0, len(rows), 20000):  # sorted rows: memmap reads stay local
                pts[s:s + 20000] = v[keep[rows[s:s + 20000]], cols[s:s + 20000]]
            groups[f"q{qq}_{'+-'[b == 0]}"] = estimate(pts)
        g0, g1 = groups[f"q{qq}_-"], groups[f"q{qq}_+"]
        print(f"    {gauge} q = {qq}: twonn {g0['twonn']} / {g1['twonn']} (n = {g0['n']} / {g1['n']}), "
              f"mle {g0['mle']} / {g1['mle']} ({time.time() - start:.0f} s)", flush=True)
    inner = [g["twonn"] for k, g in groups.items() if 1 <= int(k[1:k.index("_")]) <= L // 2 - 1]
    edge = {k: g["twonn"] for k, g in groups.items() if k.startswith(("q0_", f"q{L // 2}_"))}
    return {"groups": groups, "median_twonn_q1_to_24": round(float(np.median(inner)), 3),
            "range_twonn_q1_to_24": [round(float(np.min(inner)), 3), round(float(np.max(inner)), 3)],
            "twonn_q0_q25": edge}


def dim_clean_ph() -> dict:
    d, sets = load(DATASETS["clean"])
    g = ~sets["gapless"]
    p = projector(d)[g].reshape(int(g.sum()), -1)
    h = bonds(d)[g]
    return {"P": estimate(p), "H": estimate(h)}


def dim_disorder(key: str) -> dict:
    d, sets = load(DATASETS[key])
    g = ~sets["gapless"]
    out = {"P": estimate(projector(d)[g].reshape(int(g.sum()), -1)), "H": estimate(bonds(d)[g])}
    idx = np.flatnonzero(g)
    v = d["eigenvectors"]
    for n in ENERGY_INDEX:
        pts = np.empty((len(idx), v.shape[2]))
        for s in range(0, len(idx), 500):
            pts[s:s + 500] = np.asarray(v[idx[s:s + 500], n])
        out[f"eig_n{n}"] = estimate(pts)
    return out


def run_dimension(a, path: Path) -> dict:
    res = json.loads(path.read_text()) if path.exists() else {}
    for gauge in a.gauges:
        key = f"eigenvectors_{gauge}"
        if key not in res:
            print(f"  dimension: {key}", flush=True)
            res[key] = dim_gauge(gauge)
            save(path, res)
        r = res[key]
        print(f"  {key}: median TwoNN (q = 1..24) {r['median_twonn_q1_to_24']}, range {r['range_twonn_q1_to_24']}, "
              f"q = 0, 25: {r['twonn_q0_q25']}")
    if "clean_P_H" not in res:
        res["clean_P_H"] = dim_clean_ph()
        save(path, res)
    print(f"  clean P / H: {res['clean_P_H']}")
    for key in a.disorder:
        k = f"disorder_{key}"
        if k not in res:
            res[k] = dim_disorder(key)
            save(path, res)
        print(f"  {k}: {res[k]}", flush=True)
    cons = [res[f"eigenvectors_{g}"]["median_twonn_q1_to_24"] for g in CONSISTENT if f"eigenvectors_{g}" in res]
    if cons and "eigenvectors_random_rotation" in res:
        res["separation_rotation_minus_consistent_max"] = round(
            res["eigenvectors_random_rotation"]["median_twonn_q1_to_24"] - max(cons), 3)
        save(path, res)
    return res


# ---------------------------------------------------------------- knn

def split(sets: dict, r: int) -> tuple[np.ndarray, np.ndarray]:
    pool = np.flatnonzero(sets["pool"])
    rng = np.random.default_rng([PROTO.seed, r])
    train = np.zeros(len(sets["labels"]), bool)
    train[ensembling.group_split(sets["groups"], pool, [int(round(PROTO.train_fraction * len(pool)))], rng)[0]] = True
    return train, sets["pool"] & ~train


def knn_per_hamiltonian(x: np.ndarray, sets: dict, rounds: int, label: str) -> dict:
    labels, test = sets["labels"], sets["test"]
    out = {}
    for k in KS:
        rows = []
        start = time.time()
        for r in range(rounds):
            train, val = split(sets, r)
            clf = KNeighborsClassifier(n_neighbors=k, algorithm="brute").fit(x[train], labels[train])
            ok_v = clf.predict(x[val]) == labels[val]
            ok_t = clf.predict(x[test]) == labels[test]
            rows.append([ok_v.mean(), ok_t.mean()])
        a = np.asarray(rows)
        out[f"k{k}"] = {"rounds": rounds, "val": round(float(a[:, 0].mean()), 4), "test": round(float(a[:, 1].mean()), 4),
                        "val_std": round(float(a[:, 0].std()), 4), "test_std": round(float(a[:, 1].std()), 4)}
        print(f"    {label} k = {k}: val {out[f'k{k}']['val']:.4f}, test {out[f'k{k}']['test']:.4f} "
              f"± {out[f'k{k}']['test_std']:.4f} ({time.time() - start:.0f} s)", flush=True)
    return out


def knn_parity_plane(rounds: int) -> dict:
    d, sets = load(DATASETS["clean"] + GAUGES["parity"])
    v = d["eigenvectors"]
    x = np.empty(v.shape[:2] + (2,), np.float64)
    for s in range(0, v.shape[0], 500):
        x[s:s + 500] = np.asarray(v[s:s + 500])[..., [0, 2 * PARTNER]]
    k_ok = np.abs(np.abs(cos_k(d)) - 1) > K_TOL
    labels, flat = sets["labels"], sets["flat"]
    test = np.flatnonzero(sets["test"] & ~flat)
    out = {}
    for k in KS:
        rows = []
        start = time.time()
        for r in range(rounds):
            train, val = split(sets, r)
            clf = KNeighborsClassifier(n_neighbors=k).fit(x[train].reshape(-1, 2), np.repeat(labels[train], x.shape[1]))
            vi = np.flatnonzero(val & ~flat)
            acc = []
            for idx in (vi, test):
                pr = clf.predict(x[idx].reshape(-1, 2)).reshape(len(idx), -1)
                acc.append(float((pr == labels[idx][:, None])[k_ok[idx]].mean()))
            rows.append(acc)
        a = np.asarray(rows)
        out[f"k{k}"] = {"rounds": rounds, "val": round(float(a[:, 0].mean()), 4), "test": round(float(a[:, 1].mean()), 4),
                        "val_std": round(float(a[:, 0].std()), 4), "test_std": round(float(a[:, 1].std()), 4)}
        print(f"    parity plane k = {k}: val {out[f'k{k}']['val']:.4f}, test {out[f'k{k}']['test']:.4f} "
              f"± {out[f'k{k}']['test_std']:.4f} ({time.time() - start:.0f} s)", flush=True)
    return out


def run_knn(a, path: Path) -> dict:
    res = json.loads(path.read_text()) if path.exists() else {}
    if "clean_H" not in res or "clean_P" not in res:
        d, sets = load(DATASETS["clean"])
        res["clean_H"] = knn_per_hamiltonian(bonds(d), sets, a.rounds, "clean H")
        save(path, res)
        p = projector(d)
        res["clean_P"] = knn_per_hamiltonian(p.reshape(len(p), -1), sets, a.rounds, "clean P")
        save(path, res)
    print(f"  clean H: {res['clean_H']}\n  clean P: {res['clean_P']}")
    if "parity_plane" not in res:
        res["parity_plane"] = knn_parity_plane(a.rounds_plane)
        save(path, res)
    print(f"  parity plane: {res['parity_plane']}")
    for key in a.disorder:
        k = f"disorder_{key}_P"
        if k not in res:
            d, sets = load(DATASETS[key])
            p = projector(d)
            res[k] = knn_per_hamiltonian(p.reshape(len(p), -1), sets, a.rounds, f"{key} P")
            save(path, res)
        print(f"  {k}: {res[k]}", flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=("dimension", "knn"), default=["dimension", "knn"])
    p.add_argument("--gauges", nargs="+", choices=list(GAUGES), default=list(GAUGES))
    p.add_argument("--disorder", nargs="+", choices=list(STRENGTHS), default=list(STRENGTHS))
    p.add_argument("--rounds", type=int, default=100, help="knn: rounds for one-input-per-Hamiltonian runs")
    p.add_argument("--rounds-plane", type=int, default=20, help="knn: rounds for the parity plane")
    p.add_argument("--results", type=Path, default=ROOT / "results" / "e11")
    a = p.parse_args()
    a.results.mkdir(parents=True, exist_ok=True)
    if "dimension" in a.only:
        print("dimension", flush=True)
        run_dimension(a, a.results / "dimension.json")
    if "knn" in a.only:
        print("knn", flush=True)
        run_knn(a, a.results / "knn.json")


if __name__ == "__main__":
    main()
