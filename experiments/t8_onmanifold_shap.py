"""T8 check: on-manifold (conditional) Shapley values over cells, per gauge.

Players are the L unit cells (two amplitudes each). The model is the exact label W of
the eigenvector's Hamiltonian: on-manifold values evaluate f only on data, so every
model that fits the data gives the same values. The conditional expectation
v(S) = E[f | psi_S] is estimated empirically: the mean label of the K nearest reference
eigenvectors in the coordinates of S (Aas et al.'s "empirical" approach). Squared
distances are accumulated cell by cell along each permutation, so a step costs O(R).

Only eigenvectors with k != 0, pi (q = round(arccos(c) L / 2 pi) not in {0, L/2}),
finite labels and both hoppings nonzero are used. Expectations were recorded in
PREDICTIONS.md (T8) before this script was written.

    uv run experiments/t8_onmanifold_shap.py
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

from sshgauge import dataset, features, naming  # noqa: E402

GAUGES = {"random_rotation": dict(gauge="random_rotation", seed=0),
          "parity_cell0": dict(gauge="parity", param=0),
          "random_sign": dict(gauge="random_sign", seed=0)}
ROOT = Path(__file__).resolve().parents[1]


def eligible(d: dict, chunk: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """(hamiltonian, eigenvector) index pairs with k != 0, pi, finite label, t1 t2 != 0."""
    L = d["metadata"]["n_cells"]
    lab = d["winding_exact"]
    t = d["params"]
    ok_h = np.isfinite(lab) & (t[:, 0] != 0) & (t[:, 1] != 0)
    v = d["eigenvectors"]
    hs, es = [], []
    for s in range(0, v.shape[0], chunk):
        c = features.bilinear_invariants(np.asarray(v[s:s + chunk], np.float64))[..., 0]
        q = np.rint(np.arccos(np.clip(c, -1, 1)) * L / (2 * np.pi)).astype(int)
        good = (q != 0) & (q != L // 2) & ok_h[s:s + chunk, None]
        h, e = np.nonzero(good)
        hs.append(h + s)
        es.append(e)
    return np.concatenate(hs), np.concatenate(es)


def shapley_cells(x: np.ndarray, fx: float, ref: np.ndarray, fref: np.ndarray, v0: float,
                  k: int, perms: int, rng: np.random.Generator) -> np.ndarray:
    """Permutation estimate of the cell Shapley values of one eigenvector x."""
    L = x.size // 2
    diff2 = ((ref - x) ** 2).reshape(len(ref), L, 2).sum(-1)  # (R, L)
    phi = np.zeros(L)
    for _ in range(perms):
        order = rng.permutation(L)
        dist = np.zeros(len(ref))
        prev = v0
        for j, n in enumerate(order):
            dist += diff2[:, n]
            if j == L - 1:
                cur = fx
            else:
                nn = np.argpartition(dist, k)[:k]
                cur = float(fref[nn].mean())
            phi[n] += cur - prev
            prev = cur
    return phi / perms


def single_cell(x: np.ndarray, ref: np.ndarray, fref: np.ndarray, k: int) -> np.ndarray:
    """v({n}) for every cell n."""
    L = x.size // 2
    diff2 = ((ref - x) ** 2).reshape(len(ref), L, 2).sum(-1)
    nn = np.argpartition(diff2, k, axis=0)[:k]  # (k, L)
    return fref[nn].mean(0)


def run(name: str, n_ref: int, n_explain: int, k: int, perms: int, seed: int) -> dict:
    d = dataset.load(naming.path(**GAUGES[name]))
    L = d["metadata"]["n_cells"]
    h, e = eligible(d)
    rng = np.random.default_rng([seed, 1])
    pick = rng.choice(len(h), n_explain, replace=False)
    explain_h = set(h[pick].tolist())
    pool = np.flatnonzero(~np.isin(h, list(explain_h)))
    refi = rng.choice(pool, n_ref, replace=False)
    order = np.lexsort((e[refi], h[refi]))  # sorted reads from the memmap
    refi = refi[order]
    v = d["eigenvectors"]
    ref = np.asarray(v[h[refi], e[refi]], np.float64)
    fref = d["winding_exact"][h[refi]].astype(np.float64)
    v0 = float(fref.mean())
    xs = np.asarray(v[h[pick], e[pick]], np.float64)
    fx = d["winding_exact"][h[pick]].astype(np.float64)
    prng = np.random.default_rng([seed, 2])
    phis, singles = np.empty((n_explain, L)), np.empty((n_explain, L))
    start = time.time()
    for i in range(n_explain):
        phis[i] = shapley_cells(xs[i], fx[i], ref, fref, v0, k, perms, prng)
        singles[i] = single_cell(xs[i], ref, fref, k)
    norm = phis / (fx - v0)[:, None]  # credit share per cell; rows sum to 1
    share = norm.mean(0)
    se = norm.std(0, ddof=1) / np.sqrt(n_explain)
    single_acc = (np.abs(singles - fx[:, None]) < 0.5).mean(0)  # cell alone, majority of K
    out = {"gauge": name, "n_cells": L, "n_ref": n_ref, "n_explain": n_explain, "k": k,
           "perms": perms, "v_empty": v0, "share": share.tolist(), "share_se": se.tolist(),
           "single_cell_accuracy": single_acc.tolist(), "seconds": round(time.time() - start, 1)}
    u = 1.0 / L
    z = (share - u) / se
    out["flat_3se"] = bool(np.all(np.abs(z) <= 3))
    out["max_abs_z"] = float(np.max(np.abs(z)))
    print(f"{name}: {out['seconds']} s, eligible eigenvectors {len(h)}, v(empty) {v0:.3f}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gauges", nargs="+", default=list(GAUGES))
    ap.add_argument("--n-ref", type=int, default=60000)
    ap.add_argument("--n-explain", type=int, default=300)
    ap.add_argument("--k", type=int, default=25)
    ap.add_argument("--perms", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "t8")
    a = ap.parse_args()
    a.results.mkdir(parents=True, exist_ok=True)
    for g in a.gauges:
        out = run(g, a.n_ref, a.n_explain, a.k, a.perms, a.seed)
        (a.results / f"onmanifold_shap_{g}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
