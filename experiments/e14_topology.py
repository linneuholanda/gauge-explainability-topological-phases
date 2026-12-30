"""E14: data topology of SSH-1 eigenvector clouds (registered 2026-12-29, PREDICTIONS.md, H1a-H0b).

C1  one ray (theta = 0.3, W = 0; theta = 1.2, W = 1), q = 7, band +1, 400 gauge draws
    (random_rotation; parity about cell 0): first vector of the pair per draw.
C2  720 rays, one random_rotation draw per ray, same vector.
C3  ground-state projector P on the same 720 rays (Frobenius distance).
Vietoris-Rips persistence (ripser 0.7.1), dimensions 0 and 1.

    OMP_NUM_THREADS=1 uv run experiments/e14_topology.py [--smoke --out <scratch dir>]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from ripser import ripser  # noqa: E402
from scipy.spatial.distance import cdist, pdist, squareform  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sshgauge import gauges, models  # noqa: E402

L, Q = 50, 7


def eig(theta: float):
    vals, V = np.linalg.eigh(models.real_space_hamiltonian("ssh1", np.cos(theta), np.sin(theta), L))
    return vals, V.T                                   # rows are eigenvectors


def pair_rows(vals: np.ndarray, theta: float) -> np.ndarray:
    e = abs(models.bloch_h("ssh1", np.cos(theta), np.sin(theta), np.array([2 * np.pi * Q / L]))[0])
    rows = np.flatnonzero(np.abs(vals - e) < 1e-8)
    assert len(rows) == 2, (theta, rows)
    return rows


def kept_vector(vals, vecs, theta, gauge, rng) -> np.ndarray:
    rows = pair_rows(vals, theta)
    g = gauges.gauge_one(vals[rows], vecs[rows], gauge, n_cells=L, rng=rng, param=0)
    return g[0]


def lifetimes(dgm: np.ndarray) -> np.ndarray:
    d = dgm[np.isfinite(dgm[:, 1])]
    return np.sort(d[:, 1] - d[:, 0])[::-1]


def h1(points: np.ndarray, distance=False) -> dict:
    r = ripser(points, maxdim=1, distance_matrix=distance)
    lt = lifetimes(r["dgms"][1])
    return {"n_points": int(len(points)), "h1_lifetimes_top5": lt[:5].round(4).tolist(),
            "h1_count_ge_0.5": int((lt >= 0.5).sum()), "h1_count_ge_1.5": int((lt >= 1.5).sum()),
            "h1_diagram": r["dgms"][1].round(5).tolist(), "h0_deaths_top5": lifetimes(r["dgms"][0])[:5].round(4).tolist()}


def separation(X: np.ndarray, w: np.ndarray) -> dict:
    D = squareform(pdist(X))
    np.fill_diagonal(D, np.inf)
    nn = np.median(D.min(1))
    inter = cdist(X[w == 0], X[w == 1]).min()
    return {"median_nn": float(nn), "min_inter_phase": float(inter), "ratio": float(inter / nn)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "e14")
    a = ap.parse_args()
    n_draw, n_ray = (40, 72) if a.smoke else (400, 720)
    a.out.mkdir(parents=True, exist_ok=True)
    t0, res = time.time(), {}
    rng = np.random.default_rng(0)

    for theta, w in ((0.3, 0), (1.2, 1)):
        vals, vecs = eig(theta)
        for gauge in ("random_rotation", "parity"):
            pts = np.array([kept_vector(vals, vecs, theta, gauge, rng) for _ in range(n_draw)])
            uniq = len(np.unique(np.round(pts, 9), axis=0))
            res[f"C1_theta{theta}_W{w}_{gauge}"] = {"distinct_points": int(uniq), **h1(pts)}

    thetas = 2 * np.pi * (np.arange(n_ray) + 0.5) / n_ray
    W = (np.abs(np.sin(thetas)) > np.abs(np.cos(thetas))).astype(int)
    C2_rr, C2_par, C3 = [], [], []
    for th in thetas:
        vals, vecs = eig(th)
        C2_rr.append(kept_vector(vals, vecs, th, "random_rotation", rng))
        C2_par.append(kept_vector(vals, vecs, th, "parity", rng))
        occ = vecs[vals < 0]
        C3.append((occ.T @ occ).ravel())
    C2_rr, C2_par, C3 = np.array(C2_rr), np.array(C2_par), np.array(C3)
    res["C2_random_rotation"] = {**h1(C2_rr), **separation(C2_rr, W)}
    res["C2_parity_reported"] = {**h1(C2_par), **separation(C2_par, W)}
    DP = squareform(pdist(C3))
    res["C3_projector"] = {**h1(DP, distance=True), **separation(C3, W)}

    # q = 25 (k = pi), reported: the nondegenerate band +1 state per ray
    q25 = []
    for th in thetas:
        vals, vecs = eig(th)
        e = abs(np.cos(th) - np.sin(th))
        q25.append(vecs[np.argmin(np.abs(vals - e))])
    q25 = np.array(q25)
    q25 = q25 * np.sign(q25[:, :1] + 1e-300)          # fix the solver's sign by site 0 (stated)
    res["q25_reported"] = separation(q25, W)
    res["seconds"] = time.time() - t0

    sc = {}
    for key in [k for k in res if k.startswith("C1_") and k.endswith("random_rotation")]:
        lt = res[key]["h1_lifetimes_top5"]
        sc[f"H1a_{key}"] = bool(len(lt) and lt[0] >= 1.5 and (len(lt) < 2 or lt[1] <= 0.1))
    for key in [k for k in res if k.startswith("C1_") and k.endswith("parity")]:
        sc[f"H1a_{key}_no_h1"] = res[key]["h1_count_ge_0.5"] == 0
    sc["H1b_C2_rr_two_classes_ge_0.5"] = res["C2_random_rotation"]["h1_count_ge_0.5"] >= 2
    sc["H0a_C2_rr_ratio_le_2"] = res["C2_random_rotation"]["ratio"] <= 2
    sc["H0b_C3_ratio_ge_5"] = res["C3_projector"]["ratio"] >= 5
    sc["H0b_C3_min_inter_in_1.35_1.6"] = 1.35 <= res["C3_projector"]["min_inter_phase"] <= 1.6
    sc["falsifier_fired"] = any(res[k]["h1_count_ge_0.5"] > 0 for k in res if k.startswith("C1_") and k.endswith("parity")) \
        or not sc["H0a_C2_rr_ratio_le_2"]
    res["scores"] = sc
    (a.out / "results.json").write_text(json.dumps(res, indent=1))
    print(f"done in {res['seconds']:.0f} s; wrote {a.out / 'results.json'}")


if __name__ == "__main__":
    main()
