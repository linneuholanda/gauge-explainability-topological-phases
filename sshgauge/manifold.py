"""Intrinsic-dimension estimators (E11).

twonn  Facco, d'Errico, Rodriguez, Laio, Sci. Rep. 7, 12140 (2017): mu = r2 / r1 (second
       over first nearest-neighbour distance) is Pareto distributed with exponent d,
       so -ln(1 - F(mu)) = d ln mu; fitted through the origin after discarding the
       largest `discard` fraction of mu.
mle    Levina & Bickel, NIPS 2004, with MacKay & Ghahramani's correction: for each k
       the inverse estimates (1 / (k - 1)) sum_{j<k} ln(T_k / T_j) are averaged over
       points and then inverted; the result is averaged over k = k1..k2.

Both take points as rows, Euclidean distances, float64. Exact duplicates must be
removed first (`unique_rows`): a zero distance makes mu and the MLE undefined.
On a regular grid nearest-neighbour distances tie: TwoNN is undefined (mu = 1) and the
k = 10..20 MLE is biased upward (2.64 on an 81 x 81 square grid; 2.09 with k = 50..100).
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def unique_rows(x: np.ndarray, decimals: int = 8) -> np.ndarray:
    """Rows of x with duplicates (equal after rounding to `decimals`) removed."""
    x = np.asarray(x, np.float64)
    _, idx = np.unique(np.round(x, decimals) + 0.0, axis=0, return_index=True)
    return x[np.sort(idx)]


def _knn(x: np.ndarray, k: int) -> np.ndarray:
    """Distances to the k nearest other points, (n, k)."""
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="brute").fit(x)
    return nn.kneighbors(x)[0][:, 1:]


def twonn(x: np.ndarray, discard: float = 0.1) -> float:
    d = _knn(np.asarray(x, np.float64), 2)
    ok = d[:, 0] > 0
    mu = np.sort(d[ok, 1] / d[ok, 0])
    n = len(mu)
    keep = int(np.floor(n * (1 - discard)))
    f = np.arange(1, n + 1) / n
    xs, ys = np.log(mu[:keep]), -np.log(1 - f[:keep])
    return float(xs @ ys / (xs @ xs))


def mle(x: np.ndarray, k1: int = 10, k2: int = 20) -> float:
    d = _knn(np.asarray(x, np.float64), k2)
    d = d[np.all(d > 0, axis=1)]
    logd = np.log(d)
    est = []
    for k in range(k1, k2 + 1):
        inv = (logd[:, k - 1:k] - logd[:, :k - 1]).sum(1) / (k - 1)
        est.append(1.0 / inv.mean())
    return float(np.mean(est))
