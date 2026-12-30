"""Numerical check of the blind wavenumbers of the DST subset O (paper Sec. IV, single-site features and blind subsets).

Claim: for SSH-1 with L = 50 cells (N = 100 sites), the DST features f_nu = 2 sum_{j=1}^{N/2-1} x_j sin(pi nu j / (N/2))
with nu = n + 1 odd vanish on every vector of the wavenumber block V_q when q is odd and nu != +-q (mod L).
For O = {0, 18, 28, 30} (nu = 1, 19, 29, 31) the blind wavenumbers are q = 3, 5, ..., 17, 23, 25, which hold
38 of the 100 eigenvectors of every Hamiltonian, in any gauge.

Checks:
 (a) random vectors of V_q (all four real basis directions, random coefficients), q = 0..25: DST_O vanishes to
     machine precision exactly for the predicted q;
 (b) eigenvectors of real Hamiltonians on 12 rays, under random rotation within degenerate subspaces: the
     number of eigenvectors with DST_O = 0 is 38 on every ray.

    uv run checks/blind_dst_checks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sshgauge import features, gauges, models  # noqa: E402

L, N = 50, 100
NU = np.array([1, 19, 29, 31])  # O = {0, 18, 28, 30}, nu = n + 1


def predicted_blind(q: int) -> bool:
    return q % 2 == 1 and not any((nu - q) % L == 0 or (nu + q) % L == 0 for nu in NU)


def block_basis(q: int) -> np.ndarray:
    """Real basis of V_q as rows (A_n at site 2n, B_n at 2n + 1)."""
    n, k = np.arange(L), 2 * np.pi * q / L
    rows = []
    for s in (0, 1):
        for f in (np.cos, np.sin):
            v = np.zeros(N)
            v[s::2] = f(k * n)
            if np.linalg.norm(v) > 1e-12:
                rows.append(v / np.linalg.norm(v))
    return np.array(rows)


def main() -> None:
    rng = np.random.default_rng(0)
    worst_blind, best_open = 0.0, np.inf
    for q in range(L // 2 + 1):
        B = block_basis(q)
        x = rng.normal(size=(200, len(B))) @ B
        f = np.abs(features.compute("DST_O", x, "ssh1").astype(np.float64)).max(axis=1)
        if predicted_blind(q):
            worst_blind = max(worst_blind, f.max())
        else:
            best_open = min(best_open, np.median(f))
    print(f"(a) blind q {[q for q in range(26) if predicted_blind(q)]}")
    print(f"    max |DST_O| on blind blocks {worst_blind:.1e}; median max|DST_O| on the others >= {best_open:.2f}")
    assert worst_blind < 1e-5 and best_open > 1e-2  # float32 features
    counts = []
    for th in np.linspace(0.05, 2 * np.pi - 0.05, 12):
        t1, t2 = np.cos(th), np.sin(th)
        vals, V = np.linalg.eigh(models.real_space_hamiltonian("ssh1", t1, t2, L))
        vecs = gauges.gauge_one(vals, V.T, "random_rotation", n_cells=L, rng=rng)
        f = np.abs(features.compute("DST_O", vecs, "ssh1").astype(np.float64)).max(axis=1)
        counts.append(int((f < 1e-5).sum()))
    print(f"(b) eigenvectors with DST_O = 0 per Hamiltonian (12 rays, random rotation): {counts}")
    assert all(c == 38 for c in counts)
    print("all checks passed")


if __name__ == "__main__":
    main()
