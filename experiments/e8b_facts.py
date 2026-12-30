"""E8b facts (no learner): SSH-2 invariants per eigenvector and the projector per Hamiltonian.

  * Bilinears (c, p, q) (features.bilinear_invariants) from the parity-cell-0 and random-rotation copies:
    fraction of eigenvectors where they differ by > 1e-8 (accidental degeneracies across wavenumbers
    would break the invariance), per Hamiltonian count.
  * Projector A-B block P(A_n, B_{n+r}) (features.projector_ab): spread over n (translation invariance),
    range sums S_r = sum_n P(A_n, B_{n+r}); the dominant range argmax_r |S_r| against W (table and the
    accuracy of the best map range -> W); the discrete winding of the reconstructed h/|h| on the 50 k points
    against W, on the pool and on the test set.

    uv run experiments/e8b_facts.py
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sshgauge import dataset, ensembling, features, naming  # noqa: E402

OUT = ROOT / "results" / "e8b"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = naming.path(model="ssh2")
    par = dataset.load(Path(str(base) + "__parity_cell0"))
    rr = dataset.load(Path(str(base) + "__random_rotation_seed0"))
    we = par["winding_exact"]
    sets = ensembling.split_sets(par, ensembling.PAPER["ssh2"])
    ok = np.isfinite(we)
    L = par["metadata"]["n_cells"]
    facts = {}

    diff_frac, ham_bad, P, S = [], 0, [], []
    for s in range(0, len(we), 500):
        sl = slice(s, s + 500)
        a = features.bilinear_invariants(np.asarray(par["eigenvectors"][sl]))
        b = features.bilinear_invariants(np.asarray(rr["eigenvectors"][sl]))
        bad = np.abs(a - b).max(-1) > 1e-8
        diff_frac.append(bad[ok[sl]].mean(1) if ok[sl].any() else np.zeros(0))
        ham_bad += int(bad[ok[sl]].any(1).sum())
        p = features.projector_ab(np.asarray(par["eigenvectors"][sl]), np.asarray(par["eigenvalues"][sl]))
        P.append(p.std(axis=-2).max(-1))                   # spread over cells, per Hamiltonian
        S.append(p.sum(axis=-2))                            # range sums (.., L)
    diff_frac = np.concatenate(diff_frac)
    facts["invariants_differ_fraction_eigenvectors"] = float(diff_frac.mean())
    facts["invariants_differ_hamiltonians"] = ham_bad
    facts["projector_max_spread_over_cells"] = float(np.concatenate(P)[ok].max())
    S = np.concatenate(S)
    # dominant range, r in 0..L-1 written as signed r in (-L/2, L/2]
    dom = np.argmax(np.abs(S), axis=1)
    dom = np.where(dom > L // 2, dom - L, dom)
    tab = Counter((int(d), int(w)) for d, w in zip(dom[ok], we[ok]))
    facts["dominant_range_vs_W"] = {f"r={d},W={w}": c for (d, w), c in sorted(tab.items())}
    best = {}
    for (d, w), c in tab.items():
        if c > best.get(d, (0, None))[0]:
            best[d] = (c, w)
    facts["dominant_range_best_map"] = {str(d): w for d, (c, w) in sorted(best.items())}
    facts["dominant_range_rule_accuracy"] = float(sum(c for c, _ in best.values()) / ok.sum())
    # reconstruct g(k) = sum_r S_r e^{-ikr} / L on the k grid and count its winding (sign fitted on SSH-2's W)
    k = 2 * np.pi * np.arange(L) / L
    r = np.arange(L)
    g = S @ np.exp(-1j * np.outer(r, k)) / L
    th = np.angle(g)
    dth = (np.roll(th, -1, axis=1) - th + np.pi) % (2 * np.pi) - np.pi
    wind = np.round(dth.sum(1) / (2 * np.pi))
    sign = 1 if np.mean(wind[ok] == we[ok]) >= np.mean(-wind[ok] == we[ok]) else -1
    wp = sign * wind
    facts["projector_winding_sign"] = sign
    for name, m in (("all", ok), ("pool", sets["pool"]), ("test", sets["test"])):
        facts[f"projector_winding_accuracy_{name}"] = float(np.mean(wp[m] == we[m]))
    (OUT / "facts.json").write_text(json.dumps(facts, indent=1))
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
