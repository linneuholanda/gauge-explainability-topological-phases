"""E8 facts (no learner): SSH-2 on our own generator, before registration.

h(k) = 1 + e^{-ik} + t1 e^{ik} + t2 e^{-2ik} (hoppings {0: 1, -1: 1, +1: t1, -2: t2}; W = -winding).
  * One eigenvector at k != 0, pi fixes the direction of h(k) up to sign: Im(conj(h0) h(t)) = 0, a line in
    (t1, t2). Bayes ceiling per eigenvector (uniform prior on [-2, 2]^2): mean over grid eigenvectors of the
    majority-phase fraction of that line's length inside the square. k = 0, pi eigenvectors carry nothing
    (any real h has them as eigenvectors): their ceiling is the prior majority.
  * The projector P fixes h(k)/|h| on the 50-point k grid; the discrete winding there equals W on every
    gapped grid point?
  * Class counts, set sizes of the SSH-2 protocol.

    uv run experiments/e8_facts.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sshgauge import dataset, ensembling, models  # noqa: E402

L = 50
OUT = ROOT / "results" / "e8"


def w_numeric(t1, t2, nk=400):
    """W on arrays of parameters, by the discrete winding on nk points (NaN where min|h| < 1e-3)."""
    k = 2 * np.pi * np.arange(nk) / nk
    h = models.bloch_h("ssh2", t1, t2, k)
    th = np.angle(h)
    d = (np.roll(th, -1, axis=-1) - th + np.pi) % (2 * np.pi) - np.pi
    w = -np.round(d.sum(-1) / (2 * np.pi))
    return np.where(np.abs(h).min(-1) < 1e-3, np.nan, w)


def line_fraction(h0, k, n=1500):
    """Majority-phase fraction along {t: Im(conj(h0) h(t)) = 0} inside [-2, 2]^2."""
    a = 1 + np.exp(-1j * k)
    b, c = np.exp(1j * k), np.exp(-2j * k)
    A, B, C = (np.imag(np.conj(h0) * z) for z in (a, b, c))      # A + B t1 + C t2 = 0
    s = np.linspace(-2, 2, n)
    if abs(C) >= abs(B):
        t1, t2 = s, -(A + B * s) / C
    else:
        t2, t1 = s, -(A + C * s) / B
    keep = (np.abs(t1) <= 2) & (np.abs(t2) <= 2)
    if keep.sum() < 10:
        return np.nan
    t1, t2 = t1[keep], t2[keep]
    seg = np.hypot(np.diff(t1), np.diff(t2))
    w = w_numeric(0.5 * (t1[1:] + t1[:-1]), 0.5 * (t2[1:] + t2[:-1]))
    ok = np.isfinite(w)
    if not ok.any():
        return np.nan
    tot = seg[ok].sum()
    return max(seg[ok][w[ok] == v].sum() for v in np.unique(w[ok])) / tot


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    params, _ = dataset.parameter_grid(81, -2.0, 2.0)
    we = models.winding_exact("ssh2", params[:, 0], params[:, 1])
    data = {"params": params, "winding_exact": we, "metadata": {"model": "ssh2"}}
    sets = ensembling.split_sets(data, ensembling.PAPER["ssh2"])
    ok = np.isfinite(we)
    vals, counts = np.unique(we[ok], return_counts=True)
    prior_major = counts.max() / counts.sum()
    facts = {"gapped": int(ok.sum()), "W_counts": {str(int(v)): int(c) for v, c in zip(vals, counts)},
             "pool": int(sets["pool"].sum()), "test": int(sets["test"].sum()), "prior_majority": float(prior_major)}
    wn50 = models.winding_numeric("ssh2", params[:, 0], params[:, 1], L)
    facts["discrete_winding_L50_equals_W"] = float(np.mean(np.round(wn50[ok]) == we[ok]))
    # Bayes ceiling per eigenvector (subsample of grid points for speed; all q = 1..24)
    rng = np.random.default_rng(0)
    idx = rng.choice(np.flatnonzero(ok), 400, replace=False)
    fr = []
    for i in idx:
        for q in range(1, L // 2):
            k = 2 * np.pi * q / L
            h0 = models.bloch_h("ssh2", params[i, 0], params[i, 1], np.array([k]))[0]
            f = line_fraction(h0, k)
            if np.isfinite(f):
                fr.append(f)
    fr = np.array(fr)
    # each q in 1..24 has 4 eigenvectors; q = 0, 25 have 2 each (4 in all) at the prior majority
    ceiling = (96 * fr.mean() + 4 * prior_major) / 100
    facts["bayes_ceiling_per_eigenvector"] = float(ceiling)
    facts["line_majority_fraction_mean_k_not_0_pi"] = float(fr.mean())
    facts["line_majority_fraction_q25_q75"] = [float(np.quantile(fr, 0.25)), float(np.quantile(fr, 0.75))]
    facts["n_lines"] = int(len(fr))
    (OUT / "facts.json").write_text(json.dumps(facts, indent=1))
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
