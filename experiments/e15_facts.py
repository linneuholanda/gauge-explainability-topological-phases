"""E15 facts (no learner): the momentum-space positive control, before registration.

Inputs follow Zhang, Shen & Zhai, PRL 120, 066401 (2018): the normalized off-diagonal Bloch
Hamiltonian h~(k) = h(k)/|h(k)| as (Re, Im) at L = 50 points k = 2 pi q / L, q = 0..49.

D1  clean SSH-1, h(k) = t1 + t2 e^{ik}, on the paper's 81 x 81 grid; splits by ray, test by
    relative gap (the SSH-1 protocol).
D2  general chiral 1-D Hamiltonians, h(k) = sum_{j=-2}^{2} c_j e^{ijk}, c_j complex normal,
    W in {-2..2} (balanced), gapped (relative gap >= 0.02); an extrapolation set with J = 3, |W| = 3.

Facts computed:
  * sizes and splits;
  * exact rules on D1: the TRIM rule T = [Re h~(0) Re h~(pi) < 0], the discrete winding sum, and
    near-TRIM substitutes (pool vs test);
  * D2: winding by root counting vs the discrete sum; how often the TRIM rule agrees with W;
  * attributions of IDEAL rules (no learner): permutation Shapley values with the 50 positions as
    players (both channels together, background from training inputs) for f_T and for the
    discrete winding f_W; their mass on k = 0, pi and their Spearman correlation with the winding
    density 0.5 (|dtheta_{n-1}| + |dtheta_n|).

    OMP_NUM_THREADS=1 uv run experiments/e15_facts.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sshgauge import dataset, ensembling, models  # noqa: E402

L = 50
K = 2 * np.pi * np.arange(L) / L
OUT = ROOT / "results" / "e15"


# --------------------------------------------------------------------------- data

def normalized(h: np.ndarray) -> np.ndarray:
    """(n, L) complex -> (n, L, 2) real unit vectors (Re, Im)."""
    u = h / np.abs(h)
    return np.stack([u.real, u.imag], axis=-1)


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def winding_sum(x: np.ndarray) -> np.ndarray:
    """Discrete winding (1/2pi) sum_n wrap(theta_{n+1} - theta_n), periodic; x (n, L, 2)."""
    th = np.arctan2(x[..., 1], x[..., 0])
    return wrap(np.roll(th, -1, axis=-1) - th).sum(-1) / (2 * np.pi)


def density(x: np.ndarray) -> np.ndarray:
    th = np.arctan2(x[..., 1], x[..., 0])
    d = np.abs(wrap(np.roll(th, -1, axis=-1) - th))      # d_n between n and n + 1
    return 0.5 * (d + np.roll(d, 1, axis=-1))             # per position n: (d_{n-1} + d_n) / 2


def twist(x: np.ndarray, s: np.ndarray, start: int = 10, length: int = 9) -> np.ndarray:
    """Add s * 2 pi to the phase, ramped over positions start..start+length-1 (away from k = 0, pi).

    Each added step is 2 pi / length (0.70 rad), so the discrete winding changes by exactly s when
    the original steps there are small; the values at k = 0 and pi are untouched.
    """
    th = np.arctan2(x[..., 1], x[..., 0])
    ramp = np.clip((np.arange(L) - start + 1) / length, 0, 1)
    th = th + 2 * np.pi * np.asarray(s)[:, None] * ramp
    return np.stack([np.cos(th), np.sin(th)], axis=-1)


def trim_rule(x: np.ndarray, q0: int = 0, q1: int = L // 2) -> np.ndarray:
    return (x[..., q0, 0] * x[..., q1, 0] < 0).astype(int)


def d1():
    params, _ = dataset.parameter_grid(81, -2.0, 2.0)
    we = models.winding_exact("ssh1", params[:, 0], params[:, 1])
    data = {"params": params, "winding_exact": we, "metadata": {"model": "ssh1"}}
    sets = ensembling.split_sets(data, ensembling.PAPER["ssh1"])
    ok = sets["pool"] | sets["test"]
    h = models.bloch_h("ssh1", params[:, 0], params[:, 1], K)
    x = np.zeros((len(params), L, 2))
    x[ok] = normalized(h[ok])
    return params, sets, x


def d2_draw(rng, n: int, J: int):
    c = (rng.normal(size=(n, 2 * J + 1)) + 1j * rng.normal(size=(n, 2 * J + 1))) / np.sqrt(2)
    roots_in = np.array([np.sum(np.abs(np.roots(ci[::-1])) < 1) for ci in c])  # P(z) = sum c_j z^{j+J}
    w = roots_in - J
    kf = 2 * np.pi * np.arange(4096) / 4096
    hf = np.exp(1j * np.outer(np.arange(-J, J + 1), kf))            # (2J+1, 4096)
    af = np.abs(c @ hf)
    relgap = af.min(1) / af.max(1)
    h = c @ np.exp(1j * np.outer(np.arange(-J, J + 1), K))
    return c, w, relgap, h


def d2(rng, per_class: int = 6000, J: int = 2, wvals=range(-2, 3), min_gap: float = 0.02):
    keep_c, keep_w, keep_g, keep_x = [], [], [], []
    counts = {w: 0 for w in wvals}
    while min(counts.values()) < per_class:
        c, w, g, h = d2_draw(rng, 20000, J)
        x = normalized(h)
        good = (g >= min_gap) & (np.round(winding_sum(x)).astype(int) == w)
        for wv in wvals:
            idx = np.flatnonzero(good & (w == wv))[: per_class - counts[wv]]
            counts[wv] += len(idx)
            keep_c.append(c[idx]); keep_w.append(w[idx]); keep_g.append(g[idx]); keep_x.append(x[idx])
    return (np.concatenate(keep_c), np.concatenate(keep_w), np.concatenate(keep_g),
            np.concatenate(keep_x))


# --------------------------------------------------------------------------- Shapley

def shapley_positions(f, x: np.ndarray, bg: np.ndarray, n_perm: int, rng) -> np.ndarray:
    """Permutation (interventional) Shapley values, players = positions; x (n, L, 2) -> (n, L)."""
    n = len(x)
    xr = np.repeat(x, n_perm, axis=0)
    z = bg[rng.integers(len(bg), size=n * n_perm)].copy()
    perms = np.argsort(rng.random((n * n_perm, L)), axis=1)
    phi = np.zeros((n * n_perm, L))
    rows = np.arange(n * n_perm)
    prev = f(z)
    for s in range(L):
        p = perms[:, s]
        z[rows, p] = xr[rows, p]
        cur = f(z)
        phi[rows, p] = cur - prev
        prev = cur
    return phi.reshape(n, n_perm, L).mean(1)


def profile_stats(phi: np.ndarray, x: np.ndarray) -> dict:
    a = np.abs(phi)
    share = a / np.maximum(a.sum(1, keepdims=True), 1e-300)
    rho = np.array([spearmanr(ai, di)[0] if ai.std() > 0 else np.nan for ai, di in zip(a, density(x))])
    return {"share_trim": float(share[:, [0, L // 2]].sum(1).mean()),
            "share_trim_nbhd": float(share[:, [48, 49, 0, 1, 2, 23, 24, 25, 26, 27]].sum(1).mean()),
            "spearman_density_median": float(np.nanmedian(rho)),
            "spearman_density_q25_q75": [float(np.nanquantile(rho, 0.25)), float(np.nanquantile(rho, 0.75))]}


# --------------------------------------------------------------------------- main

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    facts: dict = {}

    params, sets, x1 = d1()
    pool, test, labels, groups = sets["pool"], sets["test"], sets["labels"], sets["groups"]
    ok = pool | test
    facts["D1"] = {"gapped": int(ok.sum()), "pool": int(pool.sum()), "test": int(test.sum()),
                   "rays_pool": int(len(np.unique(groups[pool]))), "rays_test": int(len(np.unique(groups[test]))),
                   "test_relgap_max": sets["test_gap_max"], "pool_relgap_min": sets["pool_gap_min"]}
    distinct = len(np.unique(np.round(x1[ok], 9).reshape(ok.sum(), -1), axis=0))
    facts["D1"]["distinct_inputs"] = int(distinct)
    ws = np.round(winding_sum(x1[ok])).astype(int)
    facts["D1"]["winding_sum_exact"] = float(np.mean(ws == labels[ok]))
    facts["D1"]["trim_rule_exact"] = float(np.mean(trim_rule(x1[ok]) == labels[ok]))
    trim_y = np.abs(x1[ok][:, [0, L // 2], 1]).max()
    facts["D1"]["max_abs_im_at_trim"] = float(trim_y)
    sub = {}
    for q0 in (0, 1, 2):
        for q1 in (23, 24, 25):
            sub[f"q{q0}_q{q1}"] = {"pool": float(np.mean(trim_rule(x1[pool], q0, q1) == labels[pool])),
                                    "test": float(np.mean(trim_rule(x1[test], q0, q1) == labels[test]))}
    facts["D1"]["trim_substitutes"] = sub
    # conflict sets: flip h~(pi) (or h~(0)); T flips, the other 49 positions keep the original W
    flip_pi = x1.copy(); flip_pi[:, L // 2] *= -1
    facts["D1"]["flip_pi"] = {"T_differs_from_W": float(np.mean(trim_rule(flip_pi[ok]) != labels[ok])),
                              "winding_sum_of_flipped_equals_W": float(np.mean(
                                  np.round(winding_sum(flip_pi[ok])).astype(int) == labels[ok])),
                              "winding_sum_of_flipped_equals_T": float(np.mean(
                                  np.round(winding_sum(flip_pi[ok])).astype(int) == trim_rule(flip_pi[ok])))}
    s1 = 1 - 2 * labels[ok]                                   # W = 0 -> +1, W = 1 -> -1: twisted W = 1 - W
    tw = twist(x1[ok], s1)
    facts["D1"]["twist"] = {"winding_sum_equals_1_minus_W": float(np.mean(
                                np.round(winding_sum(tw)).astype(int) == 1 - labels[ok])),
                            "T_unchanged": float(np.mean(trim_rule(tw) == trim_rule(x1[ok]))),
                            "max_abs_change_at_trim": float(np.abs(tw[:, [0, L // 2]] - x1[ok][:, [0, L // 2]]).max())}

    c2, w2, g2, x2 = d2(rng)
    facts["D2"] = {"n": int(len(w2)), "W_counts": {int(w): int((w2 == w).sum()) for w in np.unique(w2)},
                   "relgap_min": float(g2.min()), "relgap_median": float(np.median(g2)),
                   "winding_sum_equals_root_count": float(np.mean(np.round(winding_sum(x2)).astype(int) == w2))}
    m01 = (w2 == 0) | (w2 == 1)
    facts["D2"]["trim_rule_agreement_on_W01"] = float(np.mean(trim_rule(x2[m01]) == w2[m01]))
    s2 = np.where(w2 > 0, -1, 1)
    tw2 = twist(x2, s2)
    facts["D2"]["twist_winding_sum_equals_W_plus_s"] = float(np.mean(np.round(winding_sum(tw2)).astype(int) == w2 + s2))
    facts["D2"]["trim_conflict_fraction_on_W01"] = float(np.mean(trim_rule(x2[m01]) != w2[m01]))
    rng3 = np.random.default_rng(1)
    c3, w3, g3, h3 = d2_draw(rng3, 40000, 3)
    x3 = normalized(h3)
    good3 = (g3 >= 0.02) & (np.abs(w3) == 3) & (np.round(winding_sum(x3)).astype(int) == w3)
    facts["D2"]["extrapolation_J3_absW3_available"] = int(good3.sum())

    # ideal-rule attributions (no learner)
    f_T = lambda z: (z[:, 0, 0] * z[:, L // 2, 0] < 0).astype(float)  # noqa: E731
    f_W = lambda z: winding_sum(z)  # noqa: E731
    ip = rng.choice(np.flatnonzero(pool), 300, replace=False)
    it = rng.choice(np.flatnonzero(test), 300, replace=False)
    bg1 = x1[rng.choice(np.flatnonzero(pool), 200, replace=False)]
    ideal = {}
    for name, f in (("f_T", f_T), ("f_W", f_W)):
        for sname, idx in (("pool", ip), ("test", it)):
            phi = shapley_positions(f, x1[idx], bg1, 32, rng)
            ideal[f"D1_{name}_{sname}"] = profile_stats(phi, x1[idx])
    i2 = rng.choice(len(w2), 300, replace=False)
    bg2 = x2[rng.choice(len(w2), 200, replace=False)]
    for name, f in (("f_T", f_T), ("f_W", f_W)):
        phi = shapley_positions(f, x2[i2], bg2, 32, rng)
        ideal[f"D2_{name}"] = profile_stats(phi, x2[i2])
    # the gradient of f_W: piecewise constant, so zero; check by finite differences off wraps
    eps = 1e-6
    z = x2[i2[:50]].copy()
    gnorm = []
    for n in range(L):
        for ch in range(2):
            zp = z.copy(); zp[:, n, ch] += eps
            gnorm.append(np.abs(f_W(zp) - f_W(z)) / eps)
    ideal["D2_f_W_finite_difference_gradient_max"] = float(np.max(gnorm))
    facts["ideal_rule_attributions"] = ideal

    np.savez_compressed(OUT / "facts_data.npz", d2_c=c2, d2_w=w2, d2_relgap=g2,
                        d3_c=c3[good3], d3_w=w3[good3], d3_relgap=g3[good3])
    (OUT / "facts.json").write_text(json.dumps(facts, indent=1))
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
