"""E13d facts (no learner): the parity selection rule on QWZ projector rows at L = 12, before registration.

Computes, on the 81 x 81 grid of E13a (m in [-3, 3], t in [-2, 2]) at L = 12, the rows of site 0 of the
ground-state projector, P(0 o, delta o') for all 144 displacements (8 reals per delta: Re, Im of the 2 x 2
block), and:
  - the map identities of the QWZ parity selection rule (paper Sec. VII), (m) of checks/t7_addendum_checks.py, at L = 12;
  - the class of each feature under the two C-flipping maps B: (m, t) -> (m, -t) and C': (m, t) -> (-m, t)
    (invariant under B, under C', both, or neither = sign-carrying), against the addendum's parity rule;
  - data properties of the sign task (C = +1 vs -1): the best single-feature sign agreement in each class,
    and the best sign agreement of a product f g of two individually blind features (one B-invariant,
    one C'-invariant), to show whether the union of blind features carries the sign.
Writes data/e13d/P_L12.npz (features, labels, relative gaps) and results/e13d/facts.json.

    uv run experiments/e13d_facts.py
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sshgauge import models  # noqa: E402

L = 12
NG = 81
MS = np.linspace(-3, 3, NG)
TS = np.linspace(-2, 2, NG)
XS = np.arange(L * L) % L
YS = np.arange(L * L) // L
DX = ((XS + L // 2) % L) - L // 2
DY = ((YS + L // 2) % L) - L // 2


def blocks(m, t):
    """P(0 o, delta o') as (L*L, 2, 2) complex: [delta, o, o']."""
    E, V = np.linalg.eigh(models.qwz_hamiltonian(m, t, L))
    occ = V[:, E < 0]
    return (occ[:2] @ occ.conj().T).reshape(2, L * L, 2).transpose(1, 0, 2)


def row(i):
    return np.array([blocks(MS[i], t) for t in TS])


def features(b):
    """(..., L*L, 2, 2) complex -> (..., L*L * 8) reals ordered [delta, re/im, o, o']."""
    return np.stack([b.real, b.imag], -3).reshape(*b.shape[:-3], -1)


def main():
    t0 = time.time()
    # map identities at a generic point
    m, t = 0.83, 0.37
    p, pm, pt = blocks(m, t), blocks(-m, t), blocks(m, -t)
    sxy, sy = ((-1.0) ** (XS + YS))[:, None, None], ((-1.0) ** YS)[:, None, None]
    d0 = np.zeros_like(p)
    d0[0] = np.eye(2)
    ident = {"B: P_d(m,-t) = (-1)^dy P_d^T": float(np.abs(pt - sy * p.transpose(0, 2, 1)).max()),
             "C': P_d(-m,t) = (-1)^(dx+dy) (delta_d0 - P_d)": float(np.abs(pm - sxy * (d0 - p)).max())}
    with ProcessPoolExecutor(4) as ex:
        B = np.array(list(ex.map(row, range(NG))))  # (NG_m, NG_t, L*L, 2, 2)
    F = features(B)  # (NG, NG, 1152)
    C = models.chern(MS[:, None] * np.ones((1, NG)), np.ones((NG, 1)) * TS[None, :])
    gap = models.relative_gap("qwz", MS[:, None] * np.ones((1, NG)), np.ones((NG, 1)) * TS[None, :])
    # feature classes, from the grid itself (the grid is symmetric under both maps)
    FB, FC = F[:, ::-1], F[::-1, :]  # f(m, -t), f(-m, t)
    ok = np.isfinite(C) & np.isfinite(C[:, ::-1]) & np.isfinite(C[::-1, :])
    scale = np.abs(F[ok]).max(0)
    const = F[ok].std(0) < 1e-12
    invB = np.abs(FB - F)[ok].max(0) <= 1e-9 * np.maximum(scale, 1)
    invC = np.abs(FC - F)[ok].max(0) <= 1e-9 * np.maximum(scale, 1)
    carrier = ~invB & ~invC & ~const
    # parity class of each feature's displacement and component
    nd = L * L
    dxf, dyf = np.repeat(DX, 8), np.repeat(DY, 8)
    comp = np.tile(np.array([f"{ri} P_{o}{p_}" for ri in ("Re", "Im") for o in "ab" for p_ in "ab"]), nd)
    both_odd = (dxf % 2 == 1) & (dyf % 2 == 1)
    both_even_y = (dxf % 2 == 0) & (dyf % 2 == 0) & (dyf != 0)
    rule_carrier = (both_odd & np.isin(comp, ["Re P_aa", "Re P_bb", "Im P_ab", "Im P_ba"])) | \
                   (both_even_y & np.isin(comp, ["Re P_ab", "Re P_ba"]))
    # sign task data
    sgn = (C > 0) & ok
    nz = ok & (C != 0)
    y = (C[nz] > 0).astype(int)
    X = F[nz]

    def best_single(mask):
        if not mask.any():
            return None
        s = np.sign(X[:, mask])
        agree = np.maximum(((s > 0) == y[:, None]).mean(0), ((s < 0) == y[:, None]).mean(0))
        return float(agree.max())

    oB, oC = invB & ~invC & ~const, invC & ~invB & ~const
    # best product of one B-only and one C'-only feature, at displacements up to 2
    near = (np.abs(dxf) <= 2) & (np.abs(dyf) <= 2)
    ib, ic = np.flatnonzero(oB & near), np.flatnonzero(oC & near)
    prod = (X[:, ib][:, :, None] * X[:, ic][:, None, :]).reshape(len(X), -1)
    s = np.sign(prod)
    agree = np.maximum(((s > 0) == y[:, None]).mean(0), ((s < 0) == y[:, None]).mean(0))
    fam = lambda msk: {"n": int(msk.sum()), "share_of_nonconstant": float(msk.sum() / (~const).sum())}  # noqa: E731
    facts = {
        "L": L, "grid": [NG, NG], "map_identities_max_error": ident,
        "labels": {str(c): int((C == c).sum()) for c in (-1, 0, 1)}, "undefined": int((~np.isfinite(C)).sum()),
        "sign_task_points": int(nz.sum()),
        "features": int(F.shape[-1]), "constant": int(const.sum()),
        "classes": {"B_invariant_only": fam(oB), "Cprime_invariant_only": fam(oC),
                    "both_invariant": fam(invB & invC & ~const), "sign_carrying": fam(carrier)},
        "rule_vs_empirical_carriers": {"rule_and_empirical": int((rule_carrier & carrier).sum()),
                                       "empirical_not_rule": int((carrier & ~rule_carrier).sum()),
                                       "rule_not_empirical": int((rule_carrier & ~carrier & ~const).sum())},
        "carriers_at_diagonal_(+-1,+-1)": int((carrier & (np.abs(dxf) == 1) & (np.abs(dyf) == 1)).sum()),
        "best_single_feature_sign_agreement": {"sign_carrying": best_single(carrier), "B_only": best_single(oB),
                                               "Cprime_only": best_single(oC),
                                               "both_invariant": best_single(invB & invC & ~const)},
        "best_product_B_only_x_Cprime_only_sign_agreement": float(agree.max()),
        "products_above_0.9": int((agree > 0.9).sum()), "products_tested": int(len(agree)),
        "relgap_quantiles_sign_task": np.quantile(gap[nz], [0.05, 0.15, 0.5]).tolist(),
        "seconds": round(time.time() - t0, 1),
    }
    (ROOT / "data" / "e13d").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ROOT / "data" / "e13d" / "P_L12.npz", F=F.astype(np.float64), C=C, relgap=gap,
                        m=MS, t=TS, const=const, invB=invB, invC=invC, carrier=carrier, dx=dxf, dy=dyf, comp=comp)
    (ROOT / "results" / "e13d").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "e13d" / "facts.json").write_text(json.dumps(facts, indent=1))
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
