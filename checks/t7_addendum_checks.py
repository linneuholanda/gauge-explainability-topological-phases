"""Numerical checks of the QWZ parity selection rule and map identities (paper Sec. VII).

(j) one-parameter dependence: a degenerate block of H(m, t) (energies and projector) depends on
    (m, t) only through A = m + t cos ky of its momenta; horizontal tangents d_t = cos ky d_m.
(k) X parity maps in the plane-wave gauge anchored at site 0, orbital a (gauges.plane_wave):
    lower band at (m, t), k  ->  upper band at (-m, -t), k + (pi, 0): orbital-a amplitudes x (-1)^x;
    any band at (m, t), k    ->  same band at (m, -t), k + (0, pi):   orbital-a amplitudes x (-1)^y;
    periodic and twisted (uniform gauge) boundaries.
(l) consequences on the E13a dataset (plane_wave site 0, whole gapped grid): class means of the
    orbital-a features: x odd -> 0 in every class; x, y even -> equal for C = +1 and -1;
    x even, y odd -> opposite for C = +1 and -1, and 0 for C = 0.
(m) P parity maps: P_d(m, -t) = (-1)^dy P_d(m, t)^T and P_d(-m, t) = (-1)^(dx+dy) (delta_d0 - P_d(m, t)).
(n) consequences on the E13a projector blocks: which P features change sign between C = +1 and -1;
    and the E13a tree profiles (X sites by parity, P displacements by class), for comparison.

Run: uv run checks/t7_addendum_checks.py   (about 3 min; (l) reads 4 GB memory-mapped)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sshgauge import dataset, gauges, models, naming  # noqa: E402

L = 10
N = 2 * L * L
XS = np.arange(L * L) % L  # site index x + L y
YS = np.arange(L * L) // L
TW = np.pi * np.array([0.5, 1 / 3])


def eig(m, t, theta=None):
    kw = {"boundary": "twisted", "theta": theta} if theta is not None else {}
    E, V = np.linalg.eigh(models.qwz_hamiltonian(m, t, L, **kw))
    return E, V


def blocks(E, tol=1e-8):
    cut = np.flatnonzero(np.diff(E) > tol) + 1
    return np.split(np.arange(len(E)), cut)


def plane_wave(m, t, theta=None):
    E, V = eig(m, t, theta)
    W = gauges.gauge_one(E, V.T, "plane_wave", n_cells=L, param=0)
    return E, W  # rows


def momenta(W):
    px, py = gauges.translation_permutations(L)
    ex = np.einsum("ij,ij->i", W.conj(), W[:, px])
    ey = np.einsum("ij,ij->i", W.conj(), W[:, py])
    return np.angle(ex), np.angle(ey)


def check_j():
    rng = np.random.default_rng(1)
    py = gauges.translation_permutations(L)[1]
    worst_e = worst_p = worst_tan = 0.0
    for _ in range(3):
        m, t = rng.uniform(-2.5, 2.5), rng.uniform(-1.8, 1.8)
        E, V = eig(m, t)
        for b in blocks(E):
            v = V[:, b]
            Pb = v @ v.conj().T
            cy = float(np.real(np.einsum("ij,ij->", v.conj(), v[py])) / len(b))  # <cos ky> over the block
            for eps in (0.05, -0.11):
                E2, V2 = eig(m - eps * cy, t + eps)
                j = np.flatnonzero(np.abs(E2 - E[b[0]]) < 1e-8)
                if len(j) != len(b):
                    worst_e = np.inf
                    continue
                worst_p = max(worst_p, float(np.abs(V2[:, j] @ V2[:, j].conj().T - Pb).max()))
            # horizontal tangents by finite differences of the block projector
            h = 1e-5
            def proj(mm, tt):
                E3, V3 = eig(mm, tt)
                j = np.argsort(np.abs(E3 - E[b[0]]))[:len(b)]
                return V3[:, j] @ V3[:, j].conj().T
            dm = (proj(m + h, t) - proj(m - h, t)) / (2 * h)
            dt = (proj(m, t + h) - proj(m, t - h)) / (2 * h)
            worst_tan = max(worst_tan, float(np.abs(dt - cy * dm).max()))
    print(f"(j) block at (m - eps cos ky, t + eps) = block at (m, t): energies matched {worst_e == 0}, "
          f"max projector difference {worst_p:.1e}; max |d_t P - cos ky d_m P| {worst_tan:.1e} (finite differences)")


def match(fa, fb):
    """max over rows of fa of the distance to the nearest row of fb."""
    d = np.abs(fa[:, None, :] - fb[None, :, :]).max(-1)
    return float(d.min(1).max())


def check_k():
    sx, sy = (-1.0) ** XS, (-1.0) ** YS
    rng = np.random.default_rng(2)
    for theta, name in ((None, "periodic"), (TW, "twisted (pi/2, pi/3)")):
        res = {"x_map": 0.0, "y_map": 0.0, "x_map_with_(-1)^y": 0.0}
        for _ in range(2):
            m, t = rng.uniform(0.2, 2.5), rng.uniform(0.2, 1.8)
            E, W = plane_wave(m, t, theta)
            Em, Wm = plane_wave(-m, -t, theta)
            Et, Wt = plane_wave(m, -t, theta)
            fa, fm, ft = W[:, ::2], Wm[:, ::2], Wt[:, ::2]
            low, up = E < 0, Em > 0
            res["x_map"] = max(res["x_map"], match(fa[low] * sx, fm[up]))
            res["y_map"] = max(res["y_map"], match(fa * sy, ft))
            res["x_map_with_(-1)^y"] = max(res["x_map_with_(-1)^y"], match(fa[low] * sy, fm[up]))
        print(f"(k) {name}: orbital-a amplitudes, nearest-row distance: (m,t)->(-m,-t) with (-1)^x {res['x_map']:.1e}; "
              f"(m,t)->(m,-t) with (-1)^y {res['y_map']:.1e}; control, (-m,-t) with (-1)^y {res['x_map_with_(-1)^y']:.2f}")


def check_l():
    d = dataset.load(naming.DATA_DIR / (naming.base_name("qwz") + "__plane_wave_site0"))
    lab = np.asarray(d["winding_exact"])
    ok = np.isfinite(lab)
    vec = d["eigenvectors"]
    sums = {c: np.zeros(2 * L * L) for c in (-1, 0, 1)}
    cnt = {c: 0 for c in (-1, 0, 1)}
    idx = np.flatnonzero(ok)
    for s in range(0, len(idx), 200):
        h = idx[s:s + 200]
        a = np.asarray(vec[h])[:, :, ::2]  # orbital a, (n, 200, 100)
        f = np.concatenate([a.real, a.imag], -1).sum(1)  # (n, 200)
        for c in (-1, 0, 1):
            sel = lab[h] == c
            sums[c] += f[sel].sum(0)
            cnt[c] += int(sel.sum()) * N
    mu = {c: sums[c] / cnt[c] for c in sums}
    site = np.tile(np.arange(L * L), 2)
    xo, ye = XS[site] % 2 == 1, YS[site] % 2 == 0
    scale = max(np.abs(v).max() for v in mu.values())
    out = {
        "x_odd: max |mean| over classes": max(np.abs(mu[c][xo]).max() for c in mu),
        "x,y even: max |mu(+1) - mu(-1)|": np.abs(mu[1] - mu[-1])[~xo & ye].max(),
        "x even, y odd: max |mu(+1) + mu(-1)|": np.abs(mu[1] + mu[-1])[~xo & ~ye].max(),
        "x even, y odd: max |mu(0)|": np.abs(mu[0][~xo & ~ye]).max(),
        "x even, y odd: max |mu(+1)|": np.abs(mu[1][~xo & ~ye]).max(),
        "x,y even: max |mu(+1) - mu(0)|": np.abs(mu[1] - mu[0])[~xo & ye].max(),
    }
    print(f"(l) E13a plane_wave site 0, {ok.sum()} gapped Hamiltonians, orbital-a class means (largest |mean| {scale:.1e}):")
    for k, v in out.items():
        print(f"      {k}: {v:.1e}")


def proj_blocks(m, t):
    E, V = eig(m, t)
    occ = V[:, E < 0]
    return (occ[:2] @ occ.conj().T).reshape(2, L * L, 2).transpose(1, 0, 2)  # [delta, a, b] = P(0a, delta b)


def check_m():
    m, t = 0.83, 0.37
    p, pm, pt = proj_blocks(m, t), proj_blocks(-m, t), proj_blocks(m, -t)
    sxy, sy = ((-1.0) ** (XS + YS))[:, None, None], ((-1.0) ** YS)[:, None, None]
    delta0 = np.zeros_like(p)
    delta0[0] = np.eye(2)
    e_t = np.abs(pt - sy * p.transpose(0, 2, 1)).max()
    e_m = np.abs(pm - sxy * (delta0 - p)).max()
    print(f"(m) P_d(m,-t) = (-1)^dy P_d^T: {e_t:.1e}; P_d(-m,t) = (-1)^(dx+dy) (delta_d0 - P_d): {e_m:.1e}")


def check_n():
    blk = np.load(ROOT / "data" / "e13_cache" / "projector_blocks.npy", mmap_mode="r")  # (n, 2, 200)
    d = dataset.load(naming.DATA_DIR / naming.base_name("qwz"))
    lab = np.asarray(d["winding_exact"])
    ok = np.isfinite(lab)
    f = {c: np.zeros((2, 2, L * L, 2)) for c in (-1, 0, 1)}  # [re/im, row a/b, delta, col a/b]
    for c in f:
        b = np.asarray(blk[ok & (lab == c)]).reshape(-1, 2, L * L, 2)
        f[c] = np.stack([b.real.mean(0), b.imag.mean(0)])
    flip = np.abs(f[1] - f[-1])  # nonzero where the mean changes with the sign of C
    same = np.abs(f[1] + f[-1])  # zero where mu(+1) = -mu(-1)
    sign_carrier = (flip > 1e-6) & (flip > 1e3 * same)
    names = ["Re", "Im"]
    orb = "ab"
    print("(n) E13a projector rows of site 0: class means with mu(+1) = -mu(-1) != 0 (sign-carrying), by displacement:")
    for di in np.argsort(np.hypot(((XS + L // 2) % L) - L // 2, ((YS + L // 2) % L) - L // 2)):
        dx, dy = ((XS[di] + L // 2) % L) - L // 2, ((YS[di] + L // 2) % L) - L // 2
        if max(abs(dx), abs(dy)) > 2:
            continue
        comps = [f"{names[r]} P_{orb[i]}{orb[j]}" for r in range(2) for i in range(2) for j in range(2)
                 if sign_carrier[r, i, di, j]]
        print(f"      delta = ({dx:+d}, {dy:+d}): {', '.join(comps) if comps else '-'}")
    viol = 0
    for r in range(2):
        for i in range(2):
            for j in range(2):
                for di in range(L * L):
                    if not sign_carrier[r, i, di, j]:
                        continue
                    dx, dy = XS[di] % 2, YS[di] % 2
                    viol += not ((dx == 1 and dy == 1) or (dx == 0 and dy == 0))
    print(f"      sign-carrying features off the two parity classes (dx, dy both odd or both even): {viol}")
    # E13a profiles for comparison
    inv = json.loads((ROOT / "results" / "e13" / "inv.json").read_text())
    for ln in ("tree", "forest"):
        prof = np.mean([r["P_profiles"]["impurity"][ln] for r in inv["rounds"]], 0)
        both_odd = (XS % 2 == 1) & (YS % 2 == 1)
        both_even = (XS % 2 == 0) & (YS % 2 == 0)
        diag = np.isin(np.arange(L * L), [1 + L, (L - 1) + L, 1 + (L - 1) * L, (L - 1) + (L - 1) * L])
        print(f"      E13a P {ln} impurity: (+-1, +-1) {prof[diag].sum():.3f}; dx, dy both odd {prof[both_odd].sum():.3f}; "
              f"both even {prof[both_even].sum():.3f}; mixed parity {prof[~both_odd & ~both_even].sum():.3f} (uniform 0.25 / 0.25 / 0.50)")
    for g in ("plane_wave0", "plane_wave0_phase", "random_rotation"):
        x = json.loads((ROOT / "results" / "e13" / f"x_{g}.json").read_text())
        for m in ("impurity", "shap_path"):
            prof = np.mean([r["profiles"][m]["tree"] for r in x["rounds"]], 0)
            print(f"      E13a X {g} tree {m}: x odd {prof[XS % 2 == 1].sum():.3f}; x even y odd "
                  f"{prof[(XS % 2 == 0) & (YS % 2 == 1)].sum():.3f}; x, y even {prof[(XS % 2 == 0) & (YS % 2 == 0)].sum():.3f} "
                  "(uniform 0.50 / 0.25 / 0.25)")


def main():
    check_j()
    check_k()
    check_m()
    check_l()
    check_n()


if __name__ == "__main__":
    main()
