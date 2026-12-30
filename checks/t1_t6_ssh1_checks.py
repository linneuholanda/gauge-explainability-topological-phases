"""Numerical checks of the closed forms for clean and disordered SSH-1 (paper Secs. II, IV, V and Appendix B).

Conventions of sshgauge/models.py: sites A_0, B_0, A_1, ...; t1 on A_n-B_n, t2 on
A_n-B_{n+1}; h(k) = t1 + t2 e^{ik} = |h| e^{i phi}. Each item prints a maximal deviation
(should be at rounding level) or a count (should match the stated value). Items are
labelled (a), (b), ... in the output.

Run: uv run checks/t1_t6_ssh1_checks.py   (about 1 min, one core)
"""

import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sshgauge import features, gauges, models  # noqa: E402


def ham(t1, t2, L, boundary="periodic", w=None, delta=0.0):
    return models.real_space_hamiltonian("ssh1", t1, t2, L, boundary, w, delta)


def phi(t1, t2, k):
    return np.angle(t1 + t2 * np.exp(1j * k))


def eig_desc(h):
    """Eigenvalues descending, eigenvectors as rows (the dataset convention)."""
    e, v = np.linalg.eigh(h)
    return e[::-1], v[:, ::-1].T


def wavenumber(e, t1, t2, L):
    """q in 0..L/2 with |h(2 pi q / L)| = |e| (unique for t1 t2 != 0)."""
    qs = np.arange(L // 2 + 1)
    return int(qs[np.argmin(np.abs(np.abs(t1 + t2 * np.exp(2j * np.pi * qs / L)) - abs(e)))])


def standing_beta(v, k, L):
    """beta with sqrt(L) v_A(n) = cos(kn + beta) (k != 0, pi)."""
    a, n = v[0::2], np.arange(L)
    return np.arctan2(-2 / np.sqrt(L) * a @ np.sin(k * n), 2 / np.sqrt(L) * a @ np.cos(k * n))


def standing(k, beta, eps, ph, L):
    n, v = np.arange(L), np.empty(2 * L)
    v[0::2], v[1::2] = np.cos(k * n + beta), eps * np.cos(k * n + beta - ph)
    return v / np.sqrt(L)


def wrap(x, period):
    return (x + period / 2) % period - period / 2


def main():
    rng = np.random.default_rng(1)
    L = 50
    pts = [(0.7, 1.3), (1.3, 0.7), (-0.4, 1.1), (1.2, -0.5), (-1.5, -0.6), (0.9, 1.05)]

    # (a) spectrum, phi', winding integral
    err = 0.0
    for t1, t2 in pts:
        ks = 2 * np.pi * np.arange(L) / L
        hk = np.abs(t1 + t2 * np.exp(1j * ks))
        err = max(err, np.abs(np.sort(np.linalg.eigvalsh(ham(t1, t2, L))) - np.sort(np.r_[hk, -hk])).max())
    print("(a) spectrum = +-|h(k)|, max error:", f"{err:.1e}")
    kk = np.linspace(0, 2 * np.pi, 200001)
    err_d = err_w = 0.0
    for t1, t2 in pts:
        ph = np.unwrap(phi(t1, t2, kk))
        h2 = t1**2 + t2**2 + 2 * t1 * t2 * np.cos(kk)
        dphi = t2 * (t2 + t1 * np.cos(kk)) / h2
        err_d = max(err_d, np.abs(np.gradient(ph, kk) - dphi)[1:-1].max())
        W = 0.5 + 0.5 * np.sign(t2**2 - t1**2)
        err_w = max(err_w, abs((ph[-1] - ph[0]) / (2 * np.pi) - W), abs(W - models.winding_exact("ssh1", t1, t2)))
    print("(a) phi'(k) = t2 (t2 + t1 cos k) / |h|^2, max error:", f"{err_d:.1e}",
          "| W = 1/2 + sgn(t2^2 - t1^2)/2 vs unwrapped phase and winding_exact:", f"{err_w:.1e}")

    # (b) degeneracy structure
    def sizes(h, tol=1e-8):
        return gauges.degenerate_blocks(np.linalg.eigvalsh(h), tol)
    s = sizes(ham(0.7, 1.3, L))
    cnt = np.bincount([b.stop - b.start for b in s])
    s0 = sizes(ham(0.0, 1.3, L))
    print("(b) cluster sizes, generic (count of size 1, 2):", cnt[1:].tolist(),
          "| flat band t1 = 0:", sorted({b.stop - b.start for b in s0}))
    sodd = sizes(ham(0.7, 1.3, 51))
    print("(b) odd L = 51 (count of size 1, 2):", np.bincount([b.stop - b.start for b in sodd])[1:].tolist())

    # (c) every solver eigenvector is a standing wave, eq. (standing); fitted beta, eps from E
    err = 0.0
    for t1, t2 in pts:
        E, V = eig_desc(ham(t1, t2, L))
        for e, v in zip(E, V):
            q = wavenumber(e, t1, t2, L)
            if q in (0, L // 2):
                continue
            k = 2 * np.pi * q / L
            b = standing_beta(v, k, L)
            err = max(err, np.abs(v - standing(k, b, np.sign(e), phi(t1, t2, k), L)).max())
    print("(c) solver eigenvectors = standing waves cos(kn+beta), eps cos(kn+beta-phi), max error:", f"{err:.1e}")
    e0 = []
    for t1, t2 in pts:
        E, V = eig_desc(ham(t1, t2, L))
        for e, v in zip(E, V):
            q = wavenumber(e, t1, t2, L)
            if q in (0, L // 2):
                k, ph = np.pi * (q > 0), phi(t1, t2, np.pi * (q > 0))
                n = np.arange(L)
                ref = np.empty(2 * L)
                ref[0::2], ref[1::2] = np.cos(k * n), np.sign(e) * np.cos(k * n - ph)
                ref /= np.sqrt(2 * L)
                e0.append(min(np.abs(v - ref).max(), np.abs(v + ref).max()))
    print("(c) k = 0, pi states = (1, eps e^{-i phi}) e^{ikn} / sqrt(2L) up to sign, max error:", f"{max(e0):.1e}")

    # (d) translations: shift by m cells gives beta - k m; antipodal copy (-1)^q in any gauge
    t1, t2 = 0.7, 1.3
    E, V = eig_desc(ham(t1, t2, L))
    err = 0.0
    for e, v in zip(E, V):
        q = wavenumber(e, t1, t2, L)
        if q in (0, L // 2):
            continue
        k = 2 * np.pi * q / L
        for m in (1, 7, 13):
            vs = np.roll(v, 2 * m)  # gauges.gauge_one "shift": v'(n) = v(n - m)
            err = max(err, abs(wrap(standing_beta(vs, k, L) - (standing_beta(v, k, L) - k * m), 2 * np.pi)))
    print("(d) shift by m cells: beta -> beta - k m, max error:", f"{err:.1e}")
    Vr = gauges.gauge_one(E, V, "random_rotation", n_cells=L, rng=rng)
    err = 0.0
    for e, v in zip(E, Vr):
        q = wavenumber(e, t1, t2, L)
        err = max(err, np.abs(np.roll(v, -L) - (-1) ** q * v).max())
    print("(d) v(n + L/2) = (-1)^q v(n), all eigenvectors after a random rotation, max error:", f"{err:.1e}")

    # (e) inversion commutes with H; parity gauge = beta = phi/2 - k c + j pi/2, positive at A_c
    err_c = err_p = 0.0
    for c in (0, 10, 37):
        perm = gauges.inversion_permutation(L, c)
        for t1, t2 in pts:
            h = ham(t1, t2, L)
            err_c = max(err_c, np.abs(h[np.ix_(perm, perm)] - h).max())
            E, V = eig_desc(h)
            Vp = gauges.gauge_one(E, V, "parity", n_cells=L, param=c)
            for e, v in zip(E, Vp):
                q = wavenumber(e, t1, t2, L)
                if q in (0, L // 2):
                    continue
                k, ph = 2 * np.pi * q / L, phi(t1, t2, 2 * np.pi * q / L)
                best = min(np.abs(v - standing(k, ph / 2 - k * c + j * np.pi / 2, np.sign(e), ph, L)).max()
                           for j in range(4))
                err_p = max(err_p, best)
                assert v[2 * c] > -1e-12
    print("(e) [P_c, H] = 0, max:", f"{err_c:.1e}",
          "| parity-gauge vectors = standing waves with beta = phi/2 - kc + j pi/2, max error:", f"{err_p:.1e}")

    # (f) anchor gauge at A_{n0}: beta_1 = -k n0, beta_2 = -k n0 + sgn(eps sin phi) pi/2
    err = 0.0
    for n0 in (0, 3):
        for t1, t2 in pts:
            E, V = eig_desc(ham(t1, t2, L))
            Va = gauges.gauge_one(E, V, "anchor", n_cells=L, param=2 * n0)
            blocks = gauges.degenerate_blocks(E, 1e-8)
            for b in blocks:
                if b.stop - b.start != 2:
                    continue
                e = E[b.start]
                q = wavenumber(e, t1, t2, L)
                k, ph = 2 * np.pi * q / L, phi(t1, t2, 2 * np.pi * q / L)
                v1, v2 = Va[b.start], Va[b.start + 1]
                r1 = standing(k, -k * n0, np.sign(e), ph, L)
                r2 = standing(k, -k * n0 + np.sign(np.sign(e) * np.sin(ph)) * np.pi / 2, np.sign(e), ph, L)
                err = max(err, np.abs(v1 - r1).max(), np.abs(v2 - r2).max())
    print("(f) anchor gauge at A_n0: beta_1 = -k n0, beta_2 = beta_1 + sgn(eps sin phi) pi/2, max error:", f"{err:.1e}")

    # (g) bilinears, ratio, |q| > |p| rule, t1 p + t2 q = E
    err_i = err_r = err_e = 0.0
    bad_rule = bad_q = 0
    n_vec = 0
    for t1, t2 in pts + [tuple(rng.uniform(-2, 2, 2)) for _ in range(40)]:
        E, V = eig_desc(ham(t1, t2, L))
        V = gauges.gauge_one(E, V, "random_rotation", n_cells=L, rng=rng)
        inv = features.bilinear_invariants(V)
        W = models.winding_exact("ssh1", t1, t2)
        for e, (c, p, q_) in zip(E, inv):
            qq = wavenumber(e, t1, t2, L)
            if qq in (0, L // 2):
                continue
            k, ph, eps = 2 * np.pi * qq / L, phi(t1, t2, 2 * np.pi * qq / L), np.sign(e)
            err_i = max(err_i, abs(c - np.cos(k)), abs(p - eps * np.cos(ph)), abs(q_ - eps * np.cos(k - ph)))
            err_r = max(err_r, abs((q_ - c * p) / (p - c * q_) - t2 / t1))
            err_e = max(err_e, abs(t1 * p + t2 * q_ - e))
            bad_rule += features.invariant_rule(np.array([c, p, q_])) != W
            bad_q += int(abs(q_) > abs(p)) != W
            n_vec += 1
    print("(g) (c, p, q) = (cos k, eps cos phi, eps cos(k - phi)), max error:", f"{err_i:.1e}",
          "| t2/t1 = (q - cp)/(p - cq):", f"{err_r:.1e}", "| t1 p + t2 q = E:", f"{err_e:.1e}")
    print(f"(g) rule |q - cp| > |p - cq| wrong on {bad_rule}, rule |q| > |p| wrong on {bad_q}, of {n_vec} eigenvectors (k != 0, pi)")

    # (g2) local exact rule from the eigen-equation on A_{n-1}, B_n, A_n, B_{n+1};
    #      denominator = (eps/L) sin(2x - phi) sin k with x = kn + beta
    err_l = err_den = 0.0
    n_used = 0
    for t1, t2 in pts:
        E, V = eig_desc(ham(t1, t2, L))
        V = gauges.gauge_one(E, V, "random_rotation", n_cells=L, rng=rng)
        for e, v in zip(E, V):
            qq = wavenumber(e, t1, t2, L)
            if qq in (0, L // 2):
                continue
            k, ph, eps = 2 * np.pi * qq / L, phi(t1, t2, 2 * np.pi * qq / L), np.sign(e)
            beta = standing_beta(v, k, L)
            a, b = v[0::2], v[1::2]
            for n in range(L):
                den = a[n] * a[n - 1] - b[n] * b[(n + 1) % L]
                x = k * n + beta
                err_den = max(err_den, abs(b[n] * a[n - 1] - b[(n + 1) % L] * a[n]
                                           - eps / L * np.sin(2 * x - ph) * np.sin(k)))
                if abs(np.sin(2 * x - ph)) > 0.1:
                    err_l = max(err_l, abs((b[n] ** 2 - a[n] ** 2) / den - t2 / t1))
                    n_used += 1
    print("(g2) local rule t2/t1 = (b_n^2 - a_n^2)/(a_n a_{n-1} - b_n b_{n+1}), max error:", f"{err_l:.1e}",
          f"({n_used} cells with |sin(2x - phi)| > 0.1) | b_n a_(n-1) - b_(n+1) a_n = (eps/L) sin(2x-phi) sin k:",
          f"{err_den:.1e}")

    # (g3) invariant margin near the boundary: m = (|q| - |p|)/(|q| + |p|) ~ (x/2) tan^2(k/2), x = ln|t2/t1|
    xs, worst = 1e-5, 0.0
    for k in np.linspace(0.1, 0.8 * np.pi, 30):
        ph = phi(1.0, np.exp(xs), k)
        p, q_ = np.cos(ph), np.cos(k - ph)
        m = (abs(q_) - abs(p)) / (abs(q_) + abs(p))
        worst = max(worst, abs(m / (xs / 2 * np.tan(k / 2) ** 2) - 1))
    print("(g3) margin = (x/2) tan^2(k/2) + O(x^2) at t1 t2 > 0, relative error at x = 1e-5:", f"{worst:.1e}")

    # (h) numpy-like gauge (beta in {0, pi/2}, random signs): the triple (A_0, B_0, B_1) decides W;
    #     the antipodal triple (A_{L/2}, B_{L/2}, B_{L/2+1}) is a copy
    bad = bad_anti = n_vec = 0
    for t1, t2 in [tuple(rng.uniform(-2, 2, 2)) for _ in range(40)]:
        if abs(abs(t1) - abs(t2)) < 1e-3:
            continue
        W = models.winding_exact("ssh1", t1, t2)
        for q in range(1, L // 2):
            k, ph = 2 * np.pi * q / L, phi(t1, t2, 2 * np.pi * q / L)
            for eps in (1, -1):
                for beta in (0.0, np.pi / 2):
                    v = rng.choice([-1, 1]) * standing(k, beta, eps, ph, L)
                    for off, counter in ((0, "bad"), (L // 2, "bad_anti")):
                        a0, b0, b1 = v[2 * off], v[2 * off + 1], v[2 * off + 3]
                        pred = int(abs(b1) > abs(b0)) if abs(a0) > 1e-9 else int(abs(b0) > abs(b1))
                        if counter == "bad":
                            bad += pred != W
                        else:
                            bad_anti += pred != W
                    n_vec += 1
    print(f"(h) triple rule on (A0, B0, B1) wrong on {bad}, on the antipodal triple wrong on {bad_anti}, of {n_vec} vectors")

    # (i) projector: P(A_n, B_{n+r}) = -c_r / 2, c_r = (1/L) sum_k e^{i(phi - kr)}; Hellmann-Feynman;
    #     exact bond rule; boundary value 1/pi
    err_p = err_hf = 0.0
    for t1, t2 in pts:
        E, V = eig_desc(ham(t1, t2, L))
        P = features.projector_ab(V, E)
        ks = 2 * np.pi * np.arange(L) / L
        cr = np.array([np.mean(np.exp(1j * (phi(t1, t2, ks) - ks * r))) for r in range(L)])
        err_p = max(err_p, np.abs(P - (-cr.real / 2)[None, :]).max(), np.abs(cr.imag).max())
        G = lambda a, b: np.mean(np.abs(a + b * np.exp(1j * ks)))  # noqa: E731
        d = 1e-6
        err_hf = max(err_hf, abs(P[0, 0] + 0.5 * (G(t1 + d, t2) - G(t1 - d, t2)) / (2 * d)),
                     abs(P[0, 1] + 0.5 * (G(t1, t2 + d) - G(t1, t2 - d)) / (2 * d)))
    print("(i) P(A_n, B_{n+r}) = -c_r/2 vs features.projector_ab, max error:", f"{err_p:.1e}",
          "| Hellmann-Feynman P = -dG/dt / 2:", f"{err_hf:.1e}")
    bad = n = 0
    for L_ in (50, 51):
        ks = 2 * np.pi * np.arange(L_) / L_
        for t1, t2 in rng.uniform(-2, 2, (3000, 2)):
            if abs(abs(t1) - abs(t2)) < 1e-9:
                continue
            p0 = np.mean(np.cos(phi(t1, t2, ks)))
            p1 = np.mean(np.cos(phi(t1, t2, ks) - ks))
            bad += int(abs(p1) > abs(p0)) != models.winding_exact("ssh1", t1, t2)
            n += 1
    ks = 2 * np.pi * np.arange(100000) / 100000
    print(f"(i) bond rule |P(1)| > |P(0)| wrong on {bad} of {n} random points (L = 50, 51);",
          f"boundary t1 = t2 = 1, large L: |P(0)| = {abs(np.mean(np.cos(phi(1, 1, ks)))) / 2:.6f} (1/pi = {1 / np.pi:.6f})")

    # (j) Wannier functions and Zak phase
    Lw = 400
    ks = 2 * np.pi * np.arange(Lw) / Lw
    r = np.r_[np.arange(Lw // 2 + 1), np.arange(-Lw // 2 + 1, 0)]
    err_w = 0.0
    for t1, t2 in pts[:5]:
        c = np.array([np.mean(np.exp(1j * (phi(t1, t2, ks) - ks * rr))).real for rr in r])
        err_w = max(err_w, abs(np.sum(c**2) - 1), abs(np.sum(r * c**2) - models.winding_exact("ssh1", t1, t2)))
    print("(j) Wannier B weights c_r^2: sum = 1 and mean range = W, max error (L = 400):", f"{err_w:.1e}")
    err_z = 0.0
    for t1, t2 in pts[:5]:
        W = models.winding_exact("ssh1", t1, t2)
        E, V = eig_desc(ham(t1, t2, L))
        occ = V[E < 0]
        for delta in (-0.5, 0.0, 0.5):
            x = np.repeat(np.arange(L), 2) + np.tile([0.0, delta], L)
            U = (occ * np.exp(2j * np.pi * x / L)) @ occ.T
            xbar = np.angle(np.linalg.det(U)) / (2 * np.pi) - (L - 1) / 2
            err_z = max(err_z, abs(wrap(xbar - (W + delta) / 2, 1.0)))
    print("(j) Resta: Wannier centre = (W + delta)/2 mod 1 (B_n at n + delta), max error (L = 50):", f"{err_z:.1e}")

    # (k) entanglement: half-chain correlation matrix, eigenvalues at 1/2
    for t1, t2 in ((1.0, 0.4), (0.4, 1.0), (-0.8, 1.3), (1.3, -0.8)):
        E, V = eig_desc(ham(t1, t2, L))
        occ = V[E < 0]
        Pfull = occ.T @ occ
        # physical chain order is B_0, A_0, B_1, A_1, ... (t1 on A_n-B_n, t2 on A_n-B_{n+1})
        cuts = {"between cells": np.arange(L),            # B_0 ... A_{L/2-1}: cuts two t2 bonds
                "inside a cell": np.r_[np.arange(0, L, 2), np.arange(3, L + 2, 2)]}  # A_0 ... B_{L/2}: two t1 bonds
        msg = [f"(k) (t1, t2) = ({t1}, {t2}), W = {models.winding_exact('ssh1', t1, t2):.0f}"]
        for name, sites in cuts.items():
            lam, vec = np.linalg.eigh(Pfull[np.ix_(sites, sites)])
            half = np.abs(lam - 0.5) < 1e-6
            sym = np.abs(np.sort(lam) - np.sort(1 - lam)).max()
            msg.append(f"cut {name}: #(lambda = 1/2) = {half.sum()}, spectrum symmetric about 1/2 to {sym:.0e}")
            if name == "between cells" and half.sum() == 2:
                wv = (vec[:, half] ** 2).sum(1)
                left = np.arange(L) < L // 2
                a_left_b_right = wv[0::2][left[0::2]].sum() + wv[1::2][~left[1::2]].sum()
                msg.append(f"weight of the two modes on B_0 + A_(L/2-1) = {wv[1] + wv[L - 2]:.3f} of 2,"
                           f" on A sites of the left half + B sites of the right half = {a_left_b_right:.0e}")
        print(" | ".join(msg))

    # (l) discretized winding (paper Eq. 24) in closed form
    err = 0.0
    for L_ in (50, 51, 70):
        for t1, t2 in rng.uniform(-2, 2, (300, 2)):
            if abs(abs(t1) - abs(t2)) < 1e-6:
                continue
            rr, sig = abs(t2 / t1), (-np.sign(t1 * t2)) ** L_
            pred = -sig * rr**L_ / (1 - sig * rr**L_) if rr < 1 else 1 / (1 - sig * rr ** (-L_))
            err = max(err, abs(models.winding_numeric("ssh1", t1, t2, L_) - pred))
    print("(l) W_L = -s r^L / (1 - s r^L) (r < 1), 1 / (1 - s r^-L) (r > 1), s = (-sgn t1 t2)^L,",
          "vs models.winding_numeric, max error:", f"{err:.1e}")

    # (n) first-order splitting of the k/-k pairs by bond disorder
    delta = 1e-6
    w = models.disorder_pattern("ssh1", L, np.random.default_rng(5))
    err_s = err_b = 0.0
    chi = {}
    for t1, t2 in pts[:5]:
        E, V = eig_desc(ham(t1, t2, L, w=w, delta=delta))
        for q in range(1, L // 2):
            k, ph = 2 * np.pi * q / L, phi(t1, t2, 2 * np.pi * q / L)
            n = np.arange(L)
            what = [np.mean(w[f] * np.exp(2j * k * n)) for f in (0, 1)]  # w_m(-2k) = (1/L) sum w e^{+2ikn}
            Z = np.exp(-1j * ph) * (what[0] + what[1] * np.exp(1j * k))
            for eps in (1, -1):
                e0 = eps * abs(t1 + t2 * np.exp(1j * k))
                idx = np.argsort(np.abs(E - e0))[:2]
                hi, lo = idx[np.argmax(E[idx])], idx[np.argmin(E[idx])]
                err_s = max(err_s, abs((E[hi] - E[lo]) - 2 * delta * abs(Z)) / (delta * abs(Z)))
                b_pred = -0.5 * np.angle(eps * delta * Z)
                b_meas = standing_beta(V[hi], k, L)
                err_b = max(err_b, abs(wrap(b_meas - b_pred, np.pi)))
                chi.setdefault((q, eps), []).append(wrap(b_meas - ph / 2, np.pi))
    spread = max(np.ptp(np.unwrap(np.array(v), period=np.pi)) for v in chi.values())
    print("(n) disorder delta = 1e-6: splitting = 2 delta |Z(k)| (relative error):", f"{err_s:.1e}",
          "| upper state beta = -arg(eps delta Z)/2 mod pi:", f"{err_b:.1e}",
          "| beta - phi/2 independent of the ray (spread over 5 rays):", f"{spread:.1e}")
    Ls, d4 = 50, 1e-4
    split = []
    for _ in range(400):
        wp = models.disorder_pattern("ssh1", Ls, rng)
        n = np.arange(Ls)
        for q in range(1, Ls // 2):
            k = 2 * np.pi * q / Ls
            Zm = abs(np.mean(wp[0] * np.exp(2j * k * n)) + np.mean(wp[1] * np.exp(2j * k * n)) * np.exp(1j * k))
            split.append(2 * d4 * Zm)
    split = np.array(split)
    print(f"(n) delta = 1e-4, L = 50, 400 patterns x 24 pairs: rms splitting {np.sqrt(np.mean(split**2)):.2e}",
          f"(predicted 2 delta / sqrt(6L) = {2 * d4 / np.sqrt(6 * Ls):.2e}); minimum {split.min():.1e};",
          f"fraction below 1e-8: {np.mean(split < 1e-8):.1e}")

    # (o) twisted determinant and the Lambda criterion
    err_det, bad = 0.0, 0
    for _ in range(60):
        L_ = int(rng.integers(6, 30))
        wp = models.disorder_pattern("ssh1", L_, rng)
        t1, t2, dl = *rng.uniform(-2, 2, 2), rng.uniform(0, 3)
        h = ham(t1, t2, L_, w=wp, delta=dl)
        b1, b2 = t1 + dl * wp[0], t2 + dl * wp[1]
        th = rng.uniform(0, 2 * np.pi)
        D = h[0::2, 1::2].astype(complex)
        D[L_ - 1, 0] *= np.exp(1j * th)
        pred = np.prod(b1) - (-1) ** L_ * np.exp(1j * th) * np.prod(b2)
        err_det = max(err_det, abs(np.linalg.det(D) - pred) / max(1.0, abs(pred)))
        lam = models.log_ratio("ssh1", t1, t2, wp, dl)[0]
        if abs(lam) > 1e-3:
            bad += models.twisted_winding(h) != (lam > 0)
    print("(o) det D(theta) = prod t1_n - (-1)^L e^{i theta} prod t2_n, max relative error:", f"{err_det:.1e}",
          f"| twisted winding != [Lambda > 0] on {bad} of 60 disordered rings")

    # (p) open chain: nondegenerate spectrum, edge modes on B_0 and A_{L-1}, splitting ~ |t1| (t1/t2)^(L-1)
    Lo = 20
    for t1, t2 in ((0.5, 1.0), (1.0, 0.5)):
        e, v = np.linalg.eigh(ham(t1, t2, Lo, "open"))
        i0 = np.argsort(np.abs(e))[:2]
        wt = (v[:, i0] ** 2).sum(1)
        r = abs(t1 / t2)
        msg = (f"(p) open L = {Lo}, (t1, t2) = ({t1}, {t2}): min level spacing {np.min(np.diff(e)):.1e};"
               f" smallest |E| = {np.abs(e[i0[0]]):.6e}")
        if r < 1:
            pred = abs(t1) * r ** (Lo - 1) * (1 - r**2) / (1 - r ** (2 * Lo))
            msg += (f" (two-mode formula |t1| r^(L-1) (1-r^2)/(1-r^2L) = {pred:.6e});"
                    f" weight per mode on its end site B_0 or A_(L-1) = {(wt[1] + wt[2 * Lo - 2]) / 2:.4f}"
                    f" (1 - r^2 = {1 - r**2:.4f})")
        print(msg)

    # (r) local chiral marker nu(n) = (1/2) tr_cell Gamma Q [X, Q], Q = 1 - 2P, open chains:
    #     bulk average = W + delta (B_n at n + delta), i.e. twice the Wannier centre
    Lm = 60
    for t1, t2, dl in ((1.0, 0.5, 0.0), (0.5, 1.0, 0.0), (1.0, 1.3, 1.0), (1.0, 0.8, 1.0)):
        wp = models.disorder_pattern("ssh1", Lm, np.random.default_rng(3))
        h = ham(t1, t2, Lm, "open", wp, dl)
        e, v = np.linalg.eigh(h)
        occ = v[:, e < 0]
        Q = np.eye(2 * Lm) - 2 * occ @ occ.T
        G = np.diag(np.tile([1.0, -1.0], Lm))
        W = int(models.log_ratio("ssh1", t1, t2, wp, dl)[0] > 0)
        vals = []
        for delta in (0.0, -0.5):
            X = np.diag(np.repeat(np.arange(Lm), 2) + np.tile([0.0, delta], Lm))
            M = G @ Q @ (X @ Q - Q @ X)
            nu = 0.5 * np.array([M[2 * n, 2 * n] + M[2 * n + 1, 2 * n + 1] for n in range(Lm)])
            vals.append(f"delta = {delta}: bulk mean {nu[20:40].mean():+.3f} (W + delta = {W + delta:+.1f})")
        print(f"(r) (t1, t2, disorder) = ({t1}, {t2}, {dl}):", " | ".join(vals))

    # (q) rays and sign maps: H(c t1, c t2) = c H; H(t1, -t2) = U H U (U = (-1)^n per cell, even L);
    #     H(-t1, -t2) = Gamma H Gamma = -H
    t1, t2 = 0.7, 1.3
    U = np.diag(np.repeat((-1.0) ** np.arange(L), 2))
    G = np.diag(np.tile([1.0, -1.0], L))
    h = ham(t1, t2, L)
    print("(q) H(t1,-t2) - U H U:", np.abs(ham(t1, -t2, L) - U @ h @ U).max(),
          "| H(-t1,-t2) - Gamma H Gamma:", np.abs(ham(-t1, -t2, L) - G @ h @ G).max(),
          "| Gamma H Gamma + H:", np.abs(G @ h @ G + h).max())
    R = np.zeros((2 * L, 2 * L))  # reflection A_n -> A_{-n}, B_n -> B_{1-n}
    for n in range(L):
        R[2 * ((-n) % L), 2 * n] = R[2 * ((1 - n) % L) + 1, 2 * n + 1] = 1
    print("(q) H(t2, t1) - R H(t1, t2) R^T (reflection A_n -> A_-n, B_n -> B_1-n):",
          np.abs(ham(t2, t1, L) - R @ h @ R.T).max())


if __name__ == "__main__":
    main()
