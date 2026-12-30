"""Numerical checks of the real-space anisotropic QWZ results (paper Sec. VII).

Conventions: site r = (x, y), orbitals a (sigma_z = +1) and b, state index 2 (x + L y) + o;
H_{r, r+delta} = T_delta with onsite m sigma_z, T_{+x} = (sigma_z - i sigma_x) / 2,
T_{+y} = (t sigma_z - i sigma_y) / 2, so that h(k) = sum_delta T_delta e^{i k.delta}
= sin kx sigma_x + sin ky sigma_y + (m + cos kx + t cos ky) sigma_z.

Run: uv run checks/t7_qwz_checks.py   (about 10 min, one core; item (i) dominates)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.diag([1.0, -1.0]).astype(complex)


def hk(kx, ky, m, t):
    return np.sin(kx) * SX + np.sin(ky) * SY + (m + np.cos(kx) + t * np.cos(ky)) * SZ


def ham(L, m, t, open_=False):
    H = np.zeros((2 * L * L, 2 * L * L), complex)
    idx = lambda x, y: 2 * (x % L + L * (y % L))  # noqa: E731
    hop = {(1, 0): (SZ - 1j * SX) / 2, (0, 1): (t * SZ - 1j * SY) / 2}
    for x in range(L):
        for y in range(L):
            r = idx(x, y)
            H[r:r + 2, r:r + 2] += m * SZ
            for (dx, dy), T in hop.items():
                if open_ and (x + dx >= L or y + dy >= L):
                    continue
                s = idx(x + dx, y + dy)
                H[r:r + 2, s:s + 2] += T
                H[s:s + 2, r:r + 2] += T.conj().T
    return H


def chern_rule(m, t):
    """C of the lower band (Fukui-Hatsugai convention): sgn(m) sgn(t) inside |1-|t|| < |m| < 1+|t|."""
    return np.sign(m) * np.sign(t) * ((np.abs(1 - np.abs(t)) < np.abs(m)) & (np.abs(m) < 1 + np.abs(t)))


def chern_fukui(m, t, N=40):
    ks = 2 * np.pi * np.arange(N) / N
    u = np.array([[np.linalg.eigh(hk(a, b, m, t))[1][:, 0] for b in ks] for a in ks])
    link = lambda a, b: np.vdot(a, b) / abs(np.vdot(a, b))  # noqa: E731
    F = sum(np.angle(link(u[i, j], u[(i + 1) % N, j]) * link(u[(i + 1) % N, j], u[(i + 1) % N, (j + 1) % N])
                     * link(u[(i + 1) % N, (j + 1) % N], u[i, (j + 1) % N]) * link(u[i, (j + 1) % N], u[i, j]))
            for i in range(N) for j in range(N))
    return F / (2 * np.pi)


def cluster_sizes(H, tol=1e-8):
    E = np.linalg.eigvalsh(H)
    cuts = np.flatnonzero(np.diff(E) > tol)
    sizes = np.diff(np.concatenate([[0], cuts + 1, [len(E)]]))
    return dict(zip(*[a.tolist() for a in np.unique(sizes, return_counts=True)]))


def main():
    rng = np.random.default_rng(0)
    L = 10
    ks = 2 * np.pi * np.arange(L) / L
    m, t = 0.7, 0.4
    H = ham(L, m, t)
    Eb = np.sort([e for a in ks for b in ks for e in np.linalg.eigvalsh(hk(a, b, m, t))])
    print("(a) spectrum = Bloch bands, max error:", np.abs(np.linalg.eigvalsh(H) - Eb).max())

    bad = 0
    for _ in range(30):
        m, t = rng.uniform(-3, 3), rng.uniform(-2, 2)
        if min(abs(abs(m) - abs(1 + t)), abs(abs(m) - abs(1 - t))) > 0.05:
            bad += abs(chern_fukui(m, t) - chern_rule(m, t)) > 1e-6
    print("(b) Fukui vs phase rule, mismatches in 30 random points:", bad)

    for mt in ((0.7, 0.4), (0.0, 0.4), (0.7, 0.0), (0.7, 1.0), (0.7, -1.0), (0.0, 0.0)):
        print(f"(c) degenerate-cluster sizes at (m, t) = {mt}:", cluster_sizes(ham(L, *mt)))

    m, t = 0.7, 0.4
    xs, ys = np.repeat(np.arange(L * L) % L, 2), np.repeat(np.arange(L * L) // L, 2)
    S, Sy = np.diag((-1.0) ** (xs + ys)), np.diag((-1.0) ** ys)
    inv = np.array([2 * ((-x) % L + L * ((-y) % L)) + o for y in range(L) for x in range(L) for o in range(2)])
    Inv = np.eye(2 * L * L)[inv]
    print("(d) H(-m,t) + S H(m,t) S:", np.abs(ham(L, -m, t) + S @ ham(L, m, t) @ S).max())
    print("(d) H(m,-t) - Sy I H(m,t)* I Sy:", np.abs(ham(L, m, -t) - Sy @ Inv @ ham(L, m, t).conj() @ Inv @ Sy).max())

    E, V = np.linalg.eigh(ham(L, m, t))
    err = 0.0
    for _ in range(200):
        i = rng.integers(len(E))
        blk = np.flatnonzero(np.abs(E - E[i]) < 1e-8)
        c = rng.normal(size=len(blk)) + 1j * rng.normal(size=len(blk))
        p = (V[:, blk] @ (c / np.linalg.norm(c))).reshape(L, L, 2)  # [y, x, orbital]
        z = np.real(np.einsum("yxa,ab,yxb->", p.conj(), SZ, p))
        ox = 2 * np.real(np.einsum("yxa,ab,yxb->", p.conj(), -0.5j * SX, np.roll(p, -1, axis=1)))
        for a in ks:
            for b in ks:
                M = m + np.cos(a) + t * np.cos(b)
                d = np.sqrt(np.sin(a) ** 2 + np.sin(b) ** 2 + M ** 2)
                for band in (-1, 1):
                    if abs(band * d - E[i]) < 1e-8:
                        err = max(err, abs(z - band * M / d), abs(ox - band * np.sin(a) ** 2 / d))
    print("(e) <sigma_z> = band M/|d| and <O_x> = band sin^2 kx/|d|, max error:", err)

    n = 81
    mm, tt = np.meshgrid(np.linspace(-3, 3, n), np.linspace(-2, 2, n), indexing="ij")
    gap = (np.abs(np.abs(mm) - np.abs(1 + tt)) > 1e-9) & (np.abs(np.abs(mm) - np.abs(1 - tt)) > 1e-9)
    pts = list(zip(*np.nonzero(gap)))
    lab = chern_rule(mm, tt)
    print("(f) class fractions on the gapped grid:", {v: round(float((lab[gap] == v).mean()), 4) for v in (-1, 0, 1)})
    tp = np.linspace(-2, 2, 4001)
    cy = np.cos(ks)
    trim = np.abs(np.sin(ks)) < 1e-12
    for name, f in (("C", lambda x: x), ("|C|", np.abs)):
        labf = f(lab)
        ok = 0
        for qx in range(L):
            for qy in range(L):
                if trim[qx] and trim[qy]:  # pure orbital, identical across Hamiltonians: majority class (0)
                    ok += sum(labf[p] == 0 for p in pts)
                    continue
                for p in pts:
                    mp = mm[p] + tt[p] * cy[qy] - tp * cy[qy]
                    inb = np.abs(mp) <= 3
                    vv, cc = np.unique(f(chern_rule(mp[inb], tp[inb])), return_counts=True)
                    ok += vv[np.argmax(cc)] == labf[p]
        print(f"(f) per-eigenvector Bayes ceiling (line information, uniform prior), label {name}:",
              round(ok / (L * L * len(pts)), 4))

    L = 20
    xs, ys = np.repeat(np.arange(L * L) % L, 2).astype(float), np.repeat(np.arange(L * L) // L, 2).astype(float)
    for mt in ((1.0, 0.5), (-1.0, 0.5), (1.0, -0.5), (2.5, 0.5), (0.3, 0.5)):
        E, V = np.linalg.eigh(ham(L, *mt, open_=True))
        P = V[:, E < 0] @ V[:, E < 0].conj().T
        Q = np.eye(len(P)) - P
        cm = 4 * np.pi * np.imag(np.diag(P @ np.diag(xs) @ Q @ np.diag(ys) @ P)).reshape(L, L, 2).sum(-1)
        print(f"(g) open L=20, (m, t) = {mt}: bulk marker {cm[7:13, 7:13].mean():+.3f}, C = {chern_rule(*mt):+.0f}")

    N = 40  # (h) vorticity of arg(u_a conj(u_b)), lower band, on a grid with the TRIM at plaquette centres
    ks = 2 * np.pi * (np.arange(N) + 0.5) / N
    trim_plaq = {(0, 0): (N - 1, N - 1), (1, 1): (N // 2 - 1, N // 2 - 1), (0, 1): (N - 1, N // 2 - 1), (1, 0): (N // 2 - 1, N - 1)}
    for mt in ((1.0, 0.5), (-1.0, 0.5), (1.0, -0.5), (2.5, 0.5), (0.3, 0.5)):
        u = np.array([[np.linalg.eigh(hk(a, b, *mt))[1][:, 0] for b in ks] for a in ks])
        phi = np.angle(u[..., 0] * u[..., 1].conj())
        w = lambda a, b: np.angle(np.exp(1j * (b - a)))  # noqa: E731
        W = np.array([[sum(w(phi[p], phi[q]) for p, q in (((i, j), ((i + 1) % N, j)), (((i + 1) % N, j), ((i + 1) % N, (j + 1) % N)),
                                                           (((i + 1) % N, (j + 1) % N), (i, (j + 1) % N)), ((i, (j + 1) % N), (i, j))))
                       for j in range(N)] for i in range(N)]) / (2 * np.pi)
        vort = {K: int(round(W[ij])) for K, ij in trim_plaq.items()}
        m, t = mt
        at_zeros = sum(v for (nx, ny), v in vort.items() if m + (-1) ** nx + t * (-1) ** ny > 0)
        print(f"(h) (m, t) = {mt}: vorticity at TRIM (0/1 = 0/pi) {vort}, sum at zeros of u_a {at_zeros:+d},"
              f" C = {chern_rule(m, t):+.0f}, vortices elsewhere {int((np.abs(W) > 0.5).sum()) - 4}")

    L = 10  # (i) per-Hamiltonian vote ceilings: Bayes per-eigenvector predictions, combined over all 2 L^2 eigenvectors
    cq = np.cos(2 * np.pi * np.arange(L) / L)
    trim = np.isin(np.arange(L), (0, L // 2))
    for name, f, classes in (("C", lambda x: x, (-1, 0, 1)), ("|C|", np.abs, (0, 1))):
        prior = np.array([np.mean(f(lab)[gap] == c) for c in classes])
        hard = soft = 0
        for p in pts:
            true = f(lab[p])
            votes, probs = np.zeros(len(classes)), np.zeros(len(classes))
            for qx in range(L):
                for qy in range(L):
                    if trim[qx] and trim[qy]:
                        post = prior
                    else:
                        mp = mm[p] + tt[p] * cq[qy] - tp * cq[qy]
                        inb = np.abs(mp) <= 3
                        cl = f(chern_rule(mp[inb], tp[inb]))
                        post = np.array([np.mean(cl == c) for c in classes])
                    votes[np.argmax(post)] += 2  # both bands
                    probs += 2 * post
            top = [classes[i] for i in np.flatnonzero(votes == votes.max())]
            hard += (top[0] == true) if len(top) == 1 else (true == 0 and 0 in top)  # ties: credited if 0 is true
            soft += classes[int(np.argmax(probs))] == true
        print(f"(i) label {name}: hard-vote ceiling {hard / len(pts):.4f}, mean-posterior ceiling {soft / len(pts):.4f}")


if __name__ == "__main__":
    main()
