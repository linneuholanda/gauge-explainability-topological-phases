"""Graphs, Laplacian positional encodings, their gauges and the E17 labels (PREDICTIONS.md, E17).

Conventions
- Normalized Laplacian L = I - D^-1/2 A D^-1/2 of a connected simple graph; eigenpairs from numpy
  `eigh` (ascending); the constant-like first mode is dropped. Eigenspaces: consecutive eigenvalues
  closer than TOL = 1e-8.
- The first k_eff <= K modes after the first, cut at the last eigenspace boundary.
- Gauges act on the columns of V restricted to those modes (each a function of the eigenspaces, plus
  an anchor node or an rng where stated):
    solver        numpy's columns as returned;
    random_sign   an independent sign per column;
    random_basis  Haar O(d) inside each degenerate eigenspace, then random signs;
    anchor        inside each eigenspace, the basis built from the node sequence a, a+1, ... (mod n)
                  by gauges._anchor: the first vector is Pi_E e_a / |Pi_E e_a| (positive at a), the
                  others vanish at a; nodes where Pi_E e_node = 0 are skipped (fallback);
    map           Maximal Axis Projection (Ma, Wang & Wang, arXiv:2310.18716, Algorithm 3), sign step
                  for simple eigenvalues and basis step for degenerate ones, summary vectors
                  x_i = sum_{j in B_i} e_j + c 1 with c = MAP_C; where an assumption fails the solver's
                  vectors are kept, as published (reported as the failure set). The final rescaling by
                  Lambda^1/2 is a feature scaling, not a gauge, and is not applied (inputs carry lambda).
- Labels for a node i and anchor a (i != a): K = sum_E exp(-TAU lambda_E) Pi_E over the cut modes;
  main y = [K_ia > 0], excluded where |K_ia| < EXCL max_j |K_ja|; control h_i = K_ii.
"""

from __future__ import annotations

from math import gcd

import numpy as np

from .gauges import _anchor

TOL = 1e-8
K = 8
TAU = 2.0
EXCL = 1e-3
MAP_C = 0.1
MAP_EPS = 1e-6


# ----------------------------------------------------------------------------- graphs

def connected(A: np.ndarray) -> bool:
    n = len(A)
    seen, stack = {0}, [0]
    while stack:
        for j in np.flatnonzero(A[stack.pop()]):
            if int(j) not in seen:
                seen.add(int(j))
                stack.append(int(j))
    return len(seen) == n


def _sym(M):
    M = np.triu(M, 1)
    return (M | M.T).astype(float)


def sbm(n, blocks, rng):
    while True:
        sizes = rng.multinomial(n - 4 * blocks, np.ones(blocks) / blocks) + 4
        z = np.repeat(np.arange(blocks), sizes)
        P = np.where(z[:, None] == z[None, :], rng.uniform(0.25, 0.5), rng.uniform(0.02, 0.08))
        A = _sym(rng.random((n, n)) < P)
        if connected(A):
            return A


def erdos_renyi(n, rng):
    while True:
        A = _sym(rng.random((n, n)) < rng.uniform(0.08, 0.2))
        if connected(A):
            return A


def circulant(n, rng):
    while True:
        S = rng.choice(np.arange(1, n // 2 + 1), rng.integers(2, 5), replace=False)
        if gcd(*(list(S) + [n])) == 1:
            break
    A = np.zeros((n, n))
    i = np.arange(n)
    for s in S:
        A[i, (i + s) % n] = A[(i + s) % n, i] = 1
    return A


def torus_dims(n):
    p = int(np.sqrt(n))
    while n % p:
        p -= 1
    return p, n // p


def torus(n, rng):
    p, q = torus_dims(n)
    offs = [(1, 0), (0, 1)] + [(int(rng.integers(0, p)), int(rng.integers(0, q))) for _ in range(rng.integers(1, 3))]
    A = np.zeros((n, n))
    for dx, dy in offs:
        if (dx % p, dy % q) == (0, 0):
            continue
        for y in range(q):
            for x in range(p):
                i, j = x + p * y, (x + dx) % p + p * ((y + dy) % q)
                A[i, j] = A[j, i] = 1
    np.fill_diagonal(A, 0)
    return A


def perturb(A, rng):
    A = A.copy()
    n = len(A)
    for _ in range(rng.integers(1, 4)):
        while True:
            i, j = rng.choice(n, 2, replace=False)
            B = A.copy()
            B[i, j] = B[j, i] = 1 - A[i, j]
            if connected(B):
                A = B
                break
    return A


FAMILIES = {
    "sbm2": lambda n, r: sbm(n, 2, r), "er": erdos_renyi, "circ": circulant, "torus": torus,
    "circ_p": lambda n, r: perturb(circulant(n, r), r), "torus_p": lambda n, r: perturb(torus(n, r), r),
}
GROUPS = {"G1": ("sbm2", "er"), "G2": ("circ", "torus"), "G2p": ("circ_p", "torus_p")}


def reflection(family: str, n: int, a: int) -> np.ndarray | None:
    """r -> 2a - r, an automorphism of every circulant and torus graph fixing a (None otherwise)."""
    if family == "circ":
        return (2 * a - np.arange(n)) % n
    if family == "torus":
        p, q = torus_dims(n)
        x, y = np.arange(n) % p, np.arange(n) // p
        return (2 * (a % p) - x) % p + p * ((2 * (a // p) - y) % q)
    return None


# ----------------------------------------------------------------------------- spectra

def laplacian(A):
    s = 1 / np.sqrt(A.sum(1))
    return np.eye(len(A)) - s[:, None] * A * s[None, :]


def eigenspaces(lam: np.ndarray, tol: float = TOL) -> list[np.ndarray]:
    cut = np.flatnonzero(np.diff(lam) > tol) + 1
    return np.split(np.arange(len(lam)), cut)


def cut_modes(lam: np.ndarray, k: int = K) -> list[np.ndarray]:
    """Eigenspaces (index arrays into lam) of the first k_eff <= k modes after the first."""
    out, m = [], 0
    for s in eigenspaces(lam)[1:]:
        if m + len(s) > k:
            break
        out.append(s)
        m += len(s)
    return out


def spectrum(A):
    lam, V = np.linalg.eigh(laplacian(A))
    return lam, V


# ----------------------------------------------------------------------------- gauges

def random_sign(V, rng):
    return V * rng.choice([-1.0, 1.0], V.shape[1])[None, :]


def haar(d, rng):
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    return q * np.sign(np.diag(r))[None, :]


def random_basis(V, spaces, rng):
    W = V.copy()
    for s in spaces:
        if len(s) > 1:
            W[:, s] = V[:, s] @ haar(len(s), rng)
    return random_sign(W, rng)


def anchor_rule(V, spaces, a):
    W = V.copy()
    fallback = 0
    for s in spaces:
        S = V[:, s]
        if np.linalg.norm(S[a]) < 1e-10:
            fallback += 1
        W[:, s] = _anchor(S, a)
    return W, fallback


def _summary(P, n):
    proj = np.linalg.norm(P, axis=0)  # |P e_j|
    vals = np.unique(np.round(proj, 8))[::-1]  # distinct angles, descending
    groups = [np.flatnonzero(np.abs(np.round(proj, 8) - v) < 1e-12) for v in vals]
    xs = []
    for g in groups:
        x = np.full(n, MAP_C)
        x[g] += 1.0
        xs.append(x)
    return xs


def map_canon(V, spaces):
    """MAP sign and basis steps; returns (W, n_sign_fail, n_basis_fail)."""
    n = V.shape[0]
    W = V.copy()
    sfail = bfail = 0
    for s in spaces:
        U = V[:, s]
        P = U @ U.T
        xs = _summary(P, n)
        if len(s) == 1:
            u = U[:, 0]
            for x in xs:
                p = float(u @ x)
                if abs(p) > MAP_EPS:
                    W[:, s[0]] = u if p > 0 else -u
                    break
            else:
                sfail += 1
            continue
        d = len(s)
        if len(xs) < d:
            bfail += 1
            continue
        Uperp, cols, ok = U.copy(), [], True
        for i in range(d):
            ui = Uperp @ (Uperp.T @ xs[i])
            if np.linalg.norm(ui) < MAP_EPS:
                ok = False
                break
            ui /= np.linalg.norm(ui)
            cols.append(ui)
            Q = np.array(cols).T
            R = U - Q @ (Q.T @ U)  # complement of span(cols) inside span(U)
            uu, sv, _ = np.linalg.svd(R, full_matrices=False)
            Uperp = uu[:, sv > 1e-8][:, : d - i - 1]
        if not ok:
            bfail += 1
            continue
        W[:, s] = np.array(cols).T
    return W, sfail, bfail


# ----------------------------------------------------------------------------- labels and inputs

def kernel(lam, V, spaces, tau=TAU):
    return sum(np.exp(-tau * lam[s[0]]) * (V[:, s] @ V[:, s].T) for s in spaces)


def labels(lam, V, spaces, a):
    """main label, kept mask, control value h, relative |K_ia| for nodes i != a (index order)."""
    Kmat = kernel(lam, V, spaces)
    ka = np.delete(Kmat[:, a], a)
    rel = np.abs(ka) / np.abs(ka).max()
    return (ka > 0).astype(np.int8), rel >= EXCL, np.delete(np.diag(Kmat), a), rel


def x_features(lam, W, spaces, a, k=K):
    """(n-1, 3k): node coordinates, anchor coordinates, eigenvalues on the cut modes (zero-padded)."""
    n = W.shape[0]
    idx = np.concatenate(spaces)
    m = len(idx)
    node = np.zeros((n, k))
    node[:, :m] = W[:, idx]
    anc = np.zeros(k)
    anc[:m] = W[a, idx]
    lv = np.zeros(k)
    lv[:m] = lam[idx]
    X = np.hstack([node, np.tile(anc, (n, 1)), np.tile(lv, (n, 1))])
    return np.delete(X, a, axis=0)


def mode_space(spaces, k=K):
    """For each of the k mode slots: eigenspace number (-1 if padded) and position inside it."""
    sp, pos = -np.ones(k, int), -np.ones(k, int)
    j = 0
    for e, s in enumerate(spaces):
        for p in range(len(s)):
            sp[j], pos[j] = e, p
            j += 1
    return sp, pos


def invariant_features(lam, V, spaces, a, k=K):
    """(n-1, 4k): Pi_E(i, a), Pi_E(i, i), Pi_E(a, a), lambda_E per eigenspace slot (zero-padded)."""
    n = V.shape[0]
    F = np.zeros((n, 4, k))
    for e, s in enumerate(spaces):
        P = V[:, s] @ V[:, s].T
        F[:, 0, e], F[:, 1, e], F[:, 2, e], F[:, 3, e] = P[:, a], np.diag(P), P[a, a], lam[s[0]]
    return np.delete(F.reshape(n, -1), a, axis=0)
