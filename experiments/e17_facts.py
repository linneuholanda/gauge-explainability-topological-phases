"""E17 facts before registration (no learner): properties of the graph families, the
positional encodings and the two label rules, used to fix n, k, tau and the tolerances.

Families (numpy only; normalized Laplacian L = I - D^-1/2 A D^-1/2):
  sbm2, sbm3, er    G1: connected random graphs (simple spectra expected)
  circ              G2: circulant C_n(S), |S| = 2..4, connected (gcd(S, n) = 1)
  torus             G2: Cayley graph of Z_p x Z_q with offsets {(1,0), (0,1)} + 1..2 random offsets (closed under -)
  circ_p, torus_p   G2': the same with 1..3 random edges removed or added (near-degenerate)

Per graph and random anchor a:
  eigenspaces (tolerance 1e-8), the cut k_eff <= k at an eigenspace boundary and the gap there;
  main label   y_i = [K_ia > 0],  K = sum_{E in first k_eff modes} exp(-tau lambda_E) Pi_E;
               excluded if |K_ia| < 1e-3 max_j |K_ja| (and i = a);
  control      h_i = sum_E exp(-tau lambda_E) Pi_E(i, i) (threshold set for balance later);
  anchor rule  undefined on eigenspaces with Pi_E(a, a) < 1e-10;
  sign by value: eigenvectors (simple eigenvalues) with sorted(u) = sorted(-u) to 1e-8, where no
               rule that depends only on the values (MAP's sign step included) can fix the sign;
  reflection   for G2, sigma: r -> 2a - r is an automorphism fixing a; per eigenspace the
               dimensions of its even and odd parts (parity rule of the QWZ parity selection rule (paper Sec. VII)).

    uv run experiments/e17_facts.py
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
from math import gcd  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "e17"
TOL = 1e-8
N_GRAPHS = 300
SIZES = (32, 48, 64)
KS = (4, 8, 12, 16)
TAUS = (1.0, 2.0, 5.0)


def connected(A):
    n = len(A)
    seen, stack = {0}, [0]
    while stack:
        for j in np.flatnonzero(A[stack.pop()]):
            if j not in seen:
                seen.add(int(j))
                stack.append(int(j))
    return len(seen) == n


def sbm(n, blocks, rng):
    while True:
        sizes = rng.multinomial(n - 4 * blocks, np.ones(blocks) / blocks) + 4
        z = np.repeat(np.arange(blocks), sizes)
        p_in, p_out = rng.uniform(0.25, 0.5), rng.uniform(0.02, 0.08)
        P = np.where(z[:, None] == z[None, :], p_in, p_out)
        A = np.triu(rng.random((n, n)) < P, 1)
        A = (A | A.T).astype(float)
        if connected(A):
            return A, None


def er(n, rng):
    while True:
        A = np.triu(rng.random((n, n)) < rng.uniform(0.08, 0.2), 1)
        A = (A | A.T).astype(float)
        if connected(A):
            return A, None


def circulant(n, rng):
    while True:
        S = rng.choice(np.arange(1, n // 2 + 1), rng.integers(2, 5), replace=False)
        if gcd(*(list(S) + [n])) == 1:
            break
    A = np.zeros((n, n))
    for s in S:
        i = np.arange(n)
        A[i, (i + s) % n] = A[(i + s) % n, i] = 1
    refl = lambda a: (2 * a - np.arange(n)) % n  # noqa: E731
    return A, refl


def torus(n, rng):
    p = int(np.sqrt(n))
    while n % p:
        p -= 1
    q = n // p
    offs = [(1, 0), (0, 1)]
    for _ in range(rng.integers(1, 3)):
        offs.append((int(rng.integers(0, p)), int(rng.integers(0, q))))
    A = np.zeros((n, n))
    xy = np.array([(x, y) for y in range(q) for x in range(p)])
    idx = lambda x, y: (x % p) + p * (y % q)  # noqa: E731
    for dx, dy in offs:
        if (dx % p, dy % q) == (0, 0):
            continue
        for i, (x, y) in enumerate(xy):
            j = idx(x + dx, y + dy)
            A[i, j] = A[j, i] = 1
    np.fill_diagonal(A, 0)

    def refl(a):
        xa, ya = xy[a]
        return np.array([idx(2 * xa - x, 2 * ya - y) for x, y in xy])
    return A, refl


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
    return A, None


FAMILIES = {
    "sbm2": lambda n, r: sbm(n, 2, r), "sbm3": lambda n, r: sbm(n, 3, r), "er": er,
    "circ": circulant, "torus": torus,
    "circ_p": lambda n, r: perturb(circulant(n, r)[0], r), "torus_p": lambda n, r: perturb(torus(n, r)[0], r),
}


def laplacian(A):
    d = A.sum(1)
    s = 1 / np.sqrt(d)
    return np.eye(len(A)) - s[:, None] * A * s[None, :]


def eigenspaces(lam):
    cut = np.flatnonzero(np.diff(lam) > TOL) + 1
    return np.split(np.arange(len(lam)), cut)


def one_graph(A, refl, rng):
    lam, V = np.linalg.eigh(laplacian(A))
    spaces = eigenspaces(lam)[1:]  # drop the constant mode (connected: simple lambda_1 = 0)
    n = len(A)
    a = int(rng.integers(n))
    rec = {"dims": [len(s) for s in spaces]}
    # sign determinable by values (simple eigenvalues only)
    simple = [s[0] for s in spaces if len(s) == 1]
    rec["sign_by_value_ambiguous"] = int(sum(np.allclose(np.sort(V[:, j]), np.sort(-V[:, j]), atol=1e-8) for j in simple))
    rec["n_simple"] = len(simple)
    per_k = {}
    for k in KS:
        sel, m = [], 0
        for s in spaces:
            if m + len(s) > k:
                break
            sel.append(s)
            m += len(s)
        if not sel:
            continue
        last = sel[-1][-1]
        gap = float(lam[last + 1] - lam[last]) if last + 1 < n else float("nan")
        Pi = [V[:, s] @ V[:, s].T for s in sel]
        anchor_fail = int(sum(P[a, a] < 1e-10 for P in Pi))
        rk = {"k_eff": m, "gap": gap, "anchor_fail_spaces": anchor_fail, "n_spaces": len(sel), "tau": {}}
        for tau in TAUS:
            w = [np.exp(-tau * lam[s[0]]) for s in sel]
            K = sum(wi * P for wi, P in zip(w, Pi))
            ka = np.delete(K[:, a], a)
            keep = np.abs(ka) >= 1e-3 * np.abs(ka).max()
            h = np.diag(sum(wi * P for wi, P in zip(w, Pi)))
            rk["tau"][str(tau)] = {"pos_frac": float((ka[keep] > 0).mean()), "excluded_frac": float(1 - keep.mean()),
                                   "control_cv": float(h.std() / h.mean())}
        if refl is not None:
            perm = refl(a)
            R = np.eye(n)[perm]
            assert np.abs(R @ A @ R.T - A).max() < 1e-12, "reflection is not an automorphism"
            odd = []
            for s in sel:
                Vs = V[:, s]
                M = Vs.T @ Vs[perm]  # action of sigma on the eigenspace
                ev = np.linalg.eigvalsh((M + M.T) / 2)
                odd.append(int((ev < 0).sum()))
            rk["odd_dims"] = odd
        per_k[str(k)] = rk
    rec["k"] = per_k
    return rec


def summarize(recs):
    dims = np.concatenate([r["dims"] for r in recs])
    out = {"eigenspace_dims": {int(d): int(c) for d, c in zip(*np.unique(dims, return_counts=True))},
           "sign_by_value_ambiguous_frac_of_simple": float(sum(r["sign_by_value_ambiguous"] for r in recs)
                                                         / max(1, sum(r["n_simple"] for r in recs)))}
    for k in KS:
        rs = [r["k"][str(k)] for r in recs if str(k) in r["k"]]
        if not rs:
            continue
        gaps = np.array([x["gap"] for x in rs])
        o = {"k_eff_median": float(np.median([x["k_eff"] for x in rs])),
             "k_eff_min": int(min(x["k_eff"] for x in rs)),
             "gap_quantiles_5_50": [float(np.nanquantile(gaps, 0.05)), float(np.nanquantile(gaps, 0.5))],
             "gap_below_1e-3_frac": float(np.nanmean(gaps < 1e-3)),
             "anchor_fail_graph_frac": float(np.mean([x["anchor_fail_spaces"] > 0 for x in rs]))}
        for tau in TAUS:
            t = [x["tau"][str(tau)] for x in rs]
            o[f"tau{tau:g}"] = {"pos_frac_mean": float(np.mean([x["pos_frac"] for x in t])),
                                "pos_frac_q10_q90": [float(np.quantile([x["pos_frac"] for x in t], q)) for q in (0.1, 0.9)],
                                "excluded_frac_mean": float(np.mean([x["excluded_frac"] for x in t])),
                                "control_cv_median": float(np.median([x["control_cv"] for x in t]))}
        if "odd_dims" in rs[0]:
            odd = np.concatenate([x["odd_dims"] for x in rs])
            o["reflection_spaces_with_odd_part_frac"] = float(np.mean(odd > 0))
        out[f"k{k}"] = o
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    facts = {}
    for n in SIZES:
        for fam, gen in FAMILIES.items():
            rng = np.random.default_rng([17, n, list(FAMILIES).index(fam)])
            recs = [one_graph(*gen(n, rng), rng) for _ in range(N_GRAPHS)]
            facts[f"{fam}_n{n}"] = summarize(recs)
            s = facts[f"{fam}_n{n}"]
            k8 = s.get("k8", {})
            print(f"{fam:8s} n={n}: dims {s['eigenspace_dims']}; k8: k_eff~{k8.get('k_eff_median')}, "
                  f"gap q5 {k8.get('gap_quantiles_5_50', [None])[0]:.1e}, anchor-fail {k8.get('anchor_fail_graph_frac')}, "
                  f"tau2 pos {k8.get('tau2', {}).get('pos_frac_mean'):.2f} excl {k8.get('tau2', {}).get('excluded_frac_mean'):.3f}; "
                  f"sign-by-value ambiguous {s['sign_by_value_ambiguous_frac_of_simple']:.3f}", flush=True)
    (OUT / "facts.json").write_text(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
