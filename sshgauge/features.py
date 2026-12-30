"""Feature sets of the original paper (Table I, Eqs. 5-11).

Each feature set maps eigenvectors x (..., N), rows in real-space site order, to
features (..., F):

    X        all N lattice sites
    XS       sites S (Eq. 7)
    DCT      DCT topological features, Eq. (5): DCT-I of x[0..N/2], M = N/2 + 1 features
    DCT_E    DCT features in subset E (Eq. 8)
    DCT_SE   DCT features in E computed from sites S only (Eq. 10)
    DST      DST topological features, Eq. (6): DST-I of x[1..N/2-1], N/2 - 1 features
    DST_O    DST features in subset O (Eq. 9)
    DST_SO   DST features in O computed from sites S only (Eq. 11)

Transforms (TRANSFORMS):

* "paper" (default, used for all new results): the printed equations, which are the
  real and imaginary parts of the eigenvector's DFT. Eq. (5) is exactly scipy's
  unnormalized DCT-I of x[0..N/2] and Eq. (6) its DST-I of x[1..N/2-1]. Eq. (11) as
  printed sums 2 x[m+1] sin(pi (n+1)(m+1) / (M+1)) over m in S, which for S1 = (0,
  1, 3, 50) would need x[51], outside the DST range; we read it as Eq. (6) with the
  sites outside S set to zero (SSH-1: sites 1 and 3; the DST discards sites 0 and
  N/2). "From sites S" for the DCT likewise keeps the sites of S in 0..N/2.
* "original-code": what the original code computed (Simulation.generate_fourier_df
  in 05_simulation_with_engineered_features/simulation.py of github.com/linneuholanda/
  ml_topological_phases_in_real_space), kept only to explain the paper's Table I:
  DCT f[n] = sum_{m=0}^{N/2} 2 x[m] cos(pi m n / (N/2)) (end sites weighted 2, not
  1), then the first and last selected outputs halved; DST f[n] = sum_{m=0}^{N/2-2}
  2 x[m] sin(pi (m+1)(n+1) / (N/2)) (sites shifted by one against the DFT: DST-I of
  x[0..N/2-2]); "from sites S" keeps the sites of S inside that range (SSH-1 DST:
  0, 1, 3).

The subsets S, E, O are the ones the original runs used (they match Eqs. 7-9) and
refer to 50-cell lattices, so XS and the E/O/S-based sets exist only for 50 cells.
"""

from __future__ import annotations

import numpy as np
import scipy.fft

TRANSFORMS = ("paper", "original-code")
FEATURE_SETS = ("X", "XS", "DCT", "DCT_E", "DCT_SE", "DST", "DST_O", "DST_SO")
PAPER_NAMES = {"X": "X", "XS": "X_S", "DCT": "X^c", "DCT_E": "X^c_E", "DCT_SE": "X^c_{S,E}",
               "DST": "X^s", "DST_O": "X^s_O", "DST_SO": "X^s_{S,O}"}

SUBSETS = {
    "ssh1": {"S": (0, 1, 3, 50), "E": (1, 2, 36, 49), "O": (0, 18, 28, 30)},
    "ssh2": {"S": (0, 1, 2, 3, 4, 5, 6, 7, 46, 48, 49, 50),
             "E": (0, 1, 2, 3, 4, 5, 6, 7, 47, 48, 49, 50),
             "O": (0, 1, 2, 3, 4, 5, 43, 44, 45, 46, 47, 48)},
}
SUBSET_N_SITES = 100  # the subsets refer to 50-cell lattices


def needs_subsets(name: str) -> bool:
    return name not in ("X", "DCT", "DST")


def check(name: str, model: str, n_sites: int) -> None:
    if name not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {name!r}; expected one of {FEATURE_SETS}")
    if needs_subsets(name) and n_sites != SUBSET_N_SITES:
        raise ValueError(f"feature set {name} uses the paper's 50-cell site subsets; "
                         f"this dataset has {n_sites // 2} cells")


def n_features(name: str, model: str, n_sites: int) -> int:
    check(name, model, n_sites)
    s = SUBSETS[model]
    return {"X": n_sites, "XS": len(s["S"]), "DCT": n_sites // 2 + 1, "DST": n_sites // 2 - 1,
            "DCT_E": len(s["E"]), "DCT_SE": len(s["E"]),
            "DST_O": len(s["O"]), "DST_SO": len(s["O"])}[name]


def feature_labels(name: str, model: str, n_sites: int) -> np.ndarray:
    """What each feature column is: a site index (X, XS) or a DCT/DST index n."""
    check(name, model, n_sites)
    s = SUBSETS[model]
    if name == "X":
        return np.arange(n_sites)
    if name == "XS":
        return np.array(s["S"])
    if name == "DCT":
        return np.arange(n_sites // 2 + 1)
    if name == "DST":
        return np.arange(n_sites // 2 - 1)
    return np.array(s["E"] if name.startswith("DCT") else s["O"])


def compute(name: str, x: np.ndarray, model: str, transforms: str = "paper") -> np.ndarray:
    """Features of eigenvectors x (..., N); float32 output (what the trees use)."""
    n = x.shape[-1]
    check(name, model, n)
    if transforms not in TRANSFORMS:
        raise ValueError(f"unknown transforms {transforms!r}; expected one of {TRANSFORMS}")
    if np.iscomplexobj(x):  # QWZ: the input layout (Re, Im) is fixed with E13, not here
        raise ValueError("feature sets are defined for real (SSH) eigenvectors only")
    x = np.asarray(x, dtype=np.float64)
    s = SUBSETS.get(model, {})
    if name == "X":
        out = x
    elif name == "XS":
        out = x[..., list(s["S"])]
    elif transforms == "original-code":
        out = _original_code(name, x, s)
    elif name.startswith("DCT"):
        half = x[..., : n // 2 + 1]
        if name == "DCT_SE":
            mask = np.zeros(n // 2 + 1)
            mask[[i for i in s["S"] if i <= n // 2]] = 1
            half = half * mask
        out = scipy.fft.dct(half, type=1, axis=-1)
        if name != "DCT":
            out = out[..., list(s["E"])]
    else:  # DST
        half = x[..., 1: n // 2]
        if name == "DST_SO":
            mask = np.zeros(n // 2 - 1)
            mask[[i - 1 for i in s["S"] if 1 <= i <= n // 2 - 1]] = 1
            half = half * mask
        out = scipy.fft.dst(half, type=1, axis=-1)
        if name != "DST":
            out = out[..., list(s["O"])]
    return np.ascontiguousarray(out, dtype=np.float32)


def _original_code(name: str, x: np.ndarray, s: dict) -> np.ndarray:
    """DCT/DST features as the original code computed them (see the module docstring)."""
    half = x.shape[-1] // 2
    if name.startswith("DCT"):
        rows = [m for m in range(half + 1) if name != "DCT_SE" or m in s["S"]]
        cols = list(range(half + 1)) if name == "DCT" else list(s["E"])
        op = 2 * np.cos(np.pi * np.outer(rows, cols) / half)
        op[:, [0, -1]] *= 0.5
    else:
        rows = [m for m in range(half - 1) if name != "DST_SO" or m in s["S"]]
        cols = list(range(half - 1)) if name == "DST" else list(s["O"])
        op = 2 * np.sin(np.pi * np.outer(np.add(rows, 1), np.add(cols, 1)) / half)
    return x[..., rows] @ op


# --- E3: gauge-invariant bilinears and windows (SSH-1, site order A_0, B_0, A_1, ...) ---

def bilinear_invariants(x: np.ndarray) -> np.ndarray:
    """(c, p, q) of each eigenvector (rows of x, shape (..., 2L)), shape (..., 3).

    For a standing wave psi_A(n) = r cos(kn + beta), psi_B(n) = eps r cos(kn + beta - phi)
    on a periodic SSH-1 chain (t2 on A_n-B_{n+1}):
        c = sum psi_A(n) psi_A(n+1) / N_A = cos k
        p = sum psi_A(n) psi_B(n)   / N_A = eps cos phi
        q = sum psi_A(n) psi_B(n+1) / N_A = eps cos(k - phi)
    with N_A = sum psi_A(n)^2. They do not depend on beta, the sign or a translation,
    hence on any rotation inside a +-k pair (k != 0, pi), and t2/t1 = (q - c p) / (p - c q).
    """
    a, b = x[..., 0::2], x[..., 1::2]
    na = np.sum(a * a, axis=-1)
    na = np.where(na > 0, na, 1.0)
    c = np.sum(a * np.roll(a, -1, axis=-1), axis=-1) / na
    p = np.sum(a * b, axis=-1) / na
    q = np.sum(a * np.roll(b, -1, axis=-1), axis=-1) / na
    return np.stack([c, p, q], axis=-1)


def invariant_rule(inv: np.ndarray) -> np.ndarray:
    """Exact per-eigenvector winding from (c, p, q): 1 iff |q - c p| > |p - c q|."""
    c, p, q = inv[..., 0], inv[..., 1], inv[..., 2]
    return (np.abs(q - c * p) > np.abs(p - c * q)).astype(int)


def window(x: np.ndarray, start_cell: int, n_cells: int) -> np.ndarray:
    """Amplitudes of cells start_cell .. start_cell + n_cells - 1 (periodic), 2 per cell."""
    n_sites = x.shape[-1]
    sites = (2 * start_cell + np.arange(2 * n_cells)) % n_sites
    return x[..., sites]


# --- E9: per-Hamiltonian gauge-invariant inputs (SSH-1, site order A_0, B_0, A_1, ...) ---

def projector_ab(vecs: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """A-B block of the ground-state projector P = sum_{E<0} |psi><psi|, by (cell, range).

    vecs: (..., N, N) eigenvectors as rows; vals: (..., N) eigenvalues. Returns
    (..., L, L) with out[..., n, r] = P(A_n, B_{(n+r) mod L}): the intracell bond is
    r = 0, the t2 bond A_n-B_{n+1} is r = 1. P does not depend on the basis inside any
    degenerate subspace below zero; the AA and BB blocks are I/2 for a chiral, gapped
    chain and are not returned. Flattened, feature j = n L + r.
    """
    v = np.asarray(vecs, np.float64)
    occ = (np.asarray(vals) < 0).astype(np.float64)
    a, b = v[..., 0::2] * occ[..., None], v[..., 1::2]
    p = np.einsum("...ea,...eb->...ab", a, b)
    n_cells = p.shape[-1]
    idx = (np.arange(n_cells)[:, None] + np.arange(n_cells)[None, :]) % n_cells
    return np.take_along_axis(p, np.broadcast_to(idx, p.shape), axis=-1)


def projector_rule(p_range: np.ndarray, cells=None) -> np.ndarray:
    """W from P (output of projector_ab): 1 iff sum_n |P(A_n,B_{n+1})| > sum_n |P(A_n,B_n)|.

    cells: the cells n summed over (default all); cells=[0] is the one-cell rule.
    """
    sel = slice(None) if cells is None else list(cells)
    return (np.abs(p_range[..., sel, 1]).sum(-1) > np.abs(p_range[..., sel, 0]).sum(-1)).astype(int)


def bond_amplitudes(params: np.ndarray, n_cells: int, disorder: np.ndarray | None = None,
                    strength: float = 0.0) -> np.ndarray:
    """SSH-1 signed bond amplitudes (n_ham, 2L): feature 2n = t1_n (A_n-B_n), 2n+1 = t2_n (A_n-B_{n+1}).

    disorder: None, (families, L) shared, or (n_ham, families, L), as stored in datasets.
    """
    prm = np.asarray(params, np.float64)
    t = np.repeat(prm[:, :, None], n_cells, axis=2)  # (n_ham, 2 families, L)
    if disorder is not None and strength:
        t = t + strength * np.broadcast_to(np.asarray(disorder, np.float64), t.shape)
    return np.ascontiguousarray(t.transpose(0, 2, 1).reshape(len(prm), 2 * n_cells))
