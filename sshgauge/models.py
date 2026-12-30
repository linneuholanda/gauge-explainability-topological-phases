"""Models: real-space Hamiltonians, Bloch functions and topological labels.

SSH chains (ssh1, ssh2) and, since 2026-12-20, the anisotropic QWZ Chern
insulator (qwz; conventions below and in paper Sec. VII).

Conventions (chosen to reproduce Holanda & Griffith, PRB 102, 054107 (2020)):

* Sites are ordered A_0, B_0, A_1, B_1, ..., so site 2n is A_n and site 2n+1 is B_n
  (N = 2L sites for L unit cells).
* A model is a set of hoppings c_m from A_n to B_{n+m}. The off-diagonal Bloch
  function is h(k) = sum_m c_m exp(i m k).
* SSH-1 (paper Fig. 1a): c_0 = t1 (intra-cell), c_{+1} = t2 (A_n -> B_{n+1}). This
  is the original generator's convention: its SSH-1 eigenvectors (raw files and the
  rows printed in the original notebooks) are exact eigenvectors of this matrix, so
  site indices (signatures, the subsets S, E, O) mean what they meant in the paper.
  Until 2026-11-23 we used c_{-1} = t2 (B_n -> A_{n+1}), i.e. A and B swapped in
  every cell; datasets made that way are refused by sshgauge.dataset.load.
* SSH-2 (paper Fig. 1b, Eq. 23): intra/inter-cell hoppings fixed to 1, plus
  c_{+1} = T1 (A_n -> B_{n+1}) and c_{-2} = T2 (B_n -> A_{n+2}); the paper renames
  T1 -> t1, T2 -> t2, and so do the parameters here.
* Disorder (SSH-1 only, datasets with strength > 0): every bond of hopping family m
  gets its own value, c_m + strength * w_{m,n} for the bond A_n -> B_{n+m}, with
  w_{m,n} uniform in [-1/2, 1/2] (chiral symmetry is kept: no on-site terms). The
  unscaled pattern w has shape (families, n_cells), families in the order of
  sorted(hoppings(...)) (SSH-1: m = 0 (t1), m = 1 (t2)). The winding of a disordered
  chain is W = 1 if mean_n ln|t2_n| > mean_n ln|t1_n|, else 0 (zero-mode / transfer
  matrix criterion; reduces to |t2| > |t1| without disorder; Mondragon-Shem et al.,
  PRL 113, 046802 (2014)).
* Winding sign: W = WINDING_SIGN[model] * (winding of h(k) as k runs over 0..2pi),
  chosen so that SSH-1 has W = 1 for |t2| > |t1| and SSH-2 takes the values -1, 0,
  1, 2 in the regions of the paper's Fig. 1b.

QWZ (paper Sec. VII; the two parameters (m, t) take the places of (t1, t2)):

* L x L lattice (n_cells = L, the linear size), sites r = (x, y), two orbitals per
  site, a (sigma_z = +1) and b; state index 2 (x + L y) + o, o = 0 (a), 1 (b), so
  N = 2 L^2 states.
* H_{r, r+delta} = T_delta with T_0 = m sigma_z, T_{+x} = (sigma_z - i sigma_x) / 2,
  T_{+y} = (t sigma_z - i sigma_y) / 2, T_{-delta} = T_delta^dagger. Bloch:
  h(k) = d(k).sigma, d = (sin kx, sin ky, m + cos kx + t cos ky). Complex Hermitian;
  for C != 0 no basis makes it real, so eigenvectors are complex.
* Label: Chern number C of the lower band (Fukui-Hatsugai convention),
  C = sgn(m) sgn(t) for |1 - |t|| < |m| < 1 + |t|, else 0; the gap closes on
  |m| = |1 +- t| (at a TRIM). Datasets store C in winding_exact.npy and the
  Fukui-Hatsugai lattice Chern number on an n_k x n_k grid in winding_numeric.npy.
* Open boundaries drop the wrapping bonds. Twisted boundaries (since 2026-12-24, E13c):
  a twist theta = (theta_x, theta_y) is applied as a uniform gauge, a phase
  e^{i theta_x / L} on every +x hop and e^{i theta_y / L} on every +y hop. This is
  gauge-equivalent to a phase e^{i theta} on the wrapping bonds, keeps the lattice
  translations exact symmetries, and gives Bloch vectors d(k + theta / L) on the
  untwisted k grid (k = 2 pi n / L). twist="boundary" puts the phase on the wrapping
  bonds instead (periodic in theta; used for the twist-angle Chern number).
* Disorder (QWZ, since 2026-12-24): an on-site mass m_r = m + strength * w_r on every
  site r (both orbitals' sigma_z term), w_r uniform in [-1/2, 1/2]; the unscaled
  pattern has shape (1, L^2) (one family), site index x + L y. The label of a
  disordered lattice is the Chern number over boundary twists (Niu-Thouless-Wu),
  Fukui-Hatsugai links of the occupied subspace on an n x n theta grid
  (chern_twist); it equals chern(m, t) without disorder.
"""

from __future__ import annotations

import numpy as np

MODELS = ("ssh1", "ssh2", "qwz")
CHERN_TWIST_SIGN = 1  # fixed by tests/test_qwz_e13c.py: chern_twist == chern without disorder
WINDING_SIGN = {"ssh1": 1, "ssh2": -1}
HOPPINGS = {  # recorded in each dataset's metadata; load() checks it
    "ssh1": "A_n-B_n: t1, A_n-B_{n+1}: t2",
    "ssh2": "A_n-B_n: 1, B_n-A_{n+1}: 1, A_n-B_{n+1}: t1 (T1), B_n-A_{n+2}: t2 (T2)",
    "qwz": "T_0 = m sz, T_+x = (sz - i sx)/2, T_+y = (t sz - i sy)/2; state 2 (x + L y) + o",
}

SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.diag([1.0, -1.0]).astype(complex)


def n_sites(model: str, n_cells: int) -> int:
    """Length of an eigenvector: 2 per cell (SSH) or 2 per site of the L x L lattice (QWZ)."""
    return 2 * n_cells ** 2 if model == "qwz" else 2 * n_cells


def hoppings(model: str, t1: float, t2: float) -> dict[int, float]:
    """Return {m: c_m}, the hopping from A_n to B_{n+m}."""
    if model == "ssh1":
        return {0: t1, 1: t2}
    if model == "ssh2":
        return {0: 1.0, -1: 1.0, 1: t1, -2: t2}
    raise ValueError(f"unknown model {model!r}; expected one of {MODELS}")


def real_space_hamiltonian(model: str, t1: float, t2: float, n_cells: int,
                           boundary: str = "periodic", disorder: np.ndarray | None = None,
                           strength: float = 0.0, theta: tuple[float, float] | None = None) -> np.ndarray:
    """Real symmetric N x N Hamiltonian, N = 2 * n_cells (QWZ: complex, N = 2 L^2).

    `disorder` is an unscaled pattern (see the module docstring): SSH-1 bonds, shape
    (families, n_cells), bond A_n -> B_{n+m} gets c_m + strength * disorder[f, n];
    QWZ on-site masses, shape (1, L^2). `theta`: the twist of boundary="twisted" (QWZ).
    """
    if model == "qwz":
        onsite = None if disorder is None or not strength else strength * np.asarray(disorder)[0]
        return qwz_hamiltonian(t1, t2, n_cells, boundary, theta=theta, onsite=onsite)
    if boundary not in ("periodic", "open"):
        raise ValueError("boundary must be 'periodic' or 'open'")
    n = 2 * n_cells
    h = np.zeros((n, n))
    hop = hoppings(model, t1, t2)
    for f, m in enumerate(sorted(hop)):
        c = np.full(n_cells, float(hop[m]))
        if disorder is not None and strength:
            c = c + strength * np.asarray(disorder)[f]
        for cell in range(n_cells):
            target = cell + m
            if c[cell] == 0 or (boundary == "open" and not 0 <= target < n_cells):
                continue
            a, b = 2 * cell, 2 * (target % n_cells) + 1
            h[a, b] += c[cell]
            h[b, a] += c[cell]
    return h


def qwz_hamiltonian(m: float, t: float, L: int, boundary: str = "periodic",
                    theta: tuple[float, float] | None = None, twist: str = "uniform",
                    onsite: np.ndarray | None = None) -> np.ndarray:
    """Complex Hermitian 2 L^2 x 2 L^2 QWZ Hamiltonian (conventions in the module docstring).

    boundary: "periodic", "open" or "twisted" (needs theta). twist: "uniform" (phase
    theta / L on every hop; translations stay symmetries) or "boundary" (phase theta on
    the wrapping bonds). onsite: extra mass per site (L^2,), index x + L y.
    """
    if boundary not in ("periodic", "open", "twisted"):
        raise ValueError("boundary must be 'periodic', 'open' or 'twisted'")
    if (boundary == "twisted") != (theta is not None):
        raise ValueError("theta is given exactly when boundary == 'twisted'")
    if twist not in ("uniform", "boundary"):
        raise ValueError("twist must be 'uniform' or 'boundary'")
    th = (0.0, 0.0) if theta is None else tuple(float(a) for a in theta)

    def shift(angle: float) -> np.ndarray:  # shift[x, x + 1]: row r, column r + delta
        s = np.eye(L, k=1).astype(complex)
        if boundary != "open":
            s[L - 1, 0] = 1
        if twist == "uniform":
            return s * np.exp(1j * angle / L)
        s[L - 1, 0] *= np.exp(1j * angle)
        return s

    eye = np.eye(L)
    hx = np.kron(eye, np.kron(shift(th[0]), (SZ - 1j * SX) / 2))  # index order (y, x, o)
    hy = np.kron(shift(th[1]), np.kron(eye, (t * SZ - 1j * SY) / 2))
    mass = np.full(L * L, float(m)) if onsite is None else float(m) + np.asarray(onsite, float)
    return np.kron(np.diag(mass), SZ) + hx + hx.conj().T + hy + hy.conj().T


def chern_twist(m: float, t: float, L: int, onsite: np.ndarray | None = None, n_theta: int = 8,
                gap_tol: float = 1e-6) -> tuple[float, float]:
    """Chern number over boundary twists (Niu-Thouless-Wu) and the smallest gap on the theta grid.

    Fukui-Hatsugai links det(V(theta)^dagger V(theta')) of the occupied (lower half)
    eigenvectors on an n_theta x n_theta grid of boundary twists; sign chosen so that it
    equals chern(m, t) for a clean lattice. Returns (C, gap): gap is the smallest
    E_{N/2} - E_{N/2 - 1} (the full gap at half filling) over the grid, and C is NaN
    if it is below gap_tol.
    """
    n = 2 * L * L
    ang = 2 * np.pi * np.arange(n_theta) / n_theta
    occ = np.empty((n_theta, n_theta, n, n // 2), complex)
    gap = np.inf
    for i, a in enumerate(ang):
        for j, b in enumerate(ang):
            w, v = np.linalg.eigh(qwz_hamiltonian(m, t, L, "twisted", (a, b), "boundary", onsite))
            gap = min(gap, w[n // 2] - w[n // 2 - 1])
            occ[i, j] = v[:, : n // 2]

    def link(a, b):
        return np.linalg.det(a.conj().T @ b)

    f = 0.0
    for i in range(n_theta):
        for j in range(n_theta):
            i1, j1 = (i + 1) % n_theta, (j + 1) % n_theta
            u = (link(occ[i, j], occ[i1, j]) * link(occ[i1, j], occ[i1, j1])
                 * link(occ[i1, j1], occ[i, j1]) * link(occ[i, j1], occ[i, j]))
            f += np.angle(u)
    c = float(np.rint(f / (2 * np.pi))) * CHERN_TWIST_SIGN
    return (c + 0.0 if gap >= gap_tol else np.nan), float(gap)


def qwz_d(m, t, kx, ky) -> tuple:
    """d(k) = (sin kx, sin ky, m + cos kx + t cos ky); m, t broadcast against kx, ky."""
    return np.sin(kx), np.sin(ky), m + np.cos(kx) + t * np.cos(ky)


def chern(m, t, tol: float = 1e-9) -> np.ndarray:
    """Chern number of the lower QWZ band; NaN where the gap closes (|m| = |1 +- t| within tol).

    C = -(1/2) [sgn M(0,0) + sgn M(pi,pi) - sgn M(0,pi) - sgn M(pi,0)], M(K) = m + cos Kx
    + t cos Ky, which equals sgn(m) sgn(t) inside |1 - |t|| < |m| < 1 + |t| (paper Sec. VII;
    Eq. qwz-chern).
    """
    m, t = np.broadcast_arrays(np.asarray(m, float), np.asarray(t, float))
    mk = [m + 1 + t, m - 1 - t, m + 1 - t, m - 1 + t]  # (0,0), (pi,pi), (0,pi), (pi,0)
    c = -0.5 * (np.sign(mk[0]) + np.sign(mk[1]) - np.sign(mk[2]) - np.sign(mk[3]))
    gapless = np.min(np.abs(mk), axis=0) < tol
    return np.where(gapless, np.nan, c) + 0.0


def chern_lattice(m, t, n_k: int, gap_tol: float = 1e-10, chunk: int = 32) -> np.ndarray:
    """Fukui-Hatsugai Chern number of the lower band on an n_k x n_k k grid (k = 2 pi n / n_k).

    The analogue of the paper's Eq. (24) on a finite grid: an integer that can differ
    from C near the gap closings when the grid is coarse. NaN where |d| < gap_tol at a
    grid point (the gap closes on the grid).
    """
    m, t = np.broadcast_arrays(np.asarray(m, float), np.asarray(t, float))
    fm, ft = m.ravel(), t.ravel()
    k = 2 * np.pi * np.arange(n_k) / n_k
    kx, ky = np.meshgrid(k, k, indexing="ij")
    out = np.empty(fm.shape)
    for s in range(0, len(fm), chunk):
        dx, dy, dz = qwz_d(fm[s:s + chunk, None, None], ft[s:s + chunk, None, None], kx, ky)
        dx, dy = np.broadcast_to(dx, dz.shape), np.broadcast_to(dy, dz.shape)
        dn = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
        # lower-band vector, two gauges; take the one away from its singularity (links are gauge invariant)
        up = dz <= 0
        u0 = np.where(up, dn - dz, dx - 1j * dy)
        u1 = np.where(up, -(dx + 1j * dy), -(dn + dz))
        u = np.stack([u0, u1], -1)
        with np.errstate(invalid="ignore", divide="ignore"):  # |d| = 0 on the grid: NaN below
            u /= np.linalg.norm(u, axis=-1, keepdims=True)
        link = lambda a, b: np.sum(a.conj() * b, -1)  # noqa: E731
        ux, uxy, uy = np.roll(u, -1, 1), np.roll(np.roll(u, -1, 1), -1, 2), np.roll(u, -1, 2)
        f = np.angle(link(u, ux) * link(ux, uxy) * link(uxy, uy) * link(uy, u))
        c = np.rint(f.sum(axis=(1, 2)) / (2 * np.pi))
        out[s:s + chunk] = np.where(dn.min(axis=(1, 2)) < gap_tol, np.nan, c)
    return out.reshape(m.shape) + 0.0


def _qwz_abs_d_range(m, t, n: int = 129, chunk: int = 256) -> tuple[np.ndarray, np.ndarray]:
    # |d|^2 depends on k only through (cos kx, cos ky), so kx, ky in [0, pi] suffice;
    # the grid contains the TRIM, where the gap closes
    m, t = np.broadcast_arrays(np.asarray(m, float), np.asarray(t, float))
    fm, ft = m.ravel(), t.ravel()
    k = np.linspace(0, np.pi, n)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    lo, hi = np.empty(fm.shape), np.empty(fm.shape)
    for s in range(0, len(fm), chunk):
        dx, dy, dz = qwz_d(fm[s:s + chunk, None, None], ft[s:s + chunk, None, None], kx, ky)
        dn = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
        lo[s:s + chunk], hi[s:s + chunk] = dn.min(axis=(1, 2)), dn.max(axis=(1, 2))
    return lo.reshape(m.shape), hi.reshape(m.shape)


def disorder_pattern(model: str, n_cells: int, rng: np.random.Generator) -> np.ndarray:
    """Unscaled disorder, uniform in [-1/2, 1/2]: SSH-1 bonds (families, n_cells); QWZ on-site (1, L^2)."""
    if model == "qwz":
        return rng.uniform(-0.5, 0.5, (1, n_cells * n_cells))
    if model != "ssh1":
        raise ValueError("disorder is implemented for ssh1 and qwz only")
    return rng.uniform(-0.5, 0.5, (len(hoppings(model, 1.0, 1.0)), n_cells))


def log_ratio(model: str, t1, t2, disorder: np.ndarray | None = None,
              strength: float = 0.0) -> np.ndarray:
    """Lambda = mean_n ln|t2_n| - mean_n ln|t1_n| (SSH-1); W = 1 iff Lambda > 0.

    Without disorder Lambda = ln|t2 / t1|. disorder: (n, families, n_cells) or
    (families, n_cells) (one pattern for all). |Lambda| is the distance to the phase
    boundary of a disordered chain (the inverse localization length of the zero mode).
    """
    if model != "ssh1":
        raise ValueError("log_ratio is defined for ssh1 only")
    t1, t2 = np.atleast_1d(np.asarray(t1, float)), np.atleast_1d(np.asarray(t2, float))
    if disorder is None or not strength:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(np.abs(t2)) - np.log(np.abs(t1))
    w = np.broadcast_to(np.asarray(disorder, float), (len(t1),) + np.shape(disorder)[-2:])
    b1 = np.abs(t1[:, None] + strength * w[:, 0])
    b2 = np.abs(t2[:, None] + strength * w[:, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.mean(np.log(b2), axis=1) - np.mean(np.log(b1), axis=1)


def winding_disordered(model: str, t1, t2, disorder: np.ndarray, strength: float,
                       tol: float = 1e-3) -> np.ndarray:
    """Winding of disordered SSH-1 chains: 1 if mean ln|t2_n| > mean ln|t1_n|, else 0.

    NaN where |Lambda| < tol (critical) or a bond vanishes (see log_ratio). On a
    periodic chain this equals the winding of det D(theta) with a twist e^{i theta}
    on one boundary bond: det D = prod t1_n - (-1)^L e^{i theta} prod t2_n.
    """
    lam = log_ratio(model, t1, t2, disorder, strength)
    ok = np.isfinite(lam) & (np.abs(lam) >= tol)
    return np.where(ok, (lam > 0).astype(float), np.nan)


def twisted_winding(h: np.ndarray, n_theta: int = 256) -> float:
    """Real-space winding of a chiral ring Hamiltonian (sites A_0, B_0, A_1, ...).

    D = H[A, B] with the boundary bonds A_n - B_{n+m} that wrap around the ring
    multiplied by e^{i theta}; returns the winding of det D(theta), theta in [0, 2 pi).
    An independent check of winding_disordered (no formula for the hoppings used).
    """
    n = h.shape[0] // 2
    d = h[0::2, 1::2].astype(complex)
    wrap = np.zeros_like(d, dtype=bool)
    for a in range(n):
        for b in range(n):
            wrap[a, b] = d[a, b] != 0 and b < a  # bond A_a -> B_b crossing the boundary
    phases = []
    for th in 2 * np.pi * np.arange(n_theta) / n_theta:
        dt = np.where(wrap, d * np.exp(1j * th), d)
        sign, logdet = np.linalg.slogdet(dt)
        phases.append(np.angle(sign))
    ph = np.unwrap(np.array(phases + phases[:1]))
    return float(np.rint((ph[-1] - ph[0]) / (2 * np.pi)))


def bloch_h(model: str, t1, t2, k: np.ndarray) -> np.ndarray:
    """h(k) = sum_m c_m e^{imk}; t1, t2 may be arrays (broadcast against k[..., :])."""
    t1 = np.asarray(t1, dtype=float)[..., None]
    t2 = np.asarray(t2, dtype=float)[..., None]
    return sum(c * np.exp(1j * m * k) for m, c in hoppings(model, t1, t2).items())


def bulk_gap(model: str, t1, t2, n_k: int = 4096, chunk: int = 512) -> np.ndarray:
    """min over k of |h(k)|: the lowest positive bulk energy (half the band gap).

    Evaluated on n_k uniform k points (k = 0 and pi included for even n_k, so the
    SSH-1 value ||t1| - |t2|| is exact); zero on the phase boundaries. Unlike the
    numerical winding it does not depend on the k grid of the dataset. QWZ: min_k |d(k)|
    on a 129 x 129 grid of (kx, ky) in [0, pi]^2 (n_k is ignored).
    """
    if model == "qwz":
        return _qwz_abs_d_range(t1, t2)[0]
    k = 2 * np.pi * np.arange(n_k) / n_k
    t1, t2 = np.broadcast_arrays(np.asarray(t1, dtype=float), np.asarray(t2, dtype=float))
    flat1, flat2 = t1.ravel(), t2.ravel()
    out = np.empty(flat1.shape)
    for s in range(0, len(flat1), chunk):
        out[s:s + chunk] = np.min(np.abs(bloch_h(model, flat1[s:s + chunk], flat2[s:s + chunk], k)), axis=-1)
    return out.reshape(t1.shape)


def relative_gap(model: str, t1, t2, n_k: int = 4096) -> np.ndarray:
    """min_k |h(k)| / max_k |h(k)|: the bulk gap in units of the bandwidth.

    Unchanged when (t1, t2) is scaled, so (for SSH-1, whose eigenvectors depend only
    on the ray of (t1, t2)) it is the same for all Hamiltonians with the same
    eigenvectors. SSH-1: ||t1| - |t2|| / (|t1| + |t2|). QWZ: min |d| / max |d| (see bulk_gap).
    """
    if model == "qwz":
        lo, hi = _qwz_abs_d_range(t1, t2)
        return lo / hi
    k = 2 * np.pi * np.arange(n_k) / n_k
    t1, t2 = np.broadcast_arrays(np.asarray(t1, dtype=float), np.asarray(t2, dtype=float))
    flat1, flat2 = t1.ravel(), t2.ravel()
    out = np.empty(flat1.shape)
    for s in range(0, len(flat1), 512):
        a = np.abs(bloch_h(model, flat1[s:s + 512], flat2[s:s + 512], k))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[s:s + 512] = np.nan_to_num(a.min(axis=-1) / a.max(axis=-1))
    return out.reshape(t1.shape)


def winding_numeric(model: str, t1, t2, n_k: int, gap_tol: float = 1e-10) -> np.ndarray:
    """Eq. (24) of the paper evaluated on n_k uniform k points.

    For H(k) = [[0, h], [h*, 0]], Eq. (24) reduces to (1/2 pi i) * integral of h'/h dk.
    Near a gap closing the finite k grid makes the result deviate from an integer;
    the paper excluded such points from training (|W - integer| > 0.01) and used them
    as the test set. Points where |h(k)| < gap_tol at a grid k (the gap closes on the
    grid) return NaN; otherwise rounding leaves h ~ 1e-16 and a huge, spuriously
    integer-looking result. QWZ: the lattice Chern number on an n_k x n_k grid
    (chern_lattice).
    """
    if model == "qwz":
        return chern_lattice(t1, t2, n_k, gap_tol)
    k = 2 * np.pi * np.arange(n_k) / n_k
    t1 = np.asarray(t1, dtype=float)[..., None]
    t2 = np.asarray(t2, dtype=float)[..., None]
    c = hoppings(model, t1, t2)
    h = sum(cm * np.exp(1j * m * k) for m, cm in c.items())
    dh = sum(1j * m * cm * np.exp(1j * m * k) for m, cm in c.items())
    with np.errstate(divide="ignore", invalid="ignore"):
        w = WINDING_SIGN[model] * (np.mean(dh / h, axis=-1) / 1j).real
    gapless = np.min(np.abs(h), axis=-1) < gap_tol
    return np.where(np.isfinite(w) & ~gapless, w, np.nan)


def _winding_one(model: str, t1: float, t2: float, tol: float) -> float:
    # With z = e^{ik}, h = z^{m_min} P(z); the winding of h around 0 equals
    # (number of zeros of P inside |z| < 1) + m_min (argument principle).
    c = {m: v for m, v in hoppings(model, t1, t2).items() if v != 0}
    if not c:
        return np.nan
    m_min, m_max = min(c), max(c)
    coeffs = [c.get(m, 0.0) for m in range(m_max, m_min - 1, -1)]  # highest power first
    roots = np.roots(coeffs)
    if np.any(np.abs(np.abs(roots) - 1.0) < tol):
        return np.nan  # a zero on the unit circle: gap closes
    return WINDING_SIGN[model] * float(np.sum(np.abs(roots) < 1.0) + m_min) + 0.0  # + 0.0 avoids -0.0


def winding_exact(model: str, t1, t2, tol: float = 1e-9) -> np.ndarray:
    """Exact integer winding (paper's sign convention); NaN where the gap closes.

    QWZ: the Chern number of the lower band (chern), with the same tolerance.
    """
    if model == "qwz":
        return chern(t1, t2, tol)
    t1, t2 = np.broadcast_arrays(np.asarray(t1, float), np.asarray(t2, float))
    out = np.array([_winding_one(model, a, b, tol) for a, b in zip(t1.ravel(), t2.ravel())])
    return out.reshape(t1.shape)
