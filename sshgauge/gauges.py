"""Gauge transformations of eigenvector datasets.

The eigenvectors of a real symmetric Hamiltonian are fixed only up to a gauge: a
sign for each nondegenerate eigenvalue and an O(d) rotation within each d-fold
degenerate eigenspace (for periodic SSH chains, mostly the k / -k pairs). Every
transformation here maps one valid eigenbasis to another. Eigenvalues, their
descending order and the eigenspaces are unchanged; only the basis inside each
eigenspace changes.

Gauges, each stated by a rule:

random_sign      independent random sign for every eigenvector (seeded)
random_rotation  Haar-random O(d) rotation within each degenerate eigenspace,
                 independently for every Hamiltonian (seeded); includes random signs
shift            translate every eigenvector by `cells` unit cells (periodic only)
random_shift     translate the eigenvectors of each Hamiltonian by an independent
                 random number of unit cells (seeded; periodic only)
anchor           complete gauge fixing at site `site`: within each eigenspace,
                 Gram-Schmidt of the projections of sites s, s+1, s+2, ... (cyclic);
                 each basis vector is positive on the site that generated it
parity           complete gauge fixing about cell `cell`: eigenstates of the
                 inversion A_{c+m} <-> B_{c-m} within each eigenspace, with ties and
                 signs resolved by `anchor` starting at site A_c (periodic only)

Complex eigenvectors (QWZ, sshgauge/models.py): the gauge group is a U(1) phase per
eigenvector and U(d) within each degenerate eigenspace. There random_rotation draws
Haar-random U(d) matrices, anchor makes the generating components real positive, and

random_phase     independent uniform phase e^{i theta} for every eigenvector (seeded)
plane_wave       complete gauge fixing for QWZ (periodic only): within each eigenspace,
                 simultaneous eigenvectors of the lattice translations (plane waves,
                 ordered by (qx, qy)), each made real positive at site `site`, or at
                 site+1, ... where that component vanishes (TRIM); two states with the
                 same momentum (only where the gap closes) are fixed by `anchor`.
                 Moving the site by s multiplies each plane wave by e^{-i k.s}.

shift, random_shift and parity are 1-D chain gauges (SSH only); random_phase and
plane_wave are QWZ only (supported() lists the gauges of a model).

The complete gauges (anchor, parity, plane_wave) return the same eigenvectors whatever
basis the solver returned, so signatures computed in them do not depend on the LAPACK driver
(checked in tests/test_gauges.py).

Default workflow: save each gauge once with derive() (or scripts/derive_gauge.py)
and load it like any dataset; memory use stays small. transform() returns the result
in memory and is meant for small subsets (`indices`), e.g. a training sample.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import dataset

GAUGES = ("random_sign", "random_rotation", "shift", "random_shift", "anchor", "parity",
          "random_phase", "plane_wave")
SEEDED = ("random_sign", "random_rotation", "random_shift", "random_phase")
PERIODIC_ONLY = ("shift", "random_shift", "parity", "plane_wave")
PARAMS = {"shift": "cells", "anchor": "site", "parity": "cell", "plane_wave": "site"}  # integer parameter, if any
_QWZ_GAUGES = ("random_sign", "random_rotation", "random_phase", "anchor", "plane_wave")
_SSH_GAUGES = ("random_sign", "random_rotation", "shift", "random_shift", "anchor", "parity")

_GS_TOL = 1e-6  # Gram-Schmidt: residuals below this are treated as zero


def supported(model: str) -> tuple[str, ...]:
    """Gauges defined for a model's eigenvectors."""
    return _QWZ_GAUGES if model == "qwz" else _SSH_GAUGES


def default_tol(dtype) -> float:
    """Eigenvalues closer than this are treated as degenerate."""
    return 1e-8 if np.dtype(dtype) in (np.float64, np.complex128) else 1e-5


def degenerate_blocks(vals: np.ndarray, tol: float) -> list[slice]:
    """Runs of consecutive (sorted) eigenvalues that agree within tol."""
    breaks = np.flatnonzero(np.abs(np.diff(vals)) > tol) + 1
    edges = np.concatenate([[0], breaks, [len(vals)]])
    return [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]


def inversion_permutation(n_cells: int, cell: int) -> np.ndarray:
    """Inversion about the intra-cell bond of `cell`: A_{c+m} <-> B_{c-m}.

    Returned as a permutation, (P v)[i] = v[perm[i]]. It commutes with the periodic
    Hamiltonian of any model with hoppings A_n -> B_{n+m} (SSH-1 and SSH-2).
    """
    m = np.arange(n_cells)
    a, b = 2 * ((cell + m) % n_cells), 2 * ((cell - m) % n_cells) + 1
    perm = np.empty(2 * n_cells, dtype=int)
    perm[a], perm[b] = b, a
    return perm


def translation_permutations(L: int) -> tuple[np.ndarray, np.ndarray]:
    """QWZ lattice translations by +x and +y, (T v)[i] = v[p[i]] with p: (x, y, o) -> (x+1, y, o).

    A plane wave e^{i k.r} u then has <v|T_x v> = e^{i kx}.
    """
    i = np.arange(2 * L * L)
    o, x, y = i % 2, (i // 2) % L, i // (2 * L)
    return 2 * ((x + 1) % L + L * y) + o, 2 * (x + L * ((y + 1) % L)) + o


def _anchor(s: np.ndarray, start: int) -> np.ndarray:
    """Basis of span(s) (columns orthonormal) fixed by the site sequence start, start+1, ..."""
    n, d = s.shape
    q: list[np.ndarray] = []
    for site in (start + np.arange(n)) % n:
        c = s[site].conj().copy()  # coefficients of the projection of e_site onto span(s)
        for _ in range(2):  # re-orthogonalize once for stability
            for u in q:
                c -= (u.conj() @ c) * u
        norm = np.linalg.norm(c)
        if norm > _GS_TOL:
            q.append(c / norm)  # component on `site` is then real positive (= norm)
            if len(q) == d:
                break
    return s @ np.array(q).T


def _parity(s: np.ndarray, perm: np.ndarray, start: int) -> np.ndarray:
    m = s.T @ s[perm]  # restriction of P to span(s)
    p, r = np.linalg.eigh((m + m.T) / 2)  # p ascending: odd states before even ones
    s = s @ r
    return np.hstack([_anchor(s[:, b], start) for b in degenerate_blocks(p, 1e-6)])


_PW_WEIGHTS = (1.0, np.sqrt(2), np.sqrt(3), np.sqrt(5))  # generic: distinct k, distinct eigenvalues


def _plane_wave(s: np.ndarray, px: np.ndarray, py: np.ndarray, L: int, start: int) -> np.ndarray:
    # Diagonalize a generic Hermitian combination of T_x, T_y restricted to span(s);
    # its eigenvalue cos kx + sqrt2 sin kx + sqrt3 cos ky + sqrt5 sin ky separates the momenta.
    mx, my = s.conj().T @ s[px], s.conj().T @ s[py]
    a, b, c, d = _PW_WEIGHTS
    g = (a * (mx + mx.conj().T) / 2 + b * (mx - mx.conj().T) / 2j
         + c * (my + my.conj().T) / 2 + d * (my - my.conj().T) / 2j)
    s = s @ np.linalg.eigh((g + g.conj().T) / 2)[1]
    ex = np.einsum("ij,ij->j", s.conj(), s[px])
    ey = np.einsum("ij,ij->j", s.conj(), s[py])
    if min(np.abs(ex).min(), np.abs(ey).min()) < 1 - 1e-6:
        raise ValueError("plane_wave: could not separate the momenta in a degenerate block")
    q = np.rint(np.angle(np.stack([ex, ey], 1)) * L / (2 * np.pi)).astype(int) % L
    keys, inv = np.unique(q, axis=0, return_inverse=True)  # keys sorted by (qx, qy)
    return np.hstack([_anchor(s[:, inv.ravel() == j], start) for j in range(len(keys))])


def _haar(rng: np.random.Generator, d: int, count: int, complex_: bool = False) -> np.ndarray:
    """`count` independent Haar-random O(d) (or U(d)) matrices, shape (count, d, d)."""
    z = rng.standard_normal((count, d, d))
    if complex_:
        z = z + 1j * rng.standard_normal((count, d, d))
    q, r = np.linalg.qr(z)
    dg = np.diagonal(r, axis1=1, axis2=2)
    return q * (dg / np.abs(dg) if complex_ else np.sign(dg))[:, None, :]


def gauge_one(vals: np.ndarray, vecs: np.ndarray, gauge: str, *, n_cells: int,
              rng: np.random.Generator | None = None, tol: float = 1e-8,
              param: int = 0, perm: np.ndarray | None = None,
              translations: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Transform one Hamiltonian's eigenvectors (rows of vecs, matching vals).

    For QWZ, n_cells is the linear lattice size L.
    """
    if gauge == "random_sign":
        return vecs * rng.choice([-1.0, 1.0], size=len(vecs))[:, None]
    if gauge == "random_phase":
        if not np.iscomplexobj(vecs):
            raise ValueError("random_phase needs complex eigenvectors")
        return vecs * np.exp(2j * np.pi * rng.random(len(vecs)))[:, None]
    if gauge == "shift":
        return np.roll(vecs, 2 * param, axis=1)
    if gauge == "random_shift":
        return np.roll(vecs, 2 * int(rng.integers(n_cells)), axis=1)
    blocks = degenerate_blocks(vals, tol)
    out = np.empty_like(vecs)
    if gauge == "random_rotation":
        # Batched over blocks of equal size d (in increasing d): rows' = Q^T rows.
        sizes = np.array([b.stop - b.start for b in blocks])
        for d in np.unique(sizes):
            idx = np.array([np.arange(b.start, b.stop) for b, s in zip(blocks, sizes) if s == d])
            q = _haar(rng, int(d), len(idx), np.iscomplexobj(vecs))
            out[idx] = np.einsum("bji,bjn->bin", q, vecs[idx])
        return out
    if gauge == "parity" and perm is None:
        perm = inversion_permutation(n_cells, param)
    if gauge == "plane_wave" and translations is None:
        translations = translation_permutations(n_cells)
    work = np.complex128 if np.iscomplexobj(vecs) else np.float64
    for b in blocks:
        s = np.asarray(vecs[b], dtype=work).T
        if gauge == "anchor":
            s = _anchor(s, param % s.shape[0])
        elif gauge == "plane_wave":
            s = _plane_wave(s, *translations, n_cells, param % s.shape[0])
        elif gauge == "parity":
            s = _parity(s, perm, 2 * (param % n_cells))
        else:
            raise ValueError(f"unknown gauge {gauge!r}; expected one of {GAUGES}")
        out[b] = s.T
    return out


def _check(meta: dict, gauge: str, seed: int | None) -> None:
    if gauge not in GAUGES:
        raise ValueError(f"unknown gauge {gauge!r}; expected one of {GAUGES}")
    if gauge not in supported(meta["model"]):
        raise ValueError(f"gauge {gauge!r} is not defined for model {meta['model']!r}; "
                         f"expected one of {supported(meta['model'])}")
    twisted_ok = meta["boundary"] == "twisted" and gauge == "plane_wave"  # uniform-gauge twist: translations commute with H
    if gauge in PERIODIC_ONLY and meta["boundary"] != "periodic" and not twisted_ok:
        raise ValueError(f"gauge {gauge!r} uses translation/inversion symmetry; "
                         "it needs periodic boundaries")
    if gauge in SEEDED and seed is None:
        raise ValueError(f"gauge {gauge!r} is random; give a seed")


def transform(data: dict, gauge: str, *, seed: int | None = None, param: int = 0,
              tol: float | None = None, indices: np.ndarray | None = None,
              out: np.ndarray | None = None, progress: bool = False) -> np.ndarray:
    """Gauge-transformed eigenvectors of data (all Hamiltonians, or `indices`).

    Returns an array of shape (len(indices), N, N) in the order of `indices`
    (default: all Hamiltonians in dataset order). It is held in memory unless `out`
    is given (e.g. a memory-mapped file, as derive() does): about 0.5 GB for the full
    50-cell grid in float64, 2.5 GB for 110 cells.

    Random gauges draw from np.random.default_rng([seed, h]), where h is the
    Hamiltonian's id in the full generated grid (data["hamiltonian_id"]). A
    Hamiltonian therefore gets the same random gauge whether it is transformed alone,
    in a subset, or as part of the full grid.
    """
    meta = data["metadata"]
    _check(meta, gauge, seed)
    vecs, vals, ids = data["eigenvectors"], data["eigenvalues"], data["hamiltonian_id"]
    indices = np.arange(len(vecs)) if indices is None else np.asarray(indices, dtype=int)
    tol = default_tol(vecs.dtype) if tol is None else tol
    n_cells = meta["n_cells"]
    perm = inversion_permutation(n_cells, param) if gauge == "parity" else None
    trans = translation_permutations(n_cells) if gauge == "plane_wave" else None
    shape = (len(indices),) + vecs.shape[1:]
    result = np.empty(shape, vecs.dtype) if out is None else out
    if result.shape != shape:
        raise ValueError(f"out has shape {result.shape}, expected {shape}")
    start = time.time()
    for j, i in enumerate(indices):
        rng = np.random.default_rng([seed, int(ids[i])]) if gauge in SEEDED else None
        result[j] = gauge_one(vals[i], np.asarray(vecs[i]), gauge, n_cells=n_cells,
                              rng=rng, tol=tol, param=param, perm=perm, translations=trans)
        if progress and (j + 1) % max(1, len(indices) // 10) == 0:
            print(f"  {j + 1}/{len(indices)} Hamiltonians  ({time.time() - start:.0f} s)", flush=True)
    return result


def gauge_entry(gauge: str, seed: int | None, param: int) -> dict:
    entry: dict = {"gauge": gauge}
    if gauge in PARAMS:
        entry[PARAMS[gauge]] = param
    if gauge in SEEDED:
        entry["seed"] = seed
    return entry


def derive(source: Path, out_dir: Path, gauge: str, *, seed: int | None = None,
           param: int = 0, tol: float | None = None, indices: np.ndarray | None = None,
           progress: bool = True) -> Path:
    """Save a gauge-transformed copy of the dataset at `source` to `out_dir`.

    The eigenvectors are written to disk Hamiltonian by Hamiltonian, so memory use
    stays small whatever the dataset size. With `indices`, only those Hamiltonians
    are kept (in that order) and hamiltonian_id.npy records their ids in the full
    grid. The other arrays are copied (or subset) unchanged. metadata.json keeps the
    source's metadata and appends this transformation to its "gauges" list, so
    derived datasets can be chained (e.g. random_rotation, then anchor).
    """
    source, out_dir = Path(source), Path(out_dir)
    data = dataset.load(source)
    _check(data["metadata"], gauge, seed)
    n_ham = len(data["eigenvectors"])
    if indices is not None:
        indices = np.asarray(indices, dtype=int)
        if indices.ndim != 1 or len(indices) == 0 or indices.min() < 0 or indices.max() >= n_ham:
            raise ValueError(f"indices must be a non-empty 1-D array of values in [0, {n_ham})")
    out_dir.mkdir(parents=True, exist_ok=False)
    start = time.time()
    sel = np.arange(n_ham) if indices is None else indices
    vecs = np.lib.format.open_memmap(out_dir / "eigenvectors.npy", mode="w+",
                                     dtype=data["eigenvectors"].dtype,
                                     shape=(len(sel),) + data["eigenvectors"].shape[1:])
    transform(data, gauge, seed=seed, param=param, tol=tol, indices=sel, out=vecs,
              progress=progress)
    vecs.flush()
    del vecs
    for name in dataset.ARRAYS:
        if name == "eigenvectors" or (name == "hamiltonian_id" and indices is None
                                       and not (source / "hamiltonian_id.npy").exists()):
            continue
        np.save(out_dir / f"{name}.npy", np.asarray(data[name])[sel])
    for name in dataset.OPTIONAL + ("disorder",):
        if name in data:
            a = np.asarray(data[name])
            np.save(out_dir / f"{name}.npy", a if (name == "disorder" and len(a) == 1) else a[sel])
    meta = dict(data["metadata"])
    meta["n_hamiltonians"] = len(sel)
    entry = gauge_entry(gauge, seed, param)
    entry.update({"source": source.name, "degeneracy_tol": tol or default_tol(meta["dtype"]),
                  "subset": None if indices is None else len(sel),
                  "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "seconds": round(time.time() - start, 1)})
    meta["gauges"] = list(meta.get("gauges", [])) + [entry]
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    return out_dir


def verify(data: dict, vecs: np.ndarray | None = None, sample: int = 50,
           seed: int = 0) -> dict:
    """Check eigenvectors on a random sample of Hamiltonians.

    Returns the largest eigen-equation residual |H v - lambda v| and the largest
    deviation of V V^dagger from the identity (rows v; complex for QWZ).
    """
    vecs = data["eigenvectors"] if vecs is None else vecs
    idx = np.random.default_rng(seed).choice(len(vecs), min(sample, len(vecs)), replace=False)
    res = orth = 0.0
    for i in idx:
        v = np.asarray(vecs[i], dtype=np.complex128 if np.iscomplexobj(vecs) else np.float64)
        h = dataset.hamiltonian(data, i)
        res = max(res, float(np.abs(v @ h.T - data["eigenvalues"][i][:, None] * v).max()))
        orth = max(orth, float(np.abs(v @ v.conj().T - np.eye(len(v))).max()))
    return {"max_residual": res, "max_orthonormality_error": orth, "sample": len(idx)}
