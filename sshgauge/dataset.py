"""Generate, save and load eigenvector datasets.

A dataset is a directory with one .npy file per array plus metadata.json:

    eigenvectors.npy      (n_ham, N, N)  eigenvectors[i, j] = j-th eigenvector of
                                         Hamiltonian i, eigenvalues in DESCENDING order
                                         (as in the original paper's datasets)
    eigenvalues.npy       (n_ham, N)     matching eigenvalues, descending
    params.npy            (n_ham, 2)     (t1, t2) of each Hamiltonian ((m, t) for QWZ)
    grid_index.npy        (n_ham, 2)     (i, j) position of (t1, t2) on the grid
    winding_numeric.npy   (n_ham,)       Eq. (24) on a finite k grid (NaN if gapless)
    winding_exact.npy     (n_ham,)       exact integer winding (NaN if gapless); QWZ: the
                                         Chern number of the lower band, and
                                         winding_numeric its lattice (Fukui-Hatsugai) value
    hamiltonian_id.npy    (n_ham,)       optional: id of each Hamiltonian in the full
                                         generated grid (subsets made by
                                         gauges.derive); absent means 0..n_ham-1
    disorder.npy          (n_ham or 1, families, n_cells)  disordered datasets only:
                                         unscaled bond pattern (models.py); one row
                                         when a single pattern is shared ("fixed")
    winding_clean.npy     (n_ham,)       disordered datasets only: exact winding of the
                                         clean chain at the same (t1, t2)
    twist_gap.npy         (n_ham,)       disordered QWZ only: smallest gap at half filling
                                         over the boundary-twist grid of the label
    min_spacing.npy       (n_ham,)       smallest gap between consecutive eigenvalues
                                         (disordered datasets: how far the k / -k
                                         pairs are split)
    metadata.json                        parameters, library versions, conventions

Arrays are plain .npy, so large datasets can be opened memory-mapped. QWZ
eigenvectors are complex (complex128 by default; N = 2 L^2), stored as rows like the
real SSH ones; eigenvalues stay real.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import scipy.linalg

from . import models

DRIVERS = ("numpy", "ev", "evd", "evr", "evx")
ARRAYS = ("eigenvectors", "eigenvalues", "params", "grid_index", "winding_numeric",
          "winding_exact", "hamiltonian_id")
OPTIONAL = ("winding_clean", "min_spacing", "twist_gap")  # per Hamiltonian, copied/subset by derive
LABEL_TOL = 1e-3  # disordered winding: |mean ln|t2_n| - mean ln|t1_n|| below this is NaN


def eigh(h: np.ndarray, driver: str) -> tuple[np.ndarray, np.ndarray]:
    """Eigen-decomposition with a named LAPACK path; ascending eigenvalues."""
    if driver == "numpy":
        return np.linalg.eigh(h)
    return scipy.linalg.eigh(h, driver=driver)


def parameter_grid(points: int, lo: float, hi: float,
                   first: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Uniform closed grid, t1 varying slowest (row-major over (t1, t2)).

    `first` gives the first parameter its own range (QWZ: m), otherwise both use [lo, hi].
    """
    g = np.linspace(lo, hi, points)
    g1 = g if first is None else np.linspace(*first, points)
    i, j = np.meshgrid(np.arange(points), np.arange(points), indexing="ij")
    params = np.stack([g1[i.ravel()], g[j.ravel()]], axis=1)
    index = np.stack([i.ravel(), j.ravel()], axis=1)
    return params, index


def generate(out_dir: Path, model: str, n_cells: int, grid_points: int,
             t_range: tuple[float, float], boundary: str, driver: str,
             winding_nk: int, dtype: str = "float64", progress: bool = True,
             disorder: float = 0.0, disorder_pattern: str = "fixed", disorder_seed: int = 0,
             disorder_roll: int = 0, m_range: tuple[float, float] = (-3.0, 3.0),
             twist: tuple[float, float] | None = None, label_theta: int = 8, jobs: int = 1) -> Path:
    """Diagonalize every grid point and save the dataset to out_dir.

    QWZ: the first parameter is m on m_range, the second t on t_range; dtype must be
    complex (complex128 or complex64). SSH ignores m_range. twist: (theta_x, theta_y)
    in units of pi for boundary "twisted" (QWZ). Disordered QWZ: labels are the
    boundary-twist Chern number on a label_theta x label_theta grid (models.chern_twist),
    computed in `jobs` processes.
    """
    if disorder_pattern not in ("fixed", "fresh"):
        raise ValueError("disorder_pattern must be 'fixed' or 'fresh'")
    qwz = model == "qwz"
    if (np.dtype(dtype).kind == "c") != qwz:
        raise ValueError(f"dtype {dtype} does not fit model {model} (QWZ complex, SSH real)")
    out_dir = Path(out_dir)
    params, index = parameter_grid(grid_points, *t_range, first=tuple(m_range) if qwz else None)
    n_ham, n = len(params), models.n_sites(model, n_cells)
    if (boundary == "twisted") != (twist is not None):
        raise ValueError("twist is given exactly when boundary == 'twisted'")
    if boundary == "twisted" and not qwz:
        raise ValueError("twisted boundaries are implemented for qwz only")
    theta = None if twist is None else (np.pi * twist[0], np.pi * twist[1])
    pattern = None
    if disorder:
        if disorder_pattern == "fixed":
            pattern = models.disorder_pattern(model, n_cells, np.random.default_rng([disorder_seed]))[None]
        else:
            pattern = np.stack([models.disorder_pattern(model, n_cells, np.random.default_rng([disorder_seed, i]))
                                for i in range(n_ham)])
        pattern = np.roll(pattern, disorder_roll, axis=-1)
    out_dir.mkdir(parents=True, exist_ok=False)

    vecs = np.lib.format.open_memmap(out_dir / "eigenvectors.npy", mode="w+",
                                     dtype=dtype, shape=(n_ham, n, n))
    vals = np.empty((n_ham, n), dtype=np.zeros(0, dtype).real.dtype)
    spacing = np.empty(n_ham)
    start = time.time()
    for i, (t1, t2) in enumerate(params):
        dis = None if pattern is None else pattern[i % len(pattern)]
        w, v = eigh(models.real_space_hamiltonian(model, t1, t2, n_cells, boundary, dis, disorder, theta), driver)
        spacing[i] = np.min(np.diff(w))
        vals[i] = w[::-1]
        vecs[i] = v[:, ::-1].T          # row j = j-th eigenvector, descending energy
        if progress and (i + 1) % max(1, n_ham // 20) == 0:
            print(f"  {i + 1}/{n_ham} Hamiltonians  ({time.time() - start:.0f} s)", flush=True)
    vecs.flush()
    del vecs

    np.save(out_dir / "eigenvalues.npy", vals)
    np.save(out_dir / "params.npy", params)
    np.save(out_dir / "grid_index.npy", index)
    np.save(out_dir / "winding_numeric.npy",
            models.winding_numeric(model, params[:, 0], params[:, 1], winding_nk))
    clean = models.winding_exact(model, params[:, 0], params[:, 1])
    np.save(out_dir / "min_spacing.npy", spacing)
    if pattern is None:
        np.save(out_dir / "winding_exact.npy", clean)
    elif qwz:
        np.save(out_dir / "disorder.npy", pattern)
        np.save(out_dir / "winding_clean.npy", clean)
        lab, gap = qwz_disordered_labels(params, n_cells, pattern, disorder, label_theta, jobs, progress)
        np.save(out_dir / "winding_exact.npy", lab)
        np.save(out_dir / "winding_numeric.npy", lab)
        np.save(out_dir / "twist_gap.npy", gap)
    else:
        np.save(out_dir / "disorder.npy", pattern)
        np.save(out_dir / "winding_clean.npy", clean)
        np.save(out_dir / "winding_exact.npy", models.winding_disordered(
            model, params[:, 0], params[:, 1], pattern, disorder, LABEL_TOL))

    meta = {
        "model": model, "n_cells": n_cells, "n_sites": n, "boundary": boundary,
        "grid_points": grid_points, "t_range": list(t_range), "n_hamiltonians": n_ham,
        "driver": driver, "winding_nk": winding_nk, "dtype": dtype,
        "eigenvector_order": "descending eigenvalue",
        "site_order": ("state 2 (x + L y) + o, o = 0 (a, sigma_z = +1), 1 (b); L = n_cells"
                       if qwz else "A_0, B_0, A_1, B_1, ..."),
        "hoppings": models.HOPPINGS[model],
        "disorder": None if not disorder else {
            "strength": disorder, "pattern": disorder_pattern, "seed": disorder_seed,
            "roll_cells": disorder_roll,
            "rule": ("on-site m_r = m + strength * U(-1/2, 1/2), site x + L y" if qwz else
                     "bond A_n -> B_{n+m}: c_m + strength * U(-1/2, 1/2); families sorted by m"),
            "rng": ("default_rng([seed]), one pattern" if disorder_pattern == "fixed"
                    else "default_rng([seed, i]) for Hamiltonian i"),
            "winding": (f"Chern number over boundary twists, Fukui-Hatsugai on a {label_theta} x "
                        f"{label_theta} theta grid; NaN if the gap there < 1e-6" if qwz else
                        f"1 if mean ln|t2_n| > mean ln|t1_n| else 0; NaN within {LABEL_TOL}"),
        },
        "twist": None if twist is None else {
            "theta_over_pi": list(twist), "gauge": "uniform: phase theta / L on every hop"},
        "parameters": {"ssh1": "(t1, t2)", "qwz": "(m, t)"}.get(
            model, "(T1, T2) renamed (t1, t2); intra/inter-cell hoppings = 1"),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__},
        "blas_lapack": _blas_info(),
        **({"m_range": list(m_range),
            "label": ("winding_exact = Chern number of the lower band (Fukui-Hatsugai convention); "
                      f"winding_numeric = lattice Chern number on a {winding_nk} x {winding_nk} k grid")}
           if qwz else {}),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": round(time.time() - start, 1),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    return out_dir


def _labels_chunk(args) -> list:
    rows, n_cells, onsite, n_theta = args
    return [models.chern_twist(m, t, n_cells, o, n_theta) for (m, t), o in zip(rows, onsite)]


def qwz_disordered_labels(params: np.ndarray, n_cells: int, pattern: np.ndarray, strength: float,
                          n_theta: int = 8, jobs: int = 1, progress: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Boundary-twist Chern numbers and twist-grid gaps of disordered QWZ lattices (parallel)."""
    from concurrent.futures import ProcessPoolExecutor
    onsite = strength * pattern[:, 0] if len(pattern) > 1 else np.repeat(strength * pattern[:, 0], len(params), 0)
    step = 50
    tasks = [(params[s:s + step], n_cells, onsite[s:s + step], n_theta) for s in range(0, len(params), step)]
    out, start = [], time.time()
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for j, res in enumerate(ex.map(_labels_chunk, tasks)):
            out += res
            if progress and (j + 1) % max(1, len(tasks) // 10) == 0:
                print(f"  labels {min((j + 1) * step, len(params))}/{len(params)}  ({time.time() - start:.0f} s)",
                      flush=True)
    a = np.array(out, float)
    return a[:, 0], a[:, 1]


def _blas_info() -> str:
    try:
        cfg = np.show_config(mode="dicts")
        b = cfg["Build Dependencies"]["blas"]
        return f"{b.get('name')} {b.get('version')}"
    except Exception:  # noqa: BLE001 - informational only
        return "unknown"


def load(path: Path, mmap: bool = True) -> dict:
    """Load a dataset directory; eigenvectors are memory-mapped by default."""
    path = Path(path)
    data = {"metadata": json.loads((path / "metadata.json").read_text())}
    meta = data["metadata"]
    hop = meta.get("hoppings", models.HOPPINGS["ssh2"] if meta.get("model") == "ssh2" else None)
    if hop != models.HOPPINGS.get(meta.get("model")):
        raise ValueError(f"{path} was made with another hopping convention ({hop or 'SSH-1 before '
                         f'2026-11-23: t2 on B_n-A_(n+1)'}); regenerate it with "
                         f"scripts/generate_dataset.py (see sshgauge/models.py)")
    for name in ARRAYS:
        f = path / f"{name}.npy"
        if name == "hamiltonian_id" and not f.exists():
            data[name] = np.arange(len(data["params"]))
            continue
        data[name] = np.load(f, mmap_mode="r" if (mmap and name == "eigenvectors") else None)
    for name in OPTIONAL + ("disorder",):
        if (path / f"{name}.npy").exists():
            data[name] = np.load(path / f"{name}.npy")
    if (meta.get("disorder") is not None) != ("disorder" in data):
        raise ValueError(f"{path}: disorder metadata and disorder.npy do not match")
    return data


def hamiltonian(data: dict, i: int) -> np.ndarray:
    """Real-space Hamiltonian of entry i of a loaded dataset (with its disorder, if any)."""
    meta = data["metadata"]
    dis = data.get("disorder")
    strength = 0.0
    if dis is not None:
        strength = meta["disorder"]["strength"]
        dis = dis[0] if len(dis) == 1 else dis[i]
    tw = meta.get("twist")
    theta = None if tw is None else tuple(np.pi * np.asarray(tw["theta_over_pi"]))
    return models.real_space_hamiltonian(meta["model"], *data["params"][i], meta["n_cells"],
                                         meta["boundary"], dis, strength, theta)


def to_rows(data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Original paper layout: one row per eigenvector.

    Returns (X, info): X is (n_ham * N, N) eigenvector coordinates; info is
    (n_ham * N, 5) with columns t1, t2, hamiltonian id, eigenvalue, winding_exact.
    """
    v = np.asarray(data["eigenvectors"])
    n_ham, n, _ = v.shape
    rep = np.repeat(np.arange(n_ham), n)
    info = np.column_stack([data["params"][rep], data["hamiltonian_id"][rep],
                            data["eigenvalues"].reshape(-1), data["winding_exact"][rep]])
    return v.reshape(n_ham * n, n), info
