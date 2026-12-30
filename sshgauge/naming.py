"""Standard dataset names, built from the parameter choices.

Base datasets (scripts/generate_dataset.py):

    {model}_L{n_cells}_{boundary}_{driver}_g{grid_points}[_t{lo}to{hi}][_f32]

    ssh1_L50_periodic_numpy_g81          the original setup
    ssh2_L110_open_evr_g81
    ssh1_L50_periodic_numpy_g41_tm1to1   t range [-1, 1] (non-default, so named)
    ssh1_L50_periodic_numpy_g81_dis0p001_fixed_seed0          bond disorder, one
                                         pattern (seed 0) shared by all Hamiltonians
    ssh1_L50_periodic_numpy_g81_dis0p001_fresh_seed0          a new pattern per
                                         Hamiltonian, drawn from default_rng([seed, i])
    ssh1_L50_periodic_numpy_g81_dis0p001_fixed_seed0_roll7    the fixed pattern
                                         translated by 7 cells

    qwz_L10_periodic_numpy_g81           QWZ, 10 x 10 lattice, (m, t) on [-3, 3] x [-2, 2]
    qwz_L8_periodic_numpy_g41_m0to3_c64  m range [0, 3], complex64
    qwz_L10_twisted_numpy_g81_th0p5_0p333333   twist theta = (0.5, 0.333333) pi (uniform gauge)
    qwz_L10_periodic_numpy_g81_dis1_fresh_seed0  on-site m disorder, a fresh pattern per Hamiltonian

The t range (and for QWZ the m range), dtype and disorder appear only when they differ
from the model's defaults (SSH: t in [-2, 2], float64; QWZ: m in [-3, 3], t in
[-2, 2], complex128; no disorder); in numbers '-' is written 'm' and '.' is written 'p'.
For QWZ, L is the linear size of the lattice (2 L^2 states). The k grid of the
numerical winding is not part of the name: it does not change the eigenvectors,
only the stored winding_numeric (recorded in metadata.json).

Gauge variants (scripts/derive_gauge.py) append one block per transformation:

    {base}__random_sign_seed{seed}
    {base}__random_rotation_seed{seed}
    {base}__random_shift_seed{seed}
    {base}__shift_cells{cells}
    {base}__parity_cell{cell}
    {base}__anchor_site{site}
    {base}__random_phase_seed{seed}      (complex eigenvectors)
    {base}__plane_wave_site{site}        (QWZ)

and, for subsets, _sample{fraction}_sampleseed{sample_seed} (from --sample) or
_idx{hash} (from --indices; first 8 hex digits of the SHA-1 of the index array).
Chained derivations append further blocks: {base}__random_rotation_seed0__anchor_site0.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

DEFAULTS = {"model": "ssh1", "n_cells": 50, "boundary": "periodic", "driver": "numpy",
            "grid_points": 81, "t_min": -2.0, "t_max": 2.0, "m_min": -3.0, "m_max": 3.0,
            "dtype": "float64", "disorder": 0.0, "disorder_pattern": "fixed", "disorder_seed": 0,
            "disorder_roll": 0, "twist": (0.5, 1 / 3)}
MODEL_DEFAULTS = {"qwz": {"n_cells": 10, "dtype": "complex128"}}  # overrides of DEFAULTS
_DTYPE_TAG = {"float32": "_f32", "complex64": "_c64"}

_GAUGE_PARAM = {"shift": "cells", "parity": "cell", "anchor": "site", "plane_wave": "site"}
_SEEDED = ("random_sign", "random_rotation", "random_shift", "random_phase")


def defaults(model: str) -> dict:
    """DEFAULTS with the model's overrides (n_cells, dtype)."""
    return {**DEFAULTS, **MODEL_DEFAULTS.get(model, {}), "model": model}


def num(x: float) -> str:
    """Number for a file name: -1.5 -> 'm1p5', 2.0 -> '2', 0.2 -> '0p2'."""
    return f"{float(x):g}".replace("-", "m").replace(".", "p")


def base_name(model: str = "ssh1", n_cells: int | None = None, boundary: str = "periodic",
              driver: str = "numpy", grid_points: int = 81, t_min: float = -2.0,
              t_max: float = 2.0, dtype: str | None = None, disorder: float = 0.0,
              disorder_pattern: str = "fixed", disorder_seed: int = 0,
              disorder_roll: int = 0, m_min: float = -3.0, m_max: float = 3.0,
              twist: tuple[float, float] | None = None) -> str:
    """twist: (theta_x, theta_y) in units of pi, for boundary == "twisted" (default (0.5, 1/3))."""
    dflt = defaults(model)
    n_cells = dflt["n_cells"] if n_cells is None else n_cells
    dtype = dflt["dtype"] if dtype is None else dtype
    name = f"{model}_L{n_cells}_{boundary}_{driver}_g{grid_points}"
    if model == "qwz" and (float(m_min), float(m_max)) != (DEFAULTS["m_min"], DEFAULTS["m_max"]):
        name += f"_m{num(m_min)}to{num(m_max)}"
    if (float(t_min), float(t_max)) != (DEFAULTS["t_min"], DEFAULTS["t_max"]):
        name += f"_t{num(t_min)}to{num(t_max)}"
    if boundary == "twisted":
        tw = DEFAULTS["twist"] if twist is None else twist
        name += f"_th{num(tw[0])}_{num(tw[1])}"
    if dtype != dflt["dtype"]:
        name += _DTYPE_TAG.get(dtype, f"_{dtype}")
    if disorder:
        name += f"_dis{num(disorder)}_{disorder_pattern}_seed{disorder_seed}"
        if disorder_roll:
            name += f"_roll{disorder_roll}"
    return name


def gauge_block(gauge: str, seed: int | None = None, param: int = 0) -> str:
    if gauge in _SEEDED:
        if seed is None:
            raise ValueError(f"gauge {gauge!r} is random; give a seed")
        return f"{gauge}_seed{seed}"
    if gauge in _GAUGE_PARAM:
        return f"{gauge}_{_GAUGE_PARAM[gauge]}{param}"
    raise ValueError(f"unknown gauge {gauge!r}")


def subset_block(indices: np.ndarray | None = None, sample: float | None = None,
                 sample_seed: int = 0) -> str:
    if sample is not None:
        return f"_sample{num(sample)}_sampleseed{sample_seed}"
    if indices is not None:
        digest = hashlib.sha1(np.ascontiguousarray(indices, dtype=np.int64).tobytes())
        return f"_idx{digest.hexdigest()[:8]}"
    return ""


def derived_name(source: str | Path, gauge: str, seed: int | None = None, param: int = 0,
                 indices: np.ndarray | None = None, sample: float | None = None,
                 sample_seed: int = 0) -> str:
    return (f"{Path(source).name}__{gauge_block(gauge, seed, param)}"
            f"{subset_block(indices, sample, sample_seed)}")


def path(gauge: str | None = None, seed: int | None = None, param: int = 0, *,
         data_dir: Path = DATA_DIR, **base) -> Path:
    """Folder of a standard dataset, e.g. path(n_cells=110) or path(gauge="parity", param=10).

    `base` takes the keyword arguments of base_name (defaults: the original setup).
    """
    name = base_name(**base)
    if gauge is not None:
        name = derived_name(name, gauge, seed, param)
    return Path(data_dir) / name


def add_base_arguments(p: argparse.ArgumentParser, models: tuple, drivers: tuple) -> None:
    """Command-line options that determine a base dataset (shared by the scripts)."""
    g = p.add_argument_group("dataset (determines the standard name)")
    g.add_argument("--model", choices=models, default=DEFAULTS["model"])
    g.add_argument("--n-cells", type=int,
                   help="SSH: unit cells (matrix size 2x this; default 50); "
                        "QWZ: linear lattice size L (2 L^2 states; default 10)")
    g.add_argument("--boundary", choices=("periodic", "open", "twisted"), default=DEFAULTS["boundary"],
                   help="twisted: QWZ only, uniform-gauge twist (see --twist)")
    g.add_argument("--twist", type=float, nargs=2, default=DEFAULTS["twist"], metavar=("TX", "TY"),
                   help="twist (theta_x, theta_y) in units of pi for --boundary twisted (default 0.5 0.333...)")
    g.add_argument("--driver", choices=drivers, default=DEFAULTS["driver"],
                   help="eigensolver: numpy.linalg.eigh or a scipy.linalg.eigh LAPACK driver")
    g.add_argument("--grid-points", type=int, default=DEFAULTS["grid_points"],
                   help="points per axis of the (t1, t2) grid")
    g.add_argument("--t-min", type=float, default=DEFAULTS["t_min"])
    g.add_argument("--t-max", type=float, default=DEFAULTS["t_max"])
    g.add_argument("--m-min", type=float, default=DEFAULTS["m_min"], help="QWZ only")
    g.add_argument("--m-max", type=float, default=DEFAULTS["m_max"], help="QWZ only")
    g.add_argument("--dtype", choices=("float64", "float32", "complex128", "complex64"),
                   help="default float64 (SSH), complex128 (QWZ)")
    g.add_argument("--disorder", type=float, default=DEFAULTS["disorder"],
                   help="disorder strength: SSH-1 bonds t_n = t + disorder * U(-1/2, 1/2); "
                        "QWZ on-site m_r = m + disorder * U(-1/2, 1/2)")
    g.add_argument("--disorder-pattern", choices=("fixed", "fresh"),
                   default=DEFAULTS["disorder_pattern"],
                   help="fixed: one pattern for all Hamiltonians; fresh: a new one per Hamiltonian")
    g.add_argument("--disorder-seed", type=int, default=DEFAULTS["disorder_seed"])
    g.add_argument("--disorder-roll", type=int, default=DEFAULTS["disorder_roll"],
                   help="translate the disorder pattern by this many cells")
    g.add_argument("--data-dir", type=Path, default=DATA_DIR, help="folder holding the datasets")


def resolve(a: argparse.Namespace) -> argparse.Namespace:
    """Fill the model-dependent defaults (n_cells, dtype) left unset on the command line."""
    for key in ("n_cells", "dtype"):
        if getattr(a, key, None) is None:
            setattr(a, key, defaults(a.model)[key])
    complex_ = a.dtype.startswith("complex")
    if complex_ != (a.model == "qwz"):
        raise SystemExit(f"--dtype {a.dtype} does not fit --model {a.model} "
                         "(QWZ eigenvectors are complex, SSH ones real)")
    return a


def base_name_from_args(a: argparse.Namespace) -> str:
    return base_name(a.model, a.n_cells, a.boundary, a.driver, a.grid_points,
                     a.t_min, a.t_max, a.dtype, a.disorder, a.disorder_pattern,
                     a.disorder_seed, a.disorder_roll, a.m_min, a.m_max, tuple(a.twist))


def base_options(a: argparse.Namespace) -> str:
    """The non-default dataset options of `a`, as command-line text."""
    out = []
    for key, default in {**defaults(a.model), "model": DEFAULTS["model"]}.items():
        if ((key.startswith("disorder_") and not a.disorder) or (key.startswith("m_") and a.model != "qwz")
                or (key == "twist" and a.boundary != "twisted")):
            continue
        value = getattr(a, key)
        if key == "twist":
            if tuple(value) != tuple(default):
                out.append(f"--twist {value[0]} {value[1]}")
            continue
        if value != default:
            out.append(f"--{key.replace('_', '-')} {value}")
    if Path(getattr(a, "data_dir", DATA_DIR)) != DATA_DIR:
        out.append(f"--data-dir {a.data_dir}")
    return " ".join(out)
