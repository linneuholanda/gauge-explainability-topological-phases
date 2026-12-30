"""Generate an SSH eigenvector dataset (one directory under data/).

Examples (from the repository root):

    uv run scripts/generate_dataset.py --model ssh1
    uv run scripts/generate_dataset.py --model ssh2 --n-cells 110
    uv run scripts/generate_dataset.py --model ssh1 --driver evr
    uv run scripts/generate_dataset.py --model ssh1 --boundary open --csv
    uv run scripts/generate_dataset.py --disorder 1e-3 --disorder-pattern fixed
    uv run scripts/generate_dataset.py --model qwz          # 10 x 10 lattice, (m, t) grid

The folder name follows the standard convention (sshgauge/naming.py), e.g.
data/ssh2_L110_periodic_numpy_g81, so other scripts can find a dataset from the
same options; --name overrides it.

Defaults reproduce the original paper's setup: 81 x 81 grid on [-2, 2]^2
(6561 Hamiltonians), 50 unit cells (100 x 100 matrices), periodic boundaries,
numpy's eigh, eigenvectors ordered from highest to lowest eigenvalue. For QWZ
(--model qwz): 81 x 81 grid of (m, t) on [-3, 3] x [-2, 2], a periodic 10 x 10
lattice (200 x 200 complex matrices, ~4.2 GB in complex128); labels are Chern numbers.
"""

from __future__ import annotations

import os

# Single-threaded BLAS: much faster for many small matrices. Must be set before numpy loads.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sshgauge import dataset, models, naming  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    naming.add_base_arguments(p, models.MODELS, dataset.DRIVERS)
    p.add_argument("--winding-nk", type=int, default=100,
                   help="k points for the numerical winding of Eq. (24)")
    p.add_argument("--label-theta", type=int, default=8,
                   help="disordered QWZ: boundary-twist grid for the Chern label (n x n)")
    p.add_argument("--jobs", type=int, default=1, help="disordered QWZ: processes for the labels")
    p.add_argument("--name", help="dataset folder name (default: the standard name)")
    p.add_argument("--csv", action="store_true",
                   help="also write eigenvectors.csv, one row per eigenvector (large)")
    a = naming.resolve(p.parse_args())
    if a.disorder and a.model not in ("ssh1", "qwz"):
        p.error("--disorder is implemented for ssh1 and qwz only")
    if a.boundary == "twisted" and a.model != "qwz":
        p.error("--boundary twisted is implemented for qwz only")
    if a.csv and a.model == "qwz":
        p.error("--csv writes real eigenvectors only")
    if a.disorder < 0:
        p.error("--disorder must be >= 0")

    name = a.name or naming.base_name_from_args(a)
    out = a.data_dir / name
    if out.exists():
        p.error(f"{out} already exists; choose another --name or delete it")

    n_ham, n = a.grid_points ** 2, models.n_sites(a.model, a.n_cells)
    size_gb = n_ham * n * n * np.dtype(a.dtype).itemsize / 1e9
    print(f"Generating {name}: {n_ham} Hamiltonians, {n} x {n}, eigenvectors ~{size_gb:.2f} GB")

    dataset.generate(out, a.model, a.n_cells, a.grid_points, (a.t_min, a.t_max),
                     a.boundary, a.driver, a.winding_nk, a.dtype, disorder=a.disorder,
                     disorder_pattern=a.disorder_pattern, disorder_seed=a.disorder_seed,
                     disorder_roll=a.disorder_roll, m_range=(a.m_min, a.m_max),
                     twist=tuple(a.twist) if a.boundary == "twisted" else None,
                     label_theta=a.label_theta, jobs=a.jobs)

    d = dataset.load(out)
    we, wn = d["winding_exact"], d["winding_numeric"]
    near = ~np.isfinite(wn) | (np.abs(wn - np.round(wn)) > 0.01)
    labels, counts = np.unique(we[np.isfinite(we)].astype(int), return_counts=True)
    print(f"Saved to {out}")
    sym = "C" if a.model == "qwz" else "W"
    print(f"  labels: " + ", ".join(f"{sym}={l}: {c}" for l, c in zip(labels, counts))
          + f", gapless: {int(np.sum(~np.isfinite(we)))}")
    if a.model == "qwz" and a.disorder:
        print(f"  labels: boundary-twist Chern number on a {a.label_theta} x {a.label_theta} theta grid")
    elif a.model == "qwz":
        print(f"  lattice Chern number ({a.winding_nk} x {a.winding_nk} k grid) differs from C at "
              f"{int(np.sum(np.isfinite(we) & (wn != we)))} gapped points")
    else:
        print(f"  near-boundary (|W_numeric - integer| > 0.01, paper's test criterion): {int(near.sum())}")
    sp = d["min_spacing"]
    print(f"  smallest eigenvalue spacing per Hamiltonian: median {np.median(sp):.2e}, "
          f"min {sp.min():.2e}; below 1e-8 (treated as degenerate by gauges.py): {int(np.sum(sp < 1e-8))}")
    if "winding_clean" in d:
        wc = d["winding_clean"]
        same = np.isfinite(we) & np.isfinite(wc) & (we == wc)
        print(f"  labels vs clean chain: same {int(same.sum())}, changed "
              f"{int(np.sum(np.isfinite(we) & np.isfinite(wc) & (we != wc)))}, "
              f"defined only with disorder {int(np.sum(np.isfinite(we) & ~np.isfinite(wc)))}, "
              f"undefined only with disorder {int(np.sum(~np.isfinite(we) & np.isfinite(wc)))}")

    if a.csv:
        x, info = dataset.to_rows(d)
        header = ",".join(["t1", "t2", "hamiltonian", "eigenvalue", "winding"]
                          + [f"x{i}" for i in range(n)])
        with open(out / "eigenvectors.csv", "w") as f:
            f.write(header + "\n")
            for s in range(0, len(x), 10000):
                np.savetxt(f, np.hstack([info[s:s + 10000], x[s:s + 10000]]),
                           delimiter=",", fmt="%.10g")
        print(f"  wrote {out / 'eigenvectors.csv'}")


if __name__ == "__main__":
    main()
