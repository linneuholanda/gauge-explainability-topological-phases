"""Save a gauge-transformed copy of an eigenvector dataset.

The source dataset is found from the same options as scripts/generate_dataset.py
(standard names, sshgauge/naming.py); the defaults are the original setup. Examples
(from the repository root):

    uv run scripts/derive_gauge.py random_rotation --seed 0
    uv run scripts/derive_gauge.py parity --cell 10
    uv run scripts/derive_gauge.py anchor --site 0 --model ssh2
    uv run scripts/derive_gauge.py shift --cells 7 --n-cells 110
    uv run scripts/derive_gauge.py random_rotation --seed 3 --n-cells 110 --sample 0.2
    uv run scripts/derive_gauge.py parity --cell 10 --indices ids.npy
    uv run scripts/derive_gauge.py plane_wave --site 0 --model qwz
    uv run scripts/derive_gauge.py random_phase --seed 0 --model qwz
    uv run scripts/derive_gauge.py anchor --site 0 --source data/ssh1_L50_periodic_numpy_g81__random_rotation_seed0

The first writes data/ssh1_L50_periodic_numpy_g81__random_rotation_seed0. --source
names the source folder explicitly (e.g. to chain transformations) and overrides the
dataset options. The output goes next to the source, in the same format; its
metadata.json records the transformation. Eigenvectors are written to disk as they
are computed, so memory use stays small. --sample or --indices keep only part of
the Hamiltonians (positions in the source); random gauges give each Hamiltonian the
same draw as in a full derivation. Gauges are described in sshgauge/gauges.py.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from sshgauge import dataset, gauges, models, naming  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("gauge", choices=gauges.GAUGES)
    g = p.add_argument_group("gauge")
    g.add_argument("--seed", type=int, help="seed for random gauges (default 0)")
    g.add_argument("--cells", type=int, default=0, help="shift: translation in unit cells")
    g.add_argument("--cell", type=int, default=0, help="parity: inversion centre (unit cell)")
    g.add_argument("--site", type=int, default=0,
                   help="anchor, plane_wave: first anchor site (state index, 0..N-1)")
    g.add_argument("--tol", type=float, help="degeneracy tolerance (default 1e-8 for float64)")
    naming.add_base_arguments(p, models.MODELS, dataset.DRIVERS)
    p.add_argument("--source", type=Path, help="source dataset folder (overrides the dataset options)")
    s = p.add_argument_group("subset")
    sub = s.add_mutually_exclusive_group()
    sub.add_argument("--sample", type=float, metavar="FRACTION",
                     help="keep a random fraction of the Hamiltonians (sorted by position)")
    sub.add_argument("--indices", type=Path, metavar="FILE.npy",
                     help="keep these Hamiltonians (1-D integer array, positions in the source)")
    s.add_argument("--sample-seed", type=int, default=0, help="seed for --sample (default 0)")
    p.add_argument("--name", help="output folder name (default: the standard name)")
    a = naming.resolve(p.parse_args())

    source = a.source or a.data_dir / naming.base_name_from_args(a)
    if not (source / "metadata.json").exists():
        hint = "" if a.source else ("; generate it with: uv run scripts/generate_dataset.py "
                                    + naming.base_options(a)).rstrip()
        p.error(f"no dataset at {source}{hint}")
    param = {"shift": a.cells, "parity": a.cell, "anchor": a.site, "plane_wave": a.site}.get(a.gauge, 0)
    seed = (0 if a.seed is None else a.seed) if a.gauge in gauges.SEEDED else None
    n_ham = dataset.load(source)["metadata"]["n_hamiltonians"]
    indices = None
    if a.sample is not None:
        if not 0 < a.sample <= 1:
            p.error("--sample must be in (0, 1]")
        rng = np.random.default_rng(a.sample_seed)
        indices = np.sort(rng.choice(n_ham, max(1, round(a.sample * n_ham)), replace=False))
    elif a.indices is not None:
        indices = np.load(a.indices)
    out = source.parent / (a.name or naming.derived_name(
        source, a.gauge, seed, param, indices=None if a.sample is not None else indices,
        sample=a.sample, sample_seed=a.sample_seed))
    if out.exists():
        p.error(f"{out} already exists; choose another --name or delete it")

    print(f"Deriving {out.name}")
    gauges.derive(source, out, a.gauge, seed=seed, param=param, tol=a.tol, indices=indices)
    check = gauges.verify(dataset.load(out))
    print(f"Saved to {out}")
    print(f"  check on {check['sample']} Hamiltonians: max |Hv - Ev| = {check['max_residual']:.1e}, "
          f"max |VV^T - 1| = {check['max_orthonormality_error']:.1e}")


if __name__ == "__main__":
    main()
