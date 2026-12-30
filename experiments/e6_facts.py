"""E6 facts (no learner): open SSH-1 chains as a gauge-fixing route, before registration.

The open chain of L = 50 cells (t2 on A_n-B_{n+1}, sites A_n = 2n, B_n = 2n + 1) runs
B_0 -t1- A_0 -t2- B_1 - ... - B_49 -t1- A_49: it starts and ends on t1 bonds and is
symmetric under the reversal j -> 99 - j (B_n <-> A_{49-n}), whose centre is the t2 bond
A_24-B_25. Facts:
  * every eigenvector in a nondegenerate block is a reversal eigenstate, psi(99 - j) = p psi(j);
  * which Hamiltonians have blocks below the 1e-8 degeneracy tolerance (the edge pair), their labels;
  * set sizes of the SSH-1 protocol on this grid.

    uv run experiments/e6_facts.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sshgauge import dataset, ensembling, gauges, naming  # noqa: E402

OUT = ROOT / "results" / "e6"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = dataset.load(naming.path(model="ssh1", n_cells=50, boundary="open"))
    vals, vecs = d["eigenvalues"], d["eigenvectors"]
    sets = ensembling.split_sets(d, ensembling.PAPER["ssh1"])
    ok = sets["pool"] | sets["test"]
    labels = sets["labels"]
    worst, n_nondeg, n_deg_ham, deg_sizes, deg_labels, parities = 0.0, 0, 0, {}, [], []
    edge_weight_deg = []
    for h in np.flatnonzero(ok):
        v = np.asarray(vecs[h], dtype=np.float64)
        blocks = gauges.degenerate_blocks(np.asarray(vals[h]), 1e-8)
        has_deg = False
        for b in blocks:
            s = b.stop - b.start
            if s == 1:
                x = v[b.start]
                p = float(x @ x[::-1])
                worst = max(worst, float(np.abs(x[::-1] - np.sign(p) * x).max()))
                parities.append(np.sign(p))
                n_nondeg += 1
            else:
                has_deg = True
                deg_sizes[s] = deg_sizes.get(s, 0) + 1
                w = (v[b] ** 2)
                edge_weight_deg.append(float((w[:, :6].sum() + w[:, -6:].sum()) / s))
        if has_deg:
            n_deg_ham += 1
            deg_labels.append(int(labels[h]))
    deg_labels = np.array(deg_labels)
    facts = {
        "gapped": int(ok.sum()), "pool": int(sets["pool"].sum()), "test": int(sets["test"].sum()),
        "rays_pool": int(len(np.unique(sets["groups"][sets["pool"]]))),
        "nondegenerate_eigenvectors": n_nondeg,
        "max_reversal_residual_nondegenerate": worst,
        "parity_plus_fraction": float(np.mean(np.array(parities) > 0)),
        "hamiltonians_with_degenerate_block": n_deg_ham,
        "degenerate_block_sizes": {str(k): v for k, v in deg_sizes.items()},
        "degenerate_hamiltonians_by_label": {"W=0": int((deg_labels == 0).sum()), "W=1": int((deg_labels == 1).sum())},
        "degenerate_block_weight_on_edge_cells_0_2_and_47_49_median": float(np.median(edge_weight_deg)) if edge_weight_deg else None,
        "eigenvectors_in_degenerate_blocks_fraction": float(sum(k * v for k, v in deg_sizes.items()) / (100 * ok.sum())),
    }
    (OUT / "facts.json").write_text(json.dumps(facts, indent=1))
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
