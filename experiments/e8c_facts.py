"""E8c facts (no learner): distance from validation points to the nearest training point (grid units) and
validation class composition, for point split (b = 1) and block splits b = 3, 9; 5 rounds each.

    uv run experiments/e8c_facts.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from e8c_split import block_train  # noqa: E402
from sshgauge import dataset, ensembling, naming  # noqa: E402

d = dataset.load(Path(str(naming.path(model="ssh2")) + "__random_rotation_seed0"))
sets = ensembling.split_sets(d, ensembling.PAPER["ssh2"])
gi = d["grid_index"].astype(float)
out = {}
for b in (1, 3, 9):
    dist, frac, comp = [], [], []
    for r in range(5):
        tr, _ = block_train(sets, d["grid_index"], b, r)
        val = sets["pool"] & ~tr
        dd, _ = cKDTree(gi[tr]).query(gi[val])
        dist.append(dd)
        frac.append(tr.sum() / sets["pool"].sum())
        comp.append([float(np.mean(sets["labels"][val] == c)) for c in (-1, 0, 1, 2)])
    dist = np.concatenate(dist)
    out[f"b{b}"] = {"train_fraction_of_pool": float(np.mean(frac)),
                    "val_nn_distance_median": float(np.median(dist)), "val_nn_distance_mean": float(dist.mean()),
                    "val_share_nn_distance_1": float(np.mean(dist <= 1.0)),
                    "val_composition_W-1_0_1_2": np.mean(comp, 0).round(4).tolist()}
(ROOT / "results/e8c/facts.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
