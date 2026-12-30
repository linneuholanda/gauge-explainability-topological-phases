"""E8d: raw - invariant gap by distance to the nearest training point (registered 2026-12-30, D1-D2).

Reads results/e8d/block{1,3,9}.json and block{b}_val.npz (e8c_block.py --save), checks they reproduce
results/e8c/block{b}.json, and writes results/e8d/summary.json.

    uv run experiments/e8d_distance.py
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
R, OLD = ROOT / "results/e8d", ROOT / "results/e8c"
BINS = (("d=1", lambda x: x <= 1.0 + 1e-9), ("d=sqrt2", lambda x: (x > 1.0 + 1e-9) & (x < 2 - 1e-9)),
        ("d>=2", lambda x: x >= 2 - 1e-9))
out = {}
for b in (1, 3, 9):
    new = json.loads((R / f"block{b}.json").read_text())["mean"]
    old = json.loads((OLD / f"block{b}.json").read_text())["mean"]
    out[f"b{b}_reproduces_e8c"] = max(abs(new[k] - old[k]) for k in old) < 1e-12
    z = np.load(R / f"block{b}_val.npz")
    dist, acc = [], {k: [] for k in ("raw_eig", "invariants_eig", "raw_ham", "invariants_ham")}
    for r in range(5):
        tr, _ = block_train(sets, d["grid_index"], b, r)
        val = z[f"r{r}_val"]
        assert np.array_equal(val, np.flatnonzero(sets["pool"] & ~tr))
        dist.append(cKDTree(gi[tr]).query(gi[val])[0])
        for k in acc:
            acc[k].append(z[f"r{r}_{k}"].astype(float))
    dist = np.concatenate(dist)
    acc = {k: np.concatenate(v) for k, v in acc.items()}
    bins = {}
    for name, f in BINS:
        m = f(dist)
        bins[name] = {"n": int(m.sum()),
                      "raw_eig": float(acc["raw_eig"][m].mean()), "inv_eig": float(acc["invariants_eig"][m].mean()),
                      "gap_eig": float(acc["raw_eig"][m].mean() - acc["invariants_eig"][m].mean()),
                      "gap_ham": float(acc["raw_ham"][m].mean() - acc["invariants_ham"][m].mean())}
    out[f"b{b}"] = bins
g = {k: v["gap_eig"] for k, v in out["b9"].items()}
out["scores"] = {"D1_gap_far_le_0.015": g["d>=2"] <= 0.015,
                 "D2_gap_d1_ge_0.04": g["d=1"] >= 0.04,
                 "D2_monotone": g["d=1"] > g["d=sqrt2"] > g["d>=2"],
                 "falsifier_fired": g["d>=2"] >= 0.025}
(R / "summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
