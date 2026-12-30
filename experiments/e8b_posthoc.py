"""E8b post hoc (2026-12-30, after scoring; not registered): why does the raw random-rotation forest of E8 beat
the invariant forest on validation per eigenvector (0.619 vs 0.563) but not on test (0.408 vs 0.458)?

One round (round 0's training draw), forest on raw X (random rotation) and on (c, p, q); validation accuracy per
eigenvalue rank, split into the k = 0, pi states, the pairs, and the 170 Hamiltonians with cross-k degeneracies;
also the accuracy on validation points whose nearest grid neighbours (4-neighbourhood) are in training.

    uv run experiments/e8b_posthoc.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from e8b_ssh2 import P, train_mask  # noqa: E402
from sshgauge import dataset, ensembling, features, models, naming  # noqa: E402

d = dataset.load(Path(str(naming.path(model="ssh2")) + "__random_rotation_seed0"))
sets = ensembling.split_sets(d, P)
lab = sets["labels"]
X = np.asarray(d["eigenvectors"])
inv = features.bilinear_invariants(X)
tr, seed = train_mask(sets, 0)
val = sets["pool"] & ~tr
out = {}
k_of = None
# wavenumber of each eigenvector: |q| from c = cos k (rounded on the grid)
L = 50
qabs = np.rint(np.arccos(np.clip(inv[..., 0], -1, 1)) * L / (2 * np.pi)).astype(int)
for name, x in (("raw_rr", X), ("invariants", inv)):
    clf = ensembling.make_classifier(P, random_state=seed, jobs=4)
    clf.fit(x[tr].reshape(-1, x.shape[-1]), np.repeat(lab[tr], x.shape[1]))
    pred = clf.predict(x[val].reshape(-1, x.shape[-1])).reshape(val.sum(), -1)
    ok = pred == lab[val][:, None]
    qv = qabs[val]
    out[name] = {"eig_val": float(ok.mean()),
                 "k0_pi": float(ok[(qv == 0) | (qv == L // 2)].mean()),
                 "pairs": float(ok[(qv > 0) & (qv < L // 2)].mean()),
                 "by_q": {int(q): round(float(ok[qv == q].mean()), 3) for q in range(L // 2 + 1)}}
    # neighbour-in-training effect
    gi = d["grid_index"]
    idx = {tuple(g): i for i, g in enumerate(gi)}
    nb = np.array([sum(tr[idx[(a + da, b + db)]] for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1))
                       if (a + da, b + db) in idx) for a, b in gi[val]])
    out[name]["by_n_train_neighbours"] = {int(n): round(float(ok[nb == n].mean()), 3) for n in np.unique(nb)}
print(json.dumps(out, indent=1))
(ROOT / "results/e8b/posthoc_raw_vs_invariants.json").write_text(json.dumps(out, indent=1))
