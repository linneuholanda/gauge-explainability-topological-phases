"""E15 post hoc (not registered, written after scoring): does one position of h~ determine W on D1?

For each q, the gapped D1 inputs are sorted by the phase theta_q on the circle. If the labels form
few arcs separated by gaps, a single position is an exact rule (axis-aligned on (cos, sin)).
Reports per q: number of label arcs, the smallest angular gap between differently labelled inputs.

    uv run experiments/e15_posthoc.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT))
from e15_facts import L, d1  # noqa: E402

_, sets, x = d1()
ok = sets["pool"] | sets["test"]
y = sets["labels"][ok]
th = np.arctan2(x[ok][..., 1], x[ok][..., 0])
rows = {}
for q in range(L):
    o = np.argsort(th[:, q])
    t, lab = th[o, q], y[o]
    change = np.flatnonzero(lab != np.roll(lab, -1))
    gaps = (np.roll(t, -1) - t)[change] % (2 * np.pi)
    rows[q] = {"arcs": int(len(change)), "min_gap_rad": float(gaps.min()) if len(change) else None}
exact = [q for q, r in rows.items() if r["arcs"] <= 4 and r["min_gap_rad"] and r["min_gap_rad"] > 1e-6]
out = {"positions_with_at_most_4_arcs": exact, "per_q": rows}
(ROOT / "results" / "e15" / "posthoc_single_position.json").write_text(json.dumps(out, indent=1))
print("positions where one phase determines W with <= 4 arcs:", len(exact), "of", L)
for q in (0, 1, 5, 12, 24, 25): print(q, rows[q])
