"""E8 post hoc (2026-12-30, after scoring; not registered): sublattice structure of the SSH-2 signatures.

The parity signatures' top sites are all even (A sublattice). Remove the per-sublattice mean (a translation-
invariant background) and recompute the S2 cosines; report sublattice shares.

    uv run experiments/e8_posthoc.py
"""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results" / "e8"
B = "ssh2_L50_periodic_numpy_g81__"
sig = {k: np.load(R / (B + s) / "X" / "signature.npy") for k, s in
       (("parity0", "parity_cell0"), ("parity10", "parity_cell10"), ("random_rotation", "random_rotation_seed0"))}
cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))  # noqa: E731


def centre(s):
    s = s.copy()
    s[0::2] -= s[0::2].mean()
    s[1::2] -= s[1::2].mean()
    return s


out = {k: {"A_share": float(v[0::2].sum() / v.sum()),
           "relative_std": float(v.std() / v.mean())} for k, v in sig.items()}
out["cos_rolled_centred"] = cos(centre(sig["parity10"]), np.roll(centre(sig["parity0"]), 20))
out["cos_unrolled_centred"] = cos(centre(sig["parity10"]), centre(sig["parity0"]))
(R / "posthoc_sublattice.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
