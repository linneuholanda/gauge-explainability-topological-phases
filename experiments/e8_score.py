"""E8 scoring (registered 2026-12-30, PREDICTIONS.md, S1-S3): SSH-2 signatures by gauge.

Reads results/e8/<dataset>/X/{summary.json,signature.npy} for parity cell 0, parity cell 10 and random
rotation (5 rounds each, e0_reproduce.py with the paper's SSH-2 protocol) and writes results/e8/summary.json.

    uv run experiments/e8_score.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "e8"
BASE = "ssh2_L50_periodic_numpy_g81__"
RUNS = {"parity0": "parity_cell0", "parity10": "parity_cell10", "random_rotation": "random_rotation_seed0"}


def cos(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def main() -> None:
    out, sig = {}, {}
    for key, suffix in RUNS.items():
        d = RES / (BASE + suffix) / "X"
        s = np.load(d / "signature.npy")
        sig[key] = s
        summ = json.loads((d / "summary.json").read_text())
        top = np.argsort(s)[::-1][:6]
        out[key] = {"summary": summ, "top6_sites": top.tolist(), "top6_share": float(s[top].sum() / s.sum())}
    rolled = np.roll(sig["parity0"], 20)                 # cell 0 -> cell 10 is 20 sites
    out["S2_cos_rolled"] = cos(sig["parity10"], rolled)
    out["S2_cos_unrolled"] = cos(sig["parity10"], sig["parity0"])
    sc = {"S1_parity0_share_ge_0.30": out["parity0"]["top6_share"] >= 0.30,
          "S1_rr_share_le_0.15": out["random_rotation"]["top6_share"] <= 0.15,
          "S2_cos_rolled_ge_0.9": out["S2_cos_rolled"] >= 0.9,
          "S2_gap_ge_0.2": out["S2_cos_rolled"] - out["S2_cos_unrolled"] >= 0.2}
    for key in RUNS:
        m = out[key]["summary"]
        v = m["accuracy_mean"]["eig_val"]
        out[key]["eig_val"] = v
        sc[f"S3_{key}_eig_val_in_0.45_0.65"] = v is not None and 0.45 <= v <= 0.65
    sc["falsifier_fired"] = not (sc["S1_parity0_share_ge_0.30"] and sc["S1_rr_share_le_0.15"]
                                 and sc["S2_cos_rolled_ge_0.9"] and sc["S2_gap_ge_0.2"])
    out["scores"] = sc
    (RES / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (v if k == "scores" or not isinstance(v, dict) else
                          {a: b for a, b in v.items() if a != "summary"}) for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
