"""Score E6 (B1-B3, registered 2026-12-29 in PREDICTIONS.md) from results/e6/.

    uv run experiments/e6_score.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "e6"
RUNS = {"open_rr": "ssh1_L50_open_numpy_g81__random_rotation_seed0",
        "periodic_rr": "ssh1_L50_periodic_numpy_g81__random_rotation_seed0",
        "open_solver": "ssh1_L50_open_numpy_g81"}
CENTRE = np.arange(44, 56)                                   # cells 22-27
EDGE = np.r_[np.arange(0, 6), np.arange(94, 100)]           # cells 0-2, 47-49


def load(name):
    d = R / RUNS[name] / "X"
    s = json.loads((d / "summary.json").read_text())
    sig = np.load(d / "signature.npy").astype(float)
    sig = sig / sig.sum()
    top = np.argsort(sig)[::-1][:6]
    return {"rounds": s["rounds"], "accuracy": s["accuracy_mean"], "top6_share": float(sig[top].sum()),
            "top6_sites": top.tolist(), "top6_in_centre": int(np.isin(top, CENTRE).sum()),
            "edge_share": float(sig[EDGE].sum()), "centre_share": float(sig[CENTRE].sum()),
            "cells_24_25_share": float(sig[48:52].sum())}, sig


def main() -> None:
    out, sigs = {}, {}
    for k in RUNS:
        out[k], sigs[k] = load(k)
    o, p = out["open_rr"], out["periodic_rr"]
    out["cos_open_solver_vs_rr"] = float(sigs["open_solver"] @ sigs["open_rr"]
                                         / np.linalg.norm(sigs["open_solver"]) / np.linalg.norm(sigs["open_rr"]))
    sc = {"B1a_top6>=0.5": o["top6_share"] >= 0.5, "B1b_control_top6<=0.12": p["top6_share"] <= 0.12,
          "B2a_>=4_top6_in_cells_22_27": o["top6_in_centre"] >= 4, "B2b_edge_share<=0.12": o["edge_share"] <= 0.12,
          "B3_eig_val>=0.93": o["accuracy"]["eig_val"] >= 0.93, "B3_ham_val>=0.98": o["accuracy"]["ham_val"] >= 0.98}
    sc["falsifier_fired"] = o["top6_share"] < 0.3 or o["edge_share"] > 0.3
    out["scores"] = sc
    (R / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
