"""Fig. 4 of the paper: attribution methods x gauges for SSH-1 eigenvector inputs (E12a, forest).

Reads the per-round attribution profiles saved by experiments/e12a_* in results/e12a/<gauge>.json (5 rounds,
50 cells, 10% training) and plots per-cell shares (A + B sites summed, normalized to sum |.| = 1, mean over
rounds) for five methods: impurity, permutation, path-dependent TreeSHAP, interventional TreeSHAP, and
on-manifold Shapley values (exact label, validation reference set). The uniform share 1/50 is marked.

    uv run experiments/fig4_methods_gauges.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "fig4_methods_gauges.pdf"
GAUGES = [("NumPy", "numpy"), ("NumPy, shifted 7", "shift7"), ("Inversion, cell 0", "parity0"),
          ("Inversion, cell 10", "parity10"), ("Random sign", "random_sign"), ("Random rotation", "random_rotation")]
METHODS = [("Impurity", "impurity"), ("Permutation", "permutation"), ("TreeSHAP (path)", "shap_path"),
           ("TreeSHAP (interv.)", "shap_int"), ("On-manifold Shapley", "onmanifold")]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
LINE = "#257de0"  # categorical slot 1
N = 50


def cell_profile(rnd, method):
    p = rnd["profiles"][method]
    if method == "onmanifold":
        v = np.asarray(p["val_ref"]["exact"]["share"], float)
    else:
        s = np.asarray(p["forest"], float)
        v = s[0::2] + s[1::2]
    return v / np.abs(v).sum()


def main() -> None:
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "font.family": "serif"})
    fig, axes = plt.subplots(len(GAUGES), len(METHODS), figsize=(7.0, 6.2), sharex=True, sharey="col",
                             constrained_layout=True)
    for i, (gname, gfile) in enumerate(GAUGES):
        R = json.loads((ROOT / "results" / "e12a" / f"{gfile}.json").read_text())["rounds"]
        for j, (mname, mkey) in enumerate(METHODS):
            ax = axes[i, j]
            v = np.mean([cell_profile(r, mkey) for r in R], 0)
            ax.axhline(1 / N, color=GRID, lw=0.8)
            ax.plot(np.arange(N), v, color=LINE, lw=1.0)
            ax.set_xlim(0, N - 1)
            ax.set_xticks([0, 25, 49])
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if i == 0:
                ax.set_title(mname, fontsize=7.5, color=INK)
            if j == 0:
                ax.set_ylabel(gname, fontsize=7.5, color=INK)
            if i == len(GAUGES) - 1:
                ax.set_xlabel("cell")
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
