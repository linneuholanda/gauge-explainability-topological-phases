"""Fig. 5 of the paper: E10 difficulty curves (SSH-1, 50 cells, random signs).

Reads results/e10/{clean,dis1,dis4}.json (10 rounds per cell) and plots per-Hamiltonian accuracy against the
distance to the phase boundary |Lambda| (bins of results/e10) at training fraction f = 0.1, for clean data
and disorder delta = 1 and 4, plus overall accuracy against f on clean data. Inputs: eigenvectors X
(tree, ensembled), invariant coordinates INV (1-NN), projector rows P (tree, 1-NN), bond amplitudes H (1-NN).
Bins with fewer than 50 Hamiltonians on average (results/e10/summary.json, min_bin) are not drawn.

    uv run experiments/fig5_difficulty.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "fig5_difficulty.pdf"
SERIES = [("X/tree", "$X$, tree"), ("INV/1nn", "INV, 1-NN"), ("P/tree", "$P$, tree"), ("P/1nn", "$P$, 1-NN"),
          ("H/1nn", "$H$, 1-NN")]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # categorical slots 1-5, fixed order
MARKERS = ["o", "s", "^", "D", "v"]
DATA = [("clean", r"clean, $f=0.1$"), ("dis1", r"$\delta=1$, $f=0.1$"), ("dis4", r"$\delta=4$, $f=0.1$")]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
BINS = ["0", ".05", ".1", ".2", ".4", ".8", "1.6"]


def main() -> None:
    min_bin = json.loads((ROOT / "results/e10/summary.json").read_text())["min_bin"]
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "font.family": "serif"})
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.3), constrained_layout=True)
    for ax, (name, title) in zip(axes[:3], DATA):
        cells = json.loads((ROOT / f"results/e10/{name}.json").read_text())["cells"]
        for (key, lab), c, mk in zip(SERIES, COLORS, MARKERS):
            e = cells[f"{key}/0.1"]
            y = np.array(e["ham_bins"], float)
            y[np.array(e["count_bins"]) < min_bin] = np.nan
            ax.plot(np.arange(len(y)), y, color=c, marker=mk, ms=3, lw=1.2, label=lab)
        ax.set_title(title, fontsize=7.5, color=INK)
        ax.set_xticks(range(len(BINS)), BINS)
        ax.set_xlabel(r"$|\Lambda|$ (bin lower edge)")
    clean = json.loads((ROOT / "results/e10/clean.json").read_text())
    fr = clean["fractions"]
    for (key, lab), c, mk in zip(SERIES, COLORS, MARKERS):
        axes[3].plot(fr, [clean["cells"][f"{key}/{f}"]["ham"] for f in fr], color=c, marker=mk, ms=3, lw=1.2)
    axes[3].set(xscale="log", title="clean, all bins", xlabel="training fraction $f$")
    axes[3].title.set_fontsize(7.5)
    for ax in axes:
        ax.set_ylim(0.45, 1.02)
        ax.axhline(0.5, color=GRID, lw=0.8, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("accuracy per Hamiltonian")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False,
               fontsize=7)
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
