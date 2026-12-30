"""Fig. 7 of the paper: graph positional encodings (E17), accuracy by gauge of the Laplacian eigenvectors.

Reads results/e17/summary.json (3 rounds per family; mean validation accuracy per node) and plots, for the
tree and the forest on the main task, the accuracy with each input: solver eigenvectors, random signs, random
bases within eigenspaces, the anchor rule, MAP canonicalization, and the invariant features. Families: G1
(SBM + Erdos-Renyi, simple spectra), G2 (circulant + torus Cayley graphs, symmetric) and G2p (G2 perturbed).

    uv run experiments/fig7_graphs.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "fig7_graphs.pdf"
GAUGES = [("solver", "solver"), ("random_sign", "random sign"), ("random_basis", "random basis"),
          ("map", "MAP"), ("anchor", "anchor rule"), ("invariant", "invariant features")]
FAMILIES = [("G1", "G1: SBM, Erdős–Rényi"), ("G2", "G2: circulant, torus"), ("G2p", "G2p: G2 perturbed")]
COLORS = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3
MARKERS = ["o", "s", "^"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"


def main() -> None:
    A = json.loads((ROOT / "results/e17/summary.json").read_text())["accuracy"]
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "font.family": "serif"})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1), sharey=True, constrained_layout=True)
    y = np.arange(len(GAUGES))[::-1]
    for ax, learner in zip(axes, ("tree", "forest")):
        for yy in y:
            ax.axhline(yy, color=GRID, lw=0.6, zorder=0)
        for (fam, lab), c, mk, off in zip(FAMILIES, COLORS, MARKERS, (0.18, 0, -0.18)):
            x = [A[fam][f"main/{g}/{learner}"]["val"] for g, _ in GAUGES]
            ax.scatter(x, y + off, color=c, marker=mk, s=16, label=lab, zorder=3, edgecolor="white", lw=0.5)
        ax.set(xlim=(0.6, 1.0), title=learner, xlabel="validation accuracy per node")
        ax.title.set_fontsize(7.5)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [lab for _, lab in GAUGES])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside right center", frameon=False, fontsize=7)
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
