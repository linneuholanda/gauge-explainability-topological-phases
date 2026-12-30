"""Fig. 3 of the paper: SSH-1 entropy signatures (all sites, 100 rounds) across gauges.

Reads the mean normalized feature importances (signature.npy) written by
experiments/e0_reproduce.py into results/e0 and results/e1, and writes
figures/fig3_signatures.pdf (two-column width). From the repository root:

    uv run experiments/fig3_signatures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "fig3_signatures.pdf"
BASE = "ssh1_L50_periodic_{}_g81"

# (panel title, results folder); order = reading order, row by row
PANELS = [
    ("NumPy (default)", ROOT / "results/e0" / BASE.format("numpy") / "X"),
    (r"LAPACK $\mathtt{evr}$", ROOT / "results/e1" / BASE.format("evr") / "X"),
    ("NumPy, shifted by 7 cells", ROOT / "results/e1" / (BASE.format("numpy") + "__shift_cells7") / "X"),
    ("Inversion about cell 0", ROOT / "results/e1" / (BASE.format("numpy") + "__parity_cell0") / "X"),
    ("Inversion about cell 10", ROOT / "results/e1" / (BASE.format("numpy") + "__parity_cell10") / "X"),
    ("Random rotation per pair", ROOT / "results/e1" / (BASE.format("numpy") + "__random_rotation_seed0") / "X"),
]
COLOR = {"A": "#2a78d6", "B": "#eb6834"}  # categorical slots 1, 2 (validated, light surface)
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"


def main() -> None:
    sigs = []
    for title, folder in PANELS:
        f = folder / "signature.npy"
        if not f.exists():
            sys.exit(f"missing {f}: run experiments/e0_reproduce.py for this gauge first")
        sigs.append(np.load(f))
    ymax = 1.22 * max(s.max() for s in sigs)

    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "serif",
                         "mathtext.fontset": "cm", "axes.edgecolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK})
    fig, axes = plt.subplots(3, 2, figsize=(7.0, 4.6), sharex=True, sharey=True)
    sites = np.arange(len(sigs[0]))
    for k, (ax, (title, _), sig) in enumerate(zip(axes.flat, PANELS, sigs)):
        colors = [COLOR["AB"[s % 2]] for s in sites]
        ax.bar(sites, sig, width=0.75, color=colors, linewidth=0)
        top = np.argsort(sig)[::-1]
        share = sig[top[:6]].sum()
        ax.set_title(f"({'abcdef'[k]}) {title}   top-6 share {share:.2f}", loc="left", pad=3)
        if share > 0.3:  # label the two largest peaks with their site (sublattice, cell)
            name = lambda s: f"{'AB'[s % 2]}$_{{{s // 2}}}$"  # noqa: E731
            a, b = sorted(top[:2])
            groups = [[a, b]] if b - a <= 4 else [[a], [b]]  # adjacent peaks share one label
            for g in groups:
                peak = max(g, key=lambda s: sig[s])
                ax.annotate(", ".join(name(s) for s in g), (np.mean(g), sig[peak]), xytext=(0, 1.5),
                            textcoords="offset points", ha="center", va="bottom", fontsize=6.5, color=INK)
        ax.set_xlim(-1.5, len(sites) + 0.5)
        ax.set_ylim(0, ymax)
        ax.set_xticks([0, 20, 40, 50, 60, 80, 99])
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=2, width=0.5)
    for ax in axes[-1]:
        ax.set_xlabel(r"site $j$ (cell $\lfloor j/2 \rfloor$)")
    for ax in axes[:, 0]:
        ax.set_ylabel("importance")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[s]) for s in "AB"]
    fig.legend(handles, ["sublattice A", "sublattice B"], loc="upper right", ncol=2, frameon=False,
               bbox_to_anchor=(0.995, 1.0), handlelength=1.0, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=0.6, w_pad=1.0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    print(f"wrote {OUT} (and .png preview)")


if __name__ == "__main__":
    main()
