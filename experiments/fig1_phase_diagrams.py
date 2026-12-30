"""Fig. 1 of the paper: phase diagrams of SSH-1 and SSH-2 on the 81 x 81 grid ([-2, 2]^2, 50 cells).

Colour: exact winding W (one blue ramp, the same W in the same colour in both panels); gapless grid points
(undefined W, excluded from training) in grey; dots: the near-boundary test set of each protocol (SSH-1:
smallest relative gap, whole rays; SSH-2: smallest gap). Lines: the exact phase boundaries.

    uv run experiments/fig1_phase_diagrams.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from scipy import ndimage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sshgauge import dataset, ensembling, models  # noqa: E402

OUT = ROOT / "figures" / "fig1_phase_diagrams.pdf"
W_COLORS = {-1: "#b6d5f8", 0: "#6aabf1", 1: "#257de0", 2: "#1757ac"}  # blue ramp steps 150-600
GAPLESS, INK, MUTED = "#c8c7c1", "#191919", "#666666"


def panel(ax, model, title, boundaries):
    params, _ = dataset.parameter_grid(81, -2.0, 2.0)
    we = models.winding_exact(model, params[:, 0], params[:, 1])
    data = {"params": params, "winding_exact": we, "metadata": {"model": model}}
    sets = ensembling.split_sets(data, ensembling.PAPER[model])
    ws = sorted(W_COLORS)
    img = np.full(len(we), np.nan)
    ok = np.isfinite(we)
    img[ok] = [ws.index(int(w)) for w in we[ok]]
    n = int(round(np.sqrt(len(we))))
    order = np.lexsort((params[:, 0], params[:, 1]))            # rows: t2, columns: t1
    grid = img[order].reshape(n, n)
    ax.set_facecolor(GAPLESS)
    ax.imshow(np.ma.masked_invalid(grid), origin="lower", extent=(-2.025, 2.025, -2.025, 2.025),
              cmap=ListedColormap([W_COLORS[w] for w in ws]), vmin=-0.5, vmax=len(ws) - 0.5,
              interpolation="nearest")
    t = sets["test"]
    ax.scatter(params[t, 0], params[t, 1], s=0.8, color=INK, lw=0, label="test set (near boundary)")
    x = np.linspace(-2, 2, 2)
    for f in boundaries:
        ax.plot(x, f(x), color="white", lw=0.8)
    axis = np.linspace(-2, 2, n)
    for i, w in enumerate(ws):                          # one label per connected region, at its deepest point
        comp, k = ndimage.label(grid == i)
        for c in range(1, k + 1):
            m = comp == c
            if m.sum() < 150:
                continue
            depth = ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
            r, q = np.unravel_index(np.argmax(depth), depth.shape)
            ax.text(axis[q], axis[r], f"$W={w}$", ha="center", va="center", fontsize=7,
                    color="white" if w >= 1 else INK)
    ax.set(xlim=(-2.025, 2.025), ylim=(-2.025, 2.025), aspect="equal", xticks=[-2, -1, 0, 1, 2],
           yticks=[-2, -1, 0, 1, 2], xlabel="$t_1$", ylabel="$t_2$")
    ax.set_title(f"{title}: {int(ok.sum())} gapped, {int(t.sum())} test", fontsize=7.5, loc="left")
    return sets


def main() -> None:
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "font.family": "serif"})
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.8), constrained_layout=True)
    panel(axes[0], "ssh1", "(a) SSH-1", [lambda x: x, lambda x: -x])
    panel(axes[1], "ssh2", "(b) SSH-2", [lambda x: x, lambda x: 1 - x, lambda x: -2 - x])
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
