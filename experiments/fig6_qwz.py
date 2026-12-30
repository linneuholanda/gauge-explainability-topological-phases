"""Fig. 6 of the paper: QWZ phase diagram, the parity selection rule, and where learners look (E13d).

(a) Chern number on the 81 x 81 grid (m in [-3, 3], t in [-2, 2]); gapless points blank.
(b) Number of sign-carrying components (of 8 reals) of the projector row P(0, delta) at L = 12, per
    displacement delta, as the parity rule predicts them (identical to the empirical classes, facts.json).
(c) Impurity of the 25-tree forest of E13d round 0 (sign task, all 768 non-constant features), summed per
    delta. The forest is refitted here with the registered code and seed (experiments/e13d_parity_rule.py),
    which reproduces the reported run.

    uv run experiments/fig6_qwz.py
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import e13d_parity_rule as E  # noqa: E402

OUT = ROOT / "figures" / "fig6_qwz.pdf"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
DIVERGING = ListedColormap(["#257de0", "#d9d8d3", "#f47230"])  # C = -1, 0, +1: two poles, neutral midpoint
L = 12


def per_delta(values, dx, dy):
    M = np.zeros((L, L))
    np.add.at(M, (dy + L // 2, dx + L // 2), values)
    return M


def main() -> None:
    F, C, gap, orbit, masks, dx, dy = E.load()
    D = np.load(ROOT / "data" / "e13d" / "P_L12.npz")
    tr, va, te = E.split(np.isfinite(C) & (C != 0), orbit, gap, 0)
    clf = E.learners(0)["forest"]().fit(F[tr], (C[tr] > 0).astype(int))
    acc = float((clf.predict(F[va]) == (C[va] > 0)).mean())
    ref = json.loads((ROOT / "results/e13d/r0.json").read_text())["acc"]["all/forest"]["val"]
    assert abs(acc - ref) < 1e-12, (acc, ref)
    imp = per_delta(clf.feature_importances_, dx, dy)
    car = per_delta(masks["carriers"].astype(float), dx, dy)

    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "font.family": "serif"})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.25, 1, 1]})
    Cg = D["C"]
    im0 = axes[0].imshow(Cg.T, origin="lower", extent=[-3, 3, -2, 2], cmap=DIVERGING, vmin=-1.5, vmax=1.5,
                         aspect="auto", interpolation="nearest")
    axes[0].set(xlabel="$m$", ylabel="$t$", title="(a) Chern number $C$")
    cb = fig.colorbar(im0, ax=axes[0], ticks=[-1, 0, 1], shrink=0.8)
    cb.outline.set_visible(False)
    ext = [-L // 2 - 0.5, L // 2 - 0.5, -L // 2 - 0.5, L // 2 - 0.5]
    for ax, M, title, lab in ((axes[1], car, "(b) carriers (rule)", "components of 8"),
                              (axes[2], imp, "(c) forest impurity", "share")):
        im = ax.imshow(M, origin="lower", extent=ext, cmap="Blues", interpolation="nearest")
        ax.set(xlabel=r"$\delta_x$", ylabel=r"$\delta_y$", title=title, xticks=range(-6, 6, 2), yticks=range(-6, 6, 2))
        c = fig.colorbar(im, ax=ax, shrink=0.8, label=lab)
        c.outline.set_visible(False)
    for ax in axes:
        ax.title.set_fontsize(7.5)
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    inner = (np.abs(dx) <= 3) & (np.abs(dy) <= 3)
    print("wrote", OUT, "forest val", acc, "impurity share within |delta| <= 3:",
          float(clf.feature_importances_[inner].sum()))


if __name__ == "__main__":
    main()
