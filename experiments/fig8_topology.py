"""Fig. 8 of the paper: data topology of SSH-1 eigenvector clouds (E14).

(a) One physical point (theta = 1.2, q = 7, band +1): 400 random-rotation draws of the kept vector, in the
    coordinates of an orthonormal basis of its 2-D eigenspace, and the parity gauge's single point.
(b) H1 persistence diagrams from results/e14/results.json: one physical point (random rotation) and all
    720 rays (random rotation, the torus).
(c) Distance between consecutive rays along the ray angle: eigenvectors under random rotation (gauge noise,
    no feature at the phase boundaries) against the projector P (smooth, with jumps of sqrt(2) where
    |t1| = |t2|).

    uv run experiments/fig8_topology.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT))
from e14_topology import eig, kept_vector, pair_rows  # noqa: E402

OUT = ROOT / "figures" / "fig8_topology.pdf"
C1, C2, C3 = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"


def main() -> None:
    R = json.loads((ROOT / "results/e14/results.json").read_text())
    plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "font.family": "serif"})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1, 1.6]})
    rng = np.random.default_rng(0)

    # (a)
    ax = axes[0]
    th = 1.2
    vals, vecs = eig(th)
    basis = vecs[pair_rows(vals, th)]                   # orthonormal basis of the eigenspace (rows)
    rr = np.array([kept_vector(vals, vecs, th, "random_rotation", rng) for _ in range(400)]) @ basis.T
    par = kept_vector(vals, vecs, th, "parity", rng) @ basis.T
    ax.scatter(rr[:, 0], rr[:, 1], s=4, color=C1, lw=0, label="random rotation")
    ax.scatter([par[0]], [par[1]], s=30, color=C2, edgecolor="white", lw=0.8, zorder=3, label="parity rule")
    ax.set(aspect="equal", xlim=(-1.25, 1.25), ylim=(-1.25, 1.25), xticks=[-1, 0, 1], yticks=[-1, 0, 1],
           xlabel="eigenspace coordinate 1", ylabel="coordinate 2")
    ax.set_title("(a) one physical point", fontsize=7.5, loc="left")
    ax.legend(frameon=False, fontsize=6, loc="center", handletextpad=0.2)

    # (b)
    ax = axes[1]
    for key, c, lab in (("C1_theta1.2_W1_random_rotation", C1, "one point"),
                        ("C2_random_rotation", C3, "all rays (torus)")):
        d = np.array(R[key]["h1_diagram"])
        ax.scatter(d[:, 0], d[:, 1], s=9, color=c, edgecolor="white", lw=0.4, label=lab, zorder=3)
    ax.plot([0, 1.9], [0, 1.9], color=MUTED, lw=0.6)
    ax.axhline(np.sqrt(3), color=GRID, lw=0.6, zorder=0)
    ax.text(0.02, np.sqrt(3) + 0.03, r"$\sqrt{3}$", color=MUTED, fontsize=6)
    ax.set(xlim=(0, 1.9), ylim=(0, 1.9), aspect="equal", xlabel="birth", ylabel="death")
    ax.set_title(r"(b) $H_1$ persistence", fontsize=7.5, loc="left")
    ax.legend(frameon=False, fontsize=6, loc="lower right", handletextpad=0.2)

    # (c)
    ax = axes[2]
    thetas = 2 * np.pi * (np.arange(720) + 0.5) / 720
    ev, P = [], []
    for t in thetas:
        v, V = eig(t)
        ev.append(kept_vector(v, V, t, "random_rotation", rng))
        occ = V[v < 0]
        P.append((occ.T @ occ).ravel())
    ev, P = np.array(ev), np.array(P)
    step = lambda X: np.linalg.norm(np.roll(X, -1, axis=0) - X, axis=1)  # noqa: E731
    mid = np.degrees(thetas + np.pi / 720)
    ax.scatter(mid, step(ev), s=2, color=C1, lw=0, alpha=0.6, label="eigenvector, random rotation")
    ax.plot(mid, step(P), color=C3, lw=1.2, label="projector $P$", zorder=3)
    for b in (45, 135, 225, 315):
        ax.axvline(b, color=GRID, lw=0.6, zorder=0)
    ax.axhline(np.sqrt(2), color=MUTED, lw=0.5, ls=":")
    ax.text(3, np.sqrt(2) * 1.15, r"$\sqrt{2}$", color=MUTED, fontsize=6)
    ax.set(yscale="log", xlim=(0, 360), xticks=[0, 45, 90, 135, 180, 225, 270, 315, 360],
           xlabel=r"ray angle $\theta$ (deg); grey lines: $|t_1|=|t_2|$", ylabel="distance to next ray", ylim=(2e-3, 4))
    ax.set_title("(c) along the ray circle", fontsize=7.5, loc="left")
    ax.legend(frameon=False, fontsize=6, loc="lower center", ncol=2, handletextpad=0.3)
    for a in axes:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
