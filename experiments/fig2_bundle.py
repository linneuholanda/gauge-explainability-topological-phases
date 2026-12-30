"""Fig. 2 of the paper: the bundle picture at one wavenumber, from real SSH-1 eigenvectors.

For L = 50 cells and wavenumber q = 7 (k = 2 pi q / L), every eigenvector at that k is a pair of sublattice
standing waves with phases (alpha_A, alpha_B) (paper Sec. II C and Appendix B). Plots the
eigenvectors of 720 rays (t1, t2) = (cos theta, sin theta), both bands, in the coordinates
Delta = alpha_A - alpha_B (base) and sigma = alpha_A + alpha_B (fibre), in three gauges: NumPy's default,
inversion about cell 0, random rotation per degenerate pair. W = 1 stripes from |sin Delta| > |sin(k - Delta)|;
the script checks that rule against the exact winding of every ray before plotting.

    uv run experiments/fig2_bundle.py
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sshgauge import gauges, models  # noqa: E402

OUT = ROOT / "figures" / "fig2_bundle.pdf"
L, Q, NRAY = 50, 7, 720
K = 2 * np.pi * Q / L
INK, MUTED, GRID, STRIPE = "#1f1f1e", "#6b6a64", "#e4e3de", "#ecebe6"
COLOR = {"W0": "#257de0", "W1": "#f47230"}  # categorical slots 1, 2 (validated, light surface)
GAUGES = [("NumPy (default)", "numpy", {}), ("Inversion about cell 0", "parity", {"param": 0}),
          ("Random rotation per pair", "random_rotation", {})]


def phases(vecs, k):
    """(alpha_A, alpha_B) of rows of vecs (site order A_0, B_0, A_1, ...)."""
    n = np.arange(L)
    e = np.exp(-1j * k * n)
    return np.angle(vecs[:, 0::2] @ e), np.angle(vecs[:, 1::2] @ e)


def collect(gauge, kw, rng):
    D, S, W = [], [], []
    for th in np.linspace(0, 2 * np.pi, NRAY, endpoint=False) + np.pi / NRAY:
        t1, t2 = np.cos(th), np.sin(th)
        w = models.winding_exact("ssh1", t1, t2)
        if not np.isfinite(w):
            continue
        vals, V = np.linalg.eigh(models.real_space_hamiltonian("ssh1", t1, t2, L))
        vecs = V.T
        if gauge != "numpy":
            vecs = gauges.gauge_one(vals, vecs, gauge, n_cells=L, rng=rng, **kw)
        e_k = np.abs(models.bloch_h("ssh1", t1, t2, np.array([K])))[0]
        sel = np.isclose(np.abs(vals), e_k, atol=1e-8)
        aA, aB = phases(vecs[sel], K)
        D.append(np.mod(aA - aB, 2 * np.pi))
        S.append(np.mod(aA + aB, 2 * np.pi))
        W.append(np.full(sel.sum(), int(w)))
    return np.concatenate(D), np.concatenate(S), np.concatenate(W)


def main() -> None:
    rng = np.random.default_rng(0)
    data = [collect(g, kw, rng) for _, g, kw in GAUGES]
    D, _, W = data[0]
    rule = (np.abs(np.sin(D)) > np.abs(np.sin(K - D))).astype(int)
    assert np.array_equal(rule, W), "stripe rule disagrees with the exact winding"
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "serif"})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55), sharey=True, constrained_layout=True)
    grid = np.linspace(0, 2 * np.pi, 2001)
    w1 = np.abs(np.sin(grid)) > np.abs(np.sin(K - grid))
    ticks, labels = [0, np.pi, 2 * np.pi], ["0", r"$\pi$", r"$2\pi$"]
    for ax, (title, _, _), (Dg, Sg, Wg) in zip(axes, GAUGES, data):
        ax.fill_between(grid, 0, 2 * np.pi, where=w1, color=STRIPE, lw=0, step="mid")
        for j in range(4):
            ax.axvline(np.mod(K / 2 + j * np.pi / 2, 2 * np.pi), color=GRID, lw=0.6)
        for w, c in ((0, COLOR["W0"]), (1, COLOR["W1"])):
            m = Wg == w
            ax.scatter(Dg[m], Sg[m], s=2.2, color=c, lw=0, label=f"$W={w}$", rasterized=True)
        ax.set(xlim=(0, 2 * np.pi), ylim=(0, 2 * np.pi), xticks=ticks, xticklabels=labels, yticks=ticks,
               yticklabels=labels, aspect="equal")
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel(r"base $\Delta=\alpha_A-\alpha_B$")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel(r"fibre $\sigma=\alpha_A+\alpha_B$")
    axes[-1].legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor=GRID, markerscale=3,
                    handletextpad=0.2, borderpad=0.3, fontsize=7)
    fig.savefig(OUT, dpi=300)
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    print("wrote", OUT, {t: len(d[0]) for (t, _, _), d in zip(GAUGES, data)})


if __name__ == "__main__":
    main()
