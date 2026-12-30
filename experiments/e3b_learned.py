"""E3b: what function the trees learned (SSH-1, 50 cells, periodic, clean).

Predictions O1-O2 and D1-D3 were registered in PREDICTIONS.md before this script
existed.

orbit     X trees in a gauge; every validation eigenvector with k != 0, pi (flat-band
          rays t1 t2 = 0 excluded) is rotated by a Haar-random O(2) inside its
          degenerate pair (gauges.gauge_one(..., "random_rotation")). Invariants and
          labels are unchanged; only the gauge moves. Reports accuracy before and
          after, the flip rate f and f0 = 2 e (1 - e), the flip rate if the tree's
          errors were independent of the point on the orbit (e: error before).
decision  parity about cell 0 only: trees on (psi_A(0), psi_A(12)); the analytic rule
          labels a point by the nearest point on the closed-form curves of the paper's
          Eq. (parity), sqrt(L) (psi_A(c), psi_A(c+m)) =
          sigma (cos(phi/2 + j pi/2), cos(km + phi/2 + j pi/2)), k = 2 pi q / L.
          Reports tree and analytic accuracy on validation and test (k != 0, pi),
          their agreement, and the distance of test errors / correct predictions to the
          nearest curve of the opposite label; saves the tree's decision map over the
          plane (round 0) with a sample of eigenvectors and the test errors.

Splits as in experiments/e0_reproduce.py and e3_where.py (round r: same training rays).

Examples (from the repository root):

    uv run experiments/e3b_learned.py
    uv run experiments/e3b_learned.py --only orbit --gauges numpy --rounds 2

Datasets: data/ssh1_L50_periodic_numpy_g81[__<gauge>]; results go to
results/e3b/<dataset>/{orbit,decision}.json (+ decision_map.npz / .png).
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sshgauge import dataset, ensembling, features, gauges, naming, treeinspect  # noqa: E402

PROTO = ensembling.PAPER["ssh1"]
GAUGES = {"numpy": "", "random_sign_seed0": "__random_sign_seed0", "parity_cell0": "__parity_cell0",
          "random_rotation_seed0": "__random_rotation_seed0"}
PARTNER = 12  # best A partner of the inversion centre at 50 cells (paper, Sec. "Inversion-fixed gauges")
K_TOL = 1e-6


def train_round(x: np.ndarray, sets: dict, r: int):
    """Round r of the protocol: fitted tree and the validation mask."""
    labels, pool = sets["labels"], np.flatnonzero(sets["pool"])
    n_ham, n_eig, n_feat = x.shape
    rng = np.random.default_rng([PROTO.seed, r])
    train = np.zeros(n_ham, bool)
    train[ensembling.group_split(sets["groups"], pool, [int(round(PROTO.train_fraction * len(pool)))], rng)[0]] = True
    clf = ensembling.make_classifier(PROTO, random_state=int(rng.integers(2**31)))
    clf.fit(x[train].reshape(-1, n_feat), np.repeat(labels[train], n_eig))
    return clf, sets["pool"] & ~train


def informative(d: dict, idx: np.ndarray) -> np.ndarray:
    """(len(idx), N) mask of eigenvectors with k != 0, pi."""
    c = np.empty((len(idx), d["eigenvectors"].shape[1]))
    for s in range(0, len(idx), 500):
        c[s:s + 500] = features.bilinear_invariants(np.asarray(d["eigenvectors"][idx[s:s + 500]], np.float64))[..., 0]
    return np.abs(np.abs(c) - 1) > K_TOL


def orbit(d: dict, sets: dict, rounds: int) -> dict:
    meta = d["metadata"]
    L = meta["n_cells"]
    tol = gauges.default_tol(d["eigenvalues"].dtype)
    x = ensembling.feature_array(d, "X")
    prm = np.asarray(d["params"])
    labels = sets["labels"]
    tot = {"n": 0, "right_before": 0, "right_after": 0, "flips": 0}
    per_round, shapes, top = [], [], []
    start = time.time()
    for r in range(rounds):
        clf, val = train_round(x, sets, r)
        sm = treeinspect.summary(clf, levels=3)
        shapes.append([sm["leaves"], sm["depth"]])
        top.append(clf)
        idx = np.flatnonzero(val & (prm[:, 0] * prm[:, 1] != 0))
        ok = informative(d, idx)
        rng = np.random.default_rng([PROTO.seed, r, 1])
        n = rb = ra = fl = 0
        for s in range(0, len(idx), 500):
            ii = idx[s:s + 500]
            vecs = np.asarray(d["eigenvectors"][ii], np.float64)
            vals = np.asarray(d["eigenvalues"][ii], np.float64)
            rot = np.stack([gauges.gauge_one(vals[h], vecs[h], "random_rotation", n_cells=L, rng=rng, tol=tol)
                            for h in range(len(ii))])
            before = clf.predict(x[ii].reshape(-1, x.shape[-1])).reshape(len(ii), -1)
            after = clf.predict(rot.astype(np.float32).reshape(-1, x.shape[-1])).reshape(len(ii), -1)
            m, y = ok[s:s + 500], labels[ii][:, None]
            n += int(m.sum())
            rb += int(((before == y) & m).sum())
            ra += int(((after == y) & m).sum())
            fl += int(((before != after) & m).sum())
        per_round.append([rb / n, ra / n, fl / n])
        for k, v in zip(("n", "right_before", "right_after", "flips"), (n, rb, ra, fl)):
            tot[k] += v
        print(f"    round {r + 1}/{rounds}: acc before {rb / n:.4f}, after {ra / n:.4f}, flips {fl / n:.4f} "
              f"({time.time() - start:.0f} s)", flush=True)
    a = np.asarray(per_round)
    e = 1 - tot["right_before"] / tot["n"]
    out = {"rounds": rounds, "n_eigenvectors": tot["n"],
           "acc_before": round(tot["right_before"] / tot["n"], 4), "acc_after": round(tot["right_after"] / tot["n"], 4),
           "flip_rate": round(tot["flips"] / tot["n"], 4), "f0_independent_errors": round(2 * e * (1 - e), 4),
           "round_std": dict(zip(("acc_before", "acc_after", "flip_rate"), np.round(a.std(0), 4).tolist()))}
    out["flip_over_f0"] = round(out["flip_rate"] / out["f0_independent_errors"], 3) if e > 0 else None
    sh = np.asarray(shapes)
    out["trees"] = {"leaves_mean": round(float(sh[:, 0].mean()), 1), "depth_mean": round(float(sh[:, 1].mean()), 1),
                    "top_sites_first_3_levels": [[n, c, sh_] for _, n, c, sh_ in
                                                 treeinspect.top_features(top, 3, treeinspect.site_label)]}
    del top
    print(f"  orbit: accuracy before {out['acc_before']}, after {out['acc_after']}; flip rate {out['flip_rate']} "
          f"(independent errors: {out['f0_independent_errors']}, ratio {out['flip_over_f0']})")
    return out


def analytic_curves(L: int, m: int, n_rho: int = 6001):
    """Points sqrt(L) (psi_A(c), psi_A(c+m)) of Eq. (parity) and their labels W."""
    rho_abs = np.exp(np.linspace(-6, 6, n_rho))
    pts, lab = [], []
    for q in range(1, L // 2):
        k = 2 * np.pi * q / L
        for sr in (1, -1):
            for s1 in (1, -1):
                phi = np.angle(s1 * (1 + sr * rho_abs * np.exp(1j * k)))
                for j in (0, 1):
                    for sg in (1, -1):
                        pts.append(np.stack([sg * np.cos(phi / 2 + j * np.pi / 2),
                                             sg * np.cos(k * m + phi / 2 + j * np.pi / 2)], 1))
                        lab.append((rho_abs > 1).astype(int))
    return np.concatenate(pts), np.concatenate(lab)


def decision(d: dict, sets: dict, rounds: int, out_dir: Path) -> dict:
    L = d["metadata"]["n_cells"]
    v = d["eigenvectors"]
    x = np.empty(v.shape[:2] + (2,), np.float32)
    for s in range(0, v.shape[0], 500):
        x[s:s + 500] = np.asarray(v[s:s + 500])[..., [0, 2 * PARTNER]]
    pts, lab = analytic_curves(L, PARTNER)
    kd, kd0, kd1 = cKDTree(pts), cKDTree(pts[lab == 0]), cKDTree(pts[lab == 1])
    prm, labels = np.asarray(d["params"]), sets["labels"]
    flat = prm[:, 0] * prm[:, 1] == 0
    test = np.flatnonzero(sets["test"] & ~flat)
    ok_test = informative(d, test)
    uv_test = np.sqrt(L) * x[test].astype(np.float64)
    an_test = lab[kd.query(uv_test.reshape(-1, 2))[1]].reshape(uv_test.shape[:2])
    y_test = labels[test][:, None]
    # distance of each test eigenvector to the nearest curve of the opposite label
    d_opp = np.where(y_test == 0, kd1.query(uv_test.reshape(-1, 2))[0].reshape(uv_test.shape[:2]),
                     kd0.query(uv_test.reshape(-1, 2))[0].reshape(uv_test.shape[:2]))
    rows, d_err, d_cor = [], [], []
    start = time.time()
    for r in range(rounds):
        clf, val = train_round(x, sets, r)
        vi = np.flatnonzero(val & ~flat)
        ok_val = informative(d, vi)
        uv_val = np.sqrt(L) * x[vi].astype(np.float64)
        an_val = lab[kd.query(uv_val.reshape(-1, 2))[1]].reshape(uv_val.shape[:2])
        pv = clf.predict(x[vi].reshape(-1, 2)).reshape(len(vi), -1)
        pt = clf.predict(x[test].reshape(-1, 2)).reshape(len(test), -1)
        yv = labels[vi][:, None]
        rows.append([(pv == yv)[ok_val].mean(), (an_val == yv)[ok_val].mean(), (pv == an_val)[ok_val].mean(),
                     (pt == y_test)[ok_test].mean(), (an_test == y_test)[ok_test].mean(),
                     (pt == an_test)[ok_test].mean()])
        wrong = (pt != y_test) & ok_test
        d_err.append(d_opp[wrong])
        d_cor.append(d_opp[~wrong & ok_test])
        print(f"    round {r + 1}/{rounds}: val tree {rows[-1][0]:.4f}, test tree {rows[-1][3]:.4f}, "
              f"test analytic {rows[-1][4]:.4f} ({time.time() - start:.0f} s)", flush=True)
        if r == 0:
            tree0 = {"summary": treeinspect.summary(clf, levels=4),
                     "splits_first_4_levels": [n for n in treeinspect.splits(clf, ["A_0", f"A_{PARTNER}"])
                                               if n["depth"] < 4]}
            g = np.linspace(-1.2, 1.2, 481)
            uu, vv = np.meshgrid(g, g)
            grid = np.stack([uu.ravel(), vv.ravel()], 1) / np.sqrt(L)
            dm = clf.predict(grid.astype(np.float32)).reshape(uu.shape)
            gapped = np.flatnonzero((sets["pool"] | sets["test"]) & ~flat)
            hs = np.random.default_rng(0).choice(gapped, min(1500, len(gapped)), replace=False)
            ok_s = informative(d, hs)
            uv_s = (np.sqrt(L) * x[hs].astype(np.float64))[ok_s]
            w_s = np.broadcast_to(labels[hs][:, None], ok_s.shape)[ok_s]
            np.savez_compressed(out_dir / "decision_map.npz", grid=g, map=dm, sample_uv=uv_s, sample_w=w_s,
                                test_uv=uv_test[ok_test], test_right=(pt == y_test)[ok_test])
            plot_map(out_dir / "decision_map.png", g, dm, uv_s, w_s, uv_test[ok_test][~(pt == y_test)[ok_test]])
    a = np.asarray(rows)
    keys = ("val_tree", "val_analytic", "val_agreement", "test_tree", "test_analytic", "test_agreement")
    d_err, d_cor = np.concatenate(d_err), np.concatenate(d_cor)
    out = {"rounds": rounds, "sites": ["A_0", f"A_{PARTNER}"], "k_not_0_pi": True,
           "mean": dict(zip(keys, np.round(a.mean(0), 4).tolist())), "std": dict(zip(keys, np.round(a.std(0), 4).tolist())),
           "test_errors": int(len(d_err)),
           "median_opposite_curve_distance_errors": round(float(np.median(d_err)), 5) if len(d_err) else None,
           "median_opposite_curve_distance_correct": round(float(np.median(d_cor)), 5)}
    out["round0_tree"] = tree0
    out["distance_ratio_errors_over_correct"] = (round(out["median_opposite_curve_distance_errors"]
                                                       / out["median_opposite_curve_distance_correct"], 3)
                                                 if len(d_err) else None)
    m = out["mean"]
    print(f"  decision: val tree {m['val_tree']}, analytic {m['val_analytic']}, agreement {m['val_agreement']}; "
          f"test tree {m['test_tree']}, analytic {m['test_analytic']}, agreement {m['test_agreement']}; "
          f"distance to the opposite curve, errors / correct: {out['distance_ratio_errors_over_correct']}")
    return out


def plot_map(path: Path, g: np.ndarray, dm: np.ndarray, uv: np.ndarray, w: np.ndarray, err: np.ndarray) -> None:
    """Tree decision (shading), eigenvectors of a 1500-Hamiltonian sample by W, test errors (black)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(figsize=(4.2, 4.0), dpi=200)
    ax.pcolormesh(g, g, dm, cmap=ListedColormap(["#dbe6f4", "#f6e0cf"]), shading="auto", rasterized=True)
    for lw, col in ((0, "#2a5d9f"), (1, "#c0582b")):
        p = uv[w == lw]
        ax.scatter(p[:, 0], p[:, 1], s=0.3, c=col, lw=0, rasterized=True, label=f"W = {lw}")
    if len(err):
        ax.scatter(err[:, 0], err[:, 1], s=0.3, c="#111111", lw=0, rasterized=True, label="test errors")
    ax.set_xlabel(r"$\sqrt{L}\,\psi_A(c)$")
    ax.set_ylabel(rf"$\sqrt{{L}}\,\psi_A(c+{PARTNER})$")
    ax.set_xlim(g[0], g[-1])
    ax.set_ylim(g[0], g[-1])
    ax.set_aspect("equal")
    ax.legend(loc="lower left", markerscale=12, fontsize=7, frameon=True)
    ax.set_title("Two-site tree (shading); eigenvectors by W", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gauges", nargs="+", choices=list(GAUGES), default=list(GAUGES))
    p.add_argument("--only", nargs="+", choices=("orbit", "decision"), default=["orbit", "decision"])
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--results", type=Path, default=ROOT / "results" / "e3b")
    a = p.parse_args()
    base = naming.base_name()
    for g in a.gauges:
        src = naming.DATA_DIR / (base + GAUGES[g])
        if not (src / "metadata.json").exists():
            print(f"{g}: no dataset {src.name}, skipped")
            continue
        print(src.name, flush=True)
        d = dataset.load(src)
        sets = ensembling.split_sets(d, PROTO)
        out = a.results / src.name
        out.mkdir(parents=True, exist_ok=True)
        if "orbit" in a.only:
            (out / "orbit.json").write_text(json.dumps(orbit(d, sets, a.rounds), indent=2))
        if "decision" in a.only and g == "parity_cell0":
            (out / "decision.json").write_text(json.dumps(decision(d, sets, a.rounds, out), indent=2))


if __name__ == "__main__":
    main()
