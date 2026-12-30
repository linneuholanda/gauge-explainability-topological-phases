"""E12d: tangent-projected integrated gradients (predictions D1-D5, registered 2026-12-19 in
PREDICTIONS.md before this script was written).

Retrains the 10% MLPs of E12b (random signs, parity 0, random rotation, augmented parity 0;
seeds 0-2) with E12b's code and seeds, and recomputes on-manifold integrated gradients on the
same 1000 validation eigenvectors and the same path (along the base from the nearest boundary
point at fixed sigma, 64 steps, velocity v = (dDelta/dt) e_Delta / 2). At each path point the
gradient splits into a tangent part g_T = (g.e_beta) e_beta + (g.e_Delta) e_Delta and a normal
part g_N = g - g_T. Attributions:
  ig    integral of g . v elementwise (E12b's on-manifold IG)
  igt   integral of g_T . v (tangent-projected)
  igb   integral of (g.e_Delta) e_Delta . v (base-projected)
  ign   ig - igt (normal part; sums to zero since g_N . v = 0)
  geo   integral of e_Delta . v (model-free reference: igb with g.e_Delta constant)
Writes results/e12d/<run>.json, arrays/<run>.npz (igt) and summary.json.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from itertools import combinations  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import e12b_nets as E  # noqa: E402

CONFIGS = (("random_sign", False), ("parity0", False), ("random_rotation", False), ("parity0", True))


def rowcos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(1) / (na * nb)


def onmanifold_parts(net, xs: np.ndarray, qs: np.ndarray) -> dict:
    t = (np.arange(E.IG_STEPS) + 0.5) / E.IG_STEPS
    x64 = xs.astype(np.float64)
    za, zb, k = E.torus_coords(x64, qs)
    aa, ab = np.angle(za), np.angle(zb)
    sig, dl = aa + ab, aa - ab
    off = E.boundary_offset(dl, k)
    ig, igt, igb, geo = (np.zeros_like(x64) for _ in range(4))
    gnv = np.zeros(len(xs))
    for ti in t:
        dt = dl - off * (1 - ti)
        pa, pb = (sig + dt) / 2, (sig - dt) / 2
        p = E.standing(pa, pb, k)
        eb, ed = E.tangents(pa, pb, k)
        vel = ed * (off / 2)[:, None]
        g = E.grads(net, p.astype(np.float32))
        cb, cd = (g * eb).sum(1), (g * ed).sum(1)
        gt = cb[:, None] * eb + cd[:, None] * ed
        ig += g * vel / E.IG_STEPS
        igt += gt * vel / E.IG_STEPS
        igb += cd[:, None] * ed * vel / E.IG_STEPS
        geo += ed * vel / E.IG_STEPS
        gnv = np.maximum(gnv, np.abs(((g - gt) * vel).sum(1)))
    f1 = E.logits(net, xs)
    fb = E.logits(net, E.standing((sig + dl - off) / 2, (sig - dl + off) / 2, k).astype(np.float32))
    return {"ig": ig, "igt": igt, "igb": igb, "ign": ig - igt, "geo": geo, "span": f1 - fb, "gnv": gnv}


def run_one(run: E.Run, out: Path) -> tuple[dict, np.ndarray]:
    d, sets, x = E.load_x(run.gauge)
    labels = sets["labels"]
    n_ham, n_eig, nf = x.shape
    tr, ho, val = E.split(sets, run.frac, n_ham)
    xtr, ytr = x[tr].reshape(-1, nf), np.repeat(labels[tr], n_eig).astype(np.float32)
    xho, yho = x[ho].reshape(-1, nf), np.repeat(labels[ho], n_eig)
    elig, q = E.eligible(d, x)
    aug = E.Augmenter(xtr, q[tr].reshape(-1)) if run.aug else None
    t0 = time.time()
    net, info = E.train_net(run, xtr, ytr, xho, yho, aug)
    res = {"run": run.name, "epochs": info["epochs"], "seconds": {"train": round(time.time() - t0, 1)}}
    res["accuracy"] = E.accuracy_x(net, x, labels, {"val": val})
    # E12b's explained set: same generator and draw order (rotation sample first)
    vh, ve = np.nonzero(elig & val[:, None])
    rng = np.random.default_rng([E.PROTO.seed, 30])
    rng.choice(len(vh), min(E.N_ROT, len(vh)), replace=False)
    ex = rng.choice(len(vh), E.N_ATTR, replace=False)
    t0 = time.time()
    a = onmanifold_parts(net, x[vh[ex], ve[ex]], q[vh[ex], ve[ex]])
    res["seconds"]["ig"] = round(time.time() - t0, 1)
    span = a["span"]
    res["completeness_err_median"] = {m: float(np.median(np.abs(a[m].sum(1) - span))) for m in ("ig", "igt", "igb")}
    res["completeness_diff_max"] = float(max(np.abs(a["igt"].sum(1) - a["ig"].sum(1)).max(),
                                             np.abs(a["igb"].sum(1) - a["ig"].sum(1)).max()))
    res["normal_dot_v_max"] = float(a["gnv"].max())
    res["ign_sum_abs_max"] = float(np.abs(a["ign"].sum(1)).max())
    res["norm_ratio_n_over_t_median"] = float(np.median(np.linalg.norm(a["ign"], axis=1)
                                                        / np.linalg.norm(a["igt"], axis=1)))
    res["abs_cos_igt_geo_median"] = float(np.nanmedian(np.abs(rowcos(a["igt"], a["geo"]))))
    res["cos_igb_igt_median"] = float(np.nanmedian(rowcos(a["igb"], a["igt"])))
    saved = out.parent / "e12b" / "arrays" / f"{run.name}.npz"
    if saved.exists():
        s = np.load(saved)
        same = bool(np.array_equal(s["ham"], vh[ex]) and np.array_equal(s["eig"], ve[ex]))
        ref = s["ig_onmanifold"].astype(np.float64)
        rel = np.linalg.norm(a["ig"] - ref, axis=1) / np.linalg.norm(ref, axis=1)
        res["reproduction"] = {"same_eigenvectors": same, "rel_diff_median": float(np.median(rel)),
                               "rel_diff_max": float(rel.max())}
    return res, np.stack([a["ig"], a["igt"]]).astype(np.float32)


def summarize(out: Path) -> dict:
    runs = {p.stem: json.loads(p.read_text()) for p in sorted(out.glob("mlp_*.json"))}
    s: dict = {"runs_found": len(runs), "per_config": {}}
    for gauge, aug in CONFIGS:
        names = [E.Run("mlp", "X", gauge, 0.1, sd, aug).name for sd in E.SEEDS]
        if not all(n in runs for n in names):
            continue
        arr = {n: np.load(out / "arrays" / f"{n}.npz")["a"] for n in names}
        pair = {m: float(np.mean([np.nanmedian(rowcos(arr[i][j], arr[k][j])) for i, k in combinations(names, 2)]))
                for j, m in enumerate(("ig", "igt"))}
        key = f"{gauge}{'_aug' if aug else ''}"
        s["per_config"][key] = {
            "seed_pair_cos": pair,
            "norm_ratio_n_over_t": [runs[n]["norm_ratio_n_over_t_median"] for n in names],
            "abs_cos_igt_geo": [runs[n]["abs_cos_igt_geo_median"] for n in names],
            "cos_igb_igt": [runs[n]["cos_igb_igt_median"] for n in names],
            "val_eig": [runs[n]["accuracy"]["val_eig"] for n in names]}
    pc = s["per_config"]
    rep = [r["reproduction"] for r in runs.values() if "reproduction" in r]
    s["D1"] = {"reproduction": rep,
               "completeness_diff_max": max(r["completeness_diff_max"] for r in runs.values()),
               "holds": bool(rep and all(r["same_eigenvectors"] and r["rel_diff_median"] <= 1e-4 for r in rep)
                             and max(r["completeness_diff_max"] for r in runs.values()) <= 1e-6)}
    if "random_rotation" in pc and "parity0" in pc:
        rr, p0 = pc["random_rotation"]["seed_pair_cos"]["igt"], pc["parity0"]["seed_pair_cos"]["igt"]
        s["D2"] = {"igt_random_rotation": rr, "igt_parity0": p0, "holds": rr >= 0.9 and p0 >= 0.9,
                   "falsified": rr < 0.7}
        s["D3"] = {"values": pc["random_rotation"]["norm_ratio_n_over_t"],
                   "holds": all(v >= 1 for v in pc["random_rotation"]["norm_ratio_n_over_t"])}
    if pc:
        s["D4"] = {"min": min(min(v["abs_cos_igt_geo"]) for v in pc.values()),
                   "holds": all(min(v["abs_cos_igt_geo"]) >= 0.9 for v in pc.values())}
    d5 = [k for k in ("random_rotation", "parity0_aug") if k in pc]
    s["D5"] = {k: pc[k]["cos_igb_igt"] for k in pc}
    s["D5"]["holds"] = bool(d5) and all(min(pc[k]["cos_igb_igt"]) >= 0.99 for k in d5)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "e12d")
    ap.add_argument("--configs", nargs="+", default=[f"{g}{'_aug' if a else ''}" for g, a in CONFIGS])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(E.SEEDS))
    ap.add_argument("--max-epochs", type=int, default=E.MAX_EPOCHS, help="smoke tests only")
    ap.add_argument("--only", choices=("run", "summary"))
    a = ap.parse_args()
    E.MAX_EPOCHS = a.max_epochs
    (a.results / "arrays").mkdir(parents=True, exist_ok=True)
    if a.only != "summary":
        for gauge, aug in CONFIGS:
            if f"{gauge}{'_aug' if aug else ''}" not in a.configs:
                continue
            for sd in a.seeds:
                run = E.Run("mlp", "X", gauge, 0.1, sd, aug)
                f = a.results / f"{run.name}.json"
                if f.exists():
                    print(f"{run.name}: done", flush=True)
                    continue
                res, arr = run_one(run, a.results)
                np.savez_compressed(a.results / "arrays" / f"{run.name}.npz", a=arr)
                f.write_text(json.dumps(res))
                print(f"{run.name}: {res['epochs']} epochs, {res['seconds']}", flush=True)
    if a.only != "run":
        summarize(a.results)
        print(f"summary written to {a.results / 'summary.json'}")


if __name__ == "__main__":
    main()
