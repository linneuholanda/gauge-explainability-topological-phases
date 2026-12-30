"""E17b: is basis invariance learned from the data's orbit? (predictions O1-O5 registered 2026-12-27 in
PREDICTIONS.md after E17's results, before this script was written).

Parts
  data        G2 graphs of E17 with one anchor per graph fixed at node 0: data/e17b/G2.npz
  run:<r>     round r (seed r, E17's split rule):
                O1  fixed anchor, solver gauge, MLP + random-sign augmentation
                O2  fixed anchor, solver gauge, MLP + sign and basis augmentation
                O3  E17 data (random anchors), anchor-rule gauge, MLP + random-sign augmentation
                O4  fixed anchor, solver- and anchor-rule forests
                O5  E17 data, anchor-rule forest; sign flips of the non-anchor vectors (scored) and a
                    Haar O(d-1) rotation among them (reported)
              results/e17b/r<r>.json
  summary     round means and scores: results/e17b/summary.json

    uv run experiments/e17b_orbit.py data
    uv run experiments/e17b_orbit.py run:0
    uv run experiments/e17b_orbit.py summary
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import e17_graph_pe as E  # noqa: E402
from sshgauge import graph_gauges as gg  # noqa: E402

K, N = E.K, E.N
E17_SOLVER_FOREST_G2 = 0.771  # registered reference (E17 summary, G2 main/solver/forest, validation)


def part_data(args):
    D = dict(np.load(args.e17_data / "G2.npz"))
    G = len(D["A"])
    anchors = np.zeros((G, 1), int)
    Vanc, rows = [], {k: [] for k in ("y", "keep", "h", "rel")}
    fb = []
    for g in range(G):
        lam, V = gg.spectrum(D["A"][g].astype(float))
        sp = gg.cut_modes(lam)
        idx = np.concatenate(sp)
        assert np.allclose(np.pad(V[:, idx], ((0, 0), (0, K - len(idx)))), D["V"][g])
        Wa, f = gg.anchor_rule(V, sp, 0)
        Vanc.append(np.pad(Wa[:, idx], ((0, 0), (0, K - len(idx))))[None])
        fb.append([f])
        for k, v in zip(("y", "keep", "h", "rel"), gg.labels(lam, V, sp, 0)):
            rows[k].append(v)
    out = {k: v for k, v in D.items() if k not in ("Vanc", "anchors", "fallback", "row_g", "row_j", "row_i",
                                                    "y", "keep", "h", "rel")}
    out.update({k: np.concatenate(v) for k, v in rows.items()})
    out["anchors"], out["Vanc"], out["fallback"] = anchors, np.array(Vanc), np.array(fb)
    out["row_g"] = np.repeat(np.arange(G), N - 1)
    out["row_j"] = np.zeros(G * (N - 1), int)
    out["row_i"] = np.tile(np.arange(1, N), G)
    args.data.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.data / "G2.npz", **out)
    rep = {"graphs": G, "rows": int(len(out["row_g"])), "excluded_frac": float(1 - out["keep"].mean()),
           "fallback_samples": int((out["fallback"] > 0).sum())}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "data_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "excluded_frac"}))


def run_args(args, data, out):
    return argparse.Namespace(data=data, out=out, max_epochs=args.max_epochs, no_shap=True, no_kshap=True, no_nets=False)


def net_on(run, torch, MLP, X, kind_aug, seed, gauge_rows_V=None):
    """Train an MLP on inputs X (rows of run) with per-graph augmentation kind_aug; then the rotation
    and sign tests (transforms applied to X itself) and fibre fractions at X."""
    tr, ho, va = run.m_trn, run.m_ho, run.m_va
    space, rg = run.D["space"], run.rg
    scale = np.r_[np.full(2 * K, np.sqrt(N)), np.ones(K)]
    net = MLP(scale)
    aug = lambda rng: E.apply_rows(X[tr], E.orth_mats(space, rng, kind_aug), rg[tr])  # noqa: E731
    info = E.train_rows(torch, net, X[tr], run.y[tr], X[ho], run.y[ho], seed, run.args.max_epochs, aug)
    logit = E.predict_rows(torch, net, X)
    pred = logit > 0
    r = {"val": run.acc(pred.astype(int), run.y, va), "test": run.acc(pred.astype(int), run.y, run.m_te), **info}
    for kind in ("rot", "sign"):
        Xt = E.apply_rows(X, E.orth_mats(space, np.random.default_rng(1), kind), rg)
        r[f"unchanged_{kind}"] = float(((E.predict_rows(torch, net, Xt[va]) > 0) == pred[va]).mean())
    xs = X[run.attr_rows]
    g = E.grads_rows(torch, net, xs)
    blocks = [np.arange(K), np.arange(K, 2 * K)]
    ff, rr = [], []
    for x, gi, sr in zip(xs, g, run.sp_rows[run.attr_rows]):
        Q = E.tangents(x, sr, blocks)
        if Q.shape[1]:
            ff.append(E.fibre_fraction(gi, Q))
            rr.append(Q.shape[1] / len(x))
    r["fibre"] = {"median": float(np.nanmedian(ff)), "r_median": float(np.median(rr)), "n": len(ff)}
    return r


def nonanchor_transform(run, X, kind, seed):
    """Per (graph, anchor) sample: flip the sign of each non-anchor vector (kind='sign'), or a Haar
    O(d-1) rotation among the non-anchor vectors of each eigenspace (kind='rot')."""
    rng = np.random.default_rng(seed)
    samples = run.rg * E.N_ANCHORS + run.rj
    S = int(samples.max()) + 1
    M = np.zeros((S, K, K))
    for s in range(S):
        g = s // E.N_ANCHORS
        sp, pos = run.D["space"][g], run.D["pos"][g]
        Mg = np.eye(K)
        for e in np.unique(sp[sp >= 0]):
            na = np.flatnonzero((sp == e) & (pos >= 1))
            if len(na) == 0:
                continue
            if kind == "sign":
                Mg[na, na] = rng.choice([-1.0, 1.0], len(na))
            else:
                Mg[np.ix_(na, na)] = gg.haar(len(na), rng)
        M[s] = Mg
    return E.apply_rows(X, M, samples)


def part_run(args, rnd):
    torch, MLP, _, _ = E.build_nets()
    res = {"round": rnd, "timing": {}}
    t0 = time.time()
    fx = E.Run(run_args(args, args.data, args.out), "G2", rnd)  # fixed anchor at node 0
    rd = E.Run(run_args(args, args.e17_data, args.out), "G2", rnd)  # E17 data, random anchors
    res["sizes"] = {"fixed": fx.res["sizes"], "e17": rd.res["sizes"]}
    res["O1"] = net_on(fx, torch, MLP, fx.X["solver"], "sign", rnd)
    print(f"r{rnd} O1 {time.time() - t0:.0f} s", flush=True)
    res["O2"] = net_on(fx, torch, MLP, fx.X["solver"], "basis", rnd)
    print(f"r{rnd} O2 {time.time() - t0:.0f} s", flush=True)
    res["O3"] = net_on(rd, torch, MLP, rd.X["anchor"], "sign", rnd)
    print(f"r{rnd} O3 {time.time() - t0:.0f} s", flush=True)
    o4 = {}
    for gauge in ("solver", "anchor"):
        clf = E.tree("forest", rnd).fit(fx.X[gauge][fx.m_tr], fx.y[fx.m_tr])
        p = clf.predict(fx.X[gauge])
        o4[gauge] = {"val": fx.acc(p, fx.y, fx.m_va), "test": fx.acc(p, fx.y, fx.m_te)}
    res["O4"] = o4
    clf = E.tree("forest", rnd).fit(rd.X["anchor"][rd.m_tr], rd.y[rd.m_tr])
    base = clf.predict(rd.X["anchor"])
    o5 = {"val": rd.acc(base, rd.y, rd.m_va)}
    for kind in ("sign", "rot"):
        p = clf.predict(nonanchor_transform(rd, rd.X["anchor"], kind, 1))
        o5[f"val_{kind}"] = rd.acc(p, rd.y, rd.m_va)
        o5[f"unchanged_{kind}"] = float((p == base)[rd.m_va].mean())
    res["O5"] = o5
    res["timing"]["total"] = round(time.time() - t0, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"r{rnd}.json").write_text(json.dumps(res, indent=1))
    print(f"r{rnd} done {res['timing']['total']} s", flush=True)


def part_summary(args):
    R = [json.loads(f.read_text()) for f in sorted(args.out.glob("r*.json"))]

    def m(fn):
        return float(np.mean([fn(r) for r in R]))

    S = {k: {f: m(lambda r, k=k, f=f: r[k][f]) for f in ("val", "test", "unchanged_rot", "unchanged_sign", "epochs")}
         for k in ("O1", "O2", "O3")}
    for k in ("O1", "O2", "O3"):
        S[k]["fibre_median"] = m(lambda r, k=k: r[k]["fibre"]["median"])
        S[k]["fibre_r_median"] = m(lambda r, k=k: r[k]["fibre"]["r_median"])
    S["O4"] = {g: {f: m(lambda r, g=g, f=f: r["O4"][g][f]) for f in ("val", "test")} for g in ("solver", "anchor")}
    S["O5"] = {f: m(lambda r, f=f: r["O5"][f]) for f in R[0]["O5"]}
    P = {}

    def valid(k):
        return S[k]["val"] >= E.NET_VALID

    for k in ("O1", "O3"):
        P[k] = {"unchanged_rot": S[k]["unchanged_rot"], "fibre": S[k]["fibre_median"], "r": S[k]["fibre_r_median"],
                "pass": None if not valid(k) else (S[k]["unchanged_rot"] <= 0.85
                                                    and S[k]["fibre_median"] >= 0.5 * S[k]["fibre_r_median"])}
    P["O2"] = {"unchanged_rot": S["O2"]["unchanged_rot"], "fibre": S["O2"]["fibre_median"], "r": S["O2"]["fibre_r_median"],
               "pass": None if not valid("O2") else (S["O2"]["unchanged_rot"] >= 0.95
                                                      and S["O2"]["fibre_median"] <= 0.25 * S["O2"]["fibre_r_median"])}
    fs, fa = S["O4"]["solver"]["val"], S["O4"]["anchor"]["val"]
    P["O4"] = {"forest_solver_fixed": fs, "forest_anchor_fixed": fa, "e17_reference": E17_SOLVER_FOREST_G2,
               "pass": fs >= E17_SOLVER_FOREST_G2 + 0.05 and abs(fa - fs) <= 0.05}
    drop = S["O5"]["val"] - S["O5"]["val_sign"]
    P["O5"] = {"val": S["O5"]["val"], "val_sign": S["O5"]["val_sign"], "drop": drop, "pass": drop <= 0.01}
    S["scores"], S["rounds"] = P, len(R)
    (args.out / "summary.json").write_text(json.dumps(S, indent=1))
    for k, v in P.items():
        print(k, json.dumps(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "e17b")
    ap.add_argument("--e17-data", type=Path, default=ROOT / "data" / "e17")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "e17b")
    ap.add_argument("--max-epochs", type=int, default=200)
    args = ap.parse_args()
    if args.part == "data":
        part_data(args)
    elif args.part.startswith("run:"):
        part_run(args, int(args.part.split(":")[1]))
    elif args.part == "summary":
        part_summary(args)
    else:
        raise SystemExit(f"unknown part {args.part}")


if __name__ == "__main__":
    main()
