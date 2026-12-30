"""E9: trees on gauge-invariant inputs, one per Hamiltonian (SSH-1, 50 cells, periodic).

Predictions P1-P7 were registered in PREDICTIONS.md before this script existed.

Inputs (sshgauge/features.py):
  P   the A-B block of the ground-state projector, P(A_n, B_{n+r}), 2500 features,
      feature j = n L + r (r = 0 intracell bond, r = 1 the t2 bond A_n-B_{n+1})
  H   the signed bond amplitudes, 100 features, 2n = t1_n, 2n+1 = t2_n

Analyses:
  rules   input-level rules on pool and test (no training): P one cell / summed /
          mean ln|P|, H one cell / summed / mean ln|t| (the exact disordered label)
  full    trees on P and on H, 100 rounds, every dataset                (P1-P6)
  pair    clean numpy only: trees on (P(A_0,B_0), P(A_0,B_1)) and on
          d = |P(A_0,B_1)| - |P(A_0,B_0)|                                 (P7)
  compare P from numpy, evr and random rotation (max difference) and the
          cosine of their P signatures                                     (P3)

Protocol as in sshgauge/ensembling.py: the paper's tree, 10% of the pool per round,
ray split, round r uses the same training rays as round r of e0_reproduce.py; test
set relgap (clean) or margin (disorder, as in E7b). One input per Hamiltonian, so
there is no vote: accuracy per input = per Hamiltonian.

Examples (from the repository root):

    uv run experiments/e9_projector.py
    uv run experiments/e9_projector.py --datasets clean --only rules pair
    uv run experiments/e9_projector.py --datasets dis2 --features P --rounds 20

Results: results/e9/<dataset>/{rules,P,H,pair}.json, {P,H}_importances.npz,
results/e9/compare.json. A finished {P,H}.json with the requested rounds is skipped.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sshgauge import dataset, ensembling, features, naming, treeinspect  # noqa: E402

PROTO = ensembling.PAPER["ssh1"]
STRENGTHS = {"dis0p3": 0.3, "dis1": 1.0, "dis2": 2.0, "dis4": 4.0}
DATASETS = {
    "clean": naming.base_name(),
    "evr": naming.base_name(driver="evr"),
    "rotation": naming.base_name() + "__random_rotation_seed0",
    **{k: naming.base_name(disorder=s, disorder_pattern="fresh") + "__random_sign_seed0"
       for k, s in STRENGTHS.items()},
}
DEFAULT_FEATURES = {"clean": ("P", "H"), "evr": ("P",), "rotation": ("P",),
                    **{k: ("P", "H") for k in STRENGTHS}}


def protocol(d: dict) -> ensembling.Protocol:
    return replace(PROTO, test_rule="margin") if d["metadata"].get("disorder") else PROTO


def projector(d: dict, chunk: int = 500) -> np.ndarray:
    v, e = d["eigenvectors"], d["eigenvalues"]
    n_cells = d["metadata"]["n_cells"]
    out = np.empty((v.shape[0], n_cells, n_cells), np.float64)
    for s in range(0, v.shape[0], chunk):
        out[s:s + chunk] = features.projector_ab(np.asarray(v[s:s + chunk]), np.asarray(e[s:s + chunk]))
    return out


def bonds(d: dict) -> np.ndarray:
    meta = d["metadata"]
    strength = (meta.get("disorder") or {}).get("strength", 0.0)
    return features.bond_amplitudes(d["params"], meta["n_cells"], d.get("disorder"), strength)


def p_name(n_cells: int):
    def name(j: int) -> str:
        n, r = divmod(int(j), n_cells)
        rs = r if r <= n_cells // 2 else r - n_cells
        return f"P(A{n},B{n}{rs:+d})"
    return name


def h_name(j: int) -> str:
    return f"t{1 + j % 2}_{j // 2}"


def evaluate(x: np.ndarray, sets: dict, rounds: int, label: str = ""):
    """Accuracy on validation and test (one input per Hamiltonian), importances, trees."""
    labels, pool, test = sets["labels"], np.flatnonzero(sets["pool"]), sets["test"]
    flat = sets["flat"]
    n_ham, n_feat = x.shape
    n_train = int(round(PROTO.train_fraction * len(pool)))
    rows, imps, trees = [], [], []
    start = time.time()
    for r in range(rounds):
        rng = np.random.default_rng([PROTO.seed, r])
        train = np.zeros(n_ham, bool)
        train[ensembling.group_split(sets["groups"], pool, [n_train], rng)[0]] = True
        val = sets["pool"] & ~train
        clf = ensembling.make_classifier(PROTO, random_state=int(rng.integers(2**31)))
        clf.fit(x[train], labels[train])
        ok = clf.predict(x) == labels
        vf = val & flat
        rows.append([float(ok[val].mean()), float(ok[test].mean()),
                     float(ok[vf].mean()) if vf.any() else np.nan, float(ok[val & ~flat].mean())])
        imps.append(clf.feature_importances_)
        trees.append(clf)
        if label and (r + 1) % 10 == 0:
            print(f"    {label} round {r + 1}/{rounds}: val {np.mean([q[0] for q in rows]):.4f}, "
                  f"test {np.mean([q[1] for q in rows]):.4f} ({time.time() - start:.0f} s)", flush=True)
    a = np.asarray(rows)
    keys = ("val", "test", "val_flat_band", "val_not_flat")
    res = {"rounds": rounds,
           "mean": dict(zip(keys, np.round(np.nanmean(a, 0), 4).tolist())),
           "std": dict(zip(keys, np.round(np.nanstd(a, 0), 4).tolist())),
           "rounds_with_flat_band_in_val": int(np.isfinite(a[:, 2]).sum())}
    return res, np.asarray(imps), trees


def p_signature(imp: np.ndarray, n_cells: int) -> dict:
    m = imp.mean(0).reshape(n_cells, n_cells)  # (cell, range)
    m = m / m.sum()
    by_range = m.sum(0)
    by_cell = m.sum(1)
    signed = {(r if r <= n_cells // 2 else r - n_cells): round(float(by_range[r]), 4) for r in range(n_cells)}
    return {"share_r0_r1": round(float(by_range[0] + by_range[1]), 4),
            "share_by_range": {str(k): signed[k] for k in sorted(signed) if abs(k) <= 5},
            "max_cell_share": round(float(by_cell.max()), 4), "argmax_cell": int(by_cell.argmax()),
            "uniform_cell_share": round(1 / n_cells, 4)}


def h_signature(imp: np.ndarray, n_cells: int) -> dict:
    m = imp.mean(0).reshape(n_cells, 2)
    m = m / m.sum()
    return {"share_t1": round(float(m[:, 0].sum()), 4), "share_t2": round(float(m[:, 1].sum()), 4),
            "max_cell_share": round(float(m.sum(1).max()), 4), "argmax_cell": int(m.sum(1).argmax()),
            "uniform_cell_share": round(1 / n_cells, 4)}


def tree_stats(trees, names) -> dict:
    s = [treeinspect.summary(t) for t in trees]
    return {"leaves_mean": round(float(np.mean([q["leaves"] for q in s])), 1),
            "depth_mean": round(float(np.mean([q["depth"] for q in s])), 1),
            "top_features_first_3_levels": treeinspect.top_features(trees, 3, names)}


def run_rules(d: dict, sets: dict, p: np.ndarray, h: np.ndarray) -> dict:
    labels = sets["labels"]
    n_cells = d["metadata"]["n_cells"]
    with np.errstate(divide="ignore"):
        lp = np.log(np.abs(p[:, :, :2]))
        lh = np.log(np.abs(h.reshape(len(h), n_cells, 2)))
    rules = {
        "P_one_cell": features.projector_rule(p, cells=[0]),
        "P_summed": features.projector_rule(p),
        "P_mean_log": (lp[:, :, 1].mean(1) > lp[:, :, 0].mean(1)).astype(int),
        "H_one_cell": (np.abs(h[:, 1]) > np.abs(h[:, 0])).astype(int),
        "H_summed": (np.abs(h[:, 1::2]).sum(1) > np.abs(h[:, 0::2]).sum(1)).astype(int),
        "H_mean_log": (lh[:, :, 1].mean(1) > lh[:, :, 0].mean(1)).astype(int),
    }
    out = {}
    for k, w in rules.items():
        out[k] = {s: round(float((w[sets[s]] == labels[sets[s]]).mean()), 4) for s in ("pool", "test")}
        print(f"  rule {k:11s}: pool {out[k]['pool']:.4f}, test {out[k]['test']:.4f}")
    return out


def run_full(name: str, x: np.ndarray, sets: dict, n_cells: int, a, out: Path) -> dict | None:
    f = out / f"{name}.json"
    if f.exists() and json.loads(f.read_text()).get("rounds") == a.rounds:
        res = json.loads(f.read_text())
        print(f"  {name}: val {res['mean']['val']:.4f}, test {res['mean']['test']:.4f} (saved)")
        return res
    names = p_name(n_cells) if name == "P" else h_name
    res, imp, trees = evaluate(x, sets, a.rounds, label=name)
    res["signature"] = (p_signature if name == "P" else h_signature)(imp, n_cells)
    res["trees"] = tree_stats(trees, names)
    res["round0_splits_first_3_levels"] = [s for s in treeinspect.splits(trees[0], names) if s["depth"] < 3]
    np.savez(out / f"{name}_importances.npz", importances=imp)
    f.write_text(json.dumps(res, indent=2))
    m, sg = res["mean"], res["signature"]
    print(f"  {name}: val {m['val']:.4f} ± {res['std']['val']:.4f}, test {m['test']:.4f} ± {res['std']['test']:.4f}, "
          f"val flat-band rays {m['val_flat_band']} ({res['rounds_with_flat_band_in_val']} rounds); "
          f"signature {sg}; leaves {res['trees']['leaves_mean']}, depth {res['trees']['depth_mean']}", flush=True)
    return res


def run_pair(p: np.ndarray, sets: dict, a) -> dict:
    two = np.stack([p[:, 0, 0], p[:, 0, 1]], axis=1).astype(np.float32)
    dd = (np.abs(p[:, 0, 1]) - np.abs(p[:, 0, 0]))[:, None].astype(np.float32)
    out = {}
    for name, x in (("two_elements", two), ("difference", dd)):
        res, _, trees = evaluate(x, sets, a.rounds)
        res["trees"] = tree_stats(trees[:1], lambda j: ["P(A0,B0)", "P(A0,B1)"][j] if name == "two_elements" else "d")
        out[name] = res
        print(f"  pair {name}: val {res['mean']['val']:.4f}, test {res['mean']['test']:.4f} "
              f"± {res['std']['test']:.4f}", flush=True)
    t, pool = sets["test"], sets["pool"]
    out["abs_d_test_range"] = [round(float(np.abs(dd[t]).min()), 4), round(float(np.abs(dd[t]).max()), 4)]
    out["abs_d_pool_min"] = round(float(np.abs(dd[pool]).min()), 4)
    return out


def run_compare(results: Path, projectors: dict) -> None:
    out = {}
    if {"clean", "evr"} <= projectors.keys():
        out["max_abs_diff_numpy_evr"] = float(np.abs(projectors["clean"] - projectors["evr"]).max())
    if {"clean", "rotation"} <= projectors.keys():
        out["max_abs_diff_numpy_rotation"] = float(np.abs(projectors["clean"] - projectors["rotation"]).max())
    imp = {}
    for k in ("clean", "evr", "rotation"):
        f = results / DATASETS[k] / "P_importances.npz"
        if f.exists():
            imp[k] = np.load(f)["importances"].mean(0)
    for a_, b_ in (("clean", "evr"), ("clean", "rotation"), ("evr", "rotation")):
        if a_ in imp and b_ in imp:
            u, v = imp[a_], imp[b_]
            out[f"signature_cosine_{a_}_{b_}"] = round(float(u @ v / np.linalg.norm(u) / np.linalg.norm(v)), 4)
    if out:
        print(f"compare: {out}")
        (results / "compare.json").write_text(json.dumps(out, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    p.add_argument("--only", nargs="+", choices=("rules", "full", "pair", "compare"),
                   default=["rules", "full", "pair", "compare"])
    p.add_argument("--features", nargs="+", choices=("P", "H"), default=None,
                   help="full: feature sets (default: P and H for clean and disorder, P for evr and rotation)")
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--results", type=Path, default=ROOT / "results" / "e9")
    a = p.parse_args()
    projectors = {}
    for key in a.datasets:
        src = naming.DATA_DIR / DATASETS[key]
        if not (src / "metadata.json").exists():
            print(f"{key}: no dataset {src.name}, skipped")
            continue
        print(f"{key}: {src.name}", flush=True)
        d = dataset.load(src)
        sets = ensembling.split_sets(d, protocol(d))
        prm = np.asarray(d["params"])
        sets["flat"] = (prm[:, 0] * prm[:, 1] == 0) & ~sets["gapless"]
        n_cells = d["metadata"]["n_cells"]
        out = a.results / src.name
        out.mkdir(parents=True, exist_ok=True)
        pr = projector(d)
        h = bonds(d)
        if key in ("clean", "evr", "rotation") and "compare" in a.only:
            projectors[key] = pr
        if "rules" in a.only:
            (out / "rules.json").write_text(json.dumps(run_rules(d, sets, pr, h), indent=2))
        if "full" in a.only:
            for name in a.features or DEFAULT_FEATURES[key]:
                x = pr.reshape(len(pr), -1).astype(np.float32) if name == "P" else h.astype(np.float32)
                run_full(name, x, sets, n_cells, a, out)
        if "pair" in a.only and key == "clean":
            (out / "pair.json").write_text(json.dumps(run_pair(pr, sets, a), indent=2))
    if "compare" in a.only:
        run_compare(a.results, projectors)


if __name__ == "__main__":
    main()
