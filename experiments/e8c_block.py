"""E8c: raw vs invariant forest on SSH-2 under block splits (registered 2026-12-30, G1-G3).

    uv run experiments/e8c_block.py --block 9 [--rounds 5] [--jobs 4] [--out results/e8c]
    uv run experiments/e8c_block.py --score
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
from e8c_split import block_train  # noqa: E402
from sshgauge import dataset, ensembling, features, naming  # noqa: E402

P = ensembling.PAPER["ssh2"]


def run(b, rounds, jobs, out, save=False):
    d = dataset.load(Path(str(naming.path(model="ssh2")) + "__random_rotation_seed0"))
    sets = ensembling.split_sets(d, P)
    lab, test = sets["labels"], sets["test"]
    classes = np.unique(lab[sets["pool"]])
    X = np.asarray(d["eigenvectors"])
    inputs = {"raw": X, "invariants": features.bilinear_invariants(X)}
    res, t0 = {"block": b, "rounds": []}, time.time()
    saved = {}
    for r in range(rounds):
        tr, seed = block_train(sets, d["grid_index"], b, r)
        val = sets["pool"] & ~tr
        row = {}
        for name, x in inputs.items():
            nf = x.shape[-1]
            clf = ensembling.make_classifier(P, random_state=seed, jobs=jobs)
            clf.fit(x[tr].reshape(-1, nf), np.repeat(lab[tr], x.shape[1]))
            pred = np.concatenate([clf.predict(x[s:s + 500].reshape(-1, nf)).reshape(-1, x.shape[1])
                                   for s in range(0, len(lab), 500)])
            ham = classes[np.argmax(np.stack([(pred == c).mean(1) for c in classes], 1), 1)]
            for sn, m in (("val", val), ("test", test)):
                row[f"{name}_eig_{sn}"] = float((pred[m] == lab[m][:, None]).mean())
                row[f"{name}_ham_{sn}"] = float((ham[m] == lab[m]).mean())
            if save:
                saved[f"r{r}_val"] = np.flatnonzero(val)
                saved[f"r{r}_{name}_eig"] = (pred[val] == lab[val][:, None]).mean(1)
                saved[f"r{r}_{name}_ham"] = ham[val] == lab[val]
        res["rounds"].append(row)
        print(f"b={b} round {r + 1}/{rounds} ({time.time() - t0:.0f} s)", flush=True)
    res["mean"] = {k: float(np.mean([rw[k] for rw in res["rounds"]])) for k in res["rounds"][0]}
    res["seconds"] = time.time() - t0
    (out / f"block{b}.json").write_text(json.dumps(res, indent=1))
    if save:
        np.savez_compressed(out / f"block{b}_val.npz", **saved)


def score(out):
    m = {b: json.loads((out / f"block{b}.json").read_text())["mean"] for b in (1, 3, 9)}
    gap = {b: m[b]["raw_eig_val"] - m[b]["invariants_eig_val"] for b in m}
    drop_raw = m[1]["raw_eig_val"] - m[9]["raw_eig_val"]
    drop_inv = m[1]["invariants_eig_val"] - m[9]["invariants_eig_val"]
    sc = {"G1_gap_b1_ge_0.03": gap[1] >= 0.03, "G2_gap_b9_le_0.4_gap_b1": gap[9] <= 0.4 * gap[1],
          "G3_raw_drop_exceeds_inv_by_0.03": drop_raw - drop_inv >= 0.03,
          "falsifier_fired": gap[9] >= 0.8 * gap[1] or gap[9] >= 0.04}
    s = {"means": m, "gap": gap, "drop_raw": drop_raw, "drop_inv": drop_inv, "scores": sc}
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({"gap": gap, "drop_raw": drop_raw, "drop_inv": drop_inv,
                      "eig_val": {b: (round(m[b]["raw_eig_val"], 4), round(m[b]["invariants_eig_val"], 4)) for b in m},
                      "scores": sc}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "e8c")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--save", action="store_true", help="E8d: save per-point validation results")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    score(a.out) if a.score else run(a.block, a.rounds, a.jobs, a.out, a.save)


if __name__ == "__main__":
    main()
