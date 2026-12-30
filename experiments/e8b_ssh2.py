"""E8b: SSH-2 invariants per eigenvector and projector per Hamiltonian (registered 2026-12-30, I1-I3, II1-II2).

Part I   forest on (c, p, q) of each eigenvector (parity-cell-0 and random-rotation copies), vote per Hamiltonian.
Part II  forest on the projector row P(A_0, B_r), r = 0..L-1, one input per Hamiltonian; control on (t1, t2);
         the dominant-range rule (W = -argmax_r |S_r|, signed r) per set.
Protocol: the paper's SSH-2 forest (25 trees, half the pool, gap test set, point split), training draw of
round r as in e0_reproduce.py (rng [seed, r]).

    uv run experiments/e8b_ssh2.py [--rounds 5] [--jobs 4] [--out results/e8b]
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
from sshgauge import dataset, ensembling, features, naming  # noqa: E402

P = ensembling.PAPER["ssh2"]
HOP_RANGES = (-2, -1, 0, 1)


def train_mask(sets, r):
    pool = np.flatnonzero(sets["pool"])
    rng = np.random.default_rng([P.seed, r])
    m = np.zeros(len(sets["labels"]), bool)
    m[rng.choice(pool, int(round(P.train_fraction * len(pool))), replace=False)] = True
    return m, int(rng.integers(2**31))


def per_eigenvector(x, sets, rounds, jobs):
    labels, test = sets["labels"], sets["test"]
    classes = np.unique(labels[sets["pool"]])
    n_ham, n_eig, n_feat = x.shape
    rows, imps = [], []
    for r in range(rounds):
        tr, seed = train_mask(sets, r)
        val = sets["pool"] & ~tr
        clf = ensembling.make_classifier(P, random_state=seed, jobs=jobs)
        clf.fit(x[tr].reshape(-1, n_feat), np.repeat(labels[tr], n_eig))
        pred = clf.predict(x.reshape(-1, n_feat)).reshape(n_ham, n_eig)
        ham = classes[np.argmax(np.stack([(pred == c).mean(1) for c in classes], 1), 1)]
        row = {}
        for name, m in (("val", val), ("test", test)):
            row[f"eig_{name}"] = float((pred[m] == labels[m][:, None]).mean())
            row[f"ham_{name}"] = float((ham[m] == labels[m]).mean())
        rows.append(row)
        imps.append(clf.feature_importances_)
    return rows, np.mean(imps, 0)


def per_hamiltonian(x, sets, rounds, jobs):
    labels, test = sets["labels"], sets["test"]
    rows, imps = [], []
    for r in range(rounds):
        tr, seed = train_mask(sets, r)
        val = sets["pool"] & ~tr
        clf = ensembling.make_classifier(P, random_state=seed, jobs=jobs)
        clf.fit(x[tr], labels[tr])
        pred = clf.predict(x)
        rows.append({"val": float((pred[val] == labels[val]).mean()), "test": float((pred[test] == labels[test]).mean())})
        imps.append(clf.feature_importances_)
    return rows, np.mean(imps, 0)


def mean_rows(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "e8b")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    base = naming.path(model="ssh2")
    copies = {g: dataset.load(Path(str(base) + "__" + s)) for g, s in
              (("parity", "parity_cell0"), ("random_rotation", "random_rotation_seed0"))}
    d = copies["parity"]
    sets = ensembling.split_sets(d, P)
    L = d["metadata"]["n_cells"]
    res = {"rounds": a.rounds}

    for g, dd in copies.items():
        inv = np.concatenate([features.bilinear_invariants(np.asarray(dd["eigenvectors"][s:s + 500]))
                              for s in range(0, len(sets["labels"]), 500)])
        rows, imp = per_eigenvector(inv, sets, a.rounds, a.jobs)
        res[f"I_{g}"] = {"mean": mean_rows(rows), "rounds": rows, "importance_c_p_q": imp.round(4).tolist()}
        print(f"part I {g}: done ({time.time() - t0:.0f} s)", flush=True)

    prow = np.concatenate([features.projector_ab(np.asarray(d["eigenvectors"][s:s + 500]),
                                                 np.asarray(d["eigenvalues"][s:s + 500]))[:, 0, :]
                           for s in range(0, len(sets["labels"]), 500)])
    rows, imp = per_hamiltonian(prow, sets, a.rounds, a.jobs)
    signed = np.where(np.arange(L) > L // 2, np.arange(L) - L, np.arange(L))
    share = float(imp[np.isin(signed, HOP_RANGES)].sum() / imp.sum())
    top = np.argsort(imp)[::-1][:6]
    res["II_projector"] = {"mean": mean_rows(rows), "rounds": rows, "hop_range_share": share,
                           "top6_ranges": signed[top].tolist(), "importance_by_signed_range":
                           {int(signed[j]): round(float(imp[j]), 4) for j in np.argsort(signed)}}
    rows, _ = per_hamiltonian(d["params"], sets, a.rounds, a.jobs)
    res["II_control_t1t2"] = {"mean": mean_rows(rows)}
    S = prow * L                                         # rows are copies: L * row = range sums
    dom = signed[np.argmax(np.abs(S), 1)]
    rule = -dom
    labels = sets["labels"]
    res["II_dominant_range_rule"] = {n: float((rule[m] == labels[m]).mean())
                                     for n, m in (("pool", sets["pool"]), ("test", sets["test"]))}
    res["seconds"] = time.time() - t0

    I_p, I_r, II = res["I_parity"]["mean"], res["I_random_rotation"]["mean"], res["II_projector"]
    sc = {"I1_eig_val_in_0.60_0.70": all(0.60 <= m["eig_val"] <= 0.70 for m in (I_p, I_r)),
          "I2_gauges_agree_0.005": abs(I_p["eig_val"] - I_r["eig_val"]) <= 0.005
          and abs(I_p["ham_val"] - I_r["ham_val"]) <= 0.005,
          "I3_ham_val_ge_0.78": all(m["ham_val"] >= 0.78 for m in (I_p, I_r)),
          "II1_val_ge_0.95": II["mean"]["val"] >= 0.95,
          "II2_hop_share_ge_0.6": II["hop_range_share"] >= 0.6}
    sc["falsifier_fired"] = not (sc["I2_gauges_agree_0.005"] and sc["II1_val_ge_0.95"])
    res["scores"] = sc
    (a.out / "results.json").write_text(json.dumps(res, indent=1))
    print(f"done in {res['seconds']:.0f} s; wrote {a.out / 'results.json'}")


if __name__ == "__main__":
    main()
