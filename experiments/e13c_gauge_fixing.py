"""E13c: gauge fixing by the boundary condition and by the physics on QWZ (predictions
C1-C8 registered 2026-12-24 in PREDICTIONS.md before this script was written).

Datasets (scripts/generate_dataset.py; anchor copies via --part derive):
  clean   qwz_L10_periodic_numpy_g81                         (E13a's base)
  tw      qwz_L10_twisted_numpy_g81_th0p5_0p333333           twist (pi/2, pi/3), uniform gauge
  dis<d>  qwz_L10_periodic_numpy_g81_dis<d>_fresh_seed0      on-site m disorder, d = 0.5, 1, 2

X parts (tree and 25-tree forest on (Re psi, Im psi); hard and soft votes; impurity and
TreeSHAP path-dependent on 500 validation eigenvectors; 3 rounds of the registered split):
  clean_rp, tw_rp, dis0p5_rp, dis1_rp, dis2_rp   random_phase (seed 0), applied in memory
  tw_pw0, tw_pw46                                plane_wave anchor rule at sites 0, 46 (saved)
  dis1_a0, dis1_a46                              anchor rule at sites 0, 46 (saved; no translations)
P parts (tree, forest, 1-NN on the rows of site 0 of the ground-state projector): tw, dis0p5, dis1, dis2.
facts: data properties computed before any learner (merged points, label changes, twist-grid
convergence, participation ratios, twisted ceilings, anchor-move check).

    uv run experiments/e13c_gauge_fixing.py --part facts --jobs 4
    uv run experiments/e13c_gauge_fixing.py --part derive
    uv run experiments/e13c_gauge_fixing.py --part x:tw_rp
    uv run experiments/e13c_gauge_fixing.py --part p:dis1
    uv run experiments/e13c_gauge_fixing.py --part summary
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("TQDM_DISABLE", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from sshgauge import dataset, ensembling, gauges, models, naming  # noqa: E402
from e12a_attribution import load_state, save  # noqa: E402
from e13_chern import (CLASSES, FOREST, L, N, PROTO, merged, p_features, profile,  # noqa: E402
                       projector_blocks, round_split, scores, set_masks, shap_multiclass, x_features, x_site)

ROUNDS, N_SHAP = 3, 500
SHIFT = (3, 2)  # site 46 = (3, 2), orbital a
TWIST = (0.5, 1 / 3)
DELTAS = {"dis0p5": 0.5, "dis1": 1.0, "dis2": 2.0}
CACHE = ROOT / "data" / "e13c_cache"


def base(key: str) -> str:
    if key == "clean":
        return naming.base_name("qwz")
    if key == "tw":
        return naming.base_name("qwz", boundary="twisted", twist=TWIST)
    return naming.base_name("qwz", disorder=DELTAS[key], disorder_pattern="fresh")


# X part -> (base dataset, saved derived gauge block or None, random phase in memory)
X_PARTS = {"clean_rp": ("clean", None, True), "tw_rp": ("tw", None, True),
           "tw_pw0": ("tw", "plane_wave_site0", False), "tw_pw46": ("tw", "plane_wave_site46", False),
           **{f"{k}_rp": (k, None, True) for k in DELTAS},
           "dis1_a0": ("dis1", "anchor_site0", False), "dis1_a46": ("dis1", "anchor_site46", False)}
P_PARTS = ("tw",) + tuple(DELTAS)
PARTS = ("facts", "derive", "summary") + tuple(f"x:{k}" for k in X_PARTS) + tuple(f"p:{k}" for k in P_PARTS)


def load_base(key: str) -> dict:
    return dataset.load(naming.DATA_DIR / base(key))


def load_x(part: str) -> tuple[dict, bool]:
    key, derived, rp = X_PARTS[part]
    name = base(key) + (f"__{derived}" if derived else "")
    return dataset.load(naming.DATA_DIR / name), rp


def random_phase(vecs: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """gauges' random_phase with seed 0, Hamiltonian by Hamiltonian (same draws as transform)."""
    out = np.empty_like(vecs)
    for j, h in enumerate(ids):
        rng = np.random.default_rng([0, int(h)])
        out[j] = vecs[j] * np.exp(2j * np.pi * rng.random(len(vecs[j])))[:, None]
    return out


def rows(d: dict, idx: np.ndarray, rp: bool) -> np.ndarray:
    v = np.asarray(d["eigenvectors"][idx])
    return random_phase(v, np.asarray(d["hamiltonian_id"])[idx]) if rp else v


def merged_of(key: str, d: dict) -> np.ndarray:
    """Clean: E13a's rule. Twisted, disordered: any degenerate block (min spacing < 1e-8)."""
    if key == "clean":
        return merged(d)
    return np.asarray(d["min_spacing"]) < 1e-8


def roll_profile(p, shift=SHIFT) -> np.ndarray:
    """Site profile (index x + L y) translated by shift = (sx, sy)."""
    a = np.asarray(p, float).reshape(L, L)  # [y, x]
    return np.roll(np.roll(a, shift[0], axis=1), shift[1], axis=0).ravel()


def cos(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def top6(p) -> float:
    return float(np.sort(np.asarray(p, float))[-6:].sum())


# ----------------------------------------------------------------------------- facts

GRID_M, GRID_T = np.linspace(-3, 3, 81), np.linspace(-2, 2, 81)


def grid_index_of(m, t):
    return (np.rint((m - GRID_M[0]) / (GRID_M[1] - GRID_M[0])).astype(int),
            np.rint((t - GRID_T[0]) / (GRID_T[1] - GRID_T[0])).astype(int))


def line_posteriors_cos(params: np.ndarray, region: np.ndarray, cos_vals: np.ndarray, n_t: int = 4001) -> np.ndarray:
    """As E13a's line_posteriors, for given cos ky values (twisted grid): (n, len(cos_vals), 3)."""
    tp = np.linspace(-2, 2, n_t)
    out = np.zeros((len(params), len(cos_vals), 3))
    for s in range(0, len(params), 500):
        p = params[s:s + 500]
        for q, c in enumerate(cos_vals):
            mp = p[:, :1] + (p[:, 1:] - tp[None, :]) * c
            tpb = np.broadcast_to(tp, mp.shape)
            i, j = grid_index_of(mp, tpb)
            ok = (np.abs(mp) <= 3 + 1e-12) & (i >= 0) & (i < 81)
            ok &= region[np.clip(i, 0, 80), np.clip(j, 0, 80)]
            lab = models.chern(mp, tpb)
            ok &= np.isfinite(lab)
            cnt = np.stack([(ok & (lab == k)).sum(1) for k in CLASSES], 1).astype(float)
            out[s:s + 500, q] = cnt / np.maximum(cnt.sum(1, keepdims=True), 1)
    return out


def twisted_ceilings(params, labels, members, region, eval_masks) -> dict:
    """Per-eigenvector, hard- and soft-vote Bayes values with the twisted ky (no TRIM; 2L states per ky)."""
    idx = np.flatnonzero(members)
    cosv = np.cos((2 * np.pi * np.arange(L) + np.pi * TWIST[1]) / L)
    post = line_posteriors_cos(params[idx], region, cosv)
    true = np.searchsorted(CLASSES, labels[idx])
    best = np.argmax(post, 2)  # (n, L)
    eig = (best == true[:, None]).mean(1)
    hard = np.stack([(best == c).sum(1) for c in range(3)], 1).astype(float)
    soft = post.sum(1)

    def credited(sc):
        top = sc >= sc.max(1, keepdims=True) - 1e-9
        return top[np.arange(len(idx)), true]

    out = {}
    for name, m in eval_masks.items():
        sel = m[idx]
        if sel.any():
            out[name] = {"eig": float(eig[sel].mean()), "hard": float(credited(hard)[sel].mean()),
                         "soft": float(credited(soft)[sel].mean()), "n": int(sel.sum())}
    return out


def _check_chunk(args):
    rows_, onsite = args
    return [models.chern_twist(m, t, L, o, 12) for (m, t), o in zip(rows_, onsite)]


def run_facts(out: Path, jobs: int) -> None:
    rec: dict = {}
    for key in ("clean", "tw") + tuple(DELTAS):
        d = load_base(key)
        sets = ensembling.split_sets(d, PROTO)
        gapped = ~sets["gapless"]
        dbl = merged_of(key, d)
        r = {"n_gapped": int(gapped.sum()), "n_merged_gapped": int((dbl & gapped).sum()),
             "n_test": int(sets["test"].sum()), "n_pool": int(sets["pool"].sum()),
             "class_fractions_pool": [float(np.mean(sets["labels"][sets["pool"]] == c)) for c in CLASSES]}
        if key in DELTAS:
            we, wc = np.asarray(d["winding_exact"]), np.asarray(d["winding_clean"])
            both = np.isfinite(we) & np.isfinite(wc)
            r["labels"] = {"undefined": int((~np.isfinite(we)).sum()), "changed": int((both & (we != wc)).sum()),
                           "changed_fraction_of_defined": float((both & (we != wc)).sum() / both.sum()),
                           "defined_only_with_disorder": int((np.isfinite(we) & ~np.isfinite(wc)).sum()),
                           "changed_in_test": int((both & (we != wc) & sets["test"]).sum()),
                           "twist_gap_min_defined": float(np.asarray(d["twist_gap"])[np.isfinite(we)].min())}
            rng = np.random.default_rng([0, 50])
            pick = np.sort(rng.choice(len(we), 300, replace=False))
            prm = np.asarray(d["params"])[pick]
            ons = DELTAS[key] * np.asarray(d["disorder"])[pick, 0]
            tasks = [(prm[s:s + 25], ons[s:s + 25]) for s in range(0, 300, 25)]
            with ProcessPoolExecutor(max_workers=jobs) as ex:
                c12 = np.array([c for res in ex.map(_check_chunk, tasks) for c, _ in res])
            c8 = we[pick]
            ok = np.isfinite(c8) & np.isfinite(c12)
            r["convergence_12x12"] = {"n": 300, "both_defined": int(ok.sum()),
                                      "disagree": int((ok & (c8 != c12)).sum()),
                                      "defined_only_on_one_grid": int((np.isfinite(c8) != np.isfinite(c12)).sum())}
            pr = []
            for h in np.random.default_rng([0, 51]).choice(len(we), 100, replace=False):
                v = np.asarray(d["eigenvectors"][h])
                pr.append(1 / (N * (np.abs(v) ** 4).sum(1)))
            r["participation_ratio_median"] = float(np.median(pr))
        if key == "tw":
            prm = np.asarray(d["params"])
            gi = np.asarray(d["grid_index"])
            k = 2 * np.pi * np.arange(L) / L
            kx, ky = np.meshgrid(k + np.pi * TWIST[0] / L, k + np.pi * TWIST[1] / L, indexing="ij")
            # lattice Chern number on the twisted 10 x 10 momenta (Fukui-Hatsugai), against C
            c_tw = np.array([_fukui_on(prm_i, kx, ky) for prm_i in prm])
            r["fukui_twisted_momenta_agree_off_merged"] = float(np.mean((c_tw == sets["labels"])[gapped & ~dbl]))

            def region_of(mask):
                reg = np.zeros((81, 81), bool)
                reg[gi[mask, 0], gi[mask, 1]] = True
                return reg

            r["ceiling_test"] = twisted_ceilings(prm, sets["labels"], sets["test"], region_of(sets["test"]),
                                                 {"test": sets["test"], "test_off": sets["test"] & ~dbl})
            r["ceiling_val"] = []
            for rr in range(ROUNDS):
                _, val, _ = round_split(sets, len(prm), rr)
                r["ceiling_val"].append(twisted_ceilings(prm, sets["labels"], val, region_of(val),
                                                         {"val": val, "val_off": val & ~dbl}))
            p0 = naming.DATA_DIR / (base("tw") + "__plane_wave_site0")
            p46 = naming.DATA_DIR / (base("tw") + "__plane_wave_site46")
            if p0.exists() and p46.exists():
                a0, a46 = dataset.load(p0), dataset.load(p46)
                px, py = gauges.translation_permutations(L)
                cols = np.arange(N)
                for _ in range(SHIFT[0]):
                    cols = cols[px]
                for _ in range(SHIFT[1]):
                    cols = cols[py]
                hs = np.random.default_rng([0, 52]).choice(np.flatnonzero(gapped & ~dbl), 20, replace=False)
                errs = {}
                for name, c in (("forward", cols), ("backward", np.argsort(cols))):
                    errs[name] = max(float(np.abs(np.asarray(a46["eigenvectors"][h])
                                                  - np.asarray(a0["eigenvectors"][h])[:, c]).max()) for h in hs)
                r["anchor_move_max_error"] = errs
        rec[key] = r
        print(key, json.dumps({k: v for k, v in r.items() if not k.startswith("ceiling")}), flush=True)
    (out / "facts.json").write_text(json.dumps(rec, indent=1))


def _fukui_on(mt, kx, ky) -> float:
    dx, dy, dz = models.qwz_d(mt[0], mt[1], kx, ky)
    dn = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
    up = dz <= 0
    u = np.stack([np.where(up, dn - dz, dx - 1j * dy), np.where(up, -(dx + 1j * dy), -(dn + dz))], -1)
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    link = lambda a, b: np.sum(a.conj() * b, -1)  # noqa: E731
    ux, uy = np.roll(u, -1, 0), np.roll(u, -1, 1)
    uxy = np.roll(ux, -1, 1)
    f = np.angle(link(u, ux) * link(ux, uxy) * link(uxy, uy) * link(uy, u))
    return float(np.rint(f.sum() / (2 * np.pi)))


# ----------------------------------------------------------------------------- derived anchor datasets

def run_derive() -> None:
    for key, gauge, site in (("tw", "plane_wave", 0), ("tw", "plane_wave", 46),
                             ("dis1", "anchor", 0), ("dis1", "anchor", 46)):
        src = naming.DATA_DIR / base(key)
        dst = naming.DATA_DIR / naming.derived_name(src, gauge, param=site)
        if dst.exists():
            print(f"{dst.name}: exists", flush=True)
            continue
        gauges.derive(src, dst, gauge, param=site)
        print(f"{dst.name}: saved", flush=True)


# ----------------------------------------------------------------------------- X parts

def run_x(part: str, jobs: int, out: Path) -> None:
    key = X_PARTS[part][0]
    d, rp = load_x(part)
    config = {"input": f"x:{part}", "dataset": d["metadata"].get("created"), "gauges": d["metadata"].get("gauges"),
              "random_phase_in_memory": rp, "rounds_planned": ROUNDS, "n_shap": N_SHAP}
    path = out / f"x_{part}.json"
    st = load_state(path, config)
    sets = ensembling.split_sets(d, PROTO)
    labels = sets["labels"]
    n_ham = len(labels)
    dbl = merged_of(key, d)
    sites = x_site(np.arange(2 * N))
    for r in range(len(st["rounds"]), ROUNDS):
        t0 = time.time()
        train, val, rs = round_split(sets, n_ham, r)
        itr = np.flatnonzero(train)
        xtr = x_features(rows(d, itr, rp)).reshape(-1, 2 * N)
        ytr = np.repeat(labels[itr], N)
        tree = ensembling.make_classifier(PROTO, random_state=rs).fit(xtr, ytr)
        forest = ensembling.make_classifier(FOREST, random_state=rs, jobs=jobs).fit(xtr, ytr)
        del xtr
        rec = {"round": r, "n_train_ham": int(train.sum()), "seconds": {"fit": round(time.time() - t0, 1)}}
        evalh = np.flatnonzero(val | sets["test"])
        p_tree = np.zeros((n_ham, N), np.int8)
        p_forest = np.zeros((n_ham, N), np.int8)
        prob = np.zeros((n_ham, 3))
        for s in range(0, len(evalh), 100):
            h = evalh[s:s + 100]
            xc = x_features(rows(d, h, rp)).reshape(-1, 2 * N)
            p_tree[h] = tree.predict(xc).reshape(-1, N)
            pf = forest.predict_proba(xc)
            p_forest[h] = forest.classes_[np.argmax(pf, 1)].reshape(-1, N)
            prob[h] = pf.reshape(len(h), N, -1).sum(1)
        masks = set_masks(val, sets["test"], dbl)
        rec["accuracy"] = {"tree": scores(p_tree, labels, masks), "forest": scores(p_forest, labels, masks, prob)}
        rec["seconds"]["predict"] = round(time.time() - t0, 1)
        # explained validation eigenvectors: the same (Hamiltonian, eigenvector) pairs in every part
        rng = np.random.default_rng([PROTO.seed, 12, r])
        vh = np.repeat(np.flatnonzero(val), N)
        ve = np.tile(np.arange(N), int(val.sum()))
        pick = rng.choice(len(vh), N_SHAP, replace=False)
        xs = np.empty((N_SHAP, 2 * N), np.float32)
        for j, (hh, ee) in enumerate(zip(vh[pick], ve[pick])):
            xs[j] = x_features(rows(d, np.array([hh]), rp)[0, ee])
        prof = {"impurity": {ln: profile(c.feature_importances_, sites) for ln, c in (("tree", tree), ("forest", forest))},
                "shap_path": {ln: profile(shap_multiclass(c, xs), sites) for ln, c in (("tree", tree), ("forest", forest))}}
        rec["seconds"]["shap"] = round(time.time() - t0, 1)
        rec["profiles"] = prof
        rec["tree_leaves"] = int(tree.get_n_leaves())
        st["rounds"].append(rec)
        save(path, st)
        print(f"  x:{part} round {r + 1}/{ROUNDS}: {rec['seconds']}", flush=True)


# ----------------------------------------------------------------------------- P parts

def p_blocks(key: str, d: dict) -> np.ndarray:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"projector_blocks_{key}.npy"
    if not f.exists():
        vecs = d["eigenvectors"]
        blk = np.empty((len(vecs), 2, N), complex)
        for s in range(0, len(vecs), 200):
            blk[s:s + 200] = projector_blocks(np.asarray(vecs[s:s + 200]))
        np.save(f, blk)
    return np.load(f)


def run_p(key: str, jobs: int, out: Path) -> None:
    d = load_base(key)
    config = {"input": f"p:{key}", "dataset": d["metadata"].get("created"), "rounds_planned": ROUNDS}
    path = out / f"p_{key}.json"
    st = load_state(path, config)
    sets = ensembling.split_sets(d, PROTO)
    labels = sets["labels"]
    dbl = merged_of(key, d)
    feats = p_features(p_blocks(key, d))
    for r in range(len(st["rounds"]), ROUNDS):
        t0 = time.time()
        train, val, rs = round_split(sets, len(labels), r)
        masks = set_masks(val, sets["test"], dbl)
        lrn = {"tree": ensembling.make_classifier(PROTO, random_state=rs).fit(feats[train], labels[train]),
               "forest": ensembling.make_classifier(FOREST, random_state=rs, jobs=jobs).fit(feats[train], labels[train]),
               "1nn": KNeighborsClassifier(n_neighbors=1, algorithm="brute").fit(feats[train], labels[train])}
        rec = {"round": r, "accuracy": {ln: {mn: float((c.predict(feats[m]) == labels[m]).mean())
                                             for mn, m in masks.items() if m.any()} for ln, c in lrn.items()},
               "seconds": round(time.time() - t0, 1)}
        st["rounds"].append(rec)
        save(path, st)
        print(f"  p:{key} round {r + 1}/{ROUNDS}: {rec['seconds']} s", flush=True)


# ----------------------------------------------------------------------------- scoring

def mean_over(st: dict, *keys) -> float:
    vals = []
    for rec in st["rounds"]:
        v = rec
        for k in keys:
            v = v[k]
        vals.append(v)
    return float(np.mean(vals))


def mean_prof(st: dict, method: str, learner: str) -> np.ndarray:
    return np.mean([rec["profiles"][method][learner] for rec in st["rounds"]], 0)


def summarize(out: Path) -> dict:
    X = {k: json.loads((out / f"x_{k}.json").read_text()) for k in X_PARTS}
    P = {k: json.loads((out / f"p_{k}.json").read_text()) for k in P_PARTS}
    F = json.loads((out / "facts.json").read_text())
    acc = {k: {ln: {m: mean_over(s, "accuracy", ln, m) for m in s["rounds"][0]["accuracy"][ln]}
               for ln in ("tree", "forest")} for k, s in X.items()}
    pacc = {k: {ln: {m: mean_over(s, "accuracy", ln, m) for m in s["rounds"][0]["accuracy"][ln]}
                for ln in ("tree", "forest", "1nn")} for k, s in P.items()}
    t6 = {k: {f"{mth}/{ln}": top6(mean_prof(s, mth, ln)) for mth in ("impurity", "shap_path") for ln in ("tree", "forest")}
          for k, s in X.items()}
    cv = F["tw"]["ceiling_val"]
    ceil = {"val_off": float(np.mean([c["val_off"]["eig"] for c in cv])), "test_off": F["tw"]["ceiling_test"]["test_off"]["eig"],
            "val_off_hard": float(np.mean([c["val_off"]["hard"] for c in cv])),
            "val_off_soft": float(np.mean([c["val_off"]["soft"] for c in cv]))}
    S: dict = {"accuracy_x": acc, "accuracy_p": pacc, "top6": t6, "twisted_ceilings": ceil}
    c1 = {f"{k}/{ln}": (acc[k][ln]["val_off_eig"], acc[k][ln]["test_off_eig"])
          for k in ("tw_rp", "tw_pw0", "tw_pw46") for ln in ("tree", "forest")}
    S["C1"] = {"rows": c1, "holds": all(v <= ceil["val_off"] + 0.02 and t <= ceil["test_off"] + 0.02 for v, t in c1.values())}

    def covariance(a0: str, a46: str) -> dict:
        return {f"{mth}/{ln}": cos(mean_prof(X[a46], mth, ln), roll_profile(mean_prof(X[a0], mth, ln)))
                for mth in ("impurity", "shap_path") for ln in ("tree", "forest")}

    c2 = covariance("tw_pw0", "tw_pw46")
    S["C2"] = {"cosine": c2, "holds": c2["impurity/tree"] >= 0.9 and c2["impurity/forest"] >= 0.9}
    c3a = (t6["tw_rp"]["impurity/forest"] <= 0.15 and t6["tw_rp"]["shap_path/forest"] <= 0.15
           and abs(acc["tw_rp"]["forest"]["val_off_eig"] - acc["tw_pw0"]["forest"]["val_off_eig"]) <= 0.05)
    c3b = t6["tw_pw0"]["impurity/tree"] >= 0.25
    S["C3"] = {"a_holds": c3a, "b_holds": c3b, "holds": c3a and c3b}
    d4 = acc["tw_rp"]["forest"]["val_off_eig"] - acc["clean_rp"]["forest"]["val_off_eig"]
    S["C4"] = {"tw_minus_clean": d4, "holds": abs(d4) <= 0.05}
    fe = {k: acc[f"{k}_rp"]["forest"]["val_off_eig"] for k in DELTAS}
    clean = acc["clean_rp"]["forest"]["val_off_eig"]
    mono = fe["dis0p5"] + 0.01 >= fe["dis1"] and fe["dis1"] + 0.01 >= fe["dis2"]
    S["C5"] = {"forest_val_off_eig": fe, "clean": clean,
               "holds": all(v <= clean + 0.02 for v in fe.values()) and mono}
    c6 = {k: {"P_forest": pacc[k]["forest"]["val_off"], "X_forest_soft": acc[f"{k}_rp"]["forest"]["val_off_soft"]}
          for k in DELTAS}
    S["C6"] = {"rows": c6, "holds": all(r["P_forest"] >= r["X_forest_soft"] + 0.10 for r in c6.values())
               and all(c6[k]["P_forest"] >= 0.90 for k in ("dis0p5", "dis1"))}
    S["C7"] = {"holds": all(t6[f"{k}_rp"]["impurity/forest"] <= 0.15 and t6[f"{k}_rp"]["shap_path/forest"] <= 0.15
                            for k in DELTAS)}
    c8 = covariance("dis1_a0", "dis1_a46")
    c8a = t6["dis1_a0"]["impurity/tree"] >= 0.25
    c8b = c8["impurity/tree"] >= 0.9 and c8["impurity/forest"] >= 0.9
    S["C8"] = {"a_holds": c8a, "cosine": c8, "b_holds": c8b, "holds": c8a and c8b}
    S["falsifier_T7"] = (not c3b) and (not c8a) and S["C2"]["holds"]
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    return S


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", choices=PARTS, required=True)
    ap.add_argument("--jobs", type=int, default=1, help="processes (facts) or forest cores")
    ap.add_argument("--rounds", type=int, default=ROUNDS, help="smoke tests only")
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "e13c")
    a = ap.parse_args()
    globals()["ROUNDS"] = a.rounds
    a.results.mkdir(parents=True, exist_ok=True)
    if a.part == "facts":
        run_facts(a.results, a.jobs)
    elif a.part == "derive":
        run_derive()
    elif a.part == "summary":
        summarize(a.results)
        print(f"summary written to {a.results / 'summary.json'}")
    elif a.part.startswith("x:"):
        run_x(a.part[2:], a.jobs, a.results)
    else:
        run_p(a.part[2:], a.jobs, a.results)


if __name__ == "__main__":
    main()
