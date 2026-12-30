"""E17 Task A: graph Laplacian positional encodings and their gauges (predictions L1-L8 registered
2026-12-27 in PREDICTIONS.md, before this script was written; implementation decisions
recorded there before any learner run).

Parts
  data                 graphs (1000 per family, n = 48, two anchors each), spectra, the cut, the
                       deterministic gauges (solver, anchor rule, MAP), labels; data/e17/<group>.npz
  run:<group>:<round>  one split and one draw of the random gauges (seed = round); trees and
                       forests on every gauge (main and control rules), invariant features, nets
                       (MLP + sign aug, MLP + sign and basis aug, SignNet-type, MLP on invariants,
                       GCN + sign aug), attributions, the rotation test (L6) and fibre fractions
                       (L7); results/e17/<group>_r<round>.json
  summary              round means and the registered scores; results/e17/summary.json

Feature layout (24): node coordinates on the K = 8 mode slots, anchor coordinates, eigenvalues;
slots beyond k_eff are zero. Rows are (graph, anchor, node != anchor).

    uv run experiments/e17_graph_pe.py data
    uv run experiments/e17_graph_pe.py run:G2:0
    uv run experiments/e17_graph_pe.py summary
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sshgauge import graph_gauges as gg  # noqa: E402

N = 48
K = gg.K
N_ANCHORS = 2
GAUGES = ("solver", "random_sign", "random_basis", "anchor", "map")
GROUP_IDX = {g: i for i, g in enumerate(gg.GROUPS)}
N_ATTR = 1000  # validation rows for TreeSHAP, gradients, fibre fractions
N_KSHAP, N_BG, KSHAP_NSAMPLES = 200, 100, 512
IG_STEPS = 32
LR, WD, BATCH, PATIENCE = 1e-3, 1e-4, 512, 5
GCN_BATCH = 32
NET_VALID = 0.85  # L6/L7 void below this validation accuracy


# ============================================================================ data

def make_family(fam: str, n_graphs: int) -> dict:
    rng = np.random.default_rng(np.random.SeedSequence([1717, list(gg.FAMILIES).index(fam)]))
    R = {k: [] for k in ("A", "lamk", "V", "Vmap", "Vanc", "space", "pos", "keff", "gap", "anchors",
                         "sfail", "bfail", "fallback", "key")}
    rows = {k: [] for k in ("y", "keep", "h", "rel")}
    redrawn = 0
    for _ in range(n_graphs):
        while True:  # redraw graphs whose first non-trivial eigenspace exceeds K (empty cut)
            A = gg.FAMILIES[fam](N, rng)
            lam, V = gg.spectrum(A)
            sp = gg.cut_modes(lam)
            if sp:
                break
            redrawn += 1
        idx = np.concatenate(sp)
        m = len(idx)

        def pad(W):
            return np.pad(W[:, idx], ((0, 0), (0, K - m)))

        anchors = rng.choice(N, N_ANCHORS, replace=False)
        Wm, sf, bf = gg.map_canon(V, sp)
        Vr = gg.random_basis(V, sp, rng)
        va, fb = [], []
        for a in anchors:
            Wa, f = gg.anchor_rule(V, sp, a)
            Wb, _ = gg.anchor_rule(Vr, sp, a)
            assert np.abs(Wa[:, idx] - Wb[:, idx]).max() < 1e-10, "anchor rule depends on the input gauge"
            va.append(pad(Wa))
            fb.append(f)
            y, keep, h, rel = gg.labels(lam, V, sp, a)
            for k, v in zip(("y", "keep", "h", "rel"), (y, keep, h, rel)):
                rows[k].append(v)
        space, pos = gg.mode_space(sp)
        lamk = np.zeros(K)
        lamk[:m] = lam[idx]
        R["A"].append(A.astype(np.uint8))
        R["lamk"].append(lamk)
        R["V"].append(pad(V))
        R["Vmap"].append(pad(Wm))
        R["Vanc"].append(np.array(va))
        R["space"].append(space)
        R["pos"].append(pos)
        R["keff"].append(m)
        R["gap"].append(lam[idx[-1] + 1] - lam[idx[-1]])
        R["anchors"].append(anchors)
        R["sfail"].append(sf)
        R["bfail"].append(bf)
        R["fallback"].append(fb)
        R["key"].append(hashlib.sha1((np.round(lam, 9) + 0.0).tobytes()).hexdigest()[:16])
    out = {k: np.array(v) for k, v in R.items()}
    out.update({k: np.concatenate(v) for k, v in rows.items()})
    out["redrawn"] = np.array(redrawn)
    return out


def part_data(args):
    args.data.mkdir(parents=True, exist_ok=True)
    report = {}
    for group, fams in gg.GROUPS.items():
        t0 = time.time()
        parts = [make_family(f, args.n_graphs) for f in fams]
        redrawn = {f: int(p.pop("redrawn")) for f, p in zip(fams, parts)}
        D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        D["family"] = np.repeat(np.arange(len(fams)), args.n_graphs)
        G = len(D["A"])
        rg = np.repeat(np.arange(G), N_ANCHORS * (N - 1))
        rj = np.tile(np.repeat(np.arange(N_ANCHORS), N - 1), G)
        ri = np.concatenate([np.delete(np.arange(N), a) for a in D["anchors"].ravel()])
        D["row_g"], D["row_j"], D["row_i"] = rg, rj, ri
        # consistency of the row features with graph_gauges (a few rows)
        for g in range(0, G, max(1, G // 5)):
            lam, V = gg.spectrum(D["A"][g].astype(float))
            sp = gg.cut_modes(lam)
            a = D["anchors"][g, 0]
            sel = (rg == g) & (rj == 0)
            X = row_x(D["V"], D["lamk"], D["anchors"], rg[sel], rj[sel], ri[sel])
            assert np.allclose(invariants(X, D["space"][rg[sel]]), gg.invariant_features(lam, V, sp, a), atol=1e-12)
        np.savez_compressed(args.data / f"{group}.npz", fams=np.array(fams), **D)
        report[group] = {
            "families": list(fams), "graphs": int(G), "rows": int(len(rg)),
            "distinct_spectra": int(len(np.unique(D["key"]))),
            "map_sign_fail": {f: int(D["sfail"][D["family"] == i].sum()) for i, f in enumerate(fams)},
            "map_basis_fail": {f: int(D["bfail"][D["family"] == i].sum()) for i, f in enumerate(fams)},
            "simple_spaces": {f: int(sum(((D["space"][g] >= 0) & (np.bincount(D["space"][g][D["space"][g] >= 0])[np.maximum(D["space"][g], 0)] == 1)).sum()
                                         for g in np.flatnonzero(D["family"] == i))) for i, f in enumerate(fams)},
            "anchor_fallback_samples": {f: int((D["fallback"][D["family"] == i] > 0).sum()) for i, f in enumerate(fams)},
            "redrawn_empty_cut": redrawn, "excluded_frac": float(1 - D["keep"].mean()), "seconds": round(time.time() - t0, 1),
        }
        print(group, json.dumps(report[group]), flush=True)
    (args.out).mkdir(parents=True, exist_ok=True)
    (args.out / "data_report.json").write_text(json.dumps(report, indent=1))


# ============================================================================ features and gauges

def row_x(Vg, lamk, anchors, rg, rj, ri, per_anchor=False):
    """Rows (node coords, anchor coords, eigenvalues). Vg (G, n, K), or (G, A, n, K) if per_anchor."""
    a = anchors[rg, rj]
    if per_anchor:
        node, anc = Vg[rg, rj, ri], Vg[rg, rj, a]
    else:
        node, anc = Vg[rg, ri], Vg[rg, a]
    return np.hstack([node, anc, lamk[rg]]).astype(np.float64)


def invariants(X, space):
    """(R, 4K): Pi_E(i,a), Pi_E(i,i), Pi_E(a,a), lambda_E per eigenspace slot, from the row features."""
    node, anc, lv = X[:, :K], X[:, K:2 * K], X[:, 2 * K:]
    F = np.zeros((len(X), 4, K))
    for e in range(K):
        m = space == e
        F[:, 0, e] = (node * anc * m).sum(1)
        F[:, 1, e] = (node ** 2 * m).sum(1)
        F[:, 2, e] = (anc ** 2 * m).sum(1)
        F[:, 3, e] = (lv * m).max(1)
    return F.reshape(len(X), -1)


def orth_mats(space, rng, kind):
    """Per-graph K x K orthogonal maps of the mode slots. kind: sign, basis (Haar + signs), rot (Haar)."""
    G = len(space)
    M = np.zeros((G, K, K))
    for g in range(G):
        Mg = np.eye(K)
        if kind in ("basis", "rot"):
            for e in np.unique(space[g][space[g] >= 0]):
                s = np.flatnonzero(space[g] == e)
                if len(s) > 1:
                    Mg[np.ix_(s, s)] = gg.haar(len(s), rng)
        if kind in ("sign", "basis"):
            Mg = Mg * rng.choice([-1.0, 1.0], K)[None, :]
        M[g] = Mg
    return M


def apply_rows(X, M, rg):
    Mr = M[rg]
    node = np.einsum("rk,rkl->rl", X[:, :K], Mr)
    anc = np.einsum("rk,rkl->rl", X[:, K:2 * K], Mr)
    return np.hstack([node, anc, X[:, 2 * K:]])


def gauge_V(D, gauge, rng):
    V = D["V"]
    if gauge == "solver":
        return V
    if gauge in ("random_sign", "random_basis"):
        M = orth_mats(D["space"], rng, "sign" if gauge == "random_sign" else "basis")
        return np.einsum("gnk,gkl->gnl", V, M)
    if gauge == "map":
        return D["Vmap"]
    if gauge == "anchor":
        return D["Vanc"]
    raise ValueError(gauge)


# ============================================================================ splits

def split(D, rnd):
    keys = np.unique(D["key"])
    rng = np.random.default_rng([rnd, 99])
    keys = keys[rng.permutation(len(keys))]
    ntr, nva = int(round(0.5 * len(keys))), int(round(0.25 * len(keys)))
    which = {k: (0 if i < ntr else 1 if i < ntr + nva else 2) for i, k in enumerate(keys)}
    hold_keys = set(keys[:ntr][rng.permutation(ntr)[: int(round(0.1 * ntr))]])
    gset = np.array([which[k] for k in D["key"]])
    ghold = np.array([k in hold_keys for k in D["key"]])
    return gset, ghold


def near_boundary(mask, score, frac=0.2):
    idx = np.flatnonzero(mask)
    cut = np.quantile(score[idx], frac)
    out = np.zeros_like(mask)
    out[idx[score[idx] <= cut]] = True
    return out


# ============================================================================ trees

def tree(kind, seed):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    if kind == "tree":
        return DecisionTreeClassifier(criterion="entropy", random_state=seed)
    return RandomForestClassifier(n_estimators=25, criterion="entropy", random_state=seed, n_jobs=1)


def treeshap(clf, xs):
    import shap
    v = np.asarray(shap.TreeExplainer(clf).shap_values(xs, check_additivity=False))
    if v.ndim == 3:
        v = v[..., 1] if v.shape[-1] == 2 else v[1]
    return v


def role_stats(phi, space, pos, frac_rows_nonanchor=None):
    """Aggregates of per-row |attributions| (R, 24) by role; pos/space per row (R, K)."""
    a = np.abs(phi)
    tot = a.sum()
    node, anc, lv = a[:, :K], a[:, K:2 * K], a[:, 2 * K:]
    out = {"share_node": float(node.sum() / tot), "share_anchor": float(anc.sum() / tot),
           "share_lambda": float(lv.sum() / tot),
           "share_node_nonanchor_vectors": float((node * (pos >= 1)).sum() / tot),
           "per_feature": (a.mean(0)).tolist()}
    # L4b: per eigenspace number e of dimension 2, aggregated |phi| at positions 0, 1 (node role)
    ratios = {}
    dims = np.stack([(space == e).sum(1) for e in range(K)], 1)
    for e in range(K):
        r = dims[:, e] == 2
        if r.sum() < 50:
            continue
        A = [(node * ((space == e) & (pos == p)))[r].sum() for p in (0, 1)]
        if sum(A) > 0:
            ratios[str(e)] = float(max(A) / sum(A))
    out["dim2_max_share"] = ratios
    out["dim2_max_share_mean"] = float(np.mean(list(ratios.values()))) if ratios else None
    return out


def impurity_nonanchor_share(imp, pos_train):
    frac = (pos_train >= 1).mean(0)  # per node column, fraction of rows where it is a non-anchor vector
    return float((imp[:K] * frac).sum() / imp.sum())


# ============================================================================ nets

def torch_setup():
    import torch
    torch.set_num_threads(1)
    return torch


def build_nets():
    torch = torch_setup()
    nn = torch.nn

    class MLP(nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
            self.net = nn.Sequential(nn.Linear(len(scale), 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                                     nn.Linear(128, 1))

        def forward(self, x):
            return self.net(x * self.scale).squeeze(-1)

    class SignNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.phi = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
            self.rho = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 1))
            self.s = float(np.sqrt(N))

        def forward(self, x):
            vi, va, lv = x[:, :K] * self.s, x[:, K:2 * K] * self.s, x[:, 2 * K:]
            mask = (lv > 0).float().unsqueeze(-1)
            h = self.phi(torch.stack([vi, va, lv], -1)) + self.phi(torch.stack([-vi, -va, lv], -1))
            return self.rho((h * mask).sum(1)).squeeze(-1)

    class GCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1, self.w2 = nn.Linear(3 * K + 1, 64), nn.Linear(64, 64)
            self.head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
            sc = np.r_[np.full(2 * K, np.sqrt(N)), np.ones(K + 1)]
            self.register_buffer("scale", torch.tensor(sc, dtype=torch.float32))

        def forward(self, F, Ah):
            h = torch.relu(Ah @ self.w1(F * self.scale))
            h = torch.relu(Ah @ self.w2(h))
            return self.head(h).squeeze(-1)

    return torch, MLP, SignNet, GCN


def train_rows(torch, net, Xtr, ytr, Xho, yho, seed, max_epochs, aug=None):
    """aug(epoch_rng) -> augmented Xtr (numpy) or None. Early stopping on the held-out rows."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    lossf = torch.nn.BCEWithLogitsLoss()
    xho, yho_t = torch.tensor(Xho, dtype=torch.float32), torch.tensor(yho, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.float32)
    best, best_state, bad, ep = np.inf, None, 0, 0
    for ep in range(max_epochs):
        xtr = torch.tensor(aug(rng) if aug else Xtr, dtype=torch.float32)
        net.train()
        for b in np.array_split(rng.permutation(len(xtr)), max(1, len(xtr) // BATCH)):
            opt.zero_grad()
            lossf(net(xtr[b]), ytr_t[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            lho = float(lossf(net(xho), yho_t))
        if lho < best - 1e-5:
            best, best_state, bad = lho, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(best_state)
    net.eval()
    return {"epochs": ep + 1, "holdout_loss": best}


def predict_rows(torch, net, X):
    with torch.no_grad():
        return np.concatenate([net(torch.tensor(X[b], dtype=torch.float32)).numpy()
                               for b in np.array_split(np.arange(len(X)), max(1, len(X) // 8192))])


def grads_rows(torch, net, X):
    x = torch.tensor(X, dtype=torch.float32, requires_grad=True)
    net(x).sum().backward()
    return x.grad.numpy().astype(np.float64)


def ig_rows(torch, net, X, steps=IG_STEPS):
    tot = np.zeros_like(X)
    for s in range(1, steps + 1):
        tot += grads_rows(torch, net, X * (s - 0.5) / steps)
    return X * tot / steps


def tangents(xvec, space_row, layout_blocks):
    """Orbit tangents at one input: for each degenerate eigenspace, generators G_pq acting jointly on
    every coordinate block (list of index arrays of length K). xvec flat; returns orthonormal Q (dim, t)."""
    T = []
    for e in np.unique(space_row[space_row >= 0]):
        s = np.flatnonzero(space_row == e)
        for p in range(len(s)):
            for q in range(p + 1, len(s)):
                t = np.zeros_like(xvec)
                for blk in layout_blocks:
                    t[blk[s[p]]] = -xvec[blk[s[q]]]
                    t[blk[s[q]]] = xvec[blk[s[p]]]
                T.append(t)
    if not T:
        return np.zeros((len(xvec), 0))
    U, sv, _ = np.linalg.svd(np.array(T).T, full_matrices=False)
    return U[:, sv > 1e-10 * max(1.0, sv.max())]


def fibre_fraction(g, Q):
    n2 = float(g @ g)
    return float(((Q.T @ g) ** 2).sum() / n2) if n2 > 0 else np.nan


# ============================================================================ run

class Run:
    def __init__(self, args, group, rnd):
        self.args, self.group, self.rnd = args, group, rnd
        self.D = dict(np.load(args.data / f"{group}.npz"))
        self.fams = list(self.D["fams"])
        D = self.D
        self.rg, self.rj, self.ri = D["row_g"], D["row_j"], D["row_i"]
        self.gset, self.ghold = split(D, rnd)
        rs, rh = self.gset[self.rg], self.ghold[self.rg]
        keep = D["keep"].astype(bool)
        self.sp_rows, self.pos_rows = D["space"][self.rg], D["pos"][self.rg]
        # main rule
        self.m_tr = (rs == 0) & keep
        self.m_trn = self.m_tr & ~rh  # nets train here, early-stop on m_ho
        self.m_ho = self.m_tr & rh
        self.m_va = (rs == 1) & keep
        self.m_te = near_boundary((rs == 2) & keep, D["rel"])
        self.y = D["y"].astype(int)
        # control rule: c = median h over training rows of each family
        fam_r = D["family"][self.rg]
        c = np.array([np.median(D["h"][(rs == 0) & (fam_r == f)]) for f in range(len(self.fams))])
        self.c = c
        self.yc = (D["h"] > c[fam_r]).astype(int)
        self.c_tr, self.c_va = rs == 0, rs == 1
        self.c_te = near_boundary(rs == 2, np.abs(D["h"] - c[fam_r]) / c[fam_r])
        rng = np.random.default_rng([rnd, GROUP_IDX[group], 7])
        self.V = {g: gauge_V(D, g, rng) for g in GAUGES}
        self.X = {g: row_x(self.V[g], D["lamk"], D["anchors"], self.rg, self.rj, self.ri, per_anchor=(g == "anchor"))
                  for g in GAUGES}
        self.XI = invariants(self.X["solver"], self.sp_rows)
        self.attr_rows = np.sort(np.random.default_rng([rnd, 5]).choice(np.flatnonzero(self.m_va),
                                                                        min(N_ATTR, int(self.m_va.sum())), replace=False))
        self.res = {"group": group, "round": rnd, "families": self.fams, "control_thresholds": c.tolist(),
                    "sizes": {k: int(v.sum()) for k, v in [("train", self.m_tr), ("val", self.m_va), ("test", self.m_te),
                                                           ("ctrl_train", self.c_tr), ("ctrl_val", self.c_va)]},
                    "trees": {}, "nets": {}, "timing": {}}
        self.control = group in ("G1", "G2p")

    def acc(self, pred, y, mask):
        return float((pred[mask] == y[mask]).mean())

    # ---------------------------------------------------------------- trees
    def trees(self):
        D = self.D
        for label in ("main", "control") if self.control else ("main",):
            y, tr, va, te = ((self.y, self.m_tr, self.m_va, self.m_te) if label == "main"
                             else (self.yc, self.c_tr, self.c_va, self.c_te))
            feats = [(g, self.X[g]) for g in GAUGES] + ([("invariant", self.XI)] if label == "main" else [])
            for name, X in feats:
                for kind in ("tree", "forest"):
                    t0 = time.time()
                    clf = tree(kind, self.rnd).fit(X[tr], y[tr])
                    pred = clf.predict(X)
                    r = {"val": self.acc(pred, y, va), "test": self.acc(pred, y, te),
                         "impurity": clf.feature_importances_.tolist()}
                    if kind == "tree":
                        r["depth"], r["leaves"] = int(clf.get_depth()), int(clf.get_n_leaves())
                    if label == "main" and name != "invariant":
                        pos_tr = self.pos_rows[tr]
                        r["impurity_nonanchor_share"] = impurity_nonanchor_share(clf.feature_importances_, pos_tr)
                        if not self.args.no_shap:
                            xs = X[self.attr_rows]
                            t1 = time.time()
                            phi = treeshap(clf, xs)
                            r["treeshap"] = role_stats(phi, self.sp_rows[self.attr_rows], self.pos_rows[self.attr_rows])
                            r["treeshap_seconds"] = round(time.time() - t1, 1)
                            if name == "anchor":
                                r["exact_agreement"] = self.exact_agreement(phi, xs)
                    if label == "main" and D["family"] is not None and self.group == "G2p" and kind == "forest":
                        r["acc_by_gap"] = self.acc_by_gap(pred)
                    r["seconds"] = round(time.time() - t0, 1)
                    self.res["trees"][f"{label}/{name}/{kind}"] = r
                    print(f"  {self.group} r{self.rnd} {label}/{name}/{kind} {r['seconds']} s", flush=True)

    def exact_agreement(self, phi, xs):
        from scipy.stats import spearmanr
        node, anc, lv = xs[:, :K], xs[:, K:2 * K], xs[:, 2 * K:]
        ex = np.abs(np.exp(-gg.TAU * lv) * anc * node)
        rho = []
        for a, b in zip(np.abs(phi[:, :K]), ex):
            if a.std() > 0 and b.std() > 0:
                rho.append(spearmanr(a, b)[0])
        return {"spearman_node_slots_mean": float(np.nanmean(rho)), "n": len(rho)}

    def acc_by_gap(self, pred):
        gap = self.D["gap"][self.rg]
        va = self.m_va
        qs = np.quantile(gap[va], [0, 0.2, 0.4, 0.6, 0.8, 1])
        out = []
        for lo, hi in zip(qs[:-1], qs[1:]):
            m = va & (gap >= lo) & (gap <= hi)
            out.append({"gap_lo": float(lo), "gap_hi": float(hi), "acc": self.acc(pred, self.y, m)})
        return out

    # ---------------------------------------------------------------- nets
    def nets(self):
        torch, MLP, SignNet, GCN = build_nets()
        coord_scale = np.r_[np.full(2 * K, np.sqrt(N)), np.ones(K)]
        inv_scale = np.r_[np.full(3 * K, float(N)), np.ones(K)]
        Xs, y = self.X["solver"], self.y
        tr, ho, va = self.m_trn, self.m_ho, self.m_va
        rg_tr = self.rg[tr]
        space = self.D["space"]
        max_ep = self.args.max_epochs

        def aug(kind):
            return lambda rng: apply_rows(Xs[tr], orth_mats(space, rng, kind), rg_tr)

        specs = {
            "mlp_sign": (lambda: MLP(coord_scale), Xs, aug("sign")),
            "mlp_signbasis": (lambda: MLP(coord_scale), Xs, aug("basis")),
            "signnet": (lambda: SignNet(), Xs, None),
            "mlp_invariant": (lambda: MLP(inv_scale), self.XI, None),
        }
        for name, (make, X, augf) in specs.items():
            t0 = time.time()
            net = make()
            info = train_rows(torch, net, X[tr], y[tr], X[ho], y[ho], self.rnd, max_ep, augf)
            logit = predict_rows(torch, net, X)
            pred = (logit > 0).astype(int)
            r = {"val": self.acc(pred, y, va), "test": self.acc(pred, y, self.m_te), **info}
            r.update(self.net_analyses(torch, net, name, logit))
            r["seconds"] = round(time.time() - t0, 1)
            self.res["nets"][name] = r
            print(f"  {self.group} r{self.rnd} net {name} {r['seconds']} s, {info['epochs']} epochs", flush=True)
        t0 = time.time()
        self.res["nets"]["gcn_sign"] = self.gcn(torch, GCN)
        self.res["nets"]["gcn_sign"]["seconds"] = round(time.time() - t0, 1)
        print(f"  {self.group} r{self.rnd} net gcn_sign {self.res['nets']['gcn_sign']['seconds']} s", flush=True)

    def transformed_inputs(self, name, kind, seed):
        """Validation-relevant inputs after a fresh per-graph transform of the solver gauge."""
        M = orth_mats(self.D["space"], np.random.default_rng(seed), kind)
        Xt = apply_rows(self.X["solver"], M, self.rg)
        return invariants(Xt, self.sp_rows) if name == "mlp_invariant" else Xt

    def net_analyses(self, torch, net, name, logit):
        va = self.m_va
        out = {}
        pred = logit > 0
        for kind in ("rot", "sign"):
            Xt = self.transformed_inputs(name, kind, 1)
            p2 = predict_rows(torch, net, Xt[va]) > 0
            out[f"unchanged_{kind}"] = float((p2 == pred[va]).mean())
        X = self.XI if name == "mlp_invariant" else self.X["solver"]
        xs = X[self.attr_rows]
        g = grads_rows(torch, net, xs)
        out["grad_x_input"] = np.abs(g * xs).mean(0).tolist()
        out["ig"] = np.abs(ig_rows(torch, net, xs)).mean(0).tolist()
        if name != "mlp_invariant":
            blocks = [np.arange(K), np.arange(K, 2 * K)]
            ff, rr = [], []
            for x, gi, sr in zip(xs, g, self.sp_rows[self.attr_rows]):
                Q = tangents(x, sr, blocks)
                if Q.shape[1] == 0:
                    continue
                ff.append(fibre_fraction(gi, Q))
                rr.append(Q.shape[1] / len(x))
            out["fibre"] = {"median": float(np.nanmedian(ff)) if ff else None,
                            "r_median": float(np.median(rr)) if rr else None, "n": len(ff)}
        if not self.args.no_kshap:
            import shap
            t0 = time.time()
            rng = np.random.default_rng([self.rnd, 6])
            bg = X[self.m_trn][rng.choice(int(self.m_trn.sum()), N_BG, replace=False)]
            f = lambda z: predict_rows(torch, net, np.asarray(z, dtype=np.float64))  # noqa: E731
            sv = shap.KernelExplainer(f, bg).shap_values(xs[:N_KSHAP], nsamples=KSHAP_NSAMPLES, silent=True)
            out["kernelshap"] = np.abs(np.asarray(sv)).mean(0).tolist()
            out["kernelshap_seconds"] = round(time.time() - t0, 1)
        return out

    # ---------------------------------------------------------------- GCN
    def gcn(self, torch, GCN):
        D = self.D
        G = len(D["A"])
        A = D["A"].astype(np.float32) + np.eye(N, dtype=np.float32)
        dinv = 1 / np.sqrt(A.sum(2))
        Ah = torch.tensor(dinv[:, :, None] * A * dinv[:, None, :])
        S = G * N_ANCHORS  # samples (g, j); rows are ordered (g, j, i != a)
        sg, sj = np.repeat(np.arange(G), N_ANCHORS), np.tile(np.arange(N_ANCHORS), G)
        sa = D["anchors"][sg, sj]
        rs = (self.rg * N_ANCHORS + self.rj)  # sample of each row
        Y = np.zeros((S, N), np.float32)
        Mtr, Mho, Mall = (np.zeros((S, N), bool) for _ in range(3))
        Y[rs, self.ri] = self.y
        Mtr[rs[self.m_trn], self.ri[self.m_trn]] = True
        Mho[rs[self.m_ho], self.ri[self.m_ho]] = True
        Mall[rs, self.ri] = True
        s_tr = np.flatnonzero(Mtr.any(1))
        s_ho = np.flatnonzero(Mho.any(1))

        def feats(V, samples):
            v = V[sg[samples]]  # (B, n, K)
            anc = v[np.arange(len(samples)), sa[samples]]  # (B, K)
            lam = D["lamk"][sg[samples]]
            flag = np.zeros((len(samples), N, 1))
            flag[np.arange(len(samples)), sa[samples], 0] = 1
            return np.concatenate([v, np.repeat(anc[:, None], N, 1), np.repeat(lam[:, None], N, 1), flag], 2)

        V0 = D["V"]
        net = GCN()
        torch.manual_seed(self.rnd)
        rng = np.random.default_rng(self.rnd)
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
        lossf = torch.nn.BCEWithLogitsLoss()
        Ft_ho = torch.tensor(feats(V0, s_ho), dtype=torch.float32)
        best, best_state, bad, ep = np.inf, None, 0, 0
        for ep in range(self.args.max_epochs):
            Vaug = np.einsum("gnk,gkl->gnl", V0, orth_mats(D["space"], rng, "sign"))
            net.train()
            for b in np.array_split(rng.permutation(s_tr), max(1, len(s_tr) // GCN_BATCH)):
                F = torch.tensor(feats(Vaug, b), dtype=torch.float32)
                out = net(F, Ah[sg[b]])
                m = torch.tensor(Mtr[b])
                opt.zero_grad()
                lossf(out[m], torch.tensor(Y[b])[m]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                m = torch.tensor(Mho[s_ho])
                lho = float(lossf(net(Ft_ho, Ah[sg[s_ho]])[m], torch.tensor(Y[s_ho])[m]))
            if lho < best - 1e-5:
                best, best_state, bad = lho, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        net.load_state_dict(best_state)
        net.eval()

        def predict(V):
            out = np.zeros((S, N))
            with torch.no_grad():
                for b in np.array_split(np.arange(S), max(1, S // 256)):
                    out[b] = net(torch.tensor(feats(V, b), dtype=torch.float32), Ah[sg[b]]).numpy()
            return out[rs, self.ri]

        logit = predict(V0)
        pred = (logit > 0).astype(int)
        r = {"val": self.acc(pred, self.y, self.m_va), "test": self.acc(pred, self.y, self.m_te),
             "epochs": ep + 1, "holdout_loss": best}
        va = self.m_va
        for kind in ("rot", "sign"):
            Vt = np.einsum("gnk,gkl->gnl", V0, orth_mats(D["space"], np.random.default_rng(1), kind))
            r[f"unchanged_{kind}"] = float(((predict(Vt) > 0) == (logit > 0))[va].mean())
        # gradients with respect to the whole graph input, for the attribution rows
        nf = 3 * K + 1
        blocks = [np.arange(N)[:, None] * nf + np.arange(K)[None, :],
                  np.arange(N)[:, None] * nf + K + np.arange(K)[None, :]]
        ff, rr, gxi, igs = [], [], np.zeros(nf), np.zeros(nf)
        for row in self.attr_rows:
            s, i = rs[row], self.ri[row]
            F0 = feats(V0, np.array([s]))[0]
            Ft = torch.tensor(F0, dtype=torch.float32, requires_grad=True)
            net(Ft[None], Ah[sg[s]][None])[0, i].backward()
            g = Ft.grad.numpy().astype(np.float64)
            gxi += np.abs(g * F0).sum(0)
            tot = np.zeros_like(F0)
            for st in range(1, IG_STEPS + 1):
                Fs = torch.tensor(F0 * (st - 0.5) / IG_STEPS, dtype=torch.float32, requires_grad=True)
                net(Fs[None], Ah[sg[s]][None])[0, i].backward()
                tot += Fs.grad.numpy()
            igs += np.abs(F0 * tot / IG_STEPS).sum(0)
            sr = D["space"][sg[s]]
            # blocks for tangents: for slot j, the flat indices of (node coord j, anchor coord j) at every node
            Q = tangents_graph(F0.ravel(), sr, blocks)
            if Q.shape[1]:
                ff.append(fibre_fraction(g.ravel(), Q))
                rr.append(Q.shape[1] / F0.size)
        n = len(self.attr_rows)
        r["grad_x_input"], r["ig"] = (gxi / n).tolist(), (igs / n).tolist()
        r["fibre"] = {"median": float(np.nanmedian(ff)) if ff else None,
                      "r_median": float(np.median(rr)) if rr else None, "n": len(ff)}
        return r

    def run(self):
        t0 = time.time()
        self.trees()
        self.res["timing"]["trees"] = round(time.time() - t0, 1)
        if not self.args.no_nets:
            t1 = time.time()
            self.nets()
            self.res["timing"]["nets"] = round(time.time() - t1, 1)
        self.res["timing"]["total"] = round(time.time() - t0, 1)
        self.args.out.mkdir(parents=True, exist_ok=True)
        (self.args.out / f"{self.group}_r{self.rnd}.json").write_text(json.dumps(self.res, indent=1))


def tangents_graph(xflat, space_row, blocks):
    """As tangents(), with each block an (N, K) array of flat indices: generators act at every node."""
    T = []
    for e in np.unique(space_row[space_row >= 0]):
        s = np.flatnonzero(space_row == e)
        for p in range(len(s)):
            for q in range(p + 1, len(s)):
                t = np.zeros_like(xflat)
                for blk in blocks:
                    t[blk[:, s[p]]] = -xflat[blk[:, s[q]]]
                    t[blk[:, s[q]]] = xflat[blk[:, s[p]]]
                T.append(t)
    if not T:
        return np.zeros((len(xflat), 0))
    U, sv, _ = np.linalg.svd(np.array(T).T, full_matrices=False)
    return U[:, sv > 1e-10 * max(1.0, sv.max())]


# ============================================================================ summary and scores

def cos(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def part_summary(args):
    R = {}
    for f in sorted(args.out.glob("G*_r*.json")):
        r = json.loads(f.read_text())
        R.setdefault(r["group"], []).append(r)

    def m(group, fn):
        vals = [fn(r) for r in R[group]]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    def T(group, key, field="val"):
        return m(group, lambda r: r["trees"][key][field])

    S, P = {}, {}
    # accuracies (reported)
    S["accuracy"] = {g: {k: {"val": T(g, k), "test": T(g, k, "test")} for k in R[g][0]["trees"]} for g in R}
    S["nets"] = {g: {k: {f: m(g, lambda r, k=k, f=f: r["nets"][k].get(f))
                         for f in ("val", "test", "unchanged_rot", "unchanged_sign", "epochs")}
                     for k in R[g][0].get("nets", {})} for g in R}
    for g in R:
        for k in R[g][0].get("nets", {}):
            S["nets"][g][k]["fibre_median"] = m(g, lambda r, k=k: (r["nets"][k].get("fibre") or {}).get("median"))
            S["nets"][g][k]["fibre_r_median"] = m(g, lambda r, k=k: (r["nets"][k].get("fibre") or {}).get("r_median"))
    # L1
    for g in ("G1", "G2"):
        if g not in R:
            continue
        fa, ta = T(g, "main/anchor/forest"), T(g, "main/anchor/tree")
        ts, tm = T(g, "main/solver/tree"), T(g, "main/map/tree")
        P[f"L1a_{g}"] = {"forest_anchor": fa, "pass": fa >= 0.90}
        P[f"L1b_{g}"] = {"tree_anchor": ta, "tree_solver": ts, "tree_map": tm,
                         "pass": ta >= ts + 0.05 and ta >= tm + 0.05}
    # L2
    for g in ("G1", "G2p"):
        if g not in R:
            continue
        d = T(g, "control/random_sign/forest") - T(g, "control/solver/forest")
        cs = {kind: m(g, lambda r, kind=kind: cos(r["trees"][f"control/random_sign/{kind}"]["impurity"],
                                                  r["trees"][f"control/solver/{kind}"]["impurity"])) for kind in ("tree", "forest")}
        P[f"L2_{g}"] = {"forest_diff": d, "cos": cs, "pass": abs(d) <= 0.02 and min(cs.values()) >= 0.95}
    # L3
    if "G1" in R:
        d = T("G1", "main/random_sign/forest") - T("G1", "main/solver/forest")
        cs = {kind: m("G1", lambda r, kind=kind: cos(r["trees"][f"main/random_sign/{kind}"]["impurity"],
                                                     r["trees"][f"main/solver/{kind}"]["impurity"])) for kind in ("tree", "forest")}
        P["L3_G1"] = {"forest_diff": d, "cos": cs, "pass": abs(d) <= 0.03 and min(cs.values()) >= 0.90}
    if "G2" in R:
        g = "G2"
        fa, fr, fs = T(g, "main/anchor/forest"), T(g, "main/random_basis/forest"), T(g, "main/solver/forest")
        P["L4a_G2"] = {"forest_anchor": fa, "forest_random_basis": fr, "forest_solver": fs,
                       "pass": fr <= fa - 0.05 and abs(fs - fr) <= 0.03}
        ra = m(g, lambda r: (r["trees"]["main/anchor/forest"].get("treeshap") or {}).get("dim2_max_share_mean"))
        rb = m(g, lambda r: (r["trees"]["main/random_basis/forest"].get("treeshap") or {}).get("dim2_max_share_mean"))
        P["L4b_G2"] = {"anchor": ra, "random_basis": rb,
                       "pass": None if ra is None or rb is None else (ra >= 0.85 and rb <= 0.65)}
        sh = {"tree_impurity": m(g, lambda r: r["trees"]["main/anchor/tree"]["impurity_nonanchor_share"]),
              "forest_impurity": m(g, lambda r: r["trees"]["main/anchor/forest"]["impurity_nonanchor_share"]),
              "tree_treeshap": m(g, lambda r: (r["trees"]["main/anchor/tree"].get("treeshap") or {}).get("share_node_nonanchor_vectors")),
              "forest_treeshap": m(g, lambda r: (r["trees"]["main/anchor/forest"].get("treeshap") or {}).get("share_node_nonanchor_vectors"))}
        P["L5_G2"] = {**sh, "pass": all(v is not None and v <= 0.05 for v in sh.values())}
        N_ = S["nets"].get(g, {})
        if N_:
            def ok(k):
                return N_[k]["val"] >= NET_VALID
            a = {k: (N_[k]["unchanged_rot"], ok(k)) for k in ("mlp_sign", "gcn_sign", "signnet")}
            P["L6a_G2"] = {"unchanged_rot": a, "pass": None if not all(v[1] for v in a.values())
                           else all(v[0] <= 0.90 for v in a.values())}
            b = {"mlp_signbasis": N_["mlp_signbasis"]["unchanged_rot"], "mlp_invariant": N_["mlp_invariant"]["unchanged_rot"],
                 "signnet_sign": N_["signnet"]["unchanged_sign"]}
            valid_b = ok("mlp_signbasis") and ok("mlp_invariant") and ok("signnet")
            P["L6b_G2"] = {**b, "pass": None if not valid_b else (b["mlp_signbasis"] >= 0.95 and b["mlp_invariant"] >= 0.999
                                                                   and b["signnet_sign"] >= 0.999)}
            f7 = {k: (N_[k]["fibre_median"], N_[k]["fibre_r_median"]) for k in ("mlp_signbasis", "mlp_sign", "gcn_sign")}
            valid7 = all(ok(k) for k in f7)
            P["L7_G2"] = {"fibre_and_r": f7, "pass": None if not valid7 else (
                f7["mlp_signbasis"][0] <= 0.25 * f7["mlp_signbasis"][1]
                and f7["mlp_sign"][0] >= 0.5 * f7["mlp_sign"][1] and f7["gcn_sign"][0] >= 0.5 * f7["gcn_sign"][1])}
    if "G1" in R:
        ts, ti = T("G1", "main/solver/tree"), T("G1", "main/invariant/tree")
        P["L8_G1"] = {"tree_solver": ts, "tree_invariant": ti, "pass": ts <= 0.90 and ti >= ts + 0.05}
    fail = lambda k: P.get(k, {}).get("pass") is False  # noqa: E731
    P["H16_falsifier_fired"] = all(fail(k) for k in ("L1b_G1", "L4a_G2", "L6a_G2")) or \
        all(fail(k) for k in ("L1b_G2", "L4a_G2", "L6a_G2"))
    S["scores"] = P
    S["rounds"] = {g: len(v) for g, v in R.items()}
    (args.out / "summary.json").write_text(json.dumps(S, indent=1))
    for k, v in P.items():
        print(k, json.dumps(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part")
    ap.add_argument("--n-graphs", type=int, default=1000)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "e17")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "e17")
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--no-shap", action="store_true")
    ap.add_argument("--no-kshap", action="store_true")
    ap.add_argument("--no-nets", action="store_true")
    args = ap.parse_args()
    if args.part == "data":
        part_data(args)
    elif args.part.startswith("run:"):
        _, group, rnd = args.part.split(":")
        Run(args, group, int(rnd)).run()
    elif args.part == "summary":
        part_summary(args)
    else:
        raise SystemExit(f"unknown part {args.part}")


if __name__ == "__main__":
    main()
