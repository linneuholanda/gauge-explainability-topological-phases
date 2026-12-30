"""E15: the momentum-space positive control (registered 2026-12-29, PREDICTIONS.md, Q1-Q6).

Learners on h~(k) = h(k)/|h(k)| at L = 50 points, (Re, Im) channels:
  CNN-Z   Zhang, Shen & Zhai's CNN (kernel-2 conv 2->40, ReLU; 1x1 40->1, ReLU; dense 50->2, ReLU; linear)
  CNN-P   pooled: kernel-2 conv 2->40, ReLU; 1x1 40->40, ReLU; 1x1 40->1 = g_n; output b + sum_n g_n
  forest  25 trees (entropy) and a single tree on the 100 features (D1; D2 reported)
Data: D1 (SSH-1 grid, ray split, relative-gap test) and D2 (general chiral, J = 2), built as in
experiments/e15_facts.py. Rules are identified by behaviour on the flip-pi and twist conflict sets;
attributions (gradient x input, integrated gradients from 0, permutation Shapley over positions;
impurity, permutation importance, TreeSHAP for trees) are compared with the TRIM neighbourhood and
with the ideal rules' Shapley profiles (same inputs, background and permutations).

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run experiments/e15_momentum.py --jobs 4
    ... --smoke --out <scratch dir>     (1 round, 3 epochs, few inputs: timings and files only)
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import shap  # noqa: E402
import torch  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402
from torch import nn  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from sshgauge import ensembling  # noqa: E402
from e15_facts import (L, K, d1, density, normalized, shapley_positions, trim_rule, twist,  # noqa: E402
                       winding_sum, wrap)

TRIM = [0, L // 2]
NBHD = [49, 0, 1, 24, 25, 26]
OUT = ROOT / "results" / "e15"


# --------------------------------------------------------------------------- nets

class CNNZ(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(2, 40, 2)
        self.c2 = nn.Conv1d(40, 1, 1)
        self.d = nn.Linear(L, 2)
        self.o = nn.Linear(2, 1)

    def forward(self, x):                                   # x (B, L, 2)
        z = x.transpose(1, 2)
        z = torch.cat([z, z[:, :, :1]], dim=2)              # circular: output n reads positions n, n+1
        z = torch.relu(self.c2(torch.relu(self.c1(z)))).squeeze(1)
        return self.o(torch.relu(self.d(z))).squeeze(1)


class CNNP(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(2, 40, 2)
        self.c2 = nn.Conv1d(40, 40, 1)
        self.c3 = nn.Conv1d(40, 1, 1, bias=False)
        self.b = nn.Parameter(torch.zeros(1))

    def local(self, x):                                     # g_n, (B, L)
        z = x.transpose(1, 2)
        z = torch.cat([z, z[:, :, :1]], dim=2)
        return self.c3(torch.relu(self.c2(torch.relu(self.c1(z))))).squeeze(1)

    def forward(self, x):
        return self.local(x).sum(1) + self.b


NETS = {"cnn_z": CNNZ, "cnn_p": CNNP}


def out(net, x: np.ndarray, chunk: int = 8192) -> np.ndarray:
    with torch.no_grad():
        return np.concatenate([net(torch.as_tensor(x[s:s + chunk], dtype=torch.float32)).numpy()
                               for s in range(0, len(x), chunk)]).astype(np.float64)


def predict(net, x):
    return np.rint(out(net, x)).astype(int)


def train(name: str, xtr, ytr, xho, yho, seed: int, epochs: int) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    net = NETS[name]()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    xt, yt = torch.as_tensor(xtr, dtype=torch.float32), torch.as_tensor(ytr, dtype=torch.float32)
    xh, yh = torch.as_tensor(xho, dtype=torch.float32), torch.as_tensor(yho, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    best, best_state, wait, ep = np.inf, None, 0, 0
    for ep in range(epochs):
        net.train()
        for idx in torch.randperm(len(xt), generator=g).split(128):
            opt.zero_grad()
            loss = ((net(xt[idx]) - yt[idx]) ** 2).mean()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            h = float(((net(xh) - yh) ** 2).mean())
        if h < best - 1e-7:
            best, wait = h, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= 30:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, {"epochs": ep + 1, "holdout_mse": best}


def grad_input(net, x: np.ndarray) -> np.ndarray:
    xt = torch.as_tensor(x, dtype=torch.float32).requires_grad_(True)
    net(xt).sum().backward()
    return (xt.grad.numpy() * x).astype(np.float64)


def integrated_gradients(net, x: np.ndarray, steps: int = 64) -> np.ndarray:
    tot = np.zeros_like(x, dtype=np.float64)
    for a in (np.arange(steps) + 0.5) / steps:
        xt = torch.as_tensor(a * x, dtype=torch.float32).requires_grad_(True)
        net(xt).sum().backward()
        tot += xt.grad.numpy()
    return tot / steps * x


def cancellation(net: CNNP, x: np.ndarray) -> np.ndarray:
    """c_n = |d_n(g_{n-1} + g_n)| / (|d_n g_{n-1}| + |d_n g_n|), gradients in the 2-D input at n."""
    xt = torch.as_tensor(x, dtype=torch.float32).requires_grad_(True)
    g = net.local(xt)
    own = np.zeros((len(x), L, 2))      # d g_n / d h_n
    nxt = np.zeros((len(x), L, 2))      # d g_n / d h_{n+1}
    for m in range(L):
        gr, = torch.autograd.grad(g[:, m].sum(), xt, retain_graph=True)
        gr = gr.numpy()
        own[:, m] = gr[:, m]
        nxt[:, m] = gr[:, (m + 1) % L]
    a = np.roll(nxt, 1, axis=1)          # d g_{n-1} / d h_n
    b = own
    num = np.linalg.norm(a + b, axis=-1)
    den = np.linalg.norm(a, axis=-1) + np.linalg.norm(b, axis=-1)
    return num[den > 0] / den[den > 0]


def local_fit(net: CNNP, x: np.ndarray) -> dict:
    with torch.no_grad():
        g = net.local(torch.as_tensor(x, dtype=torch.float32)).numpy().astype(np.float64).ravel()
    th = np.arctan2(x[..., 1], x[..., 0])
    dth = wrap(np.roll(th, -1, axis=1) - th).ravel()
    thn, thp = th.ravel(), np.roll(th, -1, axis=1).ravel()
    four = [f(m * thp) - f(m * thn) for m in range(1, 5) for f in (np.cos, np.sin)]
    res = {}
    for name, cols in (("coboundary", [dth, *four]), ("plain", [dth])):
        A = np.column_stack([*cols, np.ones_like(dth)])
        coef, *_ = np.linalg.lstsq(A, g, rcond=None)
        r2 = 1 - np.sum((g - A @ coef) ** 2) / np.sum((g - g.mean()) ** 2)
        res[name] = {"r2": float(r2), "a": float(coef[0])}
        if name == "coboundary":
            res[name]["F_coef_norm"] = float(np.linalg.norm(coef[1:-1]))
    return res


# --------------------------------------------------------------------------- profiles

def pos_abs(phi: np.ndarray) -> np.ndarray:
    """(n, L, 2) or (n, L) -> per-input |.| per position (n, L)."""
    a = np.abs(phi)
    return a.sum(-1) if a.ndim == 3 else a


def shares(prof: np.ndarray) -> dict:
    """prof: (n, L) per-input magnitudes, or (L,) global; mean share over inputs."""
    p = prof if prof.ndim == 2 else prof[None]
    s = p / np.maximum(p.sum(1, keepdims=True), 1e-300)
    return {"trim": float(s[:, TRIM].sum(1).mean()), "nbhd": float(s[:, NBHD].sum(1).mean()),
            "profile": s.mean(0).round(5).tolist()}


def cosines(a: np.ndarray, b: np.ndarray) -> dict:
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    ok = (na > 0) & (nb > 0)
    c = np.sum(a[ok] * b[ok], 1) / (na[ok] * nb[ok])
    return {"median": float(np.median(c)) if ok.any() else float("nan"), "n": int(ok.sum())}


def f_T(z):
    return (z[:, 0, 0] * z[:, L // 2, 0] < 0).astype(float)


def f_W(z):
    return winding_sum(z)


def shap_profile(f, x, bg, seed, n_perm):
    return np.abs(shapley_positions(f, x, bg, n_perm, np.random.default_rng(seed)))


def net_attr(net, x, bg, seed, n_perm, ideals: dict) -> dict:
    gi = pos_abs(grad_input(net, x))
    ig = pos_abs(integrated_gradients(net, x))
    sh = shap_profile(lambda z: out(net, z), x, bg, seed, n_perm)
    res = {"grad_input": shares(gi), "ig_zero": shares(ig), "shap": shares(sh)}
    for iname, ip in ideals.items():
        for mname, prof in (("grad_input", gi), ("ig_zero", ig), ("shap", sh)):
            res[mname][f"cos_ideal_{iname}"] = cosines(prof, ip)
    return res


def tree_attr(clf, xtr, xva, yva, seed, n_eval) -> dict:
    flat = lambda z: z.reshape(len(z), -1)  # noqa: E731
    per_pos = lambda v: np.abs(v).reshape(-1, L, 2).sum(-1)  # noqa: E731
    imp = per_pos(clf.feature_importances_[None])[0]
    pi = permutation_importance(clf, flat(xva), yva, n_repeats=5, random_state=seed, n_jobs=1)
    perm = np.maximum(pi.importances_mean, 0).reshape(L, 2).sum(-1)
    xe = flat(xva[:n_eval])
    rng = np.random.default_rng(seed)
    bg = flat(xtr[rng.choice(len(xtr), min(100, len(xtr)), replace=False)])
    ci = list(clf.classes_).index(1) if 1 in clf.classes_ else 0
    sp = shap.TreeExplainer(clf, feature_perturbation="tree_path_dependent").shap_values(xe, check_additivity=False)
    si = shap.TreeExplainer(clf, data=bg, feature_perturbation="interventional").shap_values(xe, check_additivity=False)
    pick = lambda v: v[..., ci] if np.ndim(v) == 3 else (v[ci] if isinstance(v, list) else v)  # noqa: E731
    return {"impurity": shares(imp), "permutation": shares(perm),
            "treeshap_path": shares(per_pos(pick(sp))), "treeshap_interventional": shares(per_pos(pick(si)))}


# --------------------------------------------------------------------------- data and splits

def load_d2():
    z = np.load(OUT / "facts_data.npz")
    J = 2
    h2 = z["d2_c"] @ np.exp(1j * np.outer(np.arange(-J, J + 1), K))
    h3 = z["d3_c"] @ np.exp(1j * np.outer(np.arange(-3, 4), K))
    return normalized(h2), z["d2_w"].astype(int), z["d2_relgap"], normalized(h3), z["d3_w"].astype(int)


def split_d1(sets, seed):
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(sets["pool"])
    groups = sets["groups"]
    tr, va = ensembling.group_split(groups, pool, [len(pool) // 2, len(pool) - len(pool) // 2], rng)
    trc, ho = ensembling.group_split(groups, tr, [len(tr) - len(tr) // 10, len(tr) // 10], rng)
    return trc, ho, va, np.flatnonzero(sets["test"])


def split_d2(relgap, seed):
    n = len(relgap)
    order = np.argsort(relgap, kind="stable")
    test = np.sort(order[: int(round(0.15 * n))])
    rest = np.random.default_rng(seed).permutation(order[int(round(0.15 * n)):])
    tr, va = rest[:20000], np.sort(rest[20000:])
    return np.sort(tr[2000:]), np.sort(tr[:2000]), va, test


# --------------------------------------------------------------------------- one round

def behaviour_d1(pred, x, w):
    fl = x.copy(); fl[:, L // 2] *= -1
    tw = twist(x, 1 - 2 * w)
    p0, pf, pt = pred(x), pred(fl), pred(tw)
    return {"flip_agree_T": float(np.mean(pf == 1 - w)), "flip_keep": float(np.mean(pf == w)),
            "twist_keep": float(np.mean(pt == p0)), "twist_agree_new": float(np.mean(pt == 1 - w))}


def behaviour_d2(pred, x, w):
    s = np.where(w > 0, -1, 1)
    tw = twist(x, s)
    ok = np.rint(winding_sum(tw)).astype(int) == w + s
    pt = pred(tw[ok])
    return {"twist_agree_new": float(np.mean(pt == (w + s)[ok])),
            "twist_keep": float(np.mean(pt == pred(x[ok]))), "n": int(ok.sum())}


def run_round(args) -> dict:
    seed, cfg = args
    torch.set_num_threads(1)
    t0 = time.time()
    n_eval, n_perm, epochs = cfg["n_eval"], cfg["n_perm"], cfg["epochs"]
    res = {"seed": seed}
    rng = np.random.default_rng(100 + seed)

    # ---- D1
    _, sets, x1 = d1()
    y1 = sets["labels"]
    tr, ho, va, te = split_d1(sets, seed)
    res["D1_sizes"] = {"train": len(tr), "holdout": len(ho), "val": len(va), "test": len(te)}
    ev_v = rng.choice(va, min(n_eval, len(va)), replace=False)
    ev_t = rng.choice(te, min(n_eval, len(te)), replace=False)
    bg1 = x1[rng.choice(tr, min(200, len(tr)), replace=False)]
    ideal1 = {}
    for sname, ev in (("val", ev_v), ("test", ev_t)):
        ideal1[sname] = {"T": shap_profile(f_T, x1[ev], bg1, seed, n_perm),
                         "W": shap_profile(f_W, x1[ev], bg1, seed, n_perm)}
    for name in NETS:
        net, info = train(name, x1[tr], y1[tr], x1[ho], y1[ho], seed, epochs)
        pred = lambda z, net=net: predict(net, z)  # noqa: E731
        r = {"train": info, "acc_val": float(np.mean(pred(x1[va]) == y1[va])),
             "acc_test": float(np.mean(pred(x1[te]) == y1[te])),
             "behaviour": behaviour_d1(pred, x1[va], y1[va])}
        r["attr_val"] = net_attr(net, x1[ev_v], bg1, seed, n_perm, ideal1["val"])
        r["attr_test"] = net_attr(net, x1[ev_t], bg1, seed, n_perm, ideal1["test"])
        res[f"D1_{name}"] = r
    flat = lambda z: z.reshape(len(z), -1)  # noqa: E731
    for name, clf in (("forest", RandomForestClassifier(n_estimators=25, criterion="entropy", random_state=seed, n_jobs=1)),
                      ("tree", DecisionTreeClassifier(criterion="entropy", random_state=seed))):
        clf.fit(flat(x1[np.concatenate([tr, ho])]), y1[np.concatenate([tr, ho])])
        pred = lambda z, clf=clf: clf.predict(flat(z))  # noqa: E731
        res[f"D1_{name}"] = {"acc_val": float(np.mean(pred(x1[va]) == y1[va])),
                             "acc_test": float(np.mean(pred(x1[te]) == y1[te])),
                             "behaviour": behaviour_d1(pred, x1[va], y1[va]),
                             "attr": tree_attr(clf, x1[tr], x1[va], y1[va], seed, n_eval)}

    # ---- D2
    x2, w2, g2, x3, w3 = load_d2()
    tr, ho, va, te = split_d2(g2, seed)
    res["D2_sizes"] = {"train": len(tr), "holdout": len(ho), "val": len(va), "test": len(te), "extrap": len(w3)}
    ev = rng.choice(va, min(n_eval, len(va)), replace=False)
    bg2 = x2[rng.choice(tr, 200, replace=False)]
    ideal2 = {"W": shap_profile(f_W, x2[ev], bg2, seed, n_perm), "T": shap_profile(f_T, x2[ev], bg2, seed, n_perm)}
    for name in NETS:
        net, info = train(name, x2[tr], w2[tr], x2[ho], w2[ho], seed, epochs)
        pred = lambda z, net=net: predict(net, z)  # noqa: E731
        r = {"train": info, "acc_val": float(np.mean(pred(x2[va]) == w2[va])),
             "acc_test": float(np.mean(pred(x2[te]) == w2[te])),
             "acc_extrap_absW3": float(np.mean(pred(x3) == w3)),
             "behaviour": behaviour_d2(pred, x2[va], w2[va]),
             "attr_val": net_attr(net, x2[ev], bg2, seed, n_perm, ideal2)}
        if name == "cnn_p":
            r["local_fit"] = local_fit(net, x2[va[:2000]])
            c = cancellation(net, x2[ev])
            r["cancellation"] = {"median": float(np.median(c)), "q25_q75": [float(np.quantile(c, 0.25)),
                                                                            float(np.quantile(c, 0.75))]}
        res[f"D2_{name}"] = r
    clf = RandomForestClassifier(n_estimators=25, criterion="entropy", random_state=seed, n_jobs=1)
    clf.fit(flat(x2[np.concatenate([tr, ho])]), w2[np.concatenate([tr, ho])])
    res["D2_forest"] = {"acc_val": float(np.mean(clf.predict(flat(x2[va])) == w2[va])),
                        "acc_test": float(np.mean(clf.predict(flat(x2[te])) == w2[te])),
                        "impurity": shares(np.abs(clf.feature_importances_).reshape(L, 2).sum(-1))}
    res["seconds"] = time.time() - t0
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    cfg = {"n_eval": 300, "n_perm": 32, "epochs": 300}
    if a.smoke:
        cfg, a.rounds = {"n_eval": 20, "n_perm": 4, "epochs": 3}, 1
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(min(a.jobs, a.rounds)) as pool:
        for r in pool.imap_unordered(run_round, [(s, cfg) for s in range(a.rounds)]):
            (a.out / f"round{r['seed']}.json").write_text(json.dumps(r, indent=1))
            print(f"round {r['seed']} done in {r['seconds']:.0f} s", flush=True)
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
