"""E13b: MLPs on the QWZ Chern insulator and their fibre gradients (predictions B1-B3
registered 2026-12-20, amended with B2b, B3b, B4 and fixed implementation decisions on
2026-12-21 in PREDICTIONS.md, before this script was written).

Runs (3 seeds each; seeds change initialization and batch order only, all use the
round-0 split of the registered QWZ protocol):
  mlp_X_plane_wave0      400 -> 128 -> 128 -> 3 on X = (Re psi, Im psi) in plane_wave site 0
  mlp_X_random_rotation  the same on random_rotation (Haar U(d), seed 0)
  mlp_X_plane_wave0_aug  plane_wave inputs, a fresh Haar U(d) of each eigenvector's block
                         every epoch
  mlp_I                  4 -> 128 -> 128 -> 3 on I = (cos kx, cos ky, <sigma_z>, <O_x>)

Training: AdamW (lr 1e-3, weight decay 1e-4), batch 512, cross-entropy, early stopping on
10% of the training orbits held out (patience 5, at most 60 epochs, best weights
restored). X inputs are multiplied by L inside the net; gradients are taken with respect
to the raw input. All gapped training eigenvectors are used, merged points included.

Analyses (X nets):
  accuracy   per eigenvector, hard vote and soft vote (mean softmax), validation and
             test, with and without the merged points (E13a's rule)
  rotation   all eigenvectors of 500 validation Hamiltonians off the merged points, before
             and after gauges.transform(..., "random_rotation", seed=1) of the net's own
             inputs: accuracy drop (B2) and unchanged predictions (B2b)
  fibre      1000 validation eigenvectors off the merged points in blocks of d = 2, 4, the
             same (Hamiltonian, eigenvector) indices for every net, explained on the net's
             own training gauge. Target: the log-softmax of the predicted class. Fibre at
             psi: iψ and v_j, i v_j for the other members of its block (dimension 2d - 1).
             Base: the horizontal tangents b_mu = sum_{n not in block} |n><n| dH/dmu |psi>
             / (E - E_n), mu = m, t, made orthogonal to the fibre. B3: |g_F|^2 / |g|^2;
             B3b: |g_F|^2 / (|g_F|^2 + |g_B|^2).

Weights are saved to results/e13b/weights/. Each run writes results/e13b/<run>.json.

    uv run experiments/e13b_nets.py --runs 'mlp_I_*'
    uv run experiments/e13b_nets.py --runs 'mlp_X_plane_wave0_s*'
    uv run experiments/e13b_nets.py --summary
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import fnmatch  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict, dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from sshgauge import ensembling, gauges, models  # noqa: E402
from e13_chern import (CLASSES, L, N, PROTO, cached_inputs, load, merged, round_split,  # noqa: E402
                       scores, set_masks, x_features)

SEEDS = (0, 1, 2)
N_ROT_HAM, N_ATTR = 500, 1000
BATCH, LR, WD, MAX_EPOCHS, PATIENCE, HOLDOUT = 512, 1e-3, 1e-4, 60, 5, 0.1
TOL = 1e-8  # degeneracy tolerance, as gauges.py
CHUNK_HAM = 100  # Hamiltonians per evaluation chunk


@dataclass(frozen=True)
class Run:
    inp: str            # X or I
    gauge: str = ""     # X: plane_wave0 or random_rotation (the training inputs)
    aug: bool = False   # fresh Haar U(d) per epoch
    seed: int = 0

    @property
    def name(self) -> str:
        g = f"_{self.gauge}" if self.gauge else ""
        return f"mlp_{self.inp}{g}{'_aug' if self.aug else ''}_s{self.seed}"


def all_runs() -> list[Run]:
    runs = [Run("I", seed=s) for s in SEEDS]
    runs += [Run("X", "plane_wave0", seed=s) for s in SEEDS]
    runs += [Run("X", "random_rotation", seed=s) for s in SEEDS]
    runs += [Run("X", "plane_wave0", aug=True, seed=s) for s in SEEDS]
    return runs


# ----------------------------------------------------------------------------- geometry

def blocks_of(vals: np.ndarray) -> np.ndarray:
    """Block index of every eigenvalue (degenerate runs, tolerance TOL)."""
    out = np.empty(len(vals), int)
    for j, b in enumerate(gauges.degenerate_blocks(vals, TOL)):
        out[b] = j
    return out


def real_embed(z: np.ndarray) -> np.ndarray:
    """Complex vectors (..., N) -> real input directions (..., 2N), as x_features."""
    return np.concatenate([z.real, z.imag], -1)


def dH(L_: int = L) -> tuple[np.ndarray, np.ndarray]:
    """dH/dm and dH/dt (H is linear in m and t, so these are exact)."""
    h0 = models.qwz_hamiltonian(0.0, 0.0, L_)
    return models.qwz_hamiltonian(1.0, 0.0, L_) - h0, models.qwz_hamiltonian(0.0, 1.0, L_) - h0


def tangent_bases(vals: np.ndarray, vecs: np.ndarray, e: int, dhs) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal real bases (rows) of the fibre and of the base at eigenvector e.

    vals (N,), vecs (N, N) rows = eigenvectors of one Hamiltonian; dhs = (dH/dm, dH/dt).
    Fibre: i psi and v_j, i v_j for the other members v_j of e's block (2d - 1 directions).
    Base: horizontal tangents b_mu = sum_{n not in block} v_n <v_n| dH_mu |psi> / (E - E_n),
    projected orthogonal to the fibre; tangents that vanish (d-hat independent of mu) are dropped.
    """
    blk = blocks_of(vals)
    inb = blk == blk[e]
    psi = vecs[e]
    others = vecs[inb & (np.arange(len(vals)) != e)]
    fib = real_embed(np.concatenate([[1j * psi], others, 1j * others]))
    qf = np.linalg.qr(fib.T)[0].T
    out = ~inb
    base = []
    for a in dhs:
        coef = (vecs[out].conj() @ (a @ psi)) / (vals[e] - vals[out])
        base.append(real_embed(coef @ vecs[out]))
    base = np.array(base)
    base -= (base @ qf.T) @ qf
    _, sv, vt = np.linalg.svd(base, full_matrices=False)
    qb = vt[sv > 1e-8 * max(1.0, sv.max(initial=0.0))]  # drop vanishing tangents (d-hat fixed, e.g. at TRIM)
    return qf, qb


# ----------------------------------------------------------------------------- nets

class MLP(nn.Module):
    def __init__(self, n_in: int, scale: float = 1.0):
        super().__init__()
        self.scale = scale
        self.net = nn.Sequential(nn.Linear(n_in, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                                 nn.Linear(128, len(CLASSES)))

    def forward(self, x):
        return self.net(x * self.scale)


def make_net(run: Run) -> MLP:
    return MLP(2 * N, float(L)) if run.inp == "X" else MLP(4)


def softmax(net, x: np.ndarray, chunk: int = 8192) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        return np.concatenate([torch.softmax(net(torch.as_tensor(x[s:s + chunk], dtype=torch.float32)), 1).numpy()
                               for s in range(0, len(x), chunk)])


def logp_grads(net, x: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """Gradient of log p(predicted class) with respect to the raw input."""
    net.eval()
    out = []
    for s in range(0, len(x), chunk):
        xt = torch.as_tensor(x[s:s + chunk], dtype=torch.float32).requires_grad_(True)
        lp = torch.log_softmax(net(xt), 1)
        lp.gather(1, lp.argmax(1, keepdim=True)).sum().backward()
        out.append(xt.grad.numpy().astype(np.float64))
    return np.concatenate(out)


# ----------------------------------------------------------------------------- data

def split(sets: dict, n_ham: int):
    """Round-0 split (as E13a), with 10% of the training orbits held out for early stopping."""
    train, val, _ = round_split(sets, n_ham, 0)
    tr = np.flatnonzero(train)
    hold = np.zeros(n_ham, bool)
    hold[ensembling.group_split(sets["groups"], tr, [max(1, int(round(HOLDOUT * len(tr))))],
                                np.random.default_rng([PROTO.seed, 20]))[0]] = True
    return train & ~hold, hold, val


def class_index(labels: np.ndarray) -> np.ndarray:
    return np.searchsorted(CLASSES, labels)


class Inputs:
    """Per-eigenvector inputs of a run, Hamiltonian by Hamiltonian (X from a gauge dataset, I cached)."""

    def __init__(self, run: Run):
        self.run = run
        self.base = load("numpy")
        if run.inp == "I":
            self.inv = cached_inputs(self.base)[0].astype(np.float32)
        else:
            self.data = load(run.gauge)

    def rows(self, idx: np.ndarray) -> np.ndarray:
        """(len(idx), N, features)."""
        idx = np.asarray(idx)
        if self.run.inp == "I":
            return self.inv[idx]
        return x_features(np.asarray(self.data["eigenvectors"][idx]))


class Augmenter:
    """Fresh Haar U(d) of every training eigenvector's block, per epoch."""

    def __init__(self, data: dict, idx: np.ndarray):
        self.vals = np.asarray(data["eigenvalues"][idx])
        self.vecs = np.asarray(data["eigenvectors"][idx])

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        out = np.empty((len(self.vecs), N, 2 * N), np.float32)
        for j in range(len(self.vecs)):
            out[j] = x_features(gauges.gauge_one(self.vals[j], self.vecs[j], "random_rotation",
                                                 n_cells=L, rng=rng, tol=TOL))
        return out.reshape(-1, 2 * N)


def train_net(run: Run, xtr, ytr, xho, yho, aug: Augmenter | None) -> tuple[MLP, dict]:
    torch.manual_seed(run.seed)
    net = make_net(run)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    lossf = nn.CrossEntropyLoss()
    rng = np.random.default_rng([PROTO.seed, 40, run.seed])
    xh, yh = torch.as_tensor(xho), torch.as_tensor(yho)
    yt = torch.as_tensor(ytr)
    best, best_state, bad, hist = np.inf, None, 0, []
    for _ in range(MAX_EPOCHS):
        net.train()
        xe = torch.as_tensor(aug.sample(rng) if aug is not None else xtr)
        perm = rng.permutation(len(xe))
        tot = 0.0
        for s in range(0, len(perm), BATCH):
            i = torch.as_tensor(perm[s:s + BATCH])
            opt.zero_grad()
            loss = lossf(net(xe[i]), yt[i])
            loss.backward()
            opt.step()
            tot += loss.item() * len(i)
        net.eval()
        with torch.no_grad():
            hl = sum(float(lossf(net(xh[s:s + 8192]), yh[s:s + 8192])) * len(yh[s:s + 8192])
                     for s in range(0, len(yh), 8192)) / len(yh)
        hist.append([round(tot / len(perm), 5), round(hl, 5)])
        if hl < best - 1e-6:
            best, bad = hl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(best_state)
    return net, {"epochs": len(hist), "best_holdout_loss": round(best, 5), "history": hist}


# ----------------------------------------------------------------------------- analyses

def predict_all(net, inp: Inputs, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predicted classes (n, N) and summed softmax (n, 3) for the Hamiltonians idx."""
    pred = np.empty((len(idx), N), int)
    psum = np.empty((len(idx), len(CLASSES)))
    for s in range(0, len(idx), CHUNK_HAM):
        x = inp.rows(idx[s:s + CHUNK_HAM])
        p = softmax(net, x.reshape(-1, x.shape[-1])).reshape(len(x), N, -1)
        pred[s:s + CHUNK_HAM] = CLASSES[p.argmax(-1)]
        psum[s:s + CHUNK_HAM] = p.sum(1)
    return pred, psum


def accuracy(net, inp: Inputs, labels: np.ndarray, masks: dict) -> dict:
    idx = np.flatnonzero(np.logical_or.reduce(list(masks.values())))
    pred, psum = predict_all(net, inp, idx)
    full_pred = np.zeros((len(labels), N), int)
    full_sum = np.zeros((len(labels), len(CLASSES)))
    full_pred[idx], full_sum[idx] = pred, psum
    return scores(full_pred, labels, masks, full_sum)


def rotation_test(net, data: dict, hs: np.ndarray, labels: np.ndarray) -> dict:
    x0 = x_features(np.asarray(data["eigenvectors"][hs])).reshape(-1, 2 * N)
    x1 = x_features(gauges.transform(data, "random_rotation", seed=1, indices=hs)).reshape(-1, 2 * N)
    y = np.repeat(labels[hs], N)
    p0 = CLASSES[softmax(net, x0).argmax(1)]
    p1 = CLASSES[softmax(net, x1).argmax(1)]
    a0, a1 = float((p0 == y).mean()), float((p1 == y).mean())
    return {"acc_before": a0, "acc_after": a1, "drop": a0 - a1, "unchanged": float((p0 == p1).mean()),
            "n_eig": int(len(y))}


def fibre_analysis(net, data: dict, hs: np.ndarray, es: np.ndarray) -> dict:
    order = np.argsort(hs, kind="stable")
    x = np.empty((len(hs), 2 * N), np.float32)
    qfs, qbs, dims = [None] * len(hs), [None] * len(hs), np.empty(len(hs), int)
    dhs = dH()
    for h in np.unique(hs):
        vals = np.asarray(data["eigenvalues"][h])
        vecs = np.asarray(data["eigenvectors"][h])
        for j in order[hs[order] == h]:
            x[j] = x_features(vecs[es[j]])
            qfs[j], qbs[j] = tangent_bases(vals, vecs, es[j], dhs)
            dims[j] = (len(qfs[j]) + 1) // 2
    g = logp_grads(net, x)
    gf = np.array([np.sum((qf @ gi) ** 2) for qf, gi in zip(qfs, g)])
    gb = np.array([np.sum((qb @ gi) ** 2) for qb, gi in zip(qbs, g)])
    gg = (g ** 2).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        f_all, f_tan, normal = gf / gg, gf / (gf + gb), 1 - (gf + gb) / gg
    per_d = {int(d): {"b3_median": float(np.nanmedian(f_all[dims == d])),
                      "b3b_median": float(np.nanmedian(f_tan[dims == d])),
                      "baseline": (2 * int(d) - 1) / (2 * N), "n": int((dims == d).sum())}
             for d in np.unique(dims)}
    return {"b3_fibre_fraction_median": float(np.nanmedian(f_all)),
            "b3b_fibre_fraction_median": float(np.nanmedian(f_tan)),
            "normal_share_median": float(np.nanmedian(normal)),
            "baseline_median": float(np.median((2 * dims - 1) / (2 * N))),
            "per_block_size": per_d}


def explained_set(sets: dict, val: np.ndarray, dbl: np.ndarray, vals_all) -> tuple[np.ndarray, np.ndarray]:
    """1000 validation (h, e) off the merged points in blocks of d = 2 or 4 (fixed for every net)."""
    rng = np.random.default_rng([PROTO.seed, 30])
    cand_h = np.flatnonzero(val & ~dbl)
    hs, es = [], []
    for h in rng.permutation(cand_h):
        blk = blocks_of(np.asarray(vals_all[h]))
        size = np.bincount(blk)[blk]
        e = int(rng.integers(N))
        if size[e] in (2, 4):
            hs.append(h)
            es.append(e)
        if len(hs) == N_ATTR:
            break
    return np.array(hs), np.array(es)


# ----------------------------------------------------------------------------- runs

def run_one(run: Run, out: Path) -> dict:
    inp = Inputs(run)
    base = inp.base
    sets = ensembling.split_sets(base, PROTO)
    labels = sets["labels"]
    n_ham = len(labels)
    dbl = merged(base)
    tr, ho, val = split(sets, n_ham)
    t0 = time.time()
    itr, iho = np.flatnonzero(tr), np.flatnonzero(ho)
    xtr = inp.rows(itr).reshape(len(itr) * N, -1)
    xho = inp.rows(iho).reshape(len(iho) * N, -1)
    ytr, yho = np.repeat(class_index(labels[itr]), N), np.repeat(class_index(labels[iho]), N)
    aug = Augmenter(inp.data, itr) if run.aug else None
    net, info = train_net(run, xtr, ytr, xho, yho, aug)
    del xtr, xho, aug
    res = {"run": asdict(run), "name": run.name, "train": info, "seconds": {"train": round(time.time() - t0, 1)},
           "n_train_ham": int(tr.sum()), "n_holdout_ham": int(ho.sum())}
    (out / "weights").mkdir(exist_ok=True)
    torch.save(net.state_dict(), out / "weights" / f"{run.name}.pt")
    t0 = time.time()
    res["accuracy"] = accuracy(net, inp, labels, set_masks(val, sets["test"], dbl))
    res["seconds"]["accuracy"] = round(time.time() - t0, 1)
    if run.inp == "X":
        t0 = time.time()
        rng = np.random.default_rng([PROTO.seed, 31])
        hs = np.sort(rng.choice(np.flatnonzero(val & ~dbl), N_ROT_HAM, replace=False))
        res["rotation"] = rotation_test(net, inp.data, hs, labels)
        res["seconds"]["rotation"] = round(time.time() - t0, 1)
        t0 = time.time()
        eh, ee = explained_set(sets, val, dbl, base["eigenvalues"])
        res["fibre"] = fibre_analysis(net, inp.data, eh, ee)
        res["seconds"]["fibre"] = round(time.time() - t0, 1)
    return res


# ----------------------------------------------------------------------------- scoring

def summarize(out: Path) -> dict:
    R = {p.stem: json.loads(p.read_text()) for p in sorted(out.glob("mlp_*.json"))}
    ref = json.loads((ROOT / "results" / "e13" / "reference.json").read_text())
    ceil_val, ceil_test = ref["ceiling_val"][0]["val_off"], ref["ceiling_test"]["test_off"]

    def mean(prefix: str, *keys) -> float:
        vals = []
        for s in SEEDS:
            v = R[f"{prefix}_s{s}"]
            for k in keys:
                v = v[k]
            vals.append(v)
        return float(np.mean(vals))

    nets = {"plane": "mlp_X_plane_wave0", "rotation": "mlp_X_random_rotation", "aug": "mlp_X_plane_wave0_aug",
            "I": "mlp_I"}
    acc = {k: {m: mean(p, "accuracy", m) for m in R[f"{p}_s0"]["accuracy"]} for k, p in nets.items()}
    S: dict = {"ceilings": {"val_off": ceil_val, "test_off": ceil_test}, "accuracy": acc}
    b1 = {k: {"val_off_eig": a["val_off_eig"], "test_off_eig": a["test_off_eig"]} for k, a in acc.items()}
    S["B1"] = {"rows": b1, "holds": all(r["val_off_eig"] <= ceil_val["eig"] + 0.02
                                         and r["test_off_eig"] <= ceil_test["eig"] + 0.02 for r in b1.values())}
    x = ("plane", "rotation", "aug")
    rot = {k: {m: mean(nets[k], "rotation", m) for m in ("acc_before", "acc_after", "drop", "unchanged")} for k in x}
    S["B2"] = {"rows": rot, "holds": rot["plane"]["drop"] >= 0.15 and rot["aug"]["drop"] <= 0.02}
    S["B2b"] = {"holds": rot["aug"]["unchanged"] >= 0.95 and rot["rotation"]["unchanged"] >= 0.95
                and rot["plane"]["unchanged"] <= 0.80}
    fib = {k: {m: mean(nets[k], "fibre", m) for m in ("b3_fibre_fraction_median", "b3b_fibre_fraction_median",
                                                       "normal_share_median", "baseline_median")} for k in x}
    S["fibre"] = fib
    for name, key in (("B3", "b3_fibre_fraction_median"), ("B3b", "b3b_fibre_fraction_median")):
        S[name] = {"holds": fib["aug"][key] <= 0.1 and fib["rotation"][key] <= 0.1 and fib["plane"][key] >= 0.3}
    b4a = acc["I"]["val_off_eig"] >= 0.60
    b4b = {k: acc[k]["val_off_eig"] >= 0.58 for k in x}
    b4c = acc["I"]["val_off_soft"] - acc["I"]["val_off_hard"]
    S["B4"] = {"a_holds": b4a, "b_holds": b4b, "c_soft_minus_hard": b4c, "c_holds": b4c >= 0.05,
               "holds": b4a and all(b4b.values()) and b4c >= 0.05}
    S["per_seed"] = {k: {"val_off_eig": v["accuracy"]["val_off_eig"], "epochs": v["train"]["epochs"]}
                     for k, v in R.items()}
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    return S


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default="*", help="glob over run names (see --list)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS, help="smoke tests only")
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "e13b")
    a = ap.parse_args()
    globals()["MAX_EPOCHS"] = a.max_epochs
    a.results.mkdir(parents=True, exist_ok=True)
    if a.summary:
        summarize(a.results)
        print(f"summary written to {a.results / 'summary.json'}")
        return
    runs = [r for r in all_runs() if fnmatch.fnmatch(r.name, a.runs)]
    if a.list:
        print("\n".join(r.name for r in runs))
        return
    for r in runs:
        f = a.results / f"{r.name}.json"
        if f.exists():
            print(f"{r.name}: done, skipped", flush=True)
            continue
        t0 = time.time()
        res = run_one(r, a.results)
        res["seconds"]["total"] = round(time.time() - t0, 1)
        f.write_text(json.dumps(res, indent=1))
        print(f"{r.name}: {res['train']['epochs']} epochs, {res['seconds']}", flush=True)


if __name__ == "__main__":
    main()
