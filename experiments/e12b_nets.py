"""E12b: neural nets on SSH-1 (predictions N1-N7, registered 2026-12-05 in
PREDICTIONS.md before this script was written).

Nets (PyTorch, CPU, one thread):
  mlp    in -> 128 -> 128 -> 1 (ReLU)
  tabs   transformer over the 50 cells: (psi_A(n), psi_B(n)) per token, linear embedding to
         d = 32, 2 pre-LN layers, 4 heads, FFN 64, final LayerNorm, mean pooling, linear
         readout; learned absolute positional embeddings
  trel   the same with a learned per-head circular bias b_h((j - i) mod L) on the attention
         logits instead of positions (translation-equivariant, invariant pooling)
X inputs are multiplied by sqrt(L) inside the nets (a fixed scale, so that amplitudes are
O(1)); all attributions are taken with respect to the raw input.

Training: AdamW (lr 1e-3, weight decay 1e-4), batch 512, binary cross-entropy on the logit;
X nets on every eigenvector of the training Hamiltonians (per-eigenvector labels, as for
the trees). P and H nets (one input per Hamiltonian, about 450 training inputs) make 100
passes per epoch, as many samples as an X epoch; otherwise an epoch would be one step. Early stopping on the loss of 10% of the training rays held out (patience 5,
at most 60 epochs; the best weights are restored). Split: E0's round-0 split (training 10%
of the pool, ray split, relgap test set; margin for disorder) for every seed, or a training
set of fraction f drawn with the same generator; seeds change initialization and batch
order only, so seeds see the same data (N7 compares seeds on the same eigenvectors).
Augmented MLP: every training eigenvector is rotated along its fibre by a fresh uniform
angle each epoch (alpha_A, alpha_B -> + u in the V_q coordinates of T8); eigenvectors at
k = 0, pi, and those outside a single V_q (the flat-band rays), get a random sign instead.

Analyses per run (X nets; explained sets drawn by (Hamiltonian, eigenvector) index, the
same in every gauge; eligible = k != 0, pi and t1 t2 != 0):
  accuracy   per eigenvector (all eigenvectors) and per Hamiltonian (vote, ties to W = 0),
             validation and near-boundary test
  rotation   accuracy on 48 000 eligible validation eigenvectors before and after a
             uniform fibre rotation (= a Haar O(2) element applied inside the pair), per q
  fibre      on 1000 explained eigenvectors: logit gradient g, fibre fraction
             (g.e_beta)^2 / ((g.e_beta)^2 + (g.e_Delta)^2) (T8), and the share of |g|^2
             normal to the torus (reported); median overall and per q
  ig         integrated gradients of the logit, 64 midpoint steps: from the zero baseline,
             and on-manifold along the base at fixed sigma from the nearest boundary point
             Delta_b = k/2 + j pi/2; mean |IG| per cell; completeness error (reported);
             arrays saved for the MLPs in parity 0 and random rotation (N7)
  attention  transformers: attention received per key cell, raw (mean over layers, heads
             and queries) and rollout (Abnar & Zuidema 2020: A' = (A_mean_heads + I) / 2,
             product over layers, mean over queries), on the explained eigenvectors
  probes     on 10 000 eligible random-rotation validation eigenvectors: k-nearest-neighbour
             regression (k = 10, 5-fold CV) of the fibre coordinate (cos sigma, sin sigma)
             from the input and from each hidden representation (MLP: after each hidden
             layer; transformer: mean-pooled after the embedding and after each layer, the
             last one after the final LayerNorm); mean R^2 over the two targets
H at delta = 2, training 50% (N5): logit gradients on validation Hamiltonians: sign
conditions, coefficient of variation over cells of the mean elasticity |t df/dt| per
hopping family, per-Hamiltonian Spearman(|t|, elasticity) over the 100 bonds.

Results: results/e12b/<run>.json (and arrays/<run>.npz for N7); summary.json scores N1-N7.

    uv run experiments/e12b_nets.py --list
    uv run experiments/e12b_nets.py --shard 1/10 --only run     # run every 10th run, offset 1
    uv run experiments/e12b_nets.py --runs mlp_X_parity0_f0.1_s0 --only run
    uv run experiments/e12b_nets.py --only summary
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
from dataclasses import asdict, dataclass, replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.model_selection import KFold, cross_val_score  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402
from torch import nn  # noqa: E402

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from sshgauge import dataset, ensembling, naming  # noqa: E402
from e9_projector import bonds, projector  # noqa: E402
from e12a_attribution import wave_numbers  # noqa: E402

PROTO = ensembling.PAPER["ssh1"]
L = 50
GAUGES = {"random_sign": dict(gauge="random_sign", seed=0), "parity0": dict(gauge="parity", param=0),
          "random_rotation": dict(gauge="random_rotation", seed=0)}
SEEDS = (0, 1, 2)
N_ROT, N_ATTR, N_PROBE, IG_STEPS = 48000, 1000, 10000, 64
BATCH, LR, WD, MAX_EPOCHS, PATIENCE, HOLDOUT = 512, 1e-3, 1e-4, 60, 5, 0.1
EPOCH_REPEAT = 100  # P, H: passes per epoch (an X epoch sees 100 eigenvectors per Hamiltonian)


@dataclass(frozen=True)
class Run:
    net: str            # mlp, tabs, trel
    inp: str            # X, P, H
    gauge: str = ""     # X: a key of GAUGES
    frac: float = 0.1   # training fraction of the pool
    seed: int = 0
    aug: bool = False   # fibre-rotation augmentation (X)
    delta: float = 0.0  # disorder strength (H)

    @property
    def name(self) -> str:
        g = f"_{self.gauge}" if self.gauge else ""
        a = "_aug" if self.aug else ""
        d = f"_dis{self.delta:g}" if self.delta else ""
        return f"{self.net}_{self.inp}{g}{d}{a}_f{self.frac:g}_s{self.seed}"


def all_runs() -> list[Run]:
    runs = []
    for net in ("tabs", "trel", "mlp"):  # transformers first: they take longest
        for g in GAUGES:
            runs += [Run(net, "X", g, seed=s) for s in SEEDS]
    runs += [Run("mlp", "X", "parity0", aug=True, seed=s) for s in SEEDS]
    for f in (0.02, 0.5):
        for g in ("parity0", "random_rotation"):
            runs += [Run("mlp", "X", g, frac=f, seed=s) for s in SEEDS]
    runs += [Run("mlp", "P", seed=s) for s in SEEDS]
    runs += [Run("mlp", "H", seed=s) for s in SEEDS]
    for f in (0.1, 0.5):
        runs += [Run("mlp", "H", frac=f, delta=2.0, seed=s) for s in SEEDS]
    return runs


# ----------------------------------------------------------------------------- geometry (T8)

N_IDX = np.arange(L)


def torus_coords(psi: np.ndarray, q: np.ndarray):
    """V_q coordinates: z_s = (2 / sqrt L) sum_n psi_s(n) e^{-ikn}; returns z_A, z_B, k."""
    k = 2 * np.pi * q / L
    e = np.exp(-1j * k[:, None] * N_IDX[None, :])
    za = 2 / np.sqrt(L) * (psi[:, 0::2] * e).sum(1)
    zb = 2 / np.sqrt(L) * (psi[:, 1::2] * e).sum(1)
    return za, zb, k


def standing(aa: np.ndarray, ab: np.ndarray, k: np.ndarray) -> np.ndarray:
    out = np.empty((len(k), 2 * L))
    out[:, 0::2] = np.cos(k[:, None] * N_IDX + aa[:, None]) / np.sqrt(L)
    out[:, 1::2] = np.cos(k[:, None] * N_IDX + ab[:, None]) / np.sqrt(L)
    return out


def tangents(aa: np.ndarray, ab: np.ndarray, k: np.ndarray):
    """Unit fibre and base directions e_beta, e_Delta at (alpha_A, alpha_B)."""
    sa = np.sin(k[:, None] * N_IDX + aa[:, None]) / np.sqrt(L)
    sb = np.sin(k[:, None] * N_IDX + ab[:, None]) / np.sqrt(L)
    eb, ed = np.empty((len(k), 2 * L)), np.empty((len(k), 2 * L))
    eb[:, 0::2], eb[:, 1::2] = -sa, -sb
    ed[:, 0::2], ed[:, 1::2] = -sa, sb
    return eb, ed


def wrap(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2 * np.pi) - np.pi


def boundary_offset(delta: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Delta - Delta_b for the nearest boundary line Delta_b = k/2 + j pi/2 (|offset| <= pi/4)."""
    return wrap(4 * (delta - k / 2)) / 4


# ----------------------------------------------------------------------------- nets

class MLP(nn.Module):
    def __init__(self, n_in: int, scale: float = 1.0):
        super().__init__()
        self.scale = scale
        self.l1, self.l2, self.out = nn.Linear(n_in, 128), nn.Linear(128, 128), nn.Linear(128, 1)

    def forward(self, x, hidden: bool = False):
        h1 = torch.relu(self.l1(x * self.scale))
        h2 = torch.relu(self.l2(h1))
        y = self.out(h2).squeeze(-1)
        return (y, [h1, h2]) if hidden else y


class Attention(nn.Module):
    def __init__(self, d: int, heads: int, rel: bool):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.bias = nn.Parameter(torch.zeros(heads, L)) if rel else None
        if rel:
            idx = (torch.arange(L)[None, :] - torch.arange(L)[:, None]) % L  # (j - i) mod L
            self.register_buffer("rel_idx", idx)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        logits = q @ k.transpose(-1, -2) / self.dh ** 0.5
        if self.bias is not None:
            logits = logits + self.bias[:, self.rel_idx]
        a = logits.softmax(-1)  # (b, heads, query, key)
        return self.o((a @ v).transpose(1, 2).reshape(b, n, d)), a


class Block(nn.Module):
    def __init__(self, d: int, heads: int, ffn: int, rel: bool):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = Attention(d, heads, rel)
        self.ff = nn.Sequential(nn.Linear(d, ffn), nn.ReLU(), nn.Linear(ffn, d))

    def forward(self, x):
        y, a = self.att(self.n1(x))
        x = x + y
        return x + self.ff(self.n2(x)), a


class CellTransformer(nn.Module):
    def __init__(self, rel: bool, d: int = 32, heads: int = 4, ffn: int = 64, layers: int = 2):
        super().__init__()
        self.scale = float(np.sqrt(L))
        self.emb = nn.Linear(2, d)
        self.pos = None if rel else nn.Parameter(0.02 * torch.randn(L, d))
        self.blocks = nn.ModuleList(Block(d, heads, ffn, rel) for _ in range(layers))
        self.norm, self.out = nn.LayerNorm(d), nn.Linear(d, 1)

    def forward(self, x, hidden: bool = False, attention: bool = False):
        h = self.emb(x.view(-1, L, 2) * self.scale)
        if self.pos is not None:
            h = h + self.pos
        reps, atts = [h.mean(1)], []
        for blk in self.blocks:
            h, a = blk(h)
            atts.append(a)
            reps.append(h.mean(1))
        h = self.norm(h)
        reps[-1] = h.mean(1)
        y = self.out(h.mean(1)).squeeze(-1)
        if attention:
            return y, atts
        return (y, reps) if hidden else y


def make_net(run: Run, n_in: int) -> nn.Module:
    if run.net == "mlp":
        return MLP(n_in, float(np.sqrt(L)) if run.inp == "X" else 1.0)
    return CellTransformer(rel=run.net == "trel")


def logits(net, x: np.ndarray, chunk: int = 4096) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        return np.concatenate([net(torch.as_tensor(x[s:s + chunk], dtype=torch.float32)).numpy()
                               for s in range(0, len(x), chunk)]) if len(x) else np.zeros(0)


def grads(net, x: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """Gradient of the logit with respect to the raw input."""
    net.eval()
    out = []
    for s in range(0, len(x), chunk):
        xt = torch.as_tensor(x[s:s + chunk], dtype=torch.float32).requires_grad_(True)
        net(xt).sum().backward()
        out.append(xt.grad.numpy().astype(np.float64))
    return np.concatenate(out)


# ----------------------------------------------------------------------------- data

def split(sets: dict, frac: float, n_ham: int):
    """E0's round-0 split for frac = 0.1 (same generator, same sizes for other fractions)."""
    pool = np.flatnonzero(sets["pool"])
    rng = np.random.default_rng([PROTO.seed, 0])
    train = np.zeros(n_ham, bool)
    train[ensembling.group_split(sets["groups"], pool, [int(round(frac * len(pool)))], rng)[0]] = True
    val = sets["pool"] & ~train
    tr = np.flatnonzero(train)
    hold = np.zeros(n_ham, bool)
    hold[ensembling.group_split(sets["groups"], tr, [max(1, int(round(HOLDOUT * len(tr))))],
                                np.random.default_rng([PROTO.seed, 20]))[0]] = True
    return train & ~hold, hold, val


class Augmenter:
    """Fresh fibre rotation of every training eigenvector (X, flattened rows)."""

    def __init__(self, x: np.ndarray, q: np.ndarray):
        self.x = x.astype(np.float64)
        self.q = q
        za, zb, self.k = torus_coords(self.x, q)
        self.aa, self.ab = np.angle(za), np.angle(zb)
        err = np.abs(standing(self.aa, self.ab, self.k) - self.x).max(1)
        self.on_torus = (q != 0) & (q != L // 2) & (err < 1e-6)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        out = self.x * rng.choice([-1.0, 1.0], len(self.x))[:, None]
        t = self.on_torus
        u = rng.uniform(0, 2 * np.pi, int(t.sum()))
        out[t] = standing(self.aa[t] + u, self.ab[t] + u, self.k[t])
        return out.astype(np.float32)


def train_net(run: Run, xtr: np.ndarray, ytr: np.ndarray, xho: np.ndarray, yho: np.ndarray,
              aug: Augmenter | None) -> tuple[nn.Module, dict]:
    torch.manual_seed(run.seed)
    net = make_net(run, xtr.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    lossf = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng([PROTO.seed, 40, run.seed])
    xh, yh = torch.as_tensor(xho), torch.as_tensor(yho, dtype=torch.float32)
    yt = torch.as_tensor(ytr, dtype=torch.float32)
    best, best_state, bad, hist = np.inf, None, 0, []
    for epoch in range(MAX_EPOCHS):
        net.train()
        xe = torch.as_tensor(aug.sample(rng) if aug is not None else xtr)
        # one input per Hamiltonian (P, H): an epoch is EPOCH_REPEAT passes, as many samples as an X epoch
        perm = np.concatenate([rng.permutation(len(xe)) for _ in range(1 if run.inp == "X" else EPOCH_REPEAT)])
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
            hl = sum(float(lossf(net(xh[s:s + 4096]), yh[s:s + 4096])) * len(yh[s:s + 4096])
                     for s in range(0, len(yh), 4096)) / len(yh)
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


# ----------------------------------------------------------------------------- analyses (X)

def eligible(d: dict, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = wave_numbers(x, L)
    t = np.asarray(d["params"])
    return (q != 0) & (q != L // 2) & ((t[:, 0] != 0) & (t[:, 1] != 0))[:, None], q


def accuracy_x(net, x: np.ndarray, labels: np.ndarray, masks: dict) -> dict:
    out = {}
    for sname, m in masks.items():
        lg = logits(net, x[m].reshape(-1, 2 * L)).reshape(-1, x.shape[1])
        pred = (lg > 0).astype(int)
        out[f"{sname}_eig"] = float((pred == labels[m][:, None]).mean())
        out[f"{sname}_ham"] = float((np.where(pred.mean(1) > 0.5, 1, 0) == labels[m]).mean())
    return out


def rotation_test(net, xs: np.ndarray, ys: np.ndarray, qs: np.ndarray, rng) -> dict:
    za, zb, k = torus_coords(xs.astype(np.float64), qs)
    u = rng.uniform(0, 2 * np.pi, len(xs))
    xr = standing(np.angle(za) + u, np.angle(zb) + u, k)
    ok0 = (logits(net, xs) > 0) == ys
    ok1 = (logits(net, xr) > 0) == ys
    per_q = {int(q): round(float(ok0[qs == q].mean() - ok1[qs == q].mean()), 4) for q in np.unique(qs)}
    return {"acc_before": float(ok0.mean()), "acc_after": float(ok1.mean()),
            "drop": float(ok0.mean() - ok1.mean()), "drop_per_q": per_q,
            "argmax_q": int(max(per_q, key=per_q.get))}


def fibre_analysis(net, xs: np.ndarray, qs: np.ndarray) -> dict:
    za, zb, k = torus_coords(xs.astype(np.float64), qs)
    eb, ed = tangents(np.angle(za), np.angle(zb), k)
    g = grads(net, xs)
    gf, gb = (g * eb).sum(1), (g * ed).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = gf ** 2 / (gf ** 2 + gb ** 2)
        normal = 1 - (gf ** 2 + gb ** 2) / (g ** 2).sum(1)
    return {"fibre_fraction_median": float(np.nanmedian(frac)),
            "fibre_fraction_mean": float(np.nanmean(frac)),
            "fibre_fraction_median_per_q": {int(q): round(float(np.nanmedian(frac[qs == q])), 4) for q in np.unique(qs)},
            "normal_share_median": float(np.nanmedian(normal))}


def integrated_gradients(net, xs: np.ndarray, qs: np.ndarray) -> dict:
    """Zero-baseline and on-manifold (base path at fixed sigma) IG; returns profiles and arrays."""
    n = len(xs)
    t = (np.arange(IG_STEPS) + 0.5) / IG_STEPS
    x64 = xs.astype(np.float64)
    # zero baseline: path t x, velocity x
    path = (t[:, None, None] * x64[None]).reshape(-1, 2 * L)
    g = grads(net, path).reshape(IG_STEPS, n, 2 * L).mean(0)
    ig0 = g * x64
    f1, f0 = logits(net, xs), logits(net, np.zeros((1, 2 * L), np.float32))[0]
    # on-manifold: alpha_A = (sigma + Delta) / 2, alpha_B = (sigma - Delta) / 2, Delta from Delta_b to Delta
    za, zb, k = torus_coords(x64, qs)
    aa, ab = np.angle(za), np.angle(zb)
    sig, dl = aa + ab, aa - ab
    off = boundary_offset(dl, k)
    ig1 = np.zeros_like(x64)
    for ti in t:
        dt = dl - off * (1 - ti)
        pa, pb = (sig + dt) / 2, (sig - dt) / 2
        p = standing(pa, pb, k)
        _, ed = tangents(pa, pb, k)
        vel = ed * (off / 2)[:, None]  # d psi / d t = (d Delta / d t) (d psi / d Delta) = off e_Delta / 2
        ig1 += grads(net, p.astype(np.float32)) * vel / IG_STEPS
    fb = logits(net, standing((sig + dl - off) / 2, (sig - dl + off) / 2, k).astype(np.float32))
    cell = lambda a: np.abs(a).reshape(n, L, 2).sum(-1).mean(0)  # noqa: E731
    return {"zero": {"cell_profile": (cell(ig0) / cell(ig0).sum()).tolist(),
                     "completeness_err_median": float(np.median(np.abs(ig0.sum(1) - (f1 - f0))))},
            "onmanifold": {"cell_profile": (cell(ig1) / cell(ig1).sum()).tolist(),
                           "completeness_err_median": float(np.median(np.abs(ig1.sum(1) - (f1 - fb)))),
                           "logit_span_median": float(np.median(np.abs(f1 - fb)))},
            "_arrays": {"ig_zero": ig0.astype(np.float32), "ig_onmanifold": ig1.astype(np.float32)}}


def attention_profiles(net, xs: np.ndarray, chunk: int = 500) -> dict:
    net.eval()
    raw, roll = np.zeros(L), np.zeros(L)
    with torch.no_grad():
        for s in range(0, len(xs), chunk):
            _, atts = net(torch.as_tensor(xs[s:s + chunk]), attention=True)
            a = torch.stack(atts)  # (layers, b, heads, query, key)
            raw += a.mean((0, 2, 3)).sum(0).numpy()
            r = torch.eye(L).expand(a.shape[1], L, L)
            for lay in a:
                m = (lay.mean(1) + torch.eye(L)) / 2
                r = m @ r
            roll += r.mean(1).sum(0).numpy()
    return {"raw_received": (raw / raw.sum()).tolist(), "rollout_received": (roll / roll.sum()).tolist()}


def probes(net, xs: np.ndarray, qs: np.ndarray) -> dict:
    za, zb, _ = torus_coords(xs.astype(np.float64), qs)
    sig = np.angle(za) + np.angle(zb)
    y = np.stack([np.cos(sig), np.sin(sig)], 1)
    net.eval()
    with torch.no_grad():
        reps = []
        for s in range(0, len(xs), 2000):
            _, h = net(torch.as_tensor(xs[s:s + 2000]), hidden=True)
            reps.append([r.numpy() for r in h])
    layers = [np.concatenate([r[i] for r in reps]) for i in range(len(reps[0]))]
    cv = KFold(5, shuffle=True, random_state=0)
    score = lambda z: float(cross_val_score(KNeighborsRegressor(10), z, y, cv=cv, scoring="r2").mean())  # noqa: E731
    return {"input_r2": score(xs), "layer_r2": [score(z) for z in layers]}


# ----------------------------------------------------------------------------- runs

def load_x(gauge: str):
    d = dataset.load(naming.path(**GAUGES[gauge]))
    sets = ensembling.split_sets(d, PROTO)
    x = ensembling.feature_array(d, "X")
    return d, sets, x


def run_x(run: Run, out: Path) -> dict:
    d, sets, x = load_x(run.gauge)
    labels = sets["labels"]
    n_ham, n_eig, nf = x.shape
    tr, ho, val = split(sets, run.frac, n_ham)
    xtr, ytr = x[tr].reshape(-1, nf), np.repeat(labels[tr], n_eig).astype(np.float32)
    xho, yho = x[ho].reshape(-1, nf), np.repeat(labels[ho], n_eig)
    elig, q = eligible(d, x)
    aug = Augmenter(xtr, q[tr].reshape(-1)) if run.aug else None
    t0 = time.time()
    net, info = train_net(run, xtr, ytr, xho, yho, aug)
    res = {"run": asdict(run), "name": run.name, "train": info, "seconds": {"train": round(time.time() - t0, 1)},
           "n_train_ham": int(tr.sum()), "n_holdout_ham": int(ho.sum())}
    t0 = time.time()
    res["accuracy"] = accuracy_x(net, x, labels, {"val": val, "test": sets["test"]})
    # gauge-independent samples of eligible validation eigenvectors (the split does not depend on the seed)
    vh, ve = np.nonzero(elig & val[:, None])
    rng = np.random.default_rng([PROTO.seed, 30])
    rot = rng.choice(len(vh), min(N_ROT, len(vh)), replace=False)
    ex = rng.choice(len(vh), N_ATTR, replace=False)
    pr = rng.choice(len(vh), N_PROBE, replace=False)
    res["rotation"] = rotation_test(net, x[vh[rot], ve[rot]], labels[vh[rot]], q[vh[rot], ve[rot]],
                                    np.random.default_rng([PROTO.seed, 31]))
    xe, qe = x[vh[ex], ve[ex]], q[vh[ex], ve[ex]]
    res["fibre"] = fibre_analysis(net, xe, qe)
    ig = integrated_gradients(net, xe, qe)
    arrays = ig.pop("_arrays")
    res["ig"] = ig
    if run.net != "mlp":
        res["attention"] = attention_profiles(net, xe)
    res["seconds"]["analyses"] = round(time.time() - t0, 1)
    del x
    _, _, xr = load_x("random_rotation")
    res["probes"] = probes(net, xr[vh[pr], ve[pr]], q[vh[pr], ve[pr]])
    if run.net == "mlp" and not run.aug and run.frac == 0.1 and run.gauge in ("parity0", "random_rotation"):
        (out / "arrays").mkdir(exist_ok=True)
        np.savez_compressed(out / "arrays" / f"{run.name}.npz", ham=vh[ex], eig=ve[ex], **arrays)
    return res


def run_ham(run: Run) -> dict:
    if run.delta:
        d = dataset.load(naming.path(disorder=run.delta, disorder_pattern="fresh", gauge="random_sign", seed=0))
        sets = ensembling.split_sets(d, replace(PROTO, test_rule="margin"))
    else:
        d = dataset.load(naming.path())
        sets = ensembling.split_sets(d, PROTO)
    labels = sets["labels"]
    x = (projector(d).reshape(len(labels), L * L) if run.inp == "P" else bonds(d)).astype(np.float32)
    tr, ho, val = split(sets, run.frac, len(labels))
    t0 = time.time()
    net, info = train_net(run, x[tr], labels[tr].astype(np.float32), x[ho], labels[ho], None)
    res = {"run": asdict(run), "name": run.name, "train": info, "seconds": {"train": round(time.time() - t0, 1)},
           "n_train_ham": int(tr.sum()), "n_holdout_ham": int(ho.sum())}
    res["accuracy"] = {f"{s}_ham": float(((logits(net, x[m]) > 0) == labels[m]).mean())
                       for s, m in (("val", val), ("test", sets["test"]))}
    if run.inp == "H" and run.delta:
        xv = x[val].astype(np.float64)
        g = grads(net, x[val])
        t1, t2, g1, g2 = xv[:, 0::2], xv[:, 1::2], g[:, 0::2], g[:, 1::2]
        el = np.abs(xv * g)
        mean_el = el.mean(0).reshape(L, 2)
        rho = [spearmanr(np.abs(a), b)[0] for a, b in zip(xv, el)]
        res["readable_rule"] = {
            "sign_t2_fraction": float((np.sign(t2) * g2 > 0).mean()),
            "sign_t1_fraction": float((np.sign(t1) * g1 < 0).mean()),
            "cv_elasticity_t1": float(mean_el[:, 0].std() / mean_el[:, 0].mean()),
            "cv_elasticity_t2": float(mean_el[:, 1].std() / mean_el[:, 1].mean()),
            "spearman_abs_median": float(np.nanmedian(np.abs(rho))),
            "mean_elasticity_t1": mean_el[:, 0].round(5).tolist(),
            "mean_elasticity_t2": mean_el[:, 1].round(5).tolist()}
    return res


# ----------------------------------------------------------------------------- scoring

def cos(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def summarize(out: Path) -> dict:
    R = {p.stem: json.loads(p.read_text()) for p in sorted(out.glob("*.json")) if p.stem != "summary"}

    def get(net, inp, gauge="", frac=0.1, aug=False, delta=0.0):
        rs = [R[Run(net, inp, gauge, frac, s, aug, delta).name] for s in SEEDS
              if Run(net, inp, gauge, frac, s, aug, delta).name in R]
        return rs

    def mean(rs, f):
        v = [f(r) for r in rs]
        return float(np.mean(v)) if v else float("nan")

    s: dict = {"runs_found": len(R)}
    # N1 accuracy
    n1, ok = {}, True
    for net in ("mlp", "tabs", "trel"):
        for g in GAUGES:
            rs = get(net, "X", g)
            if rs:
                e, h = mean(rs, lambda r: r["accuracy"]["val_eig"]), mean(rs, lambda r: r["accuracy"]["val_ham"])
                n1[f"{net}/{g}"] = {"val_eig": e, "val_ham": h,
                                    "test_eig": mean(rs, lambda r: r["accuracy"]["test_eig"]),
                                    "test_ham": mean(rs, lambda r: r["accuracy"]["test_ham"])}
                ok &= e >= 0.93 and h >= 0.99
    for inp in ("P", "H"):
        rs = get("mlp", inp)
        if rs:
            h = mean(rs, lambda r: r["accuracy"]["val_ham"])
            n1[f"mlp/{inp}"] = {"val_ham": h, "test_ham": mean(rs, lambda r: r["accuracy"]["test_ham"])}
            ok &= h >= 0.99
    s["N1"] = {"values": n1, "holds": bool(ok)}

    # N2 gauge transfer (trained on parity 0)
    n2 = {}
    for key, rs in (("trel", get("trel", "X", "parity0")), ("mlp_aug", get("mlp", "X", "parity0", aug=True)),
                    ("mlp", get("mlp", "X", "parity0")), ("tabs", get("tabs", "X", "parity0"))):
        if rs:
            n2[key] = {"drop": mean(rs, lambda r: r["rotation"]["drop"]),
                       "argmax_q_per_seed": [r["rotation"]["argmax_q"] for r in rs]}
    if len(n2) == 4:
        trel_q = [q for q in n2["trel"]["argmax_q_per_seed"]]
        n2_holds = (n2["trel"]["drop"] <= 0.03 and all(q in (5, 10, 15, 20) for q in trel_q)
                    and n2["mlp_aug"]["drop"] <= 0.02 and n2["mlp"]["drop"] >= 0.10 and n2["tabs"]["drop"] >= 0.10)
        s["N2"] = {"values": n2, "holds": bool(n2_holds),
                   "note": "largest per-q drop scored per seed (every seed at q in 5, 10, 15, 20)"}

    # N3 fibre fraction
    ff = lambda rs: mean(rs, lambda r: r["fibre"]["fibre_fraction_median"])  # noqa: E731
    n3 = {"mlp/random_rotation": ff(get("mlp", "X", "random_rotation")),
          "mlp_aug/parity0": ff(get("mlp", "X", "parity0", aug=True)),
          "trel/parity0": ff(get("trel", "X", "parity0"))}
    for net in ("mlp", "tabs"):
        for g in ("parity0", "random_sign"):
            n3[f"{net}/{g}"] = ff(get(net, "X", g))
    for net in ("tabs", "trel"):
        for g in GAUGES:
            n3.setdefault(f"{net}/{g}", ff(get(net, "X", g)))
    s["N3"] = {"values": n3, "holds": bool(
        all(n3[k] <= 0.05 for k in ("mlp/random_rotation", "mlp_aug/parity0", "trel/parity0"))
        and all(n3[f"{net}/{g}"] >= 0.2 for net in ("mlp", "tabs") for g in ("parity0", "random_sign"))
        and n3["mlp_aug/parity0"] > n3["trel/parity0"])}

    # N4 probes (fibre R^2)
    last = lambda rs: mean(rs, lambda r: r["probes"]["layer_r2"][-1])  # noqa: E731
    n4 = {"input": mean([r for r in R.values() if "probes" in r], lambda r: r["probes"]["input_r2"]),
          "mlp/random_rotation": last(get("mlp", "X", "random_rotation")),
          "mlp_aug/parity0": last(get("mlp", "X", "parity0", aug=True)),
          "trel/parity0": last(get("trel", "X", "parity0")),
          "mlp/parity0": last(get("mlp", "X", "parity0"))}
    n4["by_layer"] = {r["name"]: r["probes"]["layer_r2"] for r in R.values() if "probes" in r and r["run"]["seed"] == 0}
    s["N4"] = {"values": n4, "holds": bool(n4["input"] >= 0.9
                                           and all(n4[k] <= 0.3 for k in ("mlp/random_rotation", "mlp_aug/parity0", "trel/parity0"))
                                           and n4["mlp/parity0"] >= 0.5)}

    # N5 readable rule (MLP on H, delta = 2, 50%)
    rs = get("mlp", "H", frac=0.5, delta=2.0)
    if rs:
        rr = lambda k: mean(rs, lambda r: r["readable_rule"][k])  # noqa: E731
        n5 = {"val_ham": mean(rs, lambda r: r["accuracy"]["val_ham"]), "sign_t2": rr("sign_t2_fraction"),
              "sign_t1": rr("sign_t1_fraction"), "cv_t1": rr("cv_elasticity_t1"), "cv_t2": rr("cv_elasticity_t2"),
              "spearman_abs_median": rr("spearman_abs_median")}
        s["N5"] = {"values": n5, "holds": bool(n5["val_ham"] >= 0.95 and n5["sign_t2"] >= 0.9 and n5["sign_t1"] >= 0.9
                                               and n5["cv_t1"] <= 0.2 and n5["cv_t2"] <= 0.2
                                               and n5["spearman_abs_median"] <= 0.3)}
        s["N5_report_10pct"] = {"val_ham": mean(get("mlp", "H", frac=0.1, delta=2.0), lambda r: r["accuracy"]["val_ham"])}

    # N6 attention (raw received; rollout reported)
    n6 = {}
    for g in GAUGES:
        rs = get("tabs", "X", g)
        if rs:
            raw = np.mean([r["attention"]["raw_received"] for r in rs], 0)
            om = np.mean([r["ig"]["onmanifold"]["cell_profile"] for r in rs], 0)
            n6[g] = {"top5_cells": [int(c) for c in np.argsort(raw)[::-1][:5]], "max_share": float(raw.max()),
                     "spearman_raw_vs_onmanifold_ig": float(spearmanr(raw, om)[0]),
                     "rollout_top5_cells": [int(c) for c in np.argsort(np.mean([r["attention"]["rollout_received"] for r in rs], 0))[::-1][:5]]}
    if {"parity0", "random_rotation", "random_sign"} <= n6.keys():
        s["N6"] = {"values": n6,
                   "a_cells_0_and_25_in_top5": bool({0, 25} <= set(n6["parity0"]["top5_cells"])),
                   "b_holds": bool(n6["random_rotation"]["max_share"] <= 0.03),
                   "c_holds": bool(n6["parity0"]["spearman_raw_vs_onmanifold_ig"] <= 0.5),
                   "c_falsified": bool(n6["parity0"]["spearman_raw_vs_onmanifold_ig"] >= 0.5
                                       and n6["random_sign"]["spearman_raw_vs_onmanifold_ig"] >= 0.5)}

    # N7 seed agreement of signed attributions (MLP, random rotation and parity 0)
    n7, ok7 = {}, True
    for g in ("random_rotation", "parity0"):
        arr = {sd: np.load(out / "arrays" / f"{Run('mlp', 'X', g, seed=sd).name}.npz") for sd in SEEDS
               if (out / "arrays" / f"{Run('mlp', 'X', g, seed=sd).name}.npz").exists()}
        if len(arr) < 2:
            continue
        med = {}
        for m in ("ig_onmanifold", "ig_zero"):
            pairs = []
            for i, a in enumerate(sorted(arr)):
                for b in sorted(arr)[i + 1:]:
                    u, v = arr[a][m].astype(np.float64), arr[b][m].astype(np.float64)
                    c = (u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1)
                    pairs.append(float(np.median(c)))
            med[m] = float(np.mean(pairs))
        n7[g] = med
        ok7 &= med["ig_onmanifold"] >= 0.7 and med["ig_onmanifold"] - med["ig_zero"] >= 0.2
    s["N7"] = {"values": n7, "holds": bool(ok7) and len(n7) == 2,
               "note": "median over eigenvectors of the per-eigenvector cosine, averaged over seed pairs"}

    s["learning_curves"] = {f"mlp/{g}/f{f:g}": {"val_eig": mean(get("mlp", "X", g, f), lambda r: r["accuracy"]["val_eig"]),
                                                "val_ham": mean(get("mlp", "X", g, f), lambda r: r["accuracy"]["val_ham"])}
                            for g in ("parity0", "random_rotation") for f in (0.02, 0.1, 0.5)}
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", default=["*"], help="run names or glob patterns")
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th selected run, starting at i")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", choices=("run", "summary"))
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "e12b")
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS, help="smoke tests only")
    a = ap.parse_args()
    globals()["MAX_EPOCHS"] = a.max_epochs
    runs = [r for r in all_runs() if any(fnmatch.fnmatch(r.name, p) for p in a.runs)]
    i, n = map(int, a.shard.split("/"))
    runs = runs[i::n]
    if a.list:
        print("\n".join(r.name for r in runs), f"\n{len(runs)} runs")
        return
    a.results.mkdir(parents=True, exist_ok=True)
    if a.only != "summary":
        for r in runs:
            f = a.results / f"{r.name}.json"
            if f.exists():
                print(f"{r.name}: done", flush=True)
                continue
            t0 = time.time()
            res = run_x(r, a.results) if r.inp == "X" else run_ham(r)
            res["seconds"]["total"] = round(time.time() - t0, 1)
            f.write_text(json.dumps(res))
            print(f"{r.name}: {res['train']['epochs']} epochs, {res['seconds']}", flush=True)
    if a.only != "run":
        summarize(a.results)
        print(f"summary written to {a.results / 'summary.json'}")


if __name__ == "__main__":
    main()
