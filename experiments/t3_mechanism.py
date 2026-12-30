"""T3: where the entropy signature's peaks come from (SSH-1, periodic chains).

Any real eigenvector in a degenerate k/-k pair is a standing wave,
    x_A(m) = r cos(km + beta),   x_B(m) = ±r cos(km + beta - phi(k)),
with h(k) = t1 + t2 e^{ik} = |h| e^{i phi(k)} (convention of sshgauge/models.py); the
gauge is the angle beta. Five analyses, each on a random sample of gapped grid points
(t1 t2 != 0: on the flat-band lines t1 t2 = 0 all k are degenerate):

closed_form    parity gauge about cell c: checks x_A(c+m) = ±cos(km + phi/2 + j pi/2)/sqrt(L)
               (k = 0, pi: ±(-1)^{qm}/sqrt(2L))
parity_pairs   parity gauge: per-eigenvector accuracy of an entropy tree on the centre site
               A_c alone, on A_c plus each partner site, and on all sites
solver_phase   default solver gauges (numpy, ev, evr): the beta each solver picks, and how
               often each vector's A_0 entry is positive
solver_sites   numpy gauge: tree accuracy on single sites, on pairs of sites from cells
               0, 1, L-1, L/2-1, L/2, L/2+1, and on chosen groups
dst_o          the paper's DST_O features (50 cells only): the wavenumbers q on which all
               four vanish identically (any gauge, any t1, t2, both DST definitions), and
               per-eigenvector / per-Hamiltonian accuracy for synthetic eigenvectors built
               from the closed form with a gauge rule for beta (numpy-like: 0 and pi/2 with
               random signs; parity: phi/2, positive at A_0; random beta)

Examples (from the repository root):

    uv run experiments/t3_mechanism.py                     # all five, 50 cells
    uv run experiments/t3_mechanism.py --only parity_pairs --n-cells 70

Datasets are found by their standard names (the parity gauge with
scripts/derive_gauge.py parity --cell C). Results go to
results/t3/<base dataset>/<analysis>.json; the numbers are printed too. The measured
signatures from results/e1 (parity) and results/e0 (numpy) are printed alongside when
present.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from math import gcd  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from sshgauge import dataset, ensembling, features, naming  # noqa: E402

ANALYSES = ("closed_form", "parity_pairs", "solver_phase", "solver_sites", "dst_o")
BETA_RULES = ("numpy", "parity", "random")
DRIVERS = ("numpy", "ev", "evr")


# ---------------------------------------------------------------- helpers

def gapped(d: dict) -> np.ndarray:
    """Positions of gapped Hamiltonians off the flat-band lines t1 t2 = 0."""
    w, p = np.asarray(d["winding_exact"]), np.asarray(d["params"])
    return np.flatnonzero(~np.isnan(w) & (p[:, 0] * p[:, 1] != 0))


def nondegenerate(q: int, n_cells: int) -> bool:
    """k = 0, and k = pi for even L, are the only nondegenerate levels (odd L has no k = pi)."""
    return q == 0 or 2 * q == n_cells


def wavenumber(a: np.ndarray) -> int:
    """q of a standing wave on one sublattice (k = 2 pi q / L, 0 <= q <= L/2)."""
    n = len(a)
    return int(np.argmax(np.abs(np.fft.fft(a))[: n // 2 + 1]))


def standing_phase(a: np.ndarray, k: float) -> tuple[float, float]:
    """(r sqrt(L), beta) with a(m) = r cos(km + beta)."""
    m = np.arange(len(a))
    c = np.linalg.lstsq(np.stack([np.cos(k * m), np.sin(k * m)], 1), a, rcond=None)[0]
    return float(np.hypot(*c) * np.sqrt(len(a))), float(np.arctan2(-c[1], c[0]))


def wrap(x, period):
    """Angle in [-period/2, period/2)."""
    return (np.asarray(x) + period / 2) % period - period / 2


def site_name(s: int, n_cells: int, centre: int | None = None) -> str:
    """'A3': sublattice and cell. With `centre`, the cell is relative to it, in [-L/2, L/2) ('B-2')."""
    cell = s // 2 if centre is None else (s // 2 - centre + n_cells // 2) % n_cells - n_cells // 2
    return f"{'AB'[s % 2]}{cell}"


def site_index(name: str, n_cells: int) -> int:
    return 2 * (int(name[1:]) % n_cells) + (name[0] == "B")


class TreeProbe:
    """Per-eigenvector accuracy of an entropy tree restricted to chosen sites."""

    def __init__(self, d: dict, n_train: int, n_val: int, seed: int):
        # whole rays of (t1, t2) on each side: Hamiltonians on one ray share their eigenvectors
        groups = ensembling.eigenvector_groups(d, "ray")
        tr, va = ensembling.group_split(groups, gapped(d), [n_train, n_val], np.random.default_rng(seed))
        w = np.asarray(d["winding_exact"])
        n = d["eigenvectors"].shape[-1]
        self.xtr = np.asarray(d["eigenvectors"][tr]).reshape(-1, n)
        self.xva = np.asarray(d["eigenvectors"][va]).reshape(-1, n)
        self.ytr, self.yva = np.repeat(w[tr], n), np.repeat(w[va], n)
        self.seed = seed

    def __call__(self, sites) -> float:
        c = list(sites)
        t = DecisionTreeClassifier(criterion="entropy", random_state=self.seed)
        return round(float(t.fit(self.xtr[:, c], self.ytr).score(self.xva[:, c], self.yva)), 4)


def top_sites(path: Path, n_cells: int, centre: int | None = None, n: int = 10) -> list | None:
    if not path.exists():
        return None
    sig = np.load(path)
    return [[site_name(int(s), n_cells, centre), round(float(sig[s]), 4)] for s in np.argsort(sig)[::-1][:n]]


# ---------------------------------------------------------------- analyses

def closed_form(a: argparse.Namespace) -> dict:
    L = a.n_cells
    d = dataset.load(naming.path(gauge="parity", param=a.cell, **base(a)))
    p, m = np.asarray(d["params"]), np.arange(L)
    rng = np.random.default_rng(a.seed)
    worst, n_vec = 0.0, 0
    sample = rng.choice(gapped(d), min(a.closed_form_points, len(gapped(d))), replace=False)
    for i in sample:
        t1, t2 = p[i]
        for x in np.asarray(d["eigenvectors"][i]):
            xa = np.roll(x[0::2], -a.cell)  # x_A(c + m)
            q = wavenumber(xa)
            k = 2 * np.pi * q / L
            phi = np.angle(t1 + t2 * np.exp(1j * k))
            if nondegenerate(q, L):
                dev = min(np.abs(s * np.cos(k * m) / np.sqrt(2 * L) - xa).max() for s in (1, -1))
            else:
                dev = min(np.abs(s * np.cos(k * m + phi / 2 + j * np.pi / 2) / np.sqrt(L) - xa).max()
                          for s in (1, -1) for j in (0, 1))
            worst, n_vec = max(worst, dev), n_vec + 1
    out = {"gauge": f"parity_cell{a.cell}", "hamiltonians": len(sample), "eigenvectors": n_vec,
           "max_deviation": float(f"{worst:.2e}"), "amplitude": round(1 / np.sqrt(L), 6),
           "formula": "x_A(c+m) = ±cos(km + phi/2 + j pi/2)/sqrt(L); k = 0, pi: ±(-1)^{qm}/sqrt(2L)"}
    print(f"closed form, parity gauge about cell {a.cell}: max deviation {worst:.1e} over {n_vec} "
          f"eigenvectors of {len(sample)} Hamiltonians (amplitude 1/sqrt(L) = {1 / np.sqrt(L):.6f})")
    return out


def parity_pairs(a: argparse.Namespace) -> dict:
    L, c = a.n_cells, a.cell
    d = dataset.load(naming.path(gauge="parity", param=c, **base(a)))
    probe = TreeProbe(d, a.train, a.val, a.seed)
    A = lambda m: 2 * ((c + m) % L)  # noqa: E731
    B = lambda m: 2 * ((c + m) % L) + 1  # noqa: E731
    centre = probe([A(0)])
    allsites = probe(range(2 * L))
    pa = {m: probe([A(0), A(m)]) for m in range(1, L)}
    pb = {m: probe([A(0), B(m)]) for m in range(L)}
    best = sorted([(v, f"A{m}") for m, v in pa.items()] + [(v, f"B{m}") for m, v in pb.items()], reverse=True)
    by_gcd: dict[int, list[float]] = {}
    for m, v in pa.items():
        by_gcd.setdefault(gcd(m, L), []).append(v)
    gcd_table = {g: round(float(np.mean(v)), 4) for g, v in sorted(by_gcd.items())}
    sig = top_sites(ROOT / "results" / "e1" / naming.path(gauge="parity", param=c, **base(a)).name / "X" / "signature.npy",
                    L, c)
    print(f"parity gauge about cell {c} (sites relative to cell {c}): centre A0 alone {centre}, all sites {allsites}")
    print("  best partners of A0:", [(n, v) for v, n in best[:10]])
    print("  worst partners of A0:", [(n, v) for v, n in best[-10:]])
    print("  mean accuracy of (A0, Am) by gcd(m, L):", gcd_table)
    print("  measured signature top sites:", sig)
    return {"gauge": f"parity_cell{c}", "centre_only": centre, "all_sites": allsites,
            "pair_A0_Am": {str(m): v for m, v in pa.items()}, "pair_A0_Bm": {str(m): v for m, v in pb.items()},
            "mean_by_gcd": {str(g): v for g, v in gcd_table.items()},
            "best_partners": [[n, v] for v, n in best[:10]], "worst_partners": [[n, v] for v, n in best[-10:]],
            "signature_top": sig}


def solver_phase(a: argparse.Namespace) -> dict:
    L, m = a.n_cells, np.arange(a.n_cells)
    out = {}
    for drv in DRIVERS:
        path = naming.path(**{**base(a), "driver": drv})
        if not (path / "metadata.json").exists():
            print(f"solver phase: no dataset {path.name}, skipped")
            continue
        d = dataset.load(path)
        p = np.asarray(d["params"])
        rng = np.random.default_rng(a.seed)
        betas, a0_pos, n_cos = [], [], 0
        for i in rng.choice(gapped(d), min(a.phase_points, len(gapped(d))), replace=False):
            for x in np.asarray(d["eigenvectors"][i]):
                xa = x[0::2]
                q = wavenumber(xa)
                if nondegenerate(q, L):
                    continue
                _, beta = standing_phase(xa, 2 * np.pi * q / L)
                betas.append(beta)
                if abs(xa[0]) > 1e-8:
                    a0_pos.append(xa[0] > 0)
        b = wrap(np.array(betas), np.pi / 2)  # beta mod pi/2: 0 means {0, pi/2} mod pi
        within = float(np.mean(np.abs(b) < 0.01))
        hist = np.histogram(wrap(np.array(betas), np.pi), 12, (-np.pi / 2, np.pi / 2))[0].tolist()
        out[drv] = {"vectors": len(betas), "beta_in_0_or_pi2_within_0.01": round(within, 4),
                    "beta_mod_pi_histogram_12_bins": hist, "A0_positive_fraction": round(float(np.mean(a0_pos)), 4)}
        print(f"solver {drv:5s}: beta in {{0, pi/2}} (mod pi) within 0.01 rad for {within:.2f} of {len(betas)} vectors; "
              f"A0 > 0 for {np.mean(a0_pos):.2f}; beta (mod pi) histogram {hist}")
    return out


def solver_sites(a: argparse.Namespace) -> dict:
    L, h = a.n_cells, a.n_cells // 2
    d = dataset.load(naming.path(**base(a)))
    probe = TreeProbe(d, a.train, a.val, a.seed)
    cells = [0, 1, L - 1, h - 1, h, h + 1]
    cand = [f"{s}{c}" for c in cells for s in "AB"]
    idx = lambda names: [site_index(n, L) for n in names]  # noqa: E731
    singles = {n: probe(idx([n])) for n in cand}
    pairs = sorted(((probe(idx(pr)), pr) for pr in itertools.combinations(cand, 2)), reverse=True)
    groups = [["A0", "B0", "B1"], ["A0", "B1", f"B{L - 1}"], [f"A{h}", f"B{h + 1}", f"B{h - 1}"],
              [f"A{h}", f"B{h + 1}", f"B{h - 1}", "B0"], ["A0", f"A{h}", "B0"]]
    gacc = {"+".join(g): probe(idx(g)) for g in groups}
    allsites = probe(range(2 * L))
    sig = top_sites(ROOT / "results" / "e0" / naming.path(**base(a)).name / "X" / "signature.npy", L)
    print(f"numpy gauge: all sites {allsites}")
    print("  single sites:", singles)
    print("  best pairs:", [("+".join(pr), v) for v, pr in pairs[:8]])
    print("  groups:", gacc)
    print("  measured signature top sites:", sig)
    return {"gauge": "numpy (default)", "all_sites": allsites, "singles": singles,
            "best_pairs": [["+".join(pr), v] for v, pr in pairs[:12]], "groups": gacc, "signature_top": sig}


def standing_waves(t1: float, t2: float, n_cells: int, rule: str, rng: np.random.Generator) -> np.ndarray:
    """All 2L eigenvectors (rows) of the periodic SSH-1 chain, built from the closed form with
    a gauge rule for beta: 'numpy' (0 and pi/2, random signs), 'parity' (phi/2 and phi/2 + pi/2,
    positive at A_0, else B_0) or 'random' (uniform beta, random signs)."""
    L, m, out = n_cells, np.arange(n_cells), []
    for q in range(L // 2 + 1):
        k = 2 * np.pi * q / L
        phi = np.angle(t1 + t2 * np.exp(1j * k))
        for s in (1, -1):  # energy sign
            if nondegenerate(q, L):
                betas, amp = [0.0], 1 / np.sqrt(2 * L)
            else:
                b0 = {"numpy": 0.0, "parity": phi / 2, "random": rng.uniform(0, np.pi)}[rule]
                betas, amp = [b0, b0 + np.pi / 2], 1 / np.sqrt(L)
            for b in betas:
                x = np.empty(2 * L)
                x[0::2], x[1::2] = amp * np.cos(k * m + b), s * amp * np.cos(k * m + b - phi)
                if rule == "parity":
                    x *= np.sign(x[0] if abs(x[0]) > 1e-9 else x[1]) or 1
                else:
                    x *= rng.choice([-1, 1])
                out.append(x)
    return np.array(out)


def wavenumbers(n_cells: int) -> np.ndarray:
    """q of each row of standing_waves()."""
    return np.array([q for q in range(n_cells // 2 + 1)
                     for _ in range(2) for _ in range(1 if nondegenerate(q, n_cells) else 2)])


def dst_o(a: argparse.Namespace) -> dict:
    L = a.n_cells
    if 2 * L != features.SUBSET_N_SITES:
        print("dst_o: the paper's subset O refers to 50-cell lattices; skipped")
        return {"skipped": "needs 50 cells"}
    rng = np.random.default_rng(a.seed)
    blind = {}
    for tr in features.TRANSFORMS:
        mx = np.zeros(L // 2 + 1)
        for _ in range(100):
            t1, t2 = rng.uniform(-2, 2, 2)
            x = standing_waves(t1, t2, L, "random", rng)
            f = np.abs(features.compute("DST_O", x, "ssh1", transforms=tr)).max(1)
            np.maximum.at(mx, wavenumbers(L), f)
        blind[tr] = [int(q) for q in np.flatnonzero(mx < 1e-6)]
    qn = wavenumbers(L)
    n_blind = int(np.isin(qn, blind["paper"]).sum())
    print(f"DST_O vanishes identically for q = {blind['paper']} (paper transforms; original-code: {blind['original-code']}): "
          f"{n_blind} of {2 * L} eigenvectors per Hamiltonian, in any gauge")
    d = dataset.load(naming.path(**base(a)))
    w, p = np.asarray(d["winding_exact"]), np.asarray(d["params"])
    tr_ids, va_ids = ensembling.group_split(ensembling.eigenvector_groups(d, "ray"), gapped(d),
                                            [a.train, a.val], np.random.default_rng(a.seed))
    out = {"blind_wavenumbers": blind, "blind_eigenvectors_per_hamiltonian": n_blind,
           "visible_accuracy_needed_for_W1_majority": round((L + 1) / (2 * L - n_blind), 4), "rules": {}}
    print(f"  a W = 1 Hamiltonian needs > {L} correct votes of its {2 * L - n_blind} visible eigenvectors "
          f"({(L + 1) / (2 * L - n_blind):.2f})")
    for rule in BETA_RULES:
        rr = np.random.default_rng(a.seed + 1)
        feats = lambda ids: np.concatenate([features.compute("DST_O", standing_waves(*p[i], L, rule, rr), "ssh1")  # noqa: E731
                                            for i in ids])
        t = DecisionTreeClassifier(criterion="entropy", random_state=a.seed).fit(feats(tr_ids), np.repeat(w[tr_ids], 2 * L))
        hits = np.array([t.predict(features.compute("DST_O", standing_waves(*p[i], L, rule, rr), "ssh1")) == w[i]
                         for i in va_ids])
        frac = hits.mean(1)
        w1 = w[va_ids] == 1
        vis = ~np.isin(qn, blind["paper"])
        res = {"eig_val": round(float(hits.mean()), 4), "ham_val": round(float(np.mean(frac > 0.5)), 4),
               "W1_eig_fraction_quartiles": np.round(np.percentile(frac[w1], [5, 25, 50, 75]), 3).tolist(),
               "W1_visible_accuracy": round(float(hits[w1][:, vis].mean()), 4),
               "W0_ham_val": round(float(np.mean(frac[~w1] > 0.5)), 4), "W1_ham_val": round(float(np.mean(frac[w1] > 0.5)), 4)}
        out["rules"][rule] = res
        print(f"  beta rule {rule:6s}: val eig {res['eig_val']}, val ham {res['ham_val']} (W=0 {res['W0_ham_val']}, "
              f"W=1 {res['W1_ham_val']}); W=1 accuracy on visible eigenvectors {res['W1_visible_accuracy']}")
    return out


# ---------------------------------------------------------------- main

def base(a: argparse.Namespace) -> dict:
    return {"model": a.model, "n_cells": a.n_cells, "boundary": a.boundary, "driver": a.driver,
            "grid_points": a.grid_points, "t_min": a.t_min, "t_max": a.t_max, "dtype": a.dtype,
            "data_dir": a.data_dir}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    naming.add_base_arguments(p, ("ssh1",), dataset.DRIVERS)
    p.add_argument("--only", nargs="+", choices=ANALYSES, help="analyses to run (default: all)")
    p.add_argument("--cell", type=int, default=0, help="parity gauge centre (cell)")
    p.add_argument("--train", type=int, default=600, help="Hamiltonians in the probe trees' training set")
    p.add_argument("--val", type=int, default=1200, help="Hamiltonians in the probe trees' validation set")
    p.add_argument("--closed-form-points", type=int, default=300)
    p.add_argument("--phase-points", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--results", type=Path, default=ROOT / "results" / "t3")
    a = naming.resolve(p.parse_args())
    if a.boundary != "periodic":
        p.error("T3 analyses need periodic chains (standing waves in k/-k pairs)")

    out_dir = a.results / naming.base_name_from_args(a)
    out_dir.mkdir(parents=True, exist_ok=True)
    funcs = {"closed_form": closed_form, "parity_pairs": parity_pairs,
             "solver_phase": solver_phase, "solver_sites": solver_sites, "dst_o": dst_o}
    for name in a.only or ANALYSES:
        res = funcs[name](a)
        res["options"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
        (out_dir / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n")
        print(f"  -> {out_dir / (name + '.json')}\n", flush=True)


if __name__ == "__main__":
    main()
