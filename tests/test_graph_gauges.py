"""Tests for sshgauge/graph_gauges.py (E17): gauges, labels, invariant features, anchor rule, MAP."""

import numpy as np
import pytest

from sshgauge import graph_gauges as gg


def graph(fam, n=24, seed=0):
    rng = np.random.default_rng(seed)
    A = gg.FAMILIES[fam](n, rng)
    lam, V = gg.spectrum(A)
    return A, lam, V, gg.cut_modes(lam)


@pytest.mark.parametrize("fam", list(gg.FAMILIES))
def test_cut_at_eigenspace_boundary(fam):
    _, lam, _, sp = graph(fam)
    idx = np.concatenate(sp)
    assert idx[0] == 1 and len(idx) <= gg.K
    assert np.all(np.diff(idx) == 1)
    nxt = idx[-1] + 1
    assert lam[nxt] - lam[idx[-1]] > gg.TOL  # the cut is not inside an eigenspace


@pytest.mark.parametrize("fam", ["er", "circ", "torus", "torus_p"])
def test_labels_and_invariant_features_gauge_independent(fam):
    _, lam, V, sp = graph(fam, seed=3)
    rng = np.random.default_rng(1)
    a = 5
    y0, keep0, h0, _ = gg.labels(lam, V, sp, a)
    f0 = gg.invariant_features(lam, V, sp, a)
    Ws = [gg.random_sign(V, rng), gg.random_basis(V, sp, rng), gg.anchor_rule(V, sp, a)[0], gg.map_canon(V, sp)[0]]
    for W in Ws:
        assert np.abs(W.T @ W - np.eye(len(W))).max() < 1e-10
        y, keep, h, _ = gg.labels(lam, W, sp, a)
        assert np.array_equal(y[keep0], y0[keep0]) and np.allclose(h, h0, atol=1e-12)
        assert np.allclose(gg.invariant_features(lam, W, sp, a), f0, atol=1e-12)


@pytest.mark.parametrize("fam", ["sbm2", "circ", "torus"])
def test_anchor_rule_structure_and_linear_rule(fam):
    _, lam, V, sp = graph(fam, seed=4)
    a = 7
    W, fb = gg.anchor_rule(V, sp, a)
    assert fb == 0
    for s in sp:
        P = V[:, s] @ V[:, s].T
        assert np.allclose(W[:, s[0]], P[:, a] / np.sqrt(P[a, a]), atol=1e-10)
        assert W[a, s[0]] > 0 and np.abs(W[a, s[1:]]).max(initial=0) < 1e-10
    # the label is linear in the node coordinates of the anchor vectors
    y, keep, _, _ = gg.labels(lam, V, sp, a)
    lin = sum(np.exp(-gg.TAU * lam[s[0]]) * W[a, s[0]] * W[:, s[0]] for s in sp)
    assert np.array_equal((np.delete(lin, a) > 0)[keep], y[keep].astype(bool))
    # independent of the gauge it starts from
    W2, _ = gg.anchor_rule(gg.random_basis(V, sp, np.random.default_rng(9)), sp, a)
    idx = np.concatenate(sp)
    assert np.abs(W2[:, idx] - W[:, idx]).max() < 1e-10


@pytest.mark.parametrize("fam", ["circ", "torus"])
def test_reflection_automorphism_and_odd_vectors_vanish_at_anchor(fam):
    A, lam, V, sp = graph(fam, seed=5)
    a = 3
    perm = gg.reflection(fam, len(A), a)
    R = np.eye(len(A))[perm]
    assert np.abs(R @ A @ R.T - A).max() < 1e-12 and perm[a] == a
    for s in sp:
        U = V[:, s]
        M = U.T @ U[perm]
        w, Q = np.linalg.eigh((M + M.T) / 2)
        odd = U @ Q[:, w < 0]
        assert np.abs(odd[a]).max(initial=0) < 1e-10


def test_map_invariance_and_equivariance():
    rng = np.random.default_rng(2)
    for fam in ("er", "circ", "torus_p"):
        A, lam, V, sp = graph(fam, n=20, seed=6)
        W, sf, bf = gg.map_canon(V, sp)
        W1, sf1, bf1 = gg.map_canon(gg.random_basis(V, sp, rng), sp)
        assert (sf, bf) == (sf1, bf1)
        ok = []
        for s in sp:  # canonized spaces agree; failed ones keep the input vectors
            same = np.abs(W[:, s] - W1[:, s]).max() < 1e-8
            ok.append(same)
        assert sum(ok) >= len(sp) - sf - bf
        # permutation equivariance
        p = rng.permutation(len(A))
        lamp, Vp = gg.spectrum(A[np.ix_(p, p)])
        spp = gg.cut_modes(lamp)
        Wp, _, _ = gg.map_canon(Vp, spp)
        for s, t, good in zip(sp, spp, ok):
            if good and len(s) == len(t):
                assert np.abs(Wp[:, t] - W[p][:, s]).max() < 1e-8


def test_x_features_layout():
    _, lam, V, sp = graph("circ", seed=7)
    a = 2
    X = gg.x_features(lam, V, sp, a)
    idx = np.concatenate(sp)
    m = len(idx)
    assert X.shape == (len(V) - 1, 3 * gg.K)
    assert np.allclose(X[:, :m], np.delete(V[:, idx], a, 0))
    assert np.allclose(X[:, gg.K:gg.K + m], V[a, idx]) and np.allclose(X[:, 2 * gg.K:2 * gg.K + m], lam[idx])
    assert np.all(X[:, m:gg.K] == 0)
