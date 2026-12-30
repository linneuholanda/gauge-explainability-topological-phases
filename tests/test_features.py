"""Feature sets against the written-out formulas: the paper's Eqs. (5), (6), (10), (11)
(default) and the original code's operators (transforms="original-code")."""

import numpy as np
import pytest

from sshgauge import features

N = 100
X = np.random.default_rng(0).standard_normal((3, N))


def dct_eq5(x, sites=None):
    m_ = N // 2 + 1
    keep = (lambda i: True) if sites is None else (lambda i: i in sites)
    out = []
    for n in range(m_):
        v = (x[0] if keep(0) else 0) + (-1) ** n * (x[m_ - 1] if keep(m_ - 1) else 0)
        v += sum(2 * x[m] * np.cos(np.pi * n * m / (m_ - 1)) for m in range(1, m_ - 1) if keep(m))
        out.append(v)
    return np.array(out)


def dst_eq6(x, sites=None):
    m_ = N // 2 - 1
    keep = (lambda i: True) if sites is None else (lambda i: i in sites)
    return np.array([sum(2 * x[m + 1] * np.sin(np.pi * (n + 1) * (m + 1) / (m_ + 1))
                         for m in range(m_) if keep(m + 1)) for n in range(m_)])


def dct_code(x, sites=None, cols=None):
    half = N // 2
    rows = [m for m in range(half + 1) if sites is None or m in sites]
    cols = list(range(half + 1)) if cols is None else list(cols)
    out = [sum(2 * x[m] * np.cos(np.pi * m * n / half) for m in rows) for n in cols]
    out[0] *= 0.5
    out[-1] *= 0.5
    return np.array(out)


def dst_code(x, sites=None, cols=None):
    half = N // 2
    rows = [m for m in range(half - 1) if sites is None or m in sites]
    cols = list(range(half - 1)) if cols is None else list(cols)
    return np.array([sum(2 * x[m] * np.sin(np.pi * (m + 1) * (n + 1) / half) for m in rows) for n in cols])


@pytest.mark.parametrize("model", ["ssh1", "ssh2"])
def test_transforms_match_equations(model):
    s = features.SUBSETS[model]
    for x in X:
        assert np.allclose(features.compute("X", x, model), x, atol=1e-6)
        assert np.allclose(features.compute("XS", x, model), x[list(s["S"])], atol=1e-6)
        assert np.allclose(features.compute("DCT", x, model), dct_eq5(x), atol=1e-5)
        assert np.allclose(features.compute("DST", x, model), dst_eq6(x), atol=1e-5)
        assert np.allclose(features.compute("DCT_E", x, model), dct_eq5(x)[list(s["E"])], atol=1e-5)
        assert np.allclose(features.compute("DST_O", x, model), dst_eq6(x)[list(s["O"])], atol=1e-5)
        assert np.allclose(features.compute("DCT_SE", x, model),
                           dct_eq5(x, set(s["S"]))[list(s["E"])], atol=1e-5)
        assert np.allclose(features.compute("DST_SO", x, model),
                           dst_eq6(x, set(s["S"]))[list(s["O"])], atol=1e-5)


@pytest.mark.parametrize("model", ["ssh1", "ssh2"])
def test_original_code_transforms(model):
    s = features.SUBSETS[model]
    c = lambda name, x: features.compute(name, x, model, transforms="original-code")  # noqa: E731
    for x in X:
        assert np.allclose(c("XS", x), x[list(s["S"])], atol=1e-6)
        assert np.allclose(c("DCT", x), dct_code(x), atol=1e-5)
        assert np.allclose(c("DST", x), dst_code(x), atol=1e-5)
        assert np.allclose(c("DCT_E", x), dct_code(x, cols=s["E"]), atol=1e-5)
        assert np.allclose(c("DST_O", x), dst_code(x, cols=s["O"]), atol=1e-5)
        assert np.allclose(c("DCT_SE", x), dct_code(x, set(s["S"]), s["E"]), atol=1e-5)
        assert np.allclose(c("DST_SO", x), dst_code(x, set(s["S"]), s["O"]), atol=1e-5)


def test_shapes_and_labels():
    for fs in features.FEATURE_SETS:
        for model in ("ssh1", "ssh2"):
            for tr in features.TRANSFORMS:
                out = features.compute(fs, X, model, transforms=tr)
                assert out.shape == (3, features.n_features(fs, model, N))
                assert len(features.feature_labels(fs, model, N)) == out.shape[1]


def test_subsets_only_for_50_cells():
    with pytest.raises(ValueError):
        features.compute("XS", np.zeros((2, 140)), "ssh1")
    assert features.compute("DCT", np.zeros((2, 140)), "ssh1").shape == (2, 71)


def _ssh1_eigh(t1, t2, n_cells=12):
    from sshgauge import models
    e, v = np.linalg.eigh(models.real_space_hamiltonian("ssh1", t1, t2, n_cells))
    return e, v.T


@pytest.mark.parametrize("t1,t2", [(1.0, 0.4), (0.3, -0.9), (-0.7, 0.75), (1.2, 1.1)])
def test_bilinear_invariants_gauge_invariant_and_exact(t1, t2):
    e, v = _ssh1_eigh(t1, t2)
    inv = features.bilinear_invariants(v)
    # rotate inside every degenerate pair; flip signs; translate by 3 cells
    rng = np.random.default_rng(1)
    w = v.copy()
    for i in range(len(e) - 1):
        if abs(e[i + 1] - e[i]) < 1e-9:
            th = rng.uniform(0, 2 * np.pi)
            a, b = w[i].copy(), w[i + 1].copy()
            w[i], w[i + 1] = np.cos(th) * a + np.sin(th) * b, -np.sin(th) * a + np.cos(th) * b
    w *= rng.choice([-1, 1], size=(len(e), 1))
    w = np.roll(w, 6, axis=1)
    np.testing.assert_allclose(features.bilinear_invariants(w), inv, atol=1e-10)
    # the rule gives W on every k != 0, pi eigenvector
    k_ok = np.abs(np.abs(inv[:, 0]) - 1) > 1e-6
    assert k_ok.sum() > 0
    assert np.all(features.invariant_rule(inv)[k_ok] == int(abs(t2) > abs(t1)))


def test_window_wraps():
    x = np.arange(20.0)[None, :]
    np.testing.assert_array_equal(features.window(x, 9, 2), [[18, 19, 0, 1]])


@pytest.mark.parametrize("t1,t2", [(1.0, 0.4), (0.3, -0.9), (-0.7, 0.75), (0.0, 1.0)])
def test_projector_gauge_invariant_and_rule(t1, t2):
    e, v = _ssh1_eigh(t1, t2)
    p = features.projector_ab(v, e)
    rng = np.random.default_rng(2)
    w = v * rng.choice([-1, 1], size=(len(e), 1))
    for i in range(len(e) - 1):
        if abs(e[i + 1] - e[i]) < 1e-9:
            th = rng.uniform(0, 2 * np.pi)
            a, b = w[i].copy(), w[i + 1].copy()
            w[i], w[i + 1] = np.cos(th) * a + np.sin(th) * b, -np.sin(th) * a + np.cos(th) * b
    np.testing.assert_allclose(features.projector_ab(w, e), p, atol=1e-12)
    # against the full matrix, (cell, range) order; translation invariance
    occ = v[e < 0]
    full = occ.T @ occ
    n_cells = len(e) // 2
    for n in (0, 5):
        for r in (0, 1, 3):
            assert np.isclose(p[n, r], full[2 * n, 2 * ((n + r) % n_cells) + 1])
    np.testing.assert_allclose(full[0::2, 0::2], np.eye(n_cells) / 2, atol=1e-12)
    np.testing.assert_allclose(p, p[[0]].repeat(n_cells, 0), atol=1e-12)
    w_exact = int(abs(t2) > abs(t1))
    assert features.projector_rule(p) == w_exact
    assert features.projector_rule(p, cells=[0]) == w_exact


def test_bond_amplitudes_match_hamiltonian():
    from sshgauge import models
    rng = np.random.default_rng(3)
    n_cells, s = 6, 0.7
    prm = np.array([[0.4, -1.1], [1.3, 0.2]])
    dis = rng.uniform(-0.5, 0.5, (2, 2, n_cells))
    hb = features.bond_amplitudes(prm, n_cells, dis, s)
    for i in range(2):
        h = models.real_space_hamiltonian("ssh1", *prm[i], n_cells, "periodic", dis[i], s)
        for n in range(n_cells):
            assert np.isclose(hb[i, 2 * n], h[2 * n, 2 * n + 1])
            assert np.isclose(hb[i, 2 * n + 1], h[2 * n, 2 * ((n + 1) % n_cells) + 1])
    shared = features.bond_amplitudes(prm, n_cells, dis[0], s)
    np.testing.assert_allclose(shared[0], hb[0])
