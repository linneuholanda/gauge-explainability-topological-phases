"""Gauge transformations: valid eigenbases, reproducibility, completeness of gauge fixing."""

import numpy as np
import pytest

from sshgauge import dataset, gauges, models

L = 8
POINTS = [("ssh1", 0.7, 1.3), ("ssh1", 1.0, 0.0), ("ssh1", 0.0, 0.0), ("ssh1", 1.0, 1.0),
          ("ssh2", 0.6, -1.4), ("ssh2", 1.5, 0.5)]


def solve(model, t1, t2, driver="numpy"):
    h = models.real_space_hamiltonian(model, t1, t2, L)
    w, v = dataset.eigh(h, driver)
    return h, w[::-1], v[:, ::-1].T


def apply(gauge, vals, vecs, seed=0, param=0):
    return gauges.gauge_one(vals, vecs, gauge, n_cells=L, rng=np.random.default_rng(seed),
                            param=param)


@pytest.mark.parametrize("gauge", gauges.supported("ssh1"))
@pytest.mark.parametrize("point", POINTS)
def test_valid_eigenbasis(gauge, point):
    h, w, v = solve(*point)
    u = apply(gauge, w, v, param=3)
    assert np.abs(u @ h - w[:, None] * u).max() < 1e-10
    assert np.abs(u @ u.T - np.eye(2 * L)).max() < 1e-10
    # Same eigenspaces: projectors onto each degenerate block are unchanged.
    for b in gauges.degenerate_blocks(w, 1e-8):
        assert np.allclose(u[b].T @ u[b], v[b].T @ v[b], atol=1e-10)


@pytest.mark.parametrize("gauge", [g for g in gauges.SEEDED if g in gauges.supported("ssh1")])
def test_random_gauges_are_reproducible(gauge):
    _, w, v = solve("ssh1", 0.7, 1.3)
    assert np.array_equal(apply(gauge, w, v, seed=5), apply(gauge, w, v, seed=5))
    assert not np.array_equal(apply(gauge, w, v, seed=5), apply(gauge, w, v, seed=6))


def test_shift_is_translation():
    _, w, v = solve("ssh1", 0.7, 1.3)
    u = apply("shift", w, v, param=3)
    assert np.array_equal(u[:, 6:], v[:, :-6])  # site i -> i + 2 * 3


@pytest.mark.parametrize("gauge,param", [("anchor", 0), ("anchor", 5), ("parity", 0), ("parity", 3)])
@pytest.mark.parametrize("point", POINTS)
def test_complete_gauges_ignore_input_basis(gauge, param, point):
    _, w, v = solve(*point)
    ref = apply(gauge, w, v, param=param)
    for seed in range(3):  # random input bases
        scrambled = apply("random_rotation", w, v, seed=seed)
        assert np.allclose(apply(gauge, w, scrambled, param=param), ref, atol=1e-8)
    for driver in ("ev", "evr", "evx"):  # other LAPACK drivers
        _, w2, v2 = solve(*point, driver=driver)
        assert np.allclose(apply(gauge, w2, v2, param=param), ref, atol=1e-8)


@pytest.mark.parametrize("cell", [0, 3])
def test_parity_gauge_gives_parity_eigenstates(cell):
    _, w, v = solve("ssh1", 0.7, 1.3)
    u = apply("parity", w, v, param=cell)
    perm = gauges.inversion_permutation(L, cell)
    overlap = np.einsum("ij,ij->i", u, u[:, perm])
    assert np.allclose(np.abs(overlap), 1, atol=1e-10)


def test_inversion_commutes_with_hamiltonian():
    for model, t1, t2 in POINTS:
        h = models.real_space_hamiltonian(model, t1, t2, L)
        for cell in range(L):
            perm = gauges.inversion_permutation(L, cell)
            assert np.array_equal(h[np.ix_(perm, perm)], h)


def _small_dataset(tmp_path, model="ssh1"):
    return dataset.load(dataset.generate(tmp_path / "src", model, L, 5, (-2.0, 2.0), "periodic",
                                         "numpy", 20, progress=False))


@pytest.mark.parametrize("gauge", ["random_rotation", "random_shift", "parity"])
def test_subset_matches_full(tmp_path, gauge):
    d = _small_dataset(tmp_path)
    full = gauges.transform(d, gauge, seed=4, param=2)
    idx = np.array([17, 3, 11])
    assert np.array_equal(gauges.transform(d, gauge, seed=4, param=2, indices=idx), full[idx])
    # Saved subset, then chained again: ids keep the random draws aligned with the full grid.
    sub = dataset.load(gauges.derive(tmp_path / "src", tmp_path / "sub", gauge, seed=4, param=2,
                                     indices=idx, progress=False))
    assert np.array_equal(sub["eigenvectors"], full[idx])
    assert np.array_equal(sub["hamiltonian_id"], idx)
    assert np.array_equal(sub["params"], d["params"][idx])
    again = gauges.transform(sub, "random_sign", seed=1)
    assert np.array_equal(again, gauges.transform(
        {**d, "eigenvectors": full}, "random_sign", seed=1)[idx])
    assert sub["metadata"]["n_hamiltonians"] == 3
    x, info = dataset.to_rows(sub)
    assert np.array_equal(np.unique(info[:, 2]), np.sort(idx))
