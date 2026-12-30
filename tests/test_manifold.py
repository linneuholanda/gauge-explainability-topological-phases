"""Intrinsic-dimension estimators on manifolds of known dimension, embedded in 100-D."""

import numpy as np
import pytest

from sshgauge import manifold

RNG = np.random.default_rng(0)


def embed(y, dim=100):
    q, _ = np.linalg.qr(RNG.standard_normal((dim, y.shape[1])))
    return y @ q.T


def circle(n):
    t = RNG.uniform(0, 2 * np.pi, n)
    return embed(np.stack([np.cos(t), np.sin(t)], 1))


def torus(n):
    a, b = RNG.uniform(0, 2 * np.pi, (2, n))
    return embed(np.stack([np.cos(a), np.sin(a), np.cos(b), np.sin(b)], 1))


def cube(n, d):
    return embed(RNG.uniform(0, 1, (n, d)))


@pytest.mark.parametrize("est", [manifold.twonn, manifold.mle])
@pytest.mark.parametrize("make,dim", [(circle, 1), (torus, 2), (lambda n: cube(n, 3), 3)])
def test_estimators_known_dimension(est, make, dim):
    assert abs(est(make(4000)) - dim) < 0.25 * dim


def test_unique_rows():
    x = np.array([[0.0, 1.0], [0.0, 1.0 + 1e-12], [1.0, 0.0], [-0.0, 1.0]])
    np.testing.assert_array_equal(manifold.unique_rows(x), [[0.0, 1.0], [1.0, 0.0]])


def test_mle_grid_bias():
    """On a regular grid the k = 10..20 MLE overestimates (ties in the neighbour
    distances); larger k recovers 2. Clean H (E11) is such a grid."""
    g = np.linspace(-2, 2, 81)
    x = embed(np.stack(np.meshgrid(g, g), -1).reshape(-1, 2))
    assert manifold.mle(x) > 2.4
    assert abs(manifold.mle(x, 50, 100) - 2) < 0.2
