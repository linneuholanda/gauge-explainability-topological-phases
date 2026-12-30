"""Winding numbers: labels of the paper's Fig. 1 and gapless handling."""

from pathlib import Path

import numpy as np
import pytest

from sshgauge import models


def test_ssh1_labels():
    assert models.winding_exact("ssh1", 1.0, 0.5) == 0
    assert models.winding_exact("ssh1", 0.5, 1.0) == 1
    assert models.winding_exact("ssh1", -0.5, 1.0) == 1
    assert np.isnan(models.winding_exact("ssh1", 1.0, 1.0))


def test_numeric_matches_exact_away_from_boundary():
    assert np.isclose(models.winding_numeric("ssh1", 0.5, 1.5, 100), 1)
    assert np.isclose(models.winding_numeric("ssh2", -1.5, 1.0, 100),
                      models.winding_exact("ssh2", -1.5, 1.0))


def test_numeric_is_nan_when_gap_closes_on_grid():
    # t1 = t2 closes the gap at k = pi, which is on any even k grid; without the
    # gap check rounding gives a huge, integer-looking value.
    assert np.isnan(models.winding_numeric("ssh1", -1.95, -1.95, 100))
    assert np.isnan(models.winding_numeric("ssh1", 2.0, -2.0, 100))


def test_bulk_gap():
    rng = np.random.default_rng(0)
    t1, t2 = rng.uniform(-2, 2, (2, 50))
    assert np.allclose(models.bulk_gap("ssh1", t1, t2), np.abs(np.abs(t1) - np.abs(t2)))
    # SSH-2 line T1 + T2 = 1 closes the gap at k = 2 pi / 3 (k grid divisible by 3)
    assert models.bulk_gap("ssh2", 0.3, 0.7, n_k=3 * 1024) < 1e-12
    w = models.winding_exact("ssh2", *rng.uniform(-2, 2, (2, 200)))
    g = models.bulk_gap("ssh2", *rng.uniform(-2, 2, (2, 200)))
    assert np.all(g >= 0) and np.isfinite(w).sum() > 0


def test_ssh1_hopping_convention():
    h = models.real_space_hamiltonian("ssh1", 0.3, 0.7, 5, "periodic")
    assert h[0, 1] == 0.3 and h[0, 3] == 0.7 and h[1, 2] == 0  # A_0-B_0 t1, A_0-B_1 t2


ORIGINAL_SSH1 = Path(__file__).resolve().parents[1] / "data" / "previous_paper" / "vetores.dat"


@pytest.mark.skipif(not ORIGINAL_SSH1.exists(), reason="original generator data not present (gitignored)")
def test_matches_original_generator_ssh1():
    """The original generator's SSH-1 eigenvectors (open chain, t1 = 1, t2 = 0..2) diagonalize our matrix."""
    a = np.loadtxt(ORIGINAL_SSH1)
    for blk in a.reshape(-1, 100, 103)[::4]:
        v, t1, t2 = blk[:, :100], blk[0, 100], blk[0, 101]
        hv = v @ models.real_space_hamiltonian("ssh1", t1, t2, 50, "open")
        assert np.abs(hv - np.sum(hv * v, 1)[:, None] * v).max() < 1e-5
        assert np.isnan(models.winding_exact("ssh1", t1, t2)) or models.winding_exact("ssh1", t1, t2) == blk[0, 102]


def test_disorder_hamiltonian():
    rng = np.random.default_rng(1)
    w = models.disorder_pattern("ssh1", 6, rng)
    h = models.real_space_hamiltonian("ssh1", 0.3, 0.7, 6, "periodic", w, 0.1)
    assert np.isclose(h[0, 1], 0.3 + 0.1 * w[0, 0]) and np.isclose(h[2 * 5, 1], 0.7 + 0.1 * w[1, 5])
    assert np.allclose(h, h.T)
    # no disorder: unchanged; rolled pattern: Hamiltonian translated by the same cells
    assert np.array_equal(models.real_space_hamiltonian("ssh1", 0.3, 0.7, 6, "periodic", w, 0.0),
                          models.real_space_hamiltonian("ssh1", 0.3, 0.7, 6))
    hr = models.real_space_hamiltonian("ssh1", 0.3, 0.7, 6, "periodic", np.roll(w, 2, axis=-1), 0.1)
    assert np.allclose(hr, np.roll(h, (4, 4), axis=(0, 1)))
    # disorder lifts the k / -k degeneracy
    e = np.linalg.eigvalsh(h)
    assert np.min(np.diff(np.linalg.eigvalsh(models.real_space_hamiltonian("ssh1", 0.3, 0.7, 6)))) < 1e-12
    assert np.min(np.diff(e)) > 1e-6


def test_disordered_winding_reduces_to_clean():
    t1, t2 = np.array([0.5, 1.5, -1.0, 1.0]), np.array([1.0, 0.5, 2.0, 1.0])
    w = np.zeros((2, 10))
    out = models.winding_disordered("ssh1", t1, t2, w, 0.0)
    assert np.array_equal(out[:3], models.winding_exact("ssh1", t1[:3], t2[:3])) and np.isnan(out[3])
    # a strong pattern decides the label by the log average, not by |t2| > |t1|
    w = np.array([[0.5] * 10, [0.0] * 10])  # t1_n = 1.0 + 1.0 * 0.5 = 1.5 > t2 = 1.2
    assert models.winding_disordered("ssh1", [1.0], [1.2], w, 1.0)[0] == 0


def test_twisted_winding_matches_log_ratio():
    rng = np.random.default_rng(7)
    agree = 0
    for _ in range(40):
        t1, t2 = rng.uniform(-2, 2, 2)
        w = models.disorder_pattern("ssh1", 12, rng)
        s = rng.choice([0.0, 0.5, 2.0, 4.0])
        lab = models.winding_disordered("ssh1", [t1], [t2], w, s)[0]
        if np.isnan(lab):
            continue
        h = models.real_space_hamiltonian("ssh1", t1, t2, 12, "periodic", w, s)
        assert models.twisted_winding(h) == lab
        agree += 1
    assert agree > 30
