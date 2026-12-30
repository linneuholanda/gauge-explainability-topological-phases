"""QWZ Chern insulator: conventions (paper Sec. VII), labels, complex gauges, datasets."""

import numpy as np
import pytest

from sshgauge import dataset, ensembling, features, gauges, models, naming

L = 6
POINTS = [(0.7, 0.4), (-1.3, 0.8), (2.5, -0.5), (0.0, 0.4), (0.7, 0.0), (0.7, 1.0), (0.0, 0.0),
          (1.4, 0.4)]  # generic, C = -1, trivial, the four degeneracy-doubling lines, gapless


def solve(m, t, driver="numpy", n=L):
    h = models.qwz_hamiltonian(m, t, n)
    w, v = dataset.eigh(h, driver)
    return h, w[::-1], v[:, ::-1].T


def apply(gauge, vals, vecs, seed=0, param=0, n=L):
    return gauges.gauge_one(vals, vecs, gauge, n_cells=n, rng=np.random.default_rng(seed), param=param)


def momentum(v, n=L):
    """(qx, qy) of a plane wave, from <v|T v>."""
    px, py = gauges.translation_permutations(n)
    return [int(np.rint(np.angle(np.vdot(v, v[p])) * n / (2 * np.pi))) % n for p in (px, py)]


def test_hopping_convention():
    h = models.qwz_hamiltonian(0.3, 0.6, 4)
    sx, sy, sz = models.SX, models.SY, models.SZ
    r, rx, ry = 2 * (1 + 4 * 2), 2 * (2 + 4 * 2), 2 * (1 + 4 * 3)  # sites (1, 2), (2, 2), (1, 3)
    assert np.allclose(h[r:r + 2, r:r + 2], 0.3 * sz)
    assert np.allclose(h[r:r + 2, rx:rx + 2], (sz - 1j * sx) / 2)
    assert np.allclose(h[r:r + 2, ry:ry + 2], (0.6 * sz - 1j * sy) / 2)
    assert np.allclose(h, h.conj().T)
    w = 2 * (3 + 4 * 2)  # (3, 2) -> (0, 2) wraps; open boundaries drop it
    assert np.allclose(h[w:w + 2, 2 * 8:2 * 8 + 2], (sz - 1j * sx) / 2)
    assert not models.qwz_hamiltonian(0.3, 0.6, 4, "open")[w:w + 2, 16:18].any()
    assert models.n_sites("qwz", 4) == 32 and models.n_sites("ssh1", 4) == 8


def test_spectrum_is_bloch_bands():
    m, t = 0.7, 0.4
    k = 2 * np.pi * np.arange(L) / L
    kx, ky = np.meshgrid(k, k, indexing="ij")
    d = np.sqrt(sum(c ** 2 for c in np.broadcast_arrays(*models.qwz_d(m, t, kx, ky))))
    assert np.allclose(np.linalg.eigvalsh(models.qwz_hamiltonian(m, t, L)),
                       np.sort(np.concatenate([-d.ravel(), d.ravel()])), atol=1e-12)


def test_symmetry_maps_flip_chern():
    """H(-m, t) = -S H S and H(m, -t) = S_y I H* I S_y (paper Sec. VII and the split rule of Sec. II A)."""
    m, t = 0.7, 0.4
    x = np.repeat(np.arange(L * L) % L, 2)
    y = np.repeat(np.arange(L * L) // L, 2)
    s, sy = np.diag((-1.0) ** (x + y)), np.diag((-1.0) ** y)
    inv = np.eye(2 * L * L)[[2 * ((-a) % L + L * ((-b) % L)) + o for b in range(L) for a in range(L) for o in (0, 1)]]
    h = models.qwz_hamiltonian(m, t, L)
    assert np.abs(models.qwz_hamiltonian(-m, t, L) + s @ h @ s).max() < 1e-14
    assert np.abs(models.qwz_hamiltonian(m, -t, L) - sy @ inv @ h.conj() @ inv @ sy).max() < 1e-14
    assert models.chern(m, t) == -models.chern(-m, t) == -models.chern(m, -t) == 1


def test_chern_labels():
    assert models.chern(1.0, 0.5) == 1 and models.chern(-1.0, 0.5) == -1
    assert models.chern(1.0, -0.5) == -1 and models.chern(2.5, 0.5) == 0 and models.chern(0.3, 0.5) == 0
    assert models.chern(1.0, 1.0) == 1  # isotropic: 0 < |m| < 2
    assert np.isnan(models.chern(1.5, 0.5)) and np.isnan(models.chern(-0.5, 0.5))  # |m| = |1 +- t|
    assert np.array_equal(models.winding_exact("qwz", 1.0, 0.5), models.chern(1.0, 0.5))


def test_lattice_chern_matches_rule():
    rng = np.random.default_rng(0)
    m, t = rng.uniform(-3, 3, 300), rng.uniform(-2, 2, 300)
    c = models.chern(m, t)
    assert np.array_equal(models.winding_numeric("qwz", m, t, 40), c, equal_nan=True)
    assert np.isnan(models.chern_lattice(1.5, 0.5, 10))  # gap closes at a TRIM, on every even grid


def test_class_fractions_on_paper_grid():
    """81 x 81 on [-3, 3] x [-2, 2]: C = -1 / 0 / +1 fractions 0.248 / 0.504 / 0.248 (T7 (f))."""
    prm, _ = dataset.parameter_grid(81, -2, 2, first=(-3, 3))
    c = models.chern(prm[:, 0], prm[:, 1])
    ok = np.isfinite(c)
    assert np.allclose([np.mean(c[ok] == v) for v in (-1, 0, 1)], [0.248, 0.504, 0.248], atol=5e-4)
    assert np.allclose(prm[[0, 80, 81]], [[-3, -2], [-3, 2], [-2.925, -2]])


def test_gaps():
    assert models.bulk_gap("qwz", 1.5, 0.5) < 1e-12
    assert np.isclose(models.bulk_gap("qwz", 3.0, 0.5), 1.5)  # min at the TRIM (pi, pi): |3 - 1 - 0.5|
    g = models.relative_gap("qwz", np.array([0.7, 1.5]), np.array([0.4, 0.5]))
    assert 0 < g[0] < 1 and g[1] < 1e-12


def test_degenerate_blocks_at_l10():
    """Per band 16, 16, 4 subspaces of dimension 4, 2, 1 (T7 (c)); doubled on m = 0."""
    w = np.linalg.eigvalsh(models.qwz_hamiltonian(0.7, 0.4, 10))
    sizes = np.diff([b.start for b in gauges.degenerate_blocks(w, 1e-8)] + [len(w)])
    assert dict(zip(*np.unique(sizes, return_counts=True))) == {1: 8, 2: 32, 4: 32}
    w0 = np.linalg.eigvalsh(models.qwz_hamiltonian(0.0, 0.4, 10))
    assert np.diff([b.start for b in gauges.degenerate_blocks(w0, 1e-8)] + [len(w0)]).max() == 8
    for mt in ((1.2, -1.2), (0.6, 0.6)):  # |m| = |t|: the ky = 0 (or pi) row of each band is flat at |E| = 1
        w1 = np.linalg.eigvalsh(models.qwz_hamiltonian(*mt, 10))
        sizes = np.diff([b.start for b in gauges.degenerate_blocks(w1, 1e-8)] + [len(w1)])
        assert dict(zip(*np.unique(sizes, return_counts=True))) == {1: 4, 2: 24, 4: 32, 10: 2}
        assert np.allclose(np.abs(w1[np.abs(np.abs(w1) - 1) < 1e-8]), 1) and np.sum(np.abs(np.abs(w1) - 1) < 1e-8) >= 20


@pytest.mark.parametrize("gauge", gauges.supported("qwz"))
@pytest.mark.parametrize("point", POINTS)
def test_valid_eigenbasis(gauge, point):
    h, w, v = solve(*point)
    u = apply(gauge, w, v, param=3)
    assert u.dtype == np.complex128
    assert np.abs(u @ h.T - w[:, None] * u).max() < 1e-10
    assert np.abs(u @ u.conj().T - np.eye(len(u))).max() < 1e-10
    for b in gauges.degenerate_blocks(w, 1e-8):
        assert np.allclose(u[b].T @ u[b].conj(), v[b].T @ v[b].conj(), atol=1e-10)


def test_unsupported_gauges_refused(tmp_path):
    d = dataset.load(dataset.generate(tmp_path / "q", "qwz", 3, 3, (-2.0, 2.0), "periodic", "numpy", 10,
                                      "complex128", progress=False))
    for g in ("shift", "random_shift", "parity"):
        with pytest.raises(ValueError, match="not defined for model"):
            gauges.transform(d, g, seed=0)
    with pytest.raises(ValueError, match="needs complex"):
        apply("random_phase", np.zeros(2), np.eye(2))


@pytest.mark.parametrize("gauge", ["random_phase", "random_rotation"])
def test_random_gauges_are_complex_and_reproducible(gauge):
    _, w, v = solve(0.7, 0.4)
    a, b = apply(gauge, w, v, seed=5), apply(gauge, w, v, seed=5)
    assert np.array_equal(a, b) and not np.array_equal(a, apply(gauge, w, v, seed=6))
    if gauge == "random_rotation":  # U(d), not O(d): mixes with complex coefficients
        blk = next(b for b in gauges.degenerate_blocks(w, 1e-8) if b.stop - b.start == 4)
        coef = a[blk].conj() @ v[blk].T
        assert np.abs(coef.imag).max() > 0.1


@pytest.mark.parametrize("gauge,param", [("plane_wave", 0), ("plane_wave", 7), ("anchor", 0), ("anchor", 5)])
@pytest.mark.parametrize("point", POINTS)
def test_complete_gauges_ignore_input_basis(gauge, param, point):
    _, w, v = solve(*point)
    ref = apply(gauge, w, v, param=param)
    for seed in range(3):
        scrambled = apply("random_rotation", w, apply("random_phase", w, v, seed=seed + 10), seed=seed)
        assert np.allclose(apply(gauge, w, scrambled, param=param), ref, atol=1e-8)
    for driver in ("ev", "evr", "evx"):
        _, w2, v2 = solve(*point, driver=driver)
        assert np.allclose(apply(gauge, w2, v2, param=param), ref, atol=1e-8)


@pytest.mark.parametrize("point", POINTS[:-1])  # gapped points: every state is a plane wave
def test_plane_wave_gauge(point):
    """Plane waves e^{ik.r} u / L, real positive at the anchor (or the next site where it vanishes)."""
    _, w, v = solve(*point)
    u = apply("plane_wave", w, v, param=0)
    px, py = gauges.translation_permutations(L)
    for row in u:
        qx, qy = momentum(row)
        assert np.allclose(row[px], np.exp(2j * np.pi * qx / L) * row, atol=1e-10)
        assert np.allclose(row[py], np.exp(2j * np.pi * qy / L) * row, atol=1e-10)
        first = row[0] if abs(row[0]) > 1e-6 else row[1]
        assert abs(first.imag) < 1e-12 and first.real > 0
    for b in gauges.degenerate_blocks(w, 1e-8):  # rows ordered by (qx, qy) within a block
        q = [tuple(momentum(r)) for r in u[b]]
        assert q == sorted(q) and len(set(q)) == len(q)
    # moving the anchor site by s = (2, 1) multiplies each plane wave by e^{-i k.s}
    moved = apply("plane_wave", w, v, param=2 * (2 + L * 1))
    for a, b in zip(u, moved):
        qx, qy = momentum(a)
        if abs(a[0]) > 1e-6:
            assert np.allclose(b, np.exp(-2j * np.pi * (2 * qx + qy) / L) * a, atol=1e-10)


def test_dataset_round_trip(tmp_path):
    out = dataset.generate(tmp_path / "q", "qwz", 4, 5, (-2.0, 2.0), "periodic", "numpy", 20,
                           "complex128", progress=False, m_range=(-3.0, 3.0))
    d = dataset.load(out)
    assert d["eigenvectors"].shape == (25, 32, 32) and d["eigenvectors"].dtype == np.complex128
    assert d["eigenvalues"].dtype == np.float64
    assert np.allclose(d["params"][:6], [[-3, -2], [-3, -1], [-3, 0], [-3, 1], [-3, 2], [-1.5, -2]])
    assert np.array_equal(d["winding_exact"], models.chern(*d["params"].T), equal_nan=True)
    assert d["metadata"]["n_sites"] == 32 and d["metadata"]["m_range"] == [-3.0, 3.0]
    check = gauges.verify(d)
    assert check["max_residual"] < 1e-12 and check["max_orthonormality_error"] < 1e-12
    pw = dataset.load(gauges.derive(out, tmp_path / "pw", "plane_wave", param=0, progress=False))
    assert gauges.verify(pw)["max_residual"] < 1e-12
    with pytest.raises(ValueError, match="real"):
        features.compute("X", d["eigenvectors"][0], "qwz")
    with pytest.raises(ValueError, match="does not fit"):
        dataset.generate(tmp_path / "bad", "qwz", 3, 3, (-2.0, 2.0), "periodic", "numpy", 10, progress=False)


def test_orbit_groups(tmp_path):
    d = dataset.load(dataset.generate(tmp_path / "q", "qwz", 3, 5, (-2.0, 2.0), "periodic", "numpy", 10,
                                      "complex128", progress=False))
    g = ensembling.eigenvector_groups(d, "orbit")
    prm = d["params"]
    for i in range(len(prm)):
        same = np.flatnonzero(g == g[i])
        assert np.allclose(np.abs(prm[same]), np.abs(prm[i]))
    assert len(np.unique(g)) == 9  # |m| in {0, 1.5, 3} x |t| in {0, 1, 2}


def test_names():
    assert naming.base_name("qwz") == "qwz_L10_periodic_numpy_g81"
    assert (naming.base_name("qwz", 8, grid_points=41, m_min=0, dtype="complex64")
            == "qwz_L8_periodic_numpy_g41_m0to3_c64")
    assert naming.base_name(m_min=0) == "ssh1_L50_periodic_numpy_g81"  # m range is QWZ only
    base = "qwz_L10_periodic_numpy_g81"
    assert naming.derived_name(base, "plane_wave", param=0) == base + "__plane_wave_site0"
    assert naming.derived_name(base, "random_phase", seed=1) == base + "__random_phase_seed1"
