"""E13c extensions of the QWZ model: twisted boundaries (uniform gauge), on-site m disorder,
the boundary-twist Chern number, naming and generation."""

import numpy as np
import pytest

from sshgauge import dataset, gauges, models, naming

L = 4
TH = (np.pi / 2, np.pi / 3)


def bloch_energies(m, t, L_, theta=(0.0, 0.0)):
    k = 2 * np.pi * np.arange(L_) / L_
    kx, ky = np.meshgrid(k + theta[0] / L_, k + theta[1] / L_, indexing="ij")
    dn = np.sqrt(sum(c ** 2 for c in np.broadcast_arrays(*models.qwz_d(m, t, kx, ky))))
    return np.sort(np.concatenate([-dn.ravel(), dn.ravel()]))


def test_uniform_twist_spectrum_is_shifted_bloch():
    h = models.qwz_hamiltonian(0.9, 0.4, L, "twisted", TH)
    assert np.abs(h - h.conj().T).max() < 1e-14
    assert np.abs(np.linalg.eigvalsh(h) - bloch_energies(0.9, 0.4, L, TH)).max() < 1e-12


def test_uniform_and_boundary_twist_are_gauge_equivalent():
    hu = models.qwz_hamiltonian(0.9, 0.4, L, "twisted", TH, "uniform")
    hb = models.qwz_hamiltonian(0.9, 0.4, L, "twisted", TH, "boundary")
    i = np.arange(2 * L * L)
    x, y = (i // 2) % L, i // (2 * L)
    u = np.exp(1j * (TH[0] * x + TH[1] * y) / L)  # H_uniform = U^dagger H_boundary U
    assert np.abs(hu - (u.conj()[:, None] * hb * u[None, :])).max() < 1e-13


def test_uniform_twist_keeps_translations():
    h = models.qwz_hamiltonian(0.9, 0.4, L, "twisted", TH)
    for p in gauges.translation_permutations(L):
        assert np.abs(h[np.ix_(p, p)] - h).max() < 1e-14


def test_twisted_requires_theta():
    with pytest.raises(ValueError):
        models.qwz_hamiltonian(0.9, 0.4, L, "twisted")
    with pytest.raises(ValueError):
        models.qwz_hamiltonian(0.9, 0.4, L, "periodic", TH)


def test_onsite_disorder():
    w = models.disorder_pattern("qwz", L, np.random.default_rng(0))
    assert w.shape == (1, L * L) and np.abs(w).max() <= 0.5
    h = models.real_space_hamiltonian("qwz", 0.9, 0.4, L, "periodic", w, 0.7)
    h0 = models.qwz_hamiltonian(0.9, 0.4, L)
    diag = np.real(np.diag(h - h0))
    assert np.abs(diag[0::2] - 0.7 * w[0]).max() < 1e-14 and np.abs(diag[1::2] + 0.7 * w[0]).max() < 1e-14
    assert np.abs(h - h0 - np.diag(np.diag(h - h0))).max() == 0


@pytest.mark.parametrize("m,t", [(1.3, 0.6), (-1.3, 0.6), (0.4, 0.3), (-0.6, -1.2), (2.5, 0.5)])
def test_chern_twist_equals_clean_chern(m, t):
    c, gap = models.chern_twist(m, t, 6)
    assert c == models.chern(m, t) and gap > 0


def test_chern_twist_weak_disorder_keeps_label():
    w = models.disorder_pattern("qwz", 6, np.random.default_rng(1))
    assert models.chern_twist(1.3, 0.6, 6, 0.05 * w[0])[0] == 1.0


def test_naming():
    assert naming.base_name("qwz", boundary="twisted") == "qwz_L10_twisted_numpy_g81_th0p5_0p333333"
    assert naming.base_name("qwz", boundary="twisted", twist=(0.25, 0.5)) == "qwz_L10_twisted_numpy_g81_th0p25_0p5"
    assert naming.base_name("qwz", disorder=1, disorder_pattern="fresh") == "qwz_L10_periodic_numpy_g81_dis1_fresh_seed0"
    assert naming.base_name("qwz") == "qwz_L10_periodic_numpy_g81"


def test_generate_twisted_and_disordered(tmp_path):
    tw = dataset.generate(tmp_path / "tw", "qwz", L, 3, (-2, 2), "twisted", "numpy", 20, "complex128",
                          progress=False, twist=(0.5, 1 / 3))
    d = dataset.load(tw)
    assert d["metadata"]["twist"]["theta_over_pi"] == [0.5, 1 / 3]
    for i in range(len(d["params"])):
        h = dataset.hamiltonian(d, i)
        v, w = np.asarray(d["eigenvectors"][i]), d["eigenvalues"][i]
        assert np.abs(h @ v.T - v.T * w).max() < 1e-12
    pw = gauges.transform(d, "plane_wave", param=0)  # translations commute with the uniform twist
    assert pw.shape == d["eigenvectors"].shape
    dis = dataset.generate(tmp_path / "dis", "qwz", L, 3, (-2, 2), "periodic", "numpy", 20, "complex128",
                           progress=False, disorder=0.5, disorder_pattern="fresh", label_theta=4, jobs=1)
    e = dataset.load(dis)
    assert e["disorder"].shape == (9, 1, L * L) and "twist_gap" in e and "winding_clean" in e
    i = 4
    h = dataset.hamiltonian(e, i)
    v, w = np.asarray(e["eigenvectors"][i]), e["eigenvalues"][i]
    assert np.abs(h @ v.T - v.T * w).max() < 1e-12
    ok = np.isfinite(e["winding_exact"])
    assert np.isin(e["winding_exact"][ok], [-1, 0, 1]).all()
