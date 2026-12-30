"""Geometry of E13b (experiments/e13b_nets.py): fibre and horizontal base tangents on QWZ."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
torch = pytest.importorskip("torch")
import e13b_nets as nb  # noqa: E402

from sshgauge import models  # noqa: E402

LS, M, T = 4, 0.83, 0.37  # small lattice, generic point (no merged blocks; checked below)


def eig(m, t):
    w, v = np.linalg.eigh(models.qwz_hamiltonian(m, t, LS))
    return w[::-1], v[:, ::-1].T  # descending, rows (as the datasets)


def test_point_is_generic():
    """Every block is one mirror orbit: cos kx and cos ky are scalars on it (0.7, 0.4 is not)."""
    from sshgauge import gauges
    w, v = eig(M, T)
    blk = nb.blocks_of(w)
    for p in gauges.translation_permutations(LS):
        for b in np.unique(blk):
            s = v[blk == b]
            c = s.conj() @ s[:, p].T
            c = (c + c.conj().T) / 2
            assert np.abs(c - np.trace(c) / len(s) * np.eye(len(s))).max() < 1e-12


def test_dH_exact():
    dm, dt = nb.dH(LS)
    h = models.qwz_hamiltonian(M, T, LS)
    assert np.abs(h - (models.qwz_hamiltonian(0, 0, LS) + M * dm + T * dt)).max() < 1e-14


def test_fibre_orthonormal_and_gradient_of_invariant_is_horizontal():
    w, v = eig(M, T)
    dhs = nb.dH(LS)
    sz = np.kron(np.eye(LS * LS), models.SZ)  # translation invariant: <sigma_z> is constant on each block
    for e in range(len(w)):
        qf, qb = nb.tangent_bases(w, v, e, dhs)
        d = np.sum(nb.blocks_of(w) == nb.blocks_of(w)[e])
        assert len(qf) == 2 * d - 1 and len(qb) <= 2
        q = np.vstack([qf, qb])
        assert np.abs(q @ q.T - np.eye(len(q))).max() < 1e-10
        if d > 1:
            assert len(qb) >= 1  # rank 1 where m and t both move only d_z (kx in {0, pi})
        g = nb.real_embed(2 * (sz @ v[e]))  # gradient of psi^dag A psi in (Re, Im)
        assert np.abs(qf @ g).max() < 1e-10


def test_base_tangent_matches_projector_derivative():
    w, v = eig(M, T)
    dm, dt = nb.dH(LS)
    blk = nb.blocks_of(w)
    eps = 1e-6
    for mu, (a, step) in enumerate([(dm, (eps, 0)), (dt, (0, eps))]):
        vp = eig(M + step[0], T + step[1])[1]
        vn = eig(M - step[0], T - step[1])[1]
        for b in np.unique(blk)[:6]:
            sel = blk == b
            num = (vp[sel].T @ vp[sel].conj() - vn[sel].T @ vn[sel].conj()) / (2 * eps)
            out = ~sel
            ana = np.zeros_like(num)
            for e in np.flatnonzero(sel):
                coef = (v[out].conj() @ (a @ v[e])) / (w[e] - w[out])
                bvec = coef @ v[out]
                ana += np.outer(bvec, v[e].conj()) + np.outer(v[e], bvec.conj())
            assert np.abs(num - ana).max() < 1e-6
