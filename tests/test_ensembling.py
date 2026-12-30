"""Splits: the paper's test-set size, whole eigenvector sets (rays) on each side."""

from dataclasses import replace

import numpy as np
import pytest

from sshgauge import ensembling, models


def grid_data(model, points=81):
    t = np.linspace(-2, 2, points)
    t1, t2 = (a.ravel() for a in np.meshgrid(t, t, indexing="ij"))
    return {"metadata": {"model": model},
            "params": np.stack([t1, t2], axis=1),
            "winding_exact": models.winding_exact(model, t1, t2),
            "winding_numeric": models.winding_numeric(model, t1, t2, 100)}


@pytest.mark.parametrize("model", ["ssh1", "ssh2"])
def test_default_split(model):
    data = grid_data(model)
    s = ensembling.split_sets(data, ensembling.PAPER[model])
    paper = ensembling.PAPER_SPLIT[model]["test"]
    assert abs(s["test"].sum() - paper) <= 0.1 * paper  # whole levels: closest cut
    assert not np.any(s["test"] & s["pool"])
    assert not np.any((s["test"] | s["pool"]) & s["gapless"])
    assert np.all(s["test"] | s["pool"] | s["gapless"])
    assert s["test_gap_max"] < s["pool_gap_min"]


def test_rays_share_eigenvectors_and_never_straddle():
    data = grid_data("ssh1")
    s = ensembling.split_sets(data, ensembling.PAPER["ssh1"])
    g = s["groups"]
    assert len(np.unique(g[~s["gapless"]])) == 1958
    assert not np.intersect1d(g[s["test"]], g[s["pool"]]).size
    # same ray: proportional Hamiltonians, hence the same eigenvectors
    i = np.flatnonzero(np.all(np.isclose(data["params"], [-1.5, -1.35]), axis=1))[0]
    j = np.flatnonzero(np.all(np.isclose(data["params"], [2.0, 1.8]), axis=1))[0]
    assert g[i] == g[j]
    assert np.allclose(models.real_space_hamiltonian("ssh1", 2.0, 1.8, 6),
                       -4 / 3 * models.real_space_hamiltonian("ssh1", -1.5, -1.35, 6))
    tr, va = ensembling.group_split(g, np.flatnonzero(s["pool"]), [500, 1000], np.random.default_rng(0))
    assert not np.intersect1d(g[tr], g[va]).size
    assert abs(len(tr) - 500) < 60 and abs(len(va) - 1000) < 60


def test_suffixes():
    ref = ensembling.PAPER["ssh1"]
    assert ensembling.protocol_suffix(ref, "ssh1") == ""
    assert ensembling.protocol_suffix(replace(ref, test_rule="winding"), "ssh1") == "_winding"
    assert ensembling.protocol_suffix(replace(ref, test_rule="gap", group="point"), "ssh1") == "_gap_grouppoint"
    assert ensembling.protocol_suffix(replace(ref, transforms="original-code"), "ssh1") == "_codetransforms"


def test_winding_rule_kept():
    data = grid_data("ssh1")
    p = replace(ensembling.PAPER["ssh1"], test_rule="winding", group="point")
    assert ensembling.split_sets(data, p)["test"].sum() == 144


def test_relative_gap_scale_invariant():
    assert np.isclose(models.relative_gap("ssh1", 0.5, 1.5), 0.5)
    assert np.isclose(models.relative_gap("ssh1", -1.0, 3.0), 0.5)


def test_margin_rule_equals_relgap_without_disorder():
    data = grid_data("ssh1")
    a = ensembling.split_sets(data, ensembling.PAPER["ssh1"])
    b = ensembling.split_sets(data, replace(ensembling.PAPER["ssh1"], test_rule="margin"))
    assert np.array_equal(a["test"], b["test"]) and np.array_equal(a["pool"], b["pool"])
