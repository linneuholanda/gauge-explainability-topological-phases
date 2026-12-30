"""Standard dataset names."""

import numpy as np

from sshgauge import naming


def test_base_names():
    assert naming.base_name() == "ssh1_L50_periodic_numpy_g81"
    assert naming.base_name("ssh2", 110, "open", "evr") == "ssh2_L110_open_evr_g81"
    assert (naming.base_name(grid_points=41, t_min=-1, t_max=1.5, dtype="float32")
            == "ssh1_L50_periodic_numpy_g41_tm1to1p5_f32")


def test_derived_names():
    base = "ssh1_L50_periodic_numpy_g81"
    assert naming.derived_name(base, "random_rotation", seed=0) == base + "__random_rotation_seed0"
    assert naming.derived_name(base, "parity", param=10) == base + "__parity_cell10"
    assert naming.derived_name(base, "anchor", param=0) == base + "__anchor_site0"
    assert naming.derived_name(base, "shift", param=7) == base + "__shift_cells7"
    assert (naming.derived_name(base, "random_shift", seed=2, sample=0.2, sample_seed=1)
            == base + "__random_shift_seed2_sample0p2_sampleseed1")
    a = naming.derived_name(base, "parity", param=1, indices=np.array([1, 2, 3]))
    b = naming.derived_name(base, "parity", param=1, indices=np.array([1, 2, 4]))
    assert a.startswith(base + "__parity_cell1_idx") and a != b
    chained = naming.derived_name(base + "__random_rotation_seed0", "anchor", param=0)
    assert chained == base + "__random_rotation_seed0__anchor_site0"


def test_path():
    assert naming.path() == naming.DATA_DIR / "ssh1_L50_periodic_numpy_g81"
    assert (naming.path("parity", param=10, model="ssh2", n_cells=110).name
            == "ssh2_L110_periodic_numpy_g81__parity_cell10")


def test_disorder_names():
    base = "ssh1_L50_periodic_numpy_g81"
    assert naming.base_name(disorder=1e-3) == base + "_dis0p001_fixed_seed0"
    assert (naming.base_name(disorder=1e-5, disorder_pattern="fresh", disorder_seed=2)
            == base + "_dis1em05_fresh_seed2")
    assert naming.base_name(disorder=1e-3, disorder_roll=7) == base + "_dis0p001_fixed_seed0_roll7"
    assert naming.base_name(disorder_roll=7) == base  # no disorder: other options ignored
