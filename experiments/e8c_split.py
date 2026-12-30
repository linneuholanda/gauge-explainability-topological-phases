"""E8c helpers: block splits of the SSH-2 pool (grid blocks of b x b points held out whole).

block_train(sets, grid_index, b, r): training mask for round r; b = 1 is the point split of E8/E8b
(the same draw as e0_reproduce.py). For b > 1 the pool's b x b blocks (offset drawn per round) are assigned
to training at random until half the pool is reached.
"""
from __future__ import annotations

import numpy as np

SEED = 0


def block_train(sets: dict, grid_index: np.ndarray, b: int, r: int, seed: int = SEED):
    pool = np.flatnonzero(sets["pool"])
    n_train = int(round(0.5 * len(pool)))
    rng = np.random.default_rng([seed, r])
    m = np.zeros(len(sets["labels"]), bool)
    if b == 1:
        m[rng.choice(pool, n_train, replace=False)] = True
        return m, int(rng.integers(2**31))
    off = rng.integers(b, size=2)
    blk = ((grid_index[pool] + off) // b) @ np.array([1000, 1])
    ids = rng.permutation(np.unique(blk))
    count = 0
    for i in ids:
        sel = pool[blk == i]
        if count + len(sel) > n_train and count > 0.45 * len(pool):
            break
        m[sel] = True
        count += len(sel)
    return m, int(rng.integers(2**31))
