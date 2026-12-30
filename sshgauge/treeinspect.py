"""Inspect fitted scikit-learn decision trees: splits, levels, paths.

The trees of the protocol are sklearn DecisionTreeClassifier (criterion "entropy",
all features considered at every split). Facts that matter when reading them:

* ties: the features are visited in a random order set by random_state and the
  first best split wins, so among equally good features (e.g. translation-invariant
  inputs) the choice is random, not physical;
* inputs are cast to float32 inside sklearn; thresholds are midpoints between
  adjacent training values;
* feature_importances_ (the paper's signature) is the impurity decrease (MDI),
  weighted by the samples reaching each node.

Functions take a fitted DecisionTreeClassifier, or the trees of a forest one by one.
"""

from __future__ import annotations

from collections import Counter

import numpy as np


def site_label(j: int) -> str:
    """Name of X feature j in the site order A_0, B_0, A_1, B_1, ..."""
    return f"{'AB'[j % 2]}_{j // 2}"


def node_depths(clf) -> np.ndarray:
    t = clf.tree_
    depth = np.zeros(t.node_count, int)
    for n in range(t.node_count):  # children always have larger ids than their parent
        for c in (t.children_left[n], t.children_right[n]):
            if c != -1:
                depth[c] = depth[n] + 1
    return depth


def splits(clf, names=None) -> list[dict]:
    """Every internal node: id, depth, feature (and name), threshold, samples, class fractions."""
    t = clf.tree_
    depth = node_depths(clf)
    out = []
    for n in range(t.node_count):
        if t.children_left[n] == -1:
            continue
        v = t.value[n].ravel()
        f = int(t.feature[n])
        out.append({"node": n, "depth": int(depth[n]), "feature": f,
                    "name": names(f) if callable(names) else (names[f] if names is not None else None),
                    "threshold": float(t.threshold[n]), "samples": int(t.n_node_samples[n]),
                    "class_fractions": (v / v.sum()).round(4).tolist()})
    return out


def summary(clf, levels: int = 3) -> dict:
    """Leaves, depth, and the features used in the first `levels` levels."""
    t = clf.tree_
    depth = node_depths(clf)
    internal = t.children_left != -1
    return {"leaves": int(t.n_leaves), "depth": int(t.max_depth), "nodes": int(t.node_count),
            "features_by_level": [sorted(int(f) for f in t.feature[internal & (depth == d)]) for d in range(levels)]}


def top_features(trees, levels: int = 3, names=None, top: int = 10) -> list[tuple]:
    """Most frequent features in the first `levels` levels over many trees: (feature, name, count, share)."""
    cnt = Counter()
    for clf in trees:
        for lev in summary(clf, levels)["features_by_level"]:
            cnt.update(lev)
    total = sum(cnt.values())
    return [(f, names(f) if callable(names) else None, c, round(c / total, 4)) for f, c in cnt.most_common(top)]


def path(clf, x: np.ndarray, names=None) -> list[dict]:
    """Route of one input x (1-D) through the tree, ending with the leaf's class fractions."""
    t = clf.tree_
    x = np.asarray(x, np.float32)
    n, out = 0, []
    while t.children_left[n] != -1:
        f, thr = int(t.feature[n]), float(t.threshold[n])
        left = bool(x[f] <= thr)
        out.append({"node": n, "feature": f, "name": names(f) if callable(names) else None,
                    "value": float(x[f]), "threshold": thr, "left": left})
        n = t.children_left[n] if left else t.children_right[n]
    v = t.value[n].ravel()
    out.append({"leaf": n, "class_fractions": (v / v.sum()).round(4).tolist()})
    return out
