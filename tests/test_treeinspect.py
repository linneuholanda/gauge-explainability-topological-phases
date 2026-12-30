import numpy as np
from sklearn.tree import DecisionTreeClassifier

from sshgauge import treeinspect


def _fit():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, size=(400, 4)).astype(np.float32)
    y = ((x[:, 2] > 0.1) & (x[:, 0] < 0.5)).astype(int)
    return DecisionTreeClassifier(criterion="entropy", random_state=0).fit(x, y), x


def test_site_label():
    assert [treeinspect.site_label(j) for j in (0, 1, 2, 99)] == ["A_0", "B_0", "A_1", "B_49"]


def test_splits_summary_and_path_agree_with_sklearn():
    clf, x = _fit()
    sp = treeinspect.splits(clf, treeinspect.site_label)
    assert sp[0]["depth"] == 0 and sp[0]["feature"] in (0, 2)
    assert len(sp) == clf.tree_.node_count - clf.tree_.n_leaves
    s = treeinspect.summary(clf, levels=2)
    assert s["leaves"] == clf.get_n_leaves() and s["depth"] == clf.get_depth()
    assert set(s["features_by_level"][0]) | set(s["features_by_level"][1]) <= {0, 2}
    for i in range(20):
        p = treeinspect.path(clf, x[i])
        assert p[-1]["leaf"] == clf.apply(x[i:i + 1])[0]
        assert int(np.argmax(p[-1]["class_fractions"])) == clf.predict(x[i:i + 1])[0]
    top = treeinspect.top_features([clf], levels=2)
    assert {f for f, *_ in top} <= {0, 2}
