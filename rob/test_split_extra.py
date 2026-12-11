import numpy as np

from rob import metrics
from rob.split_extra import split_null


def test_split_supplement_matches_recomputed_projectors_and_partition_null():
    rng = np.random.default_rng(71)
    n, l, k = 24, 3, 2
    labels = np.arange(n) % 3
    a, b = (rng.normal(size=(l, n, 2 * k + 10)) for _ in range(2))
    a[:, :, 1] = a[:, :, 0]
    ca, cb = (rng.integers(4, size=(l, n)) for _ in range(2))
    summary = split_null(a, b, ca, cb, labels, k=k, draws=19)
    sub = summary["joint"]
    actual = metrics.joint_containment(a, b, [k])[str(k)]
    assert summary["ranks"]["a"][str(k)] == 1
    rng = np.random.default_rng(0)
    for name, within in (("free", False), ("within_class", True)):
        p = [metrics._perm(labels, rng, within) for _ in range(19)]
        truth = [metrics.joint_containment(a, b[:, i], [k])[str(k)] for i in p]
        for direction, obs in sub["observed"].items():
            np.testing.assert_allclose(obs, actual[direction]["joint"], atol=1e-10)
            cal = metrics.calibrate(obs, [v[direction]["joint"] for v in truth])
            assert sub[name][direction]["p"] == cal["p"]
            np.testing.assert_allclose(sub[name][direction]["threshold95"], cal["threshold95"])
        for key, obs in summary["clusters"]["observed"].items():
            cal = metrics.calibrate(obs, [metrics.clustering_agreement(ca, cb[:, i])[key] for i in p])
            assert cal == summary["clusters"][name][key]
