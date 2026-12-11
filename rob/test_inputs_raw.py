"""Regression checks for reference identity, train-only centering and raw comparisons."""

import numpy as np
from rob.inputs import probe_groups, recenter_site
from rob.raw import _site, _cross, spherical_kmeans


def test_groups():
    y = np.repeat(np.arange(10), 1000)
    dev = np.flatnonzero(np.tile(np.arange(1000) < 200, 10))
    groups = probe_groups(y, dev)
    all_ids = np.concatenate([v for parts in groups.values() for v in parts])
    assert len(np.unique(all_ids)) == len(all_ids) == 4800
    for fit, test in groups.values():
        np.testing.assert_array_equal(np.bincount(y[fit]), [200] * 10)
        np.testing.assert_array_equal(np.bincount(y[test]), [40] * 10)


def gram(x, n):
    z = x - x[:n].mean(0)
    r = np.linalg.norm(z, axis=1)
    return z @ z.T / r[:, None] / r[None, :], r


def test_train_centering():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(256, 50)) + rng.normal(size=(1, 50)) * 4
    c, r = gram(x, 200)
    train, test = rng.permutation(200)[:100], np.arange(200, 256)
    ct, ce = recenter_site(c.astype("f4"), r, train, test)
    direct, _ = gram(x[np.r_[train, test]], len(train))
    np.testing.assert_allclose(np.vstack([ct, ce]), direct[:, : len(train)], atol=4e-7)


def test_raw_rotation():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(120, 15))
    q = np.linalg.qr(rng.normal(size=(15, 15)))[0]
    c, r = gram(x, 100)
    d, s = gram(x @ q, 100)
    train, test = np.arange(60), np.arange(60, 120)
    a, b = _site(c, r, train, test, 42), _site(d, s, train, test, 42)
    vals = _cross(a, b, np.arange(60), np.arange(60))
    for value in vals.values():
        np.testing.assert_allclose(value, 1, atol=1e-7)
    null = _cross(a, b, rng.permutation(60), rng.permutation(60))
    assert null["procrustes"] < 0.3 and null["rsa"] < 0.3 and null["svcca_heldout"] < 0.3


def test_spheres():
    rng = np.random.default_rng(12)
    truth = np.repeat(np.arange(3), 20)
    x = np.eye(3)[truth] + rng.normal(scale=0.05, size=(60, 3))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    c = x @ x.T
    groups = spherical_kmeans(c[::2, ::2], c[1::2, ::2], clusters=3)
    np.testing.assert_array_equal(groups[:, None] == groups, truth[1::2, None] == truth[1::2])
