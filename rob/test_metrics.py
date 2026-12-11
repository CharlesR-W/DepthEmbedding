"""Small cases with known answers for the stage-one comparisons."""

import numpy as np
from scipy.linalg import expm
from rob import metrics as m


def test_rotation_and_heldout_null():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(4, 160, 6))
    r = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    b = a @ r
    labels = np.arange(160) % 4
    result = m.compare(a, b, labels, k=6, draws=19)
    for metric in (
        "fractional_overlap",
        "dtw_overlap",
        "dtw_jaccard",
        "rotation_cosine",
        "rotation_displacement",
    ):
        np.testing.assert_allclose(result["observed"][metric], 1, atol=1e-8)
        assert result["free"][metric]["p"] == 0.05
    sh = m.seed_calibration(a, b[:, rng.permutation(160)], labels, k=6, draws=19)
    assert abs(sh["observed"]) < 0.2
    primary = m.seed_calibration(a, b, labels, k=6, draws=19)
    assert abs(primary["free"]["calibrated"] - result["free"]["rotation_cosine"]["calibrated"]) < 1e-8


def test_unequal_slice_rank_and_fitted_site():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(3, 200, 4))
    a[0, :, 2:] = 0
    q = np.linalg.qr(rng.normal(size=(3, 4, 4)))[0]
    b = a @ q
    score = m.compare(a, b, np.arange(200) % 2, k=4, draws=0)
    assert score["sites"]["dtw"]["rank_a"] == [2, 4, 4]
    assert score["observed"]["site_rotation_cosine"] > 0.999999
    assert score["observed"]["rotation_cosine"] < 0.95
    np.testing.assert_allclose(m.k_curve(a, b, [4])["4"]["overlap"], 1, atol=1e-8)


def test_full_heat_against_dense_exponential():
    l, n = 4, 9
    # Symmetric lazy circulants with three different off-diagonal probabilities.
    p = np.roll(np.eye(n), 1, axis=1)
    c = np.linspace(0.2, 0.5, l)
    t = 2.3
    walks = np.array([np.eye(n) * (1 - d) + (p + p.T) * d / 2 for d in c])
    hs = m.heat_sketch(walks, c, t, grid_size=3, n_vectors=7, seed=29)
    z = 2.0 * np.random.default_rng(29).integers(2, size=(3, n, 7), dtype=np.int8) - 1.0
    sites = [0, 2, 3]
    rhs = np.zeros((l, n, 7))
    rhs[sites] = z - z.mean(1, keepdims=True)
    diff = np.diff(np.eye(l), axis=0)
    joint = t * np.kron(diff.T @ diff, np.eye(n))
    for i in range(l):
        ii = slice(n * i, n * (i + 1))
        joint[ii, ii] += (np.eye(n) - walks[i]) / c[i]
    for i, tau in enumerate(m.HEAT_TIMES):
        expected = (expm(-tau * joint) @ rhs.reshape(l * n, -1)).reshape(l, n, -1)[sites]
        np.testing.assert_allclose(hs[i], expected, rtol=1e-6, atol=1e-8)
    summary = m.heat_agreement(hs, hs)
    for row in summary.values():
        np.testing.assert_allclose([row["cosine"], row["mc_se"]], [1, 0], atol=1e-8)


def test_cluster_and_size_preserving_partition():
    rng = np.random.default_rng(32)
    g = rng.normal(size=(3, 90, 5))
    g -= g.mean(1, keepdims=True)
    g = np.linalg.qr(g.reshape(-1, 5))[0].reshape(g.shape)
    lab, stats = m.fit_clusters(g, g[:, :10], np.linspace(0.2, 1.0, 5), 0.5, n_clusters=4, draws=19)
    assert lab.shape == (3, 10) and sum(stats["size"]) == 270
    assert stats["size_calibration"]["p"] == 0.05
    for v in m.clustering_agreement(lab, (lab + 3) % 4).values():
        assert abs(v - 1) < 1e-8


def test_heat_column_bank_and_conjugation_against_exact_permutations():
    rng = np.random.default_rng(83)
    n, l = 24, 3
    labels = np.arange(n) % 3

    # A strictly symmetric stochastic lazy walk with image-dependent geometry.
    def chain():
        ls = []
        for _ in range(l):
            perm = rng.permutation(n)
            p = np.eye(n)[perm]
            ls.append(0.5 * np.eye(n) + 0.25 * (p + p.T))
        return np.stack(ls)

    a, b = chain(), chain()
    c = np.array([0.3, 0.4, 0.5])
    t = 0.8
    held, src = m.heat_banks(labels, 2, 0)
    tau = (1.0,)
    ca = m.heat_columns(a, c, t, labels, grid_size=l, taus=tau)
    cb = m.heat_columns(b, c, t, labels, grid_size=l, taus=tau)

    def exact(walks):
        lap = np.kron(np.diff(np.eye(l), axis=0).T @ np.diff(np.eye(l), axis=0), t * np.eye(n))
        for i in range(l):
            k = slice(i * n, (i + 1) * n)
            lap[k, k] += (np.eye(n) - walks[i]) / c[i]
        h = expm(-lap) @ np.kron(np.eye(l), np.eye(n) - np.ones((n, n)) / n)
        h = h.reshape(l, n, l, n)[:, held, :, :][:, :, :, held].transpose(0, 1, 3, 2)
        return h

    ha, hb = exact(a), exact(b)
    np.testing.assert_allclose(ca[0], ha[:, :, src, :], atol=2e-8)
    np.testing.assert_allclose(cb[0], hb[:, :, src, :], atol=2e-8)
    observed = m.heat_column_null(ca, cb, labels, taus=tau, draws=39)["times"]["1.0"]
    np.testing.assert_allclose(observed["cosine"], m._cosine(ha[:, :, src], hb[:, :, src]), atol=1e-7)
    prng = np.random.default_rng(0)
    rest = np.setdiff1d(np.arange(len(held)), src)
    for name, within in [("free", False), ("within_class", True)]:
        null = []
        for _ in range(39):
            p = np.arange(len(held))
            for group in (src, rest):
                p[group] = group[m._perm(labels[held[group]], prng, within)]
            null.append(m._cosine(ha[:, :, src], hb[:, p][:, :, p[src]]))
        target = m.calibrate(m._cosine(ha[:, :, src], hb[:, :, src]), null)
        np.testing.assert_allclose(observed[name]["threshold95"], target["threshold95"], atol=1e-7)
        np.testing.assert_allclose(observed[name]["p"], target["p"])


def test_k_curve_joint_null_and_familywise_p():
    rng = np.random.default_rng(51)
    a = rng.normal(size=(3, 48, 8))
    b = rng.normal(size=(4, 48, 8))
    a[1, :, 1] = a[1, :, 0]
    b[2, :, 1] = 0
    labels = np.arange(48) % 3
    ks = (2, 4, 8)
    obs = m.k_curve(a, b, ks, labels=labels, draws=19, seed=1)
    prng = np.random.default_rng(1)
    for name, within in [("free", False), ("within_class", True)]:
        slow = [m.k_curve(a, b[:, m._perm(labels, prng, within)], ks) for _ in range(19)]
        for k in map(str, ks):
            null = [r[k]["overlap"] for r in slow]
            p = m.calibrate(obs[k]["overlap"], null)
            np.testing.assert_allclose(p["threshold95"], obs[k][name]["threshold95"], atol=1e-6)
            assert p["p"] == obs[k][name]["p"]
            top = np.array([max(t["excess"] for t in r.values()) for r in slow])
            assert obs[k][name]["p_fwer_excess"] == (1 + (top >= obs[k]["excess"]).sum()) / 20


def test_joint_containment_uses_same_image_permutation_through_depth():
    from itertools import permutations

    rng = np.random.default_rng(441)
    a = rng.normal(size=(3, 5, 4))
    b = rng.normal(size=(3, 5, 4))
    a[2] = a[0] * 2
    b[2] = b[0] * 3

    def basis(x):
        x = x - x.mean(1, keepdims=True)
        return np.linalg.qr(x.reshape(-1, 2))[0]

    u, v = basis(a[:, :, :2]), basis(b[:, :, :2])
    null = [np.sum((u.T @ v.reshape(3, 5, 2)[:, p].reshape(-1, 2)) ** 2) / 2 for p in permutations(range(5))]
    res = m.joint_containment(a, b, ks=(2,))["2"]
    np.testing.assert_allclose(res["a_in_b"]["chance"], np.mean(null), rtol=1e-10)
    np.testing.assert_allclose(res["a_in_b"]["joint"], null[0], rtol=1e-10)
    assert res["a_in_wide_b"] is None
    a = rng.normal(size=(3, 30, 16))
    b = rng.normal(size=(3, 30, 16))
    b[:, :, 6:8] = a[:, :, :2]
    wide = m.joint_containment(a, b, ks=(2,))["2"]["a_in_wide_b"]
    np.testing.assert_allclose(wide["joint"], 1.0, atol=1e-10)
    np.testing.assert_allclose(wide["per_site"], 1.0, atol=1e-10)
