"""Small references for the exact graph, slice Nyström replay and coupling limits."""

import numpy as np
import pytest

import spacetime
from opt import sparse_core
from rob import affinity
from rob.coupling import _avg, _modes, _site_data
from rob.operators import fit
from xp import dm


@pytest.fixture
def grams():
    x = np.random.default_rng(51).normal(size=(3, 110, 17))
    x /= np.linalg.norm(x, axis=2, keepdims=True)
    return x @ x.transpose(0, 2, 1)


def test_mainline_and_path_nulls(grams):
    baseline = fit(grams, k=5)
    p = np.stack([dm.knn_kernel(g, 15)["P"] for g in grams])
    truth = dm.joint_modes(p, k=5)
    np.testing.assert_allclose(baseline["vals"], truth["vals"], atol=1e-8)
    np.testing.assert_allclose(baseline["tstar"], truth["tstar"], atol=1e-8)
    r = baseline["vecs"].reshape(-1, 5).T @ truth["vecs"].reshape(-1, 5)
    np.testing.assert_allclose(np.linalg.svd(r, compute_uv=False), 1, atol=1e-8)
    for variant in ("links", "sites"):
        out = fit(grams, k=5, shuffle=variant, seed=7)
        ix = out["site_order"]
        perms = out["train_order"]
        # Reconstruct the actual operator from the original walks and the saved
        # permutations. Check modes are returned in physical image/site order.
        ps = np.stack([w[np.ix_(q, q)] for w, q in zip(p, perms)])[ix]
        vec = np.stack([v[q] for v, q in zip(out["vecs"], perms)])[ix]
        res = spacetime.residual((ps + np.eye(ps.shape[1])) / 2, out["c"][ix], out["t"], out["vals"], vec)
        assert np.max(res) < 1e-8


@pytest.mark.parametrize("name", ["knn15", "ea100", "angular", "vmf5", "vmf20", "sne15"])
def test_nystrom_replay(grams, name):
    if name.startswith("sne"):
        pytest.importorskip("torchdr")
    rows = grams[:, :4].copy()
    rows[:, np.arange(4), np.arange(4)] = -np.inf
    result = fit(grams, name, k=4, cross=rows)
    np.testing.assert_allclose(result["extended"], result["vecs"][:, :4], atol=1e-7)
    assert all(d["row_sum_error"] < 2e-5 for d in result["diagnostics"])


def test_coupling_limits(grams):
    walks, lam, _, _ = _site_data(grams, None)
    ms = np.stack([w.dense() for w in walks])
    c = (1 - lam[:, :8]).mean(1)
    joint = sparse_core.Joint(walks, c)
    vals, _ = _modes(joint, 130.0, 64.0)
    truth, _ = spacetime.modes(ms, c, 130.0, len(vals))
    np.testing.assert_allclose(vals, truth, atol=1e-8)
    avg, _ = _avg(joint, 8)
    h = ((np.eye(grams.shape[1]) - ms) / c[:, None, None]).mean(0)
    np.testing.assert_allclose(avg, np.linalg.eigvalsh(h)[1:9], atol=1e-8)


def test_centroids_fit_on_train_ids_with_shuffled_depth():
    from sklearn.cluster import KMeans
    from rob.metrics import fit_clusters

    rng = np.random.default_rng(971)
    l, n, k = 4, 96, 4
    x = rng.normal(size=(l, n, k))
    x -= x.mean(1, keepdims=True)
    x = np.linalg.qr(x.reshape(-1, k))[0].reshape(l, n, k)
    order = np.array([2, 0, 3, 1])
    ids = np.arange(0, n, 2)
    vals = np.array([0.3, 0.5, 0.8, 2.0])
    t = 0.6
    got, stats = fit_clusters(x, x[:, 1::2], vals, t, n_clusters=4, draws=0, centroid_ids=ids, site_order=order)
    j = np.arange(1, l)
    e = 4 * t * np.sin(j * np.pi / (2 * l)) ** 2
    j, e = j[e <= max(vals)], e[e <= max(vals)]
    d = np.cos((np.argsort(order)[:, None] + 0.5) * np.pi * j / l) * np.sqrt(2 / (n * l)) * np.exp(-e)
    phi = np.concatenate([x * np.exp(-vals), np.broadcast_to(d[:, None], (l, n, len(j)))], axis=2)
    km = KMeans(n_clusters=4, n_init=6, random_state=0).fit(phi[:, ids].reshape(-1, phi.shape[2]))
    want = km.predict(phi[:, 1::2].reshape(-1, phi.shape[2])).reshape(l, -1)
    np.testing.assert_array_equal(got, want)
    assert stats["centroid_fit_images"] == len(ids)
    assert sum(stats["size"]) == l * n


def test_separate_limit_independent_rotations_preserve_site_scores():
    from rob import metrics
    from rob.coupling import _separate

    rng = np.random.default_rng(293)
    nsites, n = 3, 144
    v = rng.normal(size=(nsites, n, 16))
    v -= v.mean(axis=1, keepdims=True)
    v = np.linalg.qr(v)[0]
    q = np.linalg.qr(rng.normal(size=(nsites, 16, 16)))[0]
    lam = np.full((nsites, 16), 0.8)
    labels = np.arange(n) % 3
    train, test = metrics._split(labels, np.random.default_rng(0))
    result, stats, _, _ = _separate(v, v @ q, lam, lam, labels, train, test, 2)
    for name in ("fractional_overlap", "dtw_jaccard", "dtw_mean_site_truncated_heat_1.0"):
        assert abs(result["observed"][name] - 1) < 1e-8
    assert all(row["centroid_fit_images"] == len(train) for row in stats[0])
    assert "rotation_cosine" not in result["observed"]


def test_budgeted_long_chain_refits_balance_on_shuffled_links(grams):
    a = fit(grams, k=5, shuffle="links", solve_method="long-chain")
    b = fit(grams, k=5, shuffle="links")
    np.testing.assert_allclose(a["tstar"], b["tstar"], rtol=1e-7)
    np.testing.assert_allclose(a["vals"], b["vals"], atol=1e-7)
    cross = a["vecs"].reshape(-1, 5).T @ b["vecs"].reshape(-1, 5)
    np.testing.assert_allclose(np.linalg.svd(cross, compute_uv=False), 1.0, atol=1e-7)
    assert a["residual"].max() < 2e-6
