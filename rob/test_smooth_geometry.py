from itertools import permutations

import numpy as np

from rob import smooth_geometry as g


def test_unit_gram_and_centered_raw_pca_recover_known_spans():
    rng = np.random.default_rng(73)
    raw = rng.normal(size=(64, 10)) * rng.lognormal(size=(64, 1))
    centered = raw - raw.mean(0)
    radius = np.linalg.norm(centered, axis=1)
    unit = centered / radius[:, None]
    c, raw_g = g._grams((unit @ unit.T).astype("f4"), radius)
    for gram, truth in ((c, unit), (raw_g, centered)):
        q, vals, meta = g._pca(gram, 16, 10)
        u, s, _ = np.linalg.svd(truth, full_matrices=False)
        np.testing.assert_allclose(q @ q.T, u @ u.T, atol=1e-6)
        np.testing.assert_allclose(vals, s**2, atol=1e-5, rtol=1e-5)
        assert meta["rank_retained"] == meta["positive_rank"] == 10
        assert meta["captured_variance"] > 1 - 1e-7
    projector = g._compare_spaces(unit[None], centered[None], k=16)
    assert projector["rank_a"] == projector["rank_b"] == 10
    assert projector["nominal_k_share"] <= 10 / 16


def test_stacked_chance_matches_all_shared_relabellings_even_noncentered():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(3, 5, 3)) + np.arange(3)[None, None, :]
    b = rng.normal(size=(3, 5, 2)) + np.arange(3)[:, None, None]
    p = g._compare_spaces(a, b, 3)
    scores = [g._compare_spaces(a, b[:, order], 3)["overlap"] for order in permutations(range(5))]
    np.testing.assert_allclose(p["chance"], np.mean(scores), atol=1e-12)


def test_neighbors_exclude_self_and_break_ties_by_image_id():
    ids = np.array([6, 1, 3, 5, 4, 2])
    c = np.zeros((6, 6))
    np.fill_diagonal(c, 1000)
    target = g._top_neighbors(c, ids, k=2)
    expected = [np.array(sorted(set(range(6)) - {i}, key=ids.__getitem__)[:2]) for i in range(6)]
    np.testing.assert_array_equal(target, expected)
    assert g._recall(target, target)["mean"] == 1
    assert g._recall(target, target)["chance"] == 0.4
    d = np.arange(6)[:, None]
    truth = np.abs(d - d.T)
    np.fill_diagonal(truth, 1000)
    expected = [
        [idx for _, _, idx in sorted((truth[i, j], ids[j], j) for j in range(6))[:2]] for i in range(6)
    ]
    np.testing.assert_array_equal(g._map_neighbors(d, ids, 2), expected)


def test_complete_worker_reads_saved_map_and_reuses_reference(monkeypatch, tmp_path):
    rng = np.random.default_rng(333)
    n = 48
    c, r = [], []
    for dim in [25, 10]:
        x = rng.normal(size=(n, dim))
        x -= x.mean(0)
        radii = np.linalg.norm(x, axis=1)
        y = x / radii[:, None]
        c.append(y @ y.T)
        r.append(radii)
    data = dict(
        ids=rng.permutation(n),
        grams=np.array(c),
        norms=np.array(r),
        sites=["stem", "logits"],
        source="test fixture",
    )
    # Exercise the reference worker's disjoint-bank PCA calculation on a tiny probe.
    augmented = dict(data, ids=np.r_[data["ids"], np.arange(n, n + 8)], labels=np.arange(n + 8) % 2)
    augmented["grams"] = np.asarray([np.pad(z, ((0, 8), (0, 8)), mode="wrap") for z in c])
    augmented["norms"] = np.pad(data["norms"], ((0, 0), (0, 8)), mode="wrap")
    monkeypatch.setattr(g, "N_PROBE", n)
    monkeypatch.setattr(g, "halves", lambda labels: (np.arange(n // 2), np.arange(n // 2, n)))
    monkeypatch.setattr(g, "load_inputs", lambda net, probe, augment=False: augmented if augment else data)
    p = g.file(tmp_path, "c10-s0", "fresh", "knn15", "full")
    p.parent.mkdir(parents=True)
    np.savez(p, vecs=rng.normal(size=(2, n, 16)))
    r = g.reference(tmp_path, "c10-s0", "fresh")
    assert r["images"] == n
    monkeypatch.setattr(
        g, "_make_reference", lambda *args: (_ for _ in ()).throw(AssertionError("rebuilt PCA"))
    )
    result = g.geometry(tmp_path, "c10-s0", "fresh", "knn15")
    assert result["stacked_knn15"]["excess"] > 1 - 1e-10
    assert result["sites"][-1]["pca_raw"]["positive_rank"] == 10
    assert result["sites"][-1]["pca_unit"]["joint"]["rank_b"] == 10
    for site in result["sites"]:
        for rec in site["recall"].values():
            assert sum(rec["count_histogram"]) == n
    assert (
        abs(
            result["means"]["recall"]["joint"]["mean"]
            - np.mean([x["recall"]["joint"]["mean"] for x in result["sites"]])
        )
        < 1e-12
    )


def test_oos_pca_uses_only_training_center_and_directions():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(50, 6)) * rng.lognormal(size=(50, 1))
    ground = x - x.mean(0)
    radii = np.linalg.norm(ground, axis=1)
    unit = ground / radii[:, None]
    train = np.arange(3, 29)
    held = np.arange(34, 48)
    empirical = g._oos_pca(unit @ unit.T, radii, train, held, 4, None)
    for kind in ("pca_raw", "pca_unit"):
        z = x - x[train].mean(0)
        if kind == "pca_unit":
            z = z / np.linalg.norm(z, axis=1, keepdims=True)
        _, _, vt = np.linalg.svd(z[train], full_matrices=False)
        expected = z[held] @ vt[:4].T
        np.testing.assert_allclose(empirical[kind] @ empirical[kind].T, expected @ expected.T, atol=1e-9)
