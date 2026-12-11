import numpy as np
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score
from rob.qdg import agreement, cluster


def test_author_recipe_and_frozen_replay():
    x = np.random.default_rng(17).normal(size=(90, 20))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    gram = x @ x.T
    replay = gram.copy()
    np.fill_diagonal(replay, -1)  # zero angular self-weight in sklearn's normalized Laplacian
    train, placed = cluster(gram, replay, 6)
    expected = SpectralClustering(
        n_clusters=6,
        affinity="precomputed",
        eigen_tol="auto",
        random_state=0,
        n_init=30,
        assign_labels="kmeans",
    ).fit_predict(1 - np.arccos(gram.clip(-1, 1)) / np.pi)
    assert adjusted_rand_score(expected, train) == 1
    np.testing.assert_array_equal(train, placed)
    z = agreement(expected[None], train[None], np.arange(len(x)))
    assert z["mean_matched_jaccard"] == 1 and z["mean_ari"] == 1


def test_matching_penalizes_missing_clusters():
    a = np.array([[0, 0, 0, 0]])
    b = np.array([[1, 1, 2, 2]])
    z = agreement(a, b, np.arange(4))
    assert z["mean_matched_jaccard"] == 0.25
    assert z["mean_ari"] == 0
