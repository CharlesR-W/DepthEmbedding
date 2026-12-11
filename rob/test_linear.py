import numpy as np

from rob.affinity import build, checked_rows
from rob.linear import shifted_cosine


def test_linear_walk_and_frozen_extension():
    rng = np.random.default_rng(539)
    x = rng.normal(size=(25, 5))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    x[1] = -x[0]
    g = x[:20] @ x[:20].T
    cross = x[20:] @ x[:20].T
    walk, state, diagnostics = build(g, "linear", cross=cross)
    raw = shifted_cosine(g)
    assert np.isclose(raw[0, 1], 0)
    np.testing.assert_allclose(raw, 1 + g, atol=1e-15)
    np.fill_diagonal(raw, 0)
    p = 2 * walk - np.eye(len(g))
    expected = state["v"][:, None] * raw * state["v"]
    np.testing.assert_allclose(p, expected)
    np.testing.assert_allclose(p, p.T, atol=1e-14)
    np.testing.assert_allclose(p.sum(1), 1, atol=2e-7)
    np.testing.assert_array_equal(p.diagonal(), 0.0)
    z, _ = checked_rows(cross, state)
    expected = (1 + cross) * state["v"]
    np.testing.assert_allclose(z, expected / expected.sum(1, keepdims=True))
    np.fill_diagonal(g, -np.inf)
    np.testing.assert_allclose(checked_rows(g, state)[0], p, atol=2e-7)
    assert diagnostics["replay_l1_max"] < 2e-6
