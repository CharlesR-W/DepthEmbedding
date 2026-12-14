"""uv run --with torch --with numpy --with pytest python -m pytest -q rhm/test_rhm.py"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rhm  # noqa: E402
from datasets.hierarchical import sample_data_from_paths, sample_hierarchical_rules  # noqa: E402


def test_sampler_generates_the_authors_data_set():
    """Small instance, all P_max data enumerated with the authors' sampler: ours gives the same set, same labels."""
    v, m, L, nc, s = 4, 2, 2, 4, 2
    g = rhm.Grammar(v, m, L, nc, s, seed=3)
    paths, _ = sample_hierarchical_rules(v, L, m, nc, s, seed=3)
    x, y = sample_data_from_paths(torch.arange(g.pmax), paths, m, nc, L, s)
    theirs = {(tuple(a.tolist()), int(b)) for a, b in zip(x, y)}
    assert len(theirs) == g.pmax
    d = g.sample(g.pmax, np.random.default_rng(0))
    ours = {(tuple(a.tolist()), int(b)) for a, b in zip(d['z'][-1], d['y'])}
    assert ours == theirs


def test_exchange_keeps_everything_above():
    g = rhm.Grammar(8, 8, 3, 8, 2, seed=0)
    rng = np.random.default_rng(0)
    d = g.sample(500, rng)
    for depth in range(g.L):
        e = g.exchange(d, depth, rng)
        for k in range(depth + 1):
            assert (e['z'][k] == d['z'][k]).all()
        # every depth-`depth` symbol got another production, so every tuple one level down changed
        a = d['z'][depth + 1].reshape(500, -1, g.s); b = e['z'][depth + 1].reshape(500, -1, g.s)
        assert (a != b).any(-1).all()


def test_nested_probe_is_a_balanced_tree():
    g = rhm.Grammar(8, 8, 3, 8, 2, seed=1)
    p = g.nested((4, 4, 16), np.random.default_rng(0))
    assert len(p['y']) == 8 * 4 * 4 * 16
    assert [len(np.unique(x)) for x in p['gid']] == [8, 32, 128, 2048]
    assert (p['gid'][0] == p['y']).all()


def test_activations_end_in_the_network_output():
    g = rhm.Grammar(8, 8, 3, 8, 2, seed=0)
    net = rhm.make_net(g, 32, 0)
    x = g.encode(g.sample(50, np.random.default_rng(0))['z'][-1])
    a = rhm.activations(net, x)
    assert [t.shape[1] for t in a] == [64, 4 * 32, 2 * 32, 32, 8]
    assert torch.allclose(a[-1], net(x), atol=1e-6)


def test_fast_conv_is_the_authors_forward():
    g = rhm.Grammar(8, 8, 3, 8, 2, seed=0)
    x = g.encode(g.sample(40, np.random.default_rng(1))['z'][-1])
    a, b = rhm.make_net(g, 32, 5, fast=True), rhm.make_net(g, 32, 5, fast=False)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert torch.allclose(a(x), b(x), atol=1e-6)
    for u, w in zip(rhm.activations(a, x), rhm.activations(b, x)):
        assert torch.allclose(u, w, atol=1e-5)


def test_sampler_matches_with_unused_symbols():
    """L = 3 with m * v < v^s, so some symbols go unused at lower levels: still the authors' data set."""
    v, m, L, nc, s = 5, 2, 3, 3, 2
    g = rhm.Grammar(v, m, L, nc, s, seed=1)
    paths, _ = sample_hierarchical_rules(v, L, m, nc, s, seed=1)
    x, y = sample_data_from_paths(torch.arange(g.pmax), paths, m, nc, L, s)
    theirs = {(tuple(a.tolist()), int(b)) for a, b in zip(x, y)}
    d = g.sample(g.pmax, np.random.default_rng(0))
    assert {(tuple(a.tolist()), int(b)) for a, b in zip(d['z'][-1], d['y'])} == theirs


def test_fcn_fast_linear_is_the_authors_forward():
    """The untailored network: the authors' FCN, 6 hidden layers; 6 + 2 sites; the last site is the network output."""
    g = rhm.Grammar(8, 8, 3, 8, 2, seed=0)
    x = g.encode(g.sample(40, np.random.default_rng(1))['z'][-1])
    a, b = (rhm.make_net(g, 32, 5, fast=f, arch='fcn', depth=6) for f in (True, False))
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert torch.allclose(a(x), b(x), atol=1e-6)
    acts = rhm.activations(a, x)
    assert len(acts) == 8 == len(rhm.site_names(rhm.n_layers(dict(L=3, depth=6))))
    assert torch.allclose(acts[-1], a(x), atol=1e-6)
    for u, w in zip(acts, rhm.activations(b, x)):
        assert torch.allclose(u, w, atol=1e-5)


def test_averaged_operator_recovers_a_partition_shared_by_two_sites():
    """Two sites whose walks have the same four blocks: the averaged operator's clusters are the blocks."""
    import analyse
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(4), 30)
    kers = []
    for _ in range(2):
        A = np.where(g[:, None] == g[None, :], 1.0, 0.02) * rng.uniform(.5, 1, (120, 120))
        A = A + A.T
        for _ in range(200):
            d = A.sum(1) ** -.5
            A = d[:, None] * A * d[None, :]
        kers.append(dict(P=A))
    r = analyse.averaged(kers, analyse.Planted([g]), ks_modes=(3,), ks_pairs=(4,))
    assert r['all']['pairs']['K3_k4']['ami'][0] > 0.99 and len(r['win2']) == 1
