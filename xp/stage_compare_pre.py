"""PRE (pre/SPEC.md): ragged-site comparison of networks on one probe.

Unit {'probe': p}            -> /results/<out>/<p>.npz (out = cfg['out'], default 'compare_pre')
Unit {'legacy': 'c10'}       -> the same computation on the old 32 px networks (xp/common.py, 12 sites each), checked
                                against /results/compare/c10.npz; writes <out>/legacy_c10_<cka_dtype>.json (control 2)
cfg['cka_dtype']: float64 (default) or float32 (stage_compare's products, for the exact legacy replay)

Sites are flattened over networks, one list per readout rule, so networks of any depth share one index:

  nets (n,), group (n,), family (n,), labels (N,), ids (N,)
  per rule r in (primary, chanmean, meanpatch, alltok, head), for the networks that have it:
    r_site_net (S,)            index into nets of each site;  r_site (S,) its name (sites in each network's order)
    r_nn (S, S)                neighbour overlap: mean_i |N_s(i) & N_t(i)| / 15 for every pair of sites
                               (same-site curves of a pair: the entries whose names agree; chance 15 / (N - 1))
    r_nn_exp (S, S)            the pair's own class-only expectation, exact: sum over ordered class pairs (c, d) of
                               e_s(c, d) e_t(c, d) / P(c, d), divided by 15 N; e = directed 15-NN edge counts from
                               class c to class d, P = number of distinct ordered image pairs (c, d)
    r_nn_perm, r_nn_within (S, S)   overlap with t's images permuted freely / within class (one draw, seed 0)
    r_readout (S,)             share of an image's 15 neighbours with its own label; readout_chance is the scalar chance
    r_cka (S, S)               linear CKA of the centred, row-normalised features (double-centred Grams), as
                               stage_compare;  r_cka_perm, r_cka_within: t's images permuted on both axes
  endpoint (n,)                index into the primary sites of each network's endpoint (`pool` / `out`)
  atlas_nn, atlas_nn_exp, atlas_cka (n, n)   the same quantities at the endpoints
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

RULE_FILES = {'primary': ('gram.npy', 'knn.npy'), 'chanmean': ('gram_chanmean.npy', 'knn_chanmean.npy'),
              'meanpatch': ('gram_meanpatch.npy', 'knn_meanpatch.npy'), 'alltok': ('gram_alltok.npy', 'knn_alltok.npy'),
              'head': ('gram_head.npy', 'knn_head.npy')}


def within_class_perm(labels, rng):
    perm = np.arange(len(labels))
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        perm[idx] = idx[rng.permutation(len(idx))]
    return perm


def indicator(knn, perm=None):
    """Sparse (S, N * N) indicator of directed neighbour pairs (as stage_compare); perm relabels images i -> perm[i]."""
    import scipy.sparse as sp
    S, N, k = knn.shape
    rows_i = np.repeat(np.arange(N), k)
    mats = []
    for s in range(S):
        i, j = rows_i, knn[s].ravel()
        if perm is not None:
            i, j = perm[i], perm[j]
        mats.append(sp.csr_matrix((np.ones(len(i), np.float32), (np.zeros(len(i), np.int64), i * N + j)), shape=(1, N * N)))
    return sp.vstack(mats).tocsr()


def class_expectation(knn, labels):
    """Exact class-only expectation E (S, S) of the overlap (module docstring)."""
    S, N, k = knn.shape
    cls, lab = np.unique(labels, return_inverse=True)
    C = len(cls)
    nc = np.bincount(lab, minlength=C).astype(np.float64)
    P = np.outer(nc, nc) - np.diag(nc)
    src = np.repeat(lab, k)
    E = np.zeros((S, C * C))
    for s in range(S):
        E[s] = np.bincount(src * C + lab[knn[s].ravel()], minlength=C * C)
    return (E / P.ravel()[None, :]) @ E.T / (k * N)


def cka_features(grams, dtype='float64'):
    """grams: iterable of (L, N, N) arrays -> torch (S, N * N) of normalised double-centred Grams.  float32 is
    stage_compare's choice (kept for the legacy replay); float64 is the default here, since float32 products over
    4M entries were off by up to 1.3e-3 in self-CKA at late ViT-L sites (pilot, 2026-12-03)."""
    import torch
    rows = []
    for g in grams:
        g = torch.from_numpy(np.asarray(g)).double()
        g = g - g.mean(1, keepdim=True) - g.mean(2, keepdim=True) + g.mean((1, 2), keepdim=True)
        rows.append((g / g.flatten(1).norm(dim=1)[:, None, None]).flatten(1).to(getattr(torch, dtype)))
        del g
    return torch.cat(rows)


def gram_products(F, Fb=None, block=24):
    import torch
    Fb = F if Fb is None else Fb
    G = torch.empty((len(F), len(Fb)), dtype=torch.float64)
    for at in range(0, len(F), block):
        G[at:at + block] = (F[at:at + block] @ Fb.T).double()
    return G.numpy()


def compare_rule(knn, gram_loader, labels, perms, N, cka_dtype='float64'):
    """All quantities of one rule.  knn (S, N, 15) int64; gram_loader yields (L, N, N) arrays in site order."""
    import torch
    out = {}
    M = indicator(knn)
    out['nn'] = np.asarray((M @ M.T).todense()) / (15 * N)
    for name, p in perms.items():
        inv = np.argsort(p)
        out[f'nn_{name}'] = np.asarray((M @ indicator(knn, inv).T).todense()) / (15 * N)
    del M
    out['nn_exp'] = class_expectation(knn, labels)
    out['readout'] = (labels[knn] == labels[None, :, None]).mean((1, 2))
    torch.set_num_threads(16)
    F = cka_features(gram_loader(), cka_dtype)
    out['cka'] = gram_products(F)
    S = len(F)
    for name, p in perms.items():
        pt = torch.from_numpy(p)
        Fp = torch.empty_like(F)
        for s in range(S):
            Fp[s] = F[s].view(N, N)[pt][:, pt].reshape(-1)
        out[f'cka_{name}'] = gram_products(F, Fp)
        del Fp
    del F
    return out


def run(unit, cfg):
    from pretrained import NETS, R
    t0 = time.time()
    outdir = Path(R) / cfg.get('out', 'compare_pre'); outdir.mkdir(parents=True, exist_ok=True)
    root = Path(R) / 'embed'
    legacy = 'legacy' in unit
    probe = unit['legacy'] if legacy else unit['probe']
    if legacy:
        from common import X1_NETS, site_names
        nets = cfg.get('nets', X1_NETS)
        sites = {m: site_names(m) for m in nets}
        rules = ['primary']
        endpoint = {}
    else:
        # the full declared roster unless cfg names a subset: a partial extraction must fail, not shrink the roster
        import pretrained
        nets = cfg.get('nets') or list(NETS)
        manifest = pretrained.read_manifest()
        bad = {m: why for m in nets if (why := pretrained.embed_valid(m, probe, manifest)) is not None}
        assert not bad, f'probe {probe}: embeddings not complete and current: {bad}'
        metas = {m: np.load(root / m / probe / 'meta.npz') for m in nets}
        sites = {m: [str(s) for s in metas[m]['sites']] for m in nets}
        rules = ['primary', 'chanmean', 'meanpatch', 'alltok', 'head']
        endpoint = {m: str(metas[m]['endpoint']) for m in nets}
    missing = [m for m in nets if not (root / m / probe / 'DONE').exists()]
    assert not missing, f'no embedding on probe {probe} for {missing}'
    # ordered ids and labels must agree across networks before any pairwise calculation
    labels = np.load(root / nets[0] / probe / 'meta.npz')['labels']
    ids = None if legacy else np.load(root / nets[0] / probe / 'meta.npz')['ids']
    for m in nets[1:]:
        z = np.load(root / m / probe / 'meta.npz')
        assert np.array_equal(z['labels'], labels), f'labels of {m} differ'
        if not legacy:
            assert np.array_equal(z['ids'], ids), f'ids of {m} differ'
    N = len(labels)
    rng = np.random.default_rng(0)
    perms = dict(perm=rng.permutation(N), within=within_class_perm(labels, rng))
    res = dict(nets=np.array(nets), labels=labels, perm=perms['perm'], within=perms['within'],
               chance=15 / (N - 1), readout_chance=float(np.mean([(np.sum(labels == c) - 1) / (N - 1) for c in labels])))
    if not legacy:
        res.update(ids=ids, group=np.array([NETS[m]['group'] for m in nets]), family=np.array([NETS[m]['family'] for m in nets]))
    info = dict(probe=probe, nets=nets, legacy=legacy, rules={}, cka_dtype=cfg.get('cka_dtype', 'float64'))
    for rule in rules:
        gfile, kfile = RULE_FILES[rule]
        have = [m for m in nets if (root / m / probe / kfile).exists()]
        if not have:
            continue
        knns, site_net, site = [], [], []
        for m in have:
            k = np.load(root / m / probe / kfile).astype(np.int64)
            names = sites[m] if rule != 'head' else [str(s) for s in metas[m]['head_sites']]
            assert len(k) == len(names), (m, rule, k.shape, names)
            knns.append(k); site_net += [nets.index(m)] * len(names); site += names
        knn = np.concatenate(knns)
        out = compare_rule(knn, lambda: (np.load(root / m / probe / gfile) for m in have), labels, perms, N,
                           cka_dtype=cfg.get('cka_dtype', 'float64'))
        res[f'{rule}_site_net'] = np.array(site_net)
        res[f'{rule}_site'] = np.array(site)
        for k, v in out.items():
            res[f'{rule}_{k}'] = v
        info['rules'][rule] = dict(nets=len(have), sites=len(site))
    if not legacy:
        sn, st = res['primary_site_net'], res['primary_site']
        e = np.array([int(np.where((sn == a) & (st == endpoint[m]))[0][0]) for a, m in enumerate(nets)])
        res['endpoint'] = e
        for k in ('nn', 'nn_exp', 'cka'):
            res[f'atlas_{k}'] = res[f'primary_{k}'][np.ix_(e, e)]
    name = (f'legacy_{probe}_{cfg.get("cka_dtype", "float64")}') if legacy else probe
    np.savez(outdir / f'{name}.npz', **res)
    if legacy:
        info['control'] = legacy_control(res, nets, probe, R)
    info['seconds'] = time.time() - t0
    (outdir / f'{name}.json').write_text(json.dumps(info, indent=1, default=str))
    return info


def legacy_control(res, nets, probe, R, n_perm=200):
    """Controls 2 of pre/SPEC.md: reproduce compare/<probe>.npz; self-pairs; exact class-only expectation against
    the mean of within-class permutations on one pair."""
    old = np.load(Path(R) / 'compare' / f'{probe}.npz')
    out = {}
    assert list(old['nets']) == list(nets), 'network order differs from the archived comparison'
    n = len(nets)
    four = lambda a: a.reshape(n, 12, n, 12).transpose(0, 2, 1, 3)
    diag = np.arange(12)
    nn, cka = four(res['primary_nn']), four(res['primary_cka'])
    out['nn_max_abs'] = float(np.abs(nn - old['nn']).max())
    out['nn_exact'] = bool(np.array_equal(nn, old['nn']))
    out['readout_max_abs'] = float(np.abs(res['primary_readout'].reshape(n, 12) - old['readout']).max())
    out['readout_exact'] = bool(np.array_equal(res['primary_readout'].reshape(n, 12), old['readout']))
    out['cka_max_abs'] = float(np.abs(cka - old['cka']).max())
    for name in ('perm', 'within'):
        out[f'nn_{name}_max_abs'] = float(np.abs(four(res[f'primary_nn_{name}'])[:, :, diag, diag] - old[f'nn_{name}']).max())
        out[f'cka_{name}_max_abs'] = float(np.abs(four(res[f'primary_cka_{name}'])[:, :, diag, diag] - old[f'cka_{name}']).max())
    out['self_nn_max_dev'] = float(np.abs(np.diag(res['primary_nn']) - 1).max())
    out['self_cka_max_dev'] = float(np.abs(np.diag(res['primary_cka']) - 1).max())
    # exact expectation against within-class permutations, pair (c10-s0, c10-s1), every site
    root = Path(R) / 'embed'
    a, b = 'c10-s0', 'c10-s1'
    labels = res['labels']
    N = len(labels)
    ka = np.load(root / a / probe / 'knn.npy').astype(np.int64)
    kb = np.load(root / b / probe / 'knn.npy').astype(np.int64)
    rows_i = np.repeat(np.arange(N), 15)
    codes_a = [np.sort(rows_i * N + ka[l].ravel()) for l in range(12)]
    rng = np.random.default_rng(1)
    draws = np.zeros((n_perm, 12))
    for t in range(n_perm):
        inv = np.argsort(within_class_perm(labels, rng))
        for l in range(12):
            cb = inv[rows_i] * N + inv[kb[l].ravel()]
            draws[t, l] = np.isin(cb, codes_a[l], assume_unique=False).sum() / (15 * N)
    ia, ib = nets.index(a), nets.index(b)
    E = four(res['primary_nn_exp'])[ia, ib, diag, diag]
    mean, se = draws.mean(0), draws.std(0, ddof=1) / np.sqrt(n_perm)
    out['exp_pair'] = [a, b]
    out['exp_exact'] = E.tolist()
    out['exp_perm_mean'] = mean.tolist()
    out['exp_max_abs'] = float(np.abs(mean - E).max())
    out['exp_max_z'] = float((np.abs(mean - E) / se).max())
    out['pass'] = bool(out['nn_exact'] and out['readout_max_abs'] < 1e-12 and out['cka_max_abs'] < 1e-5
                       and out['self_nn_max_dev'] < 1e-5 and out['self_cka_max_dev'] < 1e-5 and out['exp_max_z'] < 4.5)
    return out


def same_site(res, rule, a, b):
    """Convenience for readers: (names, values) of rule's overlap between networks a and b at their shared names."""
    nets = list(res['nets'])
    ia, ib = nets.index(a), nets.index(b)
    sn, st = res[f'{rule}_site_net'], res[f'{rule}_site']
    sa, sb = np.where(sn == ia)[0], np.where(sn == ib)[0]
    names = [str(st[i]) for i in sa if str(st[i]) in set(map(str, st[sb]))]
    pos_b = {str(st[j]): j for j in sb}
    ii = [i for i in sa if str(st[i]) in pos_b]
    return names, np.array([res[f'{rule}_nn'][i, pos_b[str(st[i])]] for i in ii])
