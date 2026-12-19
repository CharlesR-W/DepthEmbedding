"""Soft neighbour overlap (Bhattacharyya coefficient) against hard k-nearest-neighbour overlap.

For two networks A, B, layers l, m and probe image i, with p_{A,l}(i, .) a distribution over the other N - 1 images:

    BC_i = sum_j sqrt( p_{A,l}(i, j) * p_{B,m}(i, j) ),      score = mean_i BC_i       (1 - BC_i = squared Hellinger)

Three rules for p (d = 1 - centred cosine, self excluded), each at scale s in SCALES:

    hard<s>  uniform on the s nearest images.  BC_i = |N_A(i) & N_B(i)| / s: the overlap the site already reports.
    row<s>   p(i, j) ~ exp(-beta_i d_ij), beta_i set so that row i has perplexity exp(entropy) = s  (per-image width)
    glob<s>  p(i, j) ~ exp(-beta d_ij), one beta per network and layer, set so that the mean row entropy is log s

Inputs: data/cms/gram/<net>/gram.npy (12, N, N) float32 cosine Grams of the six "Across Training Data" ResNet-20s.
Outputs (nbc/out/): scores.npz, summary.json.

    uv run --with numpy --with scipy python nbc/run.py scores sub summary
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'xp'))
import dm  # noqa: E402

GRAM = ROOT / 'data/cms/gram'
TMP = ROOT / 'data/nbc'
OUT = ROOT / 'nbc/out'
NETS = ['c10-s0', 'c10-s1', 'in32-s0', 'c100-s0', 'svhn-s0', 'init-s0']
SITES = ['stem', 'b1', 'b2', 'b3', 'b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'pool', 'logits']
SCALES = [15, 50, 150]
RULES = ['hard', 'row', 'glob']
KERNELS = [f'{r}{s}' for r in RULES for s in SCALES]
DRAWS = 3
SUB = {1000: 2, 500: 4}          # probe size -> number of disjoint subsets
SUB_KERNELS = [f'{r}{s}' for r in RULES for s in (15, 50)]


def glob_rows(d, perp):
    """One width for the whole layer: log p (N, N) and the per-row perplexities. d has inf on the diagonal."""
    ds = d - d.min(1, keepdims=True)
    fin = np.where(np.isfinite(ds), ds, 0.0)
    target = np.log(perp)

    def cond(beta):
        lg = -beta * ds
        logz = np.log(np.exp(lg).sum(1))
        logp = lg - logz[:, None]
        ent = logz + beta * (np.exp(logp) * fin).sum(1)
        return ent, logp

    lo, hi = 0.0, 1.0
    while cond(hi)[0].mean() > target:
        lo, hi = hi, hi * 2
    for _ in range(40):
        beta = (lo + hi) / 2
        if cond(beta)[0].mean() > target:
            lo = beta
        else:
            hi = beta
    ent, logp = cond((lo + hi) / 2)
    return logp, np.exp(ent)


def sqrt_rows(C, kernel):
    """sqrt of the row distributions, (N, N) float32, zero diagonal; and each row's perplexity."""
    rule, s = kernel.rstrip('0123456789'), int(kernel.lstrip('abcdefghijklmnopqrstuvwxyz'))
    n = len(C)
    d = 1 - np.asarray(C, np.float64)
    d[np.arange(n), np.arange(n)] = np.inf
    if rule == 'hard':
        nn = np.argpartition(d, s, 1)[:, :s]
        S = np.zeros((n, n), np.float32)
        S[np.arange(n)[:, None], nn] = 1 / np.sqrt(s)
        return S, np.full(n, float(s))
    if rule == 'row':
        logp = dm._cond_rows(d, s, False)[3]
        perp = np.full(n, float(s))
    else:
        logp, perp = glob_rows(d, s)
    return np.exp(0.5 * logp).astype(np.float32), perp


def _build(args):
    net, kernel, idx, tag = args
    G = np.load(GRAM / net / 'gram.npy', mmap_mode='r')
    S, P = [], []
    for l in range(len(SITES)):
        C = np.asarray(G[l]) if idx is None else np.asarray(G[l])[np.ix_(idx, idx)]
        s, p = sqrt_rows(C, kernel)
        S.append(s); P.append(p)
    f = TMP / f'{tag}_{net}.npy'
    np.save(f, np.stack(S))
    return np.stack(P)


def build(kernel, idx=None, tag='full', pool=None):
    """(n, L, M, M) float32 sqrt rows for every network; (n, L, M) row perplexities."""
    perps = pool.map(_build, [(net, kernel, idx, tag) for net in NETS])
    S = np.stack([np.load(TMP / f'{tag}_{net}.npy') for net in NETS])
    return S, np.stack(perps)


def within_class_perm(labels, rng):
    perm = np.arange(len(labels))
    for c in np.unique(labels):
        i = np.where(labels == c)[0]
        perm[i] = i[rng.permutation(len(i))]
    return perm


def same_site(S):
    """(n, n, L): mean_i BC_i at the same layer."""
    n = len(S)
    out = np.empty((n, n, S.shape[1]))
    for a in range(n):
        for b in range(a, n):
            out[a, b] = out[b, a] = np.einsum('lij,lij->l', S[a], S[b]) / S.shape[2]
    return out


def stage_scores(pool):
    labels = np.load(GRAM / NETS[0] / 'meta.npz')['labels']
    N, n, L = len(labels), len(NETS), len(SITES)
    rng = np.random.default_rng(0)
    perms = dict(perm=[rng.permutation(N) for _ in range(DRAWS)],
                 within=[within_class_perm(labels, rng) for _ in range(DRAWS)])
    res = dict(nets=np.array(NETS), sites=np.array(SITES), labels=labels)
    for kernel in KERNELS:
        t0 = time.time()
        S, perp = build(kernel, pool=pool)
        F = S.reshape(n * L, N * N)
        res[f'{kernel}_all'] = (F @ F.T).reshape(n, L, n, L).transpose(0, 2, 1, 3) / N          # (n, n, L, L)
        res[f'{kernel}_img'] = np.stack([np.einsum('lij,lij->li', S[0], S[b]) for b in range(n)])  # (n, L, N), A = ref
        res[f'{kernel}_perp'] = np.percentile(perp, [10, 50, 90], axis=2).transpose(1, 2, 0)     # (n, L, 3)
        for name, ps in perms.items():
            acc = np.zeros((n, n, L))
            for p in ps:
                for b in range(n):
                    Sp = np.stack([S[b, l][np.ix_(p, p)] for l in range(L)])     # B's image p[i] plays image i
                    for a in range(n):
                        acc[a, b] += np.einsum('lij,lij->l', S[a], Sp) / N
            res[f'{kernel}_{name}'] = acc / len(ps)
        print(f'{kernel}: {time.time() - t0:.0f} s', flush=True)
    np.savez(OUT / 'scores.npz', **res)


def stage_sub(pool):
    """Same-layer scores on disjoint random subsets of the probe (neighbourhoods recomputed inside each subset)."""
    N = len(np.load(GRAM / NETS[0] / 'meta.npz')['labels'])
    order = np.random.default_rng(1).permutation(N)
    res = {}
    for kernel in SUB_KERNELS:
        t0 = time.time()
        for M, reps in SUB.items():
            res[f'{kernel}_{M}'] = np.stack([
                same_site(build(kernel, np.sort(order[r * M:(r + 1) * M]), f'sub{M}', pool)[0]) for r in range(reps)])
        print(f'sub {kernel}: {time.time() - t0:.0f} s', flush=True)
    np.savez(OUT / 'sub.npz', **res)


def stage_summary():
    z, zs = np.load(OUT / 'scores.npz'), np.load(OUT / 'sub.npz')
    n, L = len(NETS), len(SITES)
    d = np.arange(L)
    out = dict(nets=NETS, sites=SITES, scales=SCALES, rules=RULES, draws=DRAWS, N=int(len(z['labels'])), kernels={})
    for k in KERNELS:
        same = z[f'{k}_all'][:, :, d, d]
        img = z[f'{k}_img']
        out['kernels'][k] = dict(
            same=same.tolist(), perm=z[f'{k}_perm'].tolist(), within=z[f'{k}_within'].tolist(),
            adjacent=[z[f'{k}_all'][a, a, d[:-1], d[1:]].tolist() for a in range(n)],
            img_sd=img.std(2).tolist(),
            img_levels=[[int(len(np.unique(np.round(img[b, l], 6)))) for l in range(L)] for b in range(n)],
            row_perp=z[f'{k}_perp'].tolist())
    from scipy.stats import spearmanr
    iu = np.triu_indices(n, 1)                                   # the 15 unordered pairs of networks

    def cells(k, layers=d):
        return z[f'{k}_all'][:, :, layers, layers][iu].ravel()
    out['spearman'] = {f'{r}{s}': float(spearmanr(cells(f'hard{s}'), cells(f'{r}{s}'))[0])          # 15 pairs x 12 layers
                       for r in ('row', 'glob') for s in SCALES}
    out['spearman_layer'] = {f'{r}{s}': [float(spearmanr(cells(f'hard{s}', [l]), cells(f'{r}{s}', [l]))[0]) for l in range(L)]
                             for r in ('row', 'glob') for s in SCALES}                               # 15 pairs, one layer
    out['spearman_scale'] = {r: float(spearmanr(cells(f'{r}{SCALES[0]}'), cells(f'{r}{SCALES[-1]}'))[0]) for r in RULES}
    out['sub'] = {k: {str(M): zs[f'{k}_{M}'].tolist() for M in SUB} for k in SUB_KERNELS}
    (OUT / 'summary.json').write_text(json.dumps(out))


if __name__ == '__main__':
    TMP.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    stages = sys.argv[1:]
    with Pool(6) as pool:
        if 'scores' in stages:
            stage_scores(pool)
        if 'sub' in stages:
            stage_sub(pool)
    if 'summary' in stages:
        stage_summary()
    for f in TMP.glob('*.npy'):
        f.unlink()
