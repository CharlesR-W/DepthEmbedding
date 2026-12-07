#!/usr/bin/env python3
"""Audit experiment headlines without importing site generators or running experiments.

R = derive from saved raw coordinates/parameters (or inspect the actual shipped
sample for a shipping claim); P = aggregate saved scores/measurements; S =
check a transcription only. All cited paths are relative to the repository.
"""
import argparse
import ast
import base64
import binascii
import gzip
import hashlib
import html
import json
import math
import re
from collections import Counter
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes, solveh_banded
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

import audit_ae
import audit_pre
from audit_story import judge_story

ROOT = Path(__file__).resolve().parents[2]
ASSETS = 'site/assets/x'
FRAG = 'site/content/experiments'
BUILD = 'build/site/index.html'
INV = 'data/invert'
FETCH = 'data/fetch'
IV = 'crw-depth-invert-results'
XV = 'crw-depth-xp-results'
P2 = 'P2__pr300__L12'
P8 = 'P8__pr400__L12'
JOINT = f'{IV}/joint/{P2}'
PKG = 'data/sitex/ops'
X3 = 'xp/out/x3'
X4 = 'xp/out/x4'
SITES = ('stem', *(f'b{i}' for i in range(1, 10)), 'pool', 'logits')
ENTRIES = ('inv-kernel', 'inv-sources', 'inv-decode', 'inv-wavelets', 'inv-ood', 'inv-edits',
           'x1-data', 'x3-adversarial', 'x4-paths', 'solver', 'ae-objective', 'pre-pipelines')
TOKEN = re.compile(r'\{\{\s*fact:([^}]+?)\s*\}\}')
STORY_CHECKS = {'ae-objective': audit_ae.story, 'pre-pipelines': audit_pre.story}
STORY_FIGURES = {'ae-objective': ('maps', 'story_ref', 'story_width'),
                 'pre-pipelines': ('story_sets', 'maps', 'story_r50')}
STORY_CARD_NUMBERS = {'ae-objective': 4, 'pre-pipelines': 3}
# Newly recomputed facts declare their precision at the calculation. These
# historical rows are still produced by ae() and pre().
STORY_LEGACY_PLACES = {
    'ae-objective': {'nn.ae10_init.stem': 2, 'nn.ae10_clf_diff.stem': 2, 'nn.clf_seeds.stem': 2,
                     'nn.same_minus_diff.all_max': 4, 'readout.clf.b9': 2, 'readout.ae10.b9': 2,
                     'readout.chance': 2, **dict.fromkeys(('psnr.ae10_s0', 'psnr.ae64_s0', 'psnr.pca10',
                                                        'psnr.pca64', 'psnr.mean_image'), 1)},
    'pre-pipelines': {'probe.n': 0, 'read.inval.mae.b12': 0, 'read.inval.mae.out': 0,
                      'read.inval.deit.out': 0},
}
STORY_PERCENTS = frozenset(('acc.c10x_s0', 'acc.c10x_s1', 'read.inval.mae.b12',
                             'read.inval.mae.out', 'read.inval.deit.out'))
STORY_GROUPED = frozenset(('probe.n', 'sample.half', 'inval.n', 'train.steps'))
UNSPECIFIED = object()


def text(path):
    return (ROOT / path).read_text(encoding='utf-8')


@cache
def read_json(path):
    return json.loads(text(path))


@cache
def staged(rel):
    path = f'{FETCH}/{rel}'
    pin = read_json(f'{FETCH}/READY.json')[rel]
    with (ROOT / path).open('rb') as f:
        if (ROOT / path).stat().st_size != pin['bytes'] or hashlib.file_digest(f, 'sha256').hexdigest() != pin['sha256']:
            raise ValueError(f'{path}: does not match READY.json')
    return path


def arrays(path, *keys):
    with np.load(ROOT / path, allow_pickle=False) as z:
        return tuple(z[k] for k in keys)


def array(path, key):
    return arrays(path, key)[0]


def first_modes(path, key, k=16):
    # Copy only the working subset; do not retain the original backing array.
    return array(path, key)[..., :k].astype(np.float64, copy=True)


def packaged_array(meta_path, kind):
    spec = read_json(meta_path)['kinds'][kind]
    path = str(Path(meta_path).parent / spec['file'])
    with gzip.open(ROOT / path, 'rb') as f:
        a = np.frombuffer(f.read(), dtype={'i16': '<i2', 'i8': 'i1'}[spec['dtype']]).reshape(spec['shape'])
    scale = np.asarray(spec['scale'])
    return a * scale.reshape((a.shape[0],) + (1,) * (a.ndim - 2) + (a.shape[-1],)), path


def source_constant(path, name):
    for s in ast.parse(text(path)).body:
        if isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in s.targets):
            return ast.literal_eval(s.value)
    raise ValueError(f'{path}: configuration variable {name} missing')


def energy_fraction(delta, plane):
    return np.linalg.norm(delta @ plane)**2 / np.linalg.norm(delta)**2


def depth_metrics(c, t, mu):
    a = .5 / c
    deg = np.r_[1, np.full(len(c)-2, 2), 1]
    condition, gain = [], []
    for m in mu:
        diag = a + t*deg - m
        off = np.full(len(c)-1, -t)
        depth = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
        spectrum = np.sort(abs(np.linalg.eigvalsh(depth)))
        condition.append(spectrum[-1] / spectrum[0])
        gain.append(np.linalg.norm(np.linalg.solve(depth, np.diag(a)), ord=np.inf))
    return np.array(condition), np.array(gain)


def top_two_shares(path):
    v = first_modes(path, 'vecs')
    energy = np.einsum('lnk,lnk->nk', v, v)
    return np.sort(energy, axis=0)[-2:].sum(axis=0) / energy.sum(axis=0)


def top_two(path):
    return top_two_shares(path).max()


@cache
def probe_gram_metrics():
    """Rebuild the experiment's PR walk and count k-NN walk storage separately."""
    files = [f'data/grams/r20s0b/gram_64000_{l}.npy' for l in range(len(SITES))]
    raw_hubs, pr_hubs, pr_entries = [], [], []
    dense_bytes = compact_bytes = 0
    for f in files:
        cosine = np.load(ROOT / f, mmap_mode='r', allow_pickle=False)
        n = len(cosine)
        if cosine.shape != (n, n):
            raise ValueError(f'{f}: expected a square Gram')
        nn = np.empty((n, 15), dtype=np.int32)
        q = np.empty((n, n), dtype=np.float64)
        for lo in range(0, n, 128):
            rows = slice(lo, min(lo + 128, n))
            d = 1 - np.asarray(cosine[rows])
            d[np.arange(len(d)), np.arange(lo, rows.stop)] = np.inf
            nn[rows] = np.argpartition(d, 15, axis=1)[:, :15]
            d -= np.min(d, axis=1, keepdims=True)
            # PR beta can be found directly from (sum w)^2 / sum(w^2) = 300.
            # The nearest allowed point has w=1, so underflow is harmless.
            low, high = np.zeros((len(d), 1)), np.full((len(d), 1), 512.)
            for _ in range(36):
                mid = (low + high) / 2
                w = np.exp(-mid * d)
                pr = w.sum(axis=1)**2 / np.einsum('ij,ij->i', w, w)
                low = np.where(pr[:, None] > 300, mid, low)
                high = np.where(pr[:, None] > 300, high, mid)
            w /= w.sum(axis=1, keepdims=True)
            np.testing.assert_allclose(1 / np.einsum('ij,ij->i', w, w), 300, rtol=1e-7)
            q[rows] = w
        raw_hubs.append(np.bincount(nn.ravel(), minlength=n).max())
        edge = csr_matrix((np.ones(nn.size, dtype=bool), (np.repeat(np.arange(n), 15), nn.ravel())), shape=(n, n))
        undirected = edge.maximum(edge.T)
        # Sparse lazy walk: one f64 + one column int32 per union edge or
        # diagonal, N+1 int32 CSR offsets and one f64 rank-one vector.
        dense_bytes += n*n*8
        compact_bytes += (undirected.nnz + n)*12 + (n + 1)*4 + n*8
        p = (q + q.T) * .5
        del q
        scale = np.ones(n)
        for _ in range(400):
            row_sums = scale * np.einsum('ij,j->i', p, scale)
            if np.max(np.abs(row_sums - 1)) < 1e-11:
                break
            scale *= row_sums ** -.5
        else:
            raise ValueError(f'{f}: PR scaling did not converge')
        p *= scale[:, None]
        p *= scale[None, :]
        pr_entries.append(p.max())
        np.fill_diagonal(p, -np.inf)
        closest = np.argpartition(-p, 15, axis=1)[:, :15]
        pr_hubs.append(np.bincount(closest.ravel(), minlength=n).max())
        del p
    return files, raw_hubs, pr_hubs, pr_entries, dense_bytes*1e-6, compact_bytes*1e-6


def kernel(add, note):
    split = staged(f'{IV}/splits.npz')
    p2, p8, H, lab = arrays(split, 'P2', 'P8', 'H', 'labels')
    add('probe.p2', p2.size, 'R', split)
    per_class = np.unique(np.bincount(lab[p2]))
    assert len(per_class) == 1
    add('probe.per_class', per_class[0], 'R', split)
    add('probe.p8_extra', len(set(p8) - set(p2)), 'R', split)
    add('probe.held', len(H), 'R', split)
    for name, op_id, rel in [('knn15', 'r20s0-c10-knn15', f'{XV}/x3/op_c10-s0_knn15.npz'),
                             ('ea300', 'r20s0-p2-ea300', f'{IV}/joint/P2__ea300__L12/modes.npz'),
                             ('pr300', 'r20s0-p2-pr300', f'{JOINT}/modes.npz')]:
        source = staged(rel)
        local = top_two_shares(source)
        add(f'top2.p2.{name}', local.max(), 'R', source)
        pkg = f'{PKG}/{op_id}/op.json'
        plane = np.asarray(read_json(pkg)['axes']['pooled'])[:, :2]
        add(f'display.{name}', np.vdot(plane[local.argmax()], plane[local.argmax()]), 'R', source, pkg)
    refit_path = f'{INV}/refit.json'
    refit = read_json(refit_path)
    for k in (16, 64):
        for rule in ('ea300', 'pr300'):
            held = refit[f'{rule}|{k}']['held']
            add(f'refit.k{k}.{rule}.min', min(held), 'S', refit_path)
            add(f'refit.k{k}.{rule}.max', max(held), 'S', refit_path)
    comparison = np.asarray(refit['ea300|16']['held']) - refit['pr300|16']['held']
    add('refit.k16.shannon_wins', np.count_nonzero(comparison > 0), 'S', refit_path)
    loc = f'{INV}/modeloc.json'
    peaks = read_json(loc)['P8__ea400__L12']['top2']
    add('top2.p8.ea400', max(peaks[:16]), 'S', loc)
    add('top2.p8.ea400_count', sum(x > .10 for x in peaks), 'S', loc)
    files, raw_hubs, pr_hubs, pr_entries, _, _ = probe_gram_metrics()
    add('hub.raw_max', max(raw_hubs), 'R', *files)
    add('hub.raw_min', min(raw_hubs), 'R', *files)
    add('hub.pr300_max', max(pr_hubs), 'R', *files)
    add('row.pr300_final_max', max(pr_entries), 'R', *files)


def sources(add, note):
    op = staged(f'{JOINT}/modes.npz')
    c, t, mu, chain = arrays(op, 'c', 't', 'vals', 'sites')
    chain = chain.tolist()
    assert tuple(chain) == SITES
    cond, gain = depth_metrics(c, t, mu)
    for k in (16, 64, 256):
        add(f'depth.k{k}.condition', cond[:k].max(), 'R', op)
        add(f'depth.k{k}.gain', gain[:k].max(), 'R', op)
    before = staged(f'{JOINT}/coords_H.npz')
    after = staged(f'{JOINT}/coords_pgd2.npz')
    y1, s1 = (first_modes(after, k) for k in ('y', 'onestep'))
    n = y1.shape[1]
    y_full, s_full = (first_modes(before, k) for k in ('y', 'onestep'))
    y0, s0 = y_full[:, :n], s_full[:, :n]
    source_delta = s1 - s0
    cut_delta = source_delta.copy()
    cut_delta[chain.index('b7'):] = 0
    # Solve the depth system as a symmetric tridiagonal problem, with identity
    # columns for the filter weights and image columns for the two deltas.
    a = .5 / c
    deg = np.r_[1, np.full(len(c) - 2, 2), 1]
    replay, cut = np.empty_like(y0), np.empty_like(y0)
    shares = []
    for k in range(16):
        band = np.vstack([a + t * deg - mu[k], np.r_[np.full(len(c) - 1, -t), 0]])
        rhs = np.column_stack((np.diag(a), a[:, None] * source_delta[:, :, k],
                               a[:, None] * cut_delta[:, :, k]))
        w, u, v = np.split(solveh_banded(band, rhs, lower=True), [len(c), len(c) + n], axis=1)
        replay[:, :, k], cut[:, :, k] = u, v
        shares.append(np.abs(w.diagonal()) / np.abs(w).sum(axis=1))
    np.testing.assert_allclose(replay, y1 - y0, atol=1e-8, rtol=0)

    def disp(delta, ref, site):
        i = chain.index(site)
        return np.square(delta[i] / np.std(ref[i], axis=0)).mean()

    for kind, delta, base, other, sites in [
        ('joint', y1-y0, y0, y_full, ('b5',)),
        ('source', source_delta, s0, s_full, ('b5', 'b6', 'b8', 'b9')),
        ('truncated', cut, y0, y_full, ('b5',)),
    ]:
        for site in sites:
            val = disp(delta, base, site)
            add(f'attack.{kind}.{site}', val, 'R', before, after, *([op] if kind == 'truncated' else []))
            if site == 'b5':
                note(f'{kind} b5 spread: paired clean H = {val:.8g}; all H = {disp(delta, other, site):.8g}. '
                     'The experiment uses the paired clean reference (invert/adv.py).')
    add('attack.n', n, 'R', after)
    root = f'{PKG}/r20s0-p2-pr300'
    shipped, op_meta = f'{root}/ov/pgd2.json', f'{root}/op.json'
    plane = np.asarray(read_json(op_meta)['axes']['pooled'])[:, :2]
    for kind, delta in [('joint', y1-y0), ('source', source_delta)]:
        add(f'display.pgd2.{kind}', energy_fraction(delta[chain.index('b5')], plane), 'R', before, after, op_meta)
    src = f'{ASSETS}/inv-sources.json'
    add('attack.arrows', read_json(src)['emb_lead']['arrows'], 'S', src)
    add('attack.shown', len(read_json(shipped)['images']['ids']), 'R', shipped)
    conv = SITES[:SITES.index('pool')]
    rt_paths = [f'{INV}/rt/{P8}/{s}__K16.json' for s in conv]
    for tag, weights, paths, tier in [('p2', np.mean(shares, axis=0)[:len(conv)], [op], 'R'),
                                    ('p8', [read_json(p)['E1|share_ll'] for p in rt_paths], rt_paths, 'S')]:
        for name, f in [('min', min), ('max', max)]:
            add(f'share.{tag}.conv_{name}', f(weights), tier, *paths)
    b5 = rt_paths[conv.index('b5')]
    add('patch.b5.swap', read_json(b5)['E4|swap|prog_D'], 'S', b5)


def decode_summary(add, specs):
    p = f'{INV}/decode/{P8}/summary.json'
    j = read_json(p)
    for fact, site, key in specs:
        add(fact, j[f'{site}__{site}'][key][0], 'S', p)


def decode(add, note):
    p = staged(f'{IV}/decode/{P2}/b4__b4.npz')
    cos_raw, cap_raw = arrays(p, 'H|64|krr|cos_raw', 'H|64|krr|cap_raw')
    add('small.b4', np.mean(cos_raw, dtype=np.float64), 'P', p)
    hc = staged(f'{JOINT}/coords_H.npz')
    max_p = array(hc, 'rowmax').max(axis=0)
    flagged = max_p > .5
    add('near.count', np.count_nonzero(flagged), 'P', hc)
    for name, mask in [('flagged', flagged), ('remainder', ~flagged)]:
        add(f'tail.{name}.n', np.count_nonzero(mask), 'P', hc)
        for metric, v in [('cosine', cos_raw), ('captured', cap_raw)]:
            add(f'tail.{name}.{metric}', np.average(v[mask].astype(float)), 'P', p, hc)
    root = f'{PKG}/r20s0-p2-pr300'
    package, h_pkg = f'{root}/op.json', f'{root}/ov/H.json'
    plane = np.asarray(read_json(package)['axes']['pooled'])[:, :2]
    hp, qfile = packaged_array(h_pkg, 'joint')
    b4 = hp[SITES.index('b4')]
    shown = flagged[read_json(h_pkg)['sample']['pos']]
    add('near.sample', len(b4), 'R', h_pkg, qfile)
    add('near.shown', shown.sum(), 'R', h_pkg, hc)
    add('near.projected_energy', energy_fraction(b4, plane), 'R', package, h_pkg, qfile)
    rad = np.linalg.norm(b4 @ plane, axis=1)
    add('near.projected_top', shown[np.argsort(rad)[-shown.sum():]].sum() if shown.any() else 0,
        'R', package, h_pkg, qfile, hc)
    d = array(hc, 'y')[SITES.index('b4'), :, :64]
    add('near.top20', flagged[np.argsort(np.linalg.norm(d, axis=1))[-20:]].sum(), 'R', hc)
    split, image_archive = staged(f'{IV}/splits.npz'), staged(f'{IV}/acts/c10/meta.npz')
    probes, held = arrays(split, 'P2', 'H')
    images = array(image_archive, 'images')
    probe_pixels = {images[j].tobytes() for j in probes}
    add('tail.identical', sum(images[i].tobytes() in probe_pixels for i in held), 'R', split, image_archive)
    experiment = 'invert/modal_invert.py'
    shape = source_constant(experiment, 'SHAPES')
    for site in ('b4', 'pool', 'logits'):
        add(f'dimension.{site}', math.prod(shape[site]), 'S', experiment)
    decode_summary(add, [('large.b4', 'b4', 'H|64|krr|cos_raw'),
                         ('large.pool', 'pool', 'H|64|krr|cos_raw'),
                         ('large.pool_pca', 'pool', 'H|64|pca|cos_raw'),
                         ('large.b4_agree', 'b4', 'H|64|krr|agree'),
                         ('large.b4_mlp', 'b4', 'H|64|mlp|agree')])


def wavelets(add, note):
    """Diffusion-wavelet inversion: recompute from the per-site stage outputs (the generator reads the collected
    data/invert/dw_results.json). Means from the float32 per-image exports carry ~1e-7 rounding."""
    base = f'{INV}/dw/{P8}'
    js = {s: read_json(f'{base}/{s}.json') for s in SITES}
    f32 = dict(raw_atol=2e-6, raw_reason='float32 per-image export')

    def mean(npz, key):
        return float(np.mean(array(npz, key), dtype=np.float64))

    wl, rl, mid = [], [], []
    for s in SITES:
        npz = f'{base}/{s}.npz'
        for cell in ('joint|64', 'source|64'):
            lead = mean(npz, f'q1|{cell}|lead|None|cos')
            wl.append(mean(npz, f'q1|{cell}|wbest|None|cos') - lead)
            d = mean(npz, f'q1|{cell}|ridge|cos') - lead
            rl.append(d)
            if cell == 'joint|64' and s in ('b4', 'b5', 'b6', 'b7', 'b8'):
                mid.append(d)
    p = f'{base}/<site>.npz'
    add('q1.wbest.lo', min(wl), 'P', p, **f32)
    add('q1.wbest.hi', max(wl), 'P', p, **f32)
    add('q1.ridge.lo', min(rl), 'P', p, **f32)
    add('q1.ridge.hi', max(rl), 'P', p, **f32)
    add('q1.ridge.b4b8_lo', min(mid), 'P', p, **f32)
    add('q1.ridge.b4b8_hi', max(mid), 'P', p, **f32)

    def level(s, A):
        return next(lv for lv in js[s]['q2']['levels'] if lv['A'] == A)
    early, conv = SITES[:9], SITES[1:9]
    pj = f'{base}/<site>.json'
    ks = [level(s, 2.0)['k'] for s in early]
    add('q2.a2.k_lo', min(ks), 'S', pj)
    add('q2.a2.k_hi', max(ks), 'S', pj)
    cos2 = [mean(f'{base}/{s}.npz', f"q2|{level(s, 2.0)['k']}|cos") for s in early]
    add('q2.a2.cos_lo', min(cos2), 'P', p, pj, **f32)
    add('q2.a2.cos_hi', max(cos2), 'P', p, pj, **f32)
    rt32 = [level(s, 32.0)['rt']['total'] for s in conv]
    add('q2.a32.rt_lo', min(rt32), 'S', pj)
    add('q2.a32.rt_hi', max(rt32), 'S', pj)

    def e256(s, key):
        e = js[s]['q3']['energy'][key]
        return e['share'][e['n'].index(256)]
    gap = [e256(s, 'eig|None') - e256(s, 'qr|None') for s in SITES]
    qr_rand = [e256(s, 'qr|None') - np.mean([e256(s, f'rand{i}|None') for i in range(5)]) for s in SITES]
    add('q3.eig_wins', sum(g > 0 for g in gap), 'S', pj)
    add('q3.qr_rand.lo', min(qr_rand), 'S', pj)
    add('q3.qr_rand.hi', max(qr_rand), 'S', pj)
    span = max(max(js[s]['checks']['q2_qr_vs_eig_rel'], js[s]['checks']['q2_rand_vs_eig_rel'],
                   *(v for c in ('joint|64', 'source|64') for v in js[s]['q1'][c]['checks']['complete_band_rel'].values()))
               for s in SITES)
    add('ctl.span', span, 'S', pj)
    n90 = [float(np.median(array(f'{base}/{s}.npz', f'loc|{op}|qr|n90'))) for s in SITES for op in ('site', 'joint|64', 'source|64')]
    add('loc.qr.lo', min(n90), 'P', p)
    add('loc.qr.hi', max(n90), 'P', p)
    note('Q1 differences and Q2 cosines are recomputed from per-image float32 scores; round trips, energy shares, band '
         'ranks and controls are read from the per-site stage JSON (not the collected dw_results.json the generator uses).')


def ood(add, note):
    decode_summary(add, [('svhn.b4', 'b4', 'svhn|64|krr|cos_raw'), ('h.b4', 'b4', 'H|64|krr|cos_raw'),
                         ('c100.b9', 'b9', 'c100|64|krr|cos_raw'), ('pgd8.b9', 'b9', 'pgd8|64|krr|cos_raw'),
                         ('svhn.b4_captured', 'b4', 'svhn|64|krr|cap_raw'), ('h.b4_captured', 'b4', 'H|64|krr|cap_raw'),
                         ('svhn.b4_agree', 'b4', 'svhn|64|krr|agree'), ('h.b4_agree', 'b4', 'H|64|krr|agree')])
    root = f'{PKG}/r20s0-p2-pr300'
    op, svhn = f'{root}/op.json', f'{root}/ov/svhn.json'
    probe, pf = packaged_array(op, 'source')
    novel, nf = packaged_array(svhn, 'source')
    i = SITES.index('b9')
    plane = np.asarray(read_json(op)['axes']['pooled'])[:, :2]
    for key, p, s in [('full', probe[i], novel[i]), ('plane', probe[i] @ plane, novel[i] @ plane)]:
        metric = (np.std(s, axis=0) / np.std(p, axis=0)) ** 2
        add(f'display.svhn.{key}', metric.mean(), 'R', op, svhn, pf, nf)
    before = staged(f'{JOINT}/coords_H.npz')
    for budget in (2, 8):
        after = staged(f'{JOINT}/coords_pgd{budget}.npz')
        for key, kind in [('y', 'joint'), ('onestep', 'source')]:
            attacked = first_modes(after, key)[i]
            delta = attacked - first_modes(before, key)[i, :len(attacked)]
            add(f'display.pgd{budget}.{kind}', energy_fraction(delta, plane), 'R', before, after, op)
    p = f'{ASSETS}/inv-ood.json'
    add('attack.arrows', read_json(p)['emb_attacks']['arrows'], 'S', p)


def edits(add, note):
    p = f'{INV}/rt/{P8}/b4__K64.json'
    summary = read_json(p)
    for k, method, stat in [('residual', 'resid', 'p_b'), ('match', 'resid+match', 'p_b'),
                            ('miss_before', 'resid', 'miss_S'), ('miss_after', 'resid+match', 'miss_S'),
                            ('joint_before', 'resid', 'miss_D'), ('joint_after', 'resid+match', 'miss_D'),
                            ('inferred_miss', 'resid+match_req', 'miss_S'), ('inferred_prob', 'resid+match_req', 'p_b')]:
        add(f'b4.{k}', summary[f'E4|{method}|{stat}'], 'S', p)
    root = f'{PKG}/r20s0-p2-pr300'
    f, op, fig = f'{root}/ov/edit-b4-b.json', f'{root}/op.json', f'{ASSETS}/inv-edits.json'
    donors = read_json(f)['images']['ids']
    add('display.b4.n', len(donors), 'R', f)
    add('display.b4.donors', len(set(donors)), 'R', f)
    add('display.arrows', read_json(fig)['emb_b4']['arrows'], 'S', fig)
    plane = np.asarray(read_json(op)['axes']['pooled'])[:, :2]
    p = f'data/stretch/rt_points/{P2}/b4__K16.npz'
    before = staged(f'{JOINT}/coords_H.npz')
    split = staged(f'{IV}/splits.npz')
    logits = f'{INV}/meta/c10_logits.npy'
    pred = np.load(ROOT / logits, allow_pickle=False).argmax(axis=1)[array(split, 'H')]
    methods, se, pb, pairpos, pair_ok, meta = arrays(p, 'methods', 's_edit', 'p_b', 'pair_pos', 'pair_ok', 'meta')
    meta = json.loads(str(meta))
    a, b = pairpos.T
    keep = pred[a] != pred[b]
    np.testing.assert_array_equal(keep, pair_ok)
    li = meta['sites'].index('b4')
    src = first_modes(before, 'onestep')[li]
    methods = methods.tolist()
    joint_a, joint_edited = arrays(p, 'y_a', 'y_patched')
    for kind, delta in [('source', se[methods.index('resid')] - se[methods.index('none')]),
                        ('joint', joint_edited[methods.index('resid'), li] - joint_a[li])]:
        add(f'display.b4.{kind}', energy_fraction(delta[keep], plane), 'R', p, op)
    swap = se[methods.index('swap')]
    np.testing.assert_allclose(swap, src[b], atol=1e-8, rtol=0)
    spread = src[:meta['m_full']].std(axis=0, ddof=1)  # torch.std default in stage_rt.py
    reference = 'data/stretch/ref_rt/b4__K16.npz'
    for k, method in [('residual', 'resid'), ('match', 'resid+match')]:
        i = methods.index(method)
        add(f'replay.b4.{k}', np.mean(pb[i, keep], dtype=float), 'P', p, split, logits)
        miss = np.mean(((se[i, keep] - swap[keep]) / spread) ** 2)
        archived = np.nanmean(array(reference, f'E4|{method}|miss_S')[:len(keep)])
        np.testing.assert_allclose(miss, archived, rtol=1e-6, atol=1e-13)
        add(f'replay.b4.{k}_miss', miss, 'R', p, before, split, logits, reference)
        alt = np.mean(((se[i, keep] - src[b[keep]]) / spread) ** 2)
        note(f'b4 {method} mean source miss: use rerun full swap {miss:.12g}, versus archived clean source '
             f'{alt:.12g}; both round the same. The full swap matches clean source to 1e-8 absolute per coordinate.')
    note('The 64 displayed rerun pairs are a prefix of a separate P2/K16 run, not independent evidence for the P8/K64 tiles.')


def x1(add, note):
    comp = staged(f'{XV}/compare/c10.npz')
    nets, labels = arrays(comp, 'nets', 'labels')
    probes = staged(f'{XV}/probes.npz')
    n = len(array(probes, 'c10_idx'))
    assert len(labels) == n
    add('sample.networks', len(nets), 'R', comp)
    add('sample.probe', len(labels), 'R', comp, probes)
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    within = np.zeros(n, dtype=int)
    for c in sorted(set(labels)):
        pos = np.flatnonzero(labels == c)
        within[pos] = rng.permutation(pos)
    train, test = (np.sort(half) for half in np.split(rng.permutation(n), 2))
    np.testing.assert_array_equal(perm, array(comp, 'perm'))
    np.testing.assert_array_equal(within, array(comp, 'within'))
    k = 16  # analysis K selected in xp/stage_compare.py, not the stored mode count
    ref, zoo = 'c10-s0', 'c10-s1'
    paths = {net: staged(f'{XV}/embed/{net}/c10/op_knn15_trunk.npz') for net in nets}
    modes = {net: first_modes(path, 'vecs', k) for net, path in paths.items()}
    packaged = f'{PKG}/x1-{ref}-trunk/op.json'
    chain = tuple(read_json(packaged)['chain'])
    assert chain == SITES[:-2]
    assert all(tuple(array(path, 'sites')) == chain for path in paths.values())
    assert all(v.shape == (len(chain), n, k) for v in modes.values())
    add('layers', len(chain), 'R', packaged, paths[ref])
    add('sample.modes', modes[ref].shape[-1], 'R', paths[ref])
    add('sample.half', test.size, 'R', comp)
    stem, last = chain.index('stem'), chain.index('b9')
    endpoints = (stem, last)
    idx = {net: i for i, net in enumerate(nets)}

    def run_pairs(names, a, b):
        def group(net):
            return net.split('-')[0].removesuffix('x')

        return [(u, v) for u, v in combinations(names, 2) if {group(u), group(v)} == {a, b}]

    def split(mapping):
        return ({net: v[:, mapping[train]].reshape(-1, k) for net, v in modes.items()},
                {net: v[:, mapping[test]] for net, v in modes.items()})

    a_train, a_test = split(np.arange(n))
    raw, shuffled, in_class, nn, cka = arrays(
        comp, 'knn15_trunk_cos', 'knn15_trunk_cos_perm', 'knn15_trunk_cos_within', 'nn', 'cka')

    def cosine(a, b):
        return (np.einsum('lnk,lnk->l', a, b) /
                (np.linalg.norm(a, axis=(1, 2)) * np.linalg.norm(b, axis=(1, 2))))

    def replay(a, b, b_split, archive):
        b_train, b_test = b_split
        q, _ = orthogonal_procrustes(b_train[b], a_train[a])
        aa, bb = a_test[a], b_test[b] @ q
        cos = cosine(aa, bb)
        np.testing.assert_allclose(cos, archive[idx[a], idx[b]], atol=1e-6, rtol=0)
        return cos, bb

    matched = (a_train, a_test)
    reference = modes[ref]
    per_site = np.linalg.norm(reference.reshape(len(chain), -1), axis=1)
    _, _, axes_t = np.linalg.svd((reference / per_site[:, None, None]).reshape(-1, k), full_matrices=False)
    plane = axes_t[:2].T
    layer = reference[last]
    _, _, layer_axes_t = np.linalg.svd(layer - layer.mean(axis=0), full_matrices=False)
    layer_plane = layer_axes_t[:2].T
    for net, l in [('c100-s0', last), ('svhn-s0', last), (zoo, stem)]:
        cos, aligned = replay(ref, net, matched, raw)
        a, b = a_test[ref][l:l+1], aligned[l:l+1]
        key = f'projection.{net.replace("-", "_")}.{chain[l]}'
        files = (comp, paths[ref], paths[net])
        add(f'{key}.full', cos[l], 'R', *files)
        add(f'{key}.display', cosine(a @ plane, b @ plane)[0], 'R', *files)
        if net == 'c100-s0':
            add(f'{key}.display_layer', cosine(a @ layer_plane, b @ layer_plane)[0], 'R', *files)
            add('ref.c100_s0.b9', cos[l], 'R', *files)
        if net == zoo:
            within_cos, _ = replay(ref, zoo, split(within), in_class)
            for ix in endpoints:
                add(f'zoo.raw.{chain[ix]}', cos[ix], 'R', *files)
                add(f'zoo.within.{chain[ix]}', within_cos[ix], 'R', *files)
    extra = 'c10x-s0'
    add('ref.c10x_s0.stem', replay(ref, extra, matched, raw)[0][stem], 'R', comp, paths[ref], paths[extra])

    pair_groups = [('c10', 'c10'), ('c10', 'c100'), ('c10', 'in32'), ('c10', 'svhn'),
                   ('c100', 'c100c'), ('c100', 'c100'), ('svhn', 'svhn')]
    for a, b in pair_groups:
        pairs = run_pairs(nets, a, b)
        scores = np.mean([replay(u, v, matched, raw)[0] for u, v in pairs], axis=0)
        files = [paths[net] for net in nets if any(net in uv for uv in pairs)]
        for l in endpoints:
            add(f'pair.{a}_{b}.{chain[l]}', scores[l], 'R', comp, *files)
        # Trunk joint agreement fits across all sites; the stem-only controls
        # are separate comparison-level summaries (not probe rows).
        if a == 'c10' and a != b:
            for key, metric in [('nn', nn), ('cka', cka)]:
                add(f'stem.{b}.{key}', np.mean([metric[idx[u], idx[v], stem, stem] for u, v in pairs]), 'S', comp)
        if a == 'c10' and b in ('c10', 'c100'):
            # CIFAR-10 lists can cross-check the cited summaries, but the
            # CIFAR-100 side of the cross-training comparison wasn't staged.
            if b == 'c10':
                knn_paths = {net: staged(f'{XV}/embed/{net}/c10/knn.npy') for net in nets
                             if any(net in uv for uv in pairs)}
                knn = {net: np.load(ROOT / path, allow_pickle=False) for net, path in knn_paths.items()}
            for l in endpoints:
                values = [nn[idx[u], idx[v], l, l] for u, v in pairs]
                evidence = [comp]
                if b == 'c10':
                    overlaps = [np.mean((knn[u][l, :, :, None] == knn[v][l, :, None, :]).any(axis=-1))
                                for u, v in pairs]
                    np.testing.assert_array_equal(np.asarray(overlaps, dtype=nn.dtype), values)
                    evidence.extend(knn_paths.values())
                add(f'nn.{a}_{b}.{chain[l]}', np.mean(values), 'S', *evidence)

    # A fixed permutation of B is not its inverse: both pair orders matter.
    permuted = split(perm)
    null_scores = [replay(a, b, permuted, shuffled)[0][last] for a in nets for b in nets if a != b]
    null_b9 = np.mean(null_scores)
    add('null.perm.b9', null_b9, 'R', comp, *paths.values())

    from scipy.optimize import linear_sum_assignment

    figure = f'{ASSETS}/x1-data.json'
    payload = read_json(figure)
    # Chart arrays are serialized at full double precision. Allow only a
    # 1e-10 absolute difference for independent FP64 fits and reductions.
    figure_atol = 1e-10

    def object_field(obj, key):
        value = obj.get(key)
        return value if isinstance(value, dict) else {}

    def figure_row(key, ok, description, *inputs):
        add(f'@figure.{key}', bool(ok), 'R', figure, *inputs, literal=(description, True))

    def figure_values(key, value, expected, *inputs, replayed=None, unordered=False):
        expected = np.asarray(expected)
        targets = (expected,) if replayed is None else (expected, np.asarray(replayed))
        try:
            actual = np.asarray(value)
        except (TypeError, ValueError):
            actual = np.asarray(None)
        error = float('inf')
        if actual.shape == expected.shape and actual.dtype.kind in 'fiu' and np.isfinite(actual).all():
            if unordered:
                # Match whole traces one-to-one; duplicates cannot stand in
                # for a missing pair, and permuting the trace order is fine.
                errors = np.maximum.reduce([np.abs(actual[:, None] - target).max(axis=-1)
                                            for target in targets])
                i, j = linear_sum_assignment(errors > figure_atol)
                error = errors[i, j].max()
            else:
                error = max(np.max(np.abs(actual - target)) for target in targets)
        figure_row(key, error <= figure_atol, f'all values within {figure_atol:g} absolute', *inputs)
        if error > figure_atol:
            reason = (f'matched max absolute error {error:.12g}' if np.isfinite(error) else
                      f'expected finite numeric data of shape {expected.shape}, got shape {actual.shape}')
            note(f'figure.{key}: {reason}')

    panel_nets = (ref, zoo, 'c100-s0', 'in32-s0', 'svhn-s0', 'init-s0')
    panel_ops = tuple(f'x1-{net}-trunk' for net in panel_nets)
    panels = object_field(payload, 'maps').get('panels')
    panels_ok = isinstance(panels, list) and all(isinstance(p, dict) and isinstance(p.get('op'), str) for p in panels)
    ops = [p['op'] for p in panels] if panels_ok else []
    panel_layout_ok = (ops[:1] == [panel_ops[0]] and Counter(ops) == Counter(panel_ops) and
                       'agree' in panels[0] and panels[0]['agree'] is None)
    figure_row('maps.panels', panel_layout_ok, 'expected map panels with unscored reference first')
    panels_by_op = dict(zip(ops, panels)) if panels_ok else {}
    for net, op in zip(panel_nets[1:], panel_ops[1:]):
        figure_values(f'maps.{op}.agree', panels_by_op.get(op, {}).get('agree'), raw[idx[ref], idx[net]],
                      comp, paths[ref], paths[net], replayed=replay(ref, net, matched, raw)[0])

    # Each tuple is (training condition A, training condition B, display set).
    # Series order is part of the chart specification; `set` alone is not
    # unique on the label chart (both coarse-label curves share it).
    chart_specs = {
        'story_trend': {
            'series': [('c10', b, b) for b in ('c10', 'c100', 'in32', 'svhn', 'init')],
            'extra': [('c10', b, b) for b in ('anim', 'veh', 'c100c', 'rand')],
        },
        'story_labels': {
            'series': [('c100', 'c100c', 'c100c'), ('c100', 'c100', 'c100'),
                       ('c100c', 'c100c', 'c100c'), ('c10', 'c100', 'init')],
            'extra': [],
        },
    }
    for chart, specs in chart_specs.items():
        chart_data = object_field(payload, chart)
        for field, series_spec in specs.items():
            series = chart_data.get(field, [] if not series_spec else None)
            layout_ok = (isinstance(series, list) and all(isinstance(s, dict) for s in series) and
                         [s.get('set') for s in series] == [s for _, _, s in series_spec])
            key = f'{chart}.{field}'
            figure_row(key, layout_ok, 'expected series count and display set order')
            if not layout_ok:
                continue
            for spec, shown in zip(series_spec, series):
                a, b, _ = spec
                pairs = run_pairs(nets, a, b)
                archive = np.stack([raw[idx[u], idx[v]] for u, v in pairs])
                rebuilt = np.stack([replay(u, v, matched, raw)[0] for u, v in pairs])
                involved = {net for pair in pairs for net in pair}
                files = (comp, *(paths[net] for net in nets if net in involved))
                series_key = f'{key}.{a}_{b}'
                figure_values(f'{series_key}.y', shown.get('y'), archive.mean(axis=0),
                              *files, replayed=rebuilt.mean(axis=0))
                figure_values(f'{series_key}.pairs', shown.get('pairs'), archive,
                              *files, replayed=rebuilt, unordered=True)
    floor = object_field(object_field(payload, 'story_trend'), 'floor')
    archived_null = shuffled[:, :, last][~np.eye(len(nets), dtype=bool)].mean()
    figure_values('story_trend.floor.y', floor.get('y'), archived_null,
                  comp, *paths.values(), replayed=null_b9)

    summary_path = staged('local/xp/out/x1_summary.json')
    summary = read_json(summary_path)
    svhn_path = 'xp/out/compare/svhn.npz'
    svhn_nets, svhn_scores = arrays(svhn_path, 'nets', 'knn15_trunk_cos')
    svhn_idx = {net: i for i, net in enumerate(svhn_nets)}
    cells = summary['measures']['svhn']['cells']['joint_knn15_trunk']
    for a, b in [('c10', 'anim'), ('c10', 'veh'), ('c10', 'in32'), ('svhn', 'svhn')]:
        value = cells[f'{a}|{b}']['mean'][last]
        pairs = [(svhn_idx[u], svhn_idx[v]) for u, v in run_pairs(svhn_nets, a, b)]
        # X1 summary rounds the upper-triangle pair mean to four decimals.
        crosscheck = np.mean([svhn_scores[i, j, last] for i, j in pairs])
        np.testing.assert_equal(np.round(crosscheck, 4), value)
        add(f'probe.svhn.{a}_{b}', value, 'S', summary_path, svhn_path)

    training = summary['training']
    for key, net in [('usual', 'c100-s0'), ('in32', 'in32-s0')]:
        add(f'schedule.{key}', training[net]['steps'], 'S', summary_path)
    recipe = 'xp/modal_train.py'
    train_fn = next(s for s in ast.parse(text(recipe)).body if isinstance(s, ast.FunctionDef) and s.name == 'train')
    # `bs` is the first target in a tuple assignment, not a module constant.
    batch = next(ast.literal_eval(val) for s in train_fn.body if isinstance(s, ast.Assign)
                 for target in s.targets if isinstance(target, ast.Tuple) and isinstance(s.value, ast.Tuple)
                 for name, val in zip(target.elts, s.value.elts) if isinstance(name, ast.Name) and name.id == 'bs')
    add('schedule.batch', batch, 'S', recipe)
    for net in nets:
        if net.startswith('init-'):
            continue
        if net == ref:
            path = 'data/r20s0b/curves.json'
            final = read_json(path)['checkpoints'][-1]
            assert final['step'] == 64000
            accuracy = final['val_acc']
        elif net == zoo:
            path = 'data/stnets/r20s1/info.json'
            accuracy = read_json(path)['test_acc']
        else:
            path, accuracy = summary_path, training[net]['test_acc']
        add(f'acc1.{net.replace("-", "_")}', accuracy, 'S', path)


def x3(add, note):
    p = f'{X3}/sets.npz'
    ids, labels, nat_label = arrays(p, 'S', 'labels', 'natA_y')
    op = f'{X3}/op_c10-s0_ea100.npz'
    # xp/stage_x3.py saves depth in xp/common.py:SITES order, not in the NPZ.
    chain, probe = SITES, array(op, 'probe_labels')
    add('cohort.n', len(ids), 'R', p)
    add('probe.n', len(probe), 'R', op)
    sample = f'{PKG}/r20s0-c10-ea100/ov/u8.json'
    sample_pos = np.asarray(read_json(sample)['sample']['pos'])
    add('sample.n', len(sample_pos), 'R', sample)
    fig = f'{ASSETS}/x3-adversarial.json'
    payload = read_json(fig)
    density = payload['emb_lead']['arrows']
    # Same deterministic picking rule as the shipped renderer, not stage or
    # generator sampling. A smaller density takes a permutation prefix.
    renderer = 'site/js/embfig.js'
    stride = int(re.search(r'\(j \* (\d+)\) % n < k', text(renderer))[1])
    shown = sample_pos[(np.arange(len(sample_pos)) * stride % len(sample_pos)) < density]
    add('projection.arrows', len(shown), 'R', sample, fig, renderer)
    clean_path = f'{X3}/c10-s0_clean.npz'
    clean = array(clean_path, 'ea100_site_y')
    add('metric.k', clean.shape[-1], 'R', clean_path)
    rng = np.random.default_rng(0)
    same = rng.integers(len(ids), size=(40000, 2))
    i, j = same.T
    good = (i != j) & (labels[i] == labels[j])
    unit = np.median(np.linalg.norm(clean[:, i[good]] - clean[:, j[good]], axis=-1), axis=1)
    distances = {}
    for name in ('u8', 'n8'):
        f = f'{X3}/c10-s0_{name}.npz'
        moved = array(f, 'ea100_site_y') - clean
        full = np.median(np.linalg.norm(moved, axis=-1), axis=1)
        arrows = np.median(np.linalg.norm(moved[:, shown, :2], axis=-1), axis=1)
        distances[name] = (full, arrows, f)
        for site in ('b6', 'b7', 'b9'):
            l = chain.index(site)
            add(f'disp.{name}.{site}', full[l] / unit[l], 'R', p, clean_path, f)
    adv, noise = distances['u8'], distances['n8']
    for l, site in enumerate(chain):
        if site in ('b6', 'b7', 'b9'):
            for axis, jj in [('full', 0), ('arrows', 1)]:
                files = [clean_path, adv[2], noise[2]] + ([sample, fig, renderer] if jj else [])
                add(f'projection.{site}.{axis}', float(adv[jj][l]) / noise[jj][l], 'R', *files,
                    raw_atol=1e-6, raw_reason='fp32 norms and reduction')
    ua, na, ub = (f'{X3}/c10-{net}_{s}.npz' for net, s in [('s0', 'u8'), ('s0', 'natA'), ('s1', 'u8')])
    la, ma = arrays(ua, 'logits', 'ea100_mass')
    dst = la.argmax(axis=1)
    success = dst != labels
    m = ma[:, success].transpose(1, 0, 2)
    a, b, idx = labels[success], dst[success], np.arange(success.sum())
    # The last violation defines where a persistent switch can begin.
    sw = np.where(m[idx, :, b] <= m[idx, :, a], np.arange(len(chain)), -1).max(axis=1) + 1
    lower_median = sorted(sw)[(len(sw) - 1) // 2]
    add('switch.u8.median', (*chain, 'Never')[lower_median], 'P', p, ua, op)
    add('switch.u8.by_b6', np.mean(sw <= chain.index('b6')), 'P', p, ua, op)
    top = np.where(m[idx, :, b] < m.max(axis=2) - 1e-12, np.arange(len(chain)), -1).max(axis=1) + 1
    ordered = (*chain, 'Never')
    b6 = chain.index('b6')
    note(f'Persistent destination>source: lower median {ordered[lower_median]}, by b6 {np.mean(sw <= b6):.6g}; '
         f'persistent destination is top class: lower median {ordered[np.sort(top)[(len(top)-1)//2]]}, '
         f'by b6 {np.mean(top <= b6):.6g}. The tile specifies the true-class rule.')
    # The producer reduces float32 class masses along depth-major, strided
    # rows. Four fp32 eps at unit scale allow for its accumulation order;
    # we independently take the mean in float64.
    mass_atol = 4 * np.finfo(np.float32).eps
    add('mass.u8.logits.destination', np.mean(m[idx, -1, b], dtype=float), 'P', p, ua, raw_atol=mass_atol)
    ln, mn = arrays(na, 'logits', 'ea100_mass')
    dn = ln.argmax(axis=1)
    err = np.flatnonzero(dn != nat_label)
    add('mass.natural.logits.destination', np.mean(mn[-1, err, dn[err]], dtype=float), 'P', p, na, raw_atol=mass_atol)
    pred1 = array(ub, 'logits').argmax(axis=1)
    add('transfer.u8.flip', np.mean(pred1[success] != labels[success]), 'R', p, ua, ub)
    note(f'Seed 1 any flip = {np.mean(pred1[success] != labels[success]):.6g}; same destination = '
         f'{np.mean(pred1[success] == dst[success]):.6g}. The tile says any flip.')
    images = arrays(p, 'img_u8', 'img_clean')
    add('@literal.epsilon_u8', np.max(np.abs(images[0].astype(np.int16) - images[1])).item(), 'R', p,
        literal=('8/255', 8))
    note('The 8/255 budget is consistent with the saved uint8 attack/clean difference; the exact float PGD inputs were not saved.')
    stretch = 'data/stretch/x3'
    attack = f'{stretch}/c10-s0_u8_pr100.npz'
    ss = f'{stretch}/sets.npz'
    truth = array(ss, 'labels')
    pred = array(attack, 'logits').argmax(axis=-1)
    good = truth != pred
    row = np.arange(np.count_nonzero(good))
    switched = {}
    for key in ('ea100', 'pr100', 'knn15'):
        m = array(attack, f'{key}_mass')[:, good].transpose(1, 0, 2)
        # The final failure index of destination > true determines the first
        # persistent switch. Never is one bin past logits.
        beat = m[row, :, pred[good]] > m[row, :, truth[good]]
        switched[key] = len(SITES) - np.argmin(np.column_stack([beat[:, ::-1], np.zeros(len(row), bool)]), axis=1)
    medians = {np.sort(v)[(len(v)-1)//2] for v in switched.values()}
    if len(medians) != 1:
        raise ValueError(f'matched kernel switch medians differ: {medians}')
    add('rerun.switch.common_median', (*SITES, 'Never')[medians.pop()], 'P', ss, attack)
    for key in ('pr100', 'knn15'):
        gap = np.abs(switched[key] - switched['ea100'])
        add(f'rerun.switch.{key}.different', np.mean(gap > 0), 'P', ss, attack)
        add(f'rerun.switch.{key}.two_plus', np.mean(gap >= 2), 'P', ss, attack)
    for key, name in [('ea100', 'ea'), ('knn15', 'knn')]:
        p = f'{X3}/op_c10-s0_{key}.npz'
        c, t, mu = arrays(p, 'c', 't', 'vals')
        add(f'depth.{name}_cond', depth_metrics(c, t, mu[:16])[0].max(), 'R', p)
    p = f'{X3}/DONE'
    done = read_json(p)
    add('depth.replay', max(done[f'c10-s0_{key}_replay'] for key in ('ea100', 'knn15')), 'S', p)
    for kernel_name in ('ea100', 'pr100'):
        run_op = f'{stretch}/op_c10-s0_{kernel_name}.npz'
        add(f'rerun.concentration.{kernel_name}.joint', top_two(run_op), 'R', run_op)
        v = first_modes(run_op, 'site_vec')
        e = np.square(v)
        add(f'rerun.concentration.{kernel_name}.site', (np.sort(e, axis=1)[:, -2:, :].sum(axis=1) / e.sum(axis=1)).max(), 'R', run_op)
        paths = [f'{stretch}/c10-s0_{s}_pr100.npz' for s in ('clean', 'u8', 'n8')]
        clean, adv, noise = (array(p, f'{kernel_name}_site_y').astype(float) for p in paths)
        # The common clean-distance unit cancels within each site's A/N ratio.
        a_med = np.median(np.linalg.norm(adv - clean, axis=-1), axis=1)
        n_med = np.median(np.linalg.norm(noise - clean, axis=-1), axis=1)
        for site in ('b6', 'b7', 'b8', 'b9'):
            l = SITES.index(site)
            add(f'rerun.ratio.{kernel_name}.{site}', a_med[l] / n_med[l], 'R', *paths,
                raw_atol=5e-7, raw_reason='fp32 coordinate norms')


    x3_story(add, note, fig, payload.get('story'))


def x3_story(add, note, fig, payload):
    """Replay the X3 story from saved scores, coordinates, pixels, and viewer identities."""
    sets = f'{X3}/sets.npz'
    ids, y, target, nat_y, raw_pixels, adv_pixels = arrays(sets, 'S', 'labels', 'target', 'natA_y', 'img_clean', 'img_u8')
    layer_count, k = 10, 15
    rows = np.arange(len(ids))
    amounts = tuple(range(1, 9))
    doses = ('p1', 'p2', 'p3', 'p4', 'p5', 'p6', 'p7', 'u8')
    copies = ('clean', *doses, 'n8')
    variants = {s: f'{X3}/c10-s0_{s}.npz' for s in (*copies, 'u1', 'u2', 'u4', 't8', 'natA')}
    op = f'{X3}/op_c10-s0_knn15.npz'
    ref, ref_labels, linked = arrays(op, 'site_vec', 'probe_labels', 'vecs')
    probe = f'{FETCH}/{XV}/probes.npz'
    viewer = 'data/r20s0b/probe.npz'
    operator = 'r20s0-c10-knn15'
    metadata = f'{PKG}/{operator}/op.json'
    probe_info = read_json(metadata)['probe']
    archive_ids, archive_class = arrays(probe, 'c10_idx', 'c10_y')
    viewer_ids, viewer_class = arrays(viewer, 'idx', 'labels')
    assert len(ids) == 1000 and len(ref_labels) == probe_info['n'] == 2000 and probe_info['viewer_order']
    np.testing.assert_array_equal(archive_ids, viewer_ids, err_msg='X3 archive/viewer probe IDs in order')
    np.testing.assert_array_equal(archive_class, ref_labels, err_msg='X3 archive probe labels')
    np.testing.assert_array_equal(viewer_class, ref_labels, err_msg='X3 viewer probe labels')
    assert hashlib.sha256(viewer_ids.astype('<i8').tobytes()).hexdigest() == probe_info['ids_sha256']
    assert hashlib.sha256(viewer_class.astype('u1').tobytes()).hexdigest() == probe_info['labels_sha256']
    assert np.intersect1d(viewer_ids, ids).size == 0, 'X3 cohort/probe overlap'
    sample = f'{PKG}/{operator}/ov/clean.json'
    overlay = read_json(sample)
    pos = np.asarray(overlay['sample']['pos'])
    assert pos.shape == (300,) and len(set(pos)) == 300 and pos[122] == 417
    np.testing.assert_array_equal(ids[pos], overlay['images']['ids'], err_msg='X3 cohort sample IDs in order')
    classes = read_json('data/r20s0b/meta.json')['classes']

    def nearest(query, points):
        # Exhaustive Euclidean search, independent of the generator's tree.
        # cdist uses float64; squared distances give the same order as L2.
        assert query.shape[-1] == points.shape[-1] == 16
        ids_by_layer = []
        for layer in range(layer_count):
            d2 = cdist(query[layer], points[layer], metric='sqeuclidean')
            ids = np.argpartition(d2, k - 1, axis=1)[:, :k]
            order = np.take_along_axis(d2, ids, axis=1).argsort(axis=1)
            ids_by_layer.append(np.take_along_axis(ids, order, axis=1))
        return np.stack(ids_by_layer, axis=1)

    logits = {s: array(path, 'logits') for s, path in variants.items()}
    answers = {s: lg.argmax(1) for s, lg in logits.items()}
    dest = answers['u8']
    mistakes = np.array([answers[s] != y for s in doses]).T
    assert mistakes[:, -1].all() and np.array_equal(answers['clean'], y)
    first_amount = np.min(np.where(mistakes, amounts, 9), axis=1)
    noise_errors = answers['n8'] != y
    indices = {s: nearest(array(path, 'knn15_site_y'), ref) for s, path in variants.items()}

    def tally(ids, label):
        return np.count_nonzero(ref_labels[ids] == label[:, None, None], axis=-1)

    own = {s: tally(indices[s], y) for s in (*copies, 'u1', 'u2', 'u4')}
    wrong = {s: tally(indices[s], dest) for s in own}

    def switch(gap):
        return 1 + layer_count - np.cumprod((gap > 0)[..., ::-1], axis=-1).sum(axis=-1)

    def takeover(gap):
        layer = switch(gap)
        return None if layer > layer_count else int(layer)

    def curves(s, mask=slice(None)):
        return {name: data[s][mask].mean(axis=0).tolist() for name, data in [('own', own), ('wrong', wrong)]}

    gap = {s: wrong[s] - own[s] for s in own}
    mean_lead = {s: takeover(d.sum(axis=0)) for s, d in gap.items()}
    cohort = dict(layers=list(range(1, layer_count + 1)), amounts=list(amounts), fooled=mistakes.sum(0).tolist(),
                  takeover=[mean_lead[s] for s in doses], own=[curves(s)['own'] for s in doses],
                  wrong=[curves(s)['wrong'] for s in doses], clean=curves('clean'),
                  noise=dict(curves('n8'), fooled=int(np.count_nonzero(noise_errors))))
    subset = mistakes[:, 2]
    paired = {'n': int(np.count_nonzero(subset))}
    for s, amount in [('p3', 'k3'), ('u8', 'k8')]:
        paired[amount] = dict(curves(s, subset), takeover=takeover(gap[s][subset].sum(axis=0)))

    first_gap = np.stack([gap[s] for s in doses], axis=1)[rows, first_amount - 1]
    first_switch = switch(first_gap)
    first_stats = dict(by_amount=np.bincount(first_amount, minlength=9)[1:].tolist(), l10=int(np.count_nonzero(first_switch == 10)),
                       earlier=int(np.count_nonzero(first_switch < 10)), never=int(np.count_nonzero(first_switch == 11)),
                       never_own=int(np.count_nonzero(first_gap[:, -1] < 0)), never_tie=int(np.count_nonzero(first_gap[:, -1] == 0)),
                       anyearly=int(np.count_nonzero(np.max(first_gap[:, :-1], axis=1) > 0)),
                       strict=int(np.count_nonzero((np.max(first_gap[:, :-1], axis=1) < 0) & (first_gap[:, -1] > 0))))

    eligible = np.flatnonzero(~noise_errors[pos] & (y[pos] != y[pos[122]]))
    first_per_class = np.unique(y[pos[eligible]], return_index=True)[1]
    presets = [122, *np.sort(eligible[first_per_class])[:7].tolist()]
    nbrs = dict(n=len(pos), pos=pos.tolist(), label=y[pos].tolist(), dest=dest[pos].tolist(), kmin=first_amount[pos].tolist(),
                answers=np.column_stack([answers[s][pos] for s in copies]).tolist(), copies=list(copies), layers=layer_count, k=k,
                classes=classes, presets=presets, probe_op=operator,
                sprite={'clean': 'assets/fig/x_x3-adversarial_clean.png', 'u8': 'assets/fig/x_x3-adversarial_u8.png', 'cols': 20, 'size': 32},
                nn=None)  # compared in decoded form below
    expected = dict(cohort=cohort, paired=paired, firstfool=first_stats, nbrs=nbrs)
    all_doses = tuple(variants[s] for s in doses)
    maps_sources = (sets, op, *all_doses)

    def story_row(key, message, *paths):
        add(f'@story.{key}', message is None, 'R', fig, *paths, literal=('matches independent replay', True))
        if message is not None:
            note(f'story.{key}: {message}')

    def compare(actual, wanted, path):
        if type(actual) is not type(wanted):
            return f'{path}: expected {type(wanted).__name__}, got {type(actual).__name__}'
        if isinstance(wanted, dict):
            if actual.keys() != wanted.keys():
                return f'{path}: missing {sorted(wanted.keys() - actual.keys())}, extra {sorted(actual.keys() - wanted.keys())}'
            for key, value in wanted.items():
                if (mismatch := compare(actual[key], value, f'{path}.{key}')) is not None:
                    return mismatch
        elif isinstance(wanted, list):
            if len(actual) != len(wanted):
                return f'{path}: length {len(actual)}, expected {len(wanted)}'
            for i, (a, w) in enumerate(zip(actual, wanted)):
                if (mismatch := compare(a, w, f'{path}[{i}]')) is not None:
                    return mismatch
        elif actual != wanted:
            return f'{path}: {actual!r}, expected {wanted!r}'
        return None

    # Check exact keys, types and values; ratios of integer totals have no
    # inherited FP32 arithmetic and need no tolerance in the serialized curves.
    story = payload if isinstance(payload, dict) else {}
    story_row('keys', compare(dict.fromkeys(story), dict.fromkeys(expected), 'story'))
    for key in ('cohort', 'paired', 'firstfool'):
        story_row(key, compare(story.get(key), expected[key], key), *maps_sources, variants['clean'], variants['n8'])
    visible = story.get('nbrs')
    header = dict(visible, nn=None) if isinstance(visible, dict) and 'nn' in visible else visible
    story_row('nbrs', compare(header, nbrs, 'nbrs'), *maps_sources, sample, probe, viewer, metadata, variants['clean'], variants['n8'])
    sprites = [f'site/{nbrs["sprite"][s]}' for s in ('clean', 'u8')] + ['site/assets/fig/x_x3-adversarial_setup.png']
    missing = [p for p in sprites if not (ROOT / p).is_file()]
    story_row('sprites', f'missing {missing}' if missing else None, *sprites)
    wanted_ids = np.stack([indices[s][pos] for s in copies], axis=1)
    encoded = visible.get('nn') if isinstance(visible, dict) else None
    if not isinstance(encoded, str):
        error = 'nbrs.nn must be a base64 string'
    else:
        try:
            decoded = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            error = f'invalid base64: {exc}'
        else:
            if len(decoded) != wanted_ids.size * 2:
                error = f'{len(decoded)} decoded bytes, expected {wanted_ids.size * 2}'
            else:
                actual_ids = np.frombuffer(decoded, dtype='<u2').reshape(wanted_ids.shape)
                diff = actual_ids != wanted_ids
                error = None
                if np.any(diff):
                    at = np.unravel_index(diff.argmax(), diff.shape)
                    error = f'{diff.sum()} wrong IDs; first at {tuple(map(int, at))}: got {actual_ids[at]}, expected {wanted_ids[at]}'
    story_row('nbrs.nn', error, *maps_sources, sample, variants['clean'], variants['n8'])

    facts_path = f'{ASSETS}/x3-adversarial.facts.json'
    facts = read_json(facts_path)

    def count_fact(key, votes, *paths):
        total = int(np.sum(votes))
        n = len(votes)
        add(key, total / n, 'R', *paths, raw_atol=0)
        # Round the exact rational to tenths with integer arithmetic, so the
        # check is independent of the generator's Decimal quantization.
        d = (20 * total + n) // (2 * n)
        display = f'{d // 10}.{d % 10}'
        story_row(f'text.{key}', compare(facts.get(key, {}).get('text'), display, key), facts_path, *paths)

    def printed_layer(layer):
        return 'none' if layer is None else layer

    add('fool.n8', cohort['noise']['fooled'], 'R', sets, variants['n8'])
    add('noise.same_dest', int(np.count_nonzero(noise_errors & (answers['n8'] == dest))), 'R', sets, variants['n8'], variants['u8'])
    for i, s in enumerate(doses, 1):
        add(f'fool.k{i}', cohort['fooled'][i - 1], 'R', sets, variants[s])
        add(f'takeover.k{i}', printed_layer(mean_lead[s]), 'R', sets, op, variants[s], variants['u8'])
    for s, layer, names in [('clean', 10, ('own', 'dest')), ('n8', 10, ('own', 'dest')),
                             ('p3', 9, ('own', 'dest')), ('p3', 10, ('own', 'dest')),
                             ('u8', 7, ('own', 'dest')), ('u8', 8, ('dest',))]:
        for name in names:
            vals = (own if name == 'own' else wrong)[s][:, layer - 1]
            count_fact(f'count.{s}.b{layer - 1}.{name}', vals, sets, op, variants[s], variants['u8'])
    add('indiv.u8.b6', int(np.count_nonzero(gap['u8'][:, 6] > 0)), 'R', sets, op, variants['u8'])
    for i in range(1, 6):
        add(f'firstfool.k{i}', first_stats['by_amount'][i - 1], 'R', sets, *all_doses)
    for name in ('l10', 'earlier', 'never', 'never_own', 'never_tie', 'anyearly', 'strict'):
        add(f'firstfool.{name}', first_stats[name], 'R', *maps_sources)
    add('paired.n', paired['n'], 'R', sets, variants['p3'])
    for s, amount in [('p3', 'k3'), ('u8', 'k8')]:
        add(f'paired.{amount}', printed_layer(paired[amount]['takeover']), 'R', sets, op, variants['p3'], variants['u8'])

    # Compression to per-image weights keeps the same paired image draws but
    # avoids reconstructing the generator's resampled [draw, image, layer] arrays.
    draw = np.random.default_rng(241).integers(0, len(y), size=(1500, len(y)))
    weight = np.array([np.bincount(resample, minlength=len(y)) for resample in draw])
    add('boot.n', len(weight), 'R', sets)
    for s, amount, layers in [('p3', 3, (10,)), ('u8', 8, (6, 7, 8))]:
        reruns = switch(weight @ gap[s])
        for l in layers:
            add(f'boot.k{amount}.l{l}', int(np.count_nonzero(reruns == l)), 'R', sets, op, variants[s], variants['u8'])
    for i in (1, 2, 4):
        s = f'u{i}'
        add(f'fresh.k{i}', int(np.count_nonzero(answers[s] != y)), 'R', variants[s], sets)
        add(f'fresh.takeover.k{i}', printed_layer(mean_lead[s]), 'R', sets, op, variants[s], variants['u8'])

    smooth_op = f'{X3}/op_c10-s0_ea100.npz'
    smooth_ref, smooth_labels = arrays(smooth_op, 'site_vec', 'probe_labels')
    np.testing.assert_array_equal(smooth_labels, ref_labels)
    smooth_ids = {s: nearest(array(variants[s], 'ea100_site_y'), smooth_ref) for s in doses}
    smooth_dst = {s: tally(idx, dest) for s, idx in smooth_ids.items()}
    smooth_gap = {s: smooth_dst[s] - tally(idx, y) for s, idx in smooth_ids.items()}
    for s, layer in [('u8', 8), ('p3', 10)]:
        count_fact(f'smooth.{s}.b{layer - 1}.dest', smooth_dst[s][:, layer - 1], sets, smooth_op, variants[s], variants['u8'])
    add('smooth.takeover.k4', printed_layer(takeover(smooth_gap['p4'].sum(0))), 'R', sets, smooth_op, variants['p4'], variants['u8'])
    smooth_first = np.stack([smooth_gap[s] for s in doses], axis=1)[rows, first_amount - 1]
    add('maps.switch_differ', np.mean(first_switch != switch(smooth_first)), 'R', *maps_sources, smooth_op, raw_atol=0)
    linked_ids = nearest(array(variants['u8'], 'knn15_y'), linked[..., :16])
    add('linked.takeover.u8', printed_layer(takeover((tally(linked_ids, dest) - tally(linked_ids, y)).sum(0))), 'R', sets, op, variants['u8'])
    mass = array(variants['u8'], 'knn15_mass')[:layer_count].astype(float)
    link_gap = mass[:, rows, dest].mean(1) - mass[:, rows, y].mean(1)
    add('links.takeover.u8', printed_layer(takeover(link_gap)), 'P', sets, variants['u8'])

    t = tally(indices['t8'], target)
    for l in (7, 8, 9):
        count_fact(f't8.b{l}', t[:, l], sets, op, variants['t8'])
    nat_errors = answers['natA'] != nat_y
    add('nat.n', int(np.count_nonzero(nat_errors)), 'R', sets, variants['natA'])
    count_fact('nat.b9.answer', tally(indices['natA'], answers['natA'])[nat_errors, -1], sets, op, variants['natA'])

    first_logits = np.stack([logits[s] for s in doses], axis=1)[rows, first_amount - 1]
    for key, values, paths in [('u8', logits['u8'], [variants['u8']]), ('first', first_logits, all_doses),
                               ('nat', logits['natA'][nat_errors], [variants['natA']])]:
        runner_up = np.partition(values, -2, axis=1)[:, -2]
        add(f'margin.{key}', np.median(values.max(1) - runner_up), 'R', sets, *paths, raw_atol=0)
    transfer_path = f'{X3}/c10-s1_u8.npz'
    second_seed = array(transfer_path, 'logits').argmax(1)
    add('transfer.flip', int(np.count_nonzero(second_seed != y)), 'R', sets, transfer_path)
    add('transfer.same', int(np.count_nonzero(second_seed == dest)), 'R', variants['u8'], transfer_path)

    # The legacy catalogue already contains these facts; independently check
    # them too now that the new story relies on them.
    diff = adv_pixels.astype(np.int16) - raw_pixels
    add('pixel.u8.l2', np.median(np.linalg.norm(diff.reshape(len(y), -1), axis=1)) / 255, 'R', sets)
    c = raw_pixels.astype(np.int16).reshape(len(y), -1)
    sizes2 = (np.minimum(c, 8)**2 + np.minimum(255 - c, 8)**2).sum(axis=1) / 2
    add('pixel.n8.l2_rms', np.median(np.sqrt(sizes2)) / 255, 'R', sets)
    for s in ('u8', 'n8'):
        add(f'activation.{s}.b6.cosine', np.median(array(variants[s], 'actcos')[6]), 'P', variants[s])
    ij = np.random.default_rng(0).integers(len(ids), size=(40_000, 2))
    left, right = ij[(ij[:, 0] != ij[:, 1]) & (y[ij[:, 0]] == y[ij[:, 1]])].T
    clean = array(variants['clean'], 'knn15_site_y')
    scale = np.median(np.linalg.norm(clean[:, left] - clean[:, right], axis=2), axis=1)
    for s in ('u8', 'n8'):
        length = np.linalg.norm(array(variants[s], 'knn15_site_y') - clean, axis=2)
        for site in ('b6', 'b7', 'b9'):
            l = SITES.index(site)
            add(f'disp.knn15.{s}.{site}', np.median(length[l]) / scale[l], 'R', sets, variants['clean'], variants[s],
                raw_atol=5e-7, raw_reason='FP32 scaling before vs after median')

    c, t, mu = arrays(smooth_op, 'c', 't', 'vals')
    change = array(variants['u8'], 'ea100_y') - array(variants['clean'], 'ea100_y')
    degree = np.r_[1, np.full(len(c) - 2, 2), 1]
    unit = np.eye(len(c))[:, -1]
    affected = np.zeros_like(change, dtype=float)
    for i, val in enumerate(mu[:change.shape[-1]]):
        diagonal = .5 / c + t * degree - val
        band = np.stack((diagonal, np.r_[np.full(len(c) - 1, -t), 0]))
        response = solveh_banded(band, unit, lower=True)
        # Only the last row of T times the observed joint change is retained.
        forcing = diagonal[-1] * change[-1, :, i].astype(float) - float(t) * change[-2, :, i].astype(float)
        affected[:, :, i] = response[:, None] * forcing
    ratio = np.median(np.linalg.norm(affected, axis=-1), axis=1) / np.median(np.linalg.norm(change, axis=-1), axis=1)
    for site in ('stem', 'b9'):
        add(f'logits_only.{site}', ratio[SITES.index(site)], 'R', variants['clean'], variants['u8'], smooth_op)

    summary = f'{X3}_summary.json'
    add('acc.c10_s0', read_json(summary)['info']['clean_acc']['c10-s0'], 'S', summary, raw_atol=0)


X4_CLASSES = ('airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
# Numbers drawn inside the X4 static figures; the generator takes their text from the fact catalogue, so they are
# audited here like prose tokens.
X4_FIGURE_FACTS = ('pairs.per_kind', 'heim.clip.b3', 'heim.clip.b9', 'embstep.raw_b3', 'embstep.emb_b3', 'embstep.emb_b9',
                   *(f'window.b3.{s}.{q}' for s in ('b4', 'b6', 'b8', 'b9', 'logits') for q in ('median', 'max')),
                   *(f'{k}.{s}.share' for k in ('leaves', 'third') for s in ('pixels', 'stem', 'b3', 'b6', 'b8', 'b9')))
# Values on the X4 page that are definitions or transcriptions rather than measurements, with the reason.
X4_LISTED = {
    'grid.jump': 'definition: a single jump puts the whole distance into one window (100%)',
    'emb.perplexity': 'kernel parameter KERNEL in xp/stage_x4.py (ea<perplexity>)',
    'pairs.margin_min': 'eligibility constant MARGIN_MIN in xp/stage_x4.py',
    'threshold.share': 'summary threshold in xp/analyze_x4.py',
    'gain.affine.pool': 'transcribed from checks.json (the run\'s own closed-form comparison)',
    'gain.affine.b9': 'transcribed from checks.json (the run\'s own closed-form comparison)',
    'speedfd.pixels': 'stored diagnostic jvp_fd_med (computed during the run), read directly',
    'speedfd1024.pixels': 'stored diagnostic jvp_fd1024_med (computed during the run), read directly',
}


def x4_used_facts():
    """Every x4-paths fact referenced by the fragment, the card, the X4 lede bullet or a figure annotation."""
    pre = 'x.x4-paths.'
    card = read_json(f'{ASSETS}/x4-paths.json')['card']
    texts = [text(f'{FRAG}/x4-paths.html'), card['answer'], *card['numbers'], text(f'{FRAG}/_lede.html')]
    keys = {k.removeprefix(pre) for t in texts for k in TOKEN.findall(t) if k.startswith(pre)}
    return keys | set(X4_FIGURE_FACTS)


def x4(add, note):
    """Independent recomputation of every number on the X4 page (own code path, stored arrays only)."""
    from numpy.lib.stride_tricks import sliding_window_view as slide
    used = x4_used_facts()
    done = set()

    def put(key, value, tier, *paths, **kw):
        if key in used:
            add(key, value, tier, *paths, **kw)
            done.add(key)

    def fastest(steps, w):                          # largest share of the total in w consecutive steps (last axis)
        steps = steps.astype(np.float64)
        return slide(steps, w, axis=-1).sum(-1).max(-1) / steps.sum(-1)

    def softmax(z):
        z = z.astype(np.float64)
        e = np.exp(z - z.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)

    p = staged(f'{XV}/x4/pairs.npz')
    kind, pair_ids = arrays(p, 'kind', 'pair_idx')
    kinds = np.bincount(kind)
    if len(kinds) != 2 or kinds[0] != kinds[1]:
        raise ValueError(f'unequal same-/different-class strata: {kinds}')
    same, diff = kind == 0, kind == 1
    put('pairs.per_kind', kinds[0], 'R', p)
    put('pairs.unique_endpoints', np.unique(pair_ids).size, 'R', p)
    stage, analysis, gen = 'xp/stage_x4.py', 'xp/analyze_x4.py', 'site/xsite/gen_x4.py'
    put('pairs.margin_min', source_constant(stage, 'MARGIN_MIN'), 'S', stage)
    put('threshold.share', float(re.search(r"'frac_share_gt_quarter'.*?>\s*([0-9.]+)", text(analysis))[1]), 'S', analysis)
    pk = f'{PKG}/x4-pixels-suffix/paths/x4-pixels-paths.json'
    put('pairs.display', len(read_json(pk)['meta']['pair_pos']), 'R', pk)
    kernel = source_constant(stage, 'KERNEL')                       # e.g. 'ea100': Shannon perplexity 100
    put('emb.perplexity', int(re.fullmatch(r'ea(\d+)', kernel)[1]), 'S', stage)
    put('grid.jump', 1.0, 'R', stage)
    ps = {Path(f).stem.removeprefix('paths_'): str(f.relative_to(ROOT)) for f in sorted((ROOT / X4).glob('paths_*.npz'))}
    starts = [s for s in ('pixels', 'stem', 'b3', 'b6', 'b8', 'b9') if s in ps]
    if sorted(starts) != sorted(ps):
        raise ValueError(f'unexpected X4 starts {sorted(ps)}')
    put('starts.tested', len(starts), 'R', *ps.values())
    put('paths.total', len(starts) * len(kind), 'R', *ps.values())
    top, top_pre, relu, refine_raw, refine_unit, sigma_min, n_ref = 0., 0., [], 0., 0., np.inf, 0
    hits = logit_hits = 0
    thr = float(re.search(r"'frac_share_gt_quarter'.*?>\s*([0-9.]+)", text(analysis))[1])
    for s in starts:
        f = ps[s]
        d, grid, grid64, sites, kind_s, taps = arrays(f, 'd_raw', 's256', 's64', 'sites', 'kind', 'taps')
        np.testing.assert_array_equal(kind_s, kind)
        w = (grid.size - 1) // 16
        share = fastest(d, w)
        top = max(top, share.max())
        put(f'window.{s}.max', share.max(), 'P', f)
        if s == 'pixels':
            put('grid.uniform', w / (grid.size - 1), 'R', f)
            put('grid.points', grid.size, 'R', f)
            put('grid.draw', grid64.size, 'R', f)
            put('probe.n', array(f, 'probe_idx').size, 'R', f)
            put('emb.k', array(f, 'probe_site_y').shape[-1], 'R', f)
            fd, fd1024 = arrays(f, 'jvp_fd_med', 'jvp_fd1024_med')
            li = list(sites).index('logits')
            put('speedfd.pixels', fd[li], 'S', f)
            put('speedfd1024.pixels', fd1024[li], 'S', f)
        if s == 'b3':
            for site in ('b4', 'b6', 'b8', 'b9', 'logits'):
                col = share[:, list(sites).index(site)]
                put(f'window.b3.{site}.median', np.median(col), 'P', f)
                put(f'window.b3.{site}.max', col.max(), 'P', f)
        if len(taps):
            relu.append(fastest(array(f, 'relu_prev'), w).ravel())
        ref, s1024, sraw, s1024u, sunit, sig = arrays(f, 'ref_rows', 'share1024_raw', 'share_raw', 'share1024_unit', 'share_unit', 'sigma_raw')
        n_ref += ref.size
        refine_raw = max(refine_raw, np.nanmax(np.abs(s1024 - sraw[ref])))
        refine_unit = max(refine_unit, np.nanmax(np.nanmedian(np.abs(s1024u - sunit[ref]), axis=0)))
        sigma_min = min(sigma_min, np.nanmin(sig))
        later = np.array([x not in ('logits', s) for x in sites])
        hits += int((sunit[:, later] > thr).any(1).sum())
        logit_hits += int((sunit[:, np.asarray(sites) == 'logits'] > thr).sum())
        pred, lab = arrays(f, 'pred', 'labels')
        out_same = pred[same] != lab[same, :1]
        leave = out_same.any(1)
        put(f'leaves.{s}.share', leave.mean(), 'P', f)
        put(f'leaves.{s}.n', leave.sum(), 'P', f)
        other = (pred[diff] != lab[diff, :1]) & (pred[diff] != lab[diff, 1:])
        put(f'third.{s}.share', other.any(1).mean(), 'P', f)
        if leave.any():
            put(f'leave_stretch.{s}.median', np.median(out_same[leave].sum(1) / pred.shape[1]), 'P', f)
    allp = list(ps.values())
    put('window.max', top, 'P', *allp)
    relu = np.concatenate(relu)
    put('relu.window.median', np.median(relu), 'P', *allp)
    put('relu.window.max', relu.max(), 'P', *allp)
    put('relu.window.n', relu.size, 'P', *allp)
    put('refine.n', n_ref, 'P', *allp)
    put('refine.raw_max', 100 * refine_raw, 'P', *allp)
    put('refine.max_median', refine_unit, 'P', *allp)
    put('sharp.min', sigma_min, 'P', *allp)
    put('pre_logits.n', hits, 'P', *allp)
    put('logits.n', logit_hits, 'P', *allp)

    # outputs: KL from the start of the line, the steepest b3 line, the affine b9 drop, clipped curves
    kl_top = source_constant(gen, 'KL_TOP')
    f3, f9 = ps['b3'], ps['b9']
    probs = {}
    for s, f in (('b3', f3), ('b9', f9)):
        lg, lab = arrays(f, 'logits', 'labels')
        pr = softmax(lg)
        logp = np.log(np.clip(pr, 1e-300, None))
        kl = np.einsum('pc,ptc->pt', pr[:, 0], logp[:, 0][:, None, :] - logp)
        probs[s] = (pr, kl, lab)
        put(f'heim.clip.{s}', (kl.max(1) > kl_top).sum(), 'P', f, gen)
    pr, kl, lab = probs['b3']
    w = 16
    rise = slide(kl, w + 1, axis=1)[..., -1] - slide(kl, w + 1, axis=1)[..., 0]
    i, j = np.unravel_index(np.argmax(rise), rise.shape)
    grid = array(f3, 's256')
    put('steep.b3.a', X4_CLASSES[lab[i, 0]], 'P', f3)
    put('steep.b3.b', X4_CLASSES[lab[i, 1]], 'P', f3)
    put('steep.b3.kl_from', kl[i, j], 'P', f3)
    put('steep.b3.kl_to', kl[i, j + w], 'P', f3)
    put('steep.b3.kl_s_from', grid[j], 'P', f3)
    put('steep.b3.kl_s_to', grid[j + w], 'P', f3)
    d3, sites3 = arrays(f3, 'd_raw', 'sites')
    dl = d3[i, list(sites3).index('logits')].astype(np.float64)
    put('steep.b3.kl_window_share', dl[j:j + w].sum() / dl.sum(), 'P', f3)
    pa = pr[np.arange(len(lab)), :, lab[:, 0]]
    fall = pa[:, :-w] - pa[:, w:]
    i2, j2 = np.unravel_index(np.argmax(fall), fall.shape)
    put('steep.b3.p_from', pa[i2, j2], 'P', f3)
    put('steep.b3.p_to', pa[i2, j2 + w], 'P', f3)
    pr9, _, lab9 = probs['b9']
    pa9 = pr9[np.arange(len(lab9)), :, lab9[:, 0]]
    put('steep.b9.drop_pp', 100 * (pa9[:, :-w] - pa9[:, w:]).max(), 'P', f9)

    # Jacobian quantities
    for s in ('pixels', 'b3', 'b6'):
        f = ps[s]
        g, al, sites = arrays(f, 'gain_raw', 'align_raw', 'sites')
        mid = np.median(g[diff, 0, 32])
        put(f'gain.{s}.s0', np.median(g[diff, 0, 0]), 'P', f)
        put(f'gain.{s}.mid', mid, 'P', f)
        put(f'ftle.{s}.mid', mid / (12 - (0 if s == 'pixels' else SITES.index(s) + 1)), 'P', f)
        put(f'align.{s}.mid', np.median(al[diff, 32]), 'P', f)
    sp, ssw, nsw, g64, sites3 = arrays(f3, 'speed', 's_switch', 'n_switch', 's64', 'sites')
    peak = g64[sp[:, list(sites3).index('logits')].argmax(1)]
    one = diff & (nsw == 1)
    put('timing.all', spearmanr(peak[diff], ssw[diff]).statistic, 'P', f3)
    put('timing.single', spearmanr(peak[one], ssw[one]).statistic, 'P', f3)
    put('timing.single_n', one.sum(), 'P', f3)

    # embedding: bunching at b9, support, localisation of the two drawn modes
    def emb_share(f):
        y, chain = arrays(f, 'emb_site_y', 'chain')
        y = y[list(chain).index('b9')].astype(np.float64)
        return fastest(np.sqrt((np.diff(y, axis=1) ** 2).sum(-1)), 4)
    e3, e9 = emb_share(f3), emb_share(f9)
    d64 = array(f3, 'd64_raw')[:, list(sites3).index('b9')]
    put('embstep.raw_b3', np.median(fastest(d64, 4)[diff]), 'P', f3)
    put('embstep.emb_b3', np.median(e3[diff]), 'P', f3)
    put('embstep.emb_b9', np.median(e9[diff]), 'P', f9)
    put('embstep.half_b3', (e3[diff] > .5).sum(), 'P', f3)
    put('embstep.half_b9', (e9[diff] > .5).sum(), 'P', f9)
    cmax, refc, chain3, psy = arrays(f3, 'emb_cmax', 'ref_cmax', 'chain', 'probe_site_y')
    for site in ('b9', 'logits'):
        l = list(chain3).index(site)
        pct = (refc[l][None, None, :] < cmax[l][..., None]).mean(-1)          # share of clean images below each point
        put(f'support.b3.{site}', np.median(pct[diff].min(1)), 'P', f3)
    q = psy[..., :2].astype(np.float64) ** 2
    put('modes.top2_max', (np.sort(q, axis=1)[:, -2:].sum(1) / q.sum(1)).max(), 'R', f3)

    # worked examples
    for r in (183, 150, 33):
        a_, b_ = array(f3, 'labels')[r]
        put(f'we{r}.a', X4_CLASSES[a_], 'R', f3)
        put(f'we{r}.b', X4_CLASSES[b_], 'R', f3)
        put(f'we{r}.ids', f'{pair_ids[r, 0]} and {pair_ids[r, 1]}', 'R', p)
        for s in ('pixels', 'b3', 'b6', 'b9'):
            f = ps[s]
            pred, lg, spd, g, sites, g64 = arrays(f, 'pred', 'logits', 'speed', 'gain_raw', 'sites', 's64')
            seq = pred[r]
            k = np.flatnonzero(seq[1:] != seq[:-1])
            sw = (k + .5) / (seq.size - 1)
            names = [X4_CLASSES[seq[0]]] + [X4_CLASSES[seq[t + 1]] for t in k]
            put(f'we{r}.{s}.route', ' → '.join(names), 'P', f)
            if k.size:
                put(f'we{r}.{s}.sw1', sw[0], 'P', f)
                put(f'we{r}.{s}.swlast', sw[-1], 'P', f)
            off = (seq != a_) if a_ == b_ else (seq != a_) & (seq != b_)
            put(f'we{r}.{s}.off', off.mean(), 'P', f)
            v = spd[r, list(sites).index('logits')].astype(np.float64)
            put(f'we{r}.{s}.peak_s', g64[v.argmax()], 'P', f)
            put(f'we{r}.{s}.peak_chord', v.max() / np.linalg.norm(lg[r, -1].astype(np.float64) - lg[r, 0]), 'P', f)
            put(f'we{r}.{s}.gain_ratio', np.exp(g[r, 0].max() - g[r, 0].min()), 'P', f)

    # transcribed checks and the probe-gain correlations
    cj = staged(f'{XV}/x4/checks.json')
    checks = read_json(cj)
    for s in ('pool', 'b9'):
        put(f'gain.affine.{s}', checks[f'{s}_logits_exact_err'], 'S', cj)
    f = staged(f'{XV}/x4/probe_gain.npz')
    ss, mm, graw, gang, rad, logits = arrays(f, 'starts', 'targets', 'gain_raw', 'gain_ang', 'rad_out', 'logits')
    i, t = ss.tolist().index('pixels'), mm.tolist().index('logits')
    top2 = np.sort(logits, axis=1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    for key, score in (('raw', graw[i, t]), ('angular', gang[i, t]), ('radius_removed', gang[i, t] + np.log(rad[i, t]))):
        put(f'gain.pixels.{key}', spearmanr(score, margin).statistic, 'P', f)
    put('gain.radius', spearmanr(np.log(rad[i, t]), margin).statistic, 'P', f)

    missing = sorted(used - done)
    note(f'{len(done)} of {len(used)} X4 page facts recomputed or read from their stated source; listed constants and '
         'transcriptions: ' + '; '.join(f'{k} ({v})' for k, v in X4_LISTED.items() if k in used))
    if missing:
        raise ValueError('X4 page facts neither recomputed nor listed: ' + ', '.join(missing))


def ae(add, note):
    """ae-objective: recompute neighbour overlap, both readouts and probe PSNR from the staged neighbour lists, probe
    images and reconstructions; transcription-check the training records (test PSNR, PCA, mean image)."""
    facts = read_json(f'{ASSETS}/ae-objective.facts.json')
    probes = staged(f'{XV}/probes.npz')
    images, labels = arrays(probes, 'c10_x', 'c10_y')
    n = len(labels)
    comp = staged(f'{XV}/compare_ae/c10.npz')
    nets = [str(v) for v in array(comp, 'nets')]
    np.testing.assert_array_equal(array(comp, 'labels'), labels)
    paths = {net: staged(f'{XV}/embed/{net}/c10/knn.npy') for net in nets}
    knn = {net: np.load(ROOT / p).astype(np.int64) for net, p in paths.items()}
    sites = (*SITES[:-1], 'last')
    keys = {net: [set((np.arange(n)[:, None] * n + k[l]).ravel().tolist()) for l in range(len(sites))]
            for net, k in knn.items()}

    def overlap(a, b, l):
        return len(keys[a][l] & keys[b][l]) / (15 * n)

    add('sample.probe', n, 'R', probes)
    add('sample.chance', 15 / (n - 1), 'R', probes)
    # Pair groups re-declared here, from ae/SPEC.md revision 1 and the page's captions, not imported.
    clf, ae10, ae64, init = ('c10x-s0', 'c10x-s1'), ('ae10-s0', 'ae10-s1'), ('ae64-s0', 'ae64-s1'), ('init-s0', 'init-s1')
    groups = {'clf_seeds': [clf], 'zoo_seeds': [('c10-s0', 'c10-s1')], 'ae10_seeds': [ae10], 'ae64_seeds': [ae64],
              'init_seeds': [init],
              'ae10_clf_diff': [(ae10[0], clf[1]), (ae10[1], clf[0])], 'ae10_clf_same': list(zip(ae10, clf)),
              'ae64_clf_diff': [(ae64[0], clf[1]), (ae64[1], clf[0])], 'ae64_clf_same': list(zip(ae64, clf)),
              'ae10_ae64_same': list(zip(ae10, ae64)), 'ae10_ae64_diff': [(ae10[0], ae64[1]), (ae10[1], ae64[0])],
              'clf_init': [(a, b) for a in clf for b in init], 'ae10_init': [(a, b) for a in ae10 for b in init]}
    table = {g: np.array([[overlap(a, b, l) for l in range(len(sites))] for a, b in pairs]) for g, pairs in groups.items()}
    for g, v in table.items():
        files = [paths[x] for pair in groups[g] for x in pair]
        for l, site in enumerate(sites):
            add(f'nn.{g}.{site}', v[:, l].mean(), 'R', *files)
            for suffix, reduce in (('_lo', np.min), ('_hi', np.max)):
                if f'nn.{g}.{site}{suffix}' in facts:
                    add(f'nn.{g}.{site}{suffix}', reduce(v[:, l]), 'R', *files)
    for width in ('ae10', 'ae64'):
        for l, site in enumerate(sites):
            add(f'ratio.{width}.{site}', table[f'{width}_clf_diff'][:, l].mean() / table['clf_seeds'][0, l], 'R',
                *(paths[x] for x in (*clf, *(ae10 if width == 'ae10' else ae64))))
    head = [sites.index(s) for s in ('stem', 'b3', 'b6', 'b9', 'pool')]
    same_diff = np.abs(table['ae10_clf_same'].mean(0) - table['ae10_clf_diff'].mean(0))
    add('nn.same_minus_diff.max', same_diff[head].max(), 'R', *paths.values())
    add('nn.same_minus_diff.all_max', same_diff.max(), 'R', *paths.values())
    for l, site in enumerate(sites):
        add(f'gap.ae10.{site}', table['clf_seeds'][0, l] - table['ae10_clf_diff'][:, l].mean(), 'R',
            *(paths[x] for x in (*clf, *ae10)))
    lab = {net: (labels[k] == labels[None, :, None]).mean((1, 2)) for net, k in knn.items()}
    # Thumbnails: per-channel 8 x 8 block means via two reductions (pixels in [0, 1]), centred cosine, 15 nearest.
    t = images.astype(np.float64) / 255
    t = t.reshape(n, 3, 32, 4, 8).mean(-1).reshape(n, 3, 4, 8, 4).mean(3).reshape(n, -1)
    t -= t.mean(0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    gram = t @ t.T
    np.fill_diagonal(gram, -2)
    near = np.argpartition(-gram, 15, axis=1)[:, :15]
    tkeys = set((np.arange(n)[:, None] * n + near).ravel().tolist())
    thumb = {net: np.array([len(keys[net][l] & tkeys) / (15 * n) for l in range(len(sites))]) for net in nets}
    kinds = {'clf': clf, 'zoo': ('c10-s0', 'c10-s1'), 'ae10': ae10, 'ae64': ae64, 'init': init}
    for kind, members in kinds.items():
        files = [paths[m] for m in members] + [probes]
        for l, site in enumerate(sites):
            add(f'readout.{kind}.{site}', np.mean([lab[m][l] for m in members]), 'R', *files)
            add(f'thumb.{kind}.{site}', np.mean([thumb[m][l] for m in members]), 'R', *files)
    autoencoders = np.stack([lab[m] for m in (*ae10, *ae64)])
    add('readout.ae.min', autoencoders.min(), 'R', probes, *(paths[m] for m in (*ae10, *ae64)))
    add('readout.ae.max', autoencoders.max(), 'R', probes, *(paths[m] for m in (*ae10, *ae64)))
    add('readout.ae.head_min', autoencoders[:, head].min(), 'R', probes)
    add('readout.ae.head_max', autoencoders[:, head].max(), 'R', probes)
    add('thumb.purity', (labels[near] == labels[:, None]).mean(), 'R', probes)
    # Expected label readout of 15 neighbours drawn at random from the other N - 1 probe images.
    same_class = labels[:, None] == labels[None, :]
    add('readout.chance', (same_class.sum(1) - 1).mean() / (n - 1), 'R', probes)
    for net in (*ae10, *ae64, *clf):
        for site in ('stem', 'b3', 'b9', 'last'):
            add(f'thumb.net.{net.replace("-", "_")}.{site}', thumb[net][sites.index(site)], 'R', paths[net], probes)
    for net in (*ae10, *ae64):
        name = net.replace('-', '_')
        rec = staged(f'{XV}/nets/{net}/recon.npz')
        recon, idx = arrays(rec, 'recon', 'idx')
        np.testing.assert_array_equal(idx, array(probes, 'c10_idx'))
        err = ((recon.astype(np.float64) - images) / 255) ** 2
        add(f'psnr.probe.{name}', -10 * np.log10(err.mean()), 'R', rec, probes)
        info_path = staged(f'{XV}/nets/{net}/info.json')
        info = read_json(info_path)
        add(f'psnr.{name}', info['log'][-1]['test_psnr'], 'S', info_path)
        if net.endswith('-s0'):
            add(f'psnr.pca{net[2:4]}', info['pca_psnr'], 'S', info_path)
    info_path = staged(f'{XV}/nets/ae10-s0/info.json')
    add('psnr.mean_image', read_json(info_path)['mean_image_psnr'], 'S', info_path)
    note('Pre-flight facts (preflight.*) are transcriptions of run output that was not staged; '
         'cka/joint_* facts are summary reads of compare_ae/c10.npz, not recomputed.')


def solver(add, note):
    p = 'opt/REPORT.md'
    report = text(p)
    wanted = {'Walk storage, 12 sites': ('storage.dense', 'storage.sparse'),
              'Sinkhorn, all sites': ('balance.dense', 'balance.sparse'),
              '16-mode solve, t = t*': (None, 'k16.sparse_modes')}
    for row in report.splitlines():
        if not row.startswith('|'):
            continue
        fields = [s.strip() for s in row.strip('|').split('|')]
        for k, cell in zip(wanted.get(fields[0], ()), fields[1:]):
            if k is not None:
                transcription = float(re.match(r'\d+(?:\.\d+)?', cell)[0])
                if k.startswith('storage.'):
                    files, _, _, _, dense_mb, compact_mb = probe_gram_metrics()
                    val, atol = (dense_mb, 0) if k == 'storage.dense' else (compact_mb, .05)
                    np.testing.assert_allclose(val, transcription, atol=atol, rtol=0)
                    add(k, val, 'R', p, *files, raw_atol=atol, raw_reason='report already rounded')
                else:
                    add(k, transcription, 'S', p)
    for key, pattern, expected in [('probe_n', r'Measured on the real N = ([\d,]+)', 2000),
                                   ('walks', r'Walk storage, (\d+) sites', 12),
                                   ('modes', r'(\d+)-mode solve, t = t\*', 16)]:
        add('@literal.' + key, int(re.search(pattern, report)[1].replace(',', '')), 'S', p,
            literal=(f'{expected:,}', expected))
    note('No benchmark logs archived locally; the three times trace only to opt/REPORT.md. Storage is independently '
         'derived from the Gram/top-15 union and the CSR plus rank-one layout in opt/sparse_core.py.')


# pre-pipelines: re-declared here from pre/SPEC.md, not imported from the generator
PRE_NETS = {'tv1': 'r50-sup-tv1', 'tv2': 'r50-sup-tv2', 'a1': 'r50-sup-a1', 'rdino': 'r50-dino', 'swav': 'r50-swav',
            'vicreg': 'r50-vicreg', 'rinit': 'r50-init', 'deit': 'vitb-sup-deit', 'augreg': 'vitb-sup-augreg',
            'vdino': 'vitb-dino', 'mae': 'vitb-mae', 'vinit': 'vitb-init', 'dinov2': 'vitb-dinov2',
            'dinov3': 'vitb-dinov3', 'clip': 'vitb-clip'}
PRE_GROUPS = {
    'sup_sup': [('tv1', 'tv2'), ('tv1', 'a1'), ('tv2', 'a1')],
    'sup_lf': [(a, b) for a in ('tv1', 'tv2', 'a1') for b in ('rdino', 'swav', 'vicreg')],
    'lf_lf': [('rdino', 'swav'), ('rdino', 'vicreg'), ('swav', 'vicreg')],
    'mae_vit': [('deit', 'mae'), ('augreg', 'mae'), ('vdino', 'mae')],
    'sup_init': [(a, 'rinit') for a in ('tv1', 'tv2', 'a1', 'rdino', 'swav', 'vicreg')],
    'vit_init': [(a, 'vinit') for a in ('deit', 'augreg', 'vdino', 'mae')],
    'r50_all': list(combinations(('tv1', 'tv2', 'a1', 'rdino', 'swav', 'vicreg'), 2)),
    'vit_all': list(combinations(('deit', 'augreg', 'vdino', 'mae'), 2)),
}
PRE_READGRP = {'r50sup': ('tv1', 'tv2', 'a1'), 'r50lf': ('rdino', 'swav', 'vicreg'), 'vitsup': ('deit', 'augreg')}


def pre(add, note, *, story_keys=()):
    """pre-pipelines: recompute every overlap, class-only expectation, label readout, rank correlation and neighbour
    example from the staged neighbour lists (knn*.npy) and labels; transcription-check scores, counts and CKA."""
    facts = read_json(f'{ASSETS}/pre-pipelines.facts.json')
    E = f'{XV}/embed'
    cache_knn, cache_keys = {}, {}

    def meta(net, probe):
        path = staged(f'{E}/{net}/{probe}/meta.npz')
        sites, labels, ids = arrays(path, 'sites', 'labels', 'ids')
        return path, [str(x) for x in sites], labels, ids

    def knn(net, probe, rule='primary'):
        key = (net, probe, rule)
        if key not in cache_knn:
            f = 'knn.npy' if rule == 'primary' else f'knn_{rule}.npy'
            path = staged(f'{E}/{net}/{probe}/{f}')
            cache_knn[key] = (path, np.load(ROOT / path).astype(np.int64))
        return cache_knn[key]

    def links(net, probe, site, rule='primary'):
        key = (net, probe, site, rule)
        if key not in cache_keys:
            path, k = knn(net, probe, rule)
            l = meta(net, probe)[1].index(site)
            n = k.shape[1]
            cache_keys[key] = (path, set((np.arange(n)[:, None] * n + k[l]).ravel().tolist()), k[l])
        return cache_keys[key]

    labels = {}
    for probe in ('c10up', 'inval'):
        ref = meta('vitb-sup-deit', probe)
        for net in PRE_NETS.values():
            m = meta(net, probe)
            np.testing.assert_array_equal(m[2], ref[2])
            np.testing.assert_array_equal(m[3], ref[3])
        labels[probe] = ref[2]
    probes = staged(f'{XV}/probes.npz')
    np.testing.assert_array_equal(array(probes, 'c10_idx'), meta('vitb-sup-deit', 'c10up')[3])
    n = len(labels['c10up'])

    def overlap(a, b, probe, site, rule='primary'):
        pa, sa, _ = links(PRE_NETS[a], probe, site, rule)
        pb, sb, _ = links(PRE_NETS[b], probe, site, rule)
        return len(sa & sb) / (15 * n), (pa, pb)

    def expectation(a, b, probe, site):
        lab = labels[probe]
        cls = np.unique(lab)
        C = len(cls)
        idx = np.searchsorted(cls, lab)
        size = np.bincount(idx, minlength=C).astype(float)
        P = np.outer(size, size) - np.diag(size)
        counts = []
        for net in (a, b):
            _, _, k = links(PRE_NETS[net], probe, site)
            e = np.zeros((C, C))
            np.add.at(e, (np.repeat(idx, 15), idx[k.ravel()]), 1)
            counts.append(e)
        return float((counts[0] * counts[1] / P).sum() / (15 * n))

    def readout(net, probe, site, rule='primary'):
        path, _, k = links(PRE_NETS[net], probe, site, rule)
        lab = labels[probe]
        return float((lab[k] == lab[:, None]).mean()), path

    def put(key, value, tier, *paths, **kw):
        if key in facts:
            add(key, value, tier, *paths, **kw)

    for key in facts:
        parts = key.split('.')
        head = parts[0]
        if head in ('nn', 'ex', 'e') and len(parts) == 5:
            probe, a, b, site = parts[1:]
            v, paths = overlap(a, b, probe, site)
            if head != 'nn':
                ex = expectation(a, b, probe, site)
                v = v - ex if head == 'ex' else ex
            add(key, v, 'R', *paths)
        elif head == 'nnmp':
            probe, a, b, site = parts[1:]
            v, paths = overlap(a, b, probe, site, 'meanpatch')
            add(key, v, 'R', *paths)
        elif head == 'rule':
            probe, rule, a, b, site = parts[1:]
            v, paths = overlap(a, b, probe, site, rule)
            add(key, v, 'R', *paths)
        elif head == 'grp':
            kind, probe, g, site, red = parts[1:]
            vals = []
            for a, b in PRE_GROUPS[g]:
                v, _ = overlap(a, b, probe, site)
                vals.append(v - expectation(a, b, probe, site) if kind == 'ex' else v)
            add(key, (min if red == 'lo' else max)(vals), 'R', *(f'{E}/{PRE_NETS[x]}/{probe}/knn.npy' for pr in PRE_GROUPS[g] for x in pr))
        elif head == 'read':
            probe, net, site = parts[1:]
            v, path = readout('mae', probe, site, 'meanpatch') if net == 'mae_mp' else readout(net, probe, site)
            add(key, v, 'R', path)
        elif head == 'readgrp':
            probe, g, site, red = parts[1:]
            vals = [readout(x, probe, site)[0] for x in PRE_READGRP[g]]
            add(key, (min if red == 'lo' else max)(vals), 'R', *(f'{E}/{PRE_NETS[x]}/{probe}/knn.npy' for x in PRE_READGRP[g]))
        elif head in ('atlas', 'atlasx'):
            probe, a, b = parts[1:]
            site = lambda x: 'pool' if PRE_NETS[x].startswith('r50') else 'out'
            pa, sa, ka = links(PRE_NETS[a], probe, site(a))
            pb, sb, kb = links(PRE_NETS[b], probe, site(b))
            v = len(sa & sb) / (15 * n)
            if head == 'atlasx':      # expectation between different-named endpoints, computed as above
                lab = labels[probe]
                cls = np.unique(lab)
                idx = np.searchsorted(cls, lab)
                size = np.bincount(idx).astype(float)
                P = np.outer(size, size) - np.diag(size)
                es = []
                for k in (ka, kb):
                    e = np.zeros((len(cls), len(cls)))
                    np.add.at(e, (np.repeat(idx, 15), idx[k.ravel()]), 1)
                    es.append(e)
                v -= float((es[0] * es[1] / P).sum() / (15 * n))
            add(key, v, 'R', pa, pb)
        elif head == 'vitdiff':
            probe = parts[1]
            sites = ('b1', 'b3', 'b6', 'b9', 'b12', 'out')
            d = [abs(overlap('deit', 'vdino', probe, s)[0] - overlap('deit', 'augreg', probe, s)[0]) for s in sites]
            add(key, 100 * max(d), 'R', f'{E}/vitb-sup-deit/{probe}/knn.npy', raw_atol=1e-5,
                raw_reason='producer read a float32 overlap matrix; a difference of two entries, in points')
        elif head == 'spread':
            probe = parts[1]
            v = np.array([[overlap('tv1', o, probe, s_)[0] for s_ in ('b13', 'b16', 'pool')]
                          for o in ('tv2', 'a1', 'rdino', 'swav', 'vicreg')])
            add(key, 100 * float((v.max(0) - v.min(0)).max()), 'R', f'{E}/r50-sup-tv1/{probe}/knn.npy', raw_atol=1e-5,
                raw_reason='producer read a float32 overlap matrix; differences in points')
        elif head == 'stab':
            vits = ('vitb-sup-deit', 'vitb-sup-augreg', 'vitb-dino', 'vitb-mae', 'vitb-init')
            rows = {(net, p_): arrays(meta(net, p_)[0], 'gap15_median', 'gap15_p5', 'cnorm_median', 'ties15')
                    for net in vits for p_ in ('c10up', 'inval')}
            what = '.'.join(parts[1:])
            if what == 'ties':
                v = sum(int(arrays(meta(net, p_)[0], 'ties15')[0].sum()) for net in PRE_NETS.values() for p_ in ('c10up', 'inval'))
            elif what in ('gap.lo', 'gap.hi'):
                v = (min if what.endswith('lo') else max)(float(r[0][0]) for r in rows.values())
            elif what == 'p5.min':
                v = min(float(r[1][0]) for r in rows.values())
            elif what == 'cnorm.init':
                v = min(float(r[2][0]) for (net, _), r in rows.items() if net == 'vitb-init')
            else:
                v = (min if what.endswith('lo') else max)(float(r[2][0]) for (net, _), r in rows.items() if net != 'vitb-init')
            add(key, v, 'S', f'{E}/<vit>/<probe>/meta.npz')
        elif head == 'ex5':
            cls_name, rest = parts[1], parts[2:]
            c = ('airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck').index(cls_name)
            lab = labels['c10up']
            i = int(np.flatnonzero(lab == c)[0])
            if rest == ['pos']:
                add(key, i, 'R', probes)
                continue
            net, what = rest
            path, _, k = links(PRE_NETS[net], 'c10up', 'out')
            if what == 'same':
                add(key, int((lab[k[i]] == c).sum()), 'R', path)
            else:
                ref = set(links('vitb-sup-deit', 'c10up', 'out')[2][i].tolist())
                add(key, len(ref & set(k[i].tolist())), 'R', path)
        elif head == 'rho':
            fam_, what = parts[1:]
            members = ('tv1', 'tv2', 'a1', 'rdino', 'swav', 'vicreg') if fam_ == 'r50' else ('deit', 'augreg', 'vdino', 'mae')
            pairs = list(combinations(members, 2))
            sites = ('stem', 'b3', 'b7', 'b13', 'b16', 'pool') if fam_ == 'r50' else ('b1', 'b3', 'b6', 'b9', 'b12', 'out')

            def r(site):
                x = [overlap(a, b, 'c10up', site)[0] for a, b in pairs]
                y = [overlap(a, b, 'inval', site)[0] for a, b in pairs]
                return float(spearmanr(x, y).statistic)
            files = [f'{E}/{PRE_NETS[m]}/{p_}/knn.npy' for m in members for p_ in ('c10up', 'inval')]
            if what == 'pairs':
                add(key, len(pairs), 'R', *files)
            elif what in ('min', 'max'):
                add(key, (min if what == 'min' else max)(r(s_) for s_ in sites), 'R', *files)
            else:
                add(key, r(what), 'R', *files)
        elif head == 'chance':
            if parts[1] == 'nn':
                add(key, 15 / (n - 1), 'R', probes)
            else:
                lab = labels[parts[2]]
                size = np.bincount(np.searchsorted(np.unique(lab), lab))
                add(key, float(np.mean((size[np.searchsorted(np.unique(lab), lab)] - 1) / (n - 1))), 'R',
                    f'{E}/vitb-sup-deit/{parts[2]}/meta.npz')
        elif head == 'probe':
            lab = labels['inval']
            v = {'n': n, 'inval.classes': len(np.unique(lab)), 'inval.per_class': int(np.bincount(lab)[np.unique(lab)].min())}
            add(key, v['.'.join(parts[1:])], 'R', f'{E}/vitb-sup-deit/inval/meta.npz')
        elif head in ('cka', 'cka_within', 'cka_perm', 'ckamp'):
            probe, a, b, site = parts[1:]
            comp = staged(f'{XV}/compare_pre/{probe}.npz')
            nets = [str(x) for x in array(comp, 'nets')]
            rule, q = ('meanpatch', 'cka') if head == 'ckamp' else ('primary', head)
            sn, st, m = arrays(comp, f'{rule}_site_net', f'{rule}_site', f'{rule}_{q}')
            ia = int(np.flatnonzero((sn == nets.index(PRE_NETS[a])) & (st == site))[0])
            ib = int(np.flatnonzero((sn == nets.index(PRE_NETS[b])) & (st == site))[0])
            add(key, float(m[ia, ib]), 'P', comp)
        elif head == 'score':
            man = read_json(staged(f'{XV}/pre_manifest.json'))['networks']
            short = {**{v: k for k, v in PRE_NETS.items()}, 'r18-sup-tv1': 'r18', 'r101-sup-tv1': 'r101',
                     'cnxt-t-sup': 'cnxtt', 'cnxt-b-sup': 'cnxtb', 'vits-sup-deit': 'deits'}
            measured = {short.get(k, k): r['score_measured'] for k, r in man.items() if r.get('score_measured')}
            if parts[1] == 'gap':
                gaps = [m_['published'] - m_['top1'] for m_ in measured.values()]
                add(key, (min if parts[2] == 'min' else max)(gaps), 'S', f'{FETCH}/{XV}/pre_manifest.json')
            elif parts[1] == 'measured':
                add(key, len(measured), 'S', f'{FETCH}/{XV}/pre_manifest.json')
            else:
                net = next(k for k in man if short.get(k, k) == parts[1])
                v = man[net]['score_measured']['top1'] if parts[2] == 'top1' else man[net]['score_published']['value']
                add(key, float(v), 'S', f'{FETCH}/{XV}/pre_manifest.json')
        elif head == 'nets':
            comp = staged(f'{XV}/compare_pre/inval.npz')
            nets, group, fam = (list(map(str, x)) for x in arrays(comp, 'nets', 'group', 'family'))
            v = {'total': len(nets), 'core': group.count('core'), 'other': group.count('other'), 'extra': group.count('extra'),
                 'r50': sum(g == 'core' and f == 'resnet50' for g, f in zip(group, fam)),
                 'vit': sum(g == 'core' and f == 'vitb16' for g, f in zip(group, fam))}[parts[1]]
            add(key, v, 'R', comp)
        elif key == 'inval.first_names':
            rec = read_json(staged(f'{XV}/pre/probes/probes.json'))['inval']
            add(key, '; '.join(x.split(',')[0] for x in rec['names'][:40]), 'S', f'{FETCH}/{XV}/pre/probes/probes.json')
        elif key == 'k':
            add(key, int(knn('vitb-sup-deit', 'c10up')[1].shape[-1]), 'R', knn('vitb-sup-deit', 'c10up')[0])
        elif key not in story_keys:
            note(f'no independent check for {key}')


CHECKS = (kernel, sources, decode, wavelets, ood, edits, x1, x3, x4, solver, ae, pre)
# Evidence actually consumed by the producer, independently of our own tier.
# A literal matching a shipped sample is a passing value but not a recomputation
# by the generator. Keep that warning distinct from a numerical failure.
PRODUCER_TIER_WARNINGS = {
    ('inv-sources', 'attack.shown'): ('R', 'reads packaged n metadata, rather than counting shipped image IDs'),
    ('inv-decode', 'near.sample'): ('R', 'reads packaged n metadata, rather than inspecting array length'),
    **{('inv-edits', f'display.{site}.n'): ('R', 'reads packaged n metadata, rather than counting shipped donor rows')
       for site in ('b4', 'b6')},
}

# Explicit waivers of raw re-derivation. The stored values are still checked
# by the corresponding S rows; these are not waivers of coverage/transcription.
RAW_WAIVERS = {
    'inv-kernel': {
        'top2.p8.ea400*': 'P8 Shannon modes were not staged.',
        'refit.*': 'Refitted operator and paired coordinates are not local; only the archived held-out shares are saved here.',
    },
    'inv-sources': {
        'share.p8.*': 'P8 depth-system inputs (c, t and eigenvalues) were not staged.',
        'patch.b5.swap': 'P8 individual patched trajectories and progress scores were not staged.',
    },
    'inv-decode': {'large.*': 'Only the P8 decoder summaries are local, not the individual per-image P8 scores.'},
    'inv-wavelets': {'q2.a2.k_*, q2.a32.rt_*, q3.*, ctl.span': 'Eigendecompositions, coordinate variances and band energies were computed on Modal; only per-site summaries and per-image scores are local.'},
    'inv-ood': {'svhn.b4*, h.b4*, c100.b9, pgd8.b9': 'No staged per-image scores for these P8 decoder conditions.'},
    'inv-edits': {'b4.*': 'No staged per-pair P8/K64 source miss, joint miss or donor probabilities; P2/K16 is a separate run.'},
    'x1-data': {
        'stem.*': 'The archived matrix pools images; the cross-training neighbour lists and stem features were not staged.',
        'nn.c10_c100.*': 'CIFAR-100 neighbour lists were not staged; the cited comparison matrix already pools images.',
        'probe.svhn.*': 'SVHN-probe trunk modes were not staged; saved pair scores cross-check the cited rounded summaries.',
        'schedule.usual, schedule.in32': 'Run lengths are transcribed from archived training summaries, not counted from step logs.',
        'schedule.batch': 'Batch size is a fixed recipe setting checked in source, not a measurement.',
        'acc1.*': 'Individual held-out predictions were not staged; the checks read the cited evaluation records.',
    },
    'x3-adversarial': {'depth.replay': 'Original replay discrepancy is recorded in DONE; matching unrounded replay inputs were not archived.'},
    'pre-pipelines': {'cka*': 'CKA needs the Gram matrices (32 GB on the volume), which were not staged; values are read from compare_pre.'},
    'solver': {'balance.*, k16.sparse_modes': 'Historical timings have no local raw timing log; REPORT.md is the only measurement record.'},
}


def block(markup, cls):
    # Extract only the known, non-nested container type. Tile groups contain
    # child divs, so retain the whole interval up to the following h3.
    if cls == 'x-numbers':
        return re.findall(r'<div class="x-numbers"[^>]*>.*?(?=<h3\b|\Z)', markup, flags=re.S)
    # An answer may be a paragraph or a short bulleted list (x4-paths); either is compared whole.
    return [m[0] for m in re.finditer(rf'<(p|ul) class="{cls}"[^>]*>.*?</\1>', markup, flags=re.S)]


def normalize(markup):
    return ' '.join(html.unescape(re.sub(r'<[^>]+>', ' ', markup)).split())


def card_list(markup):
    return re.findall(r'<li[^>]*>(.*?)</li>', markup, flags=re.S)


def resolved(markup, lookup):
    def sub(m):
        return html.escape(record['text']) if (record := lookup(m[1])) is not None else m[0]
    return TOKEN.sub(sub, markup)


def story_asset_problems(entry, doc, build):
    """Tie the source-asset arithmetic to the files actually served by build."""
    output = (ROOT / build).parent
    rel = f'assets/x/{entry}.json'
    files = [(f'site/{rel}', rel)]
    maps = doc['maps']
    if maps['root'] != 'x/':
        yield f'{build}: unexpected map asset root {maps["root"]!r}'
    for panel in maps['panels']:
        op = panel['op']
        source = f'{PKG}/{op}/op.json'
        meta = read_json(source)
        joint = meta['kinds']['joint']['file']
        files.extend([(source, f'x/ops/{op}/op.json'),
                      (f'{PKG}/{op}/{joint}', f'x/ops/{op}/{joint}')])
    for source, rel in files:
        if not (output / rel).is_file():
            yield f'{build}: missing built asset {rel}'
        elif (output / rel).read_bytes() != (ROOT / source).read_bytes():
            yield f'{build}: built asset {rel} differs from {source}'

    reference = maps['panels'][0]['op']
    probe = read_json(f'{PKG}/{reference}/op.json')['probe']
    labels = (output / f'x/ops/{reference}' / probe['labels']).resolve()
    if not labels.is_relative_to(output.resolve()) or not labels.is_file():
        yield f'{build}: missing or external browser probe labels {probe["labels"]!r}'
    elif hashlib.sha256(labels.read_bytes()).hexdigest() != probe['labels_sha256']:
        yield f'{build}: browser probe labels {labels} disagree with reference package'


def coverage(entry, facts, built, build, lede):
    frag = text(f'{FRAG}/{entry}.html')
    doc = read_json(f'{ASSETS}/{entry}.json')
    card = doc['card']
    story = entry in STORY_CHECKS
    # Like the earlier story migrations, the catalogue may retain old keys.
    # Require rows for tokens in use, not for every catalogue entry.
    printed = frag if story else frag.partition('<h3')[0]
    card_pieces = [card['answer'], *card['numbers']]
    prefix = f'x.{entry}.'
    required = {k.removeprefix(prefix) for k in TOKEN.findall(' '.join([printed, *card_pieces, lede]))
                if k.startswith(prefix)}
    problems = [f'printed text refers to missing fact key {key}' for key in sorted(required - facts.keys())]

    def resolve(markup):
        return resolved(markup, lambda key: facts.get(key.removeprefix(prefix)))

    section = re.search(rf'<section class="experiment[^"]*" id="x-{re.escape(entry)}">(.*?)</section>', built, re.S)
    cards = re.findall(r'<article class="x-card">(.*?)</article>', built, flags=re.S)
    card_body = next((v for v in cards if f'href="#experiments/x-{entry}"' in v), '')
    if story:
        refs = re.findall(r'\bdata-(?:chart|maps)="([^"]+)"', frag)
        expected_refs = [f'assets/x/{entry}.json#{key}' for key in STORY_FIGURES[entry]]
        if refs != expected_refs:
            problems.append(f'figure targets differ: {refs!r}, expected {expected_refs!r}')
        if len(card['numbers']) != STORY_CARD_NUMBERS[entry]:
            problems.append(f'card must have {STORY_CARD_NUMBERS[entry]} number strings')
        try:
            problems.extend(story_asset_problems(entry, doc, build))
        except (OSError, KeyError, ValueError, IndexError) as exc:
            problems.append(f'cannot validate built story assets: {exc}')
    if section is None or not card_body:
        problems.append(f'{build}: missing section or at-a-glance card')
    else:
        if story:
            # The builder inserts lazy loading attributes on fragment images.
            def without_image_loading(markup):
                return markup.replace('<img loading="lazy" decoding="async"', '<img')

            if without_image_loading(section[0]).strip() != without_image_loading(resolve(frag)).strip():
                problems.append(f'{build}: story fragment differs from resolved source')
            h2 = re.search(r'<h2\b[^>]*>(.*?)</h2>', resolve(frag), re.S)
            link = re.search(r'<h4>\s*<a\b[^>]*>(.*?)</a>\s*</h4>', card_body, re.S)
            if not (h2 and link and normalize(h2[1]) == card['title'] == normalize(link[1])):
                problems.append(f'{build}: story heading, source card title and built card title disagree')
        # Match the entire answer and tile group (including literals), not just
        # a substring such as `0` or `b6` which might occur elsewhere.
        for name in ('x-answer', 'x-numbers'):
            a, b = block(frag, name), block(section[1], name)
            if name == 'x-numbers' and not a and not b:
                continue                     # tiles are optional; an answer paragraph is not
            if not a or [normalize(resolve(x)) for x in a] != [normalize(x) for x in b]:
                problems.append(f'{build}: {name} differs from resolved source')
        a = block(card_body, 'x-card-answer')
        b = card_list(card_body)
        if [normalize(resolve(x)) for x in card_pieces] != [normalize(x) for x in a + b]:
            problems.append(f'{build}: card differs from resolved source')
    return required, problems


NUM = re.compile(r'([-+]?\d[\d,]*(?:\.(\d+))?)(?:[eE]([+-]?\d+))?(%)?\Z')


def judge(actual, record, raw_atol=None, raw_reason='FP arithmetic'):
    value, shown = record['value'], record['text']
    if isinstance(value, str):
        return actual == value == shown, 'exact label'
    m = NUM.fullmatch(shown)
    if m is None:
        return False, 'unrecognized numeric display'
    factor = 100 if m[4] else 1
    places = len(m[2] or '')
    exp = int(m[3] or 0)
    centre = float(m[1].replace(',', '')) * 10.**exp / factor
    # Counts are exact, even though elsewhere integer-like values can be
    # rounded (e.g. 49 s and integer percentages).
    exact = (isinstance(actual, int) or isinstance(value, int)) and not m[4] and not m[3] and not places
    tol = 0 if exact else .5 * 10.**(exp - places) / factor
    epsilon = 1e-12
    dist_ok = abs(actual - centre) <= tol + epsilon and abs(value - centre) <= tol + epsilon
    # Declared full-precision values must also agree with the independent
    # calculation, allowing differences in reduction order and fp32 arrays.
    raw_tol = (0 if exact else max(1e-11, min(tol, 1e-7 * abs(actual)))) if raw_atol is None else raw_atol
    raw_ok = abs(actual - value) <= raw_tol
    why = 'exact integer' if exact else f'±{tol:g} display half-unit; ±{raw_tol:.2g} stored ({raw_reason})'
    return math.isfinite(actual) and dist_ok and raw_ok, why


def main(build=BUILD):
    rows, findings, notes = [], [], []
    required_count = 0
    try:
        built = text(build)
    except OSError as exc:
        print(f'FAIL build: {exc}')
        return 1
    lede = text(f'{FRAG}/_lede.html')
    catalog = {entry: read_json(f'{ASSETS}/{entry}.facts.json') for entry in ENTRIES}
    qualified = {f'x.{entry}.{key}': record for entry, facts in catalog.items() for key, record in facts.items()}
    for key in set(TOKEN.findall(lede)) - qualified.keys():
        findings.append(('lede', f'missing fact key {key}'))
    summary = re.compile(r'<div class="xp-sum">(.*?)</div>', re.S)
    source_text, built_text = summary.search(resolved(lede, qualified.get)), summary.search(built)
    if source_text is None and built_text is None:
        pass                    # the overview no longer carries a cross-entry summary
    elif source_text is None or built_text is None or normalize(source_text[1]) != normalize(built_text[1]):
        findings.append(('lede', f'{build}: summary differs from resolved _lede.html source'))
    for entry, check in zip(ENTRIES, CHECKS, strict=True):
        facts = catalog[entry]
        for key, record in facts.items():
            if record.get('tier') not in {'R', 'P', 'S'}:
                findings.append((entry, f'{key}: invalid or absent tier'))
        required, problems = coverage(entry, facts, built, build, lede)
        required_count += len(required)
        findings.extend((entry, p) for p in problems)
        checked = set()

        legacy_places = STORY_LEGACY_PLACES.get(entry, {})

        def add(key, actual, tier, *paths, literal=None, raw_atol=None, raw_reason='FP arithmetic', places=UNSPECIFIED):
            if not key.startswith('@') and literal is None:
                checked.add(key)
            if isinstance(actual, np.generic):
                actual = actual.item()
            if literal is None and key not in facts:
                rows.append((entry, key, 'MISSING', actual, 'no fact', tier, 'FAIL', paths))
                return
            record = facts[key] if literal is None else {'text': literal[0], 'value': literal[1], 'tier': '-'}
            if places is UNSPECIFIED:
                places = legacy_places.get(key, UNSPECIFIED)
            if literal is not None:
                ok, why = actual == literal[1], 'exact literal'
            elif places is not UNSPECIFIED:
                ok, why = judge_story(actual, record, places, percent=key in STORY_PERCENTS,
                                      group=key in STORY_GROUPED, raw_atol=raw_atol)
            else:
                ok, why = judge(actual, record, raw_atol, raw_reason)
            rows.append((entry, key, record['text'], actual, why, f'{record["tier"]}/{tier}', 'PASS' if ok else 'FAIL', paths))

        def run(auditor, **kwargs):
            try:
                auditor(add, lambda msg: notes.append((entry, msg)), **kwargs)
            except (OSError, KeyError, ValueError, AssertionError, TypeError, IndexError) as exc:
                findings.append((entry, f'{auditor.__module__}.{auditor.__name__}: {type(exc).__name__}: {exc}'))

        if story := STORY_CHECKS.get(entry):
            run(story)
        run(check, **({'story_keys': checked} if check is pre else {}))
        scope = 'story fragment/card/lede' if story else 'headline/lede'
        findings.extend((entry, f'unchecked {scope} token {key}') for key in sorted(required - checked))
    print('entry\tfact key\tdisplay\tindependent value\ttolerance\tproducer/audit tier\tresult\tinput files (repo-relative)')
    for entry, key, shown, actual, why, tier, status, paths in rows:
        val = f'{actual:.12g}' if isinstance(actual, float) else str(actual)
        print('\t'.join((entry, key, shown, val, why, tier, status, '; '.join(dict.fromkeys(paths)))))
    print('\nR = raw-derived / inspected shipped sample; P = saved per-image/step aggregate; S = summary transcription.')
    for (entry, key), (claimed, warning) in PRODUCER_TIER_WARNINGS.items():
        if read_json(f'{ASSETS}/{entry}.facts.json').get(key, {}).get('tier') == claimed:
            print(f'TIER-WARN {entry} {key}: claims {claimed} but {warning}.')
    for entry, msg in notes:
        print(f'NOTE {entry}: {msg}')
    for entry, msg in findings:
        print(f'FAIL {entry}: {msg}')
    for entry, waivers in RAW_WAIVERS.items():
        for keys, why in waivers.items():
            print(f'RAW-WAIVER {entry} {keys}: {why} Summary values verified.')
    count = Counter(r[6] for r in rows)
    tiers = Counter(r[5].split('/')[-1] for r in rows if not r[1].startswith('@'))
    print(f'{sum(tiers.values())} fact rows ({dict(sorted(tiers.items()))}), '
          f'{required_count} required headline/lede/prologue fact keys, '
          f'{count["PASS"]} passing rows including literals, {count["FAIL"]} failing rows, '
          f'{len(findings)} coverage/tier-schema/input failures.')
    return int(bool(findings or count['FAIL']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', nargs='?', default=BUILD, help=f'built HTML page (default {BUILD})')
    raise SystemExit(main(parser.parse_args().build))
