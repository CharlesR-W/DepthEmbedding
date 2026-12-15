"""Data bundle for the cluster explorer (ResNet-20 seed 0, CIFAR-10, step 64,000, 2,000 probe images, 12 layers).

Clusters of the images at every layer, made in five spaces, at k = 4, 8, 12, 16, 32:

  raw     k-means on the layer's activations (centred, unit length), recovered exactly from the centred cosine Gram matrix
  layer   k-means on the layer's own diffusion coordinates (eigenvectors of that layer's walk alone; no coupling)
  slate   k-means on the layer's slice of the supra-Laplacian coordinates (coupling t*), one k-means per layer
  slate_td  the talk's clusters: one k-means over all (image, layer) pairs of the supra-Laplacian coordinates; k is the total
  jd      k-means on the joint-diagonalisation coordinates: one partition of the images, the same at every layer

and, for each, how well it coarse-grains each layer's walk M_l (k x k lumped walk, share of the best k-block value).

    uv run --with numpy --with scipy --with pillow python cx/prep.py        # after jd/compute.py
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.cluster.vq import kmeans2

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'cx/data'
NL, N, RULE, S = 12, 2000, 0, 1.0
KS = (4, 8, 12, 16, 32)
KMODES = 24
LAYERS = ['stem', 'b1', 'b2', 'b3', 'b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'pool', 'logits']
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def km(x, k, seed=0, tries=4):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(tries):
        cen, lab = kmeans2(x, k, minit='++', seed=int(rng.integers(1 << 30)))
        cost = ((x - cen[lab]) ** 2).sum()
        if len(np.unique(lab)) == k and (best is None or cost < best[0]):
            best = (cost, lab)
    return best[1] if best else lab


def by_class(lab, cls):
    """Relabel clusters so that ids run in order of dominant class, then size (stable colours and stacking)."""
    ids = np.unique(lab)
    key = [(int(np.bincount(cls[lab == b], minlength=10).argmax()), -int((lab == b).sum())) for b in ids]
    order = [ids[i] for i in sorted(range(len(ids)), key=lambda i: key[i])]
    out = np.empty_like(lab)
    for new, old in enumerate(order):
        out[lab == old] = new
    return out


def quant(xy):
    """(n, 2) -> ints 0..1000, both axes on one scale, centred."""
    xy = xy - np.median(xy, 0)
    s = np.percentile(np.abs(xy), 99.5) or 1.0
    return np.clip(np.round(500 + 480 * xy / s), 0, 1000).astype(int)


def main():
    t0 = time.time()
    log = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'walk').mkdir(exist_ok=True)
    ms = np.stack([np.array(np.load(ROOT / f'data/r20s0b/ops/operators_64000_{l}.npy', mmap_mode='r')[RULE], dtype=np.float64) for l in range(NL)])
    j = np.load(ROOT / 'jd/out/jd.npz')
    cls, c, lam, g, vals, tstar = j['labels'], j['c'], j['lam'], j['g'].astype(np.float64), j['vals'], float(j['tstar'])
    v_jd, d_jd = j['v_jd'].astype(np.float64)[:, :KMODES], j['d_jd']
    log('loaded')

    own, sig = [], []
    for l in range(NL):
        w, u = np.linalg.eigh(ms[l] - 1.0 / N)
        own.append(u[:, ::-1][:, :48]); sig.append(np.exp(-2 * S * (1 - w[::-1][:48]) / c[l]))
    own, sig = np.array(own), np.array(sig)

    # coordinates each space clusters in, per layer
    feat = {'raw': [], 'layer': [], 'slate': [], 'jd': []}
    xy = {'raw': [], 'layer': [], 'slate': [], 'jd': []}
    prev = None
    for l in range(NL):
        gram = np.load(ROOT / f'data/r20s0b/gram/gram_64000_{l}.npy').astype(np.float64)
        w, u = np.linalg.eigh((gram + gram.T) / 2)
        keep = w > 1e-9 * w[-1]
        x = u[:, keep] * np.sqrt(w[keep])                      # rows reproduce the Gram matrix exactly
        feat['raw'].append(x)
        p2 = x[:, -2:][:, ::-1].copy()                          # first two principal axes of the Gram
        if prev is not None:
            p2 *= np.sign((p2 * prev).sum(0)) + ((p2 * prev).sum(0) == 0)
        prev = p2
        xy['raw'].append(quant(p2))
        lo = own[l][:, :KMODES] * np.sqrt(sig[l][:KMODES])
        feat['layer'].append(lo); xy['layer'].append(quant(own[l][:, :2]))
        feat['slate'].append(g[l] * np.exp(-S * vals) * np.sqrt(NL)); xy['slate'].append(quant(g[l][:, :2]))
        feat['jd'].append(v_jd * np.exp(-S * d_jd[l])); xy['jd'].append(quant(v_jd[:, :2] * np.exp(-S * d_jd[l, :2])))
    # one scale for all layers in the spaces whose coordinates are comparable across layers
    for sp in ('slate', 'jd'):
        raw_xy = [g[l][:, :2] for l in range(NL)] if sp == 'slate' else [v_jd[:, :2] * np.exp(-S * (d_jd[l, :2] - d_jd[:, :2].min(0))) for l in range(NL)]
        s = np.percentile(np.abs(np.concatenate(raw_xy)), 99.8)
        xy[sp] = [np.clip(np.round(500 + 480 * a / s), 0, 1000).astype(int) for a in raw_xy]
    log('features')

    mu = 4 * np.sin(np.pi * np.arange(1, NL) / (2 * NL)) ** 2 * tstar
    tv = np.stack([np.repeat(np.cos(np.pi * jj * (np.arange(NL) + .5) / NL) * np.sqrt(2 / (NL * N)), N) for jj in range(1, NL)], 1)
    keep = mu <= vals[-1]
    phi_td = np.concatenate([g.reshape(NL * N, -1) * np.exp(-S * vals), tv[:, keep] * np.exp(-S * mu[keep])], 1)

    cache = OUT / 'labels.npz'
    if cache.exists():
        zz = np.load(cache)
        labels = {sp: {k: list(zz[f'{sp}_{k}']) for k in KS} for sp in ('raw', 'layer', 'slate', 'jd', 'slate_td')}
    else:
        labels = {}
        for sp in ('raw', 'layer', 'slate'):
            labels[sp] = {k: [by_class(km(feat[sp][l], k, seed=l), cls) for l in range(NL)] for k in KS}
            log('k-means', sp)
        jd_one = {k: by_class(km(v_jd * np.exp(-S * d_jd.mean(0)), k), cls) for k in KS}
        labels['jd'] = {k: [jd_one[k]] * NL for k in KS}
        labels['slate_td'] = {}
        for k in KS:
            lab = by_class(km(phi_td, k), np.tile(cls, NL)).reshape(NL, N)
            labels['slate_td'][k] = [lab[l] for l in range(NL)]
        np.savez_compressed(cache, **{f'{sp}_{k}': np.array(labs) for sp, d in labels.items() for k, labs in d.items()})
    log('k-means jd, slate_td')

    def score(l, lab):
        """Lumped walk (blocks x blocks, rows sum to 1), block sizes, and the chi-squared kept as a share of the best k-block value."""
        ids = np.unique(lab)
        ind = np.stack([(lab == b) for b in ids]).astype(np.float64)            # (blocks, N)
        sizes = ind.sum(1)
        lump = ind @ ms[l] @ ind.T / sizes[:, None]
        phi = own[l] * np.sqrt(sig[l])
        kept = sum((phi[lab == b].sum(0) ** 2).sum() / (lab == b).sum() for b in ids)
        return lump, sizes, float(kept / sig[l][:max(len(ids) - 1, 1)].sum()), float(np.diag(lump) @ sizes / N)

    coarse = {}
    for sp, d in labels.items():
        coarse[sp] = {}
        for k, labs in d.items():
            rows = []
            for l in range(NL):
                lump, sizes, kept, stay = score(l, labs[l])
                ids = np.unique(labs[l])
                rows.append(dict(ids=ids.tolist(), size=sizes.astype(int).tolist(), lump=np.round(lump, 4).tolist(), kept=round(kept, 4), stay=round(stay, 4),
                                 cls=[np.bincount(cls[labs[l] == b], minlength=10).tolist() for b in ids]))
            coarse[sp][str(k)] = rows
    rng = np.random.default_rng(0)
    rand = {str(k): [round(float(np.mean([score(l, rng.permutation(labels['raw'][k][l]))[2] for _ in range(3)])), 4) for l in range(NL)] for k in KS}
    klass = [round(score(l, cls)[2], 4) for l in range(NL)]
    log('coarse-graining scores')

    # nested merges from k = 32: lump the pair whose merge loses the least chi-squared (Ward's criterion in the layer's diffusion coordinates)
    merges, merge_kept = {}, {}
    for sp in labels:
        merges[sp], merge_kept[sp] = [], []
        for l in range(NL):
            lab = labels[sp][32][l]
            phi = own[l] * np.sqrt(sig[l])
            ids = [int(b) for b in np.unique(lab)]
            n = {b: float((lab == b).sum()) for b in ids}
            sm = {b: phi[lab == b].sum(0) for b in ids}
            seq, kept = [], []
            while len(ids) > 2:
                best = None
                for i, a_ in enumerate(ids):
                    for b_ in ids[i + 1:]:
                        d = sm[a_] / n[a_] - sm[b_] / n[b_]
                        loss = n[a_] * n[b_] / (n[a_] + n[b_]) * float(d @ d)
                        if best is None or loss < best[0]:
                            best = (loss, a_, b_)
                _, a_, b_ = best
                sm[a_] = sm[a_] + sm[b_]; n[a_] += n[b_]; ids.remove(b_)
                seq.append([a_, b_])
                kept.append(round(float(sum((sm[b] ** 2).sum() / n[b] for b in ids) / sig[l][:len(ids) - 1].sum()), 4))
            merges[sp].append(seq); merge_kept[sp].append(kept)
    log('merge sequences')

    # walk matrices reordered by cluster (k = 12), pooled to 200 x 200, as greyscale images
    for sp in labels:
        for l in range(NL):
            lab = labels[sp][12][l]
            order = np.lexsort((cls, lab))
            m = ms[l][np.ix_(order, order)].reshape(200, 10, 200, 10).mean((1, 3)) * N    # 1 = uniform
            img = np.clip(255 * (1 - np.log1p(m) / np.log1p(40)), 0, 255).astype(np.uint8)
            Image.fromarray(img).save(OUT / 'walk' / f'{sp}_{l}.png')
    shutil.copy(ROOT / 'site/assets/talk/sets/sprite.png', OUT / 'sprite.png')

    doc = dict(
        net='ResNet-20 seed 0, CIFAR-10, step 64,000', n=N, layers=LAYERS, classes=CLASSES, cls=cls.tolist(), ks=list(KS),
        spaces=dict(raw='k-means on activations', layer="k-means on the layer's own diffusion coordinates", slate='k-means on the SLaTE coordinates of the layer',
                    slate_td='SLaTE through-depth clusters (one k-means over all image-layer pairs; k is the total)', jd='k-means on joint-diagonalisation coordinates (one partition for all layers)'),
        sprite=dict(file='sprite.png', tile=32, cols=50, rows=40),
        labels={sp: {str(k): [a.tolist() for a in labs] for k, labs in d.items()} for sp, d in labels.items()},
        xy={sp: [a.tolist() for a in v] for sp, v in xy.items()},
        coarse=coarse, kept_random=rand, kept_class=klass, merges=merges, merge_kept=merge_kept,
        walk_png='walk/<space>_<layer index>.png: the layer walk M_l with images reordered by the k = 12 clusters of <space>, pooled 10 x 10; dark = more probability')
    (OUT / 'bundle.json').write_text(json.dumps(doc, separators=(',', ':')))
    (OUT / 'bundle.js').write_text('window.CX=' + json.dumps(doc, separators=(',', ':')) + ';')   # loads from file:// too
    log('written', (OUT / 'bundle.json').stat().st_size // 1024, 'KB')
    for sp in labels:
        print(sp, 'kept, k=12:', [round(r['kept'], 2) for r in coarse[sp]['12']])
    print('random', rand['12'], '\nclass ', klass)


if __name__ == '__main__':
    main()
