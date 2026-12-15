"""Data for the cluster explorer, second version: the talk's own clusters and the talk's own scatter coordinates.

SLaTE clusters  the talk's 12 k-means clusters of the (image, layer) pairs (site/assets/talk/sets/supra_sets_kmeans_k12),
                merged two at a time by the pair whose merge loses least chi-squared information on the supra walk
                exp(-L) (this is Ward's criterion in the coordinates phi; see sets_chi2.parts) down to 2.
raw clusters    k-means on each layer's activations (centred, unit length, from the centred cosine Gram matrix), with as
                many clusters as the SLaTE clustering has at that layer (clusters of at least MIN_SIZE images), relabelled
                to the SLaTE cluster each overlaps most (one to one).
scores          per layer, for the layer's heat kernel K_l = exp(-(I - M_l)/c_l): chi-squared kept as a share of I_chi2(X; Y) for that
                layer (one divisor per layer; the bound for the number of clusters is a separate series), and Shannon I(C; Y) in bits
                (X uniform, Y one step of K_l from X, C the cluster of X).

    OPENBLAS_NUM_THREADS=8 uv run --with numpy --with scipy python -u cx/prep2.py
"""
from __future__ import annotations

import base64
import gzip
import json
import time
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'cx/data'
SETS = ROOT / 'site/assets/talk/sets'
NL, N, RULE, S, MIN_SIZE = 12, 2000, 0, 1.0, 20
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode()


def km(x, k, seed=0, tries=4):
    rng, best = np.random.default_rng(seed), None
    for _ in range(tries):
        cen, lab = kmeans2(x, k, minit='++', seed=int(rng.integers(1 << 30)))
        cost = ((x - cen[lab]) ** 2).sum()
        if len(np.unique(lab)) == k and (best is None or cost < best[0]):
            best = (cost, lab)
    return best[1] if best else lab


def main():
    t0 = time.time()
    log = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
    D = json.load(open(SETS / 'supra_sets_kmeans_k12.json'))
    w = np.frombuffer(gzip.open(SETS / D['weights']['file']).read(), dtype=np.uint8).reshape(12, NL, N)
    lt = w.argmax(0)                                                              # (layer, image) -> talk cluster id
    coords = np.frombuffer(gzip.open(SETS / 'supra_coords.bin.gz').read(), dtype=np.uint8).reshape(NL, N, 3)
    cls = np.load(ROOT / 'data/r20s0b/probe.npz')['labels'].astype(int)

    # phi, exactly as sets_chi2.supra builds it (fi = 0: coupling t*)
    z = np.load(ROOT / 'data/sets/depth_64000.npz')
    g, vals = z['vecs_0'].astype(np.float64), z['vals_0'].astype(np.float64)
    t = float(z['tstar'] * z['factors'][0])
    mu = 4 * np.sin(np.pi * np.arange(1, NL) / (2 * NL)) ** 2 * t
    tv = np.stack([np.repeat(np.cos(np.pi * j * (np.arange(NL) + .5) / NL) * np.sqrt(2 / (NL * N)), N) for j in range(1, NL)], 1)
    keep = mu <= vals[-1]
    v = np.concatenate([g.reshape(NL * N, -1), tv[:, keep]], 1); lam = np.concatenate([vals, mu[keep]])
    o = np.argsort(lam); v, lam = v[:, o], lam[o]
    sig2 = np.exp(-2 * S * lam); phi = v * np.exp(-S * lam)
    retained = lambda a: float(sum((phi[a == b].sum(0) ** 2).sum() / (a == b).sum() for b in np.unique(a)))
    bound = lambda nb: float(sig2[:nb - 1].sum())
    # one divisor for the whole walk, whatever the number of clusters: I_chi2(X;Y) from the full supra-Laplacian spectrum
    TOT = float(json.loads((SETS / 'chi2.json').read_text())['operators']['supra_tstar']['total'])
    a12 = lt.ravel()
    r12 = retained(a12)
    assert abs(r12 - D['k_means']['retained']) < 2e-3, (r12, D['k_means']['retained'])
    log('talk partition reproduced: retained', round(r12, 5), 'share of bound', round(r12 / bound(12), 4))

    # merges: least chi-squared lost first (Ward in phi). A group is named by its smallest member id.
    grp = np.arange(12)
    levels = {12: dict(map=grp.tolist(), retained=r12, loss=0.0)}
    merges = []
    for m in range(11, 1, -1):
        ids = np.unique(grp)
        a = grp[a12]
        cen = {b: phi[a == b].mean(0) for b in ids}; n = {b: int((a == b).sum()) for b in ids}
        best = min(((n[p] * n[q] / (n[p] + n[q]) * ((cen[p] - cen[q]) ** 2).sum(), p, q) for i, p in enumerate(ids) for q in ids[i + 1:]))
        loss, p, q = best
        grp = np.where(grp == q, p, grp)
        r = retained(grp[a12])
        merges.append(dict(a=int(p), b=int(q), loss=float(loss), m=m))
        levels[m] = dict(map=grp.tolist(), retained=r, loss=float(loss))
    for m, lv in levels.items():
        lv['kept'] = round(lv['retained'] / TOT, 4); lv['bound'] = round(bound(m) / TOT, 4); lv['retained'] = round(lv['retained'], 5); lv['loss'] = round(lv['loss'], 5)
    log('merges', [(x['m'], x['a'], x['b'], round(x['loss'], 4)) for x in merges])
    # leaf order with no crossings: replay merges on ordered lists
    order = {i: [i] for i in range(12)}
    for x in merges:
        order[x['a']] = order[x['a']] + order.pop(x['b'])
    leaf = sum((order[k] for k in sorted(order, key=lambda k: min(order[k]))), [])

    # per-layer kernels and raw features
    ms = [np.array(np.load(ROOT / f'data/r20s0b/ops/operators_64000_{l}.npy', mmap_mode='r')[RULE], dtype=np.float64) for l in range(NL)]
    c = np.load(ROOT / 'jd/out/jd.npz')['c']
    eig, feat, ker = [], [], []
    for l in range(NL):
        wv, u = np.linalg.eigh(ms[l] - 1.0 / N)
        wv, u = wv[::-1], u[:, ::-1]
        sg = np.exp(-S * (1 - wv) / c[l]); sg[np.abs(u.sum(0)).argmax()] = 0.0   # drop the constant mode (added back as 1/N)
        K = (u * sg) @ u.T + 1.0 / N                                          # heat kernel, rows sum to 1
        assert np.abs(K.sum(1) - 1).max() < 1e-8
        s2 = np.sort(sg ** 2)[::-1]
        eig.append((s2, float(s2.sum())))                                     # spectrum, and I_chi2(X;Y) = sum of sigma^2
        ker.append(np.clip(K, 1e-300, None))
        gram = np.load(ROOT / f'data/r20s0b/gram/gram_64000_{l}.npy').astype(np.float64)
        gw, gu = np.linalg.eigh((gram + gram.T) / 2)
        kp = gw > 1e-9 * gw[-1]
        feat.append(gu[:, kp] * np.sqrt(gw[kp]))
    ixy = [float(np.log2(N) + (K * np.log2(K)).sum() / N) for K in ker]          # I(X; Y) in bits
    log('kernels; I(X;Y) bits', np.round(ixy, 2), 'chi2 totals', np.round([e[1] for e in eig], 3))

    def score(l, lab):
        ids = np.unique(lab)
        s2, tot = eig[l]
        q = np.stack([ker[l][lab == b].mean(0) for b in ids]); pi = np.array([(lab == b).mean() for b in ids])
        bits = float(np.log2(N) + (pi[:, None] * q * np.log2(q)).sum())
        chi = float((pi * N * (q ** 2).sum(1)).sum() - 1)                       # I_chi2(C;Y), exact
        # both are shares of this layer's I_chi2(X;Y): one divisor per layer, the same for every number of clusters
        return round(chi / tot, 4), round(bits, 4), len(ids), round(float(s2[:len(ids) - 1].sum()) / tot, 4)

    def lump(l, lab):
        """Lumped walk between the clusters at a layer: P[a][b] = chance that one step from an image of a lands in b."""
        ids = np.unique(lab); H = (lab[:, None] == ids[None, :]).astype(np.float64)
        P = (H.T @ ker[l] @ H) / H.sum(0)[:, None]
        return dict(ids=[int(x) for x in ids], p=[[round(float(x), 3) for x in r] for r in P])

    # Coherent Modes: one partition of the images per layer range (early = stem..b5, late = b6..logits, all), the talk's
    # k-means clusters of the average of the range's layer walks (cm_kmeans_sets.json, K = 12).  Ids are matched to the SLaTE
    # cluster each overlaps most over the range (colours only).  Detail: Ward merges on the rows of the averaged walk =
    # least chi-squared lost on that walk.
    cms = {}
    for rname in ('early', 'late', 'all'):
        cmd = json.loads((SETS / 'cm_kmeans_sets.json').read_text())['ranges'][f'{rname}_k12']
        l0, l1 = cmd['layers']
        w = np.frombuffer(gzip.open(SETS / cmd['weights']['file']).read(), dtype=np.uint8).reshape(12, 1, N)
        assert ((w > 0).sum(0) == 1).all()
        c0 = w.argmax(0)[0]
        ov = np.array([[(lt[l0:l1 + 1][:, c0 == a] == b).sum() for b in range(12)] for a in range(12)])
        ri, ci = linear_sum_assignment(-ov)
        relab = np.empty(12, int); relab[ri] = ci
        cm = relab[c0]
        cm_names = [None] * 12
        for q in cmd['sets']:
            cm_names[relab[q['id']]] = q['label'].replace('all: ', rname + ': ')
        mbar = 2 * np.mean(ms[l0:l1 + 1], 0) - np.eye(N)                          # average walk without the lazy half-step, as in the talk
        cm_ret = lambda a: float(sum((a == b).sum() * (mbar[a == b].mean(0) ** 2).sum() for b in np.unique(a)) - 1)
        log('coherent modes', rname, 'sizes', np.bincount(cm).tolist(), 'chi2 kept on the averaged walk', round(cm_ret(cm), 4), 'talk', cmd['retained'])
        assert abs(cm_ret(cm) - cmd['retained']) < 5e-3
        grp = np.arange(12); cm_levels = {12: grp.tolist()}; cm_merges = []
        for m in range(11, 1, -1):
            ids = np.unique(grp); a = grp[cm]
            cen = {b: mbar[a == b].mean(0) for b in ids}; n = {b: int((a == b).sum()) for b in ids}
            loss, p_, q_ = min(((n[p] * n[q] / (n[p] + n[q]) * ((cen[p] - cen[q]) ** 2).sum(), p, q) for i, p in enumerate(ids) for q in ids[i + 1:]))
            grp = np.where(grp == q_, p_, grp)
            cm_merges.append(dict(a=int(p_), b=int(q_), loss=float(loss), m=m)); cm_levels[m] = grp.tolist()
        order = {i: [i] for i in range(12)}
        for x in cm_merges:
            order[x['a']] = order[x['a']] + order.pop(x['b'])
        cm_leaf = sum((order[k] for k in sorted(order, key=lambda k: min(order[k]))), [])
        cms[rname] = dict(lab=cm, names=cm_names, merges=cm_merges, leaf=cm_leaf, levels=cm_levels, layers=[int(l0), int(l1)])

    cache = OUT / 'raw2.npz'
    rawk = dict(np.load(cache)) if cache.exists() else {}
    out_levels = []
    for m in range(12, 1, -1):
        gmap = np.array(levels[m]['map'])
        sl = gmap[lt]                                                             # (layer, image) group ids
        raw = np.zeros_like(sl); sc = dict(chi2=dict(slate=[], raw=[]), bits=dict(slate=[], raw=[]), n=dict(slate=[], raw=[]), bound=dict(slate=[], raw=[]))
        lp = dict(slate=[], raw=[])
        for l in range(NL):
            ids, cnt = np.unique(sl[l], return_counts=True)
            big = ids[cnt >= MIN_SIZE]
            k = len(big)
            key = f'{l}_{k}'
            if k < 2:
                r0 = np.zeros(N, int)
            else:
                if key not in rawk:
                    rawk[key] = km(feat[l], k, seed=l)
                r0 = rawk[key]
            ov = np.array([[((r0 == a) & (sl[l] == b)).sum() for b in big] for a in range(k)])
            ri, ci = linear_sum_assignment(-ov)
            relab = np.empty(k, int); relab[ri] = big[ci]
            raw[l] = relab[r0]
            for sp, lab in (('slate', sl[l]), ('raw', raw[l])):
                x, y, nb, bd = score(l, lab)
                sc['chi2'][sp].append(x); sc['bits'][sp].append(y); sc['n'][sp].append(nb); sc['bound'][sp].append(bd); lp[sp].append(lump(l, lab))
        for rname, c_ in cms.items():
            key = 'cm_' + rname; labc = np.array(c_['levels'][m])[c_['lab']]
            for k_ in sc:
                sc[k_][key] = []
            lp[key] = []
            for l in range(NL):
                x, y, nb, bd = score(l, labc)
                sc['chi2'][key].append(x); sc['bits'][key].append(y); sc['n'][key].append(nb); sc['bound'][key].append(bd); lp[key].append(lump(l, labc))
        out_levels.append(dict(m=m, cmmap={r: c_['levels'][m] for r, c_ in cms.items()}, map=levels[m]['map'], kept=levels[m]['kept'], bound=levels[m]['bound'], retained=levels[m]['retained'], loss=levels[m]['loss'],
                               raw=b64(raw), score=sc, lump=lp))
        log('level', m, 'supra kept', levels[m]['kept'], 'chi2 slate', sc['chi2']['slate'], 'raw', sc['chi2']['raw'])
    np.savez_compressed(cache, **rawk)

    bundle = dict(
        what='ResNet-20 seed 0, CIFAR-10, final weights (step 64,000); 2,000 probe images; 12 layers; coupling t*',
        sites=D['slices'], classes=D['classes'], cls=''.join(map(str, cls)), names=[q['label'] for q in D['sets']],
        n=N, L=NL, min_size=MIN_SIZE, xy=b64(coords[:, :, :2]), slate=b64(lt), levels=out_levels, merges=merges, leaf=leaf,
        ixy=[round(x, 3) for x in ixy], chi_total=[round(e[1], 4) for e in eig], total=TOT,
        cm={r: dict(lab=b64(c_['lab']), names=c_['names'], merges=c_['merges'], leaf=c_['leaf'], layers=c_['layers']) for r, c_ in cms.items()},
        talk=dict(retained=D['k_means']['retained'], kept=round(D['k_means']['retained'] / TOT, 4)))
    (OUT / 'x.js').write_text('window.CX2 = ' + json.dumps(bundle, separators=(',', ':')) + ';\n')
    (OUT / 'x.json').write_text(json.dumps({k: v for k, v in bundle.items() if k not in ('xy', 'slate', 'cls', 'cm')} | {'levels': [{k: v for k, v in lv.items() if k not in ('raw', 'lump')} for lv in out_levels]}, indent=1))
    log('wrote', (OUT / 'x.js').stat().st_size // 1024, 'KB')


if __name__ == '__main__':
    main()
