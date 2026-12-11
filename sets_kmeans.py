"""k-means blocks in the same files as the SEBA sets, for the switchable `?sets=kmeans` version of the two talk slides.

    uv run --with torch --with numpy --with scipy python sets_kmeans.py            # depth + training (b5, b9), k = 12 and 16
    uvx modal run sets_kmeans_modal.py; uv run --with torch --with numpy --with scipy python sets_kmeans.py cm    # Coherent Modes: cm_kmeans_sets.json

Same k-means as sets_chi2.py scores in chi2.json: k-means (scipy kmeans2, minit '++') on the singular-value-weighted
spectral coordinates phi = [mode vectors] * exp(-s lambda) of the supra walk (s = 1, the computed modes plus the
slice-constant modes below the cutoff), best of 6 starts by retained chi2, seeds drawn from the same
np.random.default_rng(0) stream in the same order as sets_chi2.supra() (the stream is replayed over the same list of k, so
the partition is the one that file scored; the check at the end compares with chi2.json).

A block is a hard set of (image, slice) pairs: weight 1 inside, 0 outside. Output (never overwrites an existing file):
  supra_sets_kmeans_k<K>.json, supra_weights_kmeans_k<K>.bin.gz                              depth (t = t*)
  train_sets_b<5|9>_lin_kmeans_k<K>.json, train_weights_b<5|9>_lin_kmeans_k<K>.bin.gz        training (lin checkpoints, t = t*)
Same fields as the SEBA files (see the README); "typical images" are the block's members nearest the block's centroid in phi at
the slices where the block is largest (peak, and the ends of its span), not highest-weight images.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2

import sets_analysis as A
from sets_chi2 import S_HEAT, parts

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'site/assets/talk/sets'
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
KS_WANT = (12, 16)


def coordinates(src, fi=0):
    """phi (nl*n, m) exactly as sets_chi2.supra builds it; also the slice-major layout (row = l * n + i)."""
    z = np.load(ROOT / 'data/sets' / src)
    g = z[f'vecs_{fi}'].astype(np.float64); vals = z[f'vals_{fi}'].astype(np.float64)
    t = float(z['tstar'] * z['factors'][fi])
    phi, sig2 = weighted_coordinates(g, vals, t)
    nl, n, _ = g.shape
    return phi, sig2, nl, n, t, float(z['tstar'])


def weighted_coordinates(g, vals, t):
    """Talk coordinates including the slice-constant modes below the spatial cutoff."""
    nl, n, m = g.shape
    mu = 4 * np.sin(np.pi * np.arange(1, nl) / (2 * nl)) ** 2 * t
    tv = np.stack([np.repeat(np.cos(np.pi * j * (np.arange(nl) + .5) / nl) * np.sqrt(2 / (nl * n)), n) for j in range(1, nl)], 1)
    keep = mu <= vals[-1]
    v = np.concatenate([g.reshape(nl * n, m), tv[:, keep]], 1); lam = np.concatenate([vals, mu[keep]])
    o = np.argsort(lam); v, lam = v[:, o], lam[o]
    return v * np.exp(-S_HEAT * lam), np.exp(-2 * S_HEAT * lam)


def run_kmeans(phi, cls, ks, wanted=KS_WANT):
    """Replay of sets_chi2.supra's loop (rng stream and selection rule)."""
    rng = np.random.default_rng(0)
    out = {}
    for k in ks:
        seeds = [int(rng.integers(1 << 30)) for _ in range(6)]
        if k in wanted:
            best = None
            for sd in seeds:
                _, l_ = kmeans2(phi, k, minit='++', seed=sd)
                if len(np.unique(l_)) == k:
                    r0 = parts(phi, l_, cls)[0]
                    best = (r0, l_) if best is None or r0 > best[0] else best
            out[k] = (best[1], best[0])
        for _ in range(5):
            rng.permutation(len(phi))
    return out


def centre(sets_):
    return [(np.array(st['mass_by_slice']) * np.arange(len(st['mass_by_slice']))).sum() / max(sum(st['mass_by_slice']), 1e-9) for st in sets_]


def build(phi, lab_pairs, nl, n, k, lab, slices, extra, chi_row, classes=CLASSES):
    """lab_pairs (nl*n,) block per (slice, image). Returns doc, weights uint8 (k, nl, n) with blocks ordered by centre of mass."""
    a = lab_pairs.reshape(nl, n)
    s = np.stack([(a == j).astype(float) for j in range(k)])                                   # (k, nl, n)
    first = A.summarise(s, lab, slices, classes, np.zeros(k), with_top=False)
    order = np.argsort(centre(first)); s = s[order]
    sets = A.summarise(s, lab, slices, classes, np.zeros(k), with_top=False)
    phi3 = phi.reshape(nl, n, -1)
    for j, st in enumerate(sets):
        members = s[j] > 0.5
        cen = phi3[members].mean(0)
        st['reliability'] = None; st['kept'] = True; st['n_pairs'] = int(members.sum())
        picks = [st['peak_slice']] + [l for l in st['span'] if l != st['peak_slice']]
        st['top'] = []
        for l in picks[:3]:
            idx = np.where(members[l])[0]
            d = ((phi3[l, idx] - cen) ** 2).sum(1)
            near = idx[np.argsort(d)[:16]]
            st['top'].append(dict(slice=int(l), images=[int(i) for i in near], weights=[1.0] * len(near)))
        st['match'] = {}
    sizes = sorted((st['n_pairs'] for st in sets), reverse=True)
    doc = dict(n=n, slices=[str(x) for x in slices], classes=classes, K=k, partition='kmeans', threshold=A.THRESH,
               kept_rule='all blocks kept (k-means blocks are hard: each (image, slice) pair is in exactly one block)',
               **extra, sets=sets,
               k_means=dict(what='k-means (scipy kmeans2, minit ++, best of 6 starts by retained chi2) on the singular-value-weighted spectral coordinates of the supra walk exp(-L), '
                                 'the same partition sets_chi2.py scores as "kmeans" in chi2.json. A block is a hard set of (image, slice) pairs: weight 1 inside, 0 outside, '
                                 'so mass_by_slice = size_by_slice = number of pairs; typical images = members nearest the block centroid.',
                            retained=chi_row['retained'], frac_bound=chi_row['frac_bound'], class_chi2=chi_row['class_chi2'], class_frac=chi_row['class_frac'],
                            block_sizes=sizes))
    q = np.round(255 * s).astype(np.uint8)
    return doc, q


def chi_row(chi2, op, k):
    c = next(c for c in chi2['curves'] if c['operator'] == op and c['partition'] == 'kmeans')
    i = c['k'].index(k)
    return {f: c[f][i] for f in ('retained', 'frac_bound', 'class_chi2', 'class_frac')}


def write(doc, q, jname, wname):
    for nm in (jname, wname):
        assert not (OUT / nm).exists(), f'{nm} exists; not overwriting'
    doc['weights'] = dict(file=wname, dtype='uint8', scale=255, shape=list(q.shape))
    (OUT / wname).write_bytes(gzip.compress(q.tobytes(), 6))
    (OUT / jname).write_text(json.dumps(doc, separators=(',', ':')))


def describe(doc):
    sl = doc['slices']
    for st in sorted(doc['sets'], key=lambda s_: s_['span'][0]):
        print(f"  k-block {st['id']:2d} n={st['n_pairs']:5d} span {sl[st['span'][0]]}..{sl[st['span'][1]]} peak {sl[st['peak_slice']]} "
              f"purity@peak {st['purity_by_slice'][st['peak_slice']]:.2f} {st['label']}")


def cm():
    """cm_kmeans_sets.json: k-means clusters of the Coherent Modes average walks (data/sets/kmeans_cm.json from sets_kmeans_modal.py),
    in the shape of cm_sets.json (one weight per image, no slice axis), keys all_k8 / all_k10 / all_k12, ... Weights 1 inside, 0 outside."""
    lab = np.load(ROOT / 'data/r20s0b/probe.npz')['labels'].astype(int)
    km = json.loads((ROOT / 'data/sets/kmeans_cm.json').read_text())
    chi2 = json.loads((OUT / 'chi2.json').read_text())
    slices = json.loads((ROOT / 'data/r20s0b/meta.json').read_text())['sites']
    rng_ = dict(all=(0, 12), early=(0, 6), late=(6, 12))
    out = dict(n=2000, classes=CLASSES, slices=[str(x) for x in slices], threshold=A.THRESH,
               what='k-means clusters of the Coherent Modes walk of each layer range (the average of the layer walks, without the lazy half-step): the partition '
                    'chi2.json scores as "kmeans" for cm_avg_<range>. A cluster is a hard set of images: weight 1 inside, 0 outside, one weight per image, fixed over the range. '
                    'mass = size = number of images; typical images = members nearest the cluster centroid.', ranges={})
    for name, (a, b) in rng_.items():
        row_ = {c['k'][i]: c['retained'][i] for c in chi2['curves'] if c['operator'] == f'cm_avg_{name}' and c['partition'] == 'kmeans' for i in range(len(c['k']))}
        for k_s, v in km[name].items():
            k = int(k_s)
            assert abs(v['retained'] - row_[k]) < 1e-4, (name, k, v['retained'], row_[k])
            labels = np.array(v['labels'])
            s = np.stack([(labels == j).astype(float)[None] for j in range(k)])                  # (k, 1, n)
            sets = A.summarise(s, lab, [f'{slices[a]}..{slices[b - 1]}'], CLASSES, np.zeros(k), n_top_slices=1, with_top=False)
            for j, st in enumerate(sets):
                for key in ('mass_by_slice', 'size_by_slice', 'share_by_slice', 'class_by_slice', 'purity_by_slice'):
                    st[key.replace('_by_slice', '')] = st.pop(key)[0]
                for key in ('adjacent_cos', 'peak_slice', 'span', 'reliability'):
                    st.pop(key, None)
                st['kept'] = True
                st['top'] = [dict(slice=0, images=v['nearest'][j], weights=[1.0] * len(v['nearest'][j]))]
            doc = dict(layers=[a, b - 1], K=k, retained=v['retained'], sets=sets)
            wname = f'cm_kmeans_weights_{name}_k{k}.bin.gz'
            assert not (OUT / wname).exists()
            q = np.round(255 * s).astype(np.uint8)
            (OUT / wname).write_bytes(gzip.compress(q.tobytes(), 6))
            doc['weights'] = dict(file=wname, dtype='uint8', scale=255, shape=list(q.shape))
            out['ranges'][f'{name}_k{k}'] = doc
            print(f'== cm k-means {name} k={k} retained {v["retained"]}')
            for st in sorted(sets, key=lambda x: -x['size']):
                print(f"  {st['id']:2d} size {st['size']:4d} purity {st['purity']:.2f} {st['label']}")
    assert not (OUT / 'cm_kmeans_sets.json').exists()
    (OUT / 'cm_kmeans_sets.json').write_text(json.dumps(out, separators=(',', ':')))


def main():
    lab = np.load(ROOT / 'data/r20s0b/probe.npz')['labels'].astype(int)
    chi2 = json.loads((OUT / 'chi2.json').read_text())
    # ---- depth
    slices = json.loads((ROOT / 'data/r20s0b/meta.json').read_text())['sites']
    phi, sig2, nl, n, t, tstar = coordinates('depth_64000.npz')
    cls = np.tile(lab, nl)
    res = run_kmeans(phi, cls, range(2, 17))
    for k, (l_, r0) in res.items():
        row = chi_row(chi2, 'supra_tstar', k)
        print(f'depth k={k}: retained {r0:.5f} (chi2.json {row["retained"]})')
        extra = dict(experiment='depth', net='ResNet-20 seed 0, CIFAR-10, final weights (step 64,000)', coupling=dict(t=round(t, 4), t_over_tstar=1.0),
                     K_choice=f'k = {k} blocks (12 and 16 are both given; the SEBA slide uses K = 16 of which the first 11 are kept).')
        doc, q = build(phi, l_, nl, n, k, lab, slices, extra, row)
        write(doc, q, f'supra_sets_kmeans_k{k}.json', f'supra_weights_kmeans_k{k}.bin.gz'); describe(doc)
    # ---- training
    for site in ('b5', 'b9'):
        old = json.loads((OUT / f'train_sets_{site}_lin_k16.json').read_text())
        phi, sig2, nl, n, t, tstar = coordinates(f'train_{site}_lin.npz')
        cls = np.tile(lab, nl)
        res = run_kmeans(phi, cls, (2, 4, 6, 8, 10, 12, 16))
        for k, (l_, r0) in res.items():
            row = chi_row(chi2, f'supra_train_{site}', k)
            print(f'train {site} k={k}: retained {r0:.5f} (chi2.json {row["retained"]})')
            extra = dict(experiment='training', net='ResNet-20 seed 0, CIFAR-10', site=site, steps=old['steps'], subset='lin',
                         coupling=dict(t=round(t, 4), t_over_tstar=1.0),
                         K_choice=f'k = {k} blocks (12 and 16 are both given).')
            doc, q = build(phi, l_, nl, n, k, lab, old['slices'], extra, row)
            doc['monitor'] = old['monitor']
            write(doc, q, f'train_sets_{site}_lin_kmeans_k{k}.json', f'train_weights_{site}_lin_kmeans_k{k}.bin.gz'); describe(doc)


if __name__ == '__main__':
    import sys
    cm() if sys.argv[1:] == ['cm'] else main()
