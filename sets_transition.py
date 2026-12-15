"""Does a clustering coarse-grain the step from one layer to the next?

Game. Hide an image, drawn uniformly. X is a neighbour of it at layer l (one step
of that layer's walk), Y is a neighbour of it at layer l+1. The joint law of
(X, Y) is Q/n with Q = P_l P_{l+1} (the walks are symmetric). Scores, all in
chi-squared information:

  total    I(X; Y)            = |Q|_F^2 - 1
  coarse   I(B(X); C(Y))      both ends replaced by their cluster
  half     I(B(X); Y)         told the cluster at l, asked for the point at l+1
  half_r   I(X; C(Y))         told the point at l, asked for the cluster at l+1
  bound    sum of the k-1 largest squared singular values of Q (after the first)

Writes site/assets/talk/sets/transition.json. Seconds on a laptop.
"""
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2

ROOT = Path(__file__).parent
SETS = ROOT / 'site/assets/talk/sets'
NL, N, K = 12, 2000, 12


def walks(lazy=True):
    out = []
    for si in range(NL):
        m = np.array(np.load(ROOT / f'data/r20s0b/ops/operators_64000_{si}.npy', mmap_mode='r')[0], dtype=float)
        out.append(m if lazy else 2 * m - np.eye(N))
    return out


def onehot(a):
    u = np.unique(a)
    e = (a[None, :] == u[:, None]).astype(float)
    return e / np.sqrt(e.sum(1, keepdims=True))        # orthonormal rows


def coarse(q, a, b):
    return float(((onehot(a) @ q @ onehot(b).T) ** 2).sum() - 1)


def half(q, a):
    return float(((onehot(a) @ q) ** 2).sum() - 1)


def km(phi, k, rng, score, starts=6):
    best = None
    for _ in range(starts):
        _, l_ = kmeans2(phi, k, minit='++', seed=int(rng.integers(1 << 30)))
        s = score(l_)
        if best is None or s > best[0]:
            best = (s, l_)
    return best[1]


def slate_labels():
    raw = gzip.open(SETS / 'supra_weights_kmeans_k12.bin.gz').read()
    w = np.frombuffer(raw, dtype=np.uint8).reshape(12, NL, N)
    assert ((w > 0).sum(0) == 1).all()
    return w.argmax(0)                                   # layer x image


def cm_labels(rng_name):
    raw = gzip.open(SETS / f'cm_kmeans_weights_{rng_name}_k{K}.bin.gz').read()
    w = np.frombuffer(raw, dtype=np.uint8).reshape(K, 1, N)
    assert ((w > 0).sum(0) == 1).all()
    return w.argmax(0)[0]


def main():
    rng = np.random.default_rng(0)
    lab = np.load(ROOT / 'data/r20s0b/probe.npz')['labels'].astype(int)
    meta = json.loads((SETS / 'supra_sets_kmeans_k12.json').read_text())
    P = walks(lazy=True)
    print('symmetry', max(abs(p - p.T).max() for p in P))
    sl = slate_labels()
    cm = {r: cm_labels(r) for r in ('early', 'late', 'all')}
    rows = []
    for l in range(NL - 1):
        q = P[l] @ P[l + 1]
        u, s, vt = np.linalg.svd(q)
        tot = float((s[1:] ** 2).sum())
        bound = float((s[1:K] ** 2).sum())
        a_opt = km(u[:, 1:K] * s[1:K], K, rng, lambda a: half(q, a))
        b_opt = km(vt[1:K].T * s[1:K], K, rng, lambda b: half(q.T, b))
        # Coherent Modes on the two-layer bracket: one partition for both ends
        avg = (P[l] + P[l + 1]) / 2
        ev, evec = np.linalg.eigh(avg)
        o = np.argsort(-ev)
        phi = evec[:, o[1:K]] * ev[o[1:K]]
        c2 = km(phi, K, rng, lambda a: coarse(q, a, a))
        # comment-1 check: do the leading subspaces agree?
        ov = float((np.linalg.svd(u[:, 1:K].T @ evec[:, o[1:K]], compute_uv=False) ** 2).mean())
        rnd = rng.integers(0, K, N)
        cmr = cm['early'] if l + 1 <= 5 else cm['late'] if l >= 6 else None
        parts = {
            'optimum': (a_opt, b_opt), 'cm_pair': (c2, c2), 'slate': (sl[l], sl[l + 1]),
            'cm_all': (cm['all'], cm['all']), 'class': (lab, lab), 'random': (rnd, rnd),
        }
        if cmr is not None:
            parts['cm_range'] = (cmr, cmr)
        # the same number of clusters SLaTE has at these two layers (its 12 are spread over depth)
        km_ = min(len(np.unique(sl[l])), len(np.unique(sl[l + 1])))
        cmk = km(evec[:, o[1:km_]] * ev[o[1:km_]], km_, rng, lambda a: coarse(q, a, a))
        parts['cm_pair_matched'] = (cmk, cmk)
        r = dict(l=l, name=f"{meta['slices'][l]}→{meta['slices'][l + 1]}", total=tot, bound=bound, bound_matched=float((s[1:km_] ** 2).sum()), k_matched=km_, overlap=ov, parts={})
        for nm, (a, b) in parts.items():
            r['parts'][nm] = dict(coarse=coarse(q, a, b), half=half(q, a), half_r=half(q.T, b), k_l=int(len(np.unique(a))), k_m=int(len(np.unique(b))))
        rows.append(r)
        print(r['name'], f"tot {tot:.2f} bound {bound:.2f} overlap {ov:.3f} |",
              ' '.join(f"{nm} {v['coarse']:.2f}/{v['half']:.2f}" for nm, v in r['parts'].items()))

    # comment 2: the walk's own time scale. One layer, the same partitions, t steps.
    scale = []
    li = 5
    for lazy in (False, True):
        w = P[li] if lazy else 2 * P[li] - np.eye(N)
        ev, evec = np.linalg.eigh(w)
        o = np.argsort(-ev)
        a1 = km(evec[:, o[1:10]] * ev[o[1:10]], 10, rng, lambda a: half(w, a))
        for t in (1, 2, 4, 8, 16):
            wt = (evec * ev ** t) @ evec.T
            tot = float((ev ** (2 * t)).sum() - 1)
            at = km(evec[:, o[1:10]] * ev[o[1:10]] ** t, 10, rng, lambda a: half(wt, a))
            same = float(sum(np.bincount(a1[at == c]).max() for c in np.unique(at)) / N)
            scale.append(dict(lazy=lazy, t=t, total=tot, kmeans_t1=half(wt, a1), kmeans_t=half(wt, at), cls=half(wt, lab), agree=same))
            print(f"layer {li} lazy={lazy} t={t}: total {tot:.2f}  k-means(t=1 clusters) {half(wt, a1):.2f} ({half(wt, a1) / tot:.0%})"
                  f"  class {half(wt, lab):.2f} ({half(wt, lab) / tot:.0%})  same clusters as t=1: {same:.0%}")

    out = dict(what=__doc__, k=K, walk='lazy 15-NN Sinkhorn walk of each layer, as stored', slices=meta['slices'], transitions=rows,
               scale=dict(layer=meta['slices'][li], rows=scale))
    (SETS / 'transition.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
