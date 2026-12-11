"""chi2.json for the talk: chi-square measurements of SEBA-set partitions (see the notes written into the file).

    uvx --with numpy modal run sets_modal.py::chi2      # Coherent Modes operators -> data/sets/chi2_cm.json
    uv run --with torch --with numpy --with scipy python sets_chi2.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2

import sets_analysis as A

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'site/assets/talk/sets'
THR = 0.5
S_HEAT = 1.0


def parts(phi2, a, cls):
    """phi2 (n, m): orthonormal modes times sigma. Retained chi2 of partition a under P = sum sigma_i v_i v_i^T, and chi2 MI with cls."""
    blocks = np.unique(a)
    ret = sum((phi2[a == b].sum(0) ** 2).sum() / (a == b).sum() for b in blocks)
    classes, compact = np.unique(cls, return_inverse=True)
    tab = np.stack([np.bincount(compact[a == b], minlength=len(classes)) for b in blocks]) / len(a)
    mi = (tab ** 2 / np.outer(tab.sum(1), tab.sum(0))).sum() - 1
    return float(ret), float(mi), len(blocks)


def supra(fi, name, tfac, src='depth_64000.npz', ks=range(2, 17), kind='depth'):
    z = np.load(ROOT / 'data/sets' / src)
    lab = np.load(ROOT / 'data/r20s0b/probe.npz')['labels'].astype(int)
    g = z[f'vecs_{fi}'].astype(np.float64); vals = z[f'vals_{fi}'].astype(np.float64)       # (L, N, 24), (24,)
    nl, n, m = g.shape
    t = float(z['tstar'] * z['factors'][fi])
    cut = vals[-1]
    mu = 4 * np.sin(np.pi * np.arange(1, nl) / (2 * nl)) ** 2 * t
    tv = np.stack([np.repeat(np.cos(np.pi * j * (np.arange(nl) + .5) / nl) * np.sqrt(2 / (nl * n)), n) for j in range(1, nl)], 1)
    keep = mu <= cut
    v = np.concatenate([g.reshape(nl * n, m), tv[:, keep]], 1); lam = np.concatenate([vals, mu[keep]])
    assert np.abs(v.T @ v - np.eye(len(lam))).max() < 1e-4, np.abs(v.T @ v - np.eye(len(lam))).max()
    o = np.argsort(lam); v, lam = v[:, o], lam[o]
    sig2 = np.exp(-2 * S_HEAT * lam)
    phi = v * np.exp(-S_HEAT * lam)
    cls = np.tile(lab, nl)
    op = f'supra_{name}'
    info = dict(family='supra_laplacian', kind='heat', bracket=kind, slices=nl, n=nl * n, total=None, sigma2=[1.0] + [float(x) for x in sig2],
                n_modes=int(len(lam)), n_temporal=int(keep.sum()), t=round(t, 4), t_over_tstar=tfac, s=S_HEAT, cutoff_eigenvalue=float(cut))
    bound = lambda nb: float(sig2[:nb - 1].sum())
    rows = {k_: dict(operator=op, partition=k_, k=[], n_blocks=[], retained=[], frac_total=[], frac_bound=[], class_chi2=[], class_frac=[], unassigned=[])
            for k_ in ('seba_cm', 'seba', 'seba_all', 'kmeans', 'random')}
    rng = np.random.default_rng(0)

    def add(key, k, reps, un=0.0):
        vals_ = [parts(phi, x, cls) for x in reps]
        ret = float(np.mean([x[0] for x in vals_])); mi = float(np.mean([x[1] for x in vals_])); nb = vals_[0][2]
        r_ = rows[key]
        r_['k'].append(k); r_['n_blocks'].append(nb); r_['retained'].append(round(ret, 5)); r_['frac_total'].append(None)
        r_['frac_bound'].append(round(ret / bound(nb), 5)); r_['class_chi2'].append(round(mi, 5)); r_['class_frac'].append(round(mi / (min(nb, 10) - 1), 5))
        r_['unassigned'].append(round(un, 4))

    for k in ks:
        s, _ = A.seba_sets(g, k)
        w = s.reshape(k, nl * n)
        a = w.argmax(0); a[w.max(0) <= THR] = k
        add('seba', k, [a], float((a == k).mean()))
        a2 = w.argmax(0); far = np.where(w.max(0) <= 0)[0]
        a3 = a2.copy(); a3[far] = k
        add('seba_cm', k, [a3], len(far) / len(a3))
        cent = np.stack([phi[(a2 == j) & (w.max(0) > 0)].mean(0) for j in range(k)])
        a2[far] = ((phi[far, None] - cent[None]) ** 2).sum(2).argmin(1)
        add('seba_all', k, [a2], len(far) / len(a2))
        best = None
        for _ in range(6):
            _, l_ = kmeans2(phi, k, minit='++', seed=int(rng.integers(1 << 30)))
            if len(np.unique(l_)) == k:
                r0 = parts(phi, l_, cls)[0]
                best = (r0, l_) if best is None or r0 > best[0] else best
        add('kmeans', k, [best[1]])
        add('random', k, [rng.permutation(a) for _ in range(5)])
        print(op, k, {kk: (rows[kk]['frac_bound'][-1], rows[kk]['class_frac'][-1], rows[kk]['unassigned'][-1]) for kk in rows}, flush=True)
    curves = list(rows.values())
    for pname, a in (('class', cls), ('layer' if kind == 'depth' else 'checkpoint', np.repeat(np.arange(nl), n)), ('class_x_half', cls + 10 * (np.repeat(np.arange(nl), n) >= nl // 2))):
        ret, mi, nb = parts(phi, a, cls)
        curves.append(dict(operator=op, partition=pname, k=[nb], n_blocks=[nb], retained=[round(ret, 5)], frac_total=[None], frac_bound=[round(ret / bound(nb), 5)],
                           class_chi2=[round(mi, 5)], class_frac=[round(mi / 9, 5)], unassigned=[0.0]))
        print(op, pname, curves[-1]['frac_bound'], curves[-1]['class_frac'])
    return {op: info}, curves


NOTES = dict(
    setting='ResNet-20 seed 0, CIFAR-10, final weights, 2,000 probe images, 12 layers (stem .. logits). Every operator P is a Markov operator with a uniform '
            'stationary law. X is drawn uniformly, Y is one step of P from X.',
    operators='cm_avg_<bracket>: the average over the bracket\'s layers of the layers\' neighbour walks (the Sinkhorn-normalised 15-nearest-neighbour walk, '
              'WITHOUT the lazy half-step: with it, Y equals X half the time and every partition, a random one included, keeps a quarter of a unit per block). '
              'cm_prod_<bracket>: the product in depth order of the layers\' lazy walks (one pass through the bracket). Brackets: all = layers 1-12, '
              'early = 1-6, late = 7-12. supra_tstar / supra_quarter: the heat kernel exp(-s L) of the supra-Laplacian L on the 24,000 (layer, image) pairs '
              '(relative units, coupling t* or t*/4), s = 1, TRUNCATED to the modes below cutoff_eigenvalue (24 slice-mean-zero modes plus the layer-only modes below '
              'the cutoff); s = 1 is a choice (one unit of the relative time scale in which each layer\'s first eight modes relax at mean rate 1). '
              'supra_train_b9 / supra_train_b5: the same heat kernel exp(-s L), s = 1, for the through-training supra-Laplacian at one site '
              '(b9 = layer 10, the last residual block; b5 = layer 6, the middle block): 51 checkpoints (step 0 and every 1,280 steps) x 2,000 images '
              '= 102,000 (checkpoint, image) pairs, the same image linked between consecutive checkpoints, coupling t* of that site. A point is an '
              '(image, checkpoint) pair, so a partition may put one image in different blocks at different checkpoints; k = 2, 4, 6, 8, 10, 12, 16.',
    retained='chi-square mutual information I(B(X); Y) kept when X is replaced by its block B(X): sum over blocks of |sum of the block\'s rows of P|^2 / block size, minus 1. '
             'For the supra operators this is computed from the truncated mode list and is therefore a lower bound.',
    frac_total='retained / I(X; Y), where I(X; Y) = |P|_F^2 - 1 = sum of the squared singular values after the first (operators[op].total). Small for a one-step '
               'neighbour walk because most of I(X; Y) sits in thousands of small singular values. null for the supra operators (total not computed).',
    frac_bound='retained / (sum of the n_blocks - 1 largest squared singular values after the first): the most ANY partition into n_blocks blocks can retain. '
               'n_blocks counts the unassigned block where there is one.',
    class_chi2='chi-square mutual information between the block of X and the class label of the image (for supra operators the class of the pair\'s image).',
    class_frac='class_chi2 / (min(n_blocks, 10) - 1), its maximum. 1 = the blocks determine the class or the class determines the blocks, whichever has fewer.',
    partitions='seba_cm (PRIMARY, the Coherent Modes convention, seba_labels() in coherent.py): SEBA as below; a point goes to the set with its largest weight if that weight is positive, '
               'otherwise to one "unassigned" block (n_blocks = k + 1 when any point is unassigned; unassigned = its share). '
               'seba: SEBA on the operator\'s first k left singular vectors (constant included; for supra the constant and the first k - 1 slice-mean-zero modes); a point goes '
               'to the set with its largest weight if that weight is above 0.5, otherwise to one extra "unassigned" block (n_blocks = k + 1; unassigned = its share of points). '
               'seba_all: every point with a positive weight goes to its largest-weight set; points with no weight go to the set whose mean is nearest in the '
               'singular-value-weighted coordinates (n_blocks = k; unassigned = share placed that way). kmeans: k-means (best of 10 starts; 6 for supra) on the '
               'singular-value-weighted left singular coordinates (first 47; all kept modes for supra): the reference for a good k-block partition, not a proven optimum. '
               'random: the seba partition with points permuted (same block sizes), mean of 5 draws. class: the 10 classes as blocks (one point, k = 10). '
               'supra only: layer (depth) / checkpoint (training) = the slices as blocks; class_x_half = class crossed with first / second half of the slices (20 blocks). '
               'fiedler (added by sets_fiedler.py): recursive spectral bisection, no SEBA and no k-means. Start with all points in one block; for a block, take the walk '
               'restricted to it (renormalised to a walk on the block), its second eigenvector (the Fiedler vector), and cut along that vector at the threshold with the '
               'lowest conductance (cut weight over the smaller side\'s weight); to go from j to j + 1 blocks, split the block whose best cut has the lowest conductance. '
               'Blocks are nested, n_blocks = k, nothing is unassigned. The walk used is the operator itself for cm_avg and supra (symmetric), and P P^T for cm_prod '
               '(the symmetric walk whose eigenvectors are the left singular vectors the SEBA sets are built from).',
)

if __name__ == '__main__':
    cm = json.loads((ROOT / 'data/sets/chi2_cm.json').read_text())
    ops, curves = cm['operators'], cm['curves']
    for o in ops.values():
        o['sigma2'] = [round(x, 5) for x in o['sigma2']]; o['total'] = round(o['total'], 4)
        for k in ('check_total', 'row_sum_err', 'col_sum_err'):
            o.pop(k, None)
    jobs = [(0, 'tstar', 1.0, 'depth_64000.npz', range(2, 17), 'depth'), (1, 'quarter', 0.25, 'depth_64000.npz', range(2, 17), 'depth')]
    jobs += [(0, f'train_{site}', 1.0, f'train_{site}_lin.npz', (2, 4, 6, 8, 10, 12, 16), f'training, site {site}') for site in ('b9', 'b5')]
    for fi, name, tf, src, ks, kind in jobs:
        o2, c2 = supra(fi, name, tf, src, ks, kind)
        o2[f'supra_{name}']['sigma2'] = [round(x, 5) for x in o2[f'supra_{name}']['sigma2']]
        ops.update(o2); curves += c2
        doc = dict(notes=NOTES, threshold=THR, operators=ops, curves=curves)
        (OUT / 'chi2.json').write_text(json.dumps(doc, separators=(',', ':')))
    doc = dict(notes=NOTES, threshold=THR, operators=ops, curves=curves)
    (OUT / 'chi2.json').write_text(json.dumps(doc, separators=(',', ':')))
    print('wrote', OUT / 'chi2.json', (OUT / 'chi2.json').stat().st_size)
