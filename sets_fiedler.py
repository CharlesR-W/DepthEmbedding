"""Recursive Fiedler bisection as one more partition ('fiedler') for chi2.json (talk, 2026-12-09).

Method (same for every operator): start with one block; for a block, take the symmetric walk S restricted to the block
(S_BB, renormalised: degrees d = S_BB 1, walk D^-1 S_BB), its second eigenvector (largest algebraic eigenvalue after the
stationary one), sweep-cut along it at the lowest conductance cut(A, B\\A) / min(vol A, vol B\\A); to go from j to j+1 blocks
split the block whose best cut has the lowest conductance. Each block's cut is computed once. Nested for k = 2..16.

Symmetric walk S per operator: cm_avg_* the operator itself (symmetric); cm_prod_* P P^T (the walk SEBA's left singular
vectors diagonalise, and the matrix the chi-square score is a function of); supra_* the truncated heat kernel
11^T/N + Phi Phi^T (PSD, rank <= ~36), handled in factored form, never as an N x N matrix.

    uvx modal run sets_modal.py::fiedler                                      # cm operators -> data/sets/fiedler_cm.json
    uv run --with torch --with numpy --with scipy python sets_fiedler.py      # supra operators locally, then merges both into chi2.json
"""
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'site/assets/talk/sets/chi2.json'


def _sweep(order, vol_cum, inside_cum, tot):
    """Best prefix of `order` by conductance. vol_cum[t], inside_cum[t] = vol and 1_A^T S 1_A of the first t+1 points (t < m-1)."""
    cut = vol_cum - inside_cum
    cond = cut / np.minimum(vol_cum, tot - vol_cum)
    t = int(np.argmin(cond))
    return float(cond[t]), order[:t + 1]


def cut_dense(S):
    """S (m, m) symmetric, nonnegative degrees. -> (conductance, indices of one side) or None if m < 2."""
    m = len(S)
    if m < 2:
        return None
    d = S.sum(1)
    w, v = np.linalg.eigh(S / np.sqrt(np.outer(d, d)))
    psi = v[:, -2] / np.sqrt(d)
    o = np.argsort(psi)
    inside = np.diag(S[np.ix_(o, o)].cumsum(0).cumsum(1))[:-1]
    return _sweep(o, np.cumsum(d[o])[:-1], inside, d.sum())


def cut_lowrank(U, stats=None):
    """S = U U^T (PSD) with U (m, r). Same cut, never forming S."""
    m = len(U)
    if m < 2:
        return None
    d = U @ U.sum(0)
    if stats is not None:
        stats.append((int((d <= 1e-12).sum()), m))
    d = np.maximum(d, 1e-12)
    u, s, _ = np.linalg.svd(U / np.sqrt(d)[:, None], full_matrices=False)
    psi = u[:, 1] / np.sqrt(d)
    o = np.argsort(psi)
    inside = (np.cumsum(U[o], 0)[:-1] ** 2).sum(1)
    return _sweep(o, np.cumsum(d[o])[:-1], inside, d.sum())


def nested_fiedler(n, make_cut, kmax=16):
    """-> {k: labels (n,)} for k = 1..kmax. make_cut(idx) -> (conductance, side indices into idx) or None."""
    labels = np.zeros(n, int)
    cuts = {0: (make_cut(np.arange(n)), np.arange(n))}
    out, conds = {1: labels.copy()}, []
    for k in range(2, kmax + 1):
        live = {b: c for b, c in cuts.items() if c[0] is not None}
        b = min(live, key=lambda b: live[b][0][0])
        (cond, side), idx = cuts.pop(b)
        left = np.zeros(len(idx), bool); left[side] = True
        labels[idx[left]] = k - 1
        for lab, ii in ((b, idx[~left]), (k - 1, idx[left])):
            cuts[lab] = (make_cut(ii), ii)
        out[k] = labels.copy(); conds.append(cond)
    return out, conds


def curve(operator, scorer, parts_by_k, bound, total=None, cls=None):
    """Same fields and rounding as sets_chi2.supra.add / sets_modal.chi2_cm.add. scorer(a) -> (retained, class_chi2, n_blocks)."""
    r_ = dict(operator=operator, partition='fiedler', k=[], n_blocks=[], retained=[], frac_total=[], frac_bound=[], class_chi2=[], class_frac=[], unassigned=[])
    for k, a in parts_by_k.items():
        ret, mi, nb = scorer(a)
        r_['k'].append(k); r_['n_blocks'].append(nb); r_['retained'].append(round(ret, 5))
        r_['frac_total'].append(None if total is None else round(ret / total, 5))
        r_['frac_bound'].append(round(ret / bound(nb), 5)); r_['class_chi2'].append(round(mi, 5))
        r_['class_frac'].append(round(mi / (min(nb, 10) - 1), 5)); r_['unassigned'].append(0.0)
    return r_


def supra_fiedler(fi, name, tfac, src, ks, kind):
    """The supra operators, same construction as sets_chi2.supra (truncated heat kernel, s = 1), scored by sets_chi2.parts."""
    import sets_chi2 as C
    z = np.load(ROOT / 'data/sets' / src)
    lab = np.load(ROOT / 'data/r20s0b/probe.npz')['labels'].astype(int)
    g = z[f'vecs_{fi}'].astype(np.float64); vals = z[f'vals_{fi}'].astype(np.float64)
    nl, n, m = g.shape
    t = float(z['tstar'] * z['factors'][fi]); cut = vals[-1]
    mu = 4 * np.sin(np.pi * np.arange(1, nl) / (2 * nl)) ** 2 * t
    tv = np.stack([np.repeat(np.cos(np.pi * j * (np.arange(nl) + .5) / nl) * np.sqrt(2 / (nl * n)), n) for j in range(1, nl)], 1)
    keep = mu <= cut
    v = np.concatenate([g.reshape(nl * n, m), tv[:, keep]], 1); lam = np.concatenate([vals, mu[keep]])
    o = np.argsort(lam); v, lam = v[:, o], lam[o]
    sig2 = np.exp(-2 * C.S_HEAT * lam); phi = v * np.exp(-C.S_HEAT * lam)
    cls = np.tile(lab, nl); N = nl * n
    U = np.concatenate([np.full((N, 1), N ** -.5), phi], 1)          # P = 11^T/N + Phi Phi^T = U U^T
    stats = []
    t0 = time.time()
    parts, conds = nested_fiedler(N, lambda idx: cut_lowrank(U[idx], stats), max(ks))
    print(f'supra_{name}: {time.time() - t0:.1f}s, conductances', np.round(conds, 3), 'blocks with nonpositive degree rows (count, size):', [s for s in stats if s[0]], flush=True)
    bound = lambda nb: float(sig2[:nb - 1].sum())
    c = curve(f'supra_{name}', lambda a: C.parts(phi, a, cls), {k: parts[k] for k in ks}, bound)
    c['nonpositive_degree_rows'] = int(sum(s[0] for s in stats))
    return c


if __name__ == '__main__':
    import sets_chi2 as C
    doc = json.loads(OUT.read_text())
    cm = json.loads((ROOT / 'data/sets/fiedler_cm.json').read_text())
    new = list(cm['curves'])
    jobs = [(0, 'tstar', 1.0, 'depth_64000.npz', range(2, 17), 'depth'), (1, 'quarter', 0.25, 'depth_64000.npz', range(2, 17), 'depth')]
    jobs += [(0, f'train_{s}', 1.0, f'train_{s}_lin.npz', (2, 4, 6, 8, 10, 12, 16), 'training') for s in ('b9', 'b5')]
    for j in jobs:
        c = supra_fiedler(*j)
        c.pop('nonpositive_degree_rows')
        new.append(c)
    doc['curves'] = [c for c in doc['curves'] if c['partition'] != 'fiedler'] + new
    doc['notes']['partitions'] = C.NOTES['partitions']
    OUT.write_text(json.dumps(doc, separators=(',', ':')))
    print('wrote', OUT, len(doc['curves']), 'curves')
