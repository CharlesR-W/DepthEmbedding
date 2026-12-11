"""SEBA sets of supra-Laplacian eigenvectors: shared readout for the depth and the through-training experiments.

A set is one SEBA vector on all (slice, image) pairs (slice = layer or training checkpoint), weights in [0, 1].
SEBA input: the constant vector (the operator's eigenvalue-0 eigenvector) and the first K - 1 eigenvectors that are
mean-zero on every slice (the "spatial" ones; `spacetime.modes` solves inside that sector). Slice-constant
("temporal") eigenvectors other than the constant are left out, following Froyland, Kalia & Koltai's reading of
the supra-Laplacian (arXiv:2409.11984).
"""
from __future__ import annotations

import numpy as np

THRESH = 0.5


def stored_modes(path, fi=3, scale=0):
    """Eigenvectors (L, N, 16) and eigenvalues from a stage file st_<step>_0.npz (relative units, coupling index fi)."""
    z = np.load(path)
    u = z['vecs'][scale, fi].astype(np.float64) / 32767 * z['vmax'][scale, fi][..., None]     # (K, L, N) unit slices
    f = u * np.sqrt(z['weight'][scale, fi].astype(np.float64))[..., None]
    return f.transpose(1, 2, 0), z['vals'][scale, fi], float(z['t'][scale, fi]), float(z['tstar_own' if scale == 0 else 'tstar_none'])


def seba_sets(g, k, const=True):
    """g (L, N, >=k) orthonormal eigenvectors -> weights (k, L, N) in SEBA's reliability order, reliability (k,)."""
    import torch
    from seba import seba, seba_reconstruct

    nl, n, _ = g.shape
    if const:
        v = np.concatenate([np.full((nl * n, 1), (nl * n) ** -.5), g[:, :, :k - 1].reshape(nl * n, k - 1)], 1)
    else:
        v = g[:, :, :k].reshape(nl * n, k)
    vt = torch.from_numpy(v)
    s, rot, perm = seba(vt, k, return_transform=True)
    raw = seba_reconstruct(vt, rot, perm, clip=False)
    return s.numpy().T.reshape(k, nl, n), raw.min(0).values.numpy()


def cosines(a, b):
    """Cosine between every set of a and every set of b, as vectors on all (slice, image) pairs."""
    a = a.reshape(len(a), -1); b = b.reshape(len(b), -1)
    return (a @ b.T) / np.outer(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)).clip(1e-300)


def r(x, d=3):
    return np.round(np.asarray(x, dtype=float), d).tolist()


def summarise(s, labels, slices, classes, rel, top_n=16, n_top_slices=3, perms=None, with_top=True):
    """Per-set readouts. labels (N,) or (L, N); perms (L, N): image shown at index i of slice l is perms[l][i]."""
    k, nl, n = s.shape
    lab = np.broadcast_to(labels, (nl, n))
    onehot = np.eye(len(classes))[lab]                                   # (L, N, C)
    out = []
    for j in range(k):
        w = s[j]
        mass = w.sum(1)
        cls = np.einsum('ln,lnc->lc', w, onehot)
        cls = cls / mass[:, None].clip(1e-12)
        cls[mass < 1e-9] = 0
        peak = int(mass.argmax())
        alive = np.where(mass >= .2 * mass[peak])[0]
        lo, hi = peak, peak
        while lo - 1 in alive: lo -= 1
        while hi + 1 in alive: hi += 1
        adj = [float((w[l] @ w[l + 1]) / max(np.linalg.norm(w[l]) * np.linalg.norm(w[l + 1]), 1e-300)) for l in range(nl - 1)]
        top_cls = np.argsort(-cls[peak])
        where = 'all' if (lo == 0 and hi == nl - 1) else 'early' if hi < nl * .5 else 'late' if lo >= nl * .5 else \
            'early-mid' if lo == 0 else 'mid-late' if hi == nl - 1 else 'middle'
        names = [classes[c] for c in top_cls[:3] if cls[peak, c] >= .2]
        row = dict(id=j, reliability=round(float(rel[j]), 3), mass_by_slice=r(mass, 1),
                   size_by_slice=(w > THRESH).sum(1).tolist(), share_by_slice=r(mass / mass.sum(), 4),
                   class_by_slice=r(cls), purity_by_slice=r(cls.max(1)), adjacent_cos=r(adj),
                   peak_slice=peak, span=[int(lo), int(hi)], top_class=int(top_cls[0]),
                   label=f"{where}: {' + '.join(names) if names else 'mixed'}")
        if with_top:
            picks = [peak] + [l for l in (lo, hi) if l != peak]
            row['top'] = []
            for l in picks[:n_top_slices]:
                order = np.argsort(-w[l])[:top_n]
                imgs = order if perms is None else perms[l][order]
                row['top'].append(dict(slice=int(l), images=[int(i) for i in imgs], weights=r(w[l][order])))
        out.append(row)
    return out


def describe(sets, slices):
    for st in sets:
        sh = ' '.join(f'{int(round(100 * x)):2d}' for x in st['share_by_slice']) if len(slices) <= 16 else \
            ' '.join(f'{int(round(100 * x)):2d}' for x in st['share_by_slice'][::max(1, len(slices) // 16)])
        print(f"set {st['id']:2d} rel {st['reliability']:+.2f} span {slices[st['span'][0]]}..{slices[st['span'][1]]} "
              f"peak {slices[st['peak_slice']]} size@peak {st['size_by_slice'][st['peak_slice']]:4d} "
              f"purity@peak {st['purity_by_slice'][st['peak_slice']]:.2f} {st['label']:32s} | {sh}")
