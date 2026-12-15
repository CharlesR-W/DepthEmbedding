"""Joint diagonalisation of the per-layer Laplacians, against the supra-Laplacian embedding.

Network: ResNet-20 seed 0, CIFAR-10, step 64,000, 2,000 probe images, 12 layers (the talk's reference network).
Inputs (not in git): data/r20s0b/ops/operators_64000_<l>.npy (walks M_l, rule 0 = kNN graph), data/sets/depth_64000.npz
(supra-Laplacian eigenvectors at t = t*, c_l scales).

Three bases of functions on the images are compared, all through L_l = (I - M_l) / c_l:

  supra   eigenvectors of  blockdiag(L_l) + t (D_path (x) I): one slice per layer, slices may differ.
  jd      one orthonormal basis V for every layer, minimising  sum_l || off(V^T L_l V) ||_F^2  (orthogonal approximate joint
          diagonalisation, Jacobi rotations of Cardoso & Souloumiac 1996, as used on graph Laplacians by Eynard et al. 2015).
          The search is restricted to the span of every layer's first M nontrivial eigenvectors (12 M dimensions).
  mean    eigenvectors of  mean_l L_l: the supra-Laplacian's limit t -> infinity, and the exact joint eigenbasis when the L_l commute.

    uv run --with numpy --with scipy --with numba --with scikit-learn python jd/compute.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numba
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'jd/out'
NL, N, RULE = 12, 2000, 0
M_SUB, K = 24, 24
S_HEAT = 1.0


@numba.njit(cache=True)
def rjd(a, sweeps=80, eps=1e-9, rtol=1e-5):
    """Orthogonal approximate joint diagonalisation of a (m, n, n) symmetric. Returns V with V^T a_i V near diagonal.
    Stops when a full sweep lowers the off-diagonal sum of squares by less than rtol of its value."""
    m, n, _ = a.shape
    a = a.copy()
    v = np.eye(n)
    last = np.inf
    for sweep in range(sweeps):
        moved = False
        for p in range(n - 1):
            for q in range(p + 1, n):
                g00 = g01 = g11 = 0.0
                for i in range(m):
                    x = a[i, p, p] - a[i, q, q]
                    y = a[i, p, q] + a[i, q, p]
                    g00 += x * x; g01 += x * y; g11 += y * y
                ton, toff = g00 - g11, 2 * g01
                theta = 0.5 * np.arctan2(toff, ton + np.sqrt(ton * ton + toff * toff))
                c, s = np.cos(theta), np.sin(theta)
                if abs(s) > eps:
                    moved = True
                    for i in range(m):
                        for r in range(n):
                            t1, t2 = a[i, r, p], a[i, r, q]
                            a[i, r, p] = c * t1 + s * t2; a[i, r, q] = c * t2 - s * t1
                        for r in range(n):
                            t1, t2 = a[i, p, r], a[i, q, r]
                            a[i, p, r] = c * t1 + s * t2; a[i, q, r] = c * t2 - s * t1
                    for r in range(n):
                        t1, t2 = v[r, p], v[r, q]
                        v[r, p] = c * t1 + s * t2; v[r, q] = c * t2 - s * t1
        off = 0.0
        for i in range(m):
            for p in range(n):
                for q in range(n):
                    if p != q:
                        off += a[i, p, q] ** 2
        if not moved or last - off < rtol * off:
            break
        last = off
    return v, sweep + 1


def off2(a):
    return float((a ** 2).sum() - (np.einsum('ijj->ij', a) ** 2).sum())


def joint_basis(ls, us, m_sub, log=print):
    """ls (L, N, N) Laplacians, us (L, N, >=m_sub) each layer's own eigenvectors. Returns V (N, R) ordered by mean diagonal."""
    b, sv, _ = np.linalg.svd(np.concatenate([u[:, :m_sub] for u in us], 1), full_matrices=False)
    b = b[:, sv > 1e-8 * sv[0]]
    a = np.einsum('ni,lnm,mj->lij', b, ls, b, optimize=True)
    _, e = np.linalg.eigh(a.mean(0))
    a0 = np.einsum('pi,lpq,qj->lij', e, a, e, optimize=True)
    t0 = time.time()
    r, sweeps = rjd(a0)
    a1 = np.einsum('pi,lpq,qj->lij', r, a0, r, optimize=True)
    log(f'  subspace {b.shape[1]}: off^2 {off2(a0):.4f} (mean-Laplacian start) -> {off2(a1):.4f} in {sweeps} sweeps, {time.time() - t0:.0f}s')
    v = b @ e @ r
    d = np.einsum('lii->li', a1)
    o = np.argsort(d.mean(0))
    return v[:, o], dict(dim=int(b.shape[1]), off_start=off2(a0), off_end=off2(a1), sweeps=int(sweeps))


def frame_stats(f, m, u_own):
    """Orthonormal frame f (N, k) at a layer with walk m: mean Dirichlet energy tr(F^T (I-M) F)/k and overlap with the layer's own top-k space."""
    k = f.shape[1]
    return float(np.trace(f.T @ (f - m @ f)) / k), float(((f.T @ u_own[:, :k]) ** 2).sum() / k)


def main():
    from scipy.cluster.vq import kmeans2
    from sklearn.metrics import adjusted_rand_score as ari
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
    ms = np.stack([np.array(np.load(ROOT / f'data/r20s0b/ops/operators_64000_{l}.npy', mmap_mode='r')[RULE], dtype=np.float64) for l in range(NL)])
    assert np.abs(ms.sum(1) - 1).max() < 1e-9 and np.abs(ms - ms.transpose(0, 2, 1)).max() < 1e-12
    z = np.load(ROOT / 'data/sets/depth_64000.npz')
    c, tstar = z['c'], float(z['tstar'])
    g, vals = z['vecs_0'].astype(np.float64), z['vals_0']          # (L, N, 24), orthonormal over all (layer, image) pairs
    labels = np.load(ROOT / 'data/r20s0b/probe.npz')['labels'].astype(int)
    log('walks loaded')

    cen = np.eye(N) - 1.0 / N
    lam, us = [], []
    for l in range(NL):
        w, u = np.linalg.eigh(ms[l] - 1.0 / N)
        lam.append(w[::-1][:48]); us.append(u[:, ::-1][:, :48])
    lam, us = np.array(lam), np.array(us)
    c_own = np.array([np.mean(1 - lam[l, :8]) for l in range(NL)])
    assert np.allclose(c_own, c, rtol=1e-6), (c_own, c)
    ls = np.stack([cen @ (np.eye(N) - ms[l]) @ cen / c[l] for l in range(NL)])
    log('per-layer spectra done')

    wm, um = np.linalg.eigh(ls.mean(0) + np.ones((N, N)) / N * 1e3)   # constants pushed to the top
    v_mean = um[:, :48]
    v_jd, info = joint_basis(ls, us, M_SUB, log)
    alt = {}
    for m_sub in (12, 32):
        v_alt, inf2 = joint_basis(ls, us, m_sub, log)
        alt[m_sub] = dict(**inf2, overlap_K12=float(((v_alt[:, :12].T @ v_jd[:, :12]) ** 2).sum() / 12),
                          overlap_K24=float(((v_alt[:, :24].T @ v_jd[:, :24]) ** 2).sum() / 24))
    log('joint diagonalisation done', alt)

    # --- the three bases at each layer
    gn = g / np.linalg.norm(g, axis=1, keepdims=True)                 # unit slices
    weight = (g ** 2).sum(1) * NL                                     # (L, K): 1 = the mode's mass spread evenly over layers
    ray_supra = np.einsum('lnk,lnk->lk', gn, gn - np.matmul(ms, gn))  # slice Dirichlet energy f^T (I-M_l) f, unit slice
    ray_jd = np.stack([np.einsum('nk,nk->k', v_jd[:, :K], v_jd[:, :K] - ms[l] @ v_jd[:, :K]) for l in range(NL)])
    ray_mean = np.stack([np.einsum('nk,nk->k', v_mean[:, :K], v_mean[:, :K] - ms[l] @ v_mean[:, :K]) for l in range(NL)])
    const_share = (g.mean(0) ** 2).sum(0) * NL / (g ** 2).sum((0, 1))   # share of each supra mode that is the same at every layer
    adj = np.einsum('lnk,lnk->lk', gn[1:], gn[:-1])

    stats = {}
    for kk in (8, 16):
        rows = {n_: [] for n_ in ('own', 'supra', 'jd', 'mean')}
        for l in range(NL):
            q, _ = np.linalg.qr(g[l][:, :kk])
            for n_, f in (('own', us[l][:, :kk]), ('supra', q), ('jd', v_jd[:, :kk]), ('mean', v_mean[:, :kk])):
                rows[n_].append(frame_stats(f, ms[l], us[l]))
        stats[kk] = {n_: np.array(r) for n_, r in rows.items()}

    # K x K matrices V^T M_l V: how diagonal is each layer in the shared basis
    kd = 16
    mat_jd = np.stack([v_jd[:, :kd].T @ ms[l] @ v_jd[:, :kd] for l in range(NL)])
    mat_mean = np.stack([v_mean[:, :kd].T @ ms[l] @ v_mean[:, :kd] for l in range(NL)])
    qs = [np.linalg.qr(g[l][:, :kd])[0] for l in range(NL)]
    mat_supra = np.stack([gn[l][:, :kd].T @ ms[l] @ gn[l][:, :kd] for l in range(NL)])
    offshare = lambda a: np.array([off2(x[None]) / (x ** 2).sum() for x in a])
    cross = dict(jd_mean=float(((v_jd[:, :kd].T @ v_mean[:, :kd]) ** 2).sum() / kd),
                 supra_jd=[float(((qs[l].T @ v_jd[:, :kd]) ** 2).sum() / kd) for l in range(NL)],
                 supra_mean=[float(((qs[l].T @ v_mean[:, :kd]) ** 2).sum() / kd) for l in range(NL)])
    log('frame statistics done', {k_: round(v_, 3) if isinstance(v_, float) else np.round(v_, 2).tolist() for k_, v_ in cross.items()})

    # --- clusters: k-means, k = 12
    def km(x, k, seed=0):
        rng = np.random.default_rng(seed)
        best = None
        for _ in range(6):
            cen_, lab = kmeans2(x, k, minit='++', seed=int(rng.integers(1 << 30)))
            cost = ((x - cen_[lab]) ** 2).sum()
            if len(np.unique(lab)) == k and (best is None or cost < best[0]):
                best = (cost, lab)
        return best[1]

    kc = 12
    mu = 4 * np.sin(np.pi * np.arange(1, NL) / (2 * NL)) ** 2 * tstar
    tv = np.stack([np.repeat(np.cos(np.pi * j * (np.arange(NL) + .5) / NL) * np.sqrt(2 / (NL * N)), N) for j in range(1, NL)], 1)
    keep = mu <= vals[-1]
    phi_supra = np.concatenate([g.reshape(NL * N, -1) * np.exp(-S_HEAT * vals), tv[:, keep] * np.exp(-S_HEAT * mu[keep])], 1)
    lab_supra = km(phi_supra, kc).reshape(NL, N)                       # clusters of (image, layer) pairs: the talk's clusters
    d_jd = np.einsum('nk,lnm,mk->lk', v_jd[:, :K], ls, v_jd[:, :K], optimize=True)   # (L, K) diagonal of V^T L_l V
    d_mean = np.einsum('nk,lnm,mk->lk', v_mean[:, :K], ls, v_mean[:, :K], optimize=True)
    lab_jd = km(v_jd[:, :K] * np.exp(-S_HEAT * d_jd.mean(0)), kc)      # one partition of the images
    lab_mean = km(v_mean[:, :K] * np.exp(-S_HEAT * d_mean.mean(0)), kc)
    lab_jd_l = np.stack([km(v_jd[:, :K] * np.exp(-S_HEAT * d_jd[l]), kc) for l in range(NL)])   # the same basis, layer l's own weights
    lab_own = np.stack([km(us[l][:, :K] * np.exp(-S_HEAT * (1 - lam[l, :K]) / c[l]), kc) for l in range(NL)])
    aris = dict(
        supra_vs_jd=[ari(lab_supra[l], lab_jd) for l in range(NL)], supra_vs_jdl=[ari(lab_supra[l], lab_jd_l[l]) for l in range(NL)],
        supra_vs_own=[ari(lab_supra[l], lab_own[l]) for l in range(NL)], jd_vs_own=[ari(lab_jd, lab_own[l]) for l in range(NL)],
        jdl_vs_own=[ari(lab_jd_l[l], lab_own[l]) for l in range(NL)],
        supra_vs_class=[ari(lab_supra[l], labels) for l in range(NL)], own_vs_class=[ari(lab_own[l], labels) for l in range(NL)],
        jdl_vs_class=[ari(lab_jd_l[l], labels) for l in range(NL)],
        jd_vs_class=float(ari(lab_jd, labels)), mean_vs_class=float(ari(lab_mean, labels)), jd_vs_mean=float(ari(lab_jd, lab_mean)))
    n_supra = [int(len(np.unique(lab_supra[l]))) for l in range(NL)]
    log('clusters done', {k_: (round(v_, 3) if isinstance(v_, float) else np.round(v_, 2).tolist()) for k_, v_ in aris.items()}, n_supra)

    np.savez_compressed(
        OUT / 'jd.npz', c=c, tstar=tstar, lam=lam, vals=vals, labels=labels, v_jd=v_jd[:, :48].astype(np.float32), v_mean=v_mean.astype(np.float32),
        g=g.astype(np.float32), weight=weight, ray_supra=ray_supra, ray_jd=ray_jd, ray_mean=ray_mean, const_share=const_share, adj=adj,
        d_jd=d_jd, d_mean=d_mean, mat_jd=mat_jd, mat_mean=mat_mean, mat_supra=mat_supra,
        off_jd=offshare(mat_jd), off_mean=offshare(mat_mean), lab_supra=lab_supra, lab_jd=lab_jd, lab_mean=lab_mean, lab_jd_l=lab_jd_l, lab_own=lab_own,
        **{f'stat{kk}_{n_}': a for kk, d in stats.items() for n_, a in d.items()})
    (OUT / 'jd.json').write_text(json.dumps(dict(info=info, alt={str(k_): v_ for k_, v_ in alt.items()}, cross=cross, ari=aris, n_supra=n_supra,
                                                 m_sub=M_SUB, K=K, k_clusters=kc, s_heat=S_HEAT, tstar=tstar), indent=1))
    log('written', OUT)


if __name__ == '__main__':
    main()
