"""Shared pieces for the cms/ comparison: walks, site spectra, four constructions, projector distance.

Objects (SPEC_SPACETIME.md sections 1-2): per layer l a symmetric doubly stochastic lazy walk
M_l = (I + P_l)/2 on the N = 2,000 probe images, Laplacian L_l = I - M_l.

  E0  supra-Laplacian  L_t = blockdiag(L_l / c_l) + t (D_path (x) I), K = 16 lowest on S, t = t*
  E1  weighted average sum_l w_l H_l, H_l = L_l / (mean of first K nontrivial eigenvalues of L_l),
      w maximising F_K(w) = sum of the K lowest nontrivial eigenvalues (Coifman-Marshall-Steinerberger)
  E2  E0 along t
  E3  transfer-operator chain A f = lambda B f; (a) A[l, l+1] = A[l+1, l] = M_l (Trower et al.),
      (b) A[l+1, l] = Q_l = M_{l+1}^{1/2} M_l^{1/2}, A[l, l+1] = Q_l^T. B = diag(1, 2, ..., 2, 1) (x) I.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.linalg as sl
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'xp'))
import spacetime as st  # noqa: E402
import dm  # noqa: E402

GRAM = ROOT / 'data/cms/gram'
CACHE = ROOT / 'data/cms'
OUT = ROOT / 'cms/out'
NETS = ['c10-s0', 'c10-s1', 'in32-s0', 'c100-s0', 'svhn-s0', 'init-s0']
REF = 'c10-s0'
SITES = ['stem', 'b1', 'b2', 'b3', 'b4', 'b5', 'b6', 'b7', 'b8', 'b9']   # the "trunk" chain: first 10 Gram sites
K = 16


# ------------------------------------------------------------------ inputs

def labels(net=REF):
    return np.load(GRAM / net / 'meta.npz')['labels']


def walks(net):
    """(L, N, N) float64 lazy walks M_l, cached."""
    f = CACHE / 'walks' / f'{net}.npy'
    if f.exists():
        return np.load(f)
    G = np.load(GRAM / net / 'gram.npy', mmap_mode='r')
    n = G.shape[1]
    ms = np.stack([(dm.knn_kernel(np.asarray(G[l], np.float64), 15)['P'] + np.eye(n)) / 2 for l in range(len(SITES))])
    f.parent.mkdir(parents=True, exist_ok=True); np.save(f, ms)
    return ms


def eigs(net, ms=None):
    """Full eigendecomposition of every walk: lam (L, N) descending (constant first), vec (L, N, N). Cached."""
    f = CACHE / 'eigs' / f'{net}.npz'
    if f.exists():
        z = np.load(f); return z['lam'], z['vec']
    lam, vec = st.site_eigs(walks(net) if ms is None else ms)
    f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, lam=lam, vec=vec)
    return lam, vec


# ------------------------------------------------------------------ distances

def proj_dist(A, B):
    """D_l = |A A^T - B B^T|_F^2 / (|A A^T|_F^2 + |B B^T|_F^2) per layer; A, B (L, N, K) already per-layer unit Frobenius."""
    out = []
    for a, b in zip(A, B):
        aa = a.T @ a; bb = b.T @ b; ab = a.T @ b; na = (aa ** 2).sum(); nb = (bb ** 2).sum()
        out.append((na + nb - 2 * (ab ** 2).sum()) / (na + nb))
    return np.array(out)


def layer_unit(G):
    """(L, N, K) -> each layer slice divided by its Frobenius norm."""
    return G / np.linalg.norm(G, axis=(1, 2), keepdims=True)


def rotate_to(A, B):
    """Orthogonal Q (K x K) minimising |A - B Q|_F over all layers and images (curves2.py `resid`)."""
    u, _, vt = np.linalg.svd(B.reshape(-1, B.shape[-1]).T @ A.reshape(-1, A.shape[-1]))
    return u @ vt


def dist_curves(frames):
    """frames: dict net -> (L, N, K) raw slices. Returns dict net -> D_l from REF, plus 'shuffled'
    (rows of B permuted, one permutation for all layers, mean over the first three non-reference
    networks, rng seed 0: exactly the talk's control)."""
    A = layer_unit(frames[REF]); out = {}
    for n in NETS[1:]:
        out[n] = proj_dist(A, layer_unit(frames[n]))
    rng = np.random.default_rng(0); sp = []
    for n in NETS[1:4]:
        B = layer_unit(frames[n]); p = rng.permutation(B.shape[1]); sp.append(proj_dist(A, B[:, p]))
    out['shuffled'] = np.mean(sp, 0)
    return out


# ------------------------------------------------------------------ readouts of a layer-varying frame

def depth_share(G):
    """(K, L): share of each mode's squared norm at each layer."""
    w = (G ** 2).sum(1).T
    return w / w.sum(1, keepdims=True)


def neighbour_cos(G):
    """(K, L-1): cosine between unit slices of each mode at neighbouring layers (sign kept)."""
    u = G / np.linalg.norm(G, axis=1, keepdims=True)
    return np.einsum('lnk,lnk->kl', u[:-1], u[1:])


# ------------------------------------------------------------------ E0 / E2 supra-Laplacian

def supra_setup(net):
    ms = walks(net); lam, vec = eigs(net, ms)
    c = (1 - lam[:, 1:1 + st.SCALE_R]).mean(1)
    tstar = st.balance_direct(ms, c, eigs=(lam, vec))
    return ms, c, tstar


def supra(ms, c, t, k=K):
    vals, vecs = st.modes(ms, c, t, k=k)
    res = st.residual(ms, c, t, vals, vecs)
    rough, change = st.energy_terms(ms, c, vecs)
    return dict(vals=vals, vecs=vecs, resid=res, A=float(rough.sum()), B=float(change.sum()),
                A_mode=rough.sum(0), B_mode=change.sum(0))


# ------------------------------------------------------------------ E3 transfer-operator chain

def chain_modes(ms, offs, k=K, tol=1e-9):
    """Largest k eigenpairs of A f = lambda B f on S. A[l+1, l] = offs[l], A[l, l+1] = offs[l]^T.

    Solved as B^{-1/2} A B^{-1/2}; returns vals descending and f with sum_l b_l |f_l|^2 = 1."""
    nl, n, _ = ms.shape
    bi = st.PAPER_B(nl)[:, None, None] ** -.5
    offT = np.ascontiguousarray(np.transpose(offs, (0, 2, 1)))

    def mv(x):
        f = st.centre(x.reshape(nl, n, -1)) * bi
        out = np.zeros_like(f)
        out[:-1] += np.matmul(offT, f[1:])
        out[1:] += np.matmul(offs, f[:-1])
        return st.centre(out * bi).reshape(nl * n, -1)

    rng = np.random.default_rng(0)
    w, v = st._eig_top(mv, nl * n, k, tol, v0=st.centre(rng.standard_normal((nl, n, 1))).ravel())
    f = st.sign_fix(st.centre(v.reshape(nl, n, k)) * bi)
    # residual of the generalized problem, B-scaled
    Af = np.zeros_like(f); Af[:-1] += np.matmul(offT, f[1:]); Af[1:] += np.matmul(offs, f[:-1])
    res = np.sqrt(((Af - w * st.PAPER_B(nl)[:, None, None] * f) ** 2).sum((0, 1)))
    return w, f, res


def sqrt_walks(lam, vec):
    """Symmetric PSD square roots M_l^{1/2} from the site eigendecompositions."""
    return np.stack([(v * np.sqrt(np.clip(w, 0, None))) @ v.T for w, v in zip(lam, vec)])


def sym_energy(ms, S, f):
    """(lhs, rough_l, rough_{l+1}, change) per mode for variant (b):
    lhs = sum b_l |f_l|^2 - 2 sum f_{l+1}^T Q_l f_l ; change = sum |S_l f_l - S_{l+1} f_{l+1}|^2."""
    b = st.PAPER_B(len(ms))[:, None]
    Sf = np.matmul(S, f)
    lhs = (b * (f ** 2).sum(1)).sum(0) - 2 * np.einsum('lnk,lnk->k', Sf[1:], Sf[:-1])
    r = np.einsum('lnk,lnk->lk', f, f - np.matmul(ms, f))
    own, nxt = r[:-1].sum(0), r[1:].sum(0)
    change = ((Sf[:-1] - Sf[1:]) ** 2).sum((0, 1))
    return lhs, own, nxt, change


# ------------------------------------------------------------------ E1 weighted average

def lowest(Hw, k):
    """Lowest k nontrivial eigenpairs (plus the next value) of a Laplacian-like matrix with 1 in its kernel."""
    w, v = sl.eigh(Hw, subset_by_index=[0, k + 1], driver='evr')
    return w[1:k + 1], v[:, 1:k + 1], w[k + 1]


def avg_eval(Hs, w, k):
    Hw = np.tensordot(w, Hs, 1)
    vals, Psi, nxt = lowest(Hw, k)
    g = np.einsum('nk,lnk->l', Psi, np.matmul(Hs, Psi))   # tr(Psi^T H_l Psi)
    return dict(F=float(vals.sum()), g=g, vals=vals, Psi=Psi, gap=float(nxt - vals[-1]))


def maximise_F(Hs, k, iters=200, tol=1e-5, log=print):
    """Maximise the concave, 1-homogeneous F_k(w) = min_Psi sum_l w_l tr(Psi^T H_l Psi) over the simplex.

    Level bundle method: every evaluated frame gives F(w) <= g_i . w for all w (exact, by homogeneity),
    so the LP max over cuts is an upper bound U; best F seen is a lower bound. Next point: projection of
    the best point onto the level set {w : g_i . w >= lo + 0.5 (U - lo)} (a small QP, here by SLSQP)."""
    from scipy.optimize import minimize
    L = len(Hs)
    w = np.full(L, 1 / L)
    cuts, best, hist = [], None, []
    for it in range(iters):
        e = avg_eval(Hs, w, k); cuts.append(e['g'])
        if best is None or e['F'] > best[1]['F']:
            best = (w.copy(), e)
        G = np.array(cuts)
        # LP upper bound: max z s.t. z <= G w, sum w = 1, w >= 0
        r = linprog(np.r_[np.zeros(L), -1.0], A_ub=np.c_[-G, np.ones(len(G))], b_ub=np.zeros(len(G)),
                    A_eq=np.r_[np.ones(L), 0.0][None], b_eq=[1.0], bounds=[(0, None)] * L + [(None, None)])
        U, lo = -r.fun, best[1]['F']
        hist.append((it, lo, U))
        if (U - lo) <= tol * abs(U):
            break
        lev = lo + 0.5 * (U - lo)
        w0 = best[0]
        cons = [dict(type='eq', fun=lambda x: x.sum() - 1, jac=lambda x: np.ones(L)),
                dict(type='ineq', fun=lambda x: G @ x - lev, jac=lambda x: G)]
        q = minimize(lambda x: ((x - w0) ** 2).sum(), r.x[:L], jac=lambda x: 2 * (x - w0), constraints=cons,
                     bounds=[(0, 1)] * L, method='SLSQP', options=dict(ftol=1e-12, maxiter=300))
        w = np.clip(q.x, 0, None); w /= w.sum()
    log(f'    k={k}: {it + 1} evals, F={best[1]["F"]:.6f}, LP upper={U:.6f}')
    return best[0], best[1], U, hist
