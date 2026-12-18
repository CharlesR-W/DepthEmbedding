"""All-pairs transfer fits on the six cached trunk walks. See cms/IDEAS.md, I–III.

OPENBLAS_NUM_THREADS=1 uv run --no-project --with numpy --with scipy python cms/chain.py
Pass network IDs to compute a subset, or 'summarize' to rebuild the JSON from the six NPZs.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigs

from lib import K, NETS, OUT, REF, SITES, dist_curves, eigs as site_eigs, st, walks


class Walks:
    """Cache each Sinkhorn walk as sparse corrections plus its rank-one background."""

    def __init__(self, ms):
        self.L, self.n, _ = ms.shape
        self.sparse, self.v = [], []
        self.max_drop = 0.
        for m in ms:
            # For nonedges m_ab = v_a v_b. Nearly all triples (a,b,b+1)
            # are nonedges, so their median recovers the background exactly.
            v = np.sqrt(np.median(m[:, :-1] * m[:, 1:] / np.diag(m, 1), axis=1))
            correction = m - np.outer(v, v)
            tiny = np.abs(correction) < 1e-14
            self.max_drop = max(self.max_drop, np.max(np.abs(correction[tiny])))
            correction[tiny] = 0
            self.sparse.append(csr_matrix(correction))
            self.v.append(v)
        if self.max_drop > 1e-17:
            raise ValueError("Sinkhorn floor does not match the cached walks")

    def step(self, i, x):
        v = self.v[i]
        return self.sparse[i] @ x + (v if x.ndim == 1 else v[:, None]) * (v @ x)

    def apply(self, x):
        return np.stack([self.step(i, a) for i, a in enumerate(x)])

    def cross(self, y):
        """Sum over the other layers with only the intervening full walks."""
        u, v = np.zeros_like(y), np.zeros_like(y)
        for i in range(1, self.L):
            u[i] = y[i - 1] + self.step(i - 1, u[i - 1])
        for i in range(self.L - 2, -1, -1):
            v[i] = y[i + 1] + self.step(i + 1, v[i + 1])
        return (u + v) / (self.L - 1)


def modes(w, mu, tol):
    """C + diag(mu) in coordinates y = sqrt(M) f. Recover z with f = sqrt(M) z.

    In this basis the operator M cross(y) + mu y is similar to the symmetric one.
    Inner products of f are z.T @ y, not Euclidean inner products of y.
    """
    def mv(x):
        y = st.centre(x.reshape(w.L, w.n))
        return st.centre(w.apply(w.cross(y)) + mu[:, None] * y).ravel()

    size = w.L * w.n
    start = st.centre(np.random.default_rng(8).normal(size=(w.L, w.n)))
    op = LinearOperator((size, size), matvec=mv, dtype=float)
    e, y = eigs(op, k=K + 2, which='LR', ncv=50, v0=start.ravel(), tol=tol)
    order = np.argsort(e.real)[::-1]
    if np.max(np.abs(e.imag)) > 1e-9:
        raise ArithmeticError("Unexpected complex eigenvalue")
    e = e[order].real
    y = y[:, order[:K]].real.reshape(w.L, w.n, K)
    denom = e[None, None, :K] - mu[:, None, None]
    if np.min(np.abs(denom)) < 1e-10:
        raise ArithmeticError("Singular coordinate recovery")
    z = w.cross(y) / denom
    norm2 = (z * y).sum(axis=1)
    total = norm2.sum(axis=0)
    mass = (norm2 / total).mean(axis=1)
    return e, z / np.sqrt(total), mass


def equal_mass(w):
    """A scalar dual potential per slice gives an upper bound on the local fit."""
    def loss(mu):
        shift = mu - mu.mean()
        e, _, mass = modes(w, shift, 2e-8)
        return e[:K].mean(), mass - 1 / w.L

    result = minimize(loss, np.zeros(w.L), jac=True, method='BFGS',
                      options={'gtol': 8e-8, 'maxiter': 60})
    mu = result.x - result.x.mean()
    e, z, mass = modes(w, mu, 1e-11)
    if np.max(np.abs(mass - 1 / w.L)) > 1e-6 or e[K - 1] - e[K] < 1e-7:
        raise ArithmeticError(f"Check equal-mass optimum: {result.message}, {mass}")
    return mu, e, z, result.nfev


def invsqrt(g):
    eig, u = np.linalg.eigh((g + g.T) / 2)
    if eig[0] <= 1e-12 * eig[-1]:
        raise ArithmeticError("Rank-deficient polar update")
    return (u / np.sqrt(eig)) @ u.T


def local_fit(w, z0):
    """Orthonormalize the equal-mass slices and sweep exact block polar updates.

    X_i = sqrt(M_i) z_i, y_i = sqrt(M_i) X_i. The untouched side of each
    layer is cached once per sweep and the changed side is updated in order.
    """
    z = z0.copy()
    y = w.apply(z)
    for i in range(w.L):
        r = invsqrt(z[i].T @ y[i])
        z[i], y[i] = z[i] @ r, y[i] @ r
    history = []
    for sweep in range(501):
        order = list(range(w.L))
        if sweep % 2:
            order.reverse()
        b = np.zeros_like(y)
        for i, j in reversed(list(zip(order, order[1:]))):
            b[i] = y[j] + w.step(j, b[j])
        score = 2 * (b * y).sum() / (K * w.L * (w.L - 1))
        if history and score < history[-1] - 1e-11:
            raise ArithmeticError("Polar sweep decreased the objective")
        history.append(score)
        if sweep == 500 or (sweep >= 140 and score - history[-2] < 1e-10):
            break
        a = np.zeros_like(y[0])
        for i in order:
            h = a + b[i]
            h -= h.mean(axis=0)
            mh = w.step(i, h)
            r = invsqrt(h.T @ mh)
            z[i], y[i] = h @ r, mh @ r
            a = y[i] + w.step(i, a)
    return z, np.asarray(history)


def fit(net):
    start = time.monotonic()
    w = Walks(walks(net))
    zero = np.zeros(w.L)
    eg, zg, _ = modes(w, zero, 1e-11)
    mu, em, zm, evaluations = equal_mass(w)
    zl, history = local_fit(w, zm)
    lam, vec = site_eigs(net)
    if lam.min() <= 0:
        raise ArithmeticError("Positive definite walks required")

    def root(x):
        return vec @ (np.sqrt(lam)[:, :, None] * (vec.transpose(0, 2, 1) @ x))

    def spectral(z, e, potential):
        f = st.sign_fix(root(z))
        resid = root(w.cross(root(f))) + (potential[:, None, None] - e[:K]) * f
        err = np.linalg.norm(resid, axis=(0, 1)).max()
        np.testing.assert_allclose(f.reshape(-1, K).T @ f.reshape(-1, K), np.eye(K), atol=1e-9)
        if err > 1e-8:
            raise ArithmeticError(f"Spectral residual {err}")
        return f, err

    f, rg = spectral(zg, eg, zero)
    fm, rm = spectral(zm, em, mu)
    x = st.sign_fix(root(zl))
    y = root(x)
    local = (y * w.cross(y)).sum() / (K * w.L)
    delta = (np.diff(x, axis=0) ** 2).sum(axis=(1, 2)) / (2 * K)
    q = (y[1:] * y[:-1]).sum(axis=(1, 2)) / K
    overlap = np.linalg.norm(f.reshape(-1, K).T @ x.reshape(-1, K)) ** 2 / (K * w.L)
    orth = np.max(np.abs(x.transpose(0, 2, 1) @ x - np.eye(K)))
    mean = max(abs(a.mean(axis=1)).max() for a in (x, f, fm))
    mass_err = np.max(abs((fm ** 2).sum(axis=(1, 2)) / K - 1 / w.L))
    if max(orth, mean, abs(local - history[-1])) > 1e-9 or mass_err > 1e-6:
        raise ArithmeticError("Frame or score verification failed")
    bound = em[:K].mean() - mu.mean()
    if local > bound + 1e-8 or bound > eg[:K].mean() + 1e-8:
        raise ArithmeticError("Inconsistent local and global objectives")

    stats = dict(J_global=eg[:K].mean(), J_equal_mass_bound=bound, J_local=local,
                 overlap_global_local=overlap, global_mass=(f ** 2).sum(axis=(1, 2)) / K,
                 delta=delta, q=q, global_eigenvalues=eg[:K], global_gap=eg[K-1] - eg[K],
                 equal_mass_gap=em[K-1] - em[K], potential=mu, equal_mass_evals=evaluations,
                 sweeps=len(history)-1, J_initial=history[0], last_gain=history[-1]-history[-2],
                 global_residual=rg, equal_mass_residual=rm, equal_mass_max_error=mass_err,
                 local_orthogonality_error=orth, max_slice_mean=mean, max_walk_error=w.max_drop)
    np.savez(OUT / f'chain_{net}.npz', F_global=f, X_local=x, J_history=history, **stats)
    print(f'{net} in {time.monotonic() - start:.1f}s, J global {eg[:K].mean():.7f}, '
          f'equal {bound:.7f}, local {local:.7f}, overlap {overlap:.5f}, '
          f'{len(history)-1} sweeps, max residual {max(rg, rm):.2e}', flush=True)


def summarize():
    stats, frames = {}, {'global': {}, 'local': {}}
    for net in NETS:
        with np.load(OUT / f'chain_{net}.npz') as data:
            frames['global'][net] = data['F_global']
            frames['local'][net] = data['X_local']
            stats[net] = {k: data[k].tolist() for k in data.files
                          if k not in ('F_global', 'X_local', 'J_history')}
    distances = {}
    for method, raw in frames.items():
        curves = dist_curves(raw)
        distances[method] = {REF: [0.] * len(SITES), **{k: v.tolist() for k, v in curves.items()}}
    report = dict(reference=REF, K=K, N=frames['global'][REF].shape[1], layers=SITES,
                  links=[f'{a}→{b}' for a, b in zip(SITES, SITES[1:])],
                  method='All distinct layer pairs, uniform weights. Lazy symmetric Sinkhorn kNN15.',
                  arrays='F_global has orthonormal stacked columns. X_local has orthonormal columns per layer.',
                  J='Mean across K coordinates and all pairs, with X=sqrt(L) F. Local is feasible, not certified optimal.',
                  D='Squared Frobenius difference of slice Gram matrices divided by the sum of their squared norms. Slices have unit Frobenius norm.',
                  shuffled='Mean of c10-s1, in32-s0 and c100-s0 after independently permuting images once per network across all layers, seed 0.',
                  delta='Squared Frobenius change of X_local between adjacent layers divided by 2K.',
                  q='Adjacent inner product of sqrt(M_i) X_local_i and sqrt(M_{i+1}) X_local_{i+1} divided by K.',
                  overlap='Squared Frobenius norm of stacked F_global.T @ X_local divided by LK.',
                  networks=stats, distances=distances)
    (OUT / 'chain_results.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    args = sys.argv[1:]
    if args != ['summarize']:
        for net in args or NETS:
            if net not in NETS:
                raise SystemExit(f'Unknown network {net}')
            fit(net)
    if not args or args == ['summarize']:
        summarize()
