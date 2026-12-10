"""Toy examples for the Primer tab, computed with the project's own kernel and through-depth operator.

    uv run --with numpy --with scipy python site/primer/make_toys.py            # writes site/assets/primer/toys.json

Two toys.

strip   One set of points on a long thin strip, drawn in two shapes (rolled up, and bent into an S). The neighbour
        graph (union 15-NN, self-loops removed, symmetric Sinkhorn: invert/dm.py:knn_kernel) is built on the rolled
        shape. Shipped: both shapes, each point's 15 nearest neighbours in each shape and how many are shared, the walk
        P (sparse), and the walk's first two non-constant eigenvectors.

net     A toy "network": 240 points carried through 10 layers by a flow that splits one blob into two groups, then
        each into two. Each layer gets its own neighbour graph (same rule). Shipped: the layer pictures, each layer's
        own two-mode map (independent eigenproblems), and the joint through-depth modes (invert/dm.py:joint_modes,
        relative site units) at three multiples of the balance coupling t*.

net2    A second toy network for the talk's Graph and Overlay slides: the same inputs and flow, 4 layers, each layer in
        its own bent coordinates (see net2()). Shipped: its layer pictures and the PCA / coupled-embedding overlays.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "invert"))
import dm  # noqa: E402

K_NN = 15
FACTORS = [1 / 16, 1.0, 16.0]                # coupling as a multiple of the balance coupling t*: weak, default, strong


def walk(x: np.ndarray, k: int = K_NN) -> np.ndarray:
    """Symmetric doubly stochastic walk on points x (n, d): union k-NN on Euclidean distance, no self-loops."""
    d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    return dm.knn_kernel(1 - d, k=k)["P"]          # knn_kernel ranks by 1 - C, so C = 1 - d ranks by distance


def knn_lists(x: np.ndarray, k: int = K_NN) -> np.ndarray:
    d = ((x[:, None] - x[None]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, 1)[:, :k]


def top_modes(p: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """First k non-constant eigenpairs of a symmetric walk, each vector scaled to unit root-mean-square."""
    w, v = np.linalg.eigh((p + p.T) / 2)
    w, v = w[::-1], v[:, ::-1]
    v = v[:, 1:k + 1]
    return w[1:k + 1], v * np.sqrt(len(p))


def rnd(a, nd=4):
    return np.round(np.asarray(a, float), nd).tolist()


# ---------------------------------------------------------------------------------------------------- strip
def by_arclength(xy: np.ndarray, s: np.ndarray):
    """Points and unit normals at arc-length fractions s (0..1) along the polyline xy (m, 2)."""
    seg = np.hypot(*np.diff(xy, axis=0).T)
    cum = np.r_[0, np.cumsum(seg)]
    t = s * cum[-1]
    pts = np.stack([np.interp(t, cum, xy[:, 0]), np.interp(t, cum, xy[:, 1])], 1)
    d = np.gradient(xy, axis=0)
    d /= np.hypot(d[:, 0], d[:, 1])[:, None]
    tan = np.stack([np.interp(t, cum, d[:, 0]), np.interp(t, cum, d[:, 1])], 1)
    tan /= np.hypot(tan[:, 0], tan[:, 1])[:, None]
    return pts, np.stack([-tan[:, 1], tan[:, 0]], 1), cum[-1]


def strip(seed: int = 3, n: int = 360, width: float = 0.2):
    """One strip (length ~6.4, width 0.2) drawn two ways with the same length and width: rolled, and as an S."""
    rng = np.random.default_rng(seed)
    cols = n // 4                                            # jittered grid: an even cover, no holes, no clumps
    u = (np.repeat(np.arange(cols), 4) + rng.uniform(.15, .85, n)) / cols
    v = (np.tile(np.arange(4), cols) + rng.uniform(.2, .8, n)) / 4 - .5
    order = np.argsort(u)
    u, v = u[order], v[order]

    th = np.linspace(0, 3 * np.pi, 4000)                     # roll: 1.5 turns, radius 0.35 -> 1.0
    r = 0.35 + 0.65 * th / th[-1]
    roll = np.stack([r * np.cos(th + 1.1 * np.pi), r * np.sin(th + 1.1 * np.pi)], 1)
    pa, na, length = by_arclength(roll, u)
    a = pa + width * v[:, None] * na
    rad = length / (2 * np.pi)                               # S: two half circles of the same total length
    ph = np.linspace(0, np.pi, 2000)
    s1 = np.stack([-rad - rad * np.cos(ph), rad * np.sin(ph)], 1)
    s2 = np.stack([rad - rad * np.cos(ph), -rad * np.sin(ph)], 1)
    pb, nb_, _ = by_arclength(np.concatenate([s1, s2[1:]]), u)
    b = pb + width * v[:, None] * nb_

    def unit(x):                                             # centre, fit the longer side in [-1, 1]; also the divisor
        x = x - (x.max(0) + x.min(0)) / 2
        return x / np.abs(x).max(), float(np.abs(x).max())

    na_, nb = knn_lists(a), knn_lists(b)
    shared = [len(set(na_[i]) & set(nb[i])) for i in range(n)]
    p = walk(a)
    lam, vec = top_modes(p, 2)
    for k in range(2):                                       # sign: positive at the outer end of the roll
        if vec[-20:, k].mean() < 0:
            vec[:, k] *= -1
    nz = [[int(j) for j in np.nonzero(p[i] > 1e-4)[0]] for i in range(n)]
    (ua, fa), (ub, fb) = unit(a), unit(b)
    return dict(n=n, k=K_NN, u=rnd(u), a=rnd(ua), b=rnd(ub), unitA=round(fa, 4), unitB=round(fb, 4), width=width,
                nnA=na_.tolist(), nnB=nb.tolist(),
                shared=shared, sharedMean=round(float(np.mean(shared)), 2),
                Pidx=nz, Pval=[rnd(p[i, nz[i]], 5) for i in range(n)], lam=rnd(lam, 5), modes=rnd(vec.T, 3))


# ---------------------------------------------------------------------------------------------------- toy network
def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def net_positions(seed: int = 5, n_layers: int = 10, n_per: int = 60):
    """(L, N, 2) positions and (N,) group labels 0..3 (pairs {0,1} and {2,3}).

    Every point keeps its own offset z through the layers (shrinking); its pair is pushed apart along x from early
    on, its group along y later. The groups are faintly present at the first layer and stay linked at the last.
    """
    rng = np.random.default_rng(seed)
    n = 4 * n_per
    g = np.repeat(np.arange(4), n_per)
    pair, sub = np.where(g < 2, -1.0, 1.0), np.where(g % 2 == 0, -1.0, 1.0)
    z = rng.standard_normal((n, 2))
    xs = []
    for s in np.linspace(0, 1, n_layers):
        x = (1 - 0.55 * smooth(s, .1, .95)) * z
        x[:, 0] += (0.3 + 1.2 * smooth(s, .05, .6)) * pair
        x[:, 1] += (0.2 + 0.9 * smooth(s, .4, .98)) * sub
        xs.append(x + 0.03 * rng.standard_normal((n, 2)))
    return np.stack(xs), g


def orient(y: np.ndarray, x_last: np.ndarray) -> np.ndarray:
    """Flip each mode's sign (it is arbitrary) so the last layer is drawn the same way round as the layer picture."""
    y = y.copy()
    for k in range(2):
        if (y[-1, :, k] * x_last[:, k]).sum() < 0:
            y[:, :, k] *= -1
    return y


def net():
    x, g = net_positions()
    L, n, _ = x.shape
    ps = np.stack([walk(xl) for xl in x])
    own = np.stack([top_modes(p, 2)[1] for p in ps])                      # (L, N, 2): each layer's own map, signs as solved
    joint, tstar, share = [], None, []
    for f in FACTORS:
        jm = dm.joint_modes(ps, k=4, coupling=f, scale="own")
        tstar = jm["tstar"]
        v = jm["vecs"][:, :, :2]
        share.append(rnd((v ** 2).sum(1).T, 3))                           # (2, L): how much of each mode sits on each layer
        joint.append(rnd(orient(v * np.sqrt(L * n), x[-1]), 3))          # unit rms over all (point, layer) pairs
    return dict(n=n, L=L, groups=g.tolist(), x=rnd(x / np.abs(x).max(), 3), own=rnd(own, 3),
                factors=FACTORS, tstar=round(float(tstar), 4), joint=joint, share=share)


NET2_LAYERS = [0, 3, 6, 9]                   # network 2 sees the flow at these depths of network 1 (4 layers, not 10)
NET2_BEND = 1.4                              # strength of each layer's angle-preserving bend, w = exp(b * e^{i theta} z)


def unit_rms(y: np.ndarray) -> np.ndarray:
    y = y - y.mean(-2, keepdims=True)
    return y / np.sqrt((y ** 2).sum(-1).mean())


def best_rotation(target: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Orthogonal R (2 x 2) minimising |y R - target| (Schoenemann 1966)."""
    u, _, vt = np.linalg.svd(y.T @ target)
    return u @ vt


def pca2(y: np.ndarray) -> np.ndarray:
    y = y - y.mean(0)
    return y @ np.linalg.svd(y, full_matrices=False)[2].T


def net2(net1: dict):
    """A second toy network: the same 240 inputs and the same flow, but only 4 layers (at depths 1, 4, 7, 10 of
    network 1), and each layer drawn in its own coordinates: a random turn, then the angle-preserving bend
    z -> exp(b z) of the plane (as complex numbers). The bend keeps small neighbourhoods' shapes and changes
    distances between far-apart points a lot, so nearest neighbours mostly agree with network 1 and global geometry
    does not. Its coupled embedding is computed exactly as network 1's (same graph rule, same coupling rule).

    Shipped for the overlay: at the 4 shared depths, both networks' PCA pictures (each layer centred, unit rms;
    network 2's turned by the best rotation onto network 1's, separately at every layer, which favours PCA) and
    both networks' coupled embeddings (default coupling; each layer unit rms; network 2's turned by ONE best
    rotation for all its layers)."""
    x, g = net_positions()
    rng = np.random.default_rng(11)
    x2 = []
    for l in NET2_LAYERS:
        xl = x[l] / np.abs(x[l]).max()
        z = (xl[:, 0] + 1j * xl[:, 1]) * np.exp(1j * rng.uniform(0, 2 * np.pi))
        w = np.exp(NET2_BEND * z)
        x2.append(np.stack([w.real, w.imag], 1))
    x2 = np.stack(x2)
    n = x2.shape[1]
    shared = []
    for a, b in zip(x[NET2_LAYERS], x2):
        na, nb = knn_lists(a), knn_lists(b)
        shared.append(round(float(np.mean([len(set(na[i]) & set(nb[i])) for i in range(n)])), 2))
    j1 = np.stack([unit_rms(np.asarray(v)[:, :2]) for v in np.asarray(net1["joint"][1])[NET2_LAYERS]])
    jm = dm.joint_modes(np.stack([walk(xl) for xl in x2]), k=4, coupling=1.0, scale="own")
    j2 = np.stack([unit_rms(v) for v in jm["vecs"][:, :, :2]])
    j2 = j2 @ best_rotation(j1.reshape(-1, 2), j2.reshape(-1, 2))
    p1 = np.stack([unit_rms(pca2(x[l])) for l in NET2_LAYERS])
    p2 = np.stack([unit_rms(pca2(b)) for b in x2])
    p2 = np.stack([p2[k] @ best_rotation(p1[k], p2[k]) for k in range(len(p1))])
    gap = lambda a, b: rnd(np.sqrt(((a - b) ** 2).sum(-1).mean(-1)), 3)
    return dict(L=len(NET2_LAYERS), at=NET2_LAYERS, bend=NET2_BEND, x=rnd(x2 / np.abs(x2).max((1, 2), keepdims=True), 3),
                shared=shared, tstar=round(float(jm["tstar"]), 4),
                pca1=rnd(p1, 3), pca2=rnd(p2, 3), slate1=rnd(j1, 3), slate2=rnd(j2, 3),
                gapPca=gap(p1, p2), gapSlate=gap(j1, j2))


def main():
    out = dict(strip=strip(), net=net())
    out["net2"] = net2(out["net"])
    dst = ROOT / "site" / "assets" / "primer" / "toys.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{dst}  {dst.stat().st_size / 1e3:.0f} kB   strip: {out['strip']['sharedMean']} of {K_NN} neighbours shared on average"
          f"   net t* {out['net']['tstar']}   net2: shared {out['net2']['shared']} of {K_NN}, gap PCA"
          f" {out['net2']['gapPca']} vs SLaTE {out['net2']['gapSlate']}")


if __name__ == "__main__":
    main()
