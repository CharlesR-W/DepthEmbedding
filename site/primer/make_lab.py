"""Precomputed data for the Primer's interactive notes that cannot be computed in the browser.

    uv run --with numpy --with scipy --with torch --with threadpoolctl python site/primer/make_lab.py   # site/assets/primer/lab.json

kernel  One toy point cloud in the plane (a dense group and a sparse group) and six affinity kernels on it, all with
        zero diagonal, each stored as the random walk it defines (rows sum to one) with two per-point summaries:
          mass  N times the walk's stationary probability of the point (1 = every point counts equally);
          neff  exp(entropy of the point's row): its effective number of neighbours.
        gauss     exp(-d^2/eps), one width (eps = squared median distance to the K-th neighbour)
        self      exp(-d^2/(s_i s_j)), s_i = distance to the 7th neighbour (Zelnik-Manor & Perona 2004)
        knn       union K-nearest-neighbour graph, edge weight 1
        gauss_ds  gauss after symmetric Sinkhorn scaling (invert/dm.py: sinkhorn_sym)
        knn_ds    the site's rule: union K-NN with a 1e-6 floor, then Sinkhorn (invert/dm.py: knn_kernel)
        sne       SNEkhorn, symmetric entropic affinity at perplexity K (rob/sne_retry.py: solve_site, direct dual)
cross   The ten-layer toy network of toys.json: the lowest image-varying eigenvalue of the supra-Laplacian against the
        coupling t, and the lowest depth-only eigenvalue 4 t sin^2(pi/2L). They meet at t* (invert/dm.py: joint_modes).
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
sys.path.insert(0, str(HERE))
import dm  # noqa: E402
import make_toys as mt  # noqa: E402

K = 10                     # neighbours / perplexity in the kernel toy
K_SELF = 7                 # the self-tuning kernel's neighbour, as in the paper


def kernel_points(seed: int = 3):
    rng = np.random.default_rng(seed)
    dense = 0.11 * rng.standard_normal((56, 2)) + [-0.62, 0.0]
    sparse = 0.34 * rng.standard_normal((40, 2)) + [0.45, 0.0]
    x = np.concatenate([dense, sparse])
    return x, np.repeat([0, 1], [len(dense), len(sparse)])


def summarise(Kmat: np.ndarray):
    """Walk rows, stationary mass (times N) and effective neighbours of a symmetric kernel with zero diagonal."""
    assert np.allclose(Kmat, Kmat.T, atol=1e-9) and np.allclose(np.diag(Kmat), 0)
    deg = Kmat.sum(1)
    W = Kmat / deg[:, None]
    H = -(W * np.log(np.where(W > 0, W, 1.0))).sum(1)
    return W, deg / deg.mean(), np.exp(H)


def kernel():
    x, grp = kernel_points()
    n = len(x)
    d2 = ((x[:, None] - x[None]) ** 2).sum(-1)
    d = np.sqrt(d2)
    dn = np.sort(d + np.diag(np.full(n, np.inf)), 1)          # sorted distances to the other points
    order = np.argsort(dn[:, K - 1])                          # dense to sparse: by distance to the K-th neighbour
    off = 1 - np.eye(n)

    eps = float(np.median(dn[:, K - 1]) ** 2)
    gauss = np.exp(-d2 / eps) * off
    s = dn[:, K_SELF - 1]
    selft = np.exp(-d2 / (s[:, None] * s[None, :])) * off
    nn = np.argsort(d + np.diag(np.full(n, np.inf)), 1)[:, :K]
    mask = np.zeros((n, n), bool); mask[np.arange(n)[:, None], nn] = True; mask |= mask.T
    knn = mask.astype(float) * off
    v, err = dm.sinkhorn_sym(gauss)
    assert err < 1e-9
    gauss_ds = v[:, None] * gauss * v[None, :]
    knn_ds = dm.knn_kernel(1 - d, k=K)["P"]                    # ranks by 1 - C, so C = 1 - d ranks by distance

    from rob.sne_retry import solve_site
    sne, _, diag = solve_site(1 - d2, K, method="ea-dual64")   # its cost is a positive multiple of 1 - C = d^2
    sne = (sne + sne.T) / 2 * off
    Hrow = -(sne * np.log(np.where(sne > 0, sne, 1.0))).sum(1)
    assert np.abs(sne.sum(1) - 1).max() < 1e-3, np.abs(sne.sum(1) - 1).max()
    # the entropy constraint is an inequality (perplexity >= K): rows where it is slack sit above K
    assert np.exp(Hrow).min() > K * (1 - 1e-3), (np.exp(Hrow).min(), np.exp(Hrow).max())

    kinds = dict(gauss=gauss, self=selft, knn=knn, gauss_ds=gauss_ds, knn_ds=knn_ds, sne=sne)
    out = {}
    for name, Km in kinds.items():
        W, mass, neff = summarise((Km + Km.T) / 2)
        rows = [[[int(j), round(float(W[i, j]), 4)] for j in np.argsort(-W[i]) if W[i, j] >= 2e-3] for i in range(n)]
        out[name] = dict(rows=rows, mass=mt.rnd(mass, 3), neff=mt.rnd(neff, 2))
        print(f"  {name:9s} mass {mass.min():.2f}..{mass.max():.2f}   neff {neff.min():.1f}..{neff.max():.1f}")
    sc = np.abs(x).max()
    return dict(n=n, k=K, kself=K_SELF, x=mt.rnd(x / sc, 3), group=grp.tolist(), order=order.tolist(), kernels=out)


def cross():
    x, _ = mt.net_positions()
    L = len(x)
    ps = np.stack([mt.walk(xl) for xl in x])
    f = np.geomspace(1 / 64, 64, 37)
    lam, tstar = [], None
    for fi in f:
        jm = dm.joint_modes(ps, k=2, coupling=float(fi), scale="own")
        tstar = float(jm["tstar"]); lam.append(float(jm["vals"][0]))
    depth = 4 * f * tstar * np.sin(np.pi / (2 * L)) ** 2
    i1 = int(np.argmin(np.abs(f - 1)))
    assert abs(lam[i1] - depth[i1]) < 1e-6 * depth[i1] + 1e-9, (lam[i1], depth[i1])     # the definition of t*
    print(f"  cross: t* {tstar:.4f}, eigenvalue at t* {lam[i1]:.5f} = depth-only {depth[i1]:.5f}")
    return dict(L=L, tstar=round(tstar, 5), f=mt.rnd(f, 5), lam=mt.rnd(lam, 6), depth=mt.rnd(depth, 6), factors=mt.FACTORS)


def main():
    out = dict(kernel=kernel(), cross=cross())
    dst = ROOT / "site" / "assets" / "primer" / "lab.json"
    dst.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{dst}  {dst.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
