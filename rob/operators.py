"""Stage-one SLaTE fits from train-only Grams and optional held-out cross cosines."""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

import spacetime as st
from opt import sparse_core as sc
from rob import affinity as af
from xp import dm


def _site_ends(walks):
    """Only the first SCALE_R nonconstant eigenvalues enter the site scale."""
    leading, gaps, scales = [], [], []
    for w in walks:
        n = w.base.shape[0] if isinstance(w, sc.Walk) else len(w)
        v0 = np.random.default_rng(1).normal(size=n)
        op = LinearOperator((n, n), matvec=lambda x: w @ x, dtype=np.float64)
        vals, vecs = eigsh(op, k=st.SCALE_R + 1, which="LA", v0=v0, tol=1e-10)
        leading.append(vecs[:, -2])
        gaps.append(1 - vals[-2])
        scales.append(float(np.mean(1 - vals[:-1])))
    return np.array(scales), np.array(gaps), np.array(leading)


def _solve(walks, k, coupling):
    L = len(walks)
    sparse = isinstance(walks[0], sc.Walk)
    c, gaps, leading = _site_ends(walks)
    if min(c) <= 0 or min(gaps) <= 0:
        raise ValueError("disconnected walk")
    if sparse:
        joint = sc.Joint(walks, c)
        tstar, _ = sc.balance_root(joint, gaps / c, leading)
        t = tstar * coupling
        ncv = max(k + 12, min(4 * k, max(48, int(1.5 * k))))
        if k >= 96:
            vals, vecs, calls = sc.power_modes(joint, t, k, ncv=ncv, degree=16)
        else:
            vals, vecs, calls = sc.normal_modes(joint, t, k, ncv=max(40, ncv))
        r = joint.apply(vecs, t) - vecs * vals
    else:
        ms = np.stack(walks)
        # Full site eigensystems are reused by the project's exact generalized
        # eigenvalue calibration. Dense block Cholesky factors the path solve.
        lam, bases = st.site_eigs(ms)
        tstar = st.balance_direct(ms, c, eigs=(lam, bases), tol=1e-9)
        del bases, lam
        t = tstar * coupling
        solver = sc.CholeskyBlocks(ms, c, t, retain_inverse=True)
        vals, vecs, calls = sc.modes(
            (L, len(ms[0])),
            t,
            k,
            solver.solve,
            lambda x, t0: st.apply_L(ms, c, t0, x),
            ncv=max(40, k + 12, int(1.5 * k)),
            tol=1e-10,
        )
        r = st.apply_L(ms, c, t, vecs) - vecs * vals
    return dict(
        vals=vals,
        vecs=vecs,
        c=c,
        t=t,
        tstar=tstar,
        residual=np.linalg.norm(r.reshape(-1, k), axis=0),
        calls=calls,
    )


def fit(
    grams,
    affinity="knn15",
    k=42,
    *,
    cross=None,
    neighbors=None,
    coupling=1.0,
    shuffle=None,
    seed=0,
    device="cpu",
    heat_action=None,
    solve_method="default",
):
    """Fit spatial modes on a chain; row axes of returned arrays use input order.

    grams[l] is the train-by-train cosine, cross[l] the new-by-train cosine.
    neighbors is optional exact k-NN data, e.g. before Gram quantization.
    For a split refit compute train centering from unnormalized features first.
    shuffle alters the order or identity links during fitting and records both
    solver orderings. Device selects the TorchDR optimization device.
    """
    L, n = len(grams), len(grams[0])
    if L < 2 or n <= st.SCALE_R + 1 or not 0 < k < L * (n - 1):
        raise ValueError("need at least two sites and enough images for the requested rank")
    if shuffle not in (None, "sites", "links") or not np.isfinite(coupling) or coupling < 0:
        raise ValueError("invalid finite coupling or shuffle")
    if cross is not None and (len(cross) != L or any(np.shape(x) != (len(cross[0]), n) for x in cross)):
        raise ValueError("cross must have shape [sites, new images, training images]")
    rng = np.random.default_rng(seed)
    order = rng.permutation(L) if shuffle == "sites" else np.arange(L)
    train_order = np.stack([rng.permutation(n) if shuffle == "links" and l else np.arange(n) for l in range(L)])
    if cross is not None:
        m = len(cross[0])
        new_order = np.stack(
            [rng.permutation(m) if shuffle == "links" and l else np.arange(m) for l in range(L)]
        )

    start = perf_counter()
    walks, diagnostics, cross_rows = [], [], []
    for l in range(L):
        gram = grams[l]
        if np.shape(gram) != (n, n):
            raise ValueError("shape mismatch in training Grams")
        walk, state, diag = af.build(gram, affinity, None if neighbors is None else neighbors[l], device)
        if cross is not None:
            rows, checks = af.checked_rows(cross[l], state)
            diag.update(checks)
            if shuffle == "links":
                rows = rows[np.ix_(new_order[l], train_order[l])]
            cross_rows.append(rows)
        if shuffle == "links":
            ix = train_order[l]
            if isinstance(walk, sc.Walk):
                walk = sc.Walk(walk.base[ix][:, ix].tocsr(), walk.u[ix])
            else:
                walk = walk[np.ix_(ix, ix)]
        walks.append(walk)
        diagnostics.append(diag)
    fit_start = perf_counter()
    if solve_method == "long-chain":
        from rob.long_chain import solve
    elif solve_method == "default":
        solve = _solve
    else:
        raise ValueError(f"unknown solve method {solve_method!r}")
    result = solve([walks[l] for l in order], k, coupling)
    ext_start = perf_counter()
    restore_sites = np.argsort(order)
    if cross is not None:
        ext, cond = dm.joint_forward(np.stack([cross_rows[l] for l in order]), result)
        ext = ext[restore_sites]
        if shuffle == "links":
            ext = np.stack([x[np.argsort(perm)] for x, perm in zip(ext, new_order)])
        result.update(extended=ext, condition=cond)
    modes = result["vecs"][restore_sites]
    if shuffle == "links":
        modes = np.stack([x[np.argsort(perm)] for x, perm in zip(modes, train_order)])
    result.update(
        vecs=modes,
        c=result["c"][restore_sites],
        diagnostics=diagnostics,
        site_order=order,
        train_order=train_order,
        seconds=dict(
            affinity=fit_start - start, solve=ext_start - fit_start, extend=perf_counter() - ext_start
        ),
    )
    if not np.all(np.isfinite(result["vals"])) or max(result["residual"]) > 1e-5:
        raise RuntimeError(f"joint eigensolve residual {max(result['residual']):g}")
    if heat_action is not None:
        if shuffle is not None:
            raise ValueError("heat callback expects an unshuffled network")
        result["heat_action"] = heat_action(walks, result["c"], result["t"])
    return result
