"""Budgeted, path-preconditioned shift-invert for the long correspondence shuffle."""

from time import monotonic

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
from threadpoolctl import threadpool_limits

from opt import sparse_core as sc
from rob.operators import _site_ends


def solve(walks, k, coupling, *, seconds=1050):
    """Recalibrate t*, then solve the exact lazy graph's spatial modes.

    Newton starts at a Rayleigh upper bound on t* and uses the derivative
    d lambda_min/dt = ||D f||² of the current eigenpair. The bracket guards
    crossings; every iterate refits the current eigenpair. No unshuffled t*
    or eigenvectors are used. Exceeding a numerical or time budget raises.
    """
    with threadpool_limits(limits=1):
        return _solve(walks, k, coupling, seconds)


def _solve(walks, k, coupling, seconds):
    start = monotonic()

    def check_time():
        if monotonic() - start > seconds:
            raise TimeoutError("long-chain solver wall-clock budget expired")

    if not all(isinstance(w, sc.Walk) for w in walks) or coupling <= 0:
        raise ValueError("long-chain fallback expects positive coupling and sparse exact walks")
    c, gaps, _ = _site_ends(walks)
    joint = sc.Joint(walks, c)
    l, n = joint.shape
    tau = 4 * np.sin(np.pi / (2 * l)) ** 2
    floor = float(np.min(gaps / c))
    if floor <= 0:
        raise ValueError("site gaps must be positive")

    # Testing the average Hamiltonian on one normalized, depth-constant
    # vector gives an upper bound. Refine that trial in image space first.
    def average(x):
        check_time()
        xc = x - x.mean()
        return joint.apply(np.broadcast_to(xc, (l, n)), 0.0).mean(0) + 2 * joint.upper * x.mean()

    op = LinearOperator((n, n), average, dtype=float)
    rng = np.random.default_rng(337)
    _, q = eigsh(op, k=1, which="SA", tol=1e-6, maxiter=400, ncv=min(n, 40), v0=rng.normal(size=n))
    upper = float(q[:, 0] @ average(q[:, 0])) * (1 + 1e-9) / tau
    lower = floor / tau * (1 - 1e-9)
    if upper < lower:
        raise ArithmeticError("invalid calibration bounds")
    checks = []
    counts = {"inverse_applications": 0, "pcg_steps": 0}

    def lowest(t, rank, warm=None):
        """Use the original rank-one floor term in every slow-space product."""
        eps = 1e-3 * min(1.0, t, joint.min_inv_scale)
        precondition = joint.path_preconditioner(t, eps)

        def apply(x):
            check_time()
            return joint.apply(x, t, eps)

        def mv(x):
            rhs = sc.centre(x.reshape(l, n))
            sol, steps = sc.pcg(apply, rhs, precondition, tol=3e-11, maxiter=450)
            counts["inverse_applications"] += 1
            counts["pcg_steps"] += steps
            return sc.centre(sol).ravel()

        v0 = sc.centre(rng.normal(size=(l, n))).ravel()
        v0 /= np.linalg.norm(v0)
        if warm is not None:
            v0 = 0.02 * v0 + warm.ravel()
        inv = LinearOperator((l * n, l * n), mv, dtype=float)
        _, vec = eigsh(
            inv, k=rank, which="LA", tol=1e-9, v0=v0, ncv=min(l * n, max(48, 2 * rank + 24)), maxiter=450
        )
        vals, u = sc.ritz(vec, (l, n), t, joint.apply)
        r = joint.apply(u, t) - u * vals
        residual = np.linalg.norm(r.reshape(l * n, rank), axis=0)
        if not np.all(np.isfinite(residual)) or max(residual) > 2e-6:
            raise RuntimeError(f"long-chain eigenpair residual {residual.max():g}")
        return vals, u, residual

    tstar = upper
    warm = None
    for step in range(16):
        vals, u, res = lowest(tstar, 1, warm)
        warm = u[:, :, 0]
        mismatch = float(tau * tstar - vals[0])
        checks.append(dict(t=tstar, lambda0=float(vals[0]), difference=mismatch, residual=float(res[0])))
        print("balance", step, checks[-1], counts, flush=True)
        if abs(mismatch) < 1e-8 * max(1.0, vals[0]):
            break
        if mismatch > 0:
            upper = tstar
        else:
            lower = tstar
        slope = tau - np.square(np.diff(warm, axis=0)).sum()
        candidate = tstar - mismatch / slope if slope > 0 else np.nan
        tstar = float(candidate if lower < candidate < upper else (lower + upper) / 2)
    else:
        raise RuntimeError("balance crossing failed to converge within 16 evaluations")
    vals, vecs, res = lowest(tstar * coupling, k, warm)
    if coupling == 1.0 and abs(vals[0] - tau * tstar) > 3e-7 * max(1.0, vals[0]):
        raise RuntimeError("independent block solve failed the balance check")
    return dict(
        vals=vals,
        vecs=vecs,
        c=c,
        t=tstar * coupling,
        tstar=tstar,
        residual=res,
        calls=counts["inverse_applications"],
        solver_checks=checks,
        pcg_steps=counts["pcg_steps"],
    )
