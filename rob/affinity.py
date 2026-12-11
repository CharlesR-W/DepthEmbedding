"""Non-lazy affinities on a training cosine Gram and frozen out-of-sample rows."""

from __future__ import annotations

import os

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import logsumexp, xlogy

from opt import sparse_core as sc
from rob.linear import shifted_cosine
from xp import dm


class AffinityFailure(ValueError):
    """An affinity or its extension failed the prespecified numerical checks."""


def _dense_weights(cosine, name):
    if name == "linear":
        return shifted_cosine(cosine)
    if name == "angular":
        return 1 - np.arccos(np.clip(cosine, -1, 1)) / np.pi
    return np.exp(float(name[3:]) * (cosine - 1))


def _sne(cosine, perplexity, device):
    import torch
    from torchdr import SymmetricEntropicAffinity

    class GramSEA(SymmetricEntropicAffinity):
        def _distance_matrix(self, X):
            return X

    n = len(cosine)
    # A positive scale and a constant offset leave the constrained minimizer
    # unchanged. Initialize TorchDR's unit duals with mean row mass one.
    scale = 1 / max(float(np.std(cosine)), 1e-8)
    D = scale * (1 - cosine)
    np.fill_diagonal(D, 1e8)
    offset = float(1 + logsumexp(-D) - np.log(n))
    D += offset
    C = torch.as_tensor(D, dtype=torch.float64, device=device)
    solver = os.environ.get("ROB_SEA_SOLVER", "Adam")
    learning_rates = {"Adam": 0.05, "LBFGS": 1.0}
    if solver not in learning_rates:
        raise ValueError(f"Unsupported ROB_SEA_SOLVER={solver!r}, expected Adam or LBFGS")
    model = GramSEA(
        perplexity=perplexity,
        optimizer=solver,
        lr=learning_rates[solver],
        tol=1e-7,
        max_iter=1500,
        device=device,
    )
    P = model(C).detach().cpu().numpy() * n
    # TorchDR 0.5 only writes n_iter_ on the first-order branch. On LBFGS
    # the initialized zero survives regardless of how many steps were taken.
    iterations = int(model.n_iter_) + 1 if solver == "Adam" else None
    return {
        "P": P,
        "eps": model.eps_.detach().cpu().numpy() ** 2,
        "mu": model.mu_.detach().cpu().numpy(),
        "scale": scale,
        "offset": offset,
        "target": perplexity,
        "iterations": iterations,
        "solver": solver,
        "learning_rate": learning_rates[solver],
        "max_iter": model.max_iter,
    }


def _sne_boundary(h, epsj, target):
    """Safeguarded scalar fallback for nearly inactive entropy constraints.

    At fixed bandwidth e the row mass increases strictly with its intercept.
    After imposing unit mass, entropy is nondecreasing in e. A row with slack
    entropy takes the limiting zero bandwidth. Center h before solving for the
    intercept to retain precision when one training bandwidth is nearly zero.
    """
    h = h - h.max()
    logn = np.log(len(h))

    def mass_row(e):
        den = np.maximum(e + epsj, 1e-14)
        lo = float(np.min(-h - den * logn))

        def mass(m):
            return logsumexp((h + m) / den)

        intercept = brentq(mass, lo - 1e-12, 0.0, xtol=1e-28, rtol=1e-14)
        logp = (h + intercept) / den
        return np.exp(logp - logsumexp(logp))

    def entropy(p):
        return -xlogy(p, p).sum()

    p = mass_row(0.0)
    if entropy(p) >= target:
        return p
    hi = max(1.0, float(np.median(epsj)))
    while entropy(mass_row(hi)) < target and hi < 1e12:
        hi *= 2
    e = brentq(lambda x: entropy(mass_row(x)) - target, 0.0, hi, xtol=1e-14)
    return mass_row(e)


def _sne_rows(cosine, kernel):
    """Optimize only two dual variables per new image, freezing all training duals.

    The convex objective is the sum of (e+e_j)*exp(q_j) minus the mass and
    entropy targets times their duals, q_j=(m+m_j-2*C_j)/(e+e_j), e>=0.
    Its two gradients are mass-1 and extended entropy minus the target.
    """
    mu, eps = kernel["mu"], kernel["eps"]
    target = np.log(kernel["target"])
    dist = kernel["scale"] * (1 - cosine) + kernel["offset"]
    out = np.empty_like(dist)
    for i, row in enumerate(dist):
        mask = np.isfinite(row)
        h = mu[mask] - 2 * row[mask]
        epsj = eps[mask]

        def objective(x):
            den = np.maximum(epsj + x[1], 1e-15)
            logp = (h + x[0]) / den
            # Smooth continuation of exp above 60 for trial line-search steps.
            clip = np.minimum(logp, 60.0)
            dp = np.exp(clip)
            p = dp * (1 + np.maximum(logp - clip, 0))
            value = np.dot(den, p) - x[0] - x[1] * (target + 1)
            gradient = [dp.sum() - 1, (p - dp * logp).sum() - (target + 1)]
            return value, np.asarray(gradient)

        sol = minimize(
            objective,
            [np.median(mu), np.median(eps)],
            jac=True,
            method="L-BFGS-B",
            bounds=[(None, None), (1e-14, None)],
            options={"ftol": 2e-15, "gtol": 1e-9, "maxiter": 150, "maxls": 45},
        )
        logp = (h + sol.x[0]) / np.maximum(epsj + sol.x[1], 1e-15)
        mass_error = abs(np.expm1(logsumexp(logp)))
        p = np.exp(logp - logsumexp(logp))
        entropy = -xlogy(p, p).sum()
        if mass_error > 2e-5 or entropy < target - 2e-4 or (sol.x[1] > 1e-7 and abs(entropy - target) > 2e-4):
            p = _sne_boundary(h, epsj, target)
            if not np.all(np.isfinite(p)) or -xlogy(p, p).sum() < target - 2e-4:
                raise AffinityFailure("SEA frozen-dual row failed the constrained entropy check")
        out[i] = 0
        out[i, mask] = p
    return out


def new_rows(cosine, kernel):
    name = kernel["name"]
    cosine = np.asarray(cosine, dtype=np.float64)
    if name.startswith(("knn", "ea")):
        return dm.rows(cosine, kernel)
    if name.startswith("sne"):
        if kernel.get("retry"):
            from rob.sne_retry import oos_rows
            return oos_rows(cosine, {key: value for key, value in kernel.items() if key != "polish"})
        return _sne_rows(cosine, kernel)
    w = _dense_weights(cosine, name) * kernel["v"]
    w[~np.isfinite(cosine)] = 0
    return w / w.sum(axis=1, keepdims=True)


def build(cosine, name, neighbors=None, device="cpu", *, cross=None, sne_method=None):
    """Return a lazy walk, OOS state and JSON-safe diagnostic scalars."""
    if sne_method is not None:
        if not name.startswith("sne"):
            raise ValueError("sne_method requires a SNEkhorn affinity")
        from rob.sne_retry import solve_site
        P, kernel, diagnostics = solve_site(cosine, int(name[3:]), method=sne_method, device=device, cross=cross)
        return (P + np.eye(len(P))) / 2, kernel, diagnostics
    C = np.asarray(cosine, dtype=np.float64)
    n = len(C)
    if C.shape != (n, n) or not np.all(np.isfinite(C)):
        raise ValueError("a finite square training Gram is required")
    if not np.allclose(C, C.T, atol=1e-6):
        raise ValueError("cosine Gram is asymmetric")
    if name.startswith("knn"):
        k = int(name[3:])
        if not 0 < k < n:
            raise ValueError("neighbor count must be smaller than training set")
        nn = sc.knn(C, k) if neighbors is None else np.asarray(neighbors)
        if (
            nn.shape != (n, k)
            or nn.dtype.kind not in "iu"
            or nn.min() < 0
            or nn.max() >= n
            or np.any(nn == np.arange(n)[:, None])
            or (k > 1 and np.any(np.diff(np.sort(nn, axis=1), axis=1) == 0))
        ):
            raise ValueError("archived neighbor rows must have k distinct non-self indices")
        A = sc.adjacency(nn)
        v, iterations, _ = sc.balance_weights(A)
        walk = sc.make_walk(A, v)
        ker = dict(
            v=v, floor=sc.FLOOR, k=k, rk=(1 - C[np.arange(n)[:, None], nn]).max(1), iterations=iterations
        )
        P = 2 * walk.dense() - np.eye(n)
    elif name.startswith("sne"):
        target = int(name[3:])
        if not 1 < target < n - 1:
            raise ValueError("infeasible symmetric entropy target")
        ker = _sne(C, target, device)
        P = ker.pop("P")
    elif name == "ea100":
        if n <= 101:
            raise ValueError("ea100 needs more than 101 training images")
        ker = dm.ea_kernel(C, 100)
        P = ker.pop("P")
    elif name in ("linear", "angular") or name.startswith("vmf"):
        W = _dense_weights(C, name)
        np.fill_diagonal(W, 0)
        v, _ = dm.sinkhorn_sym(W)
        P = v[:, None] * W * v
        ker = dict(v=v)
    else:
        raise ValueError(f"unknown affinity {name}")
    ker["name"] = name
    mass = P.sum(axis=1)
    mass_err = float(np.max(np.abs(mass - 1)))
    sym_err = float(np.max(np.abs(P - P.T)))
    if np.min(P) < -1e-12 or not np.all(np.isfinite(P)) or min(mass) <= 0:
        raise AffinityFailure(f"{name} has invalid entries or row masses")
    p = np.maximum(P, 0) / mass[:, None]
    entropy = -xlogy(p, p).sum(1)
    d = dict(
        row_sum_error=mass_err,
        symmetry_error=sym_err,
        entropy_min=float(min(entropy)),
        entropy_median=float(np.median(entropy)),
        entropy_max=float(max(entropy)),
        iterations=ker.get("iterations"),
    )
    if name.startswith("sne"):
        target = float(np.log(ker["target"]))
        d.update(
            entropy_target=target,
            entropy_shortfall=max(0.0, target - d["entropy_min"]),
            solver=ker["solver"],
            learning_rate=ker["learning_rate"],
            max_iter=ker["max_iter"],
        )
        if d["entropy_shortfall"] > 0.005:
            raise AffinityFailure(f"{name} failed entropy check: {d}")
    if mass_err > 2e-5 or sym_err > 1e-10:
        raise AffinityFailure(f"{name} failed mass/symmetry check: {d}")
    if name.startswith("sne"):
        # The slice-constant sector must be invariant to eigensolver precision.
        # Polish only tiny mass residuals, and include the scaling in OOS rows.
        scale, _ = dm.sinkhorn_sym(P)
        P = (scale[:, None] * P) * scale
        ker["polish"] = scale
        d["max_polish"] = float(np.max(np.abs(scale - 1)))
    ii = np.unique(np.linspace(0, n - 1, min(n, 16), dtype=int))
    replay = C[ii].copy()
    replay[np.arange(len(ii)), ii] = -np.inf
    recovered = rows(replay, ker)
    d["replay_l1_max"] = float(np.abs(recovered - P[ii]).sum(1).max())
    if name.startswith("sne") and d["replay_l1_max"] > 2e-3:
        raise AffinityFailure(f"{name} failed training-row replay: {d}")
    if not name.startswith("knn"):
        walk = (P + np.eye(n)) * 0.5
    if cross is not None:
        _, checks = checked_rows(cross, ker)
        d.update(checks)
    return walk, ker, d


def rows(cosine, kernel):
    p = new_rows(cosine, kernel)
    if "polish" in kernel:
        p *= kernel["polish"]
        p /= p.sum(1, keepdims=True)
    return p


def checked_rows(cosine, kernel):
    p = rows(cosine, kernel)
    norm_err = float(np.max(np.abs(p.sum(1) - 1)))
    if not np.all(np.isfinite(p)) or np.min(p) < 0 or norm_err > 1e-7:
        raise AffinityFailure("invalid held-out affinity rows")
    ent = -xlogy(p, p).sum(1)
    return p, dict(
        oos_mass_error=norm_err,
        oos_entropy_min=float(min(ent)),
        oos_entropy_median=float(np.median(ent)),
        oos_entropy_max=float(max(ent)),
    )
