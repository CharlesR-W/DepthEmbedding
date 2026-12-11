"""Float64 attempts on the symmetric entropy-constrained graph, one Gram at a time."""

from __future__ import annotations

from time import monotonic
from unittest.mock import patch

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import logsumexp, xlogy

from xp import dm

METHODS = ("torchdr64", "authors64", "dual64", "ea-dual64")
BUDGETS = dict(torchdr64=2000, authors64=2000, dual64=600, **{"ea-dual64": 600})
AUTHORS_PIN = "48178d4c16f00df171792dd115c7d742b0f73a38"
FLOOR = 1e-7  # cost units after positive rescaling; checked by complementary slackness


class RetryFailure(ValueError):
    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


def _cost(C):
    scale = 1 / max(float(C.std()), 1e-8)
    D = scale * (1 - C)
    np.fill_diagonal(D, 1e8)
    offset = float(1 + logsumexp(-D) - np.log(len(C)))
    return D + offset, scale, offset


def _package(D, p, method, budget, device):
    import torch

    if method == "torchdr64":
        from torchdr import SymmetricEntropicAffinity

        class GramSEA(SymmetricEntropicAffinity):
            def _distance_matrix(self, X):
                return X

        model = GramSEA(perplexity=p, lr=0.03, max_iter=budget, tol=1e-7, device=device, _pre_processed=True)
        P = model(D).detach() * len(D)
        mu, eps = model.mu_, model.eps_.square()
        info = dict(
            iterations=int(model.n_iter_) + 1, learning_rate=0.03, normalization="unit total multiplied by N"
        )
    else:
        import snekhorn.affinities as authors
        from tqdm import tqdm

        # Upstream's dual accepts a cost matrix; torch.ones inside assumes default device.
        # Restore defaults and silence upstream's unconditional progress bar after this call.
        model = authors.SymmetricEntropicAffinity(
            perp=p, lr=0.03, square_parametrization=True, max_iter=budget, tol=1e-7, verbose=False
        )
        with torch.device(device), patch.object(authors, "tqdm", lambda *a, **kw: tqdm(*a, **kw, disable=True)):
            P = model._solve_dual(D).exp()
        mu, eps = model.mu_, model.eps_.square()
        stop = model.log_.get("n_iter")
        info = dict(
            iterations=budget if stop is None else int(stop) + 1,
            learning_rate=0.03,
            normalization="unit rows",
            upstream_commit=AUTHORS_PIN,
        )
    info["input_dtype"] = str(D.dtype)
    info["probability_dtype"] = str(P.dtype)
    info["potential_dtype"] = str(mu.dtype)
    info["bandwidth_dtype"] = str(eps.dtype)
    if any(a.dtype != torch.float64 for a in (P, mu, eps, D)):
        raise RetryFailure("Package cast a SEA array away from float64", info)
    return P.cpu().numpy(), mu.detach().cpu().numpy(), eps.detach().cpu().numpy(), info


def _ea_start(D, h):
    """Row-conditional EA widths and intercepts only initialize the symmetric dual."""
    import torch

    delta = D - D.min(1, keepdim=True).values
    lo = torch.zeros(len(D), device=D.device, dtype=D.dtype)
    hi = torch.ones_like(lo)

    def row_entropy(beta):
        q = -beta[:, None] * delta
        z = torch.logsumexp(q, 1)
        return z - (q * (q - z[:, None]).exp()).sum(1)

    for _ in range(40):
        more = row_entropy(hi) > h
        if not more.any():
            break
        hi = torch.where(more, hi * 2, hi)
    for _ in range(40):
        mid = (lo + hi) / 2
        more = row_entropy(mid) > h
        lo = torch.where(more, mid, lo)
        hi = torch.where(more, hi, mid)
    e = (2 / (lo + hi)).clamp_min(FLOOR)
    mu = D.min(1).values - e * torch.logsumexp(-delta / e[:, None], 1)
    return mu + h * e, e


def _evaluate(D, h, a, e, second=False):
    """Full dual F=1/2 sum_ij d_ij exp(q_ij) - sum_i a_i - sum_i e_i.

    d=e_i+e_j, q=(a_i+a_j-2C_ij)/d-h, a=mu+h*e, h=log(perplexity).
    The perspective of exp has a linear continuation on infeasible line-search
    trials above log weight 50; it agrees with exp throughout the feasible set.
    """
    import torch

    den = e[:, None] + e
    q = (a[:, None] + a - 2 * D) / den - h
    q.fill_diagonal_(-1e6)
    dp = q.clamp_max(50.0).exp()
    p = dp * (1 + (q - 50.0).clamp_min(0))
    mass = dp.sum(1)
    f = torch.dot(e, p.sum(1)) - a.sum() - e.sum()
    g = torch.stack((mass - 1, (p - dp * (q + h)).sum(1) - 1))
    if second:
        # At accepted near-optimal iterates there are no continued edges.
        if q.max() >= 50.0:
            raise ValueError("Newton started outside the exponential region")
        aa = dp / den
        ab = -aa * (q + h)
        bb = -ab * (q + h)
        return f, g, dp, (aa, ab, bb)
    return f, g, dp


def _polish_duals(D, h, a, e, max_steps=35):
    """Bound-constrained damped Newton with analytic edge Hessian products."""
    import torch

    steps = 0
    for _ in range(max_steps):
        f, g, _, (aa, ab, bb) = _evaluate(D, h, a, e, True)
        active = (e <= FLOOR * (1 + 1e-6)) & (g[1] >= 0)
        keep = torch.stack((torch.ones_like(e), (~active).to(e.dtype)))
        grad = keep * g
        if grad.abs().max().item() < 3e-8:
            break
        # Hold inactive-bandwidth rows at the boundary. The 2x2 local Hessian
        # blocks precondition variations in row density and entropy.
        d0, d1, d2 = aa.sum(1), ab.sum(1) * keep[1], bb.sum(1)
        ridge = 1e-8
        d0 = d0 * (1 + ridge) + ridge
        d2 = d2 * (1 + ridge) + ridge
        det = (d0 * d2 - d1.square()).clamp_min(1e-16)

        def pre(r):
            return keep * torch.stack(((d2 * r[0] - d1 * r[1]) / det, (d0 * r[1] - d1 * r[0]) / det))

        def hv(v):
            x, y = v
            return keep * torch.stack((d0 * x + d1 * y + aa @ x + ab @ y, d1 * x + d2 * y + ab @ x + bb @ y))

        step = torch.zeros_like(grad)
        r = -grad.clone()
        z = pre(r)
        v = z.clone()
        rz = (r * z).sum()
        tol = max(1e-10, 1e-4 * float(r.norm()))
        for _cg in range(150):
            av = hv(v)
            denom = (v * av).sum()
            if denom.item() <= 0:
                break
            alpha = rz / denom
            step += alpha * v
            r -= alpha * av
            if r.norm().item() < tol:
                break
            z = pre(r)
            new = (r * z).sum()
            v = z + (new / rz) * v
            rz = new
        accepted = False
        for direction in (step, -pre(grad)):
            rate = 1.0
            for _line in range(28):
                at = a + rate * direction[0]
                et = (e + rate * direction[1]).clamp_min(FLOOR)
                descent = (g[0] * (at - a) + g[1] * (et - e)).sum().item()
                if descent < 0:
                    trial = _evaluate(D, h, at, et)[0].item()
                    if trial <= f.item() + 1e-4 * descent + 3e-13:
                        a, e = at, et
                        accepted = True
                        steps += 1
                        break
                rate *= 0.5
            if accepted:
                break
        if not accepted:
            break
    return a, e, steps


def _direct(D, p, method, budget):
    import torch

    n = len(D)
    h = float(np.log(p))
    if method == "ea-dual64":
        a0, e0 = _ea_start(D, h)
    else:
        e0 = torch.ones(n, device=D.device, dtype=D.dtype)
        a0 = torch.ones_like(e0) + h
    scale = e0.sqrt().clamp_min(1e-3)

    def unpack(x):
        q = torch.as_tensor(x.reshape(2, n), dtype=D.dtype, device=D.device)
        return a0 + scale * q[0], (e0 + scale * q[1]).clamp_min(FLOOR)

    def objective(x):
        a, e = unpack(x)
        f, g, _ = _evaluate(D, h, a, e)
        return f.item(), (g * scale).cpu().numpy().ravel()

    lower = ((FLOOR - e0) / scale).cpu().numpy()
    sol = minimize(
        objective,
        np.zeros(2 * n),
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None)] * n + [(low, None) for low in lower],
        options=dict(maxiter=budget, maxls=50, maxcor=18, ftol=1e-15, gtol=1e-9),
    )
    a, e = unpack(sol.x)
    a, e, newton = _polish_duals(D, h, a, e)
    P = _evaluate(D, h, a, e)[2]
    return (
        P.cpu().numpy(),
        (a - h * e).cpu().numpy(),
        e.cpu().numpy(),
        dict(
            iterations=int(sol.nit),
            evaluations=int(sol.nfev),
            lbfgs_status=str(sol.message),
            newton_steps=newton,
            input_dtype=str(D.dtype),
            probability_dtype=str(P.dtype),
            potential_dtype=str(a.dtype),
            bandwidth_dtype=str(e.dtype),
            eps_floor=FLOOR,
            normalization="unit rows",
            initialization="EA single-row bandwidths and log normalizers"
            if method == "ea-dual64"
            else "unit duals",
        ),
    )


def oos_rows(cross, kernel, *, diagnose=False):
    """Frozen training duals; solve each new row's intercept and complementary width."""
    c = np.asarray(cross, float)
    p = len(kernel["eps"])
    if c.ndim != 2 or c.shape[1] != p or np.any(np.isnan(c)) or np.any(np.isposinf(c)):
        raise ValueError("Cross cosines must have columns in train order; -inf masks the replay diagonal")
    target = float(np.log(kernel["target"]))
    out = np.zeros_like(c)
    bandwidths = []
    errors = []
    for i, row in enumerate(c):
        keep = np.isfinite(row)
        if keep.sum() <= kernel["target"]:
            raise ValueError("Too few valid neighbors for evaluation row")
        h = kernel["mu"][keep] - 2 * (kernel["scale"] * (1 - row[keep]) + kernel["offset"])
        h -= h.max()
        eps = kernel["eps"][keep]
        floor = kernel.get("eps_floor", 0.0)

        def mass_row(e):
            den = np.maximum(e + eps, 1e-14)
            lo = float(np.min(-h - den * np.log(len(h)))) - 1e-12

            # logsumexp at the upper bound is nonnegative, since max(h)=0.
            def logmass(b):
                return logsumexp((h + b) / den)

            b = brentq(logmass, lo, 0.0, xtol=1e-28, rtol=1e-14)
            return np.exp((h + b) / den)

        def excess(x):
            v = mass_row(x)
            return float(-xlogy(v, v).sum() - target)

        e = floor
        if excess(floor) < -1e-10:
            hi = max(1.0, float(np.median(eps)))
            while excess(hi) < 0 and hi < 1e12:
                hi *= 2
            e = brentq(excess, floor, hi, xtol=1e-14, rtol=1e-14)
        v = mass_row(e)
        errors.append(abs(v.sum() - 1))
        bandwidths.append(e)
        out[i, keep] = v
    out /= out.sum(1, keepdims=True)
    if "polish" in kernel:
        out *= kernel["polish"]
        out /= out.sum(1, keepdims=True)
    if diagnose:
        entropy = -xlogy(out, out).sum(1)
        e = np.array(bandwidths)
        active = e > max(1e-5, 1e-4 * float(np.median(kernel["eps"])))
        return out, dict(
            mass_error=float(max(errors)),
            entropy_min=float(entropy.min()),
            entropy_median=float(np.median(entropy)),
            entropy_max=float(entropy.max()),
            entropy_shortfall=float(np.maximum(target - entropy, 0).max()),
            active_entropy_error=float(abs(entropy[active] - target).max()) if active.any() else 0.0,
            complementarity=float(abs(e * (entropy - target)).max()),
        )
    return out


def _checks(P, e, h):
    mass = P.sum(1)
    normalized = P / mass[:, None]
    entropy = -xlogy(normalized, normalized).sum(1)
    slack = entropy - h
    active = e > max(1e-5, 1e-4 * float(np.median(e)))
    complement = abs(e * slack)
    worst = np.unique(
        np.r_[
            np.argsort(abs(mass - 1))[-4:],
            np.argsort(slack)[:4],
            np.argsort(complement)[-4:],
            np.argsort(e)[:4],
        ]
    )
    details = [
        dict(
            index=int(i),
            row_mass=float(mass[i]),
            entropy=float(entropy[i]),
            bandwidth=float(e[i]),
            complementarity=float(complement[i]),
        )
        for i in worst
    ]
    return dict(
        row_sum_error=float(abs(mass - 1).max()),
        symmetry_error=float(abs(P - P.T).max()),
        zero_diag_error=float(abs(P.diagonal()).max()),
        entropy_min=float(min(entropy)),
        entropy_median=float(np.median(entropy)),
        entropy_max=float(max(entropy)),
        entropy_target=h,
        entropy_shortfall=float(np.maximum(-slack, 0).max()),
        active_entropy_error=float(abs(slack[active]).max()) if active.any() else 0.0,
        complementarity=float(complement.max()),
        inactive_rows=int((~active).sum()),
        worst_rows=details,
    )


def _kkt_good(d):
    return d["entropy_shortfall"] <= 2e-4 and d["active_entropy_error"] <= 5e-4 and d["complementarity"] <= 2e-4


def solve_site(cosine, perplexity, *, method, device="cpu", cross=None, max_iter=None):
    """Return full unit-row P, frozen duals (plus checked oos_rows) and a diagnostic receipt."""
    import torch
    from threadpoolctl import threadpool_limits

    start = monotonic()
    C = np.asarray(cosine, float)
    n = len(C)
    if method not in METHODS or not 1 < perplexity < n - 1:
        raise ValueError("Unsupported solver or perplexity")
    if C.shape != (n, n) or not np.all(np.isfinite(C)) or not np.allclose(C, C.T, atol=1e-7, rtol=0):
        raise ValueError("A finite symmetric training cosine Gram is required")
    C = (C + C.T) / 2
    budget = BUDGETS[method] if max_iter is None else int(max_iter)
    D, scale, offset = _cost(C)
    diag = dict(method=method, n=n, target=perplexity, device=str(device), max_iter=budget)
    try:
        cd = torch.as_tensor(D, dtype=torch.float64, device=device)
        with threadpool_limits(limits=1), torch.no_grad():
            if method in METHODS[:2]:
                P, mu, e, info = _package(cd, perplexity, method, budget, device)
            else:
                P, mu, e, info = _direct(cd, perplexity, method, budget)
        diag.update(info, seconds_solve=monotonic() - start)
        if not (
            np.isfinite(P).all()
            and np.isfinite(mu).all()
            and np.isfinite(e).all()
            and np.min(P) >= 0
            and np.min(e) >= 0
            and np.min(P.sum(1)) > 0
        ):
            raise ValueError("Invalid primal or dual entries")
        h = float(np.log(perplexity))
        raw = _checks(P, e, h)
        diag.update(raw)
        if (
            raw["row_sum_error"] > 2e-5
            or raw["symmetry_error"] > 1e-10
            or raw["zero_diag_error"] > 1e-14
            or not _kkt_good(raw)
        ):
            raise ValueError("Unpolished symmetric dual did not meet mass/entropy/KKT gates")
        # Independently reconstruct from the returned duals. A different feasible
        # stochastic matrix would pass the primal constraints without this check.
        denom = np.maximum(e[:, None] + e, 1e-15)
        logp = (mu[:, None] + mu - 2 * D) / denom
        np.fill_diagonal(logp, -np.inf)
        with np.errstate(over="ignore", invalid="ignore"):
            dual_p = np.exp(logp)
        if not np.all(np.isfinite(dual_p)):
            raise ValueError("Nonfinite affinity reconstructed from the fitted duals")
        stationarity = float(abs(P - dual_p).sum(1).max())
        dual_bound = float(np.mean(mu + (h + 1) * e - e * dual_p.sum(1)))
        primal = float(np.sum(P * D) / n)
        diag.update(
            stationarity_row_l1=stationarity,
            primal_cost_scaled=primal,
            dual_lower_bound_scaled=dual_bound,
            primal_minus_dual_scaled=primal - dual_bound,
        )
        if stationarity > 2e-3 or abs(primal - dual_bound) > 5e-4 * max(1.0, abs(primal)):
            raise ValueError("Returned affinity disagrees with its dual stationarity or objective certificate")
        v, _ = dm.sinkhorn_sym(P, v0=np.ones(n), tol=2e-12)
        P = (P * v) * v[:, None]
        post = _checks(P, e, h)
        diag["post"] = post
        if post["row_sum_error"] > 1e-10 or not _kkt_good(post):
            raise ValueError("Mass-polished SEA failed KKT gates")
        ker = dict(
            name=f"sne{perplexity}",
            method=method,
            retry=True,
            mu=mu,
            eps=e,
            scale=scale,
            offset=offset,
            target=perplexity,
            eps_floor=info.get("eps_floor", 0.0),
            polish=v,
        )
        indices = np.unique(
            np.r_[np.linspace(0, n - 1, min(n, 16), dtype=int), [x["index"] for x in raw["worst_rows"]]]
        )
        replay = C[indices].copy()
        replay[np.arange(len(indices)), indices] = -np.inf
        restored, r = oos_rows(replay, ker, diagnose=True)
        diag.update(
            masked_replay=r,
            replay_count=len(indices),
            replay_l1_max=float(abs(restored - P[indices]).sum(1).max()),
        )
        if diag["replay_l1_max"] > 2e-3 or r["mass_error"] > 2e-5 or not _kkt_good(r):
            raise ValueError("Frozen-dual training-row replay failed")
        if cross is not None:
            row, d = oos_rows(cross, ker, diagnose=True)
            diag["oos"] = d
            diag.update(
                oos_mass_error=d["mass_error"],
                oos_entropy_min=d["entropy_min"],
                oos_entropy_median=d["entropy_median"],
                oos_entropy_max=d["entropy_max"],
                oos_count=len(row),
            )
            if d["mass_error"] > 2e-5 or not _kkt_good(d):
                raise ValueError("Disjoint OOS mass or entropy gates failed")
            ker["oos_rows"] = row
        diag.update(passed=True, seconds_total=monotonic() - start)
        return P, ker, diag
    except Exception as err:
        diag.update(passed=False, error=f"{type(err).__name__}: {err}", seconds_total=monotonic() - start)
        raise RetryFailure(diag["error"], diag) from err
