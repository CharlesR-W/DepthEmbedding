"""Walks, joint modes, reproduction gates, and direct representation distances."""
from dataclasses import dataclass
import hashlib

import numpy as np
from scipy.linalg import orthogonal_procrustes

import dm
import spacetime as st
from ends.metrics import Fit, matches
from ends.viewer import archive_code_errors, reproduce

NEIGHBOURS = 15
DIMS = (16, 32, 64)
ATOL = 1e-8
PAIR_COUNT = 65_536
BOOTSTRAPS = 400


def neighbours(gram):
    ranked = -gram.copy()
    np.fill_diagonal(ranked, np.inf)
    return np.argpartition(ranked, NEIGHBOURS - 1, axis=1)[:, :NEIGHBOURS]


def label_kernel(labels):
    weights = np.where(labels[:, None] == labels, 1., 1e-6)
    np.fill_diagonal(weights, 0)
    scale, error = dm.sinkhorn_sym(weights)
    return scale[:, None] * weights * scale[None, :], float(error)


def lazy(kernel):
    walk = kernel * .5
    walk.flat[::len(walk) + 1] += .5
    return walk


@dataclass
class Site:
    name: str
    walk: np.ndarray
    lam: np.ndarray
    vec: np.ndarray
    unit: float
    graph_data: dict
    nn: np.ndarray | None = None
    label_dimension: int = 0


def build_site(name, gram, nn=None, stored=None, labels=None):
    if labels is None:
        nn = neighbours(gram) if nn is None else nn
        n = len(gram)
        assert nn.shape == (n, NEIGHBOURS) and nn.min() >= 0 and nn.max() < n
        assert not (nn == np.arange(n)[:, None]).any()
        assert not (np.diff(np.sort(nn, axis=1), axis=1) == 0).any()
        # Distances only set the archived radius. Neighbour indices determine the affinity.
        k = dm.knn_kernel(gram, neighbors=nn)
        walk = lazy(k["P"])
        diag = {key: k[key] for key in ("v", "rk", "err")}
        if stored is not None:
            diag["archive_walk_max_error"] = float(np.max(np.abs(walk - stored)))
            diag["archive_support_edges_differing"] = int(
                np.count_nonzero((walk > 1e-5) != (stored > 1e-5)) // 2)
            walk = np.asarray(stored, dtype=float)
    else:
        kernel, err = label_kernel(labels)
        walk = lazy(kernel)
        diag = dict(err=err)
    row_error = float(np.max(np.abs(walk.sum(1) - 1)))
    symmetry = float(np.max(np.abs(walk - walk.T)))
    assert row_error < 1e-9 and symmetry < 1e-12, (name, row_error, symmetry)
    diag.update(row_error=row_error, symmetry_error=symmetry)
    (lam,), (vec,) = st.site_eigs(walk[None])
    unit = float(np.mean(1 - lam[1:1 + st.SCALE_R]))
    return Site(name, walk, lam, vec, unit, diag, nn, 0 if labels is None else len(np.unique(labels)) - 1)


def build_sites(inputs):
    items = [build_site(name, gram, nn, walk) for name, gram, nn, walk in
             zip(inputs.sites[:-1], inputs.grams[:-1], inputs.neighbours[:-1], inputs.walks[:-1], strict=True)]
    return [*items, build_site("labels", None, labels=inputs.labels)]


def completed(values, k, residual):
    # Treat a gap as degenerate at the accuracy of the eigensolve. This
    # completes the exact class band without joining merely close directions.
    tolerance = max(1e-9, 100 * float(np.max(residual)))
    while k < len(values) and values[k] - values[k - 1] <= tolerance:
        k += 1
    return k


@dataclass
class Chain:
    sites: tuple
    values: np.ndarray
    frames: np.ndarray
    c: np.ndarray
    tstar: float | None
    t: float
    residual: np.ndarray
    cutoffs: dict

    def metadata(self):
        return dict(sites=self.sites, tstar=self.tstar, t=self.t, c=self.c.tolist(),
                    K={str(k): used for k, used in self.cutoffs.items()},
                    eigenvalues=self.values.tolist(), residual_max=float(np.max(self.residual)))

    def weighted(self, dimension):
        k = min(self.cutoffs[dimension], self.frames.shape[-1])
        return self.frames[:, :, :k] * np.exp(-self.values[:k])


def joint(sites, dims=DIMS, units=None, coupling=None, exact_k=None):
    c = np.array([site.unit for site in sites]) if units is None else np.asarray(units)
    walks = np.stack([site.walk for site in sites])
    if len(sites) == 1:
        site, = sites
        values = (1 - site.lam[1:]) / c[0]
        cutoffs = {k: completed(values, k, ATOL / 100) for k in dims}
        # At the label site's default unit the within-class band has exactly
        # zero floating-point heat weight. Retain its eigenvalues and omit the
        # zero columns from coordinates.
        count = max(cutoffs.values())
        if site.label_dimension and not np.any(np.exp(-values[site.label_dimension:count])):
            count = min(count, site.label_dimension)
        frames = site.vec[:, 1:count + 1][None]
        residual = st.residual(walks, c, 0, values[:count], frames)
        assert np.max(residual) < ATOL
        return Chain((site.name,), values[:max(cutoffs.values())], frames, c, None, 0., residual, cutoffs)
    spectra = (np.stack([site.lam for site in sites]), np.stack([site.vec for site in sites]))
    tstar = st.balance_direct(walks, c, eigs=spectra)
    del spectra
    t = tstar if coupling is None else coupling
    # The label graph's class band and within-class band are about five
    # orders of magnitude apart. The larger inverse shift reduces roundoff;
    # Rayleigh-Ritz and the residual still use the original operator.
    inverse_shift = .1 if any(site.label_dimension for site in sites) else None
    solver = st.Solver(walks, c, t, eps=inverse_shift)
    count = exact_k or (max(dims) + 8)
    while True:
        values, frames = st.modes(walks, c, t, k=count, solver=solver)
        residuals = st.residual(walks, c, t, values, frames)
        if inverse_shift is not None and residuals.max() >= ATOL:
            values, frames = st.modes(walks, c, t, k=count, tol=3e-14, solver=solver)
            residuals = st.residual(walks, c, t, values, frames)
        limit = ATOL if inverse_shift is None else 1e-6
        assert residuals.max() < limit, (tuple(s.name for s in sites), residuals.max())
        cutoffs = {k: completed(values, k, residuals) for k in dims}
        if exact_k or max(cutoffs.values()) < count:
            break
        count += 16
    if coupling is None:
        np.testing.assert_allclose(values[0], st.temporal_eigs(len(sites), t)[1], atol=1e-9, rtol=1e-8)
    return Chain(tuple(site.name for site in sites), values, frames, c, tstar, t, residuals, cutoffs)


def reproduction(sites, inputs):
    pinned = inputs.pinned
    if "archive" in pinned:
        candidate = joint(sites[1:-1], dims=(16,), exact_k=16)
        np.testing.assert_array_equal(candidate.sites, pinned["sites"])
        fit = Fit(("stem", "logits"), np.tile(candidate.values, (2, 1)), candidate.frames[[0, -1]],
                  np.tile(candidate.residual, (2, 1)), candidate.c, candidate.tstar, candidate.t,
                  candidate.sites)
        metrics, _, checks = reproduce(fit, pinned)
        return dict(passed=True, **checks, stem_and_logits_16bit_code_max_error=
                    archive_code_errors(fit.frames, pinned["archive"]).tolist(), geometry=metrics)
    native = sites[1:-2]
    candidate = joint(native, dims=(16,), exact_k=len(pinned["vals"]))
    np.testing.assert_array_equal(candidate.sites, pinned["sites"])
    ref = pinned["vecs"].reshape(-1, len(candidate.values))
    test = candidate.frames.reshape(ref.shape)
    rotation, _ = orthogonal_procrustes(test, ref)
    overlap = np.linalg.norm(test.T @ ref, ord="fro") ** 2 / len(candidate.values)
    checks = dict(tstar_abs_error=abs(float(pinned["t"]) - candidate.t),
                  eigenvalue_max_abs_error=float(np.max(np.abs(pinned["vals"] - candidate.values))),
                  relative_unit_max_abs_error=float(np.max(np.abs(pinned["c"] - candidate.c))),
                  sinkhorn_scale_max_abs_error=float(np.max(np.abs(
                      pinned["ker_v"] - np.stack([site.graph_data["v"] for site in native])))),
                  neighbour_radius_max_abs_error=float(np.max(np.abs(
                      pinned["ker_rk"] - np.stack([site.graph_data["rk"] for site in native])))),
                  joint_subspace_overlap=float(overlap),
                  joint_rotation_mean_squared_error=float(np.mean(np.sum((test @ rotation - ref) ** 2, axis=0))),
                  solver_residual_max=float(candidate.residual.max()))
    assert max(checks[k] for k in ("tstar_abs_error", "eigenvalue_max_abs_error",
                                    "relative_unit_max_abs_error", "sinkhorn_scale_max_abs_error",
                                    "neighbour_radius_max_abs_error")) < 1e-6, checks
    assert checks["joint_rotation_mean_squared_error"] < 1e-8, checks
    return dict(passed=True, **checks)


def fixed_pairs(n, rng):
    upper = np.triu_indices(n, k=1)
    choose = rng.choice(len(upper[0]), min(PAIR_COUNT, len(upper[0])), replace=False)
    return tuple(x[choose] for x in upper)


class Ranked:
    """Midranks of the sampled pairs, with optional integer bootstrap multiplicity."""
    def __init__(self, values):
        self.order = np.argsort(values, kind="stable")
        starts = np.r_[0, np.flatnonzero(np.diff(values[self.order])) + 1]
        self.starts = starts
        self.groups = np.diff(np.r_[starts, len(values)])

    def standardize(self, weights):
        mass = np.add.reduceat(weights[self.order], self.starts)
        total = mass.sum()
        # Midrank minus its weighted mean; both are computed without the common +1/2.
        midrank = np.cumsum(mass) - .5 * mass - .5 * total
        scale = np.sqrt(np.dot(mass, midrank ** 2))
        if not scale > 0:
            raise ValueError("rank has no variation")
        ranks = np.empty(len(weights), dtype=float)
        ranks[self.order] = np.repeat(midrank / scale, self.groups)
        return ranks


def rsa(left, right, weights):
    ranked = np.stack([pair.standardize(weights) for pair in left + right])
    return np.clip(1 - (ranked[:len(left)] * weights) @ ranked[len(left):].T, 0, 2)


def rise(curve, names, trials=None):
    step = np.diff(curve)
    i = int(np.argmax(step))
    row = dict(maximum_signed_step=float(step[i]), largest_rise=max(0., float(step[i])),
               edge=[names[i], names[i + 1]], all_steps=step.tolist())
    if trials is not None:
        diffs = np.diff(trials, axis=1)
        row["largest_rise_bootstrap_95"] = np.percentile(np.maximum(0., diffs.max(1)), [2.5, 97.5]).tolist()
        row["selected_step_bootstrap_95"] = np.percentile(diffs[:, i], [2.5, 97.5]).tolist()
        row["all_step_bootstrap_95"] = np.percentile(diffs, [2.5, 97.5], axis=0).T.tolist()
    return row


def bootstrap_counts(n, rng):
    for _ in range(BOOTSTRAPS):
        yield np.bincount(rng.integers(n, size=n), minlength=n)


def progress(inputs, sites, arrays, seed=10312):
    n = len(inputs.labels)
    rng = np.random.default_rng(seed)
    pairs = fixed_pairs(n, rng)
    distances = np.stack([1 - g[pairs].astype(float) for g in inputs.grams[:-1]])
    arrays["progress/pairs"] = np.asarray(pairs, dtype=np.uint16)
    arrays["progress/dissimilarities"] = distances
    arrays["progress/neighbours"] = np.stack([site.nn for site in sites[:-1]]).astype(np.uint16)
    left = [Ranked(row) for row in distances]
    target_indices = (len(left) - 1, 1, 0)
    right = [left[i] for i in target_indices]
    right.append(Ranked(inputs.labels[pairs[0]] != inputs.labels[pairs[1]]))
    weights = np.ones(len(pairs[0]), dtype=float)
    curves = rsa(left, right, weights)
    trials = []
    for counts in bootstrap_counts(n, rng):
        weights = counts[pairs[0]] * counts[pairs[1]]
        trials.append(rsa(left, right, weights))
    trials = np.stack(trials)
    names = inputs.sites[:-1]
    targets = ("logits", "stem", "pixels", "labels")
    toward = {}
    for j, target in enumerate(targets):
        target_nn = sites[target_indices[j]].nn if j < 3 else None
        if target_nn is None:
            # There is no preferred 15-subset of a class. Average over its ties.
            sizes = np.bincount(inputs.labels)[inputs.labels]
            overlap = [float(np.mean(np.sum(inputs.labels[s.nn] == inputs.labels[:, None], axis=1)
                                     / (sizes - 1))) for s in sites[:-1]]
        else:
            overlap = [float(matches(s.nn, target_nn).mean() / NEIGHBOURS) for s in sites[:-1]]
        toward[target] = dict(distance=curves[:, j].tolist(), kernel_nn_overlap=overlap,
                              native_rise=rise(curves[1:, j], names[1:], trials[:, 1:, j]),
                              with_pixels_rise=rise(curves[:, j], names, trials[:, :, j]))
    return dict(sites=names, targets=toward, sampled_pairs=len(pairs[0]), bootstrap_draws=BOOTSTRAPS,
                seed=seed, pair_indices_sha256=hashlib.sha256(np.asarray(pairs).tobytes()).hexdigest())


def reversal(stem, logits, seed=10312):
    pairs = fixed_pairs(len(stem), np.random.default_rng(seed))
    start, end = 1 - stem[pairs].astype(float), 1 - logits[pairs].astype(float)
    ascending = np.array([0., .2, .4, .6, .8, 1.])
    ranks = [Ranked((1 - a) * start + a * end) for a in ascending]
    ordered = rsa(ranks, ranks[-1:], np.ones(len(start)))[:, 0]
    order = [0, 3, 1, 4, 2, 5]
    reverse = ordered[order]
    expected = [1, 3]
    passed = np.all(np.diff(ordered) <= 1e-10) and np.flatnonzero(np.diff(reverse) > 1e-10).tolist() == expected
    result = dict(passed=bool(passed), ordered_mix=ascending.tolist(), ordered_distance=ordered.tolist(),
                  backtracking_mix=ascending[order].tolist(), backtracking_distance=reverse.tolist(),
                  ordered_maximum_signed_step=float(np.max(np.diff(ordered))),
                  planted_edge_indices=expected, backtracking_steps=np.diff(reverse).tolist())
    if not passed:
        raise ValueError(result)
    result["kernel"] = reversal_kernel(stem, logits)
    return result


def reversal_kernel(stem, logits):
    """Repeat the reversal check on distance defined as one minus 15-NN overlap."""
    ascending = np.array([0., .2, .4, .6, .8, 1.])
    target = neighbours(logits)
    distances = []
    stem, logits = np.asarray(stem, dtype=float), np.asarray(logits, dtype=float)
    for a in ascending:
        observed = neighbours((1 - a) * stem + a * logits)
        distances.append(float(1 - matches(observed, target).mean() / NEIGHBOURS))
    ordered = np.asarray(distances)
    order = [0, 3, 1, 4, 2, 5]
    backtracking = ordered[order]
    expected = [1, 3]
    steps = np.diff(backtracking)
    passed = np.all(np.diff(ordered) <= 1e-10) and np.flatnonzero(steps > 1e-10).tolist() == expected
    result = dict(passed=bool(passed), ordered_distance=ordered.tolist(), backtracking_distance=backtracking.tolist(),
                  ordered_maximum_signed_step=float(np.max(np.diff(ordered))),
                  planted_edge_indices=expected, backtracking_steps=steps.tolist())
    if not passed:
        raise ValueError(result)
    return result
