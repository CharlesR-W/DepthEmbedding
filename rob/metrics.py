"""Basis-invariant comparisons on matching identities in (site, image, mode) order.

All depth matches and spatial maps are fitted on the alignment-training identities.
Nulls independently permute B inside train and holdout, with one correspondence at
all depths, and refit every cross-network choice. Projectors use centred slices.
"""

from __future__ import annotations

import math
import numpy as np


def _basis(x, k):
    # Keep zeros in deficient columns so sites with different ranks can be batched.
    x = np.asarray(x[:, :, :k], dtype=np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    keep = s > 1e-7 * s[:, :1]
    return u * keep[:, None, :], keep.sum(1), (s * s).sum(1)


def fractional_path(la, lb):
    # One vote per fractional-depth bin, no interpolation of feature coordinates.
    depth = np.linspace(0, 1, max(la, lb))
    return np.rint(depth * (la - 1)).astype(int), np.rint(depth * (lb - 1)).astype(int)


def _dtw(cost):
    la, lb = cost.shape
    d = np.full((la + 1, lb + 1), np.inf)
    d[0, 0] = 0
    move = np.zeros((la, lb), dtype=np.int8)
    for i in range(la):
        for j in range(lb):
            c = (d[i, j], d[i, j + 1], d[i + 1, j])
            m = int(np.argmin(c))
            move[i, j] = m
            d[i + 1, j + 1] = cost[i, j] + c[m]
    i, j = la - 1, lb - 1
    path = [(i, j)]
    while i or j:
        m = move[i, j]
        i -= m != 2
        j -= m != 1
        path.append((i, j))
    return np.array(path[::-1]).T


def _matches(qa, qb, ra, rb):
    la, n, ka = qa.shape
    lb, _, kb = qb.shape
    cross = (qa.transpose(0, 2, 1).reshape(la * ka, n) @ qb.transpose(1, 0, 2).reshape(n, lb * kb)).reshape(
        la, ka, lb, kb
    )
    mass = (cross * cross).sum(axis=(1, 3))
    return np.clip(2 * mass / np.maximum(1, ra[:, None] + rb), 0, 1)


def _split(labels, rng):
    groups = [rng.permutation(np.flatnonzero(labels == c)) for c in np.unique(labels)]
    train = np.sort(np.concatenate([g[: len(g) // 2] for g in groups]))
    test = np.sort(np.concatenate([g[len(g) // 2 :] for g in groups]))
    if min(len(train), len(test)) < 2:
        raise ValueError("Need at least two train and held-out identities.")
    return train, test


def _perm(labels, rng, within):
    p = np.arange(len(labels))
    if not within:
        return rng.permutation(p)
    for c in np.unique(labels):
        ix = np.flatnonzero(labels == c)
        p[ix] = rng.permutation(ix)
    return p


def calibrate(observed, null, maximum=1.0, alpha=0.05):
    """Gröger et al. (2026), eqs. 9–11; include observed score in critical order statistic."""
    null = np.asarray(null, dtype=float)
    if not np.all(np.isfinite(null)) or not np.isfinite(observed):
        return dict(threshold95=None, p=None, calibrated=None)
    all_scores = np.append(null, observed)
    index = math.ceil((1 - alpha) * len(all_scores)) - 1
    threshold = float(np.partition(all_scores, index)[index])
    return dict(
        threshold95=threshold,
        p=float((1 + (null >= observed).sum()) / len(all_scores)),
        calibrated=max(0.0, (observed - threshold) / (maximum - threshold)) if threshold < maximum else None,
        null_mean=float(null.mean()),
    )


def _rotation(cross):
    u, _, vt = np.linalg.svd(cross, full_matrices=False)
    return u @ vt


def _square(x):
    return float(np.vdot(x, x).real)


def _cosine(a, b):
    den = math.sqrt(_square(a) * _square(b))
    return float(np.clip(np.vdot(a, b).real / den, -1.0, 1.0)) if den else None


def _kinematics(a, b):
    cos = _cosine(a, b)
    ref = _square(a)
    rel = math.sqrt(_square(a - b) / ref) if ref else None
    return dict(
        cosine=cos,
        relative_residual=rel,
        explained=1 - rel**2 if rel is not None else None,
        displacement=_cosine(np.diff(a, axis=0), np.diff(b, axis=0)),
    )


def _neighbors(x, k=15):
    n = x.shape[1]
    k = min(k, n - 1)
    edges = []
    for z in x:
        g = z @ z.T
        d = np.diag(g)[:, None] + np.diag(g)[None, :] - 2 * g
        np.fill_diagonal(d, np.inf)
        edges.append(np.argpartition(d, k - 1, axis=1)[:, :k])
    return np.array(edges)


def _adjacency(nbr):
    l, n, _ = nbr.shape
    adj = np.zeros((l, n, n), dtype=bool)
    np.put_along_axis(adj, nbr, True, axis=2)
    return adj


def _neighbor_jaccard(near_a, adj_b, path, perm):
    ia, ib = path
    nbr = near_a[ia]
    common = adj_b[ib[:, None, None], perm[None, :, None], perm[nbr]].sum(axis=2)
    return float((common / (2 * nbr.shape[-1] - common)).mean())


def _projector_at(qa, qb, ranks_a, ranks_b, path, perm, containment=False):
    ia, ib = path
    cross = qa[ia].transpose(0, 2, 1) @ qb[ib][:, perm]
    mass = (cross * cross).sum(axis=(1, 2))
    denom = ranks_a[ia] if containment else (ranks_a[ia] + ranks_b[ib]) / 2
    return np.clip(mass / np.maximum(denom, 1), 0.0, 1.0)


def _paths(a, b, k):
    qa, ra, _ = _basis(a, k)
    qb, rb, _ = _basis(b, k)

    def path(perm):
        return _dtw(1 - _matches(qa, qb[:, perm], ra, rb))

    return path


def _prepare(a, b, labels, k, seed):
    a, b, labels = np.asarray(a), np.asarray(b), np.asarray(labels)
    if a.ndim != 3 or b.ndim != 3 or a.shape[1] != len(labels) or b.shape[1] != len(labels):
        raise ValueError("Expected (sites, same labelled images, modes) arrays.")
    if not 0 < k <= min(a.shape[2], b.shape[2]):
        raise ValueError("Requested K is unavailable.")
    rng = np.random.default_rng(seed)
    train, test = _split(labels, rng)
    at, bt, ae, be = (
        np.ascontiguousarray(z[:, i, :k], dtype=np.float64) for i in (train, test) for z in (a, b)
    )
    return at, bt, ae, be, train, test, rng


def seed_calibration(a, b, labels, *, k=16, draws=39, seed=0):
    """DTW plus one shared rotation. Returns a held-out cosine, free and within-class nulls."""
    labels = np.asarray(labels)
    at, bt, ae, be, train, test, rng = _prepare(a, b, labels, k, seed)
    path = _paths(at, bt, k)

    def score(pt, pe):
        ia, ib = path(pt)
        cross = (bt[ib][:, pt].transpose(0, 2, 1) @ at[ia]).sum(0)
        return _cosine(ae[ia], be[ib][:, pe] @ _rotation(cross))

    observed = score(np.arange(len(train)), np.arange(len(test)))
    out = dict(observed=observed, draws=int(draws), seed=int(seed))
    for key, within in [("free", False), ("within_class", True)]:
        null = [
            score(_perm(labels[train], rng, within), _perm(labels[test], rng, within)) for _ in range(draws)
        ]
        out[key] = calibrate(observed, null) if draws else None
        out[key + "_draws"] = null
    return out


def k_curve(a, b, ks=(4, 8, 16, 32, 64, 128, 256), vals_a=None, vals_b=None, *, labels=None, draws=0, seed=0):
    """Matched fractional depths, all supplied identities. No basis or alignment fit shared across banks."""
    path = fractional_path(len(a), len(b))
    ia, ib = path
    n = a.shape[1]
    out = {}
    for k in ks:
        if min(a.shape[2], b.shape[2]) < k:
            continue
        qa, ra, ea = _basis(a, k)
        qb, rb, eb = _basis(b, k)
        overlaps = _projector_at(qa, qb, ra, rb, path, np.arange(n))
        chance = 2 * ra[ia] * rb[ib] / (max(n - 1, 1) * np.maximum(1, ra[ia] + rb[ib]))
        # Random centred ell-dimensional subspaces have E tr(PQ)=rankA*rankB/(N-1).
        usable = chance < 1 - 1e-12
        excess = (overlaps[usable] - chance[usable]) / (1 - chance[usable])

        def gap(vals):
            return float(vals[k] - vals[k - 1]) if vals is not None and len(vals) > k else None

        out[str(k)] = dict(
            overlap=float(overlaps.mean()),
            site_overlap=overlaps.tolist(),
            chance=float(chance.mean()),
            excess=float(excess.mean()) if len(excess) else None,
            rank_a=ra.tolist(),
            rank_b=rb.tolist(),
            energy_a=ea.tolist(),
            energy_b=eb.tolist(),
            gap_a=gap(vals_a),
            gap_b=gap(vals_b),
        )
    if draws:
        if labels is None or len(labels) != n:
            raise ValueError("K sweep null requires one class per scored identity.")
        _curve_nulls(a, b, np.asarray(labels), out, draws, seed)
    return out


def _prefix_frames(x, ks):
    # Factorize the largest prefix once. R[:k,:k] carries the complete
    # singular spectrum of the kth prefix; Q[:,:k] spans its image.
    x = np.asarray(x[:, :, : max(ks)], dtype=np.float64)
    x = x - x.mean(1, keepdims=True)
    q, r = np.linalg.qr(x)
    info = {}
    for k in ks:
        u, s, _ = np.linalg.svd(r[:, :k, :k], full_matrices=False)
        rank = (s > 1e-7 * s[:, :1]).sum(1)
        info[k] = (
            rank,
            [None if rr == min(k, len(z)) else z[:, :rr].astype(np.float32) for rr, z in zip(rank, u)],
        )
    return np.ascontiguousarray(q, dtype=np.float32), info


def _curve_nulls(a, b, labels, report, draws, seed):
    """Shared permutation over depths AND cutoffs. MaxT over chance-corrected overlaps."""
    ks = list(map(int, report))
    if not ks:
        return
    qa, info_a = _prefix_frames(a, ks)
    qb, info_b = _prefix_frames(b, ks)
    ia, ib = fractional_path(len(a), len(b))
    # Advanced indexing Q_B before multiplication is expensive for 256 modes.
    # Only gather the image permutation; choose native pairs after that.
    qa_t = np.ascontiguousarray(qa[ia].transpose(0, 2, 1))
    qb = np.ascontiguousarray(qb[ib])
    shapes = []
    for k in ks:
        ra, ua = info_a[k]
        rb, ub = info_b[k]
        denom = (ra[ia] + rb[ib]) / 2
        chance = ra[ia] * rb[ib] / (np.maximum(denom, 1) * (len(labels) - 1))
        shapes.append((k, ua, ub, denom, chance))

    def score(p):
        cross = qa_t @ np.ascontiguousarray(qb[:, p])
        overlaps = []
        excess = []
        for k, ua, ub, denom, chance in shapes:
            ck = cross[:, :k, :k]
            mass = np.einsum("lij,lij->l", ck, ck, dtype=np.float64)
            for i, (i_a, i_b) in enumerate(zip(ia, ib)):
                if ua[i_a] is None and ub[i_b] is None:
                    continue
                small = ck[i]
                if ua[i_a] is not None:
                    small = ua[i_a].T @ small
                if ub[i_b] is not None:
                    small = small @ ub[i_b]
                mass[i] = np.einsum("ij,ij->", small, small, dtype=np.float64)
            site = np.clip(mass / np.maximum(denom, 1), 0, 1)
            valid = chance < 1 - 1e-12
            overlaps.append(site.mean())
            excess.append(
                ((site[valid] - chance[valid]) / (1 - chance[valid])).mean() if valid.any() else np.nan
            )
        return overlaps, excess

    raw, adj = score(np.arange(len(labels)))
    if not np.allclose(raw, [report[str(k)]["overlap"] for k in ks], atol=2e-6, rtol=1e-6):
        raise ArithmeticError("QR-prefix overlap disagrees with independent rank-revealing SVD.")
    rng = np.random.default_rng(seed)
    for name, within in [("free", False), ("within_class", True)]:
        sims = np.array([score(_perm(labels, rng, within)) for _ in range(draws)])
        valid = np.isfinite(adj)
        omnibus = np.max(sims[:, 1, valid], axis=1) if np.any(valid) else None
        for i, k in enumerate(ks):
            row = calibrate(raw[i], sims[:, 0, i])
            row["draws"] = int(draws)
            if valid[i]:
                # For any reported K, price selection of the largest excess over K.
                row["p_fwer_excess"] = float((1 + (omnibus >= adj[i]).sum()) / (1 + draws))
            report[str(k)][name] = row


def clustering_agreement(x, y):
    from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
    from sklearn.metrics.cluster import pair_confusion_matrix

    x, y = np.asarray(x).ravel(), np.asarray(y).ravel()
    cm = pair_confusion_matrix(x, y)
    union = cm[1, 1] + cm[0, 1] + cm[1, 0]
    return dict(
        ari=float(adjusted_rand_score(x, y)),
        ami=float(adjusted_mutual_info_score(x, y)),
        co_jaccard=float(cm[1, 1] / union) if union else 1.0,
    )


def fit_clusters(
    train,
    evaluation,
    vals,
    t,
    n_clusters=12,
    draws=39,
    seed=0,
    classes=None,
    centroid_ids=None,
    site_order=None,
):
    """Six-start k-means. Return assignments on evaluation and training chi² with fixed-size null.

    train must contain all images used to fit the operator, so its columns are joint
    orthonormal eigenvectors. Evaluation must use the same coordinates as train.
    T includes the analytic depth-only sector through the highest included eigenvalue.
    centroid_ids optionally restricts centroid fitting; retained chi² always uses the
    partition it induces on the full operator. site_order lists solver sites in path order.
    """
    from sklearn.cluster import KMeans
    from scipy.spatial.distance import cdist

    train, evaluation, vals = np.asarray(train), np.asarray(evaluation), np.asarray(vals)
    l, n, k = train.shape
    if k != len(vals):
        raise ValueError("K modes must match their eigenvalues.")
    j = np.arange(1, l)
    lam = 4 * t * np.sin(np.pi * j / (2 * l)) ** 2
    mask = lam <= max(vals)
    depth = np.cos(np.pi * (np.arange(l)[:, None] + 0.5) * j[None, :] / l)[:, mask] * math.sqrt(2 / (n * l))
    depth *= np.exp(-lam[mask])
    if site_order is not None:
        order = np.asarray(site_order)
        if not np.array_equal(np.sort(order), np.arange(l)):
            raise ValueError("site_order must be a permutation of physical site indices")
        depth = depth[np.argsort(order)]

    def weighted(x):
        d = np.broadcast_to(depth[:, None, :], (l, x.shape[1], depth.shape[1]))
        return np.concatenate([x * np.exp(-vals), d], axis=2).reshape(l * x.shape[1], -1)

    phi = weighted(train)
    ids = np.arange(n) if centroid_ids is None else np.asarray(centroid_ids)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or not len(ids)
        or ids.min() < 0
        or ids.max() >= n
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("centroid_ids must identify distinct training images")
    fit_phi = phi if centroid_ids is None else phi.reshape(l, n, -1)[:, ids].reshape(l * len(ids), -1)
    km = KMeans(n_clusters=n_clusters, n_init=6, random_state=seed).fit(fit_phi)

    def retained(g):
        masses = np.bincount(g, minlength=n_clusters)
        sums = np.stack([np.bincount(g, weights=v, minlength=n_clusters) for v in phi.T], axis=1)
        return float((sums**2 / np.maximum(1, masses[:, None])).sum())

    lab = km.labels_ if centroid_ids is None else km.predict(phi)
    obs = retained(lab)
    rng = np.random.default_rng(seed)
    null = [retained(rng.permutation(lab)) for _ in range(draws)]
    bound = float(np.sort(np.exp(-2 * np.r_[vals, lam[mask]]))[::-1][: n_clusters - 1].sum())
    out = dict(
        retained=obs,
        bound=bound,
        frac_bound=obs / bound,
        size=np.bincount(lab, minlength=n_clusters).tolist(),
        depth_modes=int(mask.sum()),
        size_null=null,
        draws=int(draws),
        fit_images=n,
        centroid_fit_images=len(ids),
        evaluation_images=evaluation.shape[1],
    )
    if draws:
        out["size_calibration"] = calibrate(obs, null, maximum=bound)
    pred = cdist(weighted(evaluation), km.cluster_centers_, metric="sqeuclidean").argmin(1).reshape(l, -1)
    if classes is not None:
        y = np.broadcast_to(np.asarray(classes), pred.shape).ravel()
        _, ids = np.unique(y, return_inverse=True)
        tab = np.bincount(
            pred.ravel() * len(np.unique(y)) + ids, minlength=n_clusters * len(np.unique(y))
        ).reshape(n_clusters, -1)
        out["evaluation_purity"] = float(tab.max(axis=1).sum() / len(y))
    return pred, out


def truncated_heat(a, b, vals_a, vals_b, path, taus=(0.5, 1.0, 2.0)):
    """Hilbert–Schmidt cosine of restricted *truncated* exp(-tau L) on common states.

    Use identical, uniformly weighted matched depth bins and evaluate the submatrix
    on the same held-out images. Inputs contain only image-dependent modes. For
    native joint eigenvectors weighting is exact for the retained spectral expansion.
    """
    ia, ib = path
    a = a[ia].reshape(-1, a.shape[-1])
    b = b[ib].reshape(-1, b.shape[-1])
    ga, gb, cross = (a.T @ a) ** 2, (b.T @ b) ** 2, (a.T @ b) ** 2
    out = {}
    for tau in taus:
        wa = np.exp(-tau * (vals_a - np.min(vals_a)))
        wb = np.exp(-tau * (vals_b - np.min(vals_b)))
        out[str(float(tau))] = float(
            np.clip((wa @ cross @ wb) / math.sqrt((wa @ ga @ wa) * (wb @ gb @ wb)), 0, 1)
        )
    return out


def _kernel_cosine(a, b):
    a = a.reshape(-1, a.shape[-1])
    b = b.reshape(-1, b.shape[-1])
    aa, bb, ab = a.T @ a, b.T @ b, a.T @ b
    den = math.sqrt(_square(aa) * _square(bb))
    return min(1.0, _square(ab) / den) if den else None


def compare(
    a, b, labels, *, k=16, draws=39, seed=0, vals_a=None, vals_b=None, clusters_a=None, clusters_b=None
):
    """Observed + refitted permutations. Pooled cosine weights high-energy sites more.

    Fixed native partitions can be compared by passing (site,image) memberships.
    Rungs 3–5 fit one scale, orthogonal map, or linear map per native B site.
    For a repeated B site its map is fitted jointly to all matched A sites.
    """
    labels = np.asarray(labels)
    at, bt, ae, be, train, test, rng = _prepare(a, b, labels, k, seed)
    path_from = _paths(at, bt, k)
    fraction = fractional_path(len(a), len(b))
    qa, ra, ea = _basis(ae, k)
    qb, rb, eb = _basis(be, k)
    wide = 2 * k + 10
    qw = rw = None
    if b.shape[-1] >= wide:
        qw, rw, _ = _basis(b[:, test], wide)
    nbr = _neighbors(ae)
    adj = _adjacency(_neighbors(be))
    both_cl = clusters_a is not None and clusters_b is not None
    both_h = vals_a is not None and vals_b is not None
    if both_h:
        nh = min(32, a.shape[-1], b.shape[-1], len(vals_a), len(vals_b))
        ha = np.ascontiguousarray(a[:, test, :nh], dtype=np.float64)
        hb = np.ascontiguousarray(b[:, test, :nh], dtype=np.float64)
        va, vb = np.asarray(vals_a)[:nh], np.asarray(vals_b)[:nh]

    def score(pt, pe, details):
        dtw = path_from(pt)
        out = {}
        for name, path in [("fractional", fraction), ("dtw", dtw)]:
            ia, ib = path
            ov = _projector_at(qa, qb, ra, rb, path, pe)
            out[name + "_overlap"] = float(ov.mean())
            out[name + "_jaccard"] = _neighbor_jaccard(nbr, adj, path, pe)
            if qw is not None:
                cont = _projector_at(qa, qw, ra, rw, path, pe, True)
                out[name + "_containment"] = float(cont.mean())
            if both_cl:
                c = clustering_agreement(clusters_a[ia][:, test], clusters_b[ib][:, test[pe]])
                out.update({name + "_" + key: value for key, value in c.items()})
            if both_h:
                h = truncated_heat(ha, hb[:, pe], va, vb, path)
                out.update({name + "_truncated_heat_" + tau: v for tau, v in h.items()})
            aa, bb = ae[ia], be[ib][:, pe]
            out[name + "_kernel"] = _kernel_cosine(aa, bb)
            out[name + "_displacement_kernel"] = _kernel_cosine(np.diff(aa, axis=0), np.diff(bb, axis=0))
            if details:
                details[name] = dict(
                    path=np.stack(path, axis=1).tolist(),
                    overlap=ov.tolist(),
                    rank_a=ra[ia].tolist(),
                    rank_b=rb[ib].tolist(),
                    energy_a=ea[ia].tolist(),
                    energy_b=eb[ib].tolist(),
                )
                if qw is not None:
                    details[name].update(containment=cont.tolist(), rank_b_wide=rw[ib].tolist())
        ia, ib = dtw
        x, y = bt[ib][:, pt], at[ia]
        cross = x.transpose(0, 2, 1) @ y
        rot = _rotation(cross.sum(0))
        aligned_train = x @ rot
        dot = (aligned_train * y).sum(axis=(1, 2))
        # A native B site has a single map even where DTW matches it multiple times.
        cov_by_site = np.zeros((len(bt), k, k))
        gram_by_site = np.zeros_like(cov_by_site)
        np.add.at(cov_by_site, ib, cross)
        np.add.at(gram_by_site, ib, x.transpose(0, 2, 1) @ x)
        scale = np.maximum(
            0, np.bincount(ib, weights=dot) / np.maximum(gram_by_site.trace(axis1=1, axis2=2), 1e-300)
        )[ib]
        linear = np.linalg.pinv(gram_by_site, rcond=1e-12, hermitian=True) @ cov_by_site
        shared = bb @ rot
        for name, fit in [
            ("rotation", shared),
            ("scale", shared * scale[:, None, None]),
            ("site_rotation", bb @ _rotation(cov_by_site)[ib]),
            ("site_linear", bb @ linear[ib]),
        ]:
            motion = _kinematics(aa, fit)
            out.update({name + "_" + key: v for key, v in motion.items()})
            out[name + "_kernel"] = _kernel_cosine(aa, fit)
            out[name + "_displacement_kernel"] = _kernel_cosine(np.diff(aa, axis=0), np.diff(fit, axis=0))
        return out

    details = {"neighbors": int(nbr.shape[-1]), "containment_modes": int(wide) if qw is not None else None}
    if both_h:
        details["truncated_heat_modes"] = int(nh)
    observed = score(np.arange(len(train)), np.arange(len(test)), details)
    result = dict(
        k=int(k),
        n_train=len(train),
        n_test=len(test),
        seed=int(seed),
        draws=int(draws),
        observed=observed,
        sites=details,
    )
    for name, within in [("free", False), ("within_class", True)]:
        null = [
            score(_perm(labels[train], rng, within), _perm(labels[test], rng, within), None)
            for _ in range(draws)
        ]
        result[name] = {}
        if not draws:
            continue
        for key, v in observed.items():
            # Explained = 1 - squared relative residual is the increasing statistic.
            if key.endswith("relative_residual") or v is None or any(x[key] is None for x in null):
                continue
            result[name][key] = calibrate(v, [x[key] for x in null])
    return result


HEAT_TIMES = (0.5, 1.0, 2.0)


def heat_sketch(walks, c, t, grid_size=10, n_vectors=12, seed=911, taus=HEAT_TIMES, tol=1e-9):
    """Compute selected rows of full exp(-tau L) applied to shared white-noise probes.

    Output shape is (time, common_depth, image, probe_draw). Same shape/seed and
    image ordering in A and B are essential. Select nearest native sites on a
    regular grid; compress/embed via the adjoint site selection. Exact projection
    off all depth-only states precedes propagation. Chebyshev expansion has a
    deterministic operator-norm tail bound <= tol on [0, 4*t + 1/min(c)].
    """
    c = np.asarray(c)
    ln = len(walks)
    if not (1 <= grid_size <= ln and n_vectors > 1):
        raise ValueError("Invalid grid size, operator parameters or number of sketch probes.")
    n = len(walks[0].u) if hasattr(walks[0], "u") else walks[0].shape[0]
    sites = np.rint(np.linspace(0, ln - 1, grid_size)).astype(int)
    rng = np.random.default_rng(seed)
    rhs = np.zeros((ln, n, n_vectors), dtype=np.float64)
    z = 2.0 * rng.integers(2, size=(grid_size, n, n_vectors), dtype=np.int8) - 1.0
    rhs[sites] = z - z.mean(axis=1, keepdims=True)
    return _heat_apply(walks, c, t, sites, rhs, taus, tol)


def _heat_apply(walks, c, t, sites, rhs, taus, tol):
    from scipy.special import ive

    taus = np.array(taus, dtype=float)
    if not (t >= 0 and np.all(c > 0) and np.all(taus > 0) and tol > 0):
        raise ValueError("Heat application requires positive scales and times and nonnegative coupling.")
    upper = 4 * t + 1.0 / min(c)  # each lazy stochastic site walk has spectrum in [0,1]

    def apply_scaled(x):
        h = np.stack([(v - w @ v) / scale for w, v, scale in zip(walks, x, c)])
        diff = t * (x[1:] - x[:-1])
        h[1:] += diff
        h[:-1] -= diff
        return (2.0 / upper) * h - x

    args = taus * upper / 2
    coeff = ive(0, args)
    mass = coeff.copy()
    result = coeff[:, None, None, None] * rhs[None, sites]
    previous = rhs
    current = apply_scaled(rhs)
    for j in range(1, 10000):
        coeff = 2 * ive(j, args)
        mass += coeff
        result += ((-1) ** j * coeff)[:, None, None, None] * current[None, sites]
        if max(1 - mass) < tol:
            result -= result.mean(axis=2, keepdims=True)
            return result.astype(np.float32)
        previous, current = current, 2 * apply_scaled(current) - previous
    raise RuntimeError("Heat expansion did not meet the absolute spectral error bound.")


def heat_agreement(a, b, taus=HEAT_TIMES):
    """Hutchinson Frobenius cosine with jackknife SE over shared independent sketch columns."""
    if a.shape != b.shape or a.ndim != 4 or len(taus) != a.shape[0]:
        raise ValueError("Heat sketches require identical times, grid, identities and random probes.")
    out = {}
    for tau, aa, bb in zip(taus, a, b):
        aa, bb = np.asarray(aa, dtype=float), np.asarray(bb, dtype=float)
        inner = np.stack(
            [(aa * aa).sum(axis=(0, 1)), (bb * bb).sum(axis=(0, 1)), (aa * bb).sum(axis=(0, 1))], axis=1
        )
        total = inner.sum(0)
        cosine = total[2] / np.sqrt(total[0] * total[1])
        leave = total[None, :] - inner
        jack = leave[:, 2] / np.sqrt(leave[:, 0] * leave[:, 1])
        out[str(float(tau))] = dict(
            cosine=float(np.clip(cosine, -1, 1)),
            mc_se=float(np.sqrt((len(jack) - 1) * np.mean((jack - jack.mean()) ** 2))),
            probes=len(jack),
        )
    return out


def selection_null(seed_rows, split_overlap, baseline="knn15"):
    """Calibrate maximized development composite using synchronized free relabellings.

    Each arm supplies a seed_calibration record from the same draws/identities/seed
    and one fixed within-network split-half overlap. Arm-specific thresholds, computed
    from the entire exchangeable set including the observed draw, are invariant
    to which draw is designated observed. Repeat the maximization on EVERY draw.
    """
    arms = sorted(seed_rows, key=lambda x: (x != baseline, x))
    if set(arms) != set(split_overlap):
        raise ValueError("Need both selection components for each eligible arm.")
    signature = {(r["draws"], r["seed"]) for r in seed_rows.values()}
    if len(signature) != 1:
        raise ValueError("Nulls need synchronized draws across arms.")
    composites = []
    for arm in arms:
        record = seed_rows[arm]
        scores = np.r_[record["observed"], record["free_draws"]]
        threshold = record["free"]["threshold95"]
        if threshold >= 1:
            raise ValueError("Calibration undefined for an affinity with null threshold one.")
        calibrated = np.maximum(0, (scores - threshold) / (1 - threshold))
        composites.append(0.5 * (calibrated + split_overlap[arm]))
    matrix = np.stack(composites)
    winners = np.argmax(matrix, axis=0)
    maxima = np.max(matrix, axis=0)
    return dict(
        winner=arms[winners[0]],
        selected_value=float(maxima[0]),
        selected_null=calibrate(maxima[0], maxima[1:]),
        composite={arm: float(row[0]) for arm, row in zip(arms, matrix)},
        null_winners={arm: int((winners[1:] == i).sum()) for i, arm in enumerate(arms)},
    )


def heat_banks(labels, per_class=2, seed=0):
    """Scored identities and source-column positions within them. A stratified fixed half is scored."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    _, heldout = _split(labels, rng)
    chosen = []
    for c in np.unique(labels):
        candidates = np.flatnonzero(labels[heldout] == c)
        if len(candidates) < per_class:
            raise ValueError("Class too small for the requested heat column bank.")
        chosen.extend(rng.choice(candidates, per_class, replace=False))
    return heldout, np.sort(chosen)


def heat_columns(walks, c, t, labels, *, grid_size=10, per_class=2, seed=0, taus=HEAT_TIMES, tol=1e-9):
    """Full heat columns for a held-out, stratified class sample, projected off depth-only states.

    Shape is (time, target common site, held-out image, sampled source image, source common site).
    The operators retain their full image set. Only their reported submatrices
    select held-out rows and columns. Two source identities per class (default)
    allow the within-class null to randomize both source and target.
    """
    ln, n = len(walks), len(labels)
    if not (1 <= grid_size <= ln and per_class >= 1):
        raise ValueError("Invalid number of sites or sources.")
    held, src = heat_banks(labels, per_class, seed)
    sites = np.rint(np.linspace(0, ln - 1, grid_size)).astype(int)
    out = np.empty((len(taus), grid_size, len(held), len(src), grid_size), dtype=np.float32)
    # One multiply per set of source sites; chunks bound working memory.
    for lo in range(0, len(src), 2):
        rows = held[src[lo : lo + 2]]
        h = len(rows)
        rhs = np.zeros((ln, n, h * grid_size))
        # Centre each point mass on its native slice. Projection commutes with L.
        for j, img in enumerate(rows):
            columns = j * grid_size + np.arange(grid_size)
            rhs[sites, :, columns] = -1.0 / n
            rhs[sites, img, columns] += 1
        block = _heat_apply(walks, np.asarray(c), t, sites, rhs, taus, tol)
        out[:, :, :, lo : lo + h, :] = block[:, :, held, :].reshape(
            len(taus), grid_size, len(held), h, grid_size
        )
    return out


def heat_column_null(a, b, labels, *, per_class=2, seed=0, draws=39, taus=HEAT_TIMES):
    """Simultaneously conjugate both image axes. Preserve the sampled source bank in each randomization.

    Expected column-sampled numerator and squared norms equal their full Frobenius
    counterparts after stratification weighting. Their normalized ratio is an
    estimate; the permutation p tests that exact finite-column statistic.
    """
    labels = np.asarray(labels)
    held, src = heat_banks(labels, per_class, seed)
    lab = labels[held]
    if a.shape != b.shape or a.ndim != 5 or a.shape[2:4] != (len(held), len(src)) or len(taus) != len(a):
        raise ValueError("Heat column arrays must use identical held-out ids, sampled columns and sites.")
    rest = np.setdiff1d(np.arange(len(held)), src)
    weights = np.array([np.sum(lab == lab[i]) / np.sum(lab[src] == lab[i]) for i in src])

    def summaries(perm):
        src_perm = np.searchsorted(src, perm[src])
        if np.any(src[src_perm] != perm[src]):
            raise ValueError("Permutation did not preserve sampled columns.")
        stats = []
        for ka, kb in zip(a, b):
            # Use broadcasted indices to gather source and target permutations in one operation.
            bp = kb[:, perm[:, None], src_perm[None, :], :]
            norm_a = np.einsum("dise,dise->s", ka, ka, dtype=np.float64)
            norm_b = np.einsum("dise,dise->s", bp, bp, dtype=np.float64)
            inner = np.einsum("dise,dise->s", ka, bp, dtype=np.float64)
            av, bv, ab = norm_a @ weights, norm_b @ weights, inner @ weights
            cosine = float(np.clip(ab / np.sqrt(av * bv), -1, 1))
            # Stratified finite-population delta-method SE for ratio of three estimated totals.
            influence = inner / np.sqrt(av * bv) - 0.5 * cosine * (norm_a / av + norm_b / bv)
            var = 0.0
            for label in np.unique(lab):
                mask = lab[src] == label
                m, n = int(mask.sum()), int((lab == label).sum())
                if 1 < m < n:
                    var += n * n * (1 - m / n) * np.var(influence[mask], ddof=1) / m
            stats.append((cosine, math.sqrt(var) if per_class > 1 else None))
        return stats

    observed = summaries(np.arange(len(held)))
    result = {str(float(tau)): dict(cosine=v, source_mc_se=se) for tau, (v, se) in zip(taus, observed)}
    rng = np.random.default_rng(seed)
    for key, within in [("free", False), ("within_class", True)]:
        null = []
        for _ in range(draws):
            p = np.arange(len(held))
            for group in (src, rest):
                p[group] = group[_perm(lab[group], rng, within)]
            null.append([v for v, _ in summaries(p)])
        for i, tau in enumerate(taus):
            result[str(float(tau))][key] = calibrate(observed[i][0], np.asarray(null)[:, i]) if draws else None
    return dict(
        times=result,
        heldout=len(held),
        source_images=len(src),
        source_ids=held[src].tolist(),
        sites=int(a.shape[1]),
        draws=int(draws),
        seed=int(seed),
    )


def joint_containment(a, b, ks=(4, 8, 16, 32, 64, 128, 256)):
    """Containment of split fits on identical held-out (site,image) states.

    The expected shared-permutation overlap is exact. If U and V are stacked
    orthobases, let G_U[l,m] = sum_{i,r} U[l,i,r] U[m,i,r]. Then, centering
    each slice, E ||U.T @ perm(V)||² = <G_U,G_V> / (N-1), with the SAME
    identity permutation on all sites. It retains the observed depth dependence.
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 3 or b.ndim != 3 or a.shape[:2] != b.shape[:2]:
        raise ValueError("Split containment requires common ordered sites and evaluation identities.")
    l, n = a.shape[:2]
    if n < 2:
        raise ValueError("Need at least two common evaluation identities.")

    def frame(x, k):
        x = np.asarray(x[:, :, :k], dtype=np.float64)
        x = x - x.mean(1, keepdims=True)
        u, s, _ = np.linalg.svd(x.reshape(l * n, k), full_matrices=False)
        rank = int((s > 1e-7 * s[0]).sum())
        q = u[:, :rank].reshape(l, n, rank)
        depth = q.reshape(l, n * rank) @ q.reshape(l, n * rank).T
        site_q, site_rank, energy = _basis(x, k)
        return q.reshape(l * n, rank), depth, site_q, site_rank, energy

    def directional(source, target):
        u, gu, us, ru, energy_u = source
        v, gv, vs, rv, energy_v = target
        ru_joint, rv_joint = u.shape[1], v.shape[1]

        def ratio(mass, r):
            return min(1.0, float(mass) / r) if r else None

        def adjust(s, ch):
            return (s - ch) / (1 - ch) if s is not None and ch < 1 - 1e-12 else None

        share = ratio(_square(u.T @ v), ru_joint)
        chance = ratio(float(np.sum(gu * gv)) / (n - 1), ru_joint)
        cross = us.transpose(0, 2, 1) @ vs
        mass = (cross * cross).sum(axis=(1, 2))
        shares = [ratio(x, int(rank)) for x, rank in zip(mass, ru)]
        chances = (rv / (n - 1)).tolist()
        return dict(
            joint=share,
            chance=chance,
            excess=adjust(share, chance),
            rank_source=ru_joint,
            rank_target=rv_joint,
            per_site=shares,
            per_site_chance=chances,
            per_site_excess=[adjust(s, c) for s, c in zip(shares, chances)],
            per_site_rank_source=ru.tolist(),
            per_site_rank_target=rv.tolist(),
            per_site_energy_source=energy_u.tolist(),
            per_site_energy_target=energy_v.tolist(),
        )

    ks = [int(k) for k in ks if 0 < k <= min(a.shape[-1], b.shape[-1])]
    needed = set(ks) | {2 * k + 10 for k in ks}
    aa = {k: frame(a, k) for k in needed if k <= a.shape[-1]}
    bb = {k: frame(b, k) for k in needed if k <= b.shape[-1]}
    result = {}
    for k in ks:
        wide = 2 * k + 10
        result[str(k)] = dict(
            a_in_b=directional(aa[k], bb[k]),
            b_in_a=directional(bb[k], aa[k]),
            wide_k=wide,
            a_in_wide_b=directional(aa[k], bb[wide]) if wide in bb else None,
            b_in_wide_a=directional(bb[k], aa[wide]) if wide in aa else None,
        )
    return result
