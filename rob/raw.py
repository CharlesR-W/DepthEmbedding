"""Raw activation comparisons, on prespecified fractional-depth matches.

CCA retains 99% of training variance on each side. Its training value is standard
SVCCA. The held-out score is the pooled cosine of matched, whitened canonical
coordinates; pooled scoring is invariant to rotations of tied canonical pairs.
Procrustes uses the identifiable partial isometry between training spans. Its
cosine denominator includes the full held-out energy, including unseen directions.
"""

import numpy as np
from scipy.stats import rankdata
from rob.metrics import fractional_path, calibrate, clustering_agreement, _perm


def _cos(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= 0:
        raise ValueError("Raw comparison has zero variance")
    return float(np.clip(np.vdot(a, b).real / denom, -1, 1))


def spherical_kmeans(ctrain, ceval, clusters=12, seed=0, starts=6, iterations=100):
    """Lloyd iterations for unit activation vectors using their Gram matrix.

    Centroid directions are sums of assigned unit rows divided by their norms.
    An empty cluster is reseeded at the worst-represented non-singleton member.
    Initial centers are drawn with k-means++ squared chord distance.
    """
    c = np.asarray(ctrain, dtype=np.float64)
    n = len(c)
    if not 1 <= clusters <= n:
        raise ValueError("Cluster count outside the number of training examples")
    rng = np.random.default_rng(seed)
    best, best_score = None, -np.inf
    for _ in range(starts):
        seeds = [rng.integers(n)]
        distance = (1 - c[:, seeds[0]]).clip(min=0)
        for _ in range(1, clusters):
            distance[seeds] = 0
            chosen = (
                rng.choice(n, p=distance / distance.sum())
                if distance.sum() > 0
                else rng.choice(np.setdiff1d(np.arange(n), seeds))
            )
            seeds.append(chosen)
            distance = np.minimum(distance, (1 - c[:, chosen]).clip(min=0))
        lab = c[:, seeds].argmax(1)
        sim = c[:, seeds].max(1)
        for _ in range(iterations):
            counts = np.bincount(lab, minlength=clusters)
            for j in np.where(counts == 0)[0]:
                ix = np.argmin(np.where(counts[lab] > 1, sim, np.inf))
                counts[lab[ix]] -= 1
                lab[ix] = j
                counts[j] = 1
            sums = np.eye(clusters)[lab]
            dots = c @ sums
            lengths = np.sqrt(np.maximum((sums * dots).sum(0), 0)).clip(min=1e-12)
            sim_all = dots / lengths
            new = sim_all.argmax(1)
            sim = sim_all[np.arange(n), new]
            if np.array_equal(lab, new):
                break
            lab = new
        score = sim.mean()
        if score > best_score:
            best_score, best = score, sums / lengths
    return (ceval @ best).argmax(1)


def _site(cosine, radii, train, test, seed):
    idx = np.r_[train, test]
    g = np.asarray(cosine[np.ix_(idx, idx)], dtype="f8") * radii[idx, None] * radii[None, idx]
    n = len(train)
    mean = g[:, :n].mean(1)
    g -= mean[None, :] + mean[:, None] - mean[:n].mean()
    radius = np.sqrt(np.maximum(np.diag(g), 0)).clip(min=1e-12)
    cos = np.clip(g / radius[:, None] / radius[None, :], -1, 1)
    d, u = np.linalg.eigh(g[:n, :n])
    d, u = d[::-1], u[:, ::-1]
    # Inputs were stored as float32 cosines. Reject its numerical noise space.
    keep = d > max(1e-7 * d[0], np.finfo(float).eps)
    d, u = d[keep], u[:, keep]
    if not len(d):
        raise ValueError("Raw activation has no nonconstant component")
    r = np.searchsorted(np.cumsum(d), 0.99 * d.sum()) + 1
    s = np.sqrt(d)
    ev = (g[n:, :n] @ u) / s
    wh = ev[:, :r] / s[:r]
    cq = cos[n:, n:].copy()
    np.fill_diagonal(cq, -np.inf)
    k = min(15, len(test) - 1)
    nearest = np.argpartition(-cq, k - 1, axis=1)[:, :k]
    mask = np.zeros(cq.shape, dtype=bool)
    np.put_along_axis(mask, nearest, True, axis=1)
    tri = np.triu_indices(len(test), 1)
    ranks = np.zeros_like(cq)
    ranks[tri] = rankdata(cq[tri])
    ranks += ranks.T
    ranks[~np.eye(len(test), dtype=bool)] -= ranks[tri].mean()
    ge = g[n:, n:]
    gm = ge.mean(1)
    aligned = ge - gm[:, None] - gm[None, :] + gm.mean()
    from rob.qdg import cluster as qdg_cluster

    return dict(
        qdg=qdg_cluster(cos[:n, :n], cos[n:, :n], 12)[1],
        u=u,
        s=s,
        e=ev,
        r=int(r),
        wh=wh - wh.mean(0),
        ranks=ranks,
        k=k,
        nn=mask,
        ge=aligned,
        energy=float(ge.trace()),
        cluster=spherical_kmeans(cos[:n, :n], cos[n:, :n], seed=seed),
    )


def _cross(a, b, pt, pe):
    # Within-bank permutations do not alter PCA or marginal clustering. Refitting
    # both learned cross-bank maps requires the newly paired training observations.
    it = np.ix_(pe, pe)
    common = a["u"].T @ b["u"][pt]
    ca, cca_s, cbt = np.linalg.svd(common[: a["r"], : b["r"]], full_matrices=False)
    cca_held = _cos(a["wh"] @ ca, b["wh"][pe] @ cbt.T)
    pa, sv, pbt = np.linalg.svd(common * a["s"][:, None] * b["s"][None, :], full_matrices=False)
    ident = sv > sv[0] * 1e-7
    score = np.vdot(a["e"] @ pa[:, ident], b["e"][pe] @ pbt[ident].T) / np.sqrt(a["energy"] * b["energy"])
    shared = (a["nn"] & b["nn"][it]).sum(1)
    cl = clustering_agreement(a["cluster"], b["cluster"][pe])
    return dict(
        knn_overlap=float((shared / a["k"]).mean()),
        knn_jaccard=float((shared / (2 * a["k"] - shared)).mean()),
        cka=_cos(a["ge"], b["ge"][it]),
        rsa=_cos(a["ranks"], b["ranks"][it]),
        svcca_train=float(cca_s.mean()),
        svcca_heldout=cca_held,
        procrustes=float(np.clip(score, -1, 1)),
        **{f"spherical_{k}": v for k, v in cl.items()},
    )


def raw_suite(a, b, *, per_class=20, draws=39, seed=6471):
    """Same-image held-out raw measures with one permuted correspondence across sites.

    Fixed balanced samples drawn from the 2,000 fitting images (raw comparisons
    require no held-out augmentation). Provide matching load_inputs dictionaries.
    """
    np.testing.assert_array_equal(a["ids"], b["ids"])
    np.testing.assert_array_equal(a["labels"], b["labels"])
    labels = np.asarray(a["labels"][:2000])
    rng = np.random.default_rng(seed)
    parts = [
        rng.choice(np.flatnonzero(labels == c), size=2 * per_class, replace=False) for c in np.unique(labels)
    ]
    train = np.sort(np.concatenate([x[:per_class] for x in parts]))
    test = np.sort(np.concatenate([x[per_class:] for x in parts]))

    def sites(x):
        return [_site(g, r, train, test, seed) for g, r in zip(x["grams"], x["norms"], strict=True)]

    sa, sb = sites(a), sites(b)
    ia, ib = fractional_path(len(sa), len(sb))

    def measure(pt, pe):
        rows = [_cross(sa[i], sb[j], pt, pe) for i, j in zip(ia, ib)]
        return rows, {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}

    rows, obs = measure(np.arange(len(train)), np.arange(len(test)))
    nulls = {}
    for scheme in ("free", "within"):
        null = []
        for _ in range(draws):
            pt = _perm(labels[train], rng, scheme == "within")
            pe = _perm(labels[test], rng, scheme == "within")
            null.append(measure(pt, pe)[1])
        nulls[scheme] = {key: calibrate(value, [x[key] for x in null]) for key, value in obs.items()}
    from rob.qdg import calibrated_agreement

    qdg = {
        key: calibrated_agreement(
            np.stack([row["qdg"] for row in sites]),
            np.stack([row["cluster"] for row in sites]),
            np.arange(len(test)),
            labels[test],
            draws,
        )
        for key, sites in [("reference", sa), ("comparison", sb)]
    }
    return dict(
        qdg=qdg,
        train_ids=np.asarray(a["ids"])[train].tolist(),
        evaluation_ids=np.asarray(a["ids"])[test].tolist(),
        draws=draws,
        path=np.stack((ia, ib), axis=1).tolist(),
        by_site=rows,
        mean=obs,
        null=nulls,
        svcca_rank_a=[site["r"] for site in sa],
        svcca_rank_b=[site["r"] for site in sb],
    )
