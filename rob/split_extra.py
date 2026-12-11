"""Permutation supplement for frozen within-network split fits on common held-out identities."""

from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from rob import metrics
from rob.inputs import N_PROBE, _probe
from rob.runner import file


def _frame(x, k):
    # The rank tolerance and per-site centering match metrics.joint_containment.
    x = np.asarray(x[:, :, :k], dtype=float)
    l, n, _ = x.shape
    centered = x - x.mean(axis=1, keepdims=True)
    u, s, _ = np.linalg.svd(centered.reshape(l * n, k), full_matrices=False)
    keep = s > 1e-7 * s[0]
    return np.ascontiguousarray(u[:, keep].reshape(l, n, -1))


def split_null(a, b, ca, cb, labels, *, k=16, draws=39, seed=0):
    """Permute B once per draw, shared across sites, containment directions and partitions.

    All fitted operators and centroids belong to separate discovery banks. Evaluation
    identities enter only the direction-free norms, orthobases and fixed-depth scores.
    Orthobases commute with row permutations up to orthogonal change of basis.
    """
    labels = np.asarray(labels)
    if (
        a.shape[:2] != b.shape[:2]
        or a.shape[1] != len(labels)
        or ca.shape != cb.shape
        or ca.shape != a.shape[:2]
    ):
        raise ValueError("Both split fits need the same ordered evaluation identities and sites.")
    if min(a.shape[-1], b.shape[-1]) < k:
        raise ValueError("The requested headline subspace is unavailable.")
    wide = 2 * k + 10
    frames = {
        name: {r: _frame(x, r) for r in (k, wide) if r <= x.shape[-1]} for name, x in (("a", a), ("b", b))
    }
    ranks = {name: {str(r): int(q.shape[2]) for r, q in bank.items()} for name, bank in frames.items()}

    def score(perm):
        qa = {r: q.reshape(-1, q.shape[-1]) for r, q in frames["a"].items() if q.shape[-1]}
        qb = {r: q[:, perm].reshape(-1, q.shape[-1]) for r, q in frames["b"].items() if q.shape[-1]}

        def mass(r, s):
            if r not in frames["a"] or s not in frames["b"]:
                return None
            return metrics._square(qa[r].T @ qb[s]) if r in qa and s in qb else 0.0

        shared = mass(k, k)

        def fraction(value, rank):
            return min(1.0, value / rank) if value is not None and rank else None

        ra, rb = ranks["a"][str(k)], ranks["b"][str(k)]
        joint = {
            "a_in_b": fraction(shared, ra),
            "b_in_a": fraction(shared, rb),
            "a_in_wide_b": fraction(mass(k, wide), ra),
            "b_in_wide_a": fraction(mass(wide, k), rb),
        }
        return joint, metrics.clustering_agreement(ca, cb[:, perm])

    obs = score(np.arange(len(labels)))
    out = {
        "k": k,
        "wide_k": wide,
        "ranks": ranks,
        "images": len(labels),
        "sites": a.shape[0],
        "draws": draws,
        "seed": seed,
        "joint": {"observed": obs[0]},
        "clusters": {"observed": obs[1]},
    }
    rng = np.random.default_rng(seed)
    for name, within in (("free", False), ("within_class", True)):
        null = [score(metrics._perm(labels, rng, within)) for _ in range(draws)]
        for j, key in enumerate(("joint", "clusters")):
            out[key][name] = {
                m: metrics.calibrate(v, [row[j][m] for row in null]) if v is not None else None
                for m, v in obs[j].items()
            }
    return out


def run(base, net, probe, aff):
    """Load the two saved half-fits, assign their independently fitted clusters, score the same 400 IDs."""
    ids, labels = _probe(probe, augment=True)
    with threadpool_limits(limits=1):
        embeddings, partitions = [], []
        for bank in ("half0", "half1"):
            with np.load(file(Path(base), net, probe, aff, bank)) as fit:
                x = fit["extended"]
                rank = min(24, x.shape[-1])
                partition, _ = metrics.fit_clusters(
                    fit["vecs"][:, :, :rank], x[:, :, :rank], fit["vals"][:rank], float(fit["t"]), draws=0
                )
                embeddings.append(x)
                partitions.append(partition)
        out = split_null(*embeddings, *partitions, labels[N_PROBE:])
    out.update(
        net=net,
        probe=probe,
        affinity=aff,
        evaluation_ids=ids[N_PROBE:].tolist(),
        method="split_half_fixed_depth_permutation",
        cluster_count=12,
        cluster_spatial_modes=[min(24, x.shape[-1]) for x in embeddings],
    )
    return out
