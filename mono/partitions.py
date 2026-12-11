"""Image partitions, comparisons, and the identical-walk control."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.metrics.cluster import contingency_matrix

from mono.geometry import joint
import spacetime as st

KS = (5, 10, 20, 40)
BATCHES = 10
STARTS = 20
FLOOR_DRAWS = 20
BATCH_SEEDS = (37184, 81007, 11945, 72496, 39550, 24789, 28351, 96417, 47283, 12567)

REFERENCES = {
    "full@ends": ("full",),
    "stem-logits": ("full", "full@ends"),
    "full+pix@ends": ("full+pix",),
    "pix-logits": ("full+pix", "full+pix@ends"),
    "stem-labels": ("full/labels", "full"),
    "pix-labels": ("full+pix/labels", "full+pix"),
}
FULL_CHAINS = ("full", "full+pix", "full/labels", "full+pix/labels")
SINGLES = ("pixels", "stem", "logits", "labels")


def image_rows(frames):
    """Euclidean squared distance here is the mean squared distance across sites."""
    sites, n, k = frames.shape
    return np.ascontiguousarray(frames.transpose(1, 0, 2).reshape(n, sites * k) / np.sqrt(sites))


def fit_labels(x, truth, k, seed, restarts):
    nclass = len(np.unique(truth))
    if k < nclass:
        # Identical images in a class should stay together even at a Voronoi tie.
        _, inds, counts = np.unique(truth, return_index=True, return_counts=True)
        method = KMeans(n_clusters=k, n_init=restarts, random_state=seed, tol=1e-6)
        method.fit(x[inds], sample_weight=counts)
        return method.labels_[truth], float(method.inertia_)
    partition = truth.copy()
    rng = np.random.default_rng(seed)
    # k-means++ has zero residual mass after placing one centroid per class.
    # Complete the partition with tied zero-distance splits of arbitrary members.
    for j in range(nclass, k):
        counts = np.bincount(partition)
        pool = np.flatnonzero(counts[partition] > 1)
        partition[rng.choice(pool)] = j
    return partition, 0.


def fit_once(x, k, seed, starts=STARTS, exact_labels=None):
    if exact_labels is not None:
        return fit_labels(x, exact_labels, k, seed, starts)
    method = KMeans(n_clusters=k, n_init=starts, random_state=seed, tol=1e-6,
                    max_iter=300, algorithm="lloyd")
    labels = method.fit_predict(x)
    assert len(np.unique(labels)) == k, (k, len(np.unique(labels)))
    return labels, float(method.inertia_)


def distribution(values):
    return dict(mean=float(np.mean(values)), min=float(np.min(values)), max=float(np.max(values)),
                draws=len(values), interval_90=np.percentile(values, [5, 95]).tolist())


@dataclass
class Partition:
    assignments: np.ndarray
    inertia: list
    restart: dict

    @property
    def first(self):
        return self.assignments[0]


def batches(x, k, salt=0, exact_labels=None, seeds=BATCH_SEEDS):
    # One scale per construction improves float32 arithmetic without changing
    # distances relatively. Report inertia back in the original units.
    scale = np.sqrt(len(x))
    fast = np.ascontiguousarray(x * scale, dtype=np.float32)
    runs = [fit_once(fast, k, seed + salt, exact_labels=exact_labels) for seed in seeds]
    y = np.stack([r[0] for r in runs]).astype(np.uint8)
    inertia = [r[1] / scale ** 2 for r in runs]
    agreement = distribution([adjusted_rand_score(y[a], y[b]) for a, b in combinations(range(len(y)), 2)])
    return Partition(y, inertia, agreement)


def scores(candidate, reference):
    return dict(ari=float(adjusted_rand_score(candidate, reference)),
                ami=float(adjusted_mutual_info_score(candidate, reference)))


def compare(candidate, reference, floor=False, seed=1705):
    out = dict(**scores(candidate.first, reference.first), restart_candidate=candidate.restart,
               restart_reference=reference.restart)
    if floor:
        rng = np.random.default_rng(seed)
        random = [scores(rng.permutation(candidate.first), reference.first) for _ in range(FLOOR_DRAWS)]
        out["shuffled"] = {metric: distribution([row[metric] for row in random]) for metric in ("ari", "ami")}
    return out


def matched(candidate, reference):
    left, right = np.unique(candidate), np.unique(reference)
    counts = contingency_matrix(candidate, reference)
    row, col = linear_sum_assignment(counts, maximize=True)
    remap = dict(zip(left[row].tolist(), right[col].tolist(), strict=True))
    free = iter(sorted(set(left.tolist()) - set(remap.values())))
    for number in left:
        if int(number) not in remap:
            remap[int(number)] = next(free)
    return np.asarray([remap[int(i)] for i in candidate], dtype=np.uint8)


def moved(candidate, reference):
    different = candidate != reference
    table = contingency_matrix(candidate, reference)
    if not np.any(different):
        return dict(matched_share=1., largest_unmatched_cell=None)
    pairs, counts = np.unique(np.stack([candidate[different], reference[different]], axis=1),
                              axis=0, return_counts=True)
    a, b = pairs[np.argmax(counts)]
    idx = np.flatnonzero((candidate == a) & (reference == b))
    return dict(matched_share=float(np.mean(~different)),
                largest_unmatched_cell=dict(candidate=int(a), reference=int(b), count=len(idx), images=idx.tolist()),
                contingency=table.tolist())


def typical(rows, labels):
    result = {}
    for i in np.unique(labels):
        members = np.flatnonzero(labels == i)
        x = rows[members]
        distances = np.sum((x - x.mean(0)) ** 2, axis=1)
        result[str(i)] = members[np.argsort(distances, kind="stable")[:16]].tolist()
    return result


def layer_partitions(chain, k, dimension):
    frames = chain.weighted(dimension)
    labels = np.stack([fit_once(np.ascontiguousarray(f * np.sqrt(len(f)), dtype=np.float32), k, 2017 + i)[0]
                       for i, f in enumerate(frames)])
    return labels, dict(sites=chain.sites,
                        ari_to_first=[float(adjusted_rand_score(y, labels[0])) for y in labels],
                        ari_to_last=[float(adjusted_rand_score(y, labels[-1])) for y in labels])


def squared_distances(x):
    norm = np.einsum("ij,ij->i", x, x)
    return np.maximum(norm[:, None] + norm[None, :] - 2 * x @ x.T, 0.)


def positive_control(stem, length):
    # The strong coupling in ends/compute.py puts depth-varying products above
    # the full retained spatial band. Reuse the construction at K=32.
    h = (1 - stem.lam[1:]) / stem.unit
    chains = {}
    for count in (2, length):
        tau = st.temporal_eigs(count, 1.)[1]
        coupling = 1.1 * (h[40] - h[0]) / tau
        chains[count] = joint([stem] * count, dims=(32,), coupling=coupling)
    full, two = (chains[count] for count in (length, 2))
    assert full.cutoffs[32] == two.cutoffs[32]
    k_used = full.cutoffs[32]
    x, y = (image_rows(c.weighted(32)) for c in (full, two))
    dx, dy = squared_distances(x), squared_distances(y)
    factor = float(length / 2)
    rel = float(np.max(np.abs(dy - factor * dx)) / dy.max())
    energy_errors = [float(np.max(np.abs(c.values[:k_used] - h[:k_used]))) for c in (full, two)]
    depth_errors = [float(np.max(np.abs(f.frames[:, :, :k_used] - f.frames[:1, :, :k_used]))) for f in (full, two)]
    independent = np.min([h[0] + st.temporal_eigs(len(c.sites), c.t)[1] for c in (full, two)])
    assert rel < 1e-8 and max(energy_errors) < 1e-8 and max(depth_errors) < 1e-8 and independent > h[k_used - 1], (
        rel, energy_errors, depth_errors, independent)
    # Rotate both independently solved, proportional geometries into the same
    # basis so identical k-means seeds can select the same starting images.
    basis = stem.vec[:, 1:k_used + 1] * np.exp(-h[:k_used])
    xy = []
    for chain in (full, two):
        frame = chain.weighted(32)[0] * np.sqrt(len(chain.sites))
        xy.append(frame @ orthogonal_procrustes(frame, basis)[0])
    results = {}
    for k in KS:
        a, b = (batches(rows, k) for rows in xy)
        paired = [adjusted_rand_score(i, j) for i, j in zip(a.assignments, b.assignments, strict=True)]
        values = [adjusted_rand_score(a.assignments[i], b.assignments[j])
                  for i, j in combinations(range(BATCHES), 2)]
        results[str(k)] = dict(paired_seed_ari=distribution(paired), independent_full_vs_two_ari=distribution(values),
                               restart_full=a.restart, restart_two=b.restart)
        assert min(paired) == 1., results[str(k)]
    return dict(passed=True, expected_two_over_full_distance_ratio=factor, relative_distance_max_error=rel,
                maximum_eigenvalue_error=energy_errors, maximum_depth_frame_error=depth_errors,
                first_depth_varying_energy=float(independent), last_retained_energy=float(h[k_used - 1]),
                chains={"full": full.metadata(), "two": two.metadata()}, comparison=results)
