"""All-site geometry comparison for the published Mono probes."""
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr

from ends.metrics import matches
from mono.geometry import NEIGHBOURS, Ranked, bootstrap_counts, fixed_pairs, rise

MEASURES = ("cka", "cka_debiased", "rsa", "nn_overlap", "spectral_rsa")


def centered_unit(gram, debiased=False):
    """Frobenius-normalized Gram, with ordinary or unbiased-HSIC centering."""
    gram = gram.copy()
    n = len(gram)
    if debiased:
        np.fill_diagonal(gram, 0)
    sums = gram.sum(0)
    divisor = n - 2 if debiased else n
    means = sums / divisor
    offset = means.sum() / (n - 1 if debiased else n)
    gram -= means[:, None]
    gram -= means[None, :]
    gram += offset
    if debiased:
        np.fill_diagonal(gram, 0)
    return gram / np.linalg.norm(gram)


def alignment(grams, debiased=False):
    # Same centered-Gram product as xp.stage_compare_pre, with NumPy for CPU
    # and the original feature scales restored before centering.
    rows = np.empty((len(grams), grams[0].size))
    for i, gram in enumerate(grams):
        rows[i] = centered_unit(gram, debiased).ravel()
    return rows @ rows.T


def restore_dot(cosines, norms, take=None):
    if take is not None:
        cosines, norms = cosines[np.ix_(take, take)], norms[take]
    return np.asarray(cosines, dtype=float) * norms[:, None] * norms[None, :]


def bootstrap_cka(grams, target, counts):
    """Exact Gram CKA on indexed bootstrap probes, via their frequency counts."""
    n = len(counts)
    columns = []
    for gram in grams:
        row_sums = gram @ counts
        # The bootstrap can repeat an image. Hollowing removes the positional
        # diagonal, retaining comparisons between distinct copies of an image.
        diagonal = gram.diagonal()
        hollow_sums = row_sums - diagonal[:, None]
        columns.append((row_sums, hollow_sums, diagonal))

    def products(i, j):
        a, a0, da = columns[i]
        b, b0, db = columns[j]
        raw = np.sum(counts * ((grams[i] * grams[j]) @ counts), axis=0)
        total_a, total_b = np.sum(counts * a, axis=0), np.sum(counts * b, axis=0)
        biased = raw - 2 * np.sum(counts * a * b, axis=0) / n + total_a * total_b / n**2
        total_a0, total_b0 = np.sum(counts * a0, axis=0), np.sum(counts * b0, axis=0)
        unbiased = (raw - (da * db) @ counts - 2 * np.sum(counts * a0 * b0, axis=0) / (n - 2)
                    + total_a0 * total_b0 / ((n - 1) * (n - 2)))
        return np.stack((biased, unbiased))

    target_self = products(target, target)
    return np.stack([products(i, target) / np.sqrt(products(i, i) * target_self)
                     for i in range(target + 1)], axis=-1)


def rank_matrix(distances):
    weights = np.ones(distances.shape[1])
    rows = np.stack([Ranked(row).standardize(weights) for row in distances])
    return np.clip(rows @ rows.T, -1, 1)


def bootstrap_rsa(distances, pairs, counts):
    ranked = [Ranked(row) for row in distances[:-1]]
    trials = []
    for count in counts.T:
        weights = count[pairs[0]] * count[pairs[1]]
        target = weights * ranked[-1].standardize(weights)
        trials.append([r.standardize(weights) @ target for r in ranked])
    return np.clip(trials, -1, 1)


def spectral_distances(frames, chain, labels, pairs):
    frames = frames.astype(float)
    k = chain["K"]["32"]
    weights = np.exp(-np.asarray(chain["eigenvalues"][:k]))
    rows = []
    for frame in frames[:, :, :k]:
        delta = (frame[pairs[0]] - frame[pairs[1]]) * weights
        rows.append(np.einsum("ij,ij->i", delta, delta))
    return np.stack([*rows, labels[pairs[0]] != labels[pairs[1]]])


def neighbour_comparison(neighbours, labels):
    native = len(neighbours)
    matrix = np.eye(native + 1)
    for i, j in combinations(range(native), 2):
        matrix[i, j] = matrix[j, i] = matches(neighbours[i], neighbours[j]).mean() / NEIGHBOURS
    sizes = np.bincount(labels)[labels]
    for i, nn in enumerate(neighbours):
        matrix[i, -1] = matrix[-1, i] = np.mean(np.sum(labels[nn] == labels[:, None], axis=1) / (sizes - 1))
    overlap = np.stack([matches(nn, neighbours[-1]) for nn in neighbours]) / NEIGHBOURS
    return matrix, overlap


def comparison_summary(sites, matrices, trials):
    target = sites.index("logits")
    names = sites[:target + 1]
    progress = {}
    for measure in MEASURES:
        curve = matrices[measure][:target + 1, target]
        draws = trials[measure]
        progress[measure] = dict(
            similarity_to_logits=curve.tolist(),
            native_rise=rise(1 - curve[1:], names[1:], 1 - draws[:, 1:]),
            with_pixels_rise=rise(1 - curve, names, 1 - draws),
        )
    upper = np.triu_indices(len(sites), 1)
    agreement = spearmanr(np.stack([matrices[measure][upper] for measure in MEASURES]), axis=1).statistic
    return dict(sites=sites, logits_index=target, measures=list(MEASURES),
                bootstrap_draws=len(trials["cka"]), progress=progress, matrix_spearman=agreement.tolist())


def compare(inputs, raw, chain, frames, seed):
    sites, labels = inputs.sites, inputs.labels
    n = len(labels)
    rng = np.random.default_rng(seed)
    pairs = fixed_pairs(n, rng)
    np.testing.assert_array_equal(pairs, raw["progress/pairs"])
    counts = np.array(list(bootstrap_counts(n, rng)), dtype=float).T
    layer_cosines, norms, take = inputs.layer_dot_sources
    one_hot = labels[:, None] == labels[None, :]
    grams = [inputs.pixel_dot, *(restore_dot(g, d, take) for g, d in zip(layer_cosines, norms, strict=True)),
             one_hot.astype(float)]
    rsa_distances = np.vstack([raw["progress/dissimilarities"], ~one_hot[pairs]])
    spectral = spectral_distances(frames, chain, labels, pairs)
    nn_matrix, query_overlap = neighbour_comparison(raw["progress/neighbours"], labels)
    matrices = dict(cka=alignment(grams), cka_debiased=alignment(grams, debiased=True),
                    rsa=rank_matrix(rsa_distances), nn_overlap=nn_matrix, spectral_rsa=rank_matrix(spectral))
    cka, debiased = bootstrap_cka(grams, sites.index("logits"), counts)
    trials = dict(cka=cka, cka_debiased=debiased, rsa=bootstrap_rsa(rsa_distances, pairs, counts),
                  nn_overlap=counts.T @ query_overlap.T / n, spectral_rsa=bootstrap_rsa(spectral, pairs, counts))
    arrays = dict(sites=sites, **matrices, **{f"bootstrap_{key}": values for key, values in trials.items()})
    return arrays, comparison_summary(sites, matrices, trials)


def known_answers():
    rng = np.random.default_rng(183)
    x, y = rng.standard_normal((150, 750)), rng.standard_normal((150, 750))
    q, _ = np.linalg.qr(rng.standard_normal((12, 12)))
    a = x[:, :12] + 5
    b = 3 * a @ q - 2
    ga, gb = a @ a.T, b @ b.T
    ac = a - a.mean(0)
    norms = np.linalg.norm(ac, axis=1)
    cosine = (ac / norms[:, None]) @ (ac / norms[:, None]).T
    take = np.arange(0, len(a), 3)
    np.testing.assert_allclose(restore_dot(cosine, norms, take), ac[take] @ ac[take].T, atol=1e-12)
    for debiased in (False, True):
        np.testing.assert_allclose(alignment([ga, gb], debiased), 1, atol=1e-10, rtol=0)
    gx, gy = x @ x.T, y @ y.T
    assert alignment([gx, gy])[0, 1] > .75
    assert abs(alignment([gx, gy], debiased=True)[0, 1]) < .025
    take = rng.integers(len(x), size=len(x))
    counts = np.bincount(take, minlength=len(x))[:, None]
    result = bootstrap_cka([gx, gy], 1, counts)[:, 0, 0]
    sampled = [g[np.ix_(take, take)] for g in (gx, gy)]
    np.testing.assert_allclose(result, [alignment(sampled, u)[0, 1] for u in (False, True)], atol=1e-11)
