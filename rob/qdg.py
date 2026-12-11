"""Michaud et al., NeurIPS 2023 §5 and Appendix C.1, applied to activations.

Reproduce the authors' precomputed angular affinity, normalized spectral embedding,
k-means labelling, 30 restarts and seed zero. Extend a fitted half to new images
using the associated random-walk eigenfunctions and frozen k-means centers.
"""

from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.manifold import spectral_embedding

from rob.inputs import load_inputs, recenter_site
from rob.runner import halves


def cluster(cosine, cross, k):
    affinity = 1 - np.arccos(np.clip(np.asarray(cosine, dtype=float), -1, 1)) / np.pi
    rng = np.random.RandomState(0)
    f = spectral_embedding(affinity, n_components=k, random_state=rng, drop_first=False, eigen_tol="auto")
    km = KMeans(n_clusters=k, n_init=30, random_state=rng).fit(f)
    if cross is None:
        return km.labels_, None
    # scipy's normalized Laplacian, used by sklearn, excludes the diagonal.
    np.fill_diagonal(affinity, 0.0)
    degree = affinity.sum(1)
    eig = np.sum(f * (affinity @ f), axis=0) / np.sum(degree[:, None] * f * f, axis=0)
    if np.min(np.abs(eig)) < 1e-10:
        raise ValueError("QDG out-of-sample extension encountered a zero eigenvalue")
    w = 1 - np.arccos(np.clip(cross, -1, 1)) / np.pi
    placed = (w @ f) / w.sum(1, keepdims=True) / eig
    return km.labels_, km.predict(placed)


def location(base, net, probe, bank, k):
    return Path(base) / "qdg" / net / probe / f"{bank}_{k}.npz"


def prepare(base, net, probe):
    a = load_inputs(net, probe, augment=True)
    ev = np.arange(2000, 2400)
    groups = halves(a["labels"])
    for bank, train in [("full", np.arange(2000)), ("half0", groups[0]), ("half1", groups[1])]:
        for k in (10, 12) if bank == "full" else (12,):
            labels = []
            held = []
            for g, r in zip(a["grams"], a["norms"]):
                if bank == "full":
                    c, x = g[:2000, :2000], None
                else:
                    c, x = recenter_site(g, r, train, ev)
                lab, oos = cluster(c, x, k)
                labels.append(lab)
                if oos is not None:
                    held.append(oos)
            p = location(base, net, probe, bank, k)
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                p,
                native=np.array(labels, dtype="i2"),
                held=np.array(held, dtype="i2"),
                train_ids=a["ids"][train],
                held_ids=a["ids"][ev] if held else [],
            )
    return dict(sites=len(a["sites"]), fit_images=2000, evaluation_images=400)


def load_labels(base, net, probe, bank, k=12):
    with np.load(location(base, net, probe, bank, k)) as z:
        a, b = z["native"], z["held"]
        return a, b if len(b) else None


def agreement(qdg_labels, slate_labels, images):
    if np.shape(qdg_labels) != np.shape(slate_labels):
        raise ValueError("Both partitions need the same site and image axes")
    ari = []
    iou = []
    per_match = []
    for x, y in zip(qdg_labels[:, images], slate_labels[:, images]):
        _, a = np.unique(x, return_inverse=True)
        _, b = np.unique(y, return_inverse=True)
        m = int(max(b)) + 1
        table = np.bincount(a * m + b, minlength=(int(max(a)) + 1) * m).reshape(-1, m)
        union = table.sum(1)[:, None] + table.sum(0)[None, :] - table
        j = table / union
        ri, ci = linear_sum_assignment(j, maximize=True)
        vals = j[ri, ci].tolist() + [0.0] * abs(j.shape[0] - j.shape[1])
        per_match.append(vals)
        iou.append(float(np.mean(vals)))
        choose = lambda z: (z * (z - 1) / 2).sum()
        pairs = choose(table)
        r = choose(table.sum(1))
        c = choose(table.sum(0))
        expected = r * c / (len(x) * (len(x) - 1) / 2)
        denom = (r + c) / 2 - expected
        ari.append(float((pairs - expected) / denom) if denom else 1.0)
    return dict(
        per_site_ari=ari,
        per_site_matched_jaccard=iou,
        matched_jaccards=per_match,
        mean_ari=float(np.mean(ari)),
        mean_matched_jaccard=float(np.mean(iou)),
        images=len(images),
    )


def calibrated_agreement(qdg, slate, test, labels, draws):
    from rob import metrics as m

    a, b = qdg[:, test], slate[:, test]
    ix = np.arange(len(test))
    observed = agreement(a, b, ix)
    rng = np.random.default_rng(0)
    keys = ("mean_ari", "mean_matched_jaccard")
    for name, within in (("free", False), ("within_class", True)):
        # Hungarian cluster matching is redone for each identity permutation.
        null = [agreement(a, b[:, m._perm(labels[test], rng, within)], ix) for _ in range(draws)]
        observed[name] = {k: m.calibrate(observed[k], [r[k] for r in null]) for k in keys} if draws else {}
    return observed
