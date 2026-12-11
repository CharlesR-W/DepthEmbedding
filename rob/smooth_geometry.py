"""Fixed-bank geometry of the 16-dimensional spatial map, its independent site walks and activations."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator, eigsh

from rob.affinity import build
from rob.inputs import N_PROBE, load_inputs
from rob.runner import file, halves

K = 16
N_NEIGHBORS = 15
PCA_RTOL = 1e-7  # stored cosine Grams are float32, including the 10-dimensional logits


def _center_gram(g):
    mean = g.mean(axis=1, keepdims=True)
    return g - mean - mean.T + mean.mean()


def _grams(cosine, radii):
    c = np.asarray(cosine, dtype=float)
    c = (c + c.T) / 2
    radii = np.asarray(radii, dtype=float)
    if not np.all(np.isfinite(radii)) or np.any(radii < 0):
        raise ValueError("Invalid radii for recovering raw activation inner products.")
    raw = _center_gram(c * radii[:, None] * radii[None, :])
    return c, raw


def _pca(g, k=K, dimension=None):
    # Exact dense eigendecomposition, not randomized PCA. Avoid completing a
    # rank-deficient logit span with arbitrary eigenvectors of a numerical null.
    eig, vec = eigh(g, driver="evd", check_finite=False)
    eig, vec = eig[::-1], vec[:, ::-1]
    threshold = max(0.0, float(eig[0])) * PCA_RTOL
    resolved = int(np.count_nonzero(eig > threshold))
    rank = min(resolved, dimension) if dimension is not None else resolved
    kept = min(rank, k)
    total = float(np.trace(g))
    stats = dict(
        positive_rank=rank,
        resolved_positive_at_tolerance=resolved,
        rank_retained=kept,
        rank_threshold=threshold,
        width_bound=dimension,
        trace=total,
        retained_values=eig[:kept].tolist(),
        next_value=float(eig[kept]) if kept < len(eig) else None,
        cutoff_gap=float(eig[kept - 1] - eig[kept]) if 0 < kept < len(eig) else None,
        captured_variance=float(eig[:kept].sum() / total) if total else None,
    )
    return vec[:, :kept], eig[:kept], stats


def _top_neighbors(scores, ids, k=N_NEIGHBORS):
    """Largest score first, ties by ascending CIFAR test identity, diagonal always excluded."""
    scores = np.asarray(scores)
    ids = np.asarray(ids)
    n = len(ids)
    if scores.shape != (n, n) or not 0 < k < n or len(np.unique(ids)) != n or not np.all(np.isfinite(scores)):
        raise ValueError("Invalid square score matrix, image IDs or neighbour count.")
    order = np.argsort(ids, kind="stable")
    neigh = np.empty((n, k), dtype=np.int32)
    # Sorting only k selected positions would make ties at the boundary ambiguous.
    for first in range(0, n, 100):
        ix = np.arange(first, min(first + 100, n))
        d = -np.array(scores[ix], dtype=float)
        d[np.arange(len(ix)), ix] = np.inf
        neigh[ix] = order[np.argsort(d[:, order], axis=1, kind="stable")[:, :k]]
    return neigh


def _map_neighbors(z, ids, k=N_NEIGHBORS):
    g = z @ z.T
    # Negative squared Euclidean distance, with the row-constant term omitted.
    return _top_neighbors(2 * g - np.diag(g)[None, :], ids, k)


def _recall(target, mapped):
    n, k = target.shape
    common = (target[:, :, None] == mapped[:, None, :]).any(axis=2).sum(axis=1)
    mean = float(common.mean() / k)
    chance = k / (n - 1)
    return dict(
        mean=mean,
        chance=chance,
        excess=(mean - chance) / (1 - chance) if chance < 1 else None,
        count_histogram=np.bincount(common, minlength=k + 1).tolist(),
    )


def _orth(x):
    u, s, _ = np.linalg.svd(x.reshape(-1, x.shape[-1]), full_matrices=False)
    return u[:, s > 1e-7 * s[0]].reshape(x.shape[0], x.shape[1], -1) if len(s) else x


def _compare_spaces(x, y, k=K):
    """Actual spans (site,image,dimension). A permutation acts on images jointly over depth."""
    u, v = _orth(x), _orth(y)
    _, n, ra = u.shape
    rb = v.shape[-1]
    denom = (ra + rb) / 2

    def measure(q, r):
        return np.linalg.norm(q.reshape(-1, q.shape[-1]).T @ r.reshape(-1, r.shape[-1]), "fro") ** 2

    mass = float(measure(u, v)) if ra and rb else 0.0
    # The earlier PCA compares eigenvectors of C directly. Its sample mean
    # can be nonzero after normalizing centred rows. The constant projection
    # remains fixed under shuffling and must contribute to the null.
    um, vm = u.mean(1), v.mean(1)
    umass = float(np.square(n * um.T @ vm).sum())
    gu = (u - um[:, None]).reshape(len(u), n * ra)
    gv = (v - vm[:, None]).reshape(len(v), n * rb)
    chance_mass = umass + float(np.sum((gu @ gu.T) * (gv @ gv.T))) / (n - 1)
    overlap = float(np.clip(mass / denom, 0, 1)) if denom else None
    chance = float(np.clip(chance_mass / denom, 0, 1)) if denom else None
    return dict(
        overlap=overlap,
        chance=chance,
        excess=(overlap - chance) / (1 - chance) if chance is not None and chance < 1 else None,
        nominal_k_share=min(1.0, mass / k),
        a_in_b=min(1.0, mass / ra) if ra else None,
        b_in_a=min(1.0, mass / rb) if rb else None,
        rank_a=ra,
        rank_b=rb,
    )


def _reference_file(base, net, probe):
    return Path(base) / "smooth_geometry" / net / probe / "reference-v1.npz"


def _make_reference(data, path):
    import json

    ids = np.asarray(data["ids"])
    sites = list(data["sites"])
    records = []
    arrays = dict(ids=ids, sites=np.asarray(sites))
    for i, (site, cosine, radii) in enumerate(zip(sites, data["grams"], data["norms"], strict=True)):
        c, raw = _grams(cosine, radii)
        arrays[f"neighbors_{i}"] = _top_neighbors(c, ids)
        record = {}
        for name, g in [("pca_unit", c), ("pca_raw", raw)]:
            bound = 10 if site == "logits" else None
            u, vals, stats = _pca(g, dimension=bound)
            arrays[f"{name}_{i}"] = u
            nn = _map_neighbors(u * np.sqrt(vals), ids)
            record[name] = dict(**stats, recall=_recall(arrays[f"neighbors_{i}"], nn))
        records.append(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as dirname:
        temp = Path(dirname) / "reference.npz"
        np.savez(temp, **arrays, metadata=np.array(json.dumps(records, allow_nan=False)))
        temp.replace(path)


def _oos_pca(cosine, radii, train, held, k, width):
    """Project held-out activations into the train-half PCA scores for each convention."""
    cols = np.r_[train, held]
    ns = len(train)
    radii = np.asarray(radii, dtype=float)
    dots = np.asarray(cosine[np.ix_(cols, train)], dtype=float) * radii[cols, None] * radii[None, train]
    means = dots.mean(1)
    offset = means[:ns].mean()
    centered = dots - means[:, None] - means[None, :ns] + offset
    diag = np.asarray(cosine[cols, cols], dtype=float) * radii[cols] ** 2
    norm = np.maximum(np.sqrt(np.maximum(diag - 2 * means + offset, 0.0)), 1e-12)
    unit = np.clip(centered / norm[:, None] / norm[None, :ns], -1, 1)
    result = {}
    for name, matrix in [("pca_raw", centered), ("pca_unit", unit)]:
        ncomp = min(k, ns) if width is None else min(k, ns, width)
        d, u = eigh(matrix[:ns], subset_by_index=[ns - ncomp, ns - 1], check_finite=False)
        keep = d > PCA_RTOL * d[-1]
        result[name] = matrix[ns:] @ (u[:, keep] / np.sqrt(d[keep]))
    return result


def split_pca(data, bank_a, bank_b, held, k=K):
    """Two per-site reference fits on disjoint banks, scored on the same unseen identities."""
    idx = np.concatenate((bank_a, bank_b, held))
    if len(np.unique(idx)) != len(idx) or any(len(z) < 2 for z in (bank_a, bank_b, held)):
        raise ValueError("Reference PCA requires three disjoint nonempty image banks.")
    rows = []
    for site, c, r in zip(data["sites"], data["grams"], data["norms"], strict=True):
        width = 10 if site == "logits" else None
        a, b = [_oos_pca(c, r, train, held, k, width) for train in (bank_a, bank_b)]
        item = dict(site=str(site))
        for kind in ("pca_unit", "pca_raw"):
            x, y = a[kind], b[kind]
            item[kind] = _compare_spaces((x - x.mean(0))[None], (y - y.mean(0))[None], k)
            item[kind].update(train_rank_a=x.shape[1], train_rank_b=y.shape[1])
        rows.append(item)
    keys = ("overlap", "chance", "excess", "a_in_b", "b_in_a", "nominal_k_share")
    return dict(
        k=k,
        sites=rows,
        means={kind: _means([r[kind] for r in rows], keys) for kind in ("pca_unit", "pca_raw")},
        fit_images=[len(bank_a), len(bank_b)],
        evaluation_ids=np.asarray(data["ids"])[held].tolist(),
        estimand="per-site OOS PCA score spans, eval-column means removed; equal site weight",
    )


def reference(base, net, probe):
    """Cache both exact PCA variants and deterministic raw neighbours, once per bank."""
    path = _reference_file(base, net, probe)
    data = load_inputs(net, probe)
    if not path.exists():
        _make_reference(data, path)
    with np.load(path) as z:
        np.testing.assert_array_equal(z["ids"], data["ids"])
        np.testing.assert_array_equal(z["sites"], data["sites"])
        result = dict(path=str(path), images=len(z["ids"]), sites=z["sites"].tolist())
    augmented = load_inputs(net, probe, augment=True)
    np.testing.assert_array_equal(augmented["ids"][:N_PROBE], data["ids"])
    hold = np.arange(N_PROBE, len(augmented["ids"]))
    result["pca_split"] = split_pca(augmented, *halves(augmented["labels"]), hold)
    result.update(net=net, probe=probe)
    return result


def _independent(walk, n, k=K):
    """Largest nonconstant eigenvectors of a symmetric lazy site walk."""

    def apply(v):
        v = v - v.mean(axis=0)
        y = walk @ v
        return y - y.mean(axis=0)

    if isinstance(walk, np.ndarray):
        # Subset driver is dependable even when a low-rank kernel has many
        # nearly identical lazy eigenvalues around one half.
        d, u = eigh(_center_gram(walk), subset_by_index=[n - k - 1, n - 1], check_finite=False)
    else:
        op = LinearOperator((n, n), matvec=apply, dtype=np.float64)
        d, u = eigsh(op, k=k + 1, which="LA", v0=np.random.default_rng(19).normal(size=n), tol=1e-10)
    idx = np.argsort(d)[::-1]
    d, u = d[idx], u[:, idx]
    return u[:, :k], d[:k], float(d[k - 1] - d[k])


def _existing_independent(net, probe, aff, input_source):
    if probe != "dev" or aff not in ("knn15", "ea100"):
        return None
    root = Path(input_source)
    if not (root / "DONE").is_file():
        return None
    path = root / f"op_{aff}_full.npz"
    if not path.exists():
        return None
    with np.load(path) as z:
        return z["site_vec"][:, :, :K].astype(float), (z["site_lam"][:, :K] + 1) / 2, str(path)


def _site_walk(base, net, probe, aff, i, g):
    if aff in ("sea15", "sea50", "sea150"):
        from rob.smooth_jobs import sea_site_path

        path = sea_site_path(base, net, probe, aff, "full", i)
        with np.load(path) as z:
            p = np.asarray(z["P"], dtype=float)
        if p.shape != g.shape:
            raise ValueError(f"Unexpected validated SEA matrix size at {path}")
        return 0.5 * (np.eye(len(p)) + p), str(path)
    nn = None
    if aff == "knn15" and probe == "dev":
        p = Path("/results/embed") / net / "c10" / "knn.npy"
        if p.exists():
            nn = np.load(p, mmap_mode="r")[i]
    return build(g, aff, neighbors=nn)[0], "reconstructed from full Gram"


def _means(rows, keys):
    return {
        k: float(np.mean([r[k] for r in rows])) if all(r[k] is not None for r in rows) else None for k in keys
    }


def geometry(base, net, probe, aff):
    """One affinity on one fitted network. All comparisons use the full bank in native site order."""
    import json

    base = Path(base)
    data = load_inputs(net, probe)
    ids = np.asarray(data["ids"])
    sites = list(data["sites"])
    path = _reference_file(base, net, probe)
    if not path.exists():
        _make_reference(data, path)

    def joint(name):
        with np.load(file(base, net, probe, name, "full")) as z:
            return np.ascontiguousarray(z["vecs"][:, :, :K], dtype=float)

    arm = joint(aff)
    ref = arm if aff == "knn15" else joint("knn15")
    if arm.shape != ref.shape or arm.shape != (len(sites), len(ids), K):
        raise ValueError("The full-bank joint map dimensions do not match the probe.")
    cached = _existing_independent(net, probe, aff, data["source"])
    rows = []
    with np.load(path) as z:
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(z["sites"], sites)
        pre = json.loads(str(z["metadata"]))
        for i, (site, g, radii) in enumerate(zip(sites, data["grams"], data["norms"], strict=True)):
            if cached is None:
                w, source = _site_walk(base, net, probe, aff, i, g)
                independent, eigen, gap = _independent(w, len(ids))
                del w
            else:
                independent, eigen, source = cached[0][i], cached[1][i], cached[2]
                gap = None  # legacy archives contain exactly the first 16 nonconstant site eigenvalues
            target = z[f"neighbors_{i}"]
            local = dict(
                site=str(site),
                index=i,
                site_modes_source=source,
                lazy_eigenvalues=eigen.tolist(),
                site_cutoff_gap=gap,
                knn15_joint=_compare_spaces(arm[i : i + 1], ref[i : i + 1]),
                recall={},
            )
            c, raw = _grams(g, radii)
            for label, space_g in [("pca_unit", c), ("pca_raw", raw)]:
                pca = z[f"{label}_{i}"]
                local[label] = {k: v for k, v in pre[i][label].items() if k != "recall"}
                local["recall"][label] = pre[i][label]["recall"]
                for mode, coords in [("independent", independent), ("joint", arm[i])]:
                    stat = _compare_spaces(coords[None], pca[None])
                    q = _orth(coords[None])[0]
                    captured = float(np.sum(q * (space_g @ q)) / np.trace(space_g))
                    stat["activation_variance_captured"] = captured
                    local[label][mode] = stat
            for mode, coords in [("independent", independent), ("joint", arm[i])]:
                local["recall"][mode] = _recall(target, _map_neighbors(coords, ids))
            rows.append(local)
    keys = ("overlap", "chance", "excess", "nominal_k_share", "a_in_b", "b_in_a")
    means = {"knn15_joint": _means([r["knn15_joint"] for r in rows], keys)}
    for label in ("pca_unit", "pca_raw"):
        means[label] = {
            mode: _means([r[label][mode] for r in rows], (*keys, "activation_variance_captured"))
            for mode in ("joint", "independent")
        }
    means["recall"] = {
        mode: _means([r["recall"][mode] for r in rows], ("mean", "chance", "excess"))
        for mode in ("joint", "independent", "pca_unit", "pca_raw")
    }
    return dict(
        net=net,
        probe=probe,
        affinity=aff,
        images=len(ids),
        k=K,
        neighbors=N_NEIGHBORS,
        stacked_knn15=_compare_spaces(arm, ref),
        sites=rows,
        means=means,
        source=data["source"],
        tie_break="ascending CIFAR-10 test image ID",
        pca_eigenvalue_rtol=PCA_RTOL,
    )
