"""Coupling ladder, in relative-site units, with the original archive where available."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

import spacetime as st
from opt import sparse_core as sc
from rob import metrics as m
from rob.inputs import load_inputs
from rob.runner import existing, file, restore

FACTORS = (1 / 64, 1 / 16, 1 / 4, 1.0, 4.0, 16.0, 64.0)
ARCHIVED = {"c10-s0", "c10-s1", "r56s0", "v16s0"}
K = 16


def _site_data(grams, stored):
    walks, eigenvalues, eigenvectors, checks = [], [], [], []
    for l, g in enumerate(grams):
        n = len(g)
        # Original top-15 rankings were selected before the archive's float32
        # quantization. Attribute any mismatches to ties only after testing them.
        nn = sc.knn(np.asarray(g, dtype=float), 15)
        ref = stored[l] if stored is not None else nn
        if ref.shape != nn.shape or ref.min() < 0 or ref.max() >= n:
            raise ValueError("bad archived neighbor row")
        unique = np.zeros((n, n), bool)
        np.put_along_axis(unique, nn, True, axis=1)
        extra = ~np.take_along_axis(unique, ref, axis=1)
        scores = np.asarray(g)[np.arange(n)[:, None], ref]
        threshold = np.asarray(g)[np.arange(n)[:, None], nn].min(1)
        # Positive margin would imply an archived neighbor strictly outside
        # the regenerated top-15; zero margin is a tie at the stored precision.
        margin = (threshold[:, None] - scores)[extra]
        checks.append(
            dict(
                changed_rows=int(extra.any(1).sum()),
                extra_edges=int(extra.sum()),
                tied_extra_edges=int(np.count_nonzero(margin == 0)),
                largest_margin=float(margin.max()) if len(margin) else 0.0,
            )
        )
        a = sc.adjacency(ref)
        v, _, _ = sc.balance_weights(a)
        w = sc.make_walk(a, v)
        op = LinearOperator((n, n), matvec=lambda x: w @ x, dtype=float)
        vals, vecs = eigsh(op, k=K + 1, which="LA", tol=1e-10, v0=np.random.default_rng(123).normal(size=n))
        walks.append(w)
        eigenvalues.append(vals[-2::-1])
        eigenvectors.append(vecs[:, -2::-1])
    return walks, np.stack(eigenvalues), np.stack(eigenvectors), checks


def _avg(joint, k):
    l, n = joint.shape

    # H_avg=(1/L) sum_l (I-M_l)/c_l. Shift the constant above its spectrum.
    def matvec(x):
        centred = x - x.mean()
        block = np.broadcast_to(centred, (l, n))
        return joint.apply(block, 0).mean(0) + 2 * joint.upper * x.mean()

    op = LinearOperator((n, n), matvec=matvec, dtype=float)
    vals, vec = eigsh(op, k=k, which="SA", tol=1e-10, v0=np.random.default_rng(124).normal(size=n))
    return vals, np.broadcast_to(vec / np.sqrt(l), (l, n, k))


def _modes(joint, t, f):
    if f >= 16:
        # Strong time coupling makes unpreconditioned Lanczos resolve the much
        # larger path spectrum. The path-preconditioned inverse removes it.
        inv = sc.SparseInverse(joint, t, tol=1e-11)
        vals, vecs, _ = sc.modes(joint.shape, t, K, inv.solve, joint.apply, ncv=48, tol=1e-10)
    else:
        vals, vecs, _ = sc.normal_modes(joint, t, K, ncv=56, tol=1e-9)
    residual = joint.apply(vecs, t) - vecs * vals
    if np.linalg.norm(residual.reshape(-1, K), axis=0).max() > 1e-5:
        raise RuntimeError("Unacceptable residual in coupling sweep")
    return vals, vecs


def _archive_checks(z, arrays):
    factors = z["factors"].tolist()
    ix = factors.index(1.0)
    v = np.asarray(arrays[f"vecs_{FACTORS.index(1.0)}"], float)
    weight = z["weight"][0, ix].T
    gram = v.reshape(-1, K).T @ v.reshape(-1, K)
    q = np.linalg.qr(np.random.default_rng(8746).normal(size=(K, K)))[0]
    rotated = v @ q

    def delta(fn):
        return float(np.max(np.abs(fn(v) - fn(rotated))))

    return dict(
        max_slice_norm_error=float(np.max(np.abs(np.linalg.norm(v, axis=1) - np.sqrt(weight)))),
        max_joint_gram_error=float(np.max(np.abs(gram - np.eye(K)))),
        max_slice_mean=float(np.max(np.abs(v.mean(1)))),
        basis_rotation=dict(
            weight=delta(st.depth_weight),
            adjacent_cos=delta(st.adjacent_cos),
            occupancy=delta(st.occupancy),
            local_strength=delta(st.local_strengths),
        ),
    )


def prepare(base, net):
    data = load_inputs(net, "dev")
    root = Path(base) / "coupling"
    root.mkdir(parents=True, exist_ok=True)
    nn_path = Path("/results/embed") / net / "c10/knn.npy"
    walks, lam, site_vec, checks = _site_data(data["grams"], np.load(nn_path) if nn_path.exists() else None)
    c = (1 - lam[:, : st.SCALE_R]).mean(1)
    joint = sc.Joint(walks, c)
    avg_vals, avg_vecs = _avg(joint, K)
    arrays = dict(
        labels=data["labels"],
        ids=data["ids"],
        avg_vecs=avg_vecs.astype("f4"),
        avg_vals=avg_vals,
        site_vecs=site_vec.astype("f4"),
        site_lam=lam,
    )
    main_path = file(base, net, "dev", "knn15", "full")
    stats = dict(neighbor_replay=checks, saved_factors=[], solved_factors=[], source=str(data["source"]))
    if net in ARCHIVED:
        with np.load(existing(net)) as z:
            np.testing.assert_array_equal(z["probe_idx"], data["ids"])
            if "sites" in z:
                np.testing.assert_array_equal(z["sites"], data["sites"])
            tstar = float(z["tstar_own"])
            stats["max_site_scale_error"] = float(np.abs(z["scales_own"] - c).max())
            for idx, factor in enumerate(z["factors"]):
                j = FACTORS.index(float(factor))
                arrays[f"vecs_{j}"] = restore(z, idx).astype("f4")
                arrays[f"vals_{j}"] = z["vals"][0, idx, :K]
                stats["saved_factors"].append(float(factor))
            stats.update(_archive_checks(z, arrays))
            # Keep legacy (per-site, chain-matched) set scores distinct from
            # the study's global heat-weighted truncated chi-square.
            for nm in ("site", "avg_rel"):
                for field in ("info", "null"):
                    stats[f"archive_{nm}_chi2_{field}"] = z[f"ref_{nm}_set1_{field}"].tolist()
                arrays[f"legacy_labels_{nm}"] = z[f"ref_{nm}_labels1"]
            for nm in ("shuffle_tstar", "shuffle_vals", "base_vals", "shuffle_tradeoff", "base_tradeoff"):
                if nm in z:
                    stats["archive_" + nm] = z[nm].tolist()
    else:
        # The X1 archive has exact mainline modes and the balance; no need to refit t*.
        normal = Path("/results/embed") / net / "c10/op_knn15_full.npz"
        with np.load(main_path if main_path.exists() else normal) as z:
            tstar = float(z["t"])
            arrays["vecs_3"] = z["vecs"][:, :, :K].astype("f4")
            arrays["vals_3"] = z["vals"][:K]
            stats["saved_factors"].append(1.0)
            stats["max_site_scale_error"] = float(np.abs(z["c"] - c).max())
    if stats["max_site_scale_error"] > 5e-4:
        raise ValueError(f"Restored operator has incompatible site scales: {stats['max_site_scale_error']}")
    if main_path.exists() and net in ARCHIVED:
        with np.load(main_path) as z:
            v = z["vecs"][:, :, :K].astype(float)
            old = arrays["vecs_3"].astype(float)
            q1, _ = np.linalg.qr(v.reshape(-1, K))
            q2, _ = np.linalg.qr(old.reshape(-1, K))
            stats["mainline_replay"] = dict(
                joint_overlap=float(np.square(q1.T @ q2).sum() / K),
                max_row_norm_error=float(np.abs(np.linalg.norm(v, axis=2) - np.linalg.norm(old, axis=2)).max()),
                max_eval_error=float(np.abs(z["vals"][:K] - arrays["vals_3"]).max()),
            )
    for j, f in enumerate(FACTORS):
        if f"vecs_{j}" not in arrays:
            vals, v = _modes(joint, tstar * f, f)
            arrays[f"vecs_{j}"] = v.astype("f4")
            arrays[f"vals_{j}"] = vals
            stats["solved_factors"].append(float(f))
    stats.update(tstar=tstar, k=K, sites=len(lam), images=len(data["ids"]))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        tmp = Path(tmp)
        np.savez(tmp / "arrays.npz", **arrays)
        (tmp / "checks.json").write_text(json.dumps(stats, allow_nan=False))
        os.replace(tmp / "arrays.npz", root / (net + ".npz"))
        os.replace(tmp / "checks.json", root / (net + ".json"))
    return stats


def _clusters(v, vals, t, labels, train, test, draws):
    membership, stats = m.fit_clusters(v, v, vals, t, draws=draws, centroid_ids=train)
    pred = membership[:, test].ravel()
    y = np.tile(labels[test], len(v))
    _, yi = np.unique(y, return_inverse=True)
    nclass = yi.max() + 1
    freq = np.bincount(pred * nclass + yi, minlength=12 * nclass).reshape(-1, nclass)
    stats["holdout_purity"] = float(freq.max(axis=1).sum() / len(pred))
    return membership, stats


def _metric_summary(result, key):
    return dict(
        observed=result["observed"][key],
        free=result["free"].get(key),
        within_class=result["within_class"].get(key),
    )


def _separate_clusters(v, lam, labels, train, test, draws):
    # Per-site bases have no common coordinates; fit a separate partition in
    # each site's heat embedding, with its own 16 relative site eigenvalues.
    c = (1 - lam[:, : st.SCALE_R]).mean(1)
    values = (1 - lam) / c[:, None]
    rows = [_clusters(x[None], val, 0.0, labels, train, test, draws) for x, val in zip(v, values)]
    return np.concatenate([pair[0] for pair in rows]), [pair[1] for pair in rows], values


def _separate(a, b, la, lb, labels, train, test, draws):
    qa, ra, ea = m._basis(a[:, test], K)
    qb, rb, eb = m._basis(b[:, test], K)
    pa, sa, vla = _separate_clusters(a, la, labels, train, test, draws)
    pb, sb, vlb = _separate_clusters(b, lb, labels, train, test, draws)
    path_from = m._paths(a[:, train], b[:, train], K)
    frac = m.fractional_path(len(a), len(b))
    na = m._neighbors(a[:, test].astype(float))
    adj = m._adjacency(m._neighbors(b[:, test].astype(float)))
    sites = dict(neighbors=int(na.shape[-1]), containment_modes=None, truncated_heat_modes=K)

    def score(pt, pe, detail=False):
        out = {}
        for name, path in (("fractional", frac), ("dtw", path_from(pt))):
            ia, ib = path
            overlap = m._projector_at(qa, qb, ra, rb, path, pe)
            out[name + "_overlap"] = float(overlap.mean())
            out[name + "_jaccard"] = m._neighbor_jaccard(na, adj, path, pe)
            clusters = [m.clustering_agreement(pa[i, test], pb[j, test[pe]]) for i, j in zip(ia, ib)]
            for key in clusters[0]:
                out[name + "_" + key] = float(np.mean([row[key] for row in clusters]))
            # At t=0 the path decomposes. Average each site's Hilbert-Schmidt
            # cosine in its own 16-mode heat operator, taking one vote per bin.
            heat = [
                m.truncated_heat(a[i : i + 1, test], b[j : j + 1, test[pe]], vla[i], vlb[j], ([0], [0]))
                for i, j in zip(ia, ib)
            ]
            for tau in heat[0]:
                out[name + "_mean_site_truncated_heat_" + tau] = float(np.mean([h[tau] for h in heat]))
            if detail:
                sites[name] = dict(
                    path=np.stack(path, axis=1).tolist(),
                    overlap=overlap.tolist(),
                    rank_a=ra[ia].tolist(),
                    rank_b=rb[ib].tolist(),
                    energy_a=ea[ia].tolist(),
                    energy_b=eb[ib].tolist(),
                )
        return out

    observed = score(np.arange(len(train)), np.arange(len(test)), True)
    result = dict(observed=observed, sites=sites, seed=0, draws=draws, n_train=len(train), n_test=len(test))
    rng = np.random.default_rng(0)
    m._split(labels, rng)  # match the permutation streams of metrics.compare
    for name, within in (("free", False), ("within_class", True)):
        null = [
            score(m._perm(labels[train], rng, within), m._perm(labels[test], rng, within)) for _ in range(draws)
        ]
        result[name] = (
            {key: m.calibrate(value, [x[key] for x in null]) for key, value in observed.items()}
            if draws
            else {}
        )
    return result, [sa, sb], pa, pb


from rob.qdg import calibrated_agreement as _qdg_agreement


def coupling_summary(base, net, draws=39):
    from rob.qdg import load_labels

    root = Path(base) / "coupling"
    qdg = {
        (n, k): load_labels(base, n, "dev", "full", k=k)[0]
        for n in ("c10-s0", net)
        for k in ((10, 12) if n in ARCHIVED else (12,))
    }
    legacy = {}
    for n in ("c10-s0", net):
        if n in ARCHIVED:
            with np.load(existing(n)) as z:
                for mode, field in (("shared", "labels_s1"), ("shape_aligned", "labels_a1")):
                    legacy[n, mode] = {float(f): partition for f, partition in zip(z["factors"], z[field][0])}
    out = {}
    t_a = json.loads((root / "c10-s0.json").read_text())["tstar"]
    t_b = json.loads((root / (net + ".json")).read_text())["tstar"]
    with np.load(root / "c10-s0.npz") as ref, np.load(root / (net + ".npz")) as target:
        np.testing.assert_array_equal(ref["ids"], target["ids"])
        labels = ref["labels"]
        train, test = m._split(labels, np.random.default_rng(0))
        for j, tag in list(enumerate(f"{f:g}" for f in FACTORS)) + [(None, "separate"), (None, "average")]:
            key = f"vecs_{j}" if j is not None else ("site_vecs" if tag == "separate" else "avg_vecs")
            a, b = ref[key], target[key]
            if tag == "separate":
                res, retained, pa, pb = _separate(
                    a, b, ref["site_lam"], target["site_lam"], labels, train, test, draws
                )
            else:
                val_key = f"vals_{j}" if j is not None else "avg_vals"
                f = FACTORS[j] if j is not None else np.inf
                val_a, val_b = ref[val_key], target[val_key]
                pa, sa = _clusters(a, val_a, t_a * f, labels, train, test, draws)
                pb, sb = _clusters(b, val_b, t_b * f, labels, train, test, draws)
                res = m.compare(
                    a, b, labels, k=K, draws=draws, vals_a=val_a, vals_b=val_b, clusters_a=pa, clusters_b=pb
                )
                retained = [sa, sb]
            fraction = res["sites"]["fractional"]
            item = dict(
                measures=res,
                retained=retained,
                fractional_overlap=dict(
                    **_metric_summary(res, "fractional_overlap"),
                    sites=fraction["overlap"],
                    rank_a=fraction["rank_a"],
                    rank_b=fraction["rank_b"],
                ),
            )
            item["qdg"] = {
                n: _qdg_agreement(qdg[n, 12], part, test, labels, draws)
                for n, part in (("c10-s0", pa), (net, pb))
            }
            if tag != "separate":
                item["shared_rotation"] = _metric_summary(res, "rotation_cosine")
            if j is not None and FACTORS[j] < 64:
                item["archive_qdg"] = {}
                for n in ("c10-s0", net):
                    if n not in ARCHIVED:
                        continue
                    item["archive_qdg"][n] = {}
                    for mode in ("shared", "shape_aligned"):
                        old = legacy[n, mode][FACTORS[j]]
                        live = np.min(old, axis=1) >= 0
                        item["archive_qdg"][n][mode] = dict(
                            sites_used=np.flatnonzero(live).tolist(),
                            agreement=_qdg_agreement(qdg[n, 10][live], old[live], test, labels, draws)
                            if live.any()
                            else None,
                        )
            if tag in ("separate", "average"):
                lab = "legacy_labels_" + ("site" if tag == "separate" else "avg_rel")
                item["archive_qdg"] = {}
                for n, data in (("c10-s0", ref), (net, target)):
                    if lab in data:
                        item["archive_qdg"][n] = _qdg_agreement(qdg[n, 10], data[lab], test, labels, draws)
                if lab in ref and lab in target:
                    ia, ib = m.fractional_path(len(a), len(b))
                    item["archive_cluster_agreement"] = m.clustering_agreement(ref[lab][ia], target[lab][ib])
            out[tag] = item
    coverage = dict(
        spatial_modes=K,
        containment_modes_available=False,
        full_heat_available=False,
        heat="16 spatial modes; separate limit averages per-site heat cosines",
        centroids="six starts on alignment-training identities; retained chi2 on entire partition",
        separate="K modes and a partition per site, no shared trajectory or global rotation",
        raw="same activations at all couplings; see the raw comparison for this network",
    )
    return dict(net=net, reference="c10-s0", k=K, draws=draws, settings=out, coverage=coverage)
