"""Grade the fixed smoothness comparison. Never rerun the original affinity selection.

python -m rob.smooth_report --status
python -m rob.smooth_report [--sea sea15,sea50,sea150]
The default includes SEA arms with twelve successful validated fits across both probes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from rob.selection import RESULTS, arm_components, load_records, rec_for

ROOT = RESULTS.parent
ORIGINAL = ("knn10", "knn15", "knn30", "ea100", "vmf5", "vmf20", "angular")
SEA = ("sea15", "sea50", "sea150")
PROBES = ("dev", "fresh")
SEEDS = ("c10-s0", "c10-s1")
KINDS = {"split", "split-extra", "selection", "smooth-geometry"}
FIDELITY = ("recall15", "split_ari", "seed_ari", "chi2_frac")
NULL_FIELDS = ("threshold95", "calibrated", "null_mean", "p")
SPACE_FIELDS = ("overlap", "chance", "excess", "rank_a", "rank_b", "a_in_b", "b_in_a", "nominal_k_share")


def collect(old=RESULTS, new=ROOT / "smooth-results"):
    """Keep the phase-one sources unless a previously missing/failed score was completed."""
    old, new = Path(old), Path(new)
    records = {}
    for folder, label in [(old, "results"), (new, "smooth-results")]:
        selected, _ = load_records(folder, kinds=KINDS | {"smooth-reference", "sea-fit", "sea-site", "fit"})
        for key, rec in selected.items():
            rec.source = f"{label}/{rec.source}"
            prior = records.get(key)
            if prior and not prior.error:
                if not rec.error and rec.result != prior.result:
                    raise ValueError(f"Conflicting successful workers {prior.source}, {rec.source}")
                continue
            records[key] = rec
    return records


def missing(records, arms):
    absent = {}
    for probe in PROBES:
        reference_gaps = []
        for net in SEEDS:
            key = (probe, "smooth-reference", net, "knn15", "default", "full")
            rec = records.get(key)
            if not rec or rec.error or "pca_split" not in rec.result:
                reference_gaps.append(net)
        if reference_gaps:
            absent[f"{probe}/pca_reference"] = reference_gaps
        for arm in arms:
            gaps = []
            for net in SEEDS:
                if arm in SEA:
                    for site in range(12):
                        key = (probe, "sea-site", net, arm, f"site-{site}", "full")
                        if key not in records or records[key].error:
                            gaps.append(f"sea-site/{net}/full/{site}")
                else:
                    key = (probe, "fit", net, arm, "default", "full")
                    if key not in records or records[key].error:
                        gaps.append(f"fit/{net}/full")
            for kind in sorted(KINDS):
                for net in SEEDS[1:] if kind == "selection" else SEEDS:
                    key = (probe, kind, net, arm, "default", "full")
                    if key not in records or records[key].error:
                        gaps.append(f"{kind}/{net}")
            if arm in SEA:
                for net in SEEDS:
                    for bank in ("full", "half0", "half1"):
                        key = (probe, "sea-fit", net, arm, "default", bank)
                        if key not in records or records[key].error:
                            gaps.append(f"sea-fit/{net}/{bank}")
            if gaps:
                absent[f"{probe}/{arm}"] = gaps
    return absent


def mean(values):
    x = np.asarray(values, dtype=float)
    if not x.size or not np.isfinite(x).all():
        raise ValueError(f"Incomplete aggregate: {x}")
    return float(x.mean())


def cluster(result):
    row = result["within_class"]["ari"]
    if any(row[key] is None for key in NULL_FIELDS):
        raise ValueError("Missing within-class shuffle calibration")
    return {"ari": result["observed"]["ari"], **{key: row[key] for key in NULL_FIELDS}}


def retained(row):
    if (row["fit_images"], row["centroid_fit_images"], row["evaluation_images"]) != (1000, 1000, 400):
        raise ValueError("Retained chi-squared needs the specified independent half-fit")
    if row["draws"] != 39 or len(row["size"]) != 12 or sum(row["size"]) != 12000:
        raise ValueError("Invalid half-fit partition or null")
    np.testing.assert_allclose(row["retained"] / row["bound"], row["frac_bound"], atol=1e-10)
    return {key: row[key] for key in ("retained", "bound", "frac_bound", "depth_modes", "size_calibration")}


def geometry(result):
    if (len(result["sites"]), result["images"], result["k"], result["neighbors"]) != (12, 2000, 16, 15):
        raise ValueError("Incomplete CNN site geometry")
    # Retain directional overlaps and effective ranks, especially at rank-deficient logits.
    # Worker evidence keeps the per-image count histograms and diagnostics.
    sites = []
    for position, row in enumerate(result["sites"]):
        if row["index"] != position:
            raise ValueError("Geometry sites out of native order")
        out = {"site": row["site"], "cutoff_gap": row["site_cutoff_gap"]}
        for pc in ("pca_unit", "pca_raw"):
            out[pc] = {
                cut: {key: row[pc][cut][key] for key in (*SPACE_FIELDS, "activation_variance_captured")}
                for cut in ("independent", "joint")
            }
            out[pc].update(
                {key: row[pc][key] for key in ("positive_rank", "rank_retained", "captured_variance")}
            )
        out["knn15_joint"] = {key: row["knn15_joint"][key] for key in SPACE_FIELDS}
        out["recall"] = {
            space: {key: stats[key] for key in ("mean", "chance")} for space, stats in row["recall"].items()
        }
        sites.append(out)
    return {"means": result["means"], "stacked_knn15": result["stacked_knn15"], "sites": sites}


def effective_neighbors(records, probe, net, arm, site_names):
    sources = {}
    if arm in SEA:
        entropy = []
        for i, name in enumerate(site_names):
            rec = rec_for(records, probe, "sea-site", net, arm, variant=f"site-{i}")
            outcome = rec.result["attempts"][-1]
            if not rec.result["valid"] or not outcome["passed"] or rec.result["site_name"] != name:
                raise ValueError(f"Missing successful sitewise SEA entropy {rec.source}")
            entropy.append(outcome["checks"]["post"]["entropy_median"])
            sources[rec.source] = rec.digest
    else:
        rec = rec_for(records, probe, "fit", net, arm)
        entropy = [r["entropy_median"] for r in rec.result["diagnostics"]]
        sources[rec.source] = rec.digest
    effective = np.exp(entropy)
    # Nonlazy walks can have a numerical diagonal floor, so the maximum is 2,000.
    if len(effective) != 12 or not np.all((effective >= 1 - 1e-10) & (effective <= 2000 + 1e-7)):
        raise ValueError(f"Invalid full-bank nonlazy row entropy for {probe}/{net}/{arm}")
    return dict(zip(site_names, effective.tolist(), strict=True)), sources


def arm_row(records, probe, arm, component, ids):
    sources = {}
    by_seed = {}
    for net in SEEDS:
        if arm in SEA:
            for bank, images in (("full", 2000), ("half0", 1000), ("half1", 1000)):
                fit = rec_for(records, probe, "sea-fit", net, arm, bank=bank)
                if (
                    fit.result["shape"][:2] != [12, images]
                    or len(fit.result["methods"]) != 12
                    or not 0 <= fit.result["max_residual"] <= 1e-5
                ):
                    raise ValueError(f"Incomplete validated SEA fit {fit.source}")
                sources[fit.source] = fit.digest

        def get(kind, net=net):
            record = rec_for(records, probe, kind, net, arm)
            sources[record.source] = record.digest
            return record.result

        split, extra, geom = get("split"), get("split-extra"), geometry(get("smooth-geometry"))
        by_site, fit_sources = effective_neighbors(
            records, probe, net, arm, [s["site"] for s in geom["sites"]]
        )
        sources.update(fit_sources)
        if split["evaluation_ids"] != ids or extra["evaluation_ids"] != ids:
            raise ValueError("Split and cluster null must evaluate the same ordered images")
        if (extra["images"], extra["draws"], extra["cluster_count"], extra["cluster_spatial_modes"]) != (
            400,
            39,
            12,
            [24, 24],
        ):
            raise ValueError("Invalid evaluation counts for split cluster agreement")
        split_clusters = cluster(extra["clusters"])
        np.testing.assert_allclose(split_clusters["ari"], split["clusters"]["ari"], atol=1e-11, rtol=0)
        if len(split["retained"]) != 2:
            raise ValueError("Both cluster fits are required")
        by_seed[net] = dict(
            split_ari=split_clusters,
            retained=list(map(retained, split["retained"])),
            geometry=geom,
            effective_neighbors=by_site,
        )
        if net == SEEDS[1]:
            sa = split["seed_clusters_oos"]
            if (sa["draws"], sa["images"]) != (39, 400):
                raise ValueError("Invalid cross-seed OOS cluster agreement")
            seed_ari = cluster(sa)
            get("selection")

    halves = [r["retained"] for r in by_seed.values()]
    gs = [r["geometry"] for r in by_seed.values()]
    if [s["site"] for s in gs[0]["sites"]] != [s["site"] for s in gs[1]["sites"]]:
        raise ValueError("Inconsistent geometry site orders")
    splits = [r["split_ari"] for r in by_seed.values()]
    metrics = dict(
        split16=component["split"],
        seed_calibrated=component["seed_calibrated"],
        original_score=component["score"],
        effective_neighbors=mean(
            [mean(list(seed["effective_neighbors"].values())) for seed in by_seed.values()]
        ),
        seed_observed=component["seed_observed"],
        seed_threshold95=component["seed_free"]["threshold95"],
        map_knn15=mean([g["stacked_knn15"]["excess"] for g in gs]),
        site_knn15=mean([g["means"]["knn15_joint"]["excess"] for g in gs]),
        recall15=mean([g["means"]["recall"]["joint"]["mean"] for g in gs]),
        chi2_frac=mean([half["frac_bound"] for pair in halves for half in pair]),
        split_ari=mean([x["ari"] for x in splits]),
        seed_ari=seed_ari["ari"],
    )
    for pc in ("pca_unit", "pca_raw"):
        for cut in ("independent", "joint"):
            metrics[f"{pc}_{cut}"] = mean([g["means"][pc][cut]["excess"] for g in gs])
        metrics[f"recall15_{pc}"] = mean([g["means"]["recall"][pc]["mean"] for g in gs])
    for key in ("threshold95", "calibrated"):
        metrics[f"split_ari_{key}"] = mean([x[key] for x in splits])
        metrics[f"seed_ari_{key}"] = seed_ari[key]
    if arm == "knn15":
        np.testing.assert_allclose([metrics["map_knn15"], metrics["site_knn15"]], 1, atol=1e-7, rtol=0)
    site_means = {}
    for pair in zip(*(g["sites"] for g in gs), strict=True):
        site = pair[0]["site"]
        site_means[site] = {
            f"{pc}_{cut}": mean([s[pc][cut]["excess"] for s in pair])
            for pc in ("pca_unit", "pca_raw")
            for cut in ("joint", "independent")
        }
        site_means[site]["recall15"] = mean([s["recall"]["joint"]["mean"] for s in pair])
        site_means[site]["knn15_joint"] = mean([s["knn15_joint"]["excess"] for s in pair])
        site_means[site]["effective_neighbors"] = mean(
            [s["effective_neighbors"][site] for s in by_seed.values()]
        )
    return dict(
        metrics=metrics,
        site_means=site_means,
        split_by_seed=component["split_by_seed"],
        by_seed=by_seed,
        seed_ari=seed_ari,
        sources=sorted(sources),
    ), sources


def rankings(rows):
    ranked = (
        "original_score",
        "split16",
        "seed_calibrated",
        "pca_unit_independent",
        "pca_raw_independent",
        "pca_unit_joint",
        "pca_raw_joint",
        "map_knn15",
        "site_knn15",
        *FIDELITY,
        "split_ari_calibrated",
        "seed_ari_calibrated",
    )
    ranks = {}
    for key in ranked:
        values = {arm: row["metrics"][key] for arm, row in rows.items()}
        ranks[key] = {
            arm: 1 + sum(x > value + 1e-12 for x in values.values()) for arm, value in values.items()
        }
    return ranks


def bandwidth(rows):
    counts = np.array([r["metrics"]["effective_neighbors"] for r in rows.values()])
    scores = np.array([r["metrics"]["original_score"] for r in rows.values()])

    # Midranks keep the descriptive Spearman statistic well-defined for tied arms.
    def midranks(x):
        return np.array([1 + np.sum(x < v) + (np.sum(x == v) - 1) / 2 for v in x])

    rx, ry = midranks(counts), midranks(scores)
    rank_correlation = float(np.corrcoef(rx, ry)[0, 1]) if rx.std() and ry.std() else None
    ordered = counts[:, None] < counts[None, :]
    up = bool(np.all((scores[:, None] <= scores[None, :] + 1e-12)[ordered]))
    down = bool(np.all((scores[:, None] >= scores[None, :] - 1e-12)[ordered]))
    return dict(
        arms_in_order=[list(rows)[i] for i in np.argsort(counts, kind="stable")],
        score_nondecreasing=up,
        score_nonincreasing=down,
        score_monotone=up or down,
        spearman=rank_correlation,
    )


def pca_reference(records, probe, ids, rows):
    by_seed, sources = {}, {}
    metrics = {}
    for net in SEEDS:
        rec = rec_for(records, probe, "smooth-reference", net, "knn15")
        split = rec.result["pca_split"]
        if split["k"] != 16 or split["fit_images"] != [1000, 1000] or split["evaluation_ids"] != ids:
            raise ValueError("The literal PCA comparison must use the same splits and evaluation identities")
        if [r["site"] for r in split["sites"]] != rec.result["sites"] or len(split["sites"]) != 12:
            raise ValueError("Missing literal PCA sites")
        sources[rec.source] = rec.digest
        by_seed[net] = {"means": split["means"], "sites": split["sites"]}
    for pc in ("pca_unit", "pca_raw"):
        metrics[f"{pc}_recall15"] = rows["knn15"]["metrics"][f"recall15_{pc}"]
        for key in ("overlap", "chance", "excess"):
            metrics[f"{pc}_split_{key}"] = mean([r["means"][pc][key] for r in by_seed.values()])
        # A calibrated cosine is bounded above by one regardless of any basis choice.
        bound = (1.0 + metrics[f"{pc}_split_overlap"]) / 2.0
        metrics[f"{pc}_original_score_upper_bound"] = bound
        metrics[f"{pc}_upper_bound_minus_vmf5"] = bound - rows["vmf5"]["metrics"]["original_score"]
    return dict(metrics=metrics, by_seed=by_seed, sources=sorted(sources)), sources


def grade(records, arms):
    if (
        set(arms) - {*ORIGINAL, "linear", *SEA}
        or {*ORIGINAL, "linear"} - set(arms)
        or len(set(arms)) != len(arms)
    ):
        raise ValueError("The comparison requires the seven original arms, linear, and eligible SEA arms")
    if gaps := missing(records, arms):
        raise ValueError("Missing worker records: " + json.dumps(gaps))
    doc = dict(
        schema=1,
        arms=list(arms),
        constants=dict(
            k=16,
            neighbors=15,
            probe_images=2000,
            half_images=1000,
            oos_images=400,
            sites=12,
            clusters=12,
            cluster_spatial_modes=24,
            permutations=39,
            seeds=2,
        ),
        probes={},
        source_sha256={},
    )
    doc["definitions"] = {
        "original_score": "Half the sum of raw split16 and seed_calibrated, evaluated separately per probe.",
        "effective_neighbors": "For each native site, exponentiate median row Shannon entropy of the fitted balanced nonlazy matrix on all 2,000 images. Average over sites and then seeds. SEA values use measured post-validation entropies.",
        "bandwidth": "Descriptive Spearman correlation of measured effective neighbour count and original composite across the graded arms on this probe, using tied midranks. Monotonicity compares every strictly ordered pair of effective counts.",
        "split16": "Mean over two network seeds of K=16 raw site projector overlaps on 400 common held-out images after independent fits on disjoint 1,000-image banks.",
        "seed_calibrated": "One pair of seeds, using full-probe embeddings. Depth matching and one rotation fit on 1,000 of 2,000 images and tested on the other 1,000, with free-permutation refits.",
        "pca_unit": "Eigenvectors of the centered-then-unit-normalized activation cosine Gram, as in modes_needed.py.",
        "pca_raw": "Principal components of the centered unnormalized activations, with exact positive-rank support up to K.",
        "independent": "Nonconstant eigenmodes of the individual site walk. Joint is a slice of the through-depth map.",
        "map_knn15": "Stacked K=16 range overlap between each arm and kNN15 at identical sites/images. The site_knn15 column averages individual slice overlaps.",
        "subspace_columns": "Overlap adjusted by its exact mean under a uniform identity permutation shared across depth, (overlap-chance)/(1-chance).",
        "recall15": "On the 2,000 fit identities, the fraction of the 15 activation-cosine neighbours retained among the 15 Euclidean neighbours in K=16 joint coordinates. Each image, then site, then seed gets equal weight.",
        "split_ari": "Twelve independently fitted heat-weighted k-means clusters on each half, assigned to 400 common evaluation IDs at every native site. The reported ARI averages the network-specific scores across seeds.",
        "seed_ari": "Same half0 discovery bank and same 400 held-out IDs for the seed pair. ARI on all site-image rows.",
        "ari_null": "One identity permutation within class shared across sites. Split null thresholds and calibrated scores are each the mean of the two seed-specific values. Individual p values are reported with each split.",
        "chi2_frac": "Mean of four ratios (two seeds by two half-fits), each retained truncated chi-squared divided by its own spectral upper bound for twelve clusters. Centroids and retained information are evaluated on the 1,000 fit images. Cluster ARIs use the 400 held out.",
        "linear": "1+cosine with fixed shift, self-weights dropped, symmetric Sinkhorn balancing and the standard lazy coupled walk.",
        "literal_pca": "Separate PCA fits at each site and on each discovery half, evaluated on 400 common images. Its original-score upper bound uses the measured split overlap and the largest possible calibrated seed cosine (one).",
        "ranks": "Within-probe descending competition ranks. Scores within 1e-12 share a rank. PCA and kNN proximity are descriptors. Fidelity columns retain separate rankings.",
        "source_sha256": "SHA-256 of canonically serialized worker JSON, sorted keys and compact separators.",
    }
    all_ids = {}
    for probe in PROBES:
        components, _, _, _, ids = arm_components(records, arms, probe)
        rows = {}
        for arm in arms:
            rows[arm], sources = arm_row(records, probe, arm, components[arm], ids)
            doc["source_sha256"].update(sources)
        ranks = rankings(rows)
        literal_pca, sources = pca_reference(records, probe, ids, rows)
        doc["source_sha256"].update(sources)
        leaders = {col: [a for a in arms if r[a] == 1] for col, r in ranks.items()}
        doc["probes"][probe] = dict(
            rows=rows,
            ranks=ranks,
            leaders=leaders,
            bandwidth=bandwidth(rows),
            literal_pca=literal_pca,
            linear_wins_original=ranks["original_score"]["linear"] == 1,
            vmf5_leads_fidelity={key: ranks[key]["vmf5"] == 1 for key in FIDELITY},
            eval_ids_sha256=hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest(),
        )
        all_ids[probe] = set(ids)
    if all_ids["dev"] & all_ids["fresh"]:
        raise ValueError("Evaluation probes overlap")
    return doc


def facts(doc):
    out = {}

    def add(key, number, path):
        out["smooth." + key] = dict(
            value=number,
            text=f"{number:,}" if isinstance(number, int) else f"{number:.3f}",
            source="smooth_measurements.json / " + path,
            tier="P",
        )

    for key, n in doc["constants"].items():
        add(key, n, f"constants.{key}")
    for probe, block in doc["probes"].items():
        for key in ("score_nondecreasing", "score_nonincreasing", "score_monotone", "spearman"):
            v = block["bandwidth"][key]
            if v is not None:
                add(
                    f"{probe}.bandwidth.{key}",
                    int(v) if isinstance(v, bool) else v,
                    f"probes.{probe}.bandwidth.{key}",
                )
        for key, n in block["literal_pca"]["metrics"].items():
            add(f"{probe}.literal.{key}", n, f"probes.{probe}.literal_pca.metrics.{key}")
        for arm, row in block["rows"].items():
            for key, n in row["metrics"].items():
                add(f"{probe}.{arm}.{key}", n, f"probes.{probe}.rows.{arm}.metrics.{key}")
            for key, ranks in block["ranks"].items():
                add(f"{probe}.{arm}.rank.{key}", ranks[arm], f"probes.{probe}.ranks.{key}.{arm}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old", type=Path, default=RESULTS)
    p.add_argument("--new", type=Path, default=ROOT / "smooth-results")
    p.add_argument("--sea", help="comma-separated SEA arms to require, in addition to all validated ones")
    p.add_argument("--status", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT / "smooth_measurements.json")
    p.add_argument("--facts", type=Path, default=ROOT / "smooth_figure_facts.json")
    args = p.parse_args()
    records = collect(args.old, args.new)
    fit_counts = {
        arm: sum(
            row.error is None
            for (probe, kind, net, aff, variant, bank), row in records.items()
            if kind == "sea-fit"
            and aff == arm
            and probe in PROBES
            and net in SEEDS
            and variant == "default"
            and bank in ("full", "half0", "half1")
        )
        for arm in SEA
    }
    expected_fits = len(PROBES) * len(SEEDS) * 3
    ready = {arm for arm, count in fit_counts.items() if count == expected_fits}
    requested = set(filter(None, (args.sea or "").split(",")))
    if requested - set(SEA):
        p.error(f"Unknown SEA affinities: {sorted(requested - set(SEA))}")
    arms = [*ORIGINAL, "linear", *(a for a in SEA if a in ready | requested)]
    if args.status:
        print(
            json.dumps(
                {
                    "grading": arms,
                    "sea_fits_completed": fit_counts,
                    "sea_fits_per_arm": expected_fits,
                    "missing": missing(records, arms),
                },
                indent=2,
            )
        )
        return
    doc = grade(records, arms)
    for path, data in ((args.out, doc), (args.facts, facts(doc))):
        path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    for probe, block in doc["probes"].items():
        print(probe, json.dumps(block["leaders"]))


if __name__ == "__main__":
    main()
