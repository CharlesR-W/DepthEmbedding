"""Independent audit of the follow-up's archived worker records and published table.

Run python rob/check_smooth.py from a checkout with the evidence archives. Pass
--workers-only to inspect an incomplete batch before aggregating it.
"""

import argparse
import gzip
import hashlib
import json
import math
import re
import struct
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from statistics import correlation, fmean
from xml.etree import ElementTree as ET

ROB = Path(__file__).resolve().parent
ASSETS = ROB.parent / "site/assets/x"
ORIGINAL = {"knn10", "knn15", "knn30", "ea100", "vmf5", "vmf20", "angular"}
SEEDS = ("c10-s0", "c10-s1")
PROBES = ("dev", "fresh")
PC = ("pca_unit", "pca_raw")
CLUSTER_FIDELITY = ("recall15", "split_ari", "seed_ari", "chi2_frac")
SITE_NAMES = ("stem", *(f"b{i}" for i in range(1, 10)), "pool", "logits")


def read(path):
    return json.loads(path.read_bytes())


def sha(doc):
    return hashlib.sha256(
        json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def equal(a, b, label):
    close = (
        math.isclose(a, b, rel_tol=2e-9, abs_tol=2e-10)
        if isinstance(a, float) or isinstance(b, float)
        else a == b
    )
    if not close:
        raise ValueError(f"{label}: {str(a)[:120]} vs {str(b)[:120]}")


def bounded(x, lo, hi, label):
    if not math.isfinite(x) or x < lo - 1e-8 or x > hi + 1e-8:
        raise ValueError(f"{label}: {x} outside [{lo}, {hi}]")


def workers():
    docs = {}
    for area, packed in (("results", "evidence"), ("smooth-results", "smooth-evidence")):
        for path in sorted((ROB / packed).glob("*.json.gz")):
            bundle = json.loads(gzip.decompress(path.read_bytes()))
            for row in bundle["records"]:
                name = f"{area}/{path.name[:-8]}/{row['unit']['name']}.json"
                docs[name] = row
        for path in sorted((ROB / area).glob("*/*.json")):
            if path.name == "MANIFEST.json":
                continue
            name = path.relative_to(ROB).as_posix()
            row = read(path)
            if name in docs:
                equal(sha(row), sha(docs[name]), name + " archive vs unpacked")
            docs[name] = row
    return docs


def recall(stat, n=2000, k=15):
    counts = stat["count_histogram"]
    equal(len(counts), k + 1, "neighbour overlap bins")
    equal(sum(counts), n, "recall image count")
    if any(type(x) is not int or x < 0 for x in counts):
        raise ValueError("Nonintegral or negative image count")
    observed = sum(i * c for i, c in enumerate(counts)) / (n * k)
    equal(observed, stat["mean"], "recall from image-level hit counts")
    chance = k / (n - 1)
    equal(chance, stat["chance"], "15 random neighbours")
    equal((observed - chance) / (1 - chance), stat["excess"], "adjusted recall")
    return observed


def space(stat, *, n=None):
    a, b = stat["rank_a"], stat["rank_b"]
    if not (0 < a <= 16 and 0 < b <= 16):
        raise ValueError(f"unexpected nonzero retained ranks {a}, {b}")
    ab, ba = stat["a_in_b"] * a, stat["b_in_a"] * b
    equal(ab, ba, "directional projector traces")
    equal(stat["nominal_k_share"], ab / 16, "nominal K support")
    obs = 2 * ab / (a + b)
    equal(stat["overlap"], obs, "rank-normalized overlap")
    bounded(ab, 0, min(a, b), "projector trace")
    chance = stat["chance"]
    bounded(chance, 0, 1, "permutation expected projector overlap")
    if n:
        # When both score matrices are centered in the evaluation rows, the
        # mean of the trace is r_A r_B /(N-1). This simpler expression does
        # not apply to the full uncentered normalized PCA or stacked map.
        equal(chance, 2 * a * b / ((a + b) * (n - 1)), "centered single-site permutation expectation")
    adjusted = (obs - chance) / (1 - chance)
    equal(adjusted, stat["excess"], "chance-adjusted projector overlap")
    return adjusted


def geometry(result):
    equal((result["images"], result["k"], result["neighbors"]), (2000, 16, 15), "projection/recall design")
    equal(tuple(r["site"] for r in result["sites"]), SITE_NAMES, "native site sequence")
    values = defaultdict(list)
    for i, r in enumerate(result["sites"]):
        equal(r["index"], i, "native site index")
        values["site_knn15"].append(space(r["knn15_joint"]))
        for mode, stat in r["recall"].items():
            values["recall15" if mode == "joint" else "recall15_" + mode].append(recall(stat))
        for pc in PC:
            p = r[pc]
            equal(p["rank_retained"], min(16, p["positive_rank"]), "PCA retained dimension")
            equal(len(p["retained_values"]), p["rank_retained"], "PCA eigenvalue count")
            if r["site"] == "logits":
                equal(p["width_bound"], 10, "logit output dimension")
                equal(
                    p["positive_rank"],
                    min(p["width_bound"], p["resolved_positive_at_tolerance"]),
                    "measured logit rank",
                )
                if p["positive_rank"] < p["width_bound"] and p["next_value"] > p["rank_threshold"]:
                    raise ValueError("positive logit direction incorrectly dropped")
            eig = p["retained_values"]
            if any(u < v for u, v in zip(eig, eig[1:])) or eig[-1] <= p["rank_threshold"]:
                raise ValueError("PCA includes a numerical null or is out of order")
            equal(p["captured_variance"], sum(eig) / p["trace"], "variance explained by resolved PCA")
            for cut in ("independent", "joint"):
                stat = p[cut]
                equal(stat["rank_b"], p["rank_retained"], "comparison uses resolved PCA support")
                values[pc + "_" + cut].append(space(stat))
                bounded(stat["activation_variance_captured"], 0, 1, "activation variance captured")
                # A rank-r trace cannot exceed the sum of the first r eigenvalues.
                if stat["rank_a"] <= len(eig):
                    if stat["activation_variance_captured"] > sum(eig[: stat["rank_a"]]) / p["trace"] + 3e-7:
                        raise ValueError("captured variance exceeds its PCA bound")
    out = {key: fmean(x) for key, x in values.items()}
    out["map_knn15"] = space(result["stacked_knn15"])
    if result["affinity"] == "knn15":
        equal(out["map_knn15"], 1.0, "stacked self comparison")
        equal(out["site_knn15"], 1.0, "site self comparison")
    return out


def pca_split(result):
    x = result["pca_split"]
    equal((x["k"], x["fit_images"]), (16, [1000, 1000]), "PCA split-fit design")
    equal(tuple(r["site"] for r in x["sites"]), SITE_NAMES, "PCA split site sequence")
    equal(len(set(x["evaluation_ids"])), 400, "PCA out-of-sample ID count")
    out = {}
    for pc in PC:
        for r in x["sites"]:
            v = r[pc]
            space(v, n=400)
            if r["site"] == "logits":
                for side in ("a", "b"):
                    bounded(v["rank_" + side], 1, v["train_rank_" + side], "OOS logit rank cannot grow")
                    bounded(v["train_rank_" + side], 1, 10, "logit PCA training width")
        for metric in ("overlap", "chance", "excess"):
            obs = fmean(r[pc][metric] for r in x["sites"])
            equal(obs, x["means"][pc][metric], "per-site PCA split " + metric)
            out[f"{pc}_split_{metric}"] = obs
    return out


def permutation(obs, draws, maximum=1.0):
    equal(len(draws), 39, "permutation draws")
    critical = sorted([*draws, obs])[37]
    return dict(
        threshold95=critical,
        calibrated=max(0, (obs - critical) / (maximum - critical)),
        p=(1 + sum(v >= obs for v in draws)) / 40,
        null_mean=fmean(draws),
    )


def cluster(x):
    obs = x["observed"]["ari"]
    null = x["within_class"]["ari"]
    bounded(obs, -1, 1, "held-out ARI")
    q = null["threshold95"]
    bounded(q, -1, 1, "within-class ARI critical value")
    calibrated = max(0, (obs - q) / (1 - q))
    equal(calibrated, null["calibrated"], "within-class calibration")
    equal(null["p"] * 40, round(null["p"] * 40), "conditional p resolution")
    return (obs, q, calibrated)


def index(docs):
    by_unit = {}
    eng = {}
    for origin, doc in docs.items():
        if not doc["ok"]:
            continue
        u = doc["unit"]
        if u["kind"] not in ("split", "split-extra", "selection", "smooth-reference", "smooth-geometry"):
            continue
        if "pilot" in origin or u.get("net") not in SEEDS:
            continue
        key = (u.get("probe", "dev"), u["kind"], u["net"], u.get("aff", "knn15"))
        val = doc["result"]
        if key in by_unit:
            equal(by_unit[key], val, "conflicting workers " + str(key))
        by_unit[key] = val
        if u["kind"] == "smooth-reference":
            eng[key] = pca_split(val)
        if u["kind"] == "smooth-geometry":
            eng[key] = geometry(val)
    return by_unit, eng


def sea_audit(docs):
    """Check every available successful numerical certificate independently of its pass flag."""

    def within(value, low, high, label):
        if not math.isfinite(value) or value < low or value > high:
            raise ValueError(f"{label}: {value} outside numerical gate [{low},{high}]")

    permitted = defaultdict(set)
    for origin, doc in docs.items():
        u = doc["unit"]
        if u["kind"] != "sea-site" or not doc["ok"]:
            continue
        r = doc["result"]
        passing = [a for a in r["attempts"] if a["passed"]]
        equal(len(passing), int(r["valid"]), origin + " outcome")
        if not passing:
            continue
        d = passing[0]["checks"]
        pp = int(u["aff"][3:])
        n = 2000 if u["bank"] == "full" else 1000
        equal(
            (d["target"], d["n"], len(set(r["train_ids"])), d["oos_count"]),
            (pp, n, n, 400),
            origin + " training and extension counts",
        )
        equal(r["site_name"], SITE_NAMES[u["site"]], origin + " site")
        for k in ("input_dtype", "probability_dtype", "potential_dtype", "bandwidth_dtype"):
            if not str(d[k]).endswith("float64"):
                raise ValueError(origin + " precision " + k)
        for part in (d, d["post"], d["masked_replay"], d["oos"]):
            within(part["entropy_shortfall"], 0, 2e-4, origin + " entropy deficit")
            within(part["active_entropy_error"], 0, 5e-4, origin + " active entropy error")
            within(part["complementarity"], 0, 2e-4, origin + " entropy complementarity")
            equal(
                max(0, math.log(pp) - part["entropy_min"]),
                part["entropy_shortfall"],
                origin + " entropy constraint",
            )
        for part, tolerance in ((d, 2e-5), (d["post"], 1e-10)):
            within(part["row_sum_error"], 0, tolerance, origin + " row mass")
            within(part["symmetry_error"], 0, 1e-10, origin + " symmetric mass")
            within(part["zero_diag_error"], 0, 1e-14, origin + " masked self")
        within(d["masked_replay"]["mass_error"], 0, 2e-5, origin + " restored training row")
        within(d["replay_l1_max"], 0, 2e-3, origin + " frozen replay")
        within(d["oos"]["mass_error"], 0, 2e-5, origin + " frozen held-out mass")
        if "stationarity_row_l1" in d:
            within(d["stationarity_row_l1"], 0, 2e-3, origin + " primal-dual stationarity")
            gap = d["primal_cost_scaled"] - d["dual_lower_bound_scaled"]
            equal(gap, d["primal_minus_dual_scaled"], origin + " duality gap")
            within(abs(gap), 0, 5e-4 * max(1, abs(d["primal_cost_scaled"])), origin + " relative duality gap")
            permitted[(u["probe"], u["net"], u["aff"], u["bank"], u["site"])].add(passing[0]["method"])
    return permitted


def grade(probe, arm, by_unit, eng):
    seed = by_unit[probe, "selection", SEEDS[1], arm]
    observed = seed["observed"]
    for scheme in ("free", "within_class"):
        vals = permutation(observed, seed[scheme + "_draws"])
        for k, v in vals.items():
            equal(v, seed[scheme][k], f"{probe}/{arm} {scheme} {k}")
    result = {
        "seed_calibrated": seed["free"]["calibrated"],
        "seed_observed": observed,
        "seed_threshold95": seed["free"]["threshold95"],
    }
    splits = []
    ratios = []
    aris = []
    geoms = []
    for net in SEEDS:
        split = by_unit[probe, "split", net, arm]
        extra = by_unit[probe, "split-extra", net, arm]
        geom = eng[probe, "smooth-geometry", net, arm]
        geoms.append(geom)
        ids = by_unit[probe, "smooth-reference", net, "knn15"]["pca_split"]["evaluation_ids"]
        equal(split["evaluation_ids"], ids, "PCA vs SLaTE test IDs")
        equal(extra["evaluation_ids"], ids, "split cluster test IDs")
        splits.append(fmean(split["curve"]["16"]["site_overlap"]))
        aris.append(cluster(extra["clusters"]))
        equal(aris[-1][0], split["clusters"]["ari"], "split ARI independent scoring")
        for half in split["retained"]:
            equal(
                (half["centroid_fit_images"], half["fit_images"], half["evaluation_images"]),
                (1000, 1000, 400),
                "partition bank sizes",
            )
            equal(sum(half["size"]), 12000, "partition contains the full native site chain")
            ratios.append(half["retained"] / half["bound"])
            for key, value in permutation(half["retained"], half["size_null"], half["bound"]).items():
                equal(value, half["size_calibration"][key], "size-matched partition calibration")
        if net == SEEDS[1]:
            ca = cluster(split["seed_clusters_oos"])
            for field, v in zip(("seed_ari", "seed_ari_threshold95", "seed_ari_calibrated"), ca):
                result[field] = v
    for i, field in enumerate(("split_ari", "split_ari_threshold95", "split_ari_calibrated")):
        result[field] = fmean(x[i] for x in aris)
    for field in geoms[0]:
        if field != "recall15_independent":
            result[field] = fmean(g[field] for g in geoms)
    result["split16"] = fmean(splits)
    result["original_score"] = (result["split16"] + result["seed_calibrated"]) / 2
    result["chi2_frac"] = fmean(ratios)
    return result, splits


def validate_solver_summary(docs):
    summary = read(ROB / "sne_validation.json")
    facts = read(ROB / "sne_figure_facts.json")
    # The static inventory is published from archived stages. Unpacked in-flight
    # stages can additionally be validated by --workers-only before they're pinned.
    stages = {p.name[:-8] for p in (ROB / "smooth-evidence").glob("*.json.gz")}
    frozen = {
        p: r
        for p, r in docs.items()
        if p.split("/")[0] == "smooth-results"
        and p.split("/")[1] in stages
        and r["unit"]["kind"] == "sea-site"
    }
    keys = ("probe", "aff", "net", "bank", "site")
    expected = {
        (p, a, n, b, i)
        for p in PROBES
        for a in ("sea15", "sea50", "sea150")
        for n in SEEDS
        for b in ("full", "half0", "half1")
        for i in range(12)
    }
    produced = defaultdict(list)
    pilots = defaultdict(dict)
    methods = ("torchdr64", "authors64", "dual64", "ea-dual64")
    measured_pilot = set()
    failed_rows = []
    trial_mass_defects = []
    for path, doc in sorted(frozen.items()):
        u = doc["unit"]
        ident = tuple(u[k] for k in keys)
        if "pilot" in path.split("/")[1]:
            measured_pilot.add(ident)
            for attempt in doc.get("result", {}).get("attempts", []):
                if "No module named" in (attempt["checks"].get("error") or ""):
                    continue
                pilots[attempt["method"]][ident] = attempt["passed"]
                if not attempt["passed"]:
                    diag = attempt["checks"]
                    if "row_sum_error" in diag:
                        trial_mass_defects.append(diag["row_sum_error"])
                    for row in diag.get("worst_rows", []):
                        failed_rows.append(
                            (abs(row["row_mass"] - 1.0), doc["result"]["train_ids"][row["index"]], row)
                        )
        else:
            produced[ident].append(doc)
    equal(set(map(tuple, summary["missing"])), expected - set(produced), "missing SEA site identities")
    equal(len(summary["sites"]), len(produced), "one published row for each attempted production site")
    for item in summary["sites"] + summary["pilot"]:
        path = "smooth-results/" + item["source"]
        doc = frozen[path]
        u = doc["unit"]
        equal(item["sha256"], sha(doc), path + " pinned worker")
        equal(tuple(item[k] for k in keys), tuple(u[k] for k in keys), path + " scientific unit")
        raw = doc.get("result", {})
        equal(item["valid"], bool(doc["ok"] and raw.get("valid")), path + " eligibility")
        for a in item["attempts"]:
            trial = next(t for t in raw["attempts"] if t["method"] == a["method"])
            for w in a["worst_rows"]:
                equal(w["cifar_id"], raw["train_ids"][w["index"]], path + " offending CIFAR image")
            for k, v in a["checks"].items():
                equal(v, trial["checks"][k], path + " diagnostic " + k)
    values = {"sne.expected": len(expected), "sne.pilot.cases": len(measured_pilot)}
    if failed_rows:
        err, identity, raw = max(failed_rows, key=lambda case: case[0])
        equal(err, max(trial_mass_defects), "worst retained row attains the largest finite pilot mass defect")
        values.update(
            {
                "sne.pilot.worst.cifar_id": identity,
                "sne.pilot.worst.row_mass": raw["row_mass"],
                "sne.pilot.worst.entropy": raw["entropy"],
            }
        )
    for m in methods:
        prefix = "sne.pilot." + m.replace("-", "_")
        values[prefix + ".tried"] = len(pilots[m])
        values[prefix + ".passed"] = sum(pilots[m].values())
    nvalid = 0
    for arm in ("sea15", "sea50", "sea150"):
        group = {k: rs for k, rs in produced.items() if k[1] == arm}
        passed = []
        for k, rs in group.items():
            successes = [r for r in rs if r["ok"] and r["result"]["valid"]]
            if len(successes) > 1:
                raise ValueError(f"Duplicate valid SEA site receipts for {k}")
            if successes:
                passed.append(successes[0]["result"]["attempts"][-1])
        prefix = "sne." + arm + "."
        values[prefix + "expected"] = sum(k[1] == arm for k in expected)
        values[prefix + "measured"] = len(group)
        values[prefix + "valid"] = len(passed)
        nvalid += len(passed)
        for m in methods:
            values[prefix + m.replace("-", "_")] = sum(a["method"] == m for a in passed)
        for field in (
            "row_sum_error",
            "symmetry_error",
            "entropy_shortfall",
            "active_entropy_error",
            "complementarity",
            "replay_l1_max",
            "oos_mass_error",
            "stationarity_row_l1",
            "primal_minus_dual_scaled",
        ):
            sampled = [abs(a["checks"][field]) for a in passed if field in a["checks"]]
            if sampled:
                values[prefix + "max_" + field] = max(sampled)
        if passed:
            values[prefix + "max_post_mass"] = max(a["checks"]["post"]["row_sum_error"] for a in passed)
    values["sne.valid"] = nvalid
    equal(set(values), set(facts), "solver facts cover every emitted number")
    for key, number in values.items():
        f = facts[key]
        equal(f["value"], number, key)
        equal(f["text"], str(number) if isinstance(number, int) else f"{number:.3g}", key + " rendered value")
        filename, address = f["source"].split(" / ")
        equal(filename, "sne_validation.json", key + " provenance")
        target = summary
        for part in address.split("."):
            target = target[part]
        equal(number, target, key + " source address")
    return facts


def site_bandwidths(probe, arm, docs):
    widths = {}
    for net in SEEDS:
        entries = [
            doc
            for path, doc in docs.items()
            if doc["ok"]
            and "pilot" not in path
            and doc["unit"].get("probe", "dev") == probe
            and doc["unit"].get("net") == net
            and doc["unit"].get("aff") == arm
            and doc["unit"].get("bank", "full") == "full"
            and doc["unit"].get("variant", "default") == "default"
        ]
        if arm.startswith("sea"):
            by_site = {
                e["unit"]["site"]: e["result"]["attempts"][-1]["checks"]["post"]["entropy_median"]
                for e in entries
                if e["unit"]["kind"] == "sea-site" and e["result"]["valid"]
            }
            equal(set(by_site), set(range(12)), "SEA bandwidth sites")
            values = [by_site[i] for i in range(len(SITE_NAMES))]
        else:
            fits = [e for e in entries if e["unit"]["kind"] == "fit"]
            if not fits:
                raise ValueError(f"Missing full-fit bandwidth source for {probe}/{arm}/{net}")
            values = [s["entropy_median"] for s in fits[0]["result"]["diagnostics"]]
        widths[net] = {}
        for site, value in zip(SITE_NAMES, values, strict=True):
            bounded(value, 0, math.log(1999), "nonlazy site walk entropy")
            widths[net][site] = math.exp(value)
    return widths


def packed_geometry(probe, arm, row, units, widths):
    by_site = defaultdict(lambda: defaultdict(list))
    for net in SEEDS:
        worker = units[probe, "smooth-geometry", net, arm]
        label = f"{probe}/{arm}/{net}"
        out = row["by_seed"][net]["geometry"]
        equal(out["stacked_knn15"], worker["stacked_knn15"], label + " exported stacked directions")
        equal(out["means"], worker["means"], label + " exported geometry means")
        for exported, site in zip(out["sites"], worker["sites"], strict=True):
            key = site["site"]
            equal(exported["site"], key, label + " site ID")
            equal(exported["cutoff_gap"], site["site_cutoff_gap"], label + " cutoff gap")
            for pc in PC:
                for field, v in exported[pc].items():
                    equal(site[pc][field], v, label + " " + key + " " + pc + " " + field)
                for mode in ("joint", "independent"):
                    by_site[key][pc + "_" + mode].append(space(site[pc][mode]))
            for field, v in exported["knn15_joint"].items():
                equal(v, site["knn15_joint"][field], label + " exported kNN proximity")
            for mode, stats in exported["recall"].items():
                for field, v in stats.items():
                    equal(v, site["recall"][mode][field], label + " exported recall")
            by_site[key]["knn15_joint"].append(space(site["knn15_joint"]))
            by_site[key]["recall15"].append(recall(site["recall"]["joint"]))
            if widths:
                by_site[key]["effective_neighbors"].append(widths[net][key])
                equal(
                    widths[net][key],
                    row["by_seed"][net]["effective_neighbors"][key],
                    label + " site bandwidth",
                )
    if "site_means" in row:
        for site, stats in by_site.items():
            for key, values in stats.items():
                equal(fmean(values), row["site_means"][site][key], probe + " " + arm + " " + site + " " + key)


def midranks(values):
    return [1 + sum(w < v for w in values) + (values.count(v) - 1) / 2 for v in values]


def fixed_text(value, places):
    return str(Decimal(str(float(value))).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def two_sig(value):
    if value == 0:
        return "0"
    decimal = Decimal(str(value))
    exponent = decimal.adjusted()
    rounded = decimal.quantize(Decimal(1).scaleb(exponent - 1), rounding=ROUND_HALF_UP)
    exponent = rounded.adjusted()
    if -3 <= exponent < 3:
        return fixed_text(value, max(0, 1 - exponent))
    sup = str(exponent).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{rounded.scaleb(-exponent):.1f} × 10{sup}"


def figure_values(doc, docs):
    derived = {}

    def add(key, value, display, src):
        derived["smooth.fig." + key] = {"value": value, "text": display, "tier": "P", "source_file": src}

    for probe in PROBES:
        rows = {a: r["metrics"] for a, r in doc["probes"][probe]["rows"].items()}
        for arm, metrics in rows.items():
            val = metrics["effective_neighbors"]
            add(f"{probe}.{arm}.width", val, fixed_text(val, 0), "smooth_measurements.json")
        for group, arms in (("conv", sorted(ORIGINAL | {"linear"})), ("all", doc["arms"])):
            add(f"{probe}.n_{group}", len(arms), str(len(arms)), "smooth_measurements.json")
            for x, metrics in (
                ("split16", ("pca_unit_independent", "recall15", "map_knn15")),
                ("effective_neighbors", ("split16", "recall15", "pca_unit_independent", "seed_calibrated")),
            ):
                for y in metrics:
                    rho = correlation(
                        midranks([rows[a][x] for a in arms]), midranks([rows[a][y] for a in arms])
                    )
                    label = "width" if x == "effective_neighbors" else x
                    add(
                        f"{probe}.rho_{group}.{label}.{y}",
                        rho,
                        fixed_text(rho, 2),
                        "smooth_measurements.json",
                    )
        ds = [
            abs(rows["linear"][k] - rows["angular"][k])
            for k in (
                "split16",
                "seed_calibrated",
                "original_score",
                "pca_unit_independent",
                "map_knn15",
                "recall15",
            )
        ]
        add(probe + ".linear_angular.maxdiff6", max(ds), fixed_text(max(ds), 3), "smooth_measurements.json")
        delta = rows["vmf5"]["original_score"] - rows["linear"]["original_score"]
        add(
            probe + ".vmf5_minus_linear.original_score",
            delta,
            fixed_text(delta, 3),
            "smooth_measurements.json",
        )
    samples = {}
    production = defaultdict(dict)
    stages = {pack.name[:-8] for pack in (ROB / "smooth-evidence").glob("*.json.gz")}
    for source, r in sorted(docs.items()):
        area, stage, name = source.split("/", 2)
        u = r["unit"]
        if area != "smooth-results" or stage not in stages or u["kind"] != "sea-site":
            continue
        key = tuple(u[k] for k in ("probe", "aff", "net", "bank", "site"))
        if "pilot" in stage:
            for a in r.get("result", {}).get("attempts", []):
                if "No module named" not in (a["checks"].get("error") or ""):
                    samples[key, a["method"]] = (a, r["result"]["train_ids"])
        else:
            success = r["ok"] and r["result"]["valid"]
            production[key[:2]][key] = production[key[:2]].get(key, False) or success
    for method in ("torchdr64", "authors64", "dual64", "ea-dual64"):
        failed = sum(not entry["passed"] for (key, m), (entry, ids) in samples.items() if m == method)
        add("sne.pilot." + method.replace("-", "_") + ".failed", failed, str(failed), "sne_validation.json")
    for (key, method), (attempt, ids) in samples.items():
        probe, aff, net, bank, site = key
        stem = f"sne.pilot.{probe}.{aff}.{net}.{bank}.s{site}.{method}."
        checks = attempt["checks"]
        for k in ("row_sum_error", "active_entropy_error", "complementarity"):
            if k in checks:
                add(stem + k, checks[k], two_sig(checks[k]), "sne_validation.json")
        if not attempt["passed"] and checks.get("worst_rows"):
            worst = max(checks["worst_rows"], key=lambda w: abs(w["row_mass"] - 1))
            identity = ids[worst["index"]]
            add(stem + "worst.cifar_id", identity, str(identity), "sne_validation.json")
            for k, digits, value in (
                ("worst.row_mass", 4, worst["row_mass"]),
                ("worst.entropy", 3, worst["entropy"]),
                ("entropy_target", 3, math.log(int(aff[3:]))),
            ):
                add(stem + k, value, fixed_text(value, digits), "sne_validation.json")
    for probe in PROBES:
        for arm in ("sea15", "sea50", "sea150"):
            group = production[probe, arm]
            for label, n in (("measured", len(group)), ("valid", sum(group.values()))):
                add(f"sne.{arm}.{probe}.{label}", n, str(n), "sne_validation.json")
    return derived


def check_figure_points(fragment, doc):
    """Invert the labeled axes and compare the actual development/fresh line endpoints."""
    block = re.search(r"<!-- gen:smooth-fig -->(.*?)<!-- /gen:smooth-fig -->", fragment, re.S)
    if not block:
        raise ValueError("Missing follow-up figure")
    svg = ET.fromstring(re.search(r"<svg\b.*?</svg>", block[1], re.S)[0])
    fields = ("split16", "recall15", "pca_unit_independent")
    titles = [float(e.get("y")) for e in svg.iter("text") if e.get("class") == "xch-label"]
    equal(len(titles), len(fields), "number of measured-width panels")
    ticks = [e for e in svg.iter("text") if e.get("class") == "xch-tick"]
    xticks = [t for t in ticks if t.get("text-anchor") == "middle"]
    x0, x1 = xticks[0], xticks[-1]

    def location(value, t0, t1, axis, log=False):
        transform = math.log10 if log else float
        a, b = transform(float(t0.text.replace(",", ""))), transform(float(t1.text.replace(",", "")))
        p, q = float(t0.get(axis)), float(t1.get(axis))
        return p + (transform(value) - a) * (q - p) / (b - a)

    def close(lhs, rhs):
        # Coordinates and tick locations are printed to 0.1 SVG unit.
        return all(abs(x - y) < 0.25 for x, y in zip(lhs, rhs, strict=True))

    for ix, key in enumerate(fields):
        top = titles[ix]
        bot = titles[ix + 1] if ix + 1 < len(fields) else float(xticks[0].get("y"))
        ys = [t for t in ticks if t.get("text-anchor") == "end" and top < float(t.get("y")) < bot]
        y0, y1 = ys[0], ys[-1]
        links = [
            l
            for l in svg.iter("line")
            if "opacity:.55" in l.get("style", "") and top < float(l.get("y1")) < bot
        ]
        fresh = [
            c for c in svg.iter("circle") if c.get("class") == "xch-dot" and top < float(c.get("cy")) < bot
        ]
        old = [c for c in svg.iter("circle") if c.get("r") == "2.6" and top < float(c.get("cy")) < bot]
        equal((len(links), len(fresh), len(old)), (len(doc["arms"]),) * 3, key + " arm markers")
        for arm in doc["arms"]:
            ends = []
            for probe, marks in (("dev", old), ("fresh", fresh)):
                vals = doc["probes"][probe]["rows"][arm]["metrics"]
                point = (
                    location(vals["effective_neighbors"], x0, x1, "x", True),
                    location(vals[key], y0, y1, "y") - 4,
                )
                for j, c in enumerate(marks):
                    if close(point, [float(c.get("cx")), float(c.get("cy"))]):
                        marks.pop(j)
                        break
                else:
                    raise ValueError(f"{probe} {arm} {key}: dot not at the measured value")
                ends.extend(point)
            for j, l in enumerate(links):
                if close(ends, [float(l.get(k)) for k in ("x1", "y1", "x2", "y2")]):
                    links.pop(j)
                    break
            else:
                raise ValueError(f"{arm} {key}: wrong development–fresh pairing")


def check_published_followup(expected, doc):
    page = ROB.parent / "site/content/experiments/robustness.html"
    pagefacts = read(ASSETS / "robustness.facts.json")
    tokens = set(
        re.findall(r"\{\{\s*fact:x\.robustness\.((?:smooth|sne)\.[^{}\s]+)\s*\}\}", page.read_text())
    )
    for token in tokens:
        if token not in expected:
            raise ValueError("Follow-up token lacks a worker-data check: " + token)
        want = expected[token]
        hard = pagefacts[token]
        equal(hard["value"], want["value"], token + " published value")
        equal(hard["tier"], want["tier"], token + " published tier")
        text = want["text"]
        if token.startswith("sne.") and isinstance(want["value"], float) and "e-" in text:
            text = two_sig(want["value"])
        equal(hard["text"], text, token + " printed precision")
        pfile, ppath = hard["source"].split(" / ", 1)
        if not ppath:
            raise ValueError(token + " missing field reference")
        if "source_file" in want:
            equal(Path(pfile).name, want["source_file"], token + " figure source")
        else:
            sfile, spath = want["source"].split(" / ", 1)
            equal((Path(pfile).name, ppath), (Path(sfile).name, spath), token + " published source")
    if tokens:
        check_figure_points(page.read_text(), doc)
    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers-only", action="store_true")
    parser.add_argument("--report", type=Path, default=ROB / "smooth_measurements.json")
    parser.add_argument("--facts", type=Path, default=ROB / "smooth_figure_facts.json")
    args = parser.parse_args()
    docs = workers()
    units, eng = index(docs)
    certificates = sea_audit(docs)
    print("Validated archived geometry/reference records:", len(eng))
    if args.workers_only:
        print("Distinct SEA sites with objective and replay certificates:", len(certificates))
        return
    doc = read(args.report)
    published = read(args.facts)
    checked = {}

    def fact(key, val):
        name = "smooth." + key
        equal(published[name]["value"], val, name)
        expected = f"{val:,}" if type(val) is int else f"{val:.3f}"
        equal(published[name]["text"], expected, name + " displayed precision")
        filename, address = published[name]["source"].split(" / ")
        equal(Path(filename).name, args.report.name, name + " measurement source")
        target = doc
        for key_part in address.split("."):
            target = target[key_part]
        equal(target, val, name + " cited measurement")
        checked[name] = val

    arms = doc["arms"]
    if len(set(arms)) != len(arms) or not ORIGINAL | {"linear"} <= set(arms):
        raise ValueError("Missing, repeated or unexpected benchmark arms")
    for arm in set(arms) - ORIGINAL - {"linear"}:
        if arm not in ("sea15", "sea50", "sea150"):
            raise ValueError("Unknown SEA arm " + arm)
        for probe in PROBES:
            for net in SEEDS:
                for bank in ("full", "half0", "half1"):
                    fits = [
                        r["result"]
                        for r in docs.values()
                        if r["ok"]
                        and r["unit"]["kind"] == "sea-fit"
                        and [r["unit"][f] for f in ("probe", "net", "aff", "bank")] == [probe, net, arm, bank]
                    ]
                    if not fits:
                        raise ValueError(
                            f"Missing independently validated joint fit for {probe},{net},{arm},{bank}"
                        )
                    for fit in fits:
                        equal(len(fit["methods"]), 12, "SEA complete native chain")
                        for i, method in enumerate(fit["methods"]):
                            if method not in certificates[probe, net, arm, bank, i]:
                                raise ValueError(
                                    f"Missing sitewise certificate for {probe},{net},{arm},{bank},{i},{method}"
                                )
    complete = {
        a
        for a in ("sea15", "sea50", "sea150")
        if all(
            (probe, kind, net, a) in units
            for probe in PROBES
            for kind in ("smooth-geometry", "split", "split-extra", "selection")
            for net in (SEEDS[1:] if kind == "selection" else SEEDS)
        )
    }
    equal(set(arms), ORIGINAL | {"linear"} | complete, "all completed SEA arms represented")
    pinned = set()
    for probe in PROBES:
        block = doc["probes"][probe]
        pca_sources = block["literal_pca"]["sources"]
        pinned.update(pca_sources)
        equal(
            {(docs[path]["unit"]["kind"], docs[path]["unit"]["net"]) for path in pca_sources},
            {("smooth-reference", n) for n in SEEDS},
            "PCA reference sources " + probe,
        )
        for arm, row in block["rows"].items():
            listed = set()
            for path in row["sources"]:
                u = docs[path]["unit"]
                equal(u.get("probe", "dev"), probe, "pinned probe " + path)
                equal(u["aff"], arm, "pinned affinity " + path)
                listed.add((u["kind"], u["net"], u.get("bank", "full"), u.get("site")))
                pinned.add(path)
            expected = {
                (kind, n, "full", None) for n in SEEDS for kind in ("smooth-geometry", "split", "split-extra")
            }
            expected.add(("selection", SEEDS[1], "full", None))
            if arm.startswith("sea"):
                expected |= {("sea-fit", n, bank, None) for n in SEEDS for bank in ("full", "half0", "half1")}
                expected |= {("sea-site", n, "full", i) for n in SEEDS for i in range(12)}
            else:
                expected |= {("fit", n, "full", None) for n in SEEDS}
            equal(listed, expected, probe + "/" + arm + " sources for every score, fit and width")
    equal(pinned, set(doc["source_sha256"]), "exact set of pinned follow-up sources")
    for origin, pin in doc["source_sha256"].items():
        equal(sha(docs[origin]), pin, origin)
    for k, v in dict(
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
    ).items():
        fact(k, v)
        equal(doc["constants"][k], v, k)
    eval_ids = {}
    for probe in PROBES:
        block = doc["probes"][probe]
        derived = {}
        ids = units[probe, "smooth-reference", SEEDS[0], "knn15"]["pca_split"]["evaluation_ids"]
        equal(
            ids,
            units[probe, "smooth-reference", SEEDS[1], "knn15"]["pca_split"]["evaluation_ids"],
            probe + " ordered evaluation bank",
        )
        equal(
            block["eval_ids_sha256"],
            hashlib.sha256(struct.pack("<400q", *ids)).hexdigest(),
            probe + " ID hash",
        )
        eval_ids[probe] = set(ids)
        for arm in arms:
            values, splits = grade(probe, arm, units, eng)
            widths = site_bandwidths(probe, arm, docs) if "bandwidth" in block else {}
            if widths:
                values["effective_neighbors"] = fmean(v for sites in widths.values() for v in sites.values())
            packed_geometry(probe, arm, block["rows"][arm], units, widths)
            equal(set(values), set(block["rows"][arm]["metrics"]), arm + " metric names")
            for k, v in values.items():
                equal(block["rows"][arm]["metrics"][k], v, f"{probe}.{arm}.{k}")
                fact(f"{probe}.{arm}.{k}", v)
            for seen, v in zip(block["rows"][arm]["split_by_seed"], splits, strict=True):
                equal(seen, v, "split by seed")
            derived[arm] = values
        if "bandwidth" in block:
            b = block["bandwidth"]
            order = sorted(arms, key=lambda a: derived[a]["effective_neighbors"])
            widths = [derived[a]["effective_neighbors"] for a in order]
            scores = [derived[a]["original_score"] for a in order]
            equal(b["arms_in_order"], order, probe + " ascending observed bandwidth")
            up = all(x <= y for x, y in zip(scores, scores[1:]))
            down = all(x >= y for x, y in zip(scores, scores[1:]))
            stats = dict(
                score_nondecreasing=int(up),
                score_nonincreasing=int(down),
                score_monotone=int(up or down),
                spearman=correlation(midranks(widths), midranks(scores)),
            )
            for key, v in stats.items():
                fact(probe + ".bandwidth." + key, v)
                equal(b[key], v, probe + " bandwidth " + key)
        for pc in PC:
            literal = {f"{pc}_recall15": derived["knn15"][f"recall15_{pc}"]}
            for key in ("overlap", "chance", "excess"):
                m = f"{pc}_split_{key}"
                literal[m] = fmean(eng[probe, "smooth-reference", net, "knn15"][m] for net in SEEDS)
            bound = (1.0 + literal[f"{pc}_split_overlap"]) / 2
            literal[f"{pc}_original_score_upper_bound"] = bound
            literal[f"{pc}_upper_bound_minus_vmf5"] = bound - derived["vmf5"]["original_score"]
            for m, v in literal.items():
                equal(block["literal_pca"]["metrics"][m], v, probe + " literal PCA")
                fact(probe + ".literal." + m, v)
        for key, ranks in block["ranks"].items():
            expected = {
                a: 1 + sum(other[key] > r[key] + 1e-12 for other in derived.values())
                for a, r in derived.items()
            }
            equal(ranks, expected, probe + " ranks " + key)
            winners = {a for a, rank in expected.items() if rank == 1}
            equal(set(block["leaders"][key]), winners, probe + " leaders " + key)
            for arm, rank in expected.items():
                fact(f"{probe}.{arm}.rank.{key}", rank)
        equal(
            block["linear_wins_original"],
            "linear" in block["leaders"]["original_score"],
            "linear primary endpoint",
        )
        for key in CLUSTER_FIDELITY:
            equal(
                block["vmf5_leads_fidelity"][key], "vmf5" in block["leaders"][key], probe + " fidelity " + key
            )
    equal(eval_ids["dev"] & eval_ids["fresh"], set(), "disjoint follow-up probes")
    equal(set(checked), set(published), "all emitted follow-up facts audited")
    solver_facts = validate_solver_summary(docs)
    tokens = check_published_followup(published | solver_facts | figure_values(doc, docs), doc)
    print(
        f"Verified {len(arms)} arms on each probe, {len(checked)} benchmark facts, {len(solver_facts)} solver facts, and {len(tokens)} published follow-up tokens."
    )


if __name__ == "__main__":
    main()
