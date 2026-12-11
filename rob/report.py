"""Package measured comparisons with exact input references. No hand-entered results.

python -m rob.report --status
python -m rob.report --selection rob/selection.json --out site/assets/x --id robustness
"""

from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
import json
import math
import os
from pathlib import Path
import re
import tempfile

from rob.design import AFF, NETS, units
from rob.selection import ROOT, RESULTS, FROZEN, arm_components, decision, load_records, rec_for

KS = (4, 8, 16, 32, 64, 128, 256)
BASELINE = "knn15"
LADDER = ("fractional", "dtw", "rotation", "scale", "site_rotation", "site_linear")
TAUS = ("0.5", "1.0", "2.0")
COUPLINGS = ("0.015625", "0.0625", "0.25", "1", "4", "16", "64", "separate", "average")


def atomic_json(path, doc, pretty=False):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            json.dump(
                doc,
                tmp,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
                indent=2 if pretty else None,
                separators=None if pretty else (",", ":"),
            )
            tmp.write("\n")
        except BaseException:
            name.unlink(missing_ok=True)
            raise
    os.replace(name, path)


def token(s):
    return re.sub("[^a-z0-9_]+", "_", str(s).lower()).strip("_")


class Facts:
    def __init__(self):
        self.rows = {}

    def add(self, key, value, source, places=3):
        if value is None:
            return
        if key in self.rows:
            raise ValueError(f"Duplicate fact {key}")
        if not re.fullmatch(r"[a-z0-9_]+(?:\.[a-z0-9_]+)*", key):
            raise ValueError(f"Invalid fact name {key}")
        if isinstance(value, str):
            text = value
        elif type(value) is int:
            text = f"{value:,}"
        else:
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite fact {key}")
            rounded = Decimal(str(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
            text = f"{(abs(rounded) if rounded == 0 else rounded):.{places}f}"
        self.rows[key] = dict(value=value, text=text, tier="P", source=source)

    def mapping(self, prefix, values, source):
        for k, v in values.items():
            if (isinstance(v, (int, float)) and not isinstance(v, bool)) or v is None:
                self.add(f"{prefix}.{token(k)}", v, source + " / " + str(k))


def unit_status(records, arms, fresh_arms):
    result = {}
    for probe, names in [("dev", arms), ("fresh", fresh_arms)]:
        if not names:
            continue
        for stage in (
            ("inputs", "qdg", "fits", "scores", "controls", "control-scores", "coupling-extra", "split-extra")
            if probe == "dev"
            else ("inputs", "qdg", "fits", "scores", "split-extra")
        ):
            missing = []
            failed = []
            finished = 0
            for u in units(stage, names, probe):
                k = (
                    probe,
                    u["kind"],
                    u["net"],
                    u.get("aff", "knn15"),
                    u.get("variant", "default"),
                    u.get("bank", "full"),
                )
                r = records.get(k)
                if r is None:
                    missing.append(u["name"])
                elif r.error:
                    failed.append(r.source)
                else:
                    finished += 1
            result[probe + "-" + stage] = dict(
                complete=finished,
                missing=missing,
                failed=failed,
                expected=finished + len(missing) + len(failed),
            )
    return result


def compact_curve(curve):
    data = {}
    for k, v in curve.items():
        row = {
            f: v[f] for f in ("overlap", "chance", "excess", "gap_a", "gap_b", "free", "within_class") if f in v
        }
        for f in ("rank_a", "rank_b", "energy_a", "energy_b", "site_overlap"):
            arr = v[f]
            row[f] = arr
            row[f + "_range"] = [min(arr), max(arr)]
        data[k] = row
    return data


def retention(row):
    return {k: v for k, v in row.items() if k not in ("size_null", "size")}


def cluster_rows(rows):
    # The t->0 coupling has a separate retained-information partition per
    # network and native site. Finite couplings have one per network.
    return [cluster_rows(r) if isinstance(r, list) else retention(r) for r in rows]


def qdg_facts(facts, prefix, row, source):
    for typ in ("ari", "matched_jaccard"):
        by_site = row["per_site_" + typ]
        if not by_site or not math.isclose(sum(by_site) / len(by_site), row["mean_" + typ], abs_tol=1e-10):
            raise ValueError(f"QDG field disagrees with its site mean at {source} / {typ}")
        facts.add(prefix + ".mean_" + typ, row["mean_" + typ], source + " / mean_" + typ)
        facts.add(prefix + ".min_" + typ, min(by_site), source + " / minimum across per_site_" + typ)
        facts.add(prefix + ".max_" + typ, max(by_site), source + " / maximum across per_site_" + typ)
    facts.add(prefix + ".images", row["images"], source + " / images")


def interval(facts, prefix, metric, values, sources):
    """Descriptive extrema, labelled by network. All nets must be accounted for by caller."""
    if any(v is None for v in values.values()) or not values:
        return None
    lo = min(values, key=values.get)
    hi = max(values, key=values.get)
    src = f"Across {len(values)} named networks from {', '.join(sources)} / {metric}"
    for edge, net in [("min", lo), ("max", hi)]:
        facts.add(f"{prefix}.{edge}", values[net], src)
        facts.add(f"{prefix}.{edge}_net", net, src)
    return dict(min=values[lo], min_net=lo, max=values[hi], max_net=hi)


def score_checks(r):
    """Reject an incomplete successful row before treating it as a measured family."""
    x = r.result
    probe, kind, net, arm, variant, bank = r.key
    if kind == "pair":
        if x["k"] != 16 or x["draws"] != 39 or x["n_train"] != 1000 or x["n_test"] != 1000:
            raise ValueError(f"Unexpected pair design: {r.source}")
        for rung in LADDER:
            metrics = (
                (
                    "overlap",
                    "jaccard",
                    "containment",
                    "ari",
                    "ami",
                    "co_jaccard",
                    "kernel",
                    "displacement_kernel",
                )
                if rung in ("fractional", "dtw")
                else (
                    "cosine",
                    "relative_residual",
                    "explained",
                    "displacement",
                    "kernel",
                    "displacement_kernel",
                )
            )
            for m in metrics:
                key = f"{rung}_{m}"
                v = x["observed"][key]
                if v is not None and m != "relative_residual":
                    for null in ("free", "within_class"):
                        if x[null][key]["threshold95"] is None:
                            raise ValueError(f"Missing {key} null in {r.source}")
        for row in x["retained"]:
            if len(row["size_null"]) != row["draws"] or row["draws"] != 39:
                raise ValueError(f"Partition null: {r.source}")
    if kind in ("split", "pair"):
        ks = KS if arm == BASELINE and probe == "dev" and variant == "default" else KS[:4]
        for k in ks:
            v = x["curve"][str(k)]
            if v["overlap"] is None or v["excess"] is None or v["gap_a"] is None or v["gap_b"] is None:
                raise ValueError(f"Incomplete K curve: {r.source} K={k}")
    if kind == "raw":
        for key in (
            "knn_overlap",
            "knn_jaccard",
            "cka",
            "rsa",
            "procrustes",
            "svcca_train",
            "svcca_heldout",
            "spherical_ari",
            "spherical_ami",
            "spherical_co_jaccard",
        ):
            if x["mean"][key] is None or any(x["null"][n][key]["p"] is None for n in ("free", "within")):
                raise ValueError(f"Incomplete raw {key}: {r.source}")
        if x["draws"] != 39 or {len(x["train_ids"]), len(x["evaluation_ids"])} != {200}:
            raise ValueError(f"Raw design: {r.source}")
    if kind == "coupling" and set(x["settings"]) != set(COUPLINGS):
        raise ValueError(f"Missing coupling: {r.source}")


def confirmation(records, frozen):
    names = [frozen["winner"], frozen["fresh_comparator"]]
    comp, _, _, _, fresh_ids = arm_components(records, names, "fresh")
    dev_ids = rec_for(records, "dev", "split", NETS[0], frozen["winner"]).result["evaluation_ids"]
    if set(fresh_ids) & set(dev_ids):
        raise ValueError("Fresh and development evaluation identities intersect")
    prepare = [rec_for(records, "fresh", "prepare", n, BASELINE) for n in NETS[:2]]
    groups = [p.result["ids"] for p in prepare]
    if groups[0] != groups[1] or groups[0][2000:] != fresh_ids or len(set(groups[0])) != 2400:
        raise ValueError("Fresh evaluation/source ids disagree with the saved fits")
    # Source the development IDs from any development preparation on the same
    # common probe; the original seed-pair preparation was a pilot.
    dev_preps = [r for r in records.values() if r.key[:2] == ("dev", "prepare") and not r.error]
    if not dev_preps:
        raise ValueError("Missing full development probe identity source")
    ids = dev_preps[0].result["ids"]
    if (
        any(r.result["ids"] != ids for r in dev_preps)
        or ids[2000:] != dev_ids
        or len(set(ids)) != 2400
        or set(ids) & set(groups[0])
    ):
        raise ValueError("Fresh and development fitting/evaluation groups disagree or intersect")
    winner, cmp = names
    delta = {m: comp[winner][m] - comp[cmp][m] for m in ("score", "split", "seed_calibrated")}
    return dict(
        arms=comp,
        winner=winner,
        comparator=cmp,
        delta=delta,
        composite_improved=delta["score"] > 0,
        identity_sources=[r.source for r in [*prepare, dev_preps[0]]],
        identity_intersection=0,
    )


def summarize(records, attempts, frozen):
    facts = Facts()
    f = facts.add
    arms = frozen["arms"]
    fresh = [frozen["winner"], frozen["fresh_comparator"]]
    bag = dict(
        schema=1,
        arms=arms,
        excluded=frozen["dropped"],
        reference=NETS[0],
        status=unit_status(records, arms, fresh),
        selection=frozen,
        confirmation=None,
        coupling_spectra={},
        split_nulls={},
        curves={},
        pairs={},
        splits={},
        raw={},
        couplings={},
        controls={},
        fits={},
        ranges={},
        sources={},
    )
    for probe, comp in [("dev", frozen["components"])]:
        for arm, row in comp.items():
            prefix = f"affinity.{probe}.{arm}"
            src = ", ".join(row["sources"])
            facts.mapping(prefix, row, src)
            for key in ("seed_free", "seed_within"):
                facts.mapping(prefix + "." + key, row[key], src)
            for i, v in enumerate(row["split_by_seed"]):
                f(f"{prefix}.split_seed{i}", v, row["sources"][i] + " / curve.16.overlap")
    f("selection.winner", frozen["winner"], "selection.json / synchronized development selection")
    f("selection.comparator", frozen["fresh_comparator"], "selection.json / comparator frozen on development")
    f("selection.arms", len(arms), "selection.json / arms")
    facts.mapping(
        "selection.null",
        frozen["selection_null"]["selected_null"],
        "selection.json / selection_null.selected_null",
    )
    confirm_keys = [
        ("fresh", kind, net, arm, "default", "full")
        for arm in fresh
        for kind, net in [("selection", NETS[1]), ("split", NETS[0]), ("split", NETS[1])]
    ]
    if all(k in records and not records[k].error for k in confirm_keys):
        test = confirmation(records, frozen)
        bag["confirmation"] = test
        for arm, row in test["arms"].items():
            src = ", ".join(row["sources"])
            pref = f"affinity.fresh.{arm}"
            facts.mapping(pref, row, src)
            for key in ("seed_free", "seed_within"):
                facts.mapping(pref + "." + key, row[key], src)
            for i, v in enumerate(row["split_by_seed"]):
                f(f"{pref}.split_seed{i}", v, row["sources"][i] + " / curve.16.overlap")
        facts.mapping(
            "fresh.delta",
            test["delta"],
            "fresh compared with prespecified comparator / "
            + ", ".join(r for row in test["arms"].values() for r in row["sources"]),
        )
        f(
            "fresh.overlap_ids",
            test["identity_intersection"],
            ", ".join(test["identity_sources"]) + " / complete probe identity sets",
        )
    for key, r in records.items():
        probe, kind, net, arm, variant, bank = key
        if r.error or arm not in (arms if probe == "dev" else fresh):
            continue
        x = r.result
        src = "rob/results/" + r.source
        if kind == "coupling-extra":
            bag["coupling_spectra"].setdefault(net, {})[x["factor"]] = {**x, "source": r.source}
            if net == NETS[1]:
                p = "coupling.seed.t" + token(x["factor"])
                f(p + ".containment16in42", x["containment"]["observed"], src + " / containment.observed")
                for t, est in x["heat"].items():
                    f(p + ".full_heat.t" + token(t), est["cosine"], src + " / heat." + t + ".cosine", 7)
        if kind == "split-extra":
            bag["split_nulls"][".".join([probe, arm, net])] = {"source": r.source, **x}
            if net in NETS[:2]:
                p = f"split_null.{probe}.{arm}.{token(net)}"
                for kind in ("joint", "clusters"):
                    facts.mapping(p + "." + kind, x[kind]["observed"], src + " / " + kind + ".observed")
                    for scheme in ("free", "within_class"):
                        for metric, row in x[kind][scheme].items():
                            if row:
                                facts.mapping(
                                    ".".join((p, kind, scheme, metric)),
                                    row,
                                    src + " / " + ".".join((kind, scheme, metric)),
                                )

        name = ".".join(map(token, (probe, arm, net, variant)))
        bag["sources"][r.source] = r.digest
        score_checks(r)
        if kind in ("pair", "split"):
            curve = compact_curve(x["curve"])
            slug = f"{name}.{kind}"
            bag["curves"][slug] = dict(source=r.source, by_k=curve)
            if arm == BASELINE and probe == "dev" and variant == "default":
                path = [curve[str(k)]["overlap"] for k in KS]
                facts.mapping(
                    "k." + kind + "." + token(net),
                    dict(
                        increases=sum(a < b for a, b in zip(path, path[1:])),
                        decreases=sum(a > b for a, b in zip(path, path[1:])),
                    ),
                    src + " / curve.overlap in ascending K",
                )
                for k in KS:
                    for m in ("overlap", "excess", "chance", "gap_a", "gap_b"):
                        f(
                            f"k.{kind}.{token(net)}.k{k}.{m}",
                            curve[str(k)][m],
                            src + f" / curve.{k}.{m}",
                            6 if m.startswith("gap") else 3,
                        )
                if kind == "split":
                    passing = [k for k in KS if curve[str(k)]["excess"] >= 0.5]
                    f(
                        "k.split." + token(net) + ".largest_reproduced",
                        max(passing, default=0),
                        src + " / largest tested K with excess >= 0.5; 0 = none",
                    )
        if kind == "pair":
            section = bag["pairs"] if variant == "default" else bag["controls"]
            section[name] = dict(
                source=r.source,
                observed=x["observed"],
                free=x["free"],
                within_class=x["within_class"],
                heat=x.get("heat"),
                heat_null=x.get("heat_null"),
                retained=list(map(retention, x["retained"])),
                qdg=x.get("qdg"),
                path=x["sites"],
                k=x["k"],
                n_train=x["n_train"],
                n_test=x["n_test"],
                draws=x["draws"],
            )
            if probe == "dev" and net == NETS[1] and (arm == BASELINE or variant == "default"):
                if x.get("qdg"):
                    for n, q in x["qdg"].items():
                        qdg_facts(facts, f"qdg.dev.{arm}.{variant}.{token(n)}", q, src + f" / qdg.{n}")
                pref = f"pair.{arm}.{token(variant)}"
                facts.mapping(pref, x["observed"], src + " / observed")
                for m in (
                    "rotation_cosine",
                    "rotation_displacement",
                    "fractional_overlap",
                    "dtw_overlap",
                    "dtw_jaccard",
                    "dtw_ari",
                ):
                    for p in ("free", "within_class"):
                        facts.mapping(f"{pref}.{p}.{m}", x[p][m], src + f" / {p}.{m}")
                for tau, h in x.get("heat", {}).items():
                    facts.mapping(f"{pref}.heat.t{token(tau)}", h, src + " / heat." + tau)
                for tau, h in x.get("heat_null", {}).get("times", {}).items():
                    for p in ("free", "within_class"):
                        facts.mapping(
                            f"{pref}.heat_null.t{token(tau)}.{p}", h[p], src + f" / heat_null.times.{tau}.{p}"
                        )
                facts.mapping(pref + ".chi2", retention(x["retained"][1]), src + " / retained[1]")
                facts.mapping(
                    pref + ".chi2.null",
                    x["retained"][1]["size_calibration"],
                    src + " / retained[1].size_calibration",
                )
                facts.mapping(pref + ".design", {k: x[k] for k in ("k", "n_train", "n_test", "draws")}, src)
        if kind == "split":
            bag["splits"][name] = dict(
                source=r.source,
                clusters=x["clusters"],
                retained=list(map(retention, x["retained"])),
                common_evaluation=len(x["evaluation_ids"]),
                condition_max=x["condition_max"],
                seed_clusters_oos=x.get("seed_clusters_oos"),
                joint_containment=x.get("joint_containment"),
                qdg=x.get("qdg"),
            )
            if net == NETS[0]:
                for i, row in enumerate(x.get("qdg", [])):
                    qdg_facts(facts, f"qdg.{probe}.{arm}.split_seed0.half{i}", row, src + f" / qdg[{i}]")
                for k, values in x.get("joint_containment", {}).items():
                    for way in ("a_in_b", "a_in_wide_b"):
                        direction = values[way]
                        if direction is None:
                            continue
                        prefix = f"containment.{probe}.{arm}.split_seed0.k{k}.{way}"
                        source = src + f" / joint_containment.{k}.{way}"
                        facts.mapping(prefix, direction, source)
                        valid = [v for v in direction["per_site"] if v is not None]
                        if valid:
                            f(prefix + ".site_min", min(valid), source + " / minimum per_site")
                            f(prefix + ".site_max", max(valid), source + " / maximum per_site")
            if net == NETS[1]:
                pref = f"split.{probe}.{arm}"
                facts.mapping(pref + ".clusters", x["clusters"], src + " / clusters")
                d = x.get("seed_clusters_oos", {})
                facts.mapping(
                    pref + ".seed_clusters", d.get("observed", {}), src + " / seed_clusters_oos.observed"
                )
                for n in ("free", "within_class"):
                    for m, v in d.get(n, {}).items():
                        facts.mapping(f"{pref}.seed_clusters.{n}.{m}", v, src + f" / seed_clusters_oos.{n}.{m}")
                f(pref + ".evaluation_images", len(x["evaluation_ids"]), src + " / evaluation_ids.length")
        if kind == "raw":
            bag["raw"][net] = dict(
                source=r.source,
                qdg=x.get("qdg"),
                mean=x["mean"],
                null=x["null"],
                sites=x["by_site"],
                path=x["path"],
                n_fit=len(x["train_ids"]),
                n_score=len(x["evaluation_ids"]),
                draws=x["draws"],
                svcca_rank_a=x["svcca_rank_a"],
                svcca_rank_b=x["svcca_rank_b"],
            )
            if net == NETS[1]:
                facts.mapping("raw.seed", x["mean"], src + " / mean")
                for n, metrics in x["null"].items():
                    for m, v in metrics.items():
                        facts.mapping(f"raw.seed.{n}.{m}", v, src + f" / null.{n}.{m}")
        if kind == "coupling":
            bag["couplings"][net] = dict(
                source=r.source,
                coverage=x.get("coverage"),
                settings={
                    tag: {
                        "fractional_overlap": {
                            k: v
                            for k, v in q["fractional_overlap"].items()
                            if k not in ("sites", "rank_a", "rank_b")
                        },
                        "shared_rotation": {
                            k: v for k, v in q.get("shared_rotation", {}).items() if not k.endswith("_draws")
                        },
                        "archive_cluster_agreement": q.get("archive_cluster_agreement"),
                        "measures": q.get("measures"),
                        "retained": cluster_rows(q.get("retained", [])),
                        "qdg": q.get("qdg"),
                        "archive_qdg": q.get("archive_qdg"),
                    }
                    for tag, q in x["settings"].items()
                },
            )
            if net == NETS[1]:
                for tag, q in bag["couplings"][net]["settings"].items():
                    p = "coupling.seed.t" + token(tag)
                    s = src + " / settings." + tag
                    for field in ("qdg", "archive_qdg"):
                        for n, row in (q.get(field) or {}).items():
                            prefix = p + "." + field + "." + token(n)
                            origin = s + "." + field + "." + n
                            if "per_site_ari" in row:
                                qdg_facts(facts, prefix, row, origin)
                            else:
                                for variant, entry in row.items():
                                    if entry["agreement"] is not None:
                                        qdg_facts(
                                            facts,
                                            prefix + "." + variant,
                                            entry["agreement"],
                                            origin + "." + variant + ".agreement",
                                        )
                    f(p + ".overlap", q["fractional_overlap"]["observed"], s + ".fractional_overlap.observed")
                    if q["shared_rotation"]:
                        f(p + ".cosine", q["shared_rotation"]["observed"], s + ".shared_rotation.observed")
                    for n in ("free", "within_class"):
                        facts.mapping(
                            p + ".overlap_null." + n, q["fractional_overlap"][n], s + ".fractional_overlap." + n
                        )
                        if q["shared_rotation"]:
                            facts.mapping(
                                p + ".cosine_null." + n, q["shared_rotation"][n], s + ".shared_rotation." + n
                            )
        if kind == "fit":
            checks = x.get("diagnostics", [])
            keys = sorted({k for d in checks for k, v in d.items() if type(v) in (int, float)})
            bag["fits"][name + "." + bank] = dict(
                source=r.source,
                tstar=x["tstar"],
                max_residual=x["max_residual"],
                sites=x["shape"][0],
                diagnostics={
                    k: [min(v), max(v)]
                    for k in keys
                    if (v := [d[k] for d in checks if type(d.get(k)) in (int, float)])
                },
            )
    add_ranges(bag, facts)
    bag["coverage_gaps"] = []

    def missing(source, fields):
        for field in fields:
            bag["coverage_gaps"].append({"source": source, "missing": field})

    for name, row in bag["pairs"].items():
        if not row["qdg"]:
            missing(row["source"], ["qdg"])
        missing(row["source"], [f"heat.{t}" for t in TAUS if t not in (row["heat"] or {})])
        missing(
            row["source"],
            [f"heat_null.{t}" for t in TAUS if t not in (row["heat_null"] or {}).get("times", {})],
        )
    for name, row in bag["controls"].items():
        if not row["qdg"]:
            missing(row["source"], ["qdg"])
    for net, row in bag["couplings"].items():
        available = bag["coupling_spectra"].get(net, {})
        if set(available) == set(COUPLINGS):
            row["coverage"].update(
                containment_modes_available=True,
                full_heat_available=True,
                supplement="coupling_spectra." + net,
                heat="K-independent heat estimates and image permutation nulls in coupling_spectra; truncated estimates in settings",
            )
        for tag, supplement in available.items():
            missing(
                supplement["source"],
                [
                    f"heat.{t}"
                    for t in TAUS
                    if t not in supplement["heat"] or t not in supplement["heat_null"]["times"]
                ],
            )
            if supplement["dimensions"] != [16, 42] or not all(
                supplement["containment"].get(k) for k in ("free", "within_class")
            ):
                missing(supplement["source"], ["calibrated 16-in-42 containment"])
        for tag, setting in row["settings"].items():
            missing(
                row["source"],
                [f"settings.{tag}.{key}" for key in ("measures", "retained", "qdg") if not setting[key]],
            )
    for name, row in bag["curves"].items():
        if name.startswith("dev.knn15.") and ".default." in name:
            missing(
                row["source"],
                [
                    f"curve.{k}.{n}"
                    for k in KS
                    for n in ("free", "within_class")
                    if not row["by_k"][str(k)].get(n)
                ],
            )
    for name, row in bag["splits"].items():
        if not row["joint_containment"]:
            missing(row["source"], ["joint_containment"])
        if not row["qdg"]:
            missing(row["source"], ["qdg"])
        if ".c10_s1." in name and not row["seed_clusters_oos"]:
            missing(row["source"], ["seed_clusters_oos"])
    for p in ("dev", "fresh"):
        for arm in arms if p == "dev" else fresh:
            fs = [(k, v) for k, v in bag["fits"].items() if k.startswith(f"{p}.{arm}.") and ".default." in k]
            if len(fs) != 3 * (len(NETS) if p == "dev" else 2):
                continue
            for metric in ("row_sum_error", "symmetry_error", "replay_l1_max", "oos_mass_error"):
                vals = [(v["diagnostics"][metric][1], v["source"]) for _, v in fs if metric in v["diagnostics"]]
                if vals:
                    high, source = max(vals)
                    f(
                        f"fit.{p}.{arm}.max_{metric}",
                        high,
                        "max over all available fits, largest in rob/results/" + source,
                        8,
                    )
    # Bundle repeated provenance sets once: each flat token still names the exact
    # registered group plus the quantity transformed inside that group.
    groups = {}
    group_ids = {}
    for fact in facts.rows.values():
        src = fact["source"]
        files, sep, metric = src.partition(" / ")
        if ", " in files and len(files) > 150 and sep:
            if files not in group_ids:
                label = f"group-{len(groups) + 1}"
                groups[label] = files
                group_ids[files] = label
            fact["source"] = f"{group_ids[files]} in measurements.source_groups / {metric}"
    bag["source_groups"] = groups
    return facts.rows, bag


def add_ranges(bag, facts):
    nets = NETS[1:]
    arms = bag["arms"]
    store = bag["ranges"]

    def sample(arm, variant="default"):
        group = bag["pairs"] if variant == "default" else bag["controls"]
        return {net: group.get(f"dev.{arm}.{token(net)}.{variant}") for net in nets}

    base = sample(BASELINE)

    def extrema(key, metric, rows, fn):
        if all(rows.values()):
            values = {n: fn(r) for n, r in rows.items()}
            result = interval(facts, key, metric, values, [r["source"] for r in rows.values()])
            if result:
                store[key] = result

    for arm in arms:
        rows = sample(arm)
        if not all(rows.values()):
            continue
        for metric in rows[nets[0]]["observed"]:
            extrema(f"range.{arm}.{token(metric)}", metric, rows, lambda r, m=metric: r["observed"][m])
        if all(base.values()):
            for metric in (
                "fractional_overlap",
                "dtw_overlap",
                "rotation_cosine",
                "rotation_displacement",
                "dtw_jaccard",
                "dtw_ari",
                "dtw_containment",
                "site_rotation_cosine",
            ):
                diffs = {
                    n: r["observed"][metric] - base[n]["observed"][metric]
                    for n, r in rows.items()
                    if r["observed"][metric] is not None and base[n]["observed"][metric] is not None
                }
                if len(diffs) != len(nets):
                    continue
                srcs = [r["source"] for r in [*rows.values(), *base.values()]]
                pref = f"delta.{arm}.{metric}"
                store[pref] = interval(facts, pref, "paired difference from knn15 in " + metric, diffs, srcs)
                facts.add(
                    pref + ".n_higher",
                    sum(d > 0 for d in diffs.values()),
                    ", ".join(srcs) + " / # paired positive differences",
                )
                # Differences in pairwise ordering across this panel; ties in either panel are counted separately.
                inversions = ties = 0
                for i, a in enumerate(nets):
                    for b in nets[i + 1 :]:
                        prod = (rows[a]["observed"][metric] - rows[b]["observed"][metric]) * (
                            base[a]["observed"][metric] - base[b]["observed"][metric]
                        )
                        inversions += prod < 0
                        ties += prod == 0
                facts.add(
                    pref + ".ordering_reversals",
                    int(inversions),
                    ", ".join(srcs) + " / unordered network pairs with opposite strict ordering",
                )
                facts.add(
                    pref + ".ordering_ties",
                    int(ties),
                    ", ".join(srcs) + " / unordered network pairs tied under either affinity",
                )
        for tau in TAUS:
            if all(r.get("heat") and tau in r["heat"] for r in rows.values()):
                extrema(
                    f"range.{arm}.heat.t{token(tau)}",
                    "heat." + tau + ".cosine",
                    rows,
                    lambda r: r["heat"][tau]["cosine"],
                )
        for left, right in [
            ("fractional", "dtw"),
            ("dtw", "rotation"),
            ("rotation", "scale"),
            ("rotation", "site_rotation"),
            ("site_rotation", "site_linear"),
        ]:
            for m in (
                ("kernel", "displacement_kernel")
                if left in ("fractional", "dtw")
                else ("relative_residual", "cosine", "displacement")
            ):
                extrema(
                    f"ladder.{arm}.{left}_to_{right}.{m}",
                    f"observed.{right}_{m} minus {left}_{m}",
                    rows,
                    lambda r: (
                        r["observed"][right + "_" + m] - r["observed"][left + "_" + m]
                        if None not in (r["observed"][right + "_" + m], r["observed"][left + "_" + m])
                        else None
                    ),
                )
    if all(base.values()):
        for variant in ("sites", "links"):
            rows = sample(BASELINE, variant)
            if all(rows.values()):
                for m in ("fractional_overlap", "rotation_cosine", "rotation_displacement", "dtw_jaccard"):
                    diffs = {n: r["observed"][m] - base[n]["observed"][m] for n, r in rows.items()}
                    pref = f"control.{variant}.delta.{m}"
                    store[pref] = interval(
                        facts,
                        pref,
                        "shuffled minus original " + m,
                        diffs,
                        [r["source"] for r in [*rows.values(), *base.values()]],
                    )
    if set(bag["raw"]) == set(nets):
        for m in bag["raw"][nets[0]]["mean"]:
            extrema("raw.range." + token(m), "raw.mean." + m, bag["raw"], lambda r: r["mean"][m])
    if set(bag["couplings"]) == set(nets):
        for tag in COUPLINGS:
            for measure in (
                ("fractional_overlap", "shared_rotation") if tag != "separate" else ("fractional_overlap",)
            ):
                extrema(
                    f"coupling.range.t{token(tag)}.{measure}",
                    f"settings.{tag}.{measure}.observed",
                    bag["couplings"],
                    lambda r: r["settings"][tag][measure]["observed"],
                )
    for kind, group in [("pair", nets), ("split", NETS)]:
        curves = {n: bag["curves"].get(f"dev.knn15.{token(n)}.default.{kind}") for n in group}
        if not all(curves.values()):
            continue
        src = ", ".join(c["source"] for c in curves.values())
        decreasing = []
        increasing = []
        passing = {}
        for n, c in curves.items():
            vals = [c["by_k"][str(k)]["overlap"] for k in KS]
            decreasing.append(all(b <= a for a, b in zip(vals, vals[1:])))
            increasing.append(all(b >= a for a, b in zip(vals, vals[1:])))
            passing[n] = max((k for k in KS if c["by_k"][str(k)]["excess"] >= 0.5), default=0)
        facts.add(
            f"k.{kind}.monotone",
            sum(a or b for a, b in zip(decreasing, increasing)),
            src + " / curves monotone at every sampled K in either direction",
        )
        facts.add(f"k.{kind}.nonincreasing", sum(decreasing), src + " / curves nonincreasing at all sampled K")
        facts.add(f"k.{kind}.nondecreasing", sum(increasing), src + " / curves nondecreasing at all sampled K")
        facts.add(f"k.{kind}.n", len(group), src + " / network count")
        for k in KS:
            for m in ("overlap", "excess", "chance", "gap_a", "gap_b"):
                extrema(f"k.{kind}.range.k{k}.{m}", f"curve.{k}.{m}", curves, lambda r: r["by_k"][str(k)][m])
        if kind == "split":
            store["k.split.largest_reproduced"] = interval(
                facts,
                "k.split.largest_reproduced",
                "largest tested K with excess >= 0.5; 0 = none",
                passing,
                [r["source"] for r in curves.values()],
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--selection", type=Path, default=FROZEN)
    p.add_argument("--out", type=Path, default=ROOT / "site/assets/x")
    p.add_argument("--id", default="robustness")
    p.add_argument("--status", action="store_true")
    p.add_argument("--require-complete", action="store_true")
    args = p.parse_args()
    records, attempts = load_records(args.results)
    frozen = json.loads(args.selection.read_bytes()) if args.selection.exists() else None
    if args.status:
        counts = Counter(r.key[:2] for r in records.values() if not r.error)
        status = unit_status(
            records,
            frozen["arms"] if frozen else AFF,
            [frozen["winner"], frozen["fresh_comparator"]] if frozen else [],
        )
        print(
            json.dumps(
                {
                    "frozen": frozen["winner"] if frozen else None,
                    "complete": {".".join(k): v for k, v in counts.items()},
                    "progress": {
                        k: {
                            "succeeded": v["complete"],
                            "missing": len(v["missing"]),
                            "failed": len(v["failed"]),
                            "expected": v["expected"],
                        }
                        for k, v in status.items()
                    },
                    "failed": [r.source for r in records.values() if r.error],
                },
                indent=2,
            )
        )
        return
    if not frozen:
        p.error("Freeze a development selection using rob.selection first")
    verified = decision(records, frozen["arms"], frozen["dropped"])
    if verified != frozen:
        raise ValueError("Frozen selection no longer matches the development records")
    facts, bag = summarize(records, attempts, frozen)
    incomplete = {k: v for k, v in bag["status"].items() if v["failed"] or v["missing"]}
    if args.require_complete and bag["coverage_gaps"]:
        raise ValueError("Unverified measures: " + str(bag["coverage_gaps"]))
    if args.require_complete and incomplete:
        raise ValueError(
            "Incomplete scoring/fits/controls: "
            + str({k: (len(v["missing"]), len(v["failed"])) for k, v in incomplete.items()})
        )
    if not re.fullmatch("[a-z][a-z0-9-]*", args.id):
        p.error("Invalid site id")
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / (args.id + ".facts.json"), facts, pretty=True)
    atomic_json(args.out / (args.id + ".measurements.json"), bag)
    print(
        json.dumps(
            dict(
                facts=len(facts),
                sources=len(bag["sources"]),
                incomplete=list(incomplete),
                confirmed=bag["confirmation"] is not None,
            )
        )
    )


if __name__ == "__main__":
    main()
