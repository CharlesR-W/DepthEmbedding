"""Independent Stage 1 measurement audit. Run with python rob/check_report.py.

Reads worker JSON (or the portable gzip archives) and published values. Requires
only the standard library. No cloud access or imports from the experiment.
"""

import gzip
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from statistics import fmean
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
ROB = ROOT / "rob"
ASSETS = ROOT / "site/assets/x"
NETS = ("c10-s0", "c10-s1", "r56s0", "v16s0", "init-s0", "rand-s0", "c100-s0", "svhn-s0")
ARMS = ("knn15", "knn10", "knn30", "ea100", "angular", "vmf5", "vmf20")
KS = (4, 8, 16, 32, 64, 128, 256)
SCHEMES = ("free", "within_class")


def read(path):
    return json.loads(path.read_bytes())


def same(a, b, where):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        ok = math.isclose(a, b, rel_tol=2e-10, abs_tol=2e-10)
    else:
        ok = a == b
    if not ok:
        raise ValueError(f"{where}: {str(a)[:160]} disagrees with {str(b)[:160]}")


def digest(doc):
    return hashlib.sha256(
        json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def read_workers():
    docs = {}
    for pack in sorted((ROB / "evidence").glob("*.json.gz")):
        for doc in json.loads(gzip.decompress(pack.read_bytes()))["records"]:
            key = pack.name[:-8] + "/" + doc["unit"]["name"] + ".json"
            docs[key] = doc
    for p in sorted((ROB / "results").glob("*/*.json")):
        if p.name == "MANIFEST.json":
            continue
        key = p.relative_to(ROB / "results").as_posix()
        doc = read(p)
        if key in docs:
            same(digest(doc), digest(docs[key]), f"archive vs unpacked worker {key}")
        docs[key] = doc
    return docs


def check_raw_replay(old, new, path):
    """A QDG retry must preserve every original leaf, list order and field."""
    if type(old) is not type(new):
        raise ValueError(f"{path}: raw replay changed type")
    if isinstance(old, dict):
        same(set(old), set(new), path + " raw replay fields")
        for field in old:
            check_raw_replay(old[field], new[field], path + "." + field)
    elif isinstance(old, list):
        for i, (a, b) in enumerate(zip(old, new, strict=True)):
            check_raw_replay(a, b, f"{path}[{i}]")
    elif isinstance(old, float):
        # Bounded similarities have unit scale. CPU linear algebra reruns differ
        # at the last few digits for two networks; IDs and discrete counts are exact.
        if not math.isclose(old, new, rel_tol=0, abs_tol=1e-13):
            raise ValueError(f"{path}: raw replay score changed from {old} to {new}")
    elif old != new:
        raise ValueError(f"{path}: raw replay changed {old} to {new}")


def null(observed, draws, bound=1):
    same(len(draws), 39, "permutation draw count")
    q = sorted([observed, *draws])[37]
    return dict(
        threshold95=q,
        null_mean=fmean(draws),
        p=(1 + sum(v >= observed for v in draws)) / 40,
        calibrated=max(0, (observed - q) / (bound - q)) if q < bound else None,
    )


def check_fields(saved, expected, where):
    for key, value in expected.items():
        same(saved[key], value, f"{where}.{key}")


def summary_null(s, obs, where, bound=1):
    # Individual draws are available for selection and size-matched controls.
    # Otherwise only check constraints observable in the stored summaries.
    q = s["threshold95"]
    if q is None:
        same(obs, None, where)
        return
    same(s["calibrated"], max(0, (obs - q) / (bound - q)) if q < bound else None, where)
    if (obs > q + 1e-10 and s["p"] > 0.05) or (obs < q - 1e-10 and s["p"] <= 0.075):
        raise ValueError(f"{where}: rank of observation inconsistent with 38th of 40 scores")
    same(s["p"] * 40, round(s["p"] * 40), where + " p-value resolution")
    if not 1 <= round(s["p"] * 40) <= 40:
        raise ValueError(f"{where}: invalid tail probability")


def bounded(value, low, high, where):
    if value is None or not low - 1e-10 <= value <= high + 1e-10:
        raise ValueError(f"{where}: {value} outside [{low}, {high}]")


def check_qdg(q, n, where):
    same(q["images"], n, where + " image count")
    for row, avg in zip(q["matched_jaccards"], q["per_site_matched_jaccard"], strict=True):
        for value in row:
            bounded(value, 0, 1, where + " matched cluster IoU")
        same(fmean(row), avg, where + " matched-cluster Jaccard")
    for metric in ("ari", "matched_jaccard"):
        obs = fmean(q["per_site_" + metric])
        same(q["mean_" + metric], obs, where + " site mean")
        for scheme in SCHEMES:
            summary_null(q[scheme]["mean_" + metric], obs, where + " " + scheme)


def check_retained(r, where):
    if isinstance(r, list):
        for x in r:
            check_retained(x, where)
        return
    same(r["frac_bound"], r["retained"] / r["bound"], where + " retained fraction")
    check_fields(r["size_calibration"], null(r["retained"], r["size_null"], r["bound"]), where + " size null")


def check_joint(v, curve, n, where):
    for k, dims in v.items():
        wide = 2 * int(k) + 10
        same(dims["wide_k"], wide, where)
        a, b = dims["a_in_b"], dims["b_in_a"]
        same(a["joint"] * a["rank_source"], b["joint"] * b["rank_source"], where + " stacked projector trace")
        same(
            a["chance"] * a["rank_source"],
            b["chance"] * b["rank_source"],
            where + " stacked permutation expectation",
        )
        for i, overlap in enumerate(curve[k]["site_overlap"]):
            ra, rb = a["per_site_rank_source"][i], b["per_site_rank_source"][i]
            ma, mb = a["per_site"][i] * ra, b["per_site"][i] * rb
            same(ma, mb, where + " site trace")
            same(overlap, 2 * ma / (ra + rb), where + " site symmetric overlap")
        for label in ("a_in_b", "b_in_a", "a_in_wide_b", "b_in_wide_a"):
            d = dims[label]
            if d is None:
                continue
            same(d["excess"], (d["joint"] - d["chance"]) / (1 - d["chance"]), where + " stacked excess")
            for val, rank, chance, adj in zip(
                d["per_site"],
                d["per_site_rank_target"],
                d["per_site_chance"],
                d["per_site_excess"],
                strict=True,
            ):
                same(chance, rank / (n - 1), where + " site chance")
                same(adj, (val - chance) / (1 - chance), where + " site excess")
            if "wide" in label:
                equal = a if label.startswith("a_") else b
                if d["joint"] + 1e-8 < equal["joint"]:
                    raise ValueError(where + " wider target reduced stacked containment")


def check_svg(page, docs, facts):
    """Read the actual SVG geometry and invert its axes independently."""
    charts = {}
    for name in ("main", "kcurve", "qdg"):
        match = re.search(rf"<!-- gen:{name} -->(.*?)<!-- /gen:{name} -->", page, re.S)
        svg = re.search(r"<svg\b.*?</svg>", match[1], re.S)
        if svg is None:
            raise ValueError(f"{name}: expected rendered chart")
        inline = ET.fromstring(svg[0])
        standalone = ET.parse(ROOT / f"site/assets/fig/x_robustness_{name}.svg").getroot()
        for field, attr in [("path", "d"), ("circle", "cx"), ("circle", "cy")]:
            same(
                [e.get(attr) for e in inline.iter(field)],
                [e.get(attr) for e in standalone.findall(".//{*}" + field)],
                f"{name}: exported and inline coordinates",
            )
        charts[name] = inline

    plot = charts["main"]
    ticks = {e.text: float(e.get("x")) for e in plot.iter("text") if e.text in ("0.6", "1")}
    points = [(float(e.get("cx")), float(e.get("cy"))) for e in plot.iter("circle")]
    count = 0
    for e in plot.iter("text"):
        m = re.fullmatch(
            r"\{\{fact:x.robustness.(affinity\.(?:dev|fresh)\.\w+\.(?:split|seed_calibrated))\}\}",
            e.text or "",
        )
        if m:
            value = facts[m[1]]["value"]
            x = ticks["0.6"] + (value - 0.6) / 0.4 * (ticks["1"] - ticks["0.6"])
            y = float(e.get("y")) - 4
            if not any(abs(px - x) <= 0.051 and abs(py - y) <= 0.051 for px, py in points):
                raise ValueError(f"Missing plotted point for {m[1]}")
            count += 1
    same(count, 18, "affinity comparison plotted coordinates")

    def point_paths(svg):
        return [
            [tuple(map(float, z.split(","))) for z in re.split("[ML]", line.get("d")) if z]
            for line in svg.iter("path")
            if line.get("class") == "xch-line"
        ]

    def match_lines(observed, expected, name):
        # One-to-one matching of curves permits reordering SVG elements.
        for values in expected:
            for i, points in enumerate(observed):
                if len(points) == len(values) and all(
                    abs(a - b) <= 0.051 for pair, target in zip(points, values) for a, b in zip(pair, target)
                ):
                    observed.pop(i)
                    break
            else:
                raise ValueError(f"{name}: no curve matches the source data")
        same(len(observed), 0, name + " unexpected curves")

    plot = charts["qdg"]
    xticks = [
        float(e.get("x"))
        for e in plot.iter("text")
        if e.get("text-anchor") == "middle" and e.text in [*map(str, range(1, 11)), "pool", "scores"]
    ]
    ygrid = sorted({float(e.get("y1")) for e in plot.iter("line") if e.get("class") == "xch-grid"})
    expected = []
    curves = [docs["dev-raw-retry2/c10-s1_raw.json"]["result"]["qdg"]["reference"]["per_site_ari"]]
    curves.extend(
        docs[f"dev-scores/c10-s1_{a}_pair.json"]["result"]["qdg"]["c10-s0"]["per_site_ari"] for a in ARMS
    )
    for vals in curves:
        expected.append(
            [(x, ygrid[-1] - (ygrid[-1] - ygrid[0]) * v) for x, v in zip(xticks, vals, strict=True)]
        )
    match_lines(point_paths(plot), expected, "QDG site ARIs")

    plot = charts["kcurve"]
    lines = [e for e in plot.iter("line") if e.get("class") == "xch-grid"]
    xcols = sorted({(float(e.get("x1")), float(e.get("x2"))) for e in lines})
    ys = sorted({float(e.get("y1")) for e in lines})
    same((len(xcols), len(ys)), (2, 6), "K panels")
    expected = []
    for (xleft, xright), kind, nets in zip(xcols, ("split", "pair"), (NETS, NETS[1:]), strict=True):
        for net in nets:
            src = f"dev-scores/{net}_knn15_{kind}.json"
            if not docs[src]["ok"]:
                src = src.replace("dev-scores/", "dev-scores-retry2/")
            cv = docs[src]["result"]["curve"]
            series = [("overlap", ys[0], ys[2]), ("excess", ys[3], ys[5])]
            if net == nets[0]:
                series.append(("chance", ys[0], ys[2]))
            for key, ytop, ybottom in series:
                expected.append(
                    [
                        (xleft + (xright - xleft) * i / 6, ybottom - cv[str(k)][key] * (ybottom - ytop))
                        for i, k in enumerate(KS)
                    ]
                )
    match_lines(point_paths(plot), expected, "K ranks and overlaps")


def source_value(value, address):
    """Resolve report field paths; decimal coupling values themselves are keys."""
    if not address:
        return value
    if address == "length":
        return len(value)
    for prefix, fn in (("minimum across ", min), ("maximum across ", max)):
        if address.startswith(prefix):
            return fn(source_value(value, address[len(prefix) :]))
    if address[0] == "[":
        index, rest = address[1:].split("]", 1)
        return source_value(value[int(index)], rest.lstrip("."))
    if isinstance(value, dict):
        matches = [k for k in value if address == k or address.startswith((k + ".", k + "["))]
        if matches:
            key = max(matches, key=len)
            return source_value(value[key], address[len(key) :].lstrip("."))
    raise ValueError(f"Unknown worker record address: {address}")


def main():
    docs = read_workers()
    facts = read(ASSETS / "robustness.facts.json")
    bag = read(ASSETS / "robustness.measurements.json")
    freeze = read(ROB / "selection.json")
    checked = set()

    def fact(key, expected):
        same(facts[key]["value"], expected, key)
        checked.add(key)

    for origin, pin in (bag["sources"] | freeze["source_sha256"]).items():
        same(digest(docs[origin]), pin, "source hash " + origin)

    # Development exclusions are numerical failures, not low comparison scores.
    same(set(freeze["dropped"]), {"sne15", "sne50", "sne150"}, "excluded affinities")
    for arm in ("sne15", "sne50"):
        for net in NETS[:2]:
            for bank in ("full", "half0", "half1"):
                source = f"dev-sne-pair/{net}_{arm}_{bank}.json"
                same(docs[source]["ok"], False, "ineligible fit " + source)
    failed = docs["pilot-entropy/sne150-n1000.json"]
    same(failed["ok"], False, "perplexity-150 pilot")
    match = re.search(r"'row_sum_error': ([0-9.eE+-]+)", failed["error"])
    same(round(float(match.group(1)), 5), 0.04281, "perplexity-150 pilot row error")
    same(
        "NaN in dual variables" in docs["dev-sne-rescue/sne50-full.json"]["error"],
        True,
        "perplexity-50 full retry",
    )

    rows = {}
    for path, doc in docs.items():
        if not doc["ok"] or "pilot" in path or "sne" in path:
            continue
        u = doc["unit"]
        key = (
            u.get("probe", "dev"),
            u["kind"],
            u.get("net", "c10-s0"),
            u.get("aff", "knn15"),
            u.get("variant", "default"),
            u.get("bank", "full"),
        )
        if key[0:2] == ("dev", "raw") and path.startswith("dev-controls/"):
            retry = "dev-raw-retry2/" + path.split("/")[1]
            enriched = docs[retry]
            same(enriched["ok"], True, retry + " successful worker")
            extra = enriched["result"].keys() - doc["result"].keys()
            same(extra, {"qdg"}, retry + " explicitly added field")
            old_fields = {k: v for k, v in enriched["result"].items() if k != "qdg"}
            check_raw_replay(doc["result"], old_fields, retry)
            same(bag["raw"][u["net"]]["source"], retry, "published raw source")
            continue
        if key in rows:
            same(rows[key], doc["result"], f"conflicting successful workers {key}")
        rows[key] = doc["result"]

    def get(probe, kind, net, arm="knn15", variant="default"):
        return rows[probe, kind, net, arm, variant, "full"]

    ids = {}
    for probe in ("dev", "fresh"):
        preps = [
            d["result"]["ids"]
            for d in docs.values()
            if d["ok"] and d["unit"]["kind"] == "prepare" and d["unit"].get("probe", "dev") == probe
        ]
        ids[probe] = preps[0]
        for seq in preps:
            same(seq, ids[probe], probe + " paired image order")
        same(len(ids[probe]), 2400, probe + " image count")
        same(len(set(ids[probe])), 2400, probe + " distinct image count")
    common = set(ids["dev"]) & set(ids["fresh"])
    same(len(common), 0, "cross-probe overlap")
    fact("fresh.overlap_ids", len(common))
    same(
        hashlib.sha256(struct.pack("<400q", *ids["dev"][2000:])).hexdigest(),
        freeze["evaluation_ids_sha256"],
        "frozen scoring identities",
    )

    scores = defaultdict(dict)
    candidates = {}
    for probe, arms in [("dev", ARMS), ("fresh", (freeze["winner"], freeze["fresh_comparator"]))]:
        for arm in arms:
            split = [fmean(get(probe, "split", net, arm)["curve"]["16"]["site_overlap"]) for net in NETS[:2]]
            rec = get(probe, "selection", NETS[1], arm)
            pair = get(probe, "pair", NETS[1], arm)
            same(rec["observed"], pair["observed"]["rotation_cosine"], probe + " paired independent scoring")
            pref = f"affinity.{probe}.{arm}."
            for scheme, label in zip(SCHEMES, ("seed_free", "seed_within"), strict=True):
                agg = null(rec["observed"], rec[scheme + "_draws"])
                check_fields(rec[scheme], agg, pref + scheme)
                check_fields(pair[scheme]["rotation_cosine"], agg, pref + scheme)
                for metric, val in agg.items():
                    fact(pref + label + "." + metric, val)
            q = rec["free"]["threshold95"]

            def composite(v):
                return (fmean(split) + max(0, (v - q) / (1 - q))) / 2

            if probe == "dev":
                candidates[arm] = [composite(v) for v in [rec["observed"], *rec["free_draws"]]]
            scores[probe][arm] = dict(
                split=fmean(split),
                seed_calibrated=rec["free"]["calibrated"],
                score=composite(rec["observed"]),
            )
            expected = scores[probe][arm] | dict(
                seed_observed=rec["observed"], split_seed0=split[0], split_seed1=split[1]
            )
            for key, val in expected.items():
                fact(pref + key, val)
            if probe == "dev":
                check_fields(freeze["components"][arm], scores[probe][arm], pref + "freeze")
    winners = [max(ARMS, key=lambda arm: candidates[arm][i]) for i in range(40)]
    maxima = [candidates[arm][i] for i, arm in enumerate(winners)]
    fact("selection.winner", winners[0])
    same(freeze["winner"], winners[0], "frozen winner")
    same(
        freeze["selection_null"]["null_winners"],
        {a: winners[1:].count(a) for a in ARMS},
        "maximized random draws",
    )
    for key, val in null(maxima[0], maxima[1:]).items():
        fact("selection.null." + key, val)
    for metric, val in scores["fresh"][winners[0]].items():
        fact("fresh.delta." + metric, val - scores["fresh"][freeze["fresh_comparator"]][metric])

    for (probe, kind, net, arm, variant, bank), x in rows.items():
        name = f"{probe}.{arm}.{net.replace('-', '_')}.{variant}"
        if kind in ("pair", "split"):
            split = kind == "split"
            n = 400 if split else 2000
            if split:
                same(x["evaluation_ids"], ids[probe][2000:], name + " common OOS IDs")
                check_joint(x["joint_containment"], x["curve"], n, name)
                pub = bag["splits"][name]
                same(pub["joint_containment"], x["joint_containment"], name + " published containment")
                same(pub["qdg"], x["qdg"], name + " published QDG")
                if net == NETS[0]:
                    for k, dims in x["joint_containment"].items():
                        for direction in ("a_in_b", "a_in_wide_b"):
                            d = dims[direction]
                            if d is None:
                                continue
                            pref = f"containment.{probe}.{arm}.split_seed0.k{k}.{direction}."
                            for key in ("joint", "chance", "excess", "rank_source", "rank_target"):
                                fact(pref + key, d[key])
                            fact(pref + "site_min", min(d["per_site"]))
                            fact(pref + "site_max", max(d["per_site"]))
                for idx, q in enumerate(x["qdg"]):
                    check_qdg(q, n, name)
                    if net == NETS[0]:
                        pref = f"qdg.{probe}.{arm}.split_seed0.half{idx}."
                        for key in ("ari", "matched_jaccard"):
                            values = q["per_site_" + key]
                            for label, calc in [("mean", fmean), ("min", min), ("max", max)]:
                                fact(pref + label + "_" + key, calc(values))
                if net == NETS[1]:
                    cl = x["seed_clusters_oos"]
                    same(cl["images"], 400, name + " OOS seed cluster count")
                    for key, obs in cl["observed"].items():
                        for scheme in SCHEMES:
                            summary_null(cl[scheme][key], obs, name + " OOS clusters")
            else:
                group = "pairs" if variant == "default" else "controls"
                pub = bag[group][name]
                for key in ("observed", "free", "within_class", "qdg"):
                    same(pub[key], x[key], name + " published " + key)
                for q in x["qdg"].values():
                    check_qdg(q, 1000, name)
                if variant == "default":
                    times = {"0.5", "1.0", "2.0"}
                    same(set(x["heat"]), times, name + " full heat times")
                    same(set(x["heat_null"]["times"]), times, name + " sampled-column heat times")
                    same(pub["heat"], x["heat"], name + " published full heat")
                    same(pub["heat_null"], x["heat_null"], name + " published sampled heat")
                    same(x["heat_null"]["heldout"], 1000, name + " sampled heat test image count")
                    same(
                        len(set(x["heat_null"]["source_ids"])), 20, name + " sampled heat distinct source IDs"
                    )
                    for tau, h in x["heat_null"]["times"].items():
                        for scheme in SCHEMES:
                            summary_null(h[scheme], h["cosine"], name + " sampled heat " + tau)
                for method in ("fractional", "dtw"):
                    for key in ("overlap", "containment"):
                        same(
                            x["observed"][method + "_" + key],
                            fmean(x["sites"][method][key]),
                            name + " held-out paths",
                        )
                for scheme in SCHEMES:
                    for key, s in x[scheme].items():
                        summary_null(s, x["observed"][key], name + "." + key)
            check_retained(x["retained"], name)
            # Match the native ranks on the recorded fractional-depth path.
            for k, c in x["curve"].items():
                path = enumerate(range(len(c["rank_a"]))) if split else x["sites"]["fractional"]["path"]
                chances = [
                    2 * c["rank_a"][i] * c["rank_b"][j] / ((n - 1) * max(1, c["rank_a"][i] + c["rank_b"][j]))
                    for i, j in path
                ]
                obs = fmean(c["site_overlap"])
                excess = fmean(
                    (v - p) / (1 - p)
                    for v, p in zip(c["site_overlap"], chances, strict=True)
                    if p < 1 - 1e-12
                )
                for key, val in dict(overlap=obs, chance=fmean(chances), excess=excess).items():
                    same(c[key], val, name + "." + k + "." + key)
                    same(bag["curves"][name + "." + kind]["by_k"][k][key], val, name + " published curve")
                    if probe == "dev" and arm == "knn15" and variant == "default":
                        fact(f"k.{kind}.{net.replace('-', '_')}.k{k}.{key}", val)
            if probe == "dev" and arm == "knn15" and variant == "default":
                same(tuple(sorted(map(int, x["curve"]))), KS, name + " tested dimensions")
                if split:
                    top = max((int(k) for k, c in x["curve"].items() if c["excess"] >= 0.5), default=0)
                    fact("k.split." + net.replace("-", "_") + ".largest_reproduced", top)
        elif kind == "split-extra":
            primary = get(probe, "split", net, arm)
            same(x["evaluation_ids"], primary["evaluation_ids"], name + " supplement IDs")
            same(x["draws"], 39, name + " supplement draw count")
            same(x["images"], 400, name + " supplement images")
            same(x["k"], 16, name + " supplement K")
            same(x["wide_k"], 42, name + " supplement wider K")
            for method in ("joint", "clusters"):
                for metric, obs in x[method]["observed"].items():
                    target = (
                        primary["clusters"][metric]
                        if method == "clusters"
                        else primary["joint_containment"]["16"][metric]["joint"]
                    )
                    same(obs, target, name + " independently repeated " + method + "." + metric)
                    lo = -1 if metric in ("ami", "ari") else 0
                    bounded(obs, lo, 1, name + " " + metric)
                    for stat in ("threshold95", "null_mean"):
                        for scheme in SCHEMES:
                            bounded(x[method][scheme][metric][stat], lo, 1, name + " " + stat)
                    for scheme in SCHEMES:
                        summary_null(x[method][scheme][metric], obs, name + " supplement " + scheme)
            for scheme in SCHEMES:
                summaries = x["joint"][scheme]
                for a, b in (("a_in_b", "a_in_wide_b"), ("b_in_a", "b_in_wide_a")):
                    for stat in ("threshold95", "null_mean"):
                        if summaries[a][stat] > summaries[b][stat] + 1e-10:
                            raise ValueError(name + " null containment decreases with wider target")
                if x["ranks"]["a"]["16"] == x["ranks"]["b"]["16"]:
                    check_fields(
                        summaries["a_in_b"], summaries["b_in_a"], name + " equal-rank shuffled trace"
                    )
            if "split_nulls" in bag:
                pub = bag["split_nulls"][f"{probe}.{arm}.{net}"]
                for method in ("joint", "clusters"):
                    same(pub[method], x[method], name + " published supplement")
        elif kind == "coupling-extra":
            same(x["draws"], 39, name + " coupling draws")
            same(x["grid"], 10, name + " coupling heat grid")
            same(x["dimensions"], [16, 42], name + " wider coupling dimensions")
            same(set(x["heat"]), {"0.5", "1.0", "2.0"}, name + " coupling heat times")
            same(set(x["heat"]), set(x["heat_null"]["times"]), name + " coupling heat null times")
            same(x["heat_null"]["heldout"], 1000, name + " coupling heat images")
            same(len(set(x["heat_null"]["source_ids"])), 20, name + " coupling sampled heat sources")
            m = x["containment"]
            same(m["observed"], fmean(m["sites"]), name + " wider coupling overlap")
            for v in m["sites"]:
                bounded(v, 0, 1, name + " wider site containment")
            if x["factor"] == "1":
                mainline = get(probe, "pair", net)
                check_raw_replay(mainline["heat"], x["heat"], name + " factor-one heat replay")
                check_raw_replay(
                    mainline["heat_null"], x["heat_null"], name + " factor-one sampled heat replay"
                )
                # The coupling ladder uses restored quantized columns for its 16-space.
                if abs(m["observed"] - mainline["observed"]["fractional_containment"]) > 1e-4:
                    raise ValueError(name + " factor-one wider containment disagrees with full-precision fit")
            for scheme in SCHEMES:
                summary_null(m[scheme], m["observed"], name + " wider coupling " + scheme)
                for stat in ("threshold95", "null_mean"):
                    bounded(m[scheme][stat], 0, 1, name + " wider coupling " + stat)
                for tau, h in x["heat_null"]["times"].items():
                    summary_null(h[scheme], h["cosine"], name + " coupling heat " + tau)
                    bounded(h["cosine"], -1, 1, name + " sampled heat cosine")
                    bounded(x["heat"][tau]["cosine"], -1, 1, name + " full heat cosine")
                    for stat in ("threshold95", "null_mean"):
                        bounded(h[scheme][stat], -1, 1, name + " sampled heat " + stat)
            if "coupling_spectra" in bag:
                pub = bag["coupling_spectra"][net][x["factor"]]
                for metric in ("containment", "heat", "heat_null"):
                    same(pub[metric], x[metric], name + " published coupling supplement")
        elif kind == "raw":
            same(len(set(x["train_ids"]) | set(x["evaluation_ids"])), 400, name + " distinct raw IDs")
            same(
                set(x["train_ids"] + x["evaluation_ids"]) <= set(ids[probe][:2000]), True, name + " raw banks"
            )
            for key, obs in x["mean"].items():
                same(fmean(row[key] for row in x["by_site"]), obs, name + " raw " + key)
                for scheme in ("free", "within"):
                    summary_null(x["null"][scheme][key], obs, name + " raw " + key)
                if net == NETS[1]:
                    fact("raw.seed." + key, obs)
            for q in x["qdg"].values():
                check_qdg(q, 200, name)
        elif kind == "coupling":
            same(
                set(x["settings"]),
                set(("0.015625", "0.0625", "0.25", "1", "4", "16", "64", "separate", "average")),
                name + " coupling panel",
            )
            for tag, setting in x["settings"].items():
                m = setting["fractional_overlap"]
                same(fmean(m["sites"]), m["observed"], name + " coupling overlap " + tag)
                for scheme in SCHEMES:
                    summary_null(m[scheme], m["observed"], name + " coupling " + tag)
                for q in setting["qdg"].values():
                    check_qdg(q, 1000, name)
                check_retained(setting["retained"], name)
                if net == NETS[1]:
                    fact("coupling.seed.t" + tag.replace(".", "_") + ".overlap", m["observed"])

    if "coupling_spectra" in bag:
        same(set(bag["coupling_spectra"]), set(NETS[1:]), "coupling supplement networks")
        factors = {"0.015625", "0.0625", "0.25", "1", "4", "16", "64", "separate", "average"}
        for net, panel in bag["coupling_spectra"].items():
            same(set(panel), factors, "coupling supplements for " + net)
    if "split_nulls" in bag:
        expected = {f"dev.{a}.{n}" for n in NETS for a in ARMS}
        expected |= {f"fresh.{a}.{n}" for n in NETS[:2] for a in scores["fresh"]}
        same(set(bag["split_nulls"]), expected, "split supplements for all arms and probes")

    # Check the values exported for fit diagnostics across networks and banks.
    for probe, arms, nets in [("dev", ARMS, NETS), ("fresh", tuple(scores["fresh"]), NETS[:2])]:
        for arm in arms:
            diag = defaultdict(list)
            for net in nets:
                for bank, n in [("full", 2000), ("half0", 1000), ("half1", 1000)]:
                    fit = rows[probe, "fit", net, arm, "default", bank]
                    fitname = f"{probe}.{arm}.{net.replace('-', '_')}.default.{bank}"
                    sites, n_fit, modes = fit["shape"]
                    same(n_fit, n, fitname + " fit bank size")
                    same(sites, len(fit["diagnostics"]), fitname + " native sites")
                    same(modes, 257 if (arm, probe) == ("knn15", "dev") else 42, fitname + " modes")
                    same(
                        bag["fits"][fitname]["max_residual"],
                        fit["max_residual"],
                        fitname + " eigensolver residual",
                    )
                    for row in fit["diagnostics"]:
                        for metric in ("row_sum_error", "symmetry_error", "replay_l1_max", "oos_mass_error"):
                            if metric in row:
                                diag[metric].append(row[metric])
            for metric, values in diag.items():
                fact(f"fit.{probe}.{arm}.max_{metric}", max(values))

    # Across-network ranges, perturbation signs, and ranking changes.
    for arm in ARMS:
        current = [get("dev", "pair", n, arm)["observed"] for n in NETS[1:]]
        base = [get("dev", "pair", n)["observed"] for n in NETS[1:]]
        for metric in current[0]:
            values = [r[metric] for r in current]
            token = metric.replace(".", "_")
            if None not in values:
                fact(f"range.{arm}.{token}.min", min(values))
                fact(f"range.{arm}.{token}.max", max(values))
            pref = f"delta.{arm}.{metric}."
            if pref + "min" not in facts:
                continue
            ref = [r[metric] for r in base]
            diff = [c - b for c, b in zip(values, ref, strict=True)]
            comparisons = [
                (values[i] - values[j]) * (ref[i] - ref[j]) for i in range(len(ref)) for j in range(i)
            ]
            for key, val in dict(
                min=min(diff),
                max=max(diff),
                n_higher=sum(v > 0 for v in diff),
                ordering_reversals=sum(v < 0 for v in comparisons),
                ordering_ties=comparisons.count(0),
            ).items():
                fact(pref + key, val)
    for kind, nets in [("split", NETS), ("pair", NETS[1:])]:
        ups, downs = [], []
        for net in nets:
            curve = get("dev", kind, net)["curve"]
            overlaps = [fmean(curve[str(k)]["site_overlap"]) for k in KS]
            up = sum(b > a for a, b in zip(overlaps, overlaps[1:]))
            down = sum(b < a for a, b in zip(overlaps, overlaps[1:]))
            pref = f"k.{kind}.{net.replace('-', '_')}."
            fact(pref + "increases", up)
            fact(pref + "decreases", down)
            ups.append(down == 0)
            downs.append(up == 0)
        fact(f"k.{kind}.monotone", sum(a or b for a, b in zip(ups, downs)))
        fact(f"k.{kind}.nonincreasing", sum(downs))
        fact(f"k.{kind}.nondecreasing", sum(ups))

    for variant in ("sites", "links"):
        missing = [net for net in NETS[1:] if ("dev", "pair", net, "knn15", variant, "full") not in rows]
        if missing:
            for metric in ("fractional_overlap", "rotation_cosine", "rotation_displacement", "dtw_jaccard"):
                same(
                    f"control.{variant}.delta.{metric}.min" in facts,
                    False,
                    "partial shuffle panel presented as complete",
                )
            print(f"Shuffle panel {variant} lacks {missing}")
            continue
        for metric in ("fractional_overlap", "rotation_cosine", "rotation_displacement", "dtw_jaccard"):
            diffs = [
                get("dev", "pair", net, "knn15", variant)["observed"][metric]
                - get("dev", "pair", net)["observed"][metric]
                for net in NETS[1:]
            ]
            for edge, val in [("min", min(diffs)), ("max", max(diffs))]:
                fact(f"control.{variant}.delta.{metric}.{edge}", val)
    page = ROOT / "site/content/experiments/robustness.html"
    tokens = (
        re.findall(r"\{\{\s*fact:x\.robustness\.([^{}\s]+)\s*\}\}", page.read_text()) if page.exists() else []
    )
    if tokens:
        vgg = get("dev", "pair", "v16s0")
        for metric, value in vgg["observed"].items():
            key = "fig.ladder.v16s0." + metric
            if key in facts:
                if metric in ("fractional_overlap", "dtw_overlap"):
                    value = fmean(vgg["sites"][metric.split("_")[0]]["overlap"])
                fact(key, value)
        ordered = []
        for index, net in enumerate(NETS[:2]):
            split_scores = {}
            for arm in ARMS:
                split = get("dev", "split", net, arm)["curve"]["16"]
                value = fmean(split["site_overlap"])
                split_scores[arm] = value
                fact(f"fig.split.seed{index}.{arm}", value)
            ordered.append(sorted(split_scores, key=split_scores.get, reverse=True))
        fact("fig.split.same_rank", sum(a == b for a, b in zip(*ordered, strict=True)))
        for kind, nets in (("split", NETS), ("pair", NETS[1:])):
            nonincreasing = 0
            for net in nets:
                x = get("dev", kind, net)
                n = 400 if kind == "split" else 2000
                path = (
                    list(enumerate(range(len(x["curve"]["4"]["rank_a"]))))
                    if kind == "split"
                    else x["sites"]["fractional"]["path"]
                )
                adjusted = []
                for k in KS:
                    c = x["curve"][str(k)]
                    excess = []
                    for (i, j), v in zip(path, c["site_overlap"], strict=True):
                        ra, rb = c["rank_a"][i], c["rank_b"][j]
                        chance = 2 * ra * rb / ((n - 1) * max(ra + rb, 1))
                        if chance < 1 - 1e-12:
                            excess.append((v - chance) / (1 - chance))
                    adjusted.append(fmean(excess))
                nonincreasing += all(b <= a for a, b in zip(adjusted, adjusted[1:]))
            fact(f"fig.k.{kind}.excess_nonincreasing", nonincreasing)
            fact(f"fig.k.{kind}.n", len(nets))
        for arm in ARMS:
            columns = get("dev", "pair", NETS[1], arm)["heat_null"]
            h = columns["times"]["1.0"]
            # Calibration uses the unrounded sampled-column score and critical
            # value; the independently sketched full operator has a different cosine.
            q = h["free"]["threshold95"]
            values = {
                "cosine": h["cosine"],
                "threshold95": q,
                "null_mean": h["free"]["null_mean"],
                "calibrated": max(0, (h["cosine"] - q) / (1 - q)),
            }
            for metric, value in values.items():
                fact(f"fig.heat.{arm}.{metric}", value)
            fact("fig.heat.sources", len(set(columns["source_ids"])))
            fact("fig.heat.heldout", get("dev", "pair", NETS[1], arm)["n_test"])
        refraw = get("dev", "raw", NETS[1])
        heights = [
            max((int(k) for k, v in get("dev", "split", n)["curve"].items() if v["excess"] >= 0.5), default=0)
            for n in NETS
        ]
        fact("k.split.largest_reproduced.min", min(heights))
        fact("k.split.largest_reproduced.max", max(heights))
        for key, val in [
            ("fig.nets.paired", len(NETS) - 1),
            ("fig.qdg.raw.images", len(refraw["evaluation_ids"])),
            ("fig.qdg.raw.mean_ari", fmean(refraw["qdg"]["reference"]["per_site_ari"])),
        ]:
            if key in facts:
                fact(key, val)
        for a in ARMS:
            q = get("dev", "pair", NETS[1], a)["qdg"][NETS[0]]
            for scheme in SCHEMES:
                for metric in ("threshold95", "calibrated"):
                    key = f"fig.qdg.{a}.{scheme}.{metric}"
                    if key in facts:
                        fact(key, q[scheme]["mean_ari"][metric])
    delegated = {key for key in tokens if key.startswith(("smooth.", "sne."))}
    if delegated:
        # Its success certifies both the worker-derived values and their final
        # displayed copies under the smooth.* and sne.* namespaces.
        subprocess.run([sys.executable, str(ROB / "check_smooth.py")], check=True)
        checked.update(delegated)
    for key in tokens:
        if key in delegated:
            continue
        f = facts[key]
        if key not in checked and f["source"].startswith("rob/results/"):
            filename, *address = f["source"].removeprefix("rob/results/").split(" / ")
            fact(key, source_value(docs[filename]["result"], ".".join(address)))
        if isinstance(f["value"], float):
            digits = len(f["text"].partition(".")[2])
            rounded = Decimal(str(f["value"])).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
            same(Decimal(f["text"].replace(",", "")), rounded, key + " displayed precision")
        if not f["source"]:
            raise ValueError(key + " lacks a source")
    unverified = sorted(set(tokens) - checked)
    if unverified:
        raise ValueError("Page values lack an independent source check: " + ", ".join(unverified))
    if page.exists() and (ROOT / "site/assets/fig/x_robustness_main.svg").exists():
        check_svg(page.read_text(), docs, facts)
    print(
        f"Verified {len(checked)} fact values, {len(bag['curves'])} curves, and {len(set(tokens))} distinct page tokens."
    )
    print(
        "Development and fresh composites",
        {p: {a: round(s["score"], 6) for a, s in v.items()} for p, v in scores.items()},
    )
    print(
        "Stored null summaries checked algebraically. Selection and partition-size nulls independently recomputed from 39 draws."
    )


if __name__ == "__main__":
    main()
