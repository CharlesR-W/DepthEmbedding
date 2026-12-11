"""Build a site-by-site SNEkhorn validation inventory from retained worker outputs."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import math

from rob.smooth_jobs import BANKS, PROBES, SEA, SEEDS

ROOT = Path(__file__).resolve().parent
CRITERIA = (
    "row_sum_error",
    "symmetry_error",
    "entropy_shortfall",
    "active_entropy_error",
    "complementarity",
    "replay_l1_max",
    "oos_mass_error",
    "stationarity_row_l1",
    "primal_minus_dual_scaled",
)


def read_workers():
    records = {}
    for pack in sorted((ROOT / "smooth-evidence").glob("smooth-*.json.gz")):
        if "sites" not in pack.name and "pilot" not in pack.name:
            continue
        for row in json.loads(gzip.decompress(pack.read_bytes()))["records"]:
            if row["unit"]["kind"] == "sea-site":
                records[(pack.name[:-8], row["unit"]["name"])] = row
    return records


def summarize(records):
    sites = {}
    pilot = []
    infra = []
    for (stage, name), r in sorted(records.items()):
        u = r["unit"]
        src = stage + "/" + name + ".json"
        key = (u["probe"], u["aff"], u["net"], u["bank"], u["site"])
        ident = {k: u[k] for k in ("probe", "aff", "net", "bank", "site")}
        doc = r.get("result", {})
        attempts = []
        for a in doc.get("attempts", []):
            checks = a["checks"]
            worst = []
            for w in checks.get("worst_rows", []):
                worst.append(dict(w, cifar_id=doc["train_ids"][w["index"]]))
            detail = dict(
                method=a["method"],
                passed=a["passed"],
                seconds=a["seconds"],
                error=checks.get("error"),
                worst_rows=worst,
                checks={k: checks[k] for k in CRITERIA if k in checks},
            )
            for k in (
                "iterations",
                "newton_steps",
                "oos_count",
                "input_dtype",
                "probability_dtype",
                "potential_dtype",
                "bandwidth_dtype",
                "entropy_target",
                "primal_cost_scaled",
                "dual_lower_bound_scaled",
                "max_iter",
                "inactive_rows",
                "post",
                "oos",
                "replay_count",
            ):
                if k in checks:
                    detail[k] = checks[k]
            if "No module named" in (detail["error"] or ""):
                infra.append(dict(source=src, **ident, method=detail["method"], error=detail["error"]))
                continue
            attempts.append(detail)
        sig = hashlib.sha256(
            json.dumps(r, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
        item = dict(
            source=src,
            sha256=sig,
            **ident,
            valid=bool(r["ok"] and doc.get("valid")),
            site_name=doc.get("site_name"),
            attempts=attempts,
            error=r.get("error"),
        )
        if "pilot" in stage:
            pilot.append(item)
        elif key not in sites or item["valid"] or not sites[key]["valid"]:
            if key in sites and sites[key]["valid"] and item["valid"]:
                raise ValueError(f"Two production successes for {key}")
            sites[key] = item

    facts = {}

    def fact(key, v, path, digits=3):
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError(key)
        facts["sne." + key] = dict(
            value=v,
            text=str(v) if isinstance(v, (str, int)) else f"{v:.{digits}g}",
            tier="P",
            source="sne_validation.json / " + path,
        )

    expected = {(p, a, n, b, i) for p in PROBES for a in SEA for n in SEEDS for b in BANKS for i in range(12)}
    missing = sorted(expected - set(sites))
    if set(sites) - expected:
        raise ValueError("Unexpected SEA site")
    by_arm = {}
    for aff in SEA:
        group = [v for k, v in sites.items() if k[1] == aff]
        valid = [x for x in group if x["valid"]]
        passed = [x["attempts"][-1] for x in valid]
        counts = Counter(a["method"] for a in passed)
        extrema = {
            k: max((abs(a["checks"][k]) for a in passed if k in a["checks"]), default=None) for k in CRITERIA
        }
        post_mass = max((a["post"]["row_sum_error"] for a in passed), default=None)
        arm = dict(
            expected=sum(k[1] == aff for k in expected),
            measured=len(group),
            valid=len(valid),
            methods=dict(counts),
            max_checks=extrema,
            max_post_mass=post_mass,
        )
        by_arm[aff] = arm
        for m in ("expected", "measured", "valid"):
            fact(aff + "." + m, arm[m], f"arms.{aff}.{m}")
        for m in ("torchdr64", "authors64", "dual64", "ea-dual64"):
            arm["methods"].setdefault(m, 0)
            fact(aff + "." + m.replace("-", "_"), arm["methods"][m], f"arms.{aff}.methods.{m}")
        for k, v in extrema.items():
            if v is not None:
                fact(aff + ".max_" + k, v, f"arms.{aff}.max_checks.{k}")
        if post_mass is not None:
            fact(aff + ".max_post_mass", post_mass, f"arms.{aff}.max_post_mass")
    # Each pilot challenge is one case; the reference-code rerun follows the original TorchDR result.
    case = {(x["probe"], x["aff"], x["net"], x["bank"], x["site"]) for x in pilot}
    pilot_rollup = {}
    for m in ("torchdr64", "authors64", "dual64", "ea-dual64"):
        keys = {
            (x["probe"], x["aff"], x["net"], x["bank"], x["site"]): a
            for x in pilot
            for a in x["attempts"]
            if a["method"] == m
        }
        roll = {"tried": len(keys), "passed": sum(a["passed"] for a in keys.values())}
        pilot_rollup[m] = roll
        for k, v in roll.items():
            fact("pilot." + m.replace("-", "_") + "." + k, v, f"pilot_by_method.{m}.{k}")
    # Largest absolute finite mass defect in an unsuccessful, actually executed pilot.
    failed_rows = [
        (abs(w["row_mass"] - 1), x, a, w)
        for x in pilot
        for a in x["attempts"]
        if not a["passed"]
        for w in a["worst_rows"]
    ]
    worst_pilot = None
    if failed_rows:
        _, case_row, attempt, row = max(failed_rows, key=lambda item: item[0])
        worst_pilot = dict(
            method=attempt["method"],
            affinity=case_row["aff"],
            bank=case_row["bank"],
            site=case_row["site_name"],
            source=case_row["source"],
            **row,
        )
        for k in ("cifar_id", "row_mass", "entropy"):
            fact("pilot.worst." + k, worst_pilot[k], "pilot_worst_mass." + k)
    fact("pilot.cases", len(case), "pilot_case_count")
    fact("valid", sum(x["valid"] for x in sites.values()), "valid_sites")
    fact("expected", len(expected), "expected_sites")
    doc = dict(
        schema=1,
        expected_sites=len(expected),
        valid_sites=sum(x["valid"] for x in sites.values()),
        arms=by_arm,
        pilot_worst_mass=worst_pilot,
        pilot_case_count=len(case),
        pilot_by_method=pilot_rollup,
        pilot=pilot,
        setup_errors=infra,
        missing=missing,
        sites=list(sites.values()),
    )
    return doc, facts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--require-complete", action="store_true")
    a = p.parse_args()
    doc, facts = summarize(read_workers())
    if a.require_complete and doc["missing"]:
        raise ValueError(f"Missing {len(doc['missing'])} site records")
    for name, obj in [("sne_validation", doc), ("sne_figure_facts", facts)]:
        (ROOT / (name + ".json")).write_text(
            json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        )
    print({a: (s["valid"], s["measured"], s["expected"]) for a, s in doc["arms"].items()})
