"""Freeze the prespecified affinity decision using only development score records.

python -m rob.selection --arms knn10,knn15,... --drop sne15='failed validation'
The caller lists eligible arms explicitly. Existing decisions are never replaced.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from rob.design import AFF, NETS
from rob.metrics import selection_null

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "rob/results"
FROZEN = ROOT / "rob/selection.json"


@dataclass
class Record:
    source: str
    digest: str
    unit: dict
    result: dict
    error: str | None
    seconds: float

    @property
    def key(self):
        u = self.unit
        variant = f"site-{u['site']}" if u["kind"] == "sea-site" else u.get("variant", "default")
        return (
            u.get("probe", "dev"),
            u["kind"],
            u.get("net", "c10-s0"),
            u.get("aff", "knn15"),
            variant,
            u.get("bank", "full"),
        )


def load_records(root=RESULTS, *, dev_selection_only=False, kinds=None):
    """Skip pilots; prefer a successful retry to a failure. Ambiguous successful
    reruns with differing data require an explicitly named retry/revision stage.
    Development-selection mode never opens any fresh-probe record.
    """
    root = Path(root)
    out, attempts = {}, []
    key_precedence = {}

    def priority(stage):
        rev = re.findall(r"(?:retry|rev|r)[-_]?(\d+)(?=$|[-_])", stage)
        return max(map(int, rev)) if rev else int("retry" in stage)

    for path in sorted(root.glob("*/*.json")):
        stage = path.parent.name
        if "pilot" in stage or path.name in ("MANIFEST.json", "selection.json"):
            continue
        if dev_selection_only and (
            "dev" not in re.split("[-_]", stage)
            or "fresh" in stage
            or not (path.stem.endswith("_selection") or path.stem.endswith("_split"))
        ):
            continue
        raw = path.read_bytes()
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get("unit"), dict) or "ok" not in data:
            continue
        u = data["unit"]
        if kinds is not None and u["kind"] not in kinds:
            continue
        if dev_selection_only and u.get("probe", "dev") != "dev":
            raise ValueError(f"Unexpected probe in development file {path}")
        if dev_selection_only and (u.get("kind") not in ("selection", "split") or u.get("net") not in NETS[:2]):
            continue
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        error = None if data["ok"] else data.get("error", "unit failed")
        if u["kind"] == "sea-site" and not (data.get("result") or {}).get("valid"):
            error = error or "affinity did not pass site validation"
        rec = Record(
            str(path.relative_to(root)),
            hashlib.sha256(canonical).hexdigest(),
            u,
            data.get("result", {}),
            error,
            float(data["seconds"]),
        )
        attempts.append(rec)
        level = (rec.error is None, priority(stage))
        key = rec.key
        prior = out.get(key)
        if (
            prior is not None
            and level == key_precedence[key]
            and rec.error is None
            and prior.result != rec.result
        ):
            raise ValueError(
                f"Ambiguous results for {key}: {prior.source} and {rec.source}. Name retry stages with a numeric revision."
            )
        if prior is None or level >= key_precedence[key]:
            out[key], key_precedence[key] = rec, level
    return out, attempts


def rec_for(records, probe, kind, net, aff, variant="default", bank="full"):
    key = (probe, kind, net, aff, variant, bank)
    r = records.get(key)
    if not r or r.error:
        raise ValueError(f"Missing successful {key}" + (f" ({r.source})" if r else ""))
    return r


def arm_components(records, arms, probe):
    comp = {}
    seeds = {}
    overlap = {}
    ids0 = None
    sources = {}
    for arm in arms:
        seed = rec_for(records, probe, "selection", NETS[1], arm)
        halves = [rec_for(records, probe, "split", net, arm) for net in NETS[:2]]
        for r in halves:
            ids = r.result["evaluation_ids"]
            if len(ids) != 400 or len(set(ids)) != 400 or (ids0 is not None and ids != ids0):
                raise ValueError(f"Common OOS evaluation identities failed: {r.source}")
            ids0 = ids
        seed_row = seed.result
        if seed_row["draws"] != 39 or any(
            len(seed_row[key + "_draws"]) != 39 for key in ("free", "within_class")
        ):
            raise ValueError(f"Missing synchronized seed permutations in {seed.source}")
        splits = [r.result["curve"]["16"]["overlap"] for r in halves]
        calibrated = seed_row["free"]["calibrated"]
        if not all(np.isfinite(v) and 0 <= v <= 1.0 + 1e-12 for v in [*splits, calibrated]):
            raise ValueError(f"Invalid component for {arm}")
        overlap[arm] = float(np.mean(splits))
        seeds[arm] = seed_row
        comp[arm] = dict(
            split_by_seed=splits,
            split=overlap[arm],
            seed_calibrated=calibrated,
            seed_observed=seed_row["observed"],
            seed_free=seed_row["free"],
            seed_within=seed_row["within_class"],
            score=0.5 * (overlap[arm] + calibrated),
            sources=[r.source for r in [*halves, seed]],
        )
        sources.update({r.source: r.digest for r in [*halves, seed]})
    return comp, seeds, overlap, sources, ids0


def decision(records, arms, dropped):
    if not arms or len(set(arms)) != len(arms) or set(arms) - set(AFF) or "knn15" not in arms:
        raise ValueError("Require distinct eligible affinities from design.AFF including knn15")
    if set(dropped) != set(AFF) - set(arms):
        raise ValueError(f"Document exclusions using --drop AFF=REASON for {sorted(set(AFF) - set(arms))}")
    comp, seeds, splits, sources, ids = arm_components(records, arms, "dev")
    null = selection_null(seeds, splits)
    for arm in arms:
        np.testing.assert_allclose(null["composite"][arm], comp[arm]["score"], atol=1e-12, rtol=0)
    order = sorted(arms, key=lambda a: (-comp[a]["score"], a != "knn15", a))
    comparator = "knn15" if null["winner"] != "knn15" else next((a for a in order if a != "knn15"), None)
    if comparator is None:
        raise ValueError("A comparative fresh confirmation needs two eligible arms")
    return dict(
        schema=1,
        probe="dev",
        arms=list(arms),
        dropped=dropped,
        winner=null["winner"],
        fresh_comparator=comparator,
        components=comp,
        selection_null=null,
        source_sha256=sources,
        digest_format="sha256 of sorted compact JSON",
        evaluation_ids_sha256=hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest(),
    )


def freeze(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        json.dump(doc, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    try:
        try:
            os.link(name, path)
        except FileExistsError:
            if json.loads(path.read_bytes()) != doc:
                raise ValueError(f"Existing frozen decision conflicts with recomputation: {path}")
    finally:
        name.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--out", type=Path, default=FROZEN)
    p.add_argument("--arms", required=True)
    p.add_argument("--drop", action="append", default=[], metavar="AFF=REASON")
    args = p.parse_args()
    arms = args.arms.split(",")
    dropped = dict(v.split("=", 1) for v in args.drop)
    if any(not v.strip() for v in dropped.values()):
        p.error("Each excluded arm needs its recorded reason")
    records, _ = load_records(args.results, dev_selection_only=True)
    doc = decision(records, arms, dropped)
    freeze(args.out, doc)
    print(
        json.dumps(
            {"winner": doc["winner"], "scores": doc["selection_null"]["composite"], "path": str(args.out)}
        )
    )
