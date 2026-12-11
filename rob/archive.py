"""Pack completed remote stage logs into one deterministic, portable evidence file per stage.

python -m rob.archive pack dev-fits ...
python -m rob.archive unpack dev-fits ...
"""

import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).parent


def stage_dirs(stage):
    if stage.startswith("smooth-"):
        return ROOT / "smooth-results", ROOT / "smooth-evidence"
    return ROOT / "results", ROOT / "evidence"


def pack(stage):
    results, evidence = stage_dirs(stage)
    src = results / stage
    rows = [json.loads(p.read_text()) for p in sorted(src.glob("*.json")) if p.name != "MANIFEST.json"]
    if not rows:
        raise ValueError("No worker records in " + str(src))
    manifest_path = src / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if manifest is not None:
        named = {r["name"] for r in manifest if isinstance(r, dict)}
        written = {r["unit"]["name"] for r in rows}
        if named != written:
            raise ValueError((stage, sorted(named - written), sorted(written - named)))
    dest = evidence / (stage + ".json.gz")
    dest.parent.mkdir(exist_ok=True)
    doc = dict(manifest=manifest, records=rows)
    dest.write_bytes(
        gzip.compress(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
    )


def unpack(stage):
    results, evidence = stage_dirs(stage)
    doc = json.loads(gzip.decompress((evidence / (stage + ".json.gz")).read_bytes()))
    dest = results / stage
    dest.mkdir(parents=True, exist_ok=True)
    for row in doc["records"]:
        (dest / (row["unit"]["name"] + ".json")).write_text(json.dumps(row, allow_nan=False))
    if doc["manifest"] is not None:
        (dest / "MANIFEST.json").write_text(json.dumps(doc["manifest"]))


if __name__ == "__main__":
    action, *stages = sys.argv[1:]
    for stage in stages:
        {"pack": pack, "unpack": unpack}[action](stage)
