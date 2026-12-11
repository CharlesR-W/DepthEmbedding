"""Package measured units, cross-seed comparisons, and the shared CIFAR sprite."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from mono.partitions import KS, Partition, compare

ROOT = Path(__file__).resolve().parents[1]
SPRITE = ROOT / "site/assets/talk/sets"
PRIMARY = ("cifar", "inval", "c10up")
REQUIRED = (*PRIMARY, "cifar-seed1", *(f"{name}-500" for name in PRIMARY))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".json.new")
    temporary.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")
    temporary.replace(path)


def check_cifar_sprite(source=SPRITE):
    from PIL import Image

    doc = json.loads((source / "sprite.json").read_text())
    with np.load(ROOT / "data/r20s0b/probe.npz") as probe:
        np.testing.assert_array_equal(probe["labels"], doc["labels"])
        tile, cols, rows = (doc[key] for key in ("tile", "cols", "rows"))
        sheet = np.asarray(Image.open(source / "sprite.png").convert("RGB"))
        raw = probe["images"]
        sprites = sheet.reshape(rows, tile, cols, tile, 3).transpose(0, 2, 1, 3, 4).reshape(raw.shape)
        mae = np.abs(sprites.astype(float) - raw).mean(axis=(1, 2, 3))
        # The shipped PNG was decoded from a lossy WebP. Check each tile
        # against the ordered native probe, including images of the same class.
        assert mae.max() < 10, mae.max()
    return dict(source=str(SPRITE.relative_to(ROOT)), mean_pixel_abs_error=float(mae.mean()),
                max_tile_mean_pixel_abs_error=float(mae.max()))


def cross_seed(path, other_path, summary, other):
    out = {}
    with np.load(path / "arrays.npz") as a, np.load(other_path / "arrays.npz") as b:
        for key in ("probe_ids", "true_labels", "class_names"):
            np.testing.assert_array_equal(a[key], b[key])
        for K, partitions in summary["partitions"].items():
            out[K] = {}
            for k, rows in partitions.items():
                out[K][k] = {}
                for name, sr in rows["against_true_classes"].items():
                    key = f"partition/{K}/{k}/{name}"
                    other_restart = other["partitions"][K][k]["against_true_classes"][name]["restart"]
                    p = Partition(a[key], [], sr["restart"])
                    q = Partition(b[key], [], other_restart)
                    out[K][k][name] = compare(p, q)
    return out


def package(parts, output, timing, kernel_control=None):
    output.mkdir(parents=True, exist_ok=True)
    summaries = {}
    sprite_check = check_cifar_sprite()
    timings = {}
    for name in REQUIRED:
        path, dest = parts / name, output / name
        dest.mkdir(exist_ok=True)
        for file in path.iterdir():
            if file.is_file():
                shutil.copyfile(file, dest / file.name)
        summaries[name] = json.loads((dest / "summary.json").read_text())
        timings[name] = json.loads((dest / "timing.json").read_text())
    for name, row in (kernel_control or {}).items():
        summaries[name]["controls"]["exact_reversal"]["kernel"] = row["kernel"]
    for name in ("cifar", "c10up"):
        dest, summary = output / name, summaries[name]
        for filename in ("sprite.png", "sprite.json"):
            shutil.copyfile(SPRITE / filename, dest / filename)
        with np.load(dest / "arrays.npz") as z, np.load(ROOT / "data/r20s0b/probe.npz") as probe:
            np.testing.assert_array_equal(z["probe_ids"], probe["idx"])
            np.testing.assert_array_equal(z["true_labels"], probe["labels"])
        summary["provenance"]["sprite_reuse_check"] = sprite_check
    summaries["cifar"]["sensitivity"]["seed_1"] = dict(
        summary_path="../cifar-seed1/summary.json", case=summaries["cifar-seed1"],
        cross_seed=cross_seed(output / "cifar", output / "cifar-seed1", summaries["cifar"],
                              summaries["cifar-seed1"]),
    )
    for name in PRIMARY:
        summaries[name]["sensitivity"]["subset_500"] = dict(
            summary_path=f"../{name}-500/summary.json", case=summaries[f"{name}-500"])
    for name, summary in summaries.items():
        path = output / name
        write_json(path / "summary.json", summary)
    files = {str(p.relative_to(output)): digest(p) for p in sorted(output.glob("*/*")) if p.is_file()}
    write_json(output / "index.json", dict(schema_version=1, cases=PRIMARY, units=REQUIRED, ks=list(KS),
                                         modal=timing, timings=timings, sha256=files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--timing", type=Path, required=True)
    parser.add_argument("--kernel-control", type=Path)
    args = parser.parse_args()
    kernel_control = json.loads(args.kernel_control.read_text()) if args.kernel_control else None
    package(args.parts, args.output, json.loads(args.timing.read_text()), kernel_control)
