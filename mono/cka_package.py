"""Stage packaged inputs for Modal and merge the resulting comparison assets."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from mono.summarize import REQUIRED, digest, write_json


def stage(source, dest):
    for unit in REQUIRED:
        path = dest / unit
        path.mkdir(parents=True, exist_ok=True)
        summary = json.loads((source / unit / "summary.json").read_text())
        write_json(path / "summary.json", {key: summary[key] for key in ("chains", "progress")})
        with np.load(source / unit / "arrays.npz") as z:
            keys = ("probe_ids", "true_labels", "progress/pairs", "progress/dissimilarities",
                    "progress/neighbours", "frames/full+pix")
            np.savez_compressed(path / "arrays.npz", **{key: z[key] for key in keys if key in z})


def merge(parts, output):
    for unit in REQUIRED:
        for name in ("cka.npz", "cka-summary.json"):
            if not (parts / unit / name).is_file():
                raise FileNotFoundError(parts / unit / name)
    index = json.loads((output / "index.json").read_text())
    for unit in REQUIRED:
        dest = output / unit
        summary = json.loads((dest / "summary.json").read_text())
        summary["geometry_comparison"] = json.loads((parts / unit / "cka-summary.json").read_text())
        shutil.copyfile(parts / unit / "cka.npz", dest / "cka.npz")
        write_json(dest / "summary.json", summary)
        for name in ("summary.json", "cka.npz"):
            index["sha256"][f"{unit}/{name}"] = digest(dest / name)
    write_json(output / "index.json", index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "merge"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    {"stage": stage, "merge": merge}[args.action](args.source, args.destination)
