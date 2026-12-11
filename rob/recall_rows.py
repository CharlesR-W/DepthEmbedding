"""Portable per-image numerator of activation-neighbour recall (denominator 15)."""

import base64
import json
from pathlib import Path
import zlib

import numpy as np

from rob.runner import file
from rob.smooth_geometry import K, N_NEIGHBORS, _map_neighbors, _reference_file


def hit_counts(target, coordinates, ids):
    recovered = _map_neighbors(coordinates, ids, N_NEIGHBORS)
    return (target[:, :, None] == recovered[:, None, :]).any(axis=2).sum(axis=1).astype("u1")


def worker(base, unit):
    net, probe, arms = unit["net"], unit["probe"], unit["arms"]
    outputs = {}
    with np.load(_reference_file(base, net, probe)) as ref:
        ids, sites = ref["ids"], ref["sites"].tolist()
        for arm in arms:
            with np.load(file(base, net, probe, arm, "full")) as fit:
                vecs = fit["vecs"][:, :, :K].astype(float)
            counts = np.stack(
                [hit_counts(ref[f"neighbors_{i}"], vectors, ids) for i, vectors in enumerate(vecs)]
            )
            outputs[arm] = base64.b64encode(zlib.compress(counts.tobytes())).decode("ascii")
    return dict(
        ids=ids.tolist(),
        sites=sites,
        denominator=N_NEIGHBORS,
        shape=counts.shape,
        encoding="zlib+base64; uint8[site,image]",
        hits=outputs,
    )


def collect(root, out):
    root = Path(root)
    arrays = {}
    from rob.smooth_jobs import PROBES, SEEDS

    for p in PROBES:
        for n in SEEDS:
            r = json.loads((root / f"{p}_{n}.json").read_bytes())
            if not r["ok"]:
                raise ValueError(r["error"])
            d = r["result"]
            ids = np.array(d["ids"], dtype="i4")
            np.testing.assert_equal(len(np.unique(ids)), 2000)
            np.testing.assert_equal(d["denominator"], N_NEIGHBORS)
            prefix = f"{p}/{n}/"
            arrays[prefix + "ids"] = ids
            arrays[prefix + "sites"] = np.array(d["sites"])
            for a, encoded in d["hits"].items():
                counts = np.frombuffer(zlib.decompress(base64.b64decode(encoded)), dtype="u1").reshape(
                    d["shape"]
                )
                geom_roots = [
                    root.parent / f"smooth-{p}-{a}-geometry",
                    root.parent / "smooth-conventional-geometry",
                ]
                path = next(f for g in geom_roots if (f := g / f"{n}_{p}_{a}_smooth-geometry.json").is_file())
                geom = json.loads(path.read_bytes())["result"]
                for i, row in enumerate(geom["sites"]):
                    np.testing.assert_array_equal(
                        np.bincount(counts[i], minlength=16), row["recall"]["joint"]["count_histogram"]
                    )
                arrays[prefix + a] = counts
    np.savez_compressed(out, **arrays)


if __name__ == "__main__":
    root = Path(__file__).parent
    collect(root / "smooth-results/smooth-image-recall", root / "recall15.npz")
