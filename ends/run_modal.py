"""Detached CPU coordinator and one end-geometry unit per network."""
import argparse
import json
from pathlib import Path
import time

import modal

from constants import MOUNT, NETS, PIXEL_SOURCE, REFERENCE, REMOTE, REPO, STEP, VOLUME

APP = "depth-embedding-ends-compute"
CORES, MEM_GIB, TIMEOUT = 4, 12, 1200
RATE = CORES * .0000131 + MEM_GIB * .00000222
COORD_RATE = .0000131 / 8 + .00000222 / 2
app = modal.App(APP)
volume = modal.Volume.from_name(VOLUME)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy", "scipy")
         .env({"PYTHONPATH": "/root/depth:/root/depth/ends:/root/depth/xp",
               "OPENBLAS_NUM_THREADS": str(CORES), "OMP_NUM_THREADS": str(CORES),
               "MKL_NUM_THREADS": str(CORES)}))
for path in ("spacetime.py", "xp/dm.py", "xp/xlib.py", "ends/constants.py", "ends/metrics.py",
             "ends/compute.py", "ends/viewer.py"):
    image = image.add_local_file(str(REPO / path), f"/root/depth/{path}")


def load_inputs(run, short, pinned):
    import numpy as np
    import spacetime as st
    import dm
    import xlib

    ids, labels, sites = pinned["probe_idx"], pinned["labels"], pinned["sites"]
    with np.load(MOUNT / "analysis/r20s0b/probe.npz") as z:
        np.testing.assert_array_equal(z["idx"], ids)
        np.testing.assert_array_equal(z["labels"], labels)
    n = len(ids)
    walks = np.empty((len(sites) + 1, n, n), dtype=np.float64)
    values = np.empty((len(walks), n), dtype=np.float64)
    vectors = np.empty_like(walks)
    # The exact directed neighbours already determine the affinity. Distances
    # are metadata in knn_kernel when neighbours are supplied.
    unused_distances = np.broadcast_to(0., (n, n))

    def from_neighbours(i, nn):
        assert nn.shape == (n, 15) and np.all(nn < n)
        assert not (nn == np.arange(n)[:, None]).any()
        kernel = dm.knn_kernel(unused_distances, neighbors=nn)
        walks[i] = kernel["P"] * .5
        walks[i].flat[::n+1] += .5
        values[i:i+1], vectors[i:i+1] = xlib.site_spectra([kernel])

    input_dir = REMOTE / run / "inputs"
    with np.load(input_dir / f"{PIXEL_SOURCE}.npz") as pixels:
        np.testing.assert_array_equal(pixels["probe_idx"], ids)
        np.testing.assert_array_equal(pixels["labels"], labels)
        from_neighbours(0, pixels["pixel_neighbours"])
    if short == REFERENCE:
        for j in range(len(sites)):
            path = MOUNT / "work/r20s0b" / f"operators_{STEP}_{j}.npy"
            walks[j+1] = np.load(path, mmap_mode="r")[0]
            values[j+1:j+2], vectors[j+1:j+2] = st.site_eigs(walks[j+1:j+2])
        source = "stored r20s0b rule-0 lazy walks"
    else:
        with np.load(input_dir / f"{short}.npz") as z:
            np.testing.assert_array_equal(z["probe_idx"], ids)
            np.testing.assert_array_equal(z["labels"], labels)
            np.testing.assert_array_equal(z["sites"], sites)
            for i, nn in enumerate(z["neighbours"], 1):
                from_neighbours(i, nn)
        source = "rule-0 walks from checkpoint replay"
    row_error, symmetry = 0., 0.
    for walk in walks:
        row_error = max(row_error, float(np.max(np.abs(walk.sum(1) - 1))))
        symmetry = max(symmetry, float(np.max(np.abs(walk - walk.T))))
    assert row_error < 1e-9 and symmetry < 1e-12, (row_error, symmetry)
    return walks, (values, vectors), ("pixels", *sites), dict(
        source=source, walk_max_row_error=row_error, walk_max_asymmetry=symmetry)


@app.function(image=image, cpu=CORES, memory=MEM_GIB * 1024, timeout=TIMEOUT,
              scaledown_window=5, max_containers=6, retries=0, volumes={"/out": volume})
def unit(run_id, short):
    import numpy as np
    import compute

    started = time.monotonic()
    volume.reload()
    base = REMOTE / run_id
    with np.load(base / "viewer" / f"{short}.npz") as z:
        pinned = dict(z)
    walks, eigs, sites, provenance = load_inputs(run_id, short, pinned)
    loaded_seconds = time.monotonic() - started
    seed = 2810 + list(NETS).index(short)
    measures, arrays, diagnostics = compute.run(walks, eigs, sites, pinned["labels"], pinned, seed)
    dest = base / "parts"
    dest.mkdir(parents=True, exist_ok=True)
    arrays.update(probe_idx=pinned["probe_idx"], labels=pinned["labels"])
    np.savez_compressed(dest / f"{short}.npz", **arrays)
    seconds = time.monotonic() - started
    timing = dict(network=short, seconds=seconds, load_seconds=loaded_seconds,
                  estimated_usd=seconds * RATE)
    row = dict(network=NETS[short], short=short, seed=seed, timing=timing,
               measures=measures, chains=diagnostics, provenance=provenance)
    (dest / f"{short}.json").write_text(json.dumps(row, allow_nan=False) + "\n")
    volume.commit()
    return timing


@app.function(image=image, cpu=.25, memory=512, timeout=1400, scaledown_window=5,
              volumes={"/out": volume})
def coordinate(run_id, shorts):
    started = time.monotonic()
    rows = []
    if shorts:
        units = unit.starmap([(run_id, s) for s in shorts], return_exceptions=True)
        for short, row in zip(shorts, units, strict=True):
            if isinstance(row, Exception):
                row = dict(network=short, error=str(row))
            rows.append(row)
            print(row, flush=True)
    volume.reload()
    elapsed = time.monotonic() - started
    return dict(rows=rows, seconds=elapsed, estimated_coordinator_usd=elapsed * COORD_RATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    launch = sub.add_parser("launch")
    launch.add_argument("run")
    launch.add_argument("networks", nargs="*", metavar="NETWORK")
    status = sub.add_parser("status")
    status.add_argument("call")
    args = parser.parse_args()
    if args.command == "launch":
        shorts = args.networks or list(NETS)
        if len(set(shorts)) != len(shorts) or not set(shorts) <= set(NETS):
            parser.error(f"expected distinct networks from {', '.join(NETS)}")
        coordinator = modal.Function.from_name(APP, "coordinate")
        print(coordinator.spawn(args.run, shorts).object_id)
    else:
        try:
            result = modal.FunctionCall.from_id(args.call).get(timeout=0)
        except TimeoutError:
            print("running")
        else:
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
