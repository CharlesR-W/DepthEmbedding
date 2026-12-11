"""Detached Modal CPU run, with one independent worker per case and subset."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback

import modal

ROOT = Path(__file__).resolve().parents[1]
APP = os.environ.get("DEPTH_MONO_APP", "depth-embedding-mono")
RESULT_VOLUME = "crw-depth-xp-results"
UNITS = ("cifar", "inval", "c10up", "cifar-seed1", "cifar-500", "inval-500", "c10up-500")
CORES, MEMORY_GIB, TIMEOUT = 4, 12, 2100
NAMES = ("spacetime.py", "sets_analysis.py", "sets_chi2.py", "sets_kmeans.py", "xp/dm.py",
         "ends/constants.py", "ends/metrics.py", "ends/viewer.py",
         "mono/inputs.py", "mono/geometry.py", "mono/partitions.py", "mono/compute.py")
RATE = CORES / 2 * .0000131 + MEMORY_GIB * .00000222
COORD_RATE = .0000131 / 8 + .5 * .00000222
app = modal.App(APP)
results = modal.Volume.from_name(RESULT_VOLUME)
cifar = modal.Volume.from_name("cm-cifar-coherent").read_only()
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "pillow==12.1.0")
         .env({"PYTHONPATH": "/root/depth:/root/depth/xp:/root/depth/ends", "PYTHONHASHSEED": "0",
               "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": str(CORES), "MKL_NUM_THREADS": "2"}))
for file in NAMES:
    image = image.add_local_file(str(ROOT / file), f"/root/depth/{file}")


@app.function(image=image, cpu=CORES, memory=MEMORY_GIB * 1024, timeout=TIMEOUT, scaledown_window=5,
              max_containers=7, volumes={"/pre": results, "/cifar": cifar})
def worker(run_id, name):
    from mono.compute import run, write_json
    results.reload()
    started = time.monotonic()
    dest = Path("/pre/analysis/mono") / run_id / name
    try:
        timing = run(name.removesuffix("-500"), name.endswith("-500"), dest)
    except Exception as error:
        traceback.print_exc()
        elapsed = time.monotonic() - started
        return dict(name=name, error=str(error), seconds=elapsed, estimated_usd=(elapsed + 5) * RATE)
    timing.update(name=name, estimated_usd=(time.monotonic() - started + 5) * RATE)
    write_json(dest / "timing.json", timing)
    results.commit()
    return timing


@app.function(image=image, cpu=.25, memory=512, timeout=TIMEOUT + 240, scaledown_window=5)
def coordinate(run_id, names):
    started = time.monotonic()
    rows = []
    units = worker.starmap([(run_id, name) for name in names], return_exceptions=True, order_outputs=False)
    for row in units:
        if isinstance(row, Exception):
            row = dict(error=str(row))
        rows.append(row)
        print(row, flush=True)
    elapsed = time.monotonic() - started
    return dict(run=run_id, rows=rows, wall_seconds=elapsed,
                estimated_coordinator_usd=(elapsed + 5) * COORD_RATE)


@app.function(image=image, cpu=2, memory=2048, timeout=60, scaledown_window=5,
              volumes={"/pre": results.read_only(), "/cifar": cifar})
def check_reversal_kernel(name):
    """Replay the small kernel control independently of the main workers."""
    import numpy as np
    from mono.geometry import reversal_kernel
    from mono.inputs import OLD, PRE, CASES, STEP

    started = time.monotonic()
    net, probe = CASES[name]
    if name == "cifar":
        base = OLD / "work/r20s0b"
        stem, logits = (np.load(base / f"gram_{STEP}_{i}.npy", mmap_mode="r") for i in (0, 11))
    elif name == "cifar-seed1":
        native = np.load(PRE / "embed/c10-s1/c10/gram.npy", mmap_mode="r")
        stem, logits = native[0], native[-1]
    else:
        base = PRE / "embed" / net / probe
        stem, logits = (np.load(base / file, mmap_mode="r")[0] for file in ("gram.npy", "gram_head.npy"))
    result = reversal_kernel(stem, logits)
    elapsed = time.monotonic() - started
    return name, dict(kernel=result, seconds=elapsed, estimated_usd=(elapsed + 5) * (.0000131 + 2 * .00000222))


@app.local_entrypoint()
def quick_reversal(output: str):
    names = ("cifar", "inval", "c10up", "cifar-seed1")
    rows = dict(check_reversal_kernel.map(names))
    Path(output).write_text(json.dumps(rows, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    launch = sub.add_parser("launch")
    launch.add_argument("run")
    launch.add_argument("names", nargs="*")
    status = sub.add_parser("status")
    status.add_argument("call")
    args = parser.parse_args()
    if args.command == "launch":
        names = args.names or UNITS
        if len(set(names)) != len(names) or not set(names) <= set(UNITS):
            parser.error(f"expected distinct worker names from {', '.join(UNITS)}")
        f = modal.Function.from_name(APP, "coordinate")
        print(f.spawn(args.run, names).object_id)
    else:
        try:
            result = modal.FunctionCall.from_id(args.call).get(timeout=0)
        except TimeoutError:
            print("running")
        else:
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
