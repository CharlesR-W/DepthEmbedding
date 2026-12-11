"""Replay two-site monotonicity chains and export per-image frames.

modal deploy -m mono.ends_frames_modal
python -m mono.ends_frames_modal launch RUN
python -m mono.ends_frames_modal status CALL
"""
import argparse
import json
from pathlib import Path
import time

import modal

from mono.coupling import CASES
from mono.run_modal import COORD_RATE, NAMES, RESULT_VOLUME, ROOT
from mono.ends_frames import CHAINS

APP = "depth-embedding-mono-ends-frames"
CORES, MEMORY_GIB, TIMEOUT = 4, 8, 1200
RATE = CORES / 2 * .0000131 + MEMORY_GIB * .00000222
app = modal.App(APP)
results = modal.Volume.from_name(RESULT_VOLUME)
cifar = modal.Volume.from_name("cm-cifar-coherent").read_only()
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy==2.4.2", "scipy==1.17.0", "scikit-learn==1.8.0", "pillow==12.1.0")
         .env({"PYTHONPATH": "/root/depth:/root/depth/xp:/root/depth/ends",
               "PYTHONHASHSEED": "0", "OPENBLAS_NUM_THREADS": "2",
               "OMP_NUM_THREADS": str(CORES), "MKL_NUM_THREADS": "2"}))
for file in (*NAMES, "mono/ends_frames.py"):
    image = image.add_local_file(str(ROOT / file), f"/root/depth/{file}")


@app.function(image=image, cpu=CORES, memory=MEMORY_GIB * 1024, timeout=TIMEOUT,
              scaledown_window=5, max_containers=len(CASES), volumes={"/pre": results, "/cifar": cifar})
def worker(run_id, case, references, full_reference=None):
    from mono.ends_frames import fit_case

    results.reload()
    dest = Path("/pre/analysis/mono-ends-frames") / run_id / case / "ends_frames.npz"
    row = fit_case(case, references, dest, full_reference)
    results.commit()
    seconds = row["seconds"]
    return dict(**row, estimated_usd=(seconds + 5) * RATE)


@app.function(image=image, cpu=.25, memory=512, timeout=TIMEOUT + 180, scaledown_window=5)
def coordinate(run_id, jobs):
    started = time.monotonic()
    rows = []
    for result in worker.starmap(jobs, return_exceptions=True, order_outputs=False):
        row = dict(error=str(result)) if isinstance(result, Exception) else result
        rows.append(row)
        print(row, flush=True)
    seconds = time.monotonic() - started
    return dict(run_id=run_id, rows=rows, wall_seconds=seconds,
                estimated_coordinator_usd=(seconds + 5) * COORD_RATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("launch")
    launch.add_argument("run_id")
    status = commands.add_parser("status")
    status.add_argument("call")
    status.add_argument("--wait", type=int, default=0)
    args = parser.parse_args()
    if args.command == "launch":
        import numpy as np

        jobs = []
        for case in CASES:
            doc = json.loads((ROOT / "data/mono" / case / "summary.json").read_text())
            references = {name: dict(doc["chains"][name], probe_ids_sha256=doc["provenance"]["probe_ids_sha256"])
                          for name in (*CHAINS, "full")}
            full_reference = None
            if case == "cifar":
                with np.load(ROOT / "data/mono" / case / "arrays.npz", allow_pickle=False) as z:
                    full_reference = z["frames/full"]
            jobs.append((args.run_id, case, references, full_reference))
        print(modal.Function.from_name(APP, "coordinate").spawn(args.run_id, jobs).object_id)
    else:
        try:
            result = modal.FunctionCall.from_id(args.call).get(timeout=args.wait)
        except TimeoutError:
            print("running")
        else:
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
