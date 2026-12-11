"""Deploy a detached CPU sweep and report its call status.

modal deploy -m mono.coupling_modal
python -m mono.coupling_modal launch RUN
python -m mono.coupling_modal status CALL
"""
import argparse
import json
from pathlib import Path
import time

import modal

from mono.coupling import CASES
from mono.run_modal import COORD_RATE, NAMES, RESULT_VOLUME, ROOT

APP = "depth-embedding-mono-coupling"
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
for file in (*NAMES, "mono/coupling.py"):
    image = image.add_local_file(str(ROOT / file), f"/root/depth/{file}")


@app.function(image=image, cpu=CORES, memory=MEMORY_GIB * 1024, timeout=TIMEOUT,
              scaledown_window=5, max_containers=len(CASES), volumes={"/pre": results, "/cifar": cifar})
def worker(run_id, case, reference):
    from mono.coupling import fit_case

    start = time.monotonic()
    results.reload()
    dest = Path("/pre/analysis/mono-coupling") / run_id / case
    timing = fit_case(case, reference, dest)
    results.commit()
    seconds = time.monotonic() - start
    return dict(case=case, seconds=seconds, estimated_usd=(seconds + 5) * RATE, **timing)


@app.function(image=image, cpu=.25, memory=512, timeout=TIMEOUT + 180, scaledown_window=5)
def coordinate(run_id, references):
    start = time.monotonic()
    rows = []
    for result in worker.starmap([(run_id, case, ref) for case, ref in references.items()],
                                 return_exceptions=True, order_outputs=False):
        row = dict(error=str(result)) if isinstance(result, Exception) else result
        rows.append(row)
        print(row, flush=True)
    seconds = time.monotonic() - start
    return dict(run_id=run_id, rows=rows, wall_seconds=seconds,
                estimated_coordinator_usd=(seconds + 5) * COORD_RATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("launch")
    launch.add_argument("run_id")
    launch.add_argument("--case", choices=CASES, action="append")
    status = commands.add_parser("status")
    status.add_argument("call")
    status.add_argument("--wait", type=int, default=0)
    args = parser.parse_args()
    if args.command == "launch":
        refs = {}
        for case in args.case or CASES:
            doc = json.loads((ROOT / "data/mono" / case / "summary.json").read_text())
            refs[case] = dict(doc["chains"]["full"], probe_ids_sha256=doc["provenance"]["probe_ids_sha256"])
        print(modal.Function.from_name(APP, "coordinate").spawn(args.run_id, refs).object_id)
    else:
        try:
            result = modal.FunctionCall.from_id(args.call).get(timeout=args.wait)
        except TimeoutError:
            print("running")
        else:
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
