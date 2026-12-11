"""Detached robustness workers. Invoke from repo root: uv run --with modal python -m rob.modal_job deploy|launch|status|fetch ..."""

from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import time
import modal

ROOT = Path(__file__).resolve().parents[1]
APP = os.environ.get("ROB_APP", "crw-depth-robustness-batch")
FOLLOW = os.environ.get("ROB_FOLLOW", "") == "1"
REV = os.environ.get("ROB_REV", "batch1")
VOLUME = modal.Volume.from_name("crw-depth-xp-results")
MOUNTS = {"/results": VOLUME, "/out": modal.Volume.from_name("cm-cifar-coherent").read_only()}
BASE = Path("/results/rob/v1")
app = modal.App(APP)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "numpy", "scipy")
    .pip_install("torchdr==0.5", "scikit-learn", "torchvision", "matplotlib")
    .run_commands('python -c "from torchdr import SymmetricEntropicAffinity"')
    .env(
        {
            "ROB_APP": APP,
            "ROB_FOLLOW": "1" if FOLLOW else "0",
            "ROB_REV": REV,
            "ROB_REVISION": REV,
            "PYTHONPATH": "/root/project:/root/project/xp:/root/project/opt:/root/zoo:/opt/sea_ref",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
        }
    )
)
if FOLLOW:
    # Authors' code is used unmodified at a pinned public revision.
    image = image.pip_install("tqdm").run_commands(
        "python -c \"import urllib.request; urllib.request.urlretrieve('https://codeload.github.com/PythonOT/SNEkhorn/tar.gz/48178d4c16f00df171792dd115c7d742b0f73a38', '/tmp/sea-ref.tgz')\"",
        "mkdir -p /opt/sea_ref && tar xzf /tmp/sea-ref.tgz --strip-components=1 -C /opt/sea_ref",
    )
for rel in ("rob", "opt", "xp", "upstream/spectral_align", "upstream/cifar_more"):
    image = image.add_local_dir(
        ROOT / rel,
        remote_path="/root/project/" + rel,
        ignore=[
            "**/__pycache__/**",
            "**/pages/**",
            "**/runs/**",
            "**/out/**",
            "**/.git/**",
            "**/results/**",
            "**/smooth-results/**",
        ],
    )
for name in ("spacetime.py", "spacetime_stage.py", "coherent.py", "seba.py"):
    image = image.add_local_file(ROOT / name, remote_path="/root/project/" + name)
image = image.add_local_dir(Path.home() / "Programming/ModelZoo/src", remote_path="/root/zoo")


def execute(unit):
    if FOLLOW:
        from rob.smooth_jobs import run
    else:
        from rob.runner import run

    start = time.monotonic()
    try:
        result = run(BASE, unit)
        record = dict(ok=True, result=result)
    except Exception:
        import traceback

        record = dict(ok=False, error=traceback.format_exc())
    record.update(unit=unit, seconds=time.monotonic() - start, revision=REV)
    path = BASE / "logs" / unit["run"] / (unit["name"] + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, allow_nan=False, default=lambda x: x.tolist()))
    VOLUME.commit()
    print({k: v for k, v in record.items() if k != "result"}, flush=True)
    return {"ok": record["ok"], "seconds": record["seconds"], "name": unit["name"]}


@app.function(
    name="gpu-" + REV,
    image=image,
    gpu="L4",
    cpu=4,
    memory=12288,
    timeout=900,
    volumes=MOUNTS,
    max_containers=8,
    retries=0,
)
def gpu(unit: dict):
    VOLUME.reload()
    return execute(unit)


@app.function(
    name="cpu-" + REV,
    image=image,
    cpu=4,
    memory=12288,
    timeout=1800,
    volumes=MOUNTS,
    max_containers=16,
    retries=0,
)
def cpu(unit: dict):
    VOLUME.reload()
    return execute(unit)


@app.function(
    name="a100-" + REV,
    image=image,
    gpu="A100-40GB",
    cpu=4,
    memory=12288,
    timeout=1800,
    volumes=MOUNTS,
    max_containers=12,
    retries=0,
)
def a100(unit: dict):
    VOLUME.reload()
    return execute(unit)


@app.function(name="coordinator-" + REV, image=image, timeout=7200, volumes=MOUNTS)
def coordinator(label: str, units: list):
    from concurrent.futures import ThreadPoolExecutor

    def batch(device, fn):
        group = [dict(u, run=label) for u in units if u.get("hardware", "cpu") == device]
        return (
            [repr(r) if isinstance(r, Exception) else r for r in fn.map(group, return_exceptions=True)]
            if group
            else []
        )

    with ThreadPoolExecutor(3) as pool:
        parts = [pool.submit(batch, *entry) for entry in [("cpu", cpu), ("gpu", gpu), ("a100", a100)]]
        rows = sum([f.result() for f in parts], [])
    p = BASE / "logs" / label / "MANIFEST.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    VOLUME.reload()
    p.write_text(json.dumps(rows))
    import gzip

    records = [json.loads(q.read_text()) for q in sorted(p.parent.glob("*.json")) if q.name != "MANIFEST.json"]
    (p.parent / "records.json.gz").write_bytes(
        gzip.compress(json.dumps(records, allow_nan=False).encode(), mtime=0)
    )
    VOLUME.commit()
    return rows


if __name__ == "__main__":
    import subprocess

    action, *args = sys.argv[1:]
    if action == "deploy":
        subprocess.run([sys.executable, "-m", "modal", "deploy", str(Path(__file__).resolve())], check=True)
    elif action == "launch":
        label, config = args
        units = json.loads(Path(config).read_text())
        call = modal.Function.from_name(APP, "coordinator-" + REV).spawn(label, units)
        print(call.object_id, flush=True)
    elif action == "status":
        print(modal.FunctionCall.from_id(args[0]).get(timeout=float(args[1]) if len(args) > 1 else 0))
    elif action == "fetch":
        label = args[0]
        dest = ROOT / "rob" / ("smooth-results" if FOLLOW else "results") / label
        dest.mkdir(parents=True, exist_ok=True)
        entries = VOLUME.listdir(f"rob/v1/logs/{label}")
        bundle = next((e for e in entries if e.path.endswith("/records.json.gz")), None)
        if bundle:
            import gzip

            records = json.loads(gzip.decompress(b"".join(VOLUME.read_file(bundle.path))))
            for row in records:
                (dest / (row["unit"]["name"] + ".json")).write_text(json.dumps(row, allow_nan=False))
            entries = [e for e in entries if e.path.endswith("MANIFEST.json")]
        for e in entries:
            if e.path.endswith(".json"):
                (dest / Path(e.path).name).write_bytes(b"".join(VOLUME.read_file(e.path)))
