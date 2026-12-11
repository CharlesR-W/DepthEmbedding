"""Replay the archived full-precision ResNet rule-0 neighbourhood extraction."""
import argparse
import json
from pathlib import Path
import time

import modal

from constants import MOUNT, NEIGHBOURS, NETS, PIXEL_SOURCE, REFERENCE, REMOTE, REPO, STEP, VOLUME

APP = "depth-embedding-ends-extract"
app = modal.App(APP)
volume = modal.Volume.from_name(VOLUME)
zoo = modal.Volume.from_name("crw-modelzoo-train").read_only()
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "numpy", "scipy", "dtw-python")
         .env({"PYTHONPATH": "/root/modelzoo:/root/ends", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
         .add_local_dir(str(Path.home() / "code/ModelZoo/src"), "/root/modelzoo"))
for path in ("ends/constants.py", "coherent.py", "seba.py", "upstream/spectral_align/nets.py"):
    image = image.add_local_file(str(REPO / path), f"/root/ends/{Path(path).name}")

CORES, MEM_GIB, TIMEOUT = 2, 12, 240
RATE = .000608 + CORES * .0000131 + MEM_GIB * .00000222
COORD_RATE = .0000131 / 8 + .00000222 / 2


@app.function(image=image, gpu="A100-40GB", cpu=CORES, memory=MEM_GIB * 1024,
              timeout=TIMEOUT, scaledown_window=5, max_containers=5, retries=0,
              volumes={"/out": volume, "/zoo": zoo})
def extract(run, short):
    import numpy as np
    import torch
    from coherent import centred_cosine_gram
    from nets import activations, build_model, site_names
    from zoo.data import build_data
    from zoo.io import load_checkpoint

    start = time.monotonic()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    volume.reload()
    with np.load(MOUNT / "analysis/r20s0b/probe.npz") as probe:
        idx, labels, images = probe["idx"], probe["labels"], probe["images"]
    net = NETS[short]
    ckpt = load_checkpoint(MOUNT / "runs" / net / "checkpoints" / f"step_{STEP}.pt")
    model = build_model(ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    model.eval().cuda()
    data = build_data(ckpt["config"], Path("/zoo/data"), "cpu")
    np.testing.assert_array_equal(data.test_y[idx].numpy(), labels)
    np.testing.assert_array_equal(data.test_x[idx].permute(0, 2, 3, 1).numpy(), images)
    sites = site_names(int(short[1:-2]))
    stored = [[] for _ in sites]
    with torch.inference_mode():
        for at in range(0, len(idx), 128):
            batch = data.normalize(data.test_x[idx[at:at + 128]]).cuda()
            for parts, act in zip(stored, activations(model, batch), strict=True):
                parts.append(act.cpu())

    def neighbours(x):
        distances = 1 - centred_cosine_gram(x.cuda())
        distances.diagonal().fill_(float("inf"))
        return distances.topk(NEIGHBOURS, largest=False, dim=1).indices.cpu().numpy().astype("uint16")

    arrays = dict(probe_idx=idx, labels=labels, sites=sites,
                  neighbours=np.stack([neighbours(torch.cat(parts)) for parts in stored]))
    if short == PIXEL_SOURCE:
        arrays["pixel_neighbours"] = neighbours(data.normalize(data.test_x[idx]))
    dest = REMOTE / run / "inputs"
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / f"{short}.npz", **arrays)
    row = dict(network=short, seconds=time.monotonic() - start, torch=str(torch.__version__))
    row["estimated_usd"] = row["seconds"] * RATE
    (dest / f"{short}.json").write_text(json.dumps(row) + "\n")
    volume.commit()
    return row


@app.function(image=image, cpu=.25, memory=512, timeout=450, scaledown_window=5)
def coordinate(run, shorts):
    start = time.monotonic()
    rows = []
    if shorts:
        for short, row in zip(shorts, extract.starmap([(run, s) for s in shorts],
                                                       return_exceptions=True), strict=True):
            if isinstance(row, Exception):
                row = dict(network=short, error=str(row))
            print(row, flush=True)
            rows.append(row)
    return dict(rows=rows, seconds=time.monotonic() - start,
                estimated_coordinator_usd=(time.monotonic() - start) * COORD_RATE)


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
        valid = set(NETS) - {REFERENCE}
        shorts = args.networks or [s for s in NETS if s in valid]
        if len(set(shorts)) != len(shorts) or not set(shorts) <= valid:
            parser.error(f"expected distinct checkpoint replays from {', '.join(sorted(valid))}")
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
