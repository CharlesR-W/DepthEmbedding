"""Run the Mono geometry comparison on the archived probes."""
import argparse
import json
from pathlib import Path
from time import monotonic

import modal

from mono.run_modal import ROOT, UNITS, cifar, image, results

APP = "depth-embedding-mono-cka"
CPU, MEMORY_GIB, TIMEOUT = 4, 6, 600
RATE = CPU * .0000131 + MEMORY_GIB * .00000222
COORD_RATE = .25 * .0000131 + .5 * .00000222
app = modal.App(APP)
image = (image.add_local_file(str(ROOT / "mono/cka.py"), "/root/depth/mono/cka.py")
         .add_local_dir("/data/tmp/DepthEmbedding-mono-cka/inputs", "/inputs"))


@app.function(image=image, cpu=CPU, memory=MEMORY_GIB * 1024, timeout=TIMEOUT, scaledown_window=5,
              max_containers=7, volumes={"/pre": results, "/cifar": cifar})
def worker(run, unit):
    import numpy as np

    from mono.cka import compare, known_answers
    from mono.geometry import build_site, joint
    from mono.inputs import load

    started = monotonic()
    known_answers()
    source = Path("/inputs") / unit
    summary = json.loads((source / "summary.json").read_text())
    inputs = load(unit.removesuffix("-500"), unit.endswith("-500"))
    chain = summary["chains"]["full+pix"]
    with np.load(source / "arrays.npz") as z:
        for attr, key in (("ids", "probe_ids"), ("labels", "true_labels")):
            np.testing.assert_array_equal(getattr(inputs, attr), z[key])
        np.testing.assert_array_equal(inputs.sites[:-1], chain["sites"])
        pairs = tuple(z["progress/pairs"])
        np.testing.assert_allclose(np.stack([1 - g[pairs].astype(float) for g in inputs.grams[:-1]]),
                                   z["progress/dissimilarities"], rtol=0, atol=1e-12)
        if "frames/full+pix" in z:
            frames = z["frames/full+pix"]
            rebuilt = False
        else:
            sites = [build_site(name, gram, nn, walk) for name, gram, nn, walk in
                     zip(inputs.sites[:-1], inputs.grams[:-1], z["progress/neighbours"], inputs.walks[:-1], strict=True)]
            fit = joint(sites, dims=(32,))
            np.testing.assert_allclose(fit.c, chain["c"], rtol=0, atol=1e-10)
            np.testing.assert_allclose(fit.t, chain["t"], rtol=0, atol=1e-9)
            np.testing.assert_allclose(fit.values[:fit.cutoffs[32]], chain["eigenvalues"][:fit.cutoffs[32]],
                                       rtol=0, atol=1e-9)
            assert fit.cutoffs[32] == chain["K"]["32"]
            frames = fit.frames[:, :, :fit.cutoffs[32]].astype(np.float32)
            del fit, sites
            rebuilt = True
        arrays, comparison = compare(inputs, z, chain, frames, summary["progress"]["seed"])
    if rebuilt:
        arrays["spectral_frames"] = frames
    archived_grams, _, take = inputs.layer_dot_sources
    if take is None:
        comparison["cka_source_vs_rsa_cosine_max_abs"] = max(
            float(np.max(np.abs(a - b))) for a, b in zip(archived_grams, inputs.grams[1:-1], strict=True))
    comparison["spectral_frames_rebuilt"] = rebuilt
    dest = Path("/pre/analysis/mono-cka") / run / unit
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "cka.npz", **arrays)
    (dest / "cka-summary.json").write_text(json.dumps(comparison, allow_nan=False) + "\n")
    results.commit()
    seconds = monotonic() - started
    return dict(unit=unit, seconds=seconds, estimated_usd=(seconds + 5) * RATE)


@app.function(image=image, cpu=.25, memory=512, timeout=TIMEOUT + 120, scaledown_window=5)
def coordinate(run, units):
    started = monotonic()
    rows = {}
    for name, row in zip(units, worker.starmap([(run, unit) for unit in units], return_exceptions=True), strict=True):
        rows[name] = dict(error=str(row)) if isinstance(row, Exception) else row
        print(rows[name], flush=True)
    seconds = monotonic() - started
    return dict(run=run, rows=rows, wall_seconds=seconds, estimated_coordinator_usd=(seconds + 5) * COORD_RATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("launch")
    launch.add_argument("run")
    launch.add_argument("units", nargs="*", choices=UNITS, metavar="UNIT")
    status = commands.add_parser("status")
    status.add_argument("call")
    args = parser.parse_args()
    if args.command == "launch":
        print(modal.Function.from_name(APP, "coordinate").spawn(args.run, args.units or UNITS).object_id)
    else:
        try:
            result = modal.FunctionCall.from_id(args.call).get(timeout=0)
        except TimeoutError:
            print("running")
        else:
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
