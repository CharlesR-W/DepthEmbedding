"""Merge the six measured parts and score the three pairs of independent seeds."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from compute import BROKEN_DRAWS, SWEEP
from constants import BAND_RTOL, KS, NETS, NEIGHBOURS, RANK_RTOL, STEP
from metrics import Fit, compare
from viewer import archive_code_errors, digest
from spacetime import temporal_eigs


def read_fit(part, name, meta):
    return Fit(tuple(meta["sites"]), part[f"{name}/eigenvalues"], part[f"{name}/frames"],
               part[f"{name}/residuals"], part[f"{name}/scales"], meta["tstar"], meta["t"],
               tuple(meta["selected_sites"]), meta["joint"])


def aggregate_controls(measures, part, short, derived):
    for tag in ("broken", "pix-broken"):
        draws = [measures[f"{tag}-{i}"] for i in range(1, BROKEN_DRAWS+1)]
        measures[tag] = aggregate = {}
        for site in draws[0]:
            aggregate[site] = {}
            for k in sorted(set.intersection(*(set(draw[site]) for draw in draws)), key=int):
                rows = [draw[site][k] for draw in draws]
                row = {}
                for metric in ("neighbour_agreement", "class_purity", "subspace_overlap", "rotation_residual"):
                    if metric in rows[0]:
                        values = [draw[metric] for draw in rows]
                        row[metric] = float(np.mean(values))
                        row[f"{metric}_draw_min"] = min(values)
                        row[f"{metric}_draw_max"] = max(values)
                row["draws"] = BROKEN_DRAWS
                aggregate[site][k] = row
                if site != "joint":
                    key = f"agreement.{site}.{k}"
                    counts = np.stack([part[f"{tag}-{i}/{key}"] for i in range(1, BROKEN_DRAWS+1)])
                    derived[f"{short}/{tag}/{key}"] = counts
    measures["ends@sweep-max"] = maximum = {}
    for site in ("stem", "logits"):
        maximum[site] = {}
        for k in KS:
            options = {factor: measures[f"ends@{factor:g}x"][site][str(k)]["neighbour_agreement"]
                       for factor in SWEEP}
            f = max(options, key=options.get)
            maximum[site][str(k)] = dict(neighbour_agreement=options[f], multiplier=f)



def record_products(part, chains):
    h = part["own/eigenvalues"][0]
    for name, meta in chains.items():
        if not name.startswith("identical-"):
            continue
        length = len(meta["selected_sites"])
        depth = temporal_eigs(length, meta["t"])
        products = h[:, None] + depth[None, :]
        selected = np.unravel_index(np.argsort(products, axis=None)[:len(h)], products.shape)
        expected = products[selected]
        actual = part[f"{name}/eigenvalues"][0]
        np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)
        meta["checks"].update(product_eigenvalues=expected.tolist(),
                              product_image_modes=(selected[0] + 1).tolist(),
                              product_depth_modes=selected[1].tolist(),
                              first_depth_varying_energy=float(h[0] + depth[1]))
        if name.endswith("@strong"):
            assert h[0] + depth[1] > h[-1]


def stats(values):
    return dict(mean=float(np.mean(values)), min=min(values), max=max(values), n=len(values))


def grouped_summary(by_network):
    aggregates = {}
    chains = ("ends", "ends@tfull", "ends@gap", "interior-replaced", "own", "broken", "another-seed",
              "full+pix", "pix-ends", "pix-interior-replaced", "pix-own", "pix-broken", "pix-another-seed",
              "ends@sweep-max")
    for name in chains:
        groups = [m[name] for m in by_network.values() if name in m]
        aggregates[name] = {}
        for site in groups[0]:
            aggregates[name][site] = {}
            for k in KS:
                if str(k) not in groups[0][site]:
                    continue
                rows = [g[site][str(k)] for g in groups]
                aggregates[name][site][str(k)] = {
                    metric: stats([r[metric] for r in rows])
                    for metric in ("neighbour_agreement", "class_purity", "rotation_residual", "subspace_overlap")
                    if metric in rows[0]
                }
    return aggregates


def merge(parts, output, viewer, timing):
    output.mkdir(parents=True, exist_ok=True)
    provenance = json.loads((viewer / "provenance.json").read_text())
    units, measures, chains, derived, hashes = {}, {}, {}, {}, {}
    for short in NETS:
        unit = json.loads((parts / f"{short}.json").read_text())
        units[short] = {key: unit[key] for key in ("network", "seed", "timing", "provenance")}
        measures[short], chains[short] = unit["measures"], unit["chains"]
        path = parts / f"{short}.npz"
        with np.load(path) as part, np.load(viewer / path.name) as pinned:
            code_error = archive_code_errors(part["full/frames"], pinned["archive"])
            assert np.max(code_error) <= 1, (short, code_error)
            chains[short]["reproduction"]["max_16bit_code_error"] = dict(
                zip(chains[short]["full"]["sites"], code_error.tolist(), strict=True))
            aggregate_controls(measures[short], part, short, derived)
            record_products(part, chains[short])
        shutil.copyfile(path, output / path.name)
        hashes[path.name] = digest(path)

    for depth in (20, 32, 56):
        seed0, seed1 = (f"r{depth}s{s}" for s in (0, 1))
        with np.load(parts / f"{seed0}.npz") as a, np.load(parts / f"{seed1}.npz") as b:
            np.testing.assert_array_equal(a["probe_idx"], b["probe_idx"])
            np.testing.assert_array_equal(a["labels"], b["labels"])
            for chain, tag in (("full", "another-seed"), ("full+pix", "pix-another-seed")):
                ref = read_fit(a, chain, chains[seed0][chain])
                fit = read_fit(b, chain, chains[seed1][chain])
                measure, arrays, bands = compare(fit, ref, a["labels"])
                measures[seed0][tag] = measure
                chains[seed0][tag] = dict(reference=seed0, candidate=seed1, chain=chain, band_K=bands)
                derived.update({f"{seed0}/{tag}/{key}": arr for key, arr in arrays.items()})
    comparisons = output / "comparisons.npz"
    np.savez_compressed(comparisons, **derived)
    hashes[comparisons.name] = digest(comparisons)
    summary = dict(schema_version=1, step=STEP, n_probe=2000, neighbours=NEIGHBOURS, K=KS,
                   rank_rtol=RANK_RTOL, band_rtol=BAND_RTOL, units=units, chain_metadata=chains,
                   networks=measures, aggregates=grouped_summary(measures), timing=timing,
                   viewer_provenance=provenance, sha256=hashes)
    temporary = output / "summary.json.new"
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    temporary.replace(output / "summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--viewer", type=Path, required=True)
    parser.add_argument("--timing", type=Path, required=True)
    args = parser.parse_args()
    merge(args.parts, args.output, args.viewer, json.loads(args.timing.read_text()))
