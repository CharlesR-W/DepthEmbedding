"""Compute all six measures for one probe/network pair."""
import gzip
import json
from time import monotonic
from zlib import crc32

import numpy as np

import sets_kmeans as talk
from sets_chi2 import parts

from mono.geometry import DIMS, build_site, build_sites, joint, progress, reproduction, reversal
from mono.inputs import load
from mono.partitions import (
    BATCHES, FULL_CHAINS, KS, REFERENCES, SINGLES, STARTS, Partition, batches, compare,
    distribution, image_rows, layer_partitions, matched, moved, positive_control, scores, typical,
)


def write_json(path, output):
    path.write_text(json.dumps(output, allow_nan=False, separators=(",", ":")) + "\n")


def chain_selection(sites):
    pix, *native, labels = sites
    stem, *middle, logits = native
    return {
        "full": native,
        "stem-logits": [stem, logits],
        "full+pix": [pix, *native],
        "pix-logits": [pix, logits],
        "full/labels": [stem, *middle, labels],
        "full+pix/labels": [pix, stem, *middle, labels],
        "stem-labels": [stem, labels],
        "pix-labels": [pix, labels],
        "pixels": [pix],
        "stem": [stem],
        "logits": [logits],
        "labels": [labels],
    }


def run_partitions(chains, labels, dims, arrays, group, detail=False):
    refs = {**REFERENCES, **{name: FULL_CHAINS for name in (*SINGLES, "classes")}}
    results, per_image = {}, {}
    cache = {}
    for dim in dims:
        rows = {name: image_rows(chain.weighted(dim)) for name, chain in chains.items()}
        for source, name in (("full", "full@ends"), ("full+pix", "full+pix@ends")):
            rows[name] = image_rows(chains[source].weighted(dim)[[0, -1]])
        measurements = {}
        for k in KS:
            ks = str(k)
            fits = {}
            for name, x in rows.items():
                key = (name, x.shape[-1], k)
                if key not in cache:
                    cache[key] = batches(x, k, salt=crc32(name.encode()) % 100_000,
                                         exact_labels=labels if name == "labels" else None)
                fits[name] = cache[key]
            if k == len(np.unique(labels)):
                fits["classes"] = Partition(np.tile(labels, (BATCHES, 1)), [0.] * BATCHES, distribution([1.]))
            comparisons, truth, images = {}, {}, {}
            floor = dim == 32 and group == "partition"
            for name, fit in fits.items():
                npz = f"{group}/{dim}/{k}/{name}"
                arrays[npz] = fit.assignments
                truth[name] = dict(**scores(fit.first, labels), restart=fit.restart, inertia=fit.inertia)
                comparisons[name] = {ref: compare(fit, fits[ref], floor=floor) for ref in refs.get(name, ())}
                if not detail or dim != 32:
                    continue
                options = refs.get(name, (name,))
                match_to = {}
                for ref in options:
                    y = matched(fit.first, fits[ref].first)
                    arrays[f"matched/{k}/{name}/against/{ref}"] = y
                    row = dict(labels=y.tolist(), **moved(y, fits[ref].first))
                    row["class_counts"] = [
                        np.bincount(labels[y == i], minlength=len(np.unique(labels))).tolist() for i in range(k)
                    ]
                    if name != "classes":
                        row["typical_images"] = typical(rows[name], y)
                    match_to[ref] = row
                images[name] = dict(reference=options[0], matched_to=match_to)
            measurements[ks] = dict(comparisons=comparisons, against_true_classes=truth)
            if images:
                per_image[ks] = images
        results[str(dim)] = measurements
        print(group, "K", dim, "complete", flush=True)
    return results, per_image


def label_sensitivity(selection, baseline, labels, arrays):
    references = {"stem-labels": "full/labels", "pix-labels": "full+pix/labels"}
    selected = {name: selection[name] for name in (*FULL_CHAINS[2:], "stem-labels", "pix-labels")}
    fits, metadata = {}, {}
    for name, sites in selected.items():
        units = [site.unit for site in sites]
        units[-1] = units[0]
        candidate = joint(sites, dims=(32,), units=units)
        metadata[name] = candidate.metadata()
        fits[name] = image_rows(candidate.weighted(32))
    output = {}
    for k in KS:
        partitions = {name: batches(x, k, salt=crc32(name.encode()) % 100_000) for name, x in fits.items()}
        rows = {}
        for name, candidate in partitions.items():
            orig = arrays[f"partition/32/{k}/{name}"]
            ref_name = references.get(name)
            original = Partition(orig, [], baseline["32"][str(k)]["against_true_classes"][name]["restart"])
            arrays[f"label-unit/32/{k}/{name}"] = candidate.assignments
            rows[name] = dict(against_default_unit=compare(candidate, original),
                              against_true_classes=scores(candidate.first, labels))
            if ref_name:
                rows[name]["against_changed_reference"] = compare(candidate, partitions[ref_name])
                # Also keep the original logits-chain comparison for this sensitivity.
                logits_ref = ref_name.replace("/labels", "")
                base_ref = arrays[f"partition/32/{k}/{logits_ref}"]
                rows[name]["against_logits_reference"] = scores(candidate.first, base_ref[0])
        output[str(k)] = rows
    return dict(chains=metadata, by_k=output)


def planted_control(stem, logits, sites, arrays, class_count):
    # Plant a balanced partition independent of the image labels.
    mixtures = np.linspace(0, 1, 6)
    rows = [build_site(f"mix-{a:.1f}", (1 - a) * stem + a * logits) for a in mixtures]
    # Keep the real endpoint kernels at a=0 and a=1, including archived neighbours.
    rows[0], rows[-1] = sites[1], sites[-2]
    n = len(stem)
    planted = np.random.default_rng(38736).permutation(np.arange(n) % class_count)
    altered = rows.copy()
    altered[2] = build_site("planted", None, labels=planted)
    names = ("interpolated", "planted")
    chains = {name: joint(sequence, dims=(32,)) for name, sequence in zip(names, (rows, altered), strict=True)}
    chains["ends"] = joint([rows[0], rows[-1]], dims=(32,))
    rowsets = {name: image_rows(chain.weighted(32)) for name, chain in chains.items()}
    for name in names:
        rowsets[f"{name}@ends"] = image_rows(chains[name].weighted(32)[[0, -1]])
    output = {}
    for k in KS:
        fitted = {name: batches(x, k, salt=crc32(name.encode()) % 100_000) for name, x in rowsets.items()}
        per_layer = {name: layer_partitions(chains[name], k, 32) for name in names}
        output[str(k)] = dict(
            interpolated=dict(ends_vs_full=compare(fitted["ends"], fitted["interpolated"]),
                              cropped_vs_full=compare(fitted["interpolated@ends"], fitted["interpolated"]),
                              ends_vs_cropped=compare(fitted["ends"], fitted["interpolated@ends"])),
            planted=dict(ends_vs_full=compare(fitted["ends"], fitted["planted"]),
                         cropped_vs_full=compare(fitted["planted@ends"], fitted["planted"]),
                         ends_vs_cropped=compare(fitted["ends"], fitted["planted@ends"]),
                         against_interpolated=compare(fitted["planted"], fitted["interpolated"]),
                         whole_chain_against_plant=scores(fitted["planted"].first, planted),
                         per_site_against_plant=[scores(y, planted) for y in per_layer["planted"][0]]),
            layers={name: per_layer[name][1] for name in names},
        )
        for name, f in fitted.items():
            arrays[f"synthetic/{k}/{name}"] = f.assignments
        for name, (y, _) in per_layer.items():
            arrays[f"synthetic/layers/{k}/{name}"] = y.astype(np.uint8)
    arrays["synthetic/plant"] = planted.astype(np.uint8)
    return dict(chains={name: f.metadata() for name, f in chains.items()}, by_k=output,
                planted_site_index=2, planted_classes=class_count, seed=38736)


def talk_readouts(chains, inputs, arrays, dest, detail):
    layerwise, switching = {}, {}
    for index, name in enumerate(FULL_CHAINS):
        chain = chains[name]
        layerwise[name], switching[name] = {}, {}
        l, n, _ = chain.frames.shape
        use = chain.cutoffs[32]
        phi, squared_weights = talk.weighted_coordinates(chain.frames[:, :, :use], chain.values[:use], chain.t)
        cls = np.tile(inputs.labels, l)
        fitted = talk.run_kmeans(phi, cls, range(2, max(KS) + 1), wanted=KS)
        stem = f"chain-{index}"
        if detail:
            coordinates = chain.frames[:, :, :3] * np.sqrt(l * n)
            coded = np.round((np.clip(coordinates, -4, 4) / 4 + 1) * 127.5).astype(np.uint8)
            file = f"{stem}-coords.bin.gz"
            (dest / file).write_bytes(gzip.compress(coded.tobytes(), compresslevel=6, mtime=0))
            arrays[f"frames/{name}"] = chain.frames[:, :, :use].astype(np.float32)
            coords = dict(file=file, dtype="uint8", shape=list(coded.shape), clip=4,
                          clipped_share=float(np.mean(np.abs(coordinates) > 4)))
        else:
            coords = None
        for k in KS:
            labels, layerwise[name][str(k)] = layer_partitions(chain, k, 32)
            arrays[f"layer/{k}/{name}"] = labels.astype(np.uint8)
            labels, retained = fitted[k]
            _, class_chi2, _ = parts(phi, labels, cls)
            info = dict(retained=retained, frac_bound=retained / squared_weights[:k - 1].sum(), class_chi2=class_chi2,
                        class_frac=class_chi2 / (len(inputs.classes) - 1))
            doc, weights = talk.build(phi, labels, l, n, k, inputs.labels, chain.sites, {}, info, inputs.classes)
            y = np.argmax(weights, axis=0)
            arrays[f"switch/{k}/{name}"] = y.astype(np.uint8)
            switching[name][str(k)] = dict(
                sites=chain.sites, share_switching=np.mean(y[:-1] != y[1:], axis=1).tolist(),
                image_varying_modes=use, depth_only_modes=phi.shape[-1] - use, **info)
            if detail:
                metadata, weights_name = f"{stem}-k{k}-sets.json", f"{stem}-k{k}-weights.bin.gz"
                doc["coordinates"] = coords
                doc["weights"] = dict(file=weights_name, dtype="uint8", scale=255, shape=list(weights.shape))
                doc["k_means"]["what"] = (
                    "Six k-means++ starts, selected by retained chi-square. Fit on all (site, image) pairs "
                    "using heat-weighted image-varying and depth-only modes."
                )
                write_json(dest / metadata, doc)
                (dest / weights_name).write_bytes(gzip.compress(weights.tobytes(), compresslevel=6, mtime=0))
                switching[name][str(k)]["talk_file"] = metadata
    return layerwise, switching


def run(case, subset, dest):
    started = monotonic()
    dest.mkdir(parents=True, exist_ok=True)
    inputs = load(case, subset, dest)
    sites = build_sites(inputs)
    print(case, "loaded geometries", round(monotonic() - started, 1), flush=True)
    gates = {}
    if not subset:
        gates["reproduction"] = reproduction(sites, inputs)
        gates["exact_reversal"] = reversal(inputs.grams[1], inputs.grams[-2])
        print(case, "reproduction and reversal passed", round(monotonic() - started, 1), flush=True)
        gates["exact_identical_walk"] = positive_control(sites[1], len(sites) - 2)
        print(case, "all gates passed", round(monotonic() - started, 1), flush=True)
    selection = chain_selection(sites)
    chains = {name: joint(sequence) for name, sequence in selection.items()}
    metadata = {name: chain.metadata() for name, chain in chains.items()}
    for name, ref in (("full@ends", "full"), ("full+pix@ends", "full+pix")):
        metadata[name] = {**metadata[ref], "embedding": ref,
                          "cluster_sites": [metadata[ref]["sites"][i] for i in (0, -1)]}
    metadata["classes"] = dict(sites=[], tstar=None, t=None, K={}, c=[])
    arrays = dict(probe_ids=inputs.ids, true_labels=inputs.labels.astype(np.uint8),
                  source_labels=inputs.original_labels, class_names=inputs.classes)
    detail = not subset and case != "cifar-seed1"
    depth_curve = progress(inputs, sites, arrays)
    layers, switching = talk_readouts(chains, inputs, arrays, dest, detail)
    outcomes, per_image = run_partitions(chains, inputs.labels, DIMS, arrays, "partition", detail)
    summary = dict(schema_version=1, case=case, n=len(inputs.ids), classes=inputs.classes, k=list(KS),
                   k_default=len(inputs.classes), K=list(DIMS), kmeans_batches=BATCHES, kmeans_starts=STARTS,
                   provenance=inputs.provenance, chains=metadata, partitions=outcomes,
                   progress=depth_curve, layer_partitions=layers, switching=switching, controls=gates,
                   sensitivity=dict(label_unit=label_sensitivity(selection, outcomes, inputs.labels, arrays)))
    summary["provenance"]["probe_sites"] = {s.name: {k: v for k, v in s.graph_data.items() if k not in ("v", "rk")}
                                          for s in sites}
    if not subset:
        summary["sensitivity"]["planted_partition"] = planted_control(
            inputs.grams[1], inputs.grams[-2], sites, arrays, len(inputs.classes))
    if detail:
        write_json(dest / "partitions.json", dict(n=len(inputs.ids), labels=inputs.labels.tolist(),
                                                 classes=inputs.classes, by_k=per_image))
    write_json(dest / "summary.json", summary)
    np.savez_compressed(dest / "arrays.npz", **arrays)
    return dict(seconds=monotonic() - started, size_bytes=sum(p.stat().st_size for p in dest.iterdir()))
