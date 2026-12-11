"""Read and validate the archived activation geometries and their probe pixels."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from sets_kmeans import CLASSES

OLD = Path("/cifar")
PRE = Path("/pre")
CASES = {
    "cifar": ("resnet20-relu-seed0", "c10"),
    "inval": ("r50-sup-tv1", "inval"),
    "c10up": ("r50-sup-tv1", "c10up"),
    "cifar-seed1": ("resnet20-relu-seed1", "c10"),
}
CIFAR_SITES = ("stem", *(f"b{i}" for i in range(1, 10)), "pool", "logits")
IMAGENET_SITES = ("stem", *(f"b{i}" for i in range(1, 17)), "pool", "logits")
STEP = 64000


@dataclass
class Inputs:
    sites: tuple
    grams: list
    neighbours: list
    walks: list
    ids: np.ndarray
    labels: np.ndarray
    original_labels: np.ndarray
    classes: list
    pinned: dict
    layer_dot_sources: tuple
    pixel_dot: np.ndarray
    provenance: dict


def sha256(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def pixel_dot_gram(images, std):
    # The channel means cancel on probe centring. Accumulate 224px inputs in
    # feature chunks to avoid materializing their full double-precision copy.
    n = len(images)
    flattened = images.reshape(n, 3, -1)
    gram = np.zeros((n, n))
    for pixels, scale in zip(flattened.transpose(1, 0, 2), std, strict=True):
        for lo in range(0, pixels.shape[1], 2048):
            part = pixels[:, lo:lo + 2048].astype(float) / (255 * scale)
            part -= part.mean(0)
            gram += part @ part.T
    return gram


def cosine(gram):
    norms = np.sqrt(np.maximum(gram.diagonal(), 1e-24))
    return np.clip(gram / norms[:, None] / norms[None, :], -1, 1)


def subset_gram(gram, norms, take):
    """Recover a centred dot Gram, restrict it, and centre on the smaller probe."""
    d = norms[take]
    value = np.asarray(gram[np.ix_(take, take)], dtype=float) * d[:, None] * d[None, :]
    mean = value.mean(0)
    return cosine(value - mean[:, None] - mean[None, :] + mean.mean())


def select_subset(labels, group):
    rng = np.random.default_rng(51229)
    unique = np.unique(labels)
    if group == "inval":
        unique = np.sort(rng.choice(unique, 10, replace=False))
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == c), 50, replace=False)
                                  for c in unique]))


def sprite(images, dest, labels, classes):
    tile, cols = 32, 50
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile))
    for i, image in enumerate(images):
        thumb = Image.fromarray(image.transpose(1, 2, 0)).resize((tile, tile), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (i % cols * tile, i // cols * tile))
    sheet.save(dest / "sprite.png", optimize=True)
    doc = dict(tile=tile, cols=cols, rows=rows, n=len(images), labels=labels.tolist(), classes=classes)
    (dest / "sprite.json").write_text(json.dumps(doc) + "\n")


def load(case, subset, dest=None):
    net, probe = CASES[case]
    walks, pinned = [None], {}
    provenance = dict(network=net, probe=probe, seed=1 if case == "cifar-seed1" else 0)
    if probe == "c10":
        short = "r20s1" if case.endswith("seed1") else "r20s0"
        legacy = PRE / "embed" / f"c10-s{short[-1]}" / "c10"
        with np.load(OLD / "analysis/r20s0b/probe.npz") as z:
            ids, labels, images = z["idx"], z["labels"], z["images"].transpose(0, 3, 1, 2)
        with np.load(legacy / "meta.npz") as z:
            norms = z["norms"]
            np.testing.assert_array_equal(z["labels"], labels)
        # Legacy XP records no ids in each network's meta.npz. Verify them in
        # the common input archive used by both legacy replays.
        with np.load(PRE / "probes.npz") as z:
            np.testing.assert_array_equal(z["c10_idx"], ids)
            np.testing.assert_array_equal(z["c10_y"], labels)
            np.testing.assert_array_equal(z["c10_x"], images)
        archived = OLD / "analysis/ends/ends-20261210"
        with np.load(archived / "viewer" / f"{short}.npz") as z:
            pinned = dict(z)
        np.testing.assert_array_equal(pinned["probe_idx"], ids)
        np.testing.assert_array_equal(pinned["labels"], labels)
        sites = CIFAR_SITES
        np.testing.assert_array_equal(pinned["sites"], sites)
        gram_source = legacy / "gram.npy"
        grams = list(np.load(gram_source, mmap_mode="r"))
        neighbours = list(np.load(legacy / "knn.npy"))
        dot_grams = grams
        if short == "r20s0":
            work = OLD / "work/r20s0b"
            grams = [np.load(work / f"gram_{STEP}_{j}.npy", mmap_mode="r") for j in range(len(sites))]
            walks.extend(np.load(work / f"operators_{STEP}_{j}.npy", mmap_mode="r")[0]
                         for j in range(len(sites)))
            gram_source = work / f"gram_{STEP}_<site>.npy"
            walk_source = work / f"operators_{STEP}_<site>.npy"
        else:
            walk_source = archived / "inputs" / f"{short}.npz"
            with np.load(walk_source) as z:
                np.testing.assert_array_equal(z["probe_idx"], ids)
                np.testing.assert_array_equal(z["labels"], labels)
                np.testing.assert_array_equal(z["sites"], sites)
                neighbours = list(z["neighbours"])
        names = CLASSES
        std = (0.2470, 0.2435, 0.2616)
        provenance.update(step=STEP, gram_source=str(gram_source), walk_source=str(walk_source),
                          legacy_norm_source=str(legacy / "meta.npz"), sprite="talk sprite")
    else:
        base = PRE / "embed" / net / probe
        with np.load(base / "meta.npz") as meta, np.load(PRE / "pre/probes" / f"{probe}.npz") as z:
            ids, labels, images = z["ids"], z["y"], z["x"]
            np.testing.assert_array_equal(meta["ids"], ids)
            np.testing.assert_array_equal(meta["labels"], labels)
            sites = tuple(meta["sites"]) + tuple(meta["head_sites"])
            assert sites == IMAGENET_SITES, sites
            norms = np.concatenate([meta["norms"], meta["head_norms"]])
            probe_hash = str(meta["probe_sha256"])
            assert sha256(images) == probe_hash
            provenance.update(probe_sha256=probe_hash, weights_sha256=str(meta["weights_sha256"]),
                              tap_sha256=str(meta["tap_sha256"]))
        grams = [*np.load(base / "gram.npy", mmap_mode="r"), *np.load(base / "gram_head.npy", mmap_mode="r")]
        dot_grams = grams
        neighbours = [*np.load(base / "knn.npy"), *np.load(base / "knn_head.npy")]
        if not subset:
            with np.load(base / "op_knn15_free.npz") as z:
                pinned = dict(z)
            np.testing.assert_array_equal(pinned["sites"], sites[:-1])
        if probe == "inval":
            manifest = json.loads((PRE / "pre/probes/probes.json").read_text())["inval"]
            names = dict(zip(manifest["synsets"], manifest["names"], strict=True))
            provenance["class_synsets"] = dict(zip(manifest["synsets"], manifest["wnids"], strict=True))
        else:
            with np.load(OLD / "analysis/r20s0b/probe.npz") as z:
                np.testing.assert_array_equal(z["idx"], ids)
                np.testing.assert_array_equal(z["labels"], labels)
            names = CLASSES
        std = (.229, .224, .225)
        provenance.update(gram_source=str(base), walk_source="float64 neighbour lists in knn*.npy",
                          sprite="ImageNet probe" if probe == "inval" else "talk sprite, original CIFAR pixels")

    take = None
    if subset:
        take = select_subset(labels, "inval" if probe == "inval" else "cifar")
        ids, labels, images = ids[take], labels[take], images[take]
        grams = [subset_gram(gram, nrm, take) for gram, nrm in zip(grams, norms, strict=True)]
        neighbours, walks, pinned = [None] * len(sites), [None], {}
        provenance["subset"] = dict(seed=51229, parent_positions=take.tolist())
    elif probe == "inval" and dest is not None:
        unique, compact = np.unique(labels, return_inverse=True)
        sprite(images, dest, compact, [names[c] for c in unique])
    unique, compact = np.unique(labels, return_inverse=True)
    provenance["probe_ids_sha256"] = sha256(ids)
    provenance["source_classes"] = unique.tolist()
    assert len(ids) == (500 if subset else 2000)
    assert len(np.unique(ids)) == len(ids)
    assert len(grams) == len(neighbours) == len(sites)
    walks.extend([None] * (len(sites) + 1 - len(walks)))
    pixel_dot = pixel_dot_gram(images, std)
    return Inputs(("pixels", *sites, "labels"), [cosine(pixel_dot), *grams, None],
                  [None, *neighbours, None], [*walks, None], ids, compact, labels,
                  [names[c] for c in unique], pinned, layer_dot_sources=(dot_grams, norms, take),
                  pixel_dot=pixel_dot, provenance=provenance)
