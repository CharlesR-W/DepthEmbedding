"""CIFAR checkpoints and cosine Gram matrices for the robustness comparison.

The first 2,000 rows are the fitting probe. An augmented matrix also has 400
common evaluation images. Every site's centre is computed on the fitting rows.
Use fit_cosines before fitting on a subset, to change the activation centre.
"""

from pathlib import Path
import os
import tempfile

import numpy as np

NETWORKS = ("c10-s0", "c10-s1", "r56s0", "v16s0", "init-s0", "rand-s0", "c100-s0", "svhn-s0")
N_PROBE = 2000
N_EVAL = 400


def probe_groups(labels, development):
    """Partition four disjoint, stratified groups before looking at outcomes."""
    labels, development = np.asarray(labels), np.asarray(development)
    if len(np.unique(development)) != N_PROBE or not np.all(
        np.bincount(labels[development], minlength=10) == 200
    ):
        raise ValueError("Expected 200 different development images per CIFAR-10 class")
    rng = np.random.default_rng(20261210)
    groups = [[], [], []]
    for cls in range(10):
        remaining = np.setdiff1d(np.flatnonzero(labels == cls), development)
        chosen = rng.choice(remaining, size=280, replace=False)
        for group, chunk in zip(groups, np.split(chosen, [200, 240])):
            group.extend(chunk)
    fresh, dev_eval, fresh_eval = [np.sort(g) for g in groups]
    return {"dev": (development, dev_eval), "fresh": (fresh, fresh_eval)}


def _probe(probe, augment):
    with np.load("/results/probes.npz") as p:
        dev = p["c10_idx"]
        labels = np.load("/results/data/c10/test_y.npy")
        np.testing.assert_array_equal(labels[dev], p["c10_y"])
    ids, held = probe_groups(labels, dev)[probe]
    if augment:
        ids = np.concatenate((ids, held))
    return ids, labels[ids]


def _x1_dev(net, ids, labels):
    from xp.common import site_names

    root = Path("/results/embed") / net / "c10"
    if not (root / "DONE").exists():
        raise FileNotFoundError(f"Incomplete X1 source {root}")
    with np.load(root / "meta.npz") as meta:
        np.testing.assert_array_equal(meta["labels"], labels)
        norms = meta["norms"]
    grams = np.load(root / "gram.npy", mmap_mode="r")
    if grams.shape != (len(site_names(net)), len(ids), len(ids)) or norms.shape != grams.shape[:2]:
        raise ValueError(f"Inconsistent X1 Gram and metadata shapes at {root}")
    return dict(grams=grams, norms=norms, ids=ids, labels=labels, sites=site_names(net), source=str(root))


def _network(net):
    from xp import common

    if net in common.NETS:
        model, mean, std = common.load_net(net)
        spec = common.NETS[net]
        source = (
            f"/out/runs/{spec['zoo']}/checkpoints/step_{spec['step']}.pt"
            if "zoo" in spec
            else f"/results/nets/{net}/final.pt"
        )
        return model, lambda x: common.activations(model, x)[1:], common.site_names(net), mean, std, source
    from zoo.io import load_checkpoint
    from upstream.spectral_align import nets as resnet
    from upstream.cifar_more import nets as vgg

    name = {"r56s0": "resnet56-relu-seed0", "v16s0": "vgg16-relu-seed0"}[net]
    source = f"/out/runs/{name}/checkpoints/step_64000.pt"
    ck = load_checkpoint(Path(source))
    model = resnet.build_model(ck["config"])
    model.load_state_dict(ck["model_state"])
    model.eval().cuda()
    taps, sites = (
        (resnet.activations, resnet.site_names(56)) if net == "r56s0" else (vgg.vgg_sites, vgg.VGG_SITES)
    )
    return model, lambda x: taps(model, x), sites, common.C10_MEAN, common.C10_STD, source


def _extract(net, ids, path):
    import torch
    from xp.common import normalize

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, taps, sites, mean, std, source = _network(net)
    pixels = np.load("/results/data/c10/test_x.npy", mmap_mode="r")[ids]
    grams = np.lib.format.open_memmap(path, mode="w+", dtype="f4", shape=(len(sites), len(ids), len(ids)))
    norms = []
    with torch.inference_mode():
        # The largest VGG tap alone is 600 MiB. Keep taps on CPU and build each
        # Gram in feature chunks so double precision also fits a small GPU.
        store = []
        for pos in range(0, len(ids), 128):
            batch = torch.from_numpy(pixels[pos : pos + 128]).cuda().float() / 255
            acts = taps(normalize(batch, mean, std))
            if not store:
                store = [torch.empty((len(ids), a[0].numel()), dtype=torch.float32) for a in acts]
            for dst, a in zip(store, acts, strict=True):
                dst[pos : pos + len(batch)] = a.flatten(1).cpu()
        del acts, model
        for l, raw in enumerate(store):
            g = torch.zeros((len(ids), len(ids)), device="cuda", dtype=torch.float64)
            for start in range(0, raw.shape[1], 4096):
                a = raw[:, start : start + 4096].cuda().double()
                a -= a[:N_PROBE].mean(0)
                g.addmm_(a, a.T)
            nrm = g.diag().clamp_min(0).sqrt()
            nr = nrm.clamp_min(1e-12)
            grams[l] = (g / nr[:, None] / nr[None, :]).clamp(-1, 1).float().cpu().numpy()
            norms.append(nrm.cpu().numpy())
            store[l] = None
    grams.flush()
    return grams, np.stack(norms), sites, source


def load_inputs(net, probe="dev", cache_dir="/results/rob/inputs", *, augment=False):
    """Read cached inputs; a miss outside X1 development requires CUDA and the checkpoints."""
    if net not in NETWORKS or probe not in ("dev", "fresh"):
        raise ValueError((net, probe))
    ids, labels = _probe(probe, augment)
    cached_x1 = probe == "dev" and net not in ("r56s0", "v16s0")
    if cached_x1 and not augment:
        return _x1_dev(net, ids, labels)
    d = Path(cache_dir) / net / probe
    d.mkdir(parents=True, exist_ok=True)
    # All extracted inputs are augmented, so today's dev fit is reusable for
    # split-half evaluation. Publish complete, self-contained files atomically.
    fn = d / "grams-v1.npy"
    meta = d / "meta-v1.npz"
    all_ids, all_labels = _probe(probe, True)
    if not meta.exists() or not fn.exists():
        with tempfile.TemporaryDirectory(dir=d) as temp:
            temp = Path(temp)
            grams, norms, sites, source = _extract(net, all_ids, temp / fn.name)
            max_dev_error = None
            if cached_x1:
                old = _x1_dev(net, all_ids[:N_PROBE], all_labels[:N_PROBE])
                max_dev_error = max(
                    float(np.abs(g[:N_PROBE, :N_PROBE] - c).max()) for g, c in zip(grams, old["grams"])
                )
                if max_dev_error > 1e-4:
                    raise ValueError(f"{net}: replay differs from cached Gram by {max_dev_error}")
                np.testing.assert_allclose(norms[:, :N_PROBE], old["norms"], rtol=1e-4, atol=1e-6)
            np.savez(
                temp / meta.name,
                ids=all_ids,
                labels=all_labels,
                norms=norms,
                sites=np.array(sites),
                source=source,
                max_dev_error=np.nan if max_dev_error is None else max_dev_error,
            )
            os.replace(temp / fn.name, fn)
            os.replace(temp / meta.name, meta)
    with np.load(meta) as z:
        np.testing.assert_array_equal(z["ids"], all_ids)
        np.testing.assert_array_equal(z["labels"], all_labels)
        return dict(
            grams=np.load(fn, mmap_mode="r")[:, : len(ids), : len(ids)],
            norms=z["norms"][:, : len(ids)],
            ids=ids,
            labels=labels,
            sites=z["sites"].tolist(),
            source=str(z["source"]),
        )


def recenter_site(cosine, norms, train, evaluate):
    """Exact dot-product centring on train before separately normalizing every row."""
    train, evaluate = np.asarray(train, dtype=int), np.asarray(evaluate, dtype=int)
    cols = np.concatenate((train, evaluate))
    row = np.asarray(norms, dtype=np.float64)
    dots = np.asarray(cosine[np.ix_(cols, train)], dtype=np.float64) * row[cols, None] * row[None, train]
    dot_mu = dots.mean(axis=1)
    count = len(train)
    mu2 = dot_mu[:count].mean()
    dots -= dot_mu[:, None]
    dots -= dot_mu[None, :count]
    dots += mu2
    old_diag = np.asarray(cosine[cols, cols], dtype=np.float64) * row[cols] ** 2
    new_norms = np.sqrt(np.maximum(old_diag - 2 * dot_mu + mu2, 0)).clip(min=1e-12)
    dots /= new_norms[:, None]
    dots /= new_norms[None, :count]
    return np.clip(dots[:count], -1, 1), np.clip(dots[count:], -1, 1)


def fit_cosines(inputs, train, eval_ids):
    """Train/train and eval/train cosines; arguments are positions in inputs['ids']."""
    blocks = [
        recenter_site(c, r, train, eval_ids) for c, r in zip(inputs["grams"], inputs["norms"], strict=True)
    ]
    return tuple(map(np.stack, zip(*blocks)))
