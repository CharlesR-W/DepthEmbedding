"""Raw activation distances for results_curves.json. From the repository root, run
uv run --with modal --with numpy python site/primer/talk_results_curves/baselines_raw.py launch
and repeat with "fetch CALL_ID" to validate and merge the returned curves.

For fractional DTW sites, evaluate each raw site against the reference and linearly
interpolate the two distances at the viewer's stored coordinate. Raw features can
have different widths across a block boundary. Both shuffle axes use one permutation.
"""
import json
import math
import sys
import time
from pathlib import Path

import modal

APP = 'depth-talk-raw-baselines'
ROOT = Path(__file__).resolve().parents[3] if modal.is_local() else Path('/root')
CURVES = ROOT / 'site/assets/talk/results_curves.json'
DEPTH = ROOT / 'site/assets/primer/views/depth-modes.json'
NOTE = (' On flattened raw activations centred over the probe images, cka is one minus linear CKA '
        'and cos is one minus the Frobenius cosine between the two imagewise cosine Gram matrices.')
CHECKPOINTS = {'r32s0': 'resnet32-relu-seed0', 'r56s0': 'resnet56-relu-seed0',
               'v16s0': 'vgg16-relu-seed0'}
app = modal.App(APP)
vols = {p: modal.Volume.from_name(name).read_only() for p, name in
        [('/results', 'crw-depth-xp-results'), ('/out', 'cm-cifar-coherent')]}
base = modal.Image.debian_slim(python_version='3.12').pip_install('numpy', 'scipy')
gpu_image = (modal.Image.debian_slim(python_version='3.12')
             .pip_install('torch', 'numpy', 'scipy', 'dtw-python')
             .env({'PYTHONPATH': '/root/modelzoo:/root/cc', 'OMP_NUM_THREADS': '1'}))
if modal.is_local():
    zoo = next(p for p in (ROOT.parent / 'ModelZoo/src', Path.home() / 'code/ModelZoo/src') if p.exists())
    gpu_image = gpu_image.add_local_dir(str(zoo), '/root/modelzoo')
    for src, target in [('upstream/spectral_align/nets.py', 'res_sites.py'),
                        ('upstream/cifar_more/nets.py', 'vgg_sites.py'), ('xp/pretrained.py', 'pretrained.py')]:
        gpu_image = gpu_image.add_local_file(str(ROOT / src), '/root/cc/' + target)


def probes():
    import numpy as np
    with np.load('/out/analysis/r20s0b/probe.npz') as ref, np.load('/results/probes.npz') as xp:
        ids, labels = ref['idx'], ref['labels']
        assert len(np.unique(ids)) == len(ids) == 2000
        np.testing.assert_array_equal(ids, xp['c10_idx'])
        np.testing.assert_array_equal(labels, xp['c10_y'])
        return ids, labels


def saved(net, objective, sites, ids, labels):
    import numpy as np
    directory = Path('/results/embed') / net / ('c10up' if objective else 'c10')
    assert (directory / 'DONE').is_file()
    grams = np.load(directory / 'gram.npy', mmap_mode='r')
    with np.load(directory / 'meta.npz') as meta:
        np.testing.assert_array_equal(labels, meta['labels'])
        if objective:
            np.testing.assert_array_equal(ids, meta['ids'])
            np.testing.assert_array_equal(sites, meta['sites'])
        norms = meta['norms']
    assert grams.shape == (len(norms), len(ids), len(ids))
    return [(grams[i], norms[i]) for i in range(len(sites))]


def replay(net, ids, labels):
    import numpy as np
    import torch
    import res_sites
    import vgg_sites
    from pretrained import gram64
    from zoo.data import build_data
    from zoo.io import load_checkpoint

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ck = load_checkpoint(Path('/out/runs') / CHECKPOINTS[net] / 'checkpoints/step_64000.pt')
    model = res_sites.build_model(ck['config']).cuda().eval()
    model.load_state_dict(ck['model_state'])
    data = build_data(ck['config'], Path('/zoo/data'), 'cpu')
    np.testing.assert_array_equal(labels, data.test_y.numpy()[ids])
    extract = vgg_sites.vgg_sites if net == 'v16s0' else res_sites.activations
    store = None
    with torch.inference_mode():
        for at in range(0, len(ids), 128):
            batch = data.normalize(data.test_x[ids[at:at + 128]]).cuda()
            acts = extract(model, batch)
            if store is None:
                store = [torch.empty((len(ids), a[0].numel())) for a in acts]
            for buf, a in zip(store, acts, strict=True):
                buf[at:at + len(batch)] = a.flatten(1).cpu()
        return [tuple(t.cpu().numpy() for t in gram64(buf.cuda())) for buf in store]


def kernels(site):
    import numpy as np
    cosine, norms = site
    cosine = cosine.astype(np.float64, copy=False)
    raw = cosine * norms[:, None] * norms[None, :]
    # The stored row norms undo per-image normalization and recover (HX)(HX)^T.
    assert np.max(np.abs(raw.mean(0))) < 2e-6 * np.max(raw.diagonal())
    return raw, cosine


def distances(left, right, perm):
    import numpy as np
    result = []
    for a, b in zip(left, right):
        denom = math.sqrt(np.einsum('ij,ij->', a, a) * np.einsum('ij,ij->', b, b))
        assert denom > 0 and np.isfinite(denom)
        scores = [1 - np.einsum('ij,ij->', a, other) / denom for other in (b, b[np.ix_(perm, perm)])]
        assert all(-1e-8 <= s <= 1 + 1e-8 for s in scores)
        result.append(np.clip(scores, 0, 1))
    return np.array(result)


def measure(task):
    import numpy as np
    start = time.monotonic()
    group, net, sites, coords, perm = task
    ids, labels = probes()
    objective = group == 'objective'
    left = saved('vitb-sup-deit' if objective else 'c10-s0', objective, sites, ids, labels)
    right = (replay(net, ids, labels) if net in CHECKPOINTS else
             saved('c10-s1' if net == 'r20s1' else net, objective, sites, ids, labels))
    result = []
    self_error = 0.
    for a, pos in zip(left, coords, strict=True):
        ka = kernels(a)
        self_error = max(self_error, distances(ka, ka, perm)[:, 0].max())
        lo, hi = math.floor(pos), math.ceil(pos)
        score = distances(ka, kernels(right[lo]), perm)
        if hi != lo:
            score += (pos - lo) * (distances(ka, kernels(right[hi]), perm) - score)
        result.append(score)
    assert self_error < 1e-10
    return group, net, np.stack(result).tolist(), float(self_error), time.monotonic() - start


@app.function(image=base, volumes=vols, cpu=2, memory=4096, timeout=420, scaledown_window=2)
def stored_unit(task):
    return measure(task)


@app.function(image=gpu_image, volumes={**vols, '/zoo': modal.Volume.from_name('crw-modelzoo-train').read_only()},
              gpu='A100-40GB', cpu=2, memory=16384, timeout=600, scaledown_window=2)
def replay_unit(task):
    return measure(task)


@app.function(image=base, timeout=1200)
def coordinator(tasks):
    calls = [(replay_unit if t[1] in CHECKPOINTS else stored_unit).spawn(t) for t in tasks]
    return [c.get() for c in calls]


def tasks(j):
    import numpy as np
    maps = {n['id']: n['map'] for n in json.loads(DEPTH.read_text())['nets']}
    rng = np.random.default_rng(0)
    fixed = np.random.default_rng(0).permutation(2000)
    out = []
    for group in ('lineup', 'data', 'objective'):
        sites = j[group]['sites']
        for i, line in enumerate(j[group]['lines']):
            net = line['id']
            if net == 'shuffled':
                continue
            coords = maps[net] if group == 'lineup' and net in maps else list(range(len(sites)))
            perm = rng.permutation(2000) if group != 'lineup' and i < 3 else fixed
            out.append((group, net, sites, coords, perm.tolist()))
    return out


def merge(j, rows):
    import numpy as np
    values = {(g, n): np.asarray(v) for g, n, v, _, _ in rows}
    for group in ('lineup', 'data', 'objective'):
        lines = j[group]['lines']
        controls = ([n['id'] for n in lines[:3]] if group != 'lineup' else ['r32s0', 'r56s0', 'v16s0'])
        for line in lines:
            net = line['id']
            scores = (np.mean([values[group, n][:, :, 1] for n in controls], axis=0) if net == 'shuffled'
                      else values[group, net][:, :, 0])
            assert scores.shape == (len(j[group]['sites']), 2) and np.isfinite(scores).all()
            for k, col in enumerate(('cka', 'cos')):
                line[col] = scores[:, k].round(4).tolist()
    if NOTE not in j['note']:
        j['note'] += NOTE
    CURVES.write_text(json.dumps(j))


if __name__ == '__main__':
    data = json.loads(CURVES.read_text())
    if sys.argv[1] == 'launch':
        app.deploy()
        print(modal.Function.from_name(APP, 'coordinator').spawn(tasks(data)).object_id)
    elif sys.argv[1] == 'fetch':
        rows = modal.FunctionCall.from_id(sys.argv[2]).get()
        merge(data, rows)
        print([(g, n, err, round(sec, 1)) for g, n, _, err, sec in rows])
