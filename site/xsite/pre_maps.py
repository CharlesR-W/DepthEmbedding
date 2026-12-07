"""In-sample 16-mode maps built from the pretrained experiment's stored neighbour lists."""

import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

if __package__:
    from .opdata import require
else:
    from opdata import require

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'xp/out/pre-pipelines'
XP = 'crw-depth-xp-results'
K_NN, MAP_K = 15, 16
STORY_NETS = {
    'deit': 'vitb-sup-deit', 'augreg': 'vitb-sup-augreg', 'dino': 'vitb-dino',
    'clip': 'vitb-clip', 'mae': 'vitb-mae', 'init': 'vitb-init',
}
VIT_CHAIN = [*(f'b{i}' for i in range(1, 13)), 'out']
LAYER_NAMES = [*(f'layer {i}' for i in range(1, 13)), 'layer 13 (after the final normalisation)']


def xp_module(name):
    # The site and XP each have an xlib.py. Load XP's by filename so the
    # generator can continue using the site's xlib for its output helpers.
    original_path = sys.path[:]
    sys.path.insert(0, str(ROOT / 'xp'))
    try:
        spec = importlib.util.spec_from_file_location(f'xp_map_{name}', ROOT / f'xp/{name}.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path[:] = original_path


def _build(neighbours):
    xp_xlib = xp_module('xlib')
    dm = xp_xlib.dm
    L, N, _ = neighbours.shape
    dummy = np.zeros((N, N))  # only supplies unused, out-of-sample k-th neighbour radii
    kernels = [dm.knn_kernel(dummy, K_NN, neighbors=row) for row in neighbours]
    eigs = xp_xlib.site_spectra(kernels)
    op = xp_xlib.fit_op(kernels, eigs, list(range(L)), K=32, R=MAP_K)
    require(np.max(op['resid'][:MAP_K]) < 1e-6, 'pretrained map mode residual too large')
    return np.ascontiguousarray(op['vecs'][:, :, :MAP_K], dtype=np.float64)


def cached_coordinates(inputs, compare, net, probe, rule):
    where = f'{XP}/embed/{net}/{probe}'
    key = where + ('/knn.npy' if rule == 'cls' else '/knn_meanpatch.npy')
    meta = where + '/meta.npz'
    src = inputs.file(key)
    with np.load(inputs.file(meta), allow_pickle=False) as m:
        require(m['sites'].tolist() == VIT_CHAIN and np.array_equal(m['ids'], compare.z['ids'])
                and np.array_equal(m['labels'], compare.z['labels']), f'{where}: site, ID or label mismatch')
    revision = ['in-sample-knn15-free-K32-R16-v1', *(inputs.ready[k]['sha256'] for k in (key, meta, compare.key))]
    path = CACHE / f'{net}_{probe}_{rule}.npz'
    shape = (len(VIT_CHAIN), compare.N, MAP_K)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved['revision'].tolist() == revision:
                vecs = saved['vecs']
                require(vecs.shape == shape and vecs.dtype == np.float64 and np.isfinite(vecs).all(),
                        f'{path}: invalid cached coordinates')
                print(f'Reusing {path.name}', flush=True)
                return vecs
    print(f'Building {path.name}', flush=True)
    nn = np.load(src, allow_pickle=False).astype(np.int64)
    require(nn.shape == (*shape[:2], K_NN) and (nn >= 0).all() and (nn < compare.N).all()
            and not (nn == np.arange(compare.N)[None, :, None]).any(), f'{key}: invalid neighbour lists')
    vecs = _build(nn)
    require(vecs.shape == shape and np.isfinite(vecs).all(), f'{key}: invalid rebuilt coordinates')
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
        try:
            np.savez_compressed(tmp, vecs=vecs, revision=revision)
            tmp.close()
            Path(tmp.name).replace(path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return vecs


def coordinates(inputs, compares):
    """Build at most one graph at a time. CLIP's averaged-patch lists were not archived."""
    jobs = [('inval', 'cls', s, n) for s, n in STORY_NETS.items()]
    jobs += [(p, 'meanpatch', s, n) for p in ('c10up', 'inval') for s, n in STORY_NETS.items() if s != 'clip']
    return {(p, r, s): cached_coordinates(inputs, compares[p], n, p, r) for p, r, s, n in jobs}
