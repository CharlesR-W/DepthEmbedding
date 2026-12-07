"""Package the operators for the ae-objective entry (ae/SPEC.md).

The old entry uses the pinned full chains; the linked maps use separately packaged trunks.
`ops.net_metadata` does not know the autoencoders; their metadata is written here from each network's info.json.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

if __package__:
    from .opdata import ids_bytes, probe_labels_bytes, read_array, read_operator, require, write_operator
    from .validate import check_probe, validate_operator
else:
    from opdata import ids_bytes, probe_labels_bytes, read_array, read_operator, require, write_operator
    from validate import check_probe, validate_operator

XP = 'crw-depth-xp-results'
CLASSIFIER = 'c10x-s0'
AUTOENCODERS = ('ae10-s0', 'ae10-s1', 'ae64-s0', 'ae64-s1')
UNTRAINED = 'init-s0'
ROOT = Path(__file__).resolve().parents[2]
TRUNK = ['stem', *(f'b{i}' for i in range(1, 10))]
MAP_K = 16
STORY_PANELS = ('ae10-s0', 'ae10-s1', UNTRAINED, CLASSIFIER)


def trunk_id(net):
    return f'ae-{net}-trunk'


def fit_story_trunk(xp_xlib, kernels):
    """Run XP's fit with an explicit ARPACK start also for the balance solve.

    The implicit start advances ARPACK's internal random state. Without this, changing build
    order (e.g. the operator packager vs. the generator) changes the last bits of exported scales.
    """
    eigs = xp_xlib.site_spectra(kernels)
    st = xp_xlib.st
    original = st.eigsh

    def eigsh(a, *args, v0=None, **kwargs):
        if v0 is None:
            v0 = np.random.default_rng(0).standard_normal(a.shape[0])
        return original(a, *args, v0=v0, **kwargs)

    st.eigsh = eigsh
    try:
        return xp_xlib.fit_op(kernels, eigs, list(range(len(TRUNK))), K=32, R=MAP_K)
    finally:
        st.eigsh = original


def trunk_operator(inputs, compare, net, ids, labels):
    """Load a fetched trunk, or rebuild it from the exact 15-neighbour lists used by the archive."""
    index = compare['nets'].tolist().index(net)
    where = f'{XP}/embed/{net}/c10'
    if net != 'c10x-s1':  # Only this network's neighbour lists are staged, not its meta.npz.
        # The staged CIFAR metadata has labels but not IDs, unlike the pretrained metadata.
        # Use the pinned viewer probe order, plus the matching AE reconstruction indices where available.
        key = op_id(net) if net.startswith('ae') else f'x1-{net}-trunk'
        record = inputs.bundle(key)
        viewer = record['probe']['viewer']
        check_probe(inputs.value(viewer + ':idx'), inputs.value(f'{where}/meta.npz:labels'), ids, labels)
        if net.startswith('ae'):
            require(np.array_equal(inputs.value(f'{XP}/nets/{net}/recon.npz:idx'), ids),
                    f'{net}: reconstruction probe order mismatch')
    if net.startswith('ae') or net == 'c10x-s1':
        knn_key = f'{where}/knn.npy'
        nn = np.load(inputs.file(knn_key), allow_pickle=False)[:len(TRUNK)]
        require(nn.shape == (len(TRUNK), len(ids), 15) and nn.dtype.kind in 'iu' and (nn >= 0).all()
                and (nn < len(ids)).all() and not (nn == np.arange(len(ids))[None, :, None]).any(),
                f'{knn_key}: invalid trunk neighbours')
        radii = None
        if net.startswith('ae'):
            with np.load(inputs.file(f'{where}/op_knn15_full.npz'), allow_pickle=False) as full:
                radii = full['ker_rk'][:len(TRUNK)]
            require(radii.shape == nn.shape[:2] and np.isfinite(radii).all(), f'{net}: invalid kernel radii')
        print(f'{net}: rebuilding trunk from {knn_key}', flush=True)
        # XP's xlib imports dm by its bare name. Qualify xlib itself to avoid the site's xlib.
        if str(ROOT) not in sys.path:
            sys.path.append(str(ROOT))
        sys.path.insert(0, str(ROOT / 'xp'))
        try:
            from xp import xlib as xp_xlib
        finally:
            sys.path.remove(str(ROOT / 'xp'))
        dummy = np.zeros((len(ids), len(ids)))  # C affects only the k-th-neighbour radii when nn is supplied.
        kernels = [xp_xlib.dm.knn_kernel(dummy, 15, neighbors=row) for row in nn]
        if radii is not None:
            for kernel, rk in zip(kernels, radii):
                kernel['rk'] = rk
        op = fit_story_trunk(xp_xlib, kernels)
        require(np.all((op['resid'] >= 0) & (op['resid'] < 1e-6)), f'{net}: excessive trunk mode residual')
        raw = dict(joint=op['vecs'][:, :, :MAP_K].copy(), c=op['c'], t=float(op['t']), vals=op['vals'][:MAP_K],
                   chain=TRUNK, ids=ids, labels=labels)
        raw['provenance'] = dict(input=knn_key, sha256=inputs.ready[knn_key]['sha256'],
                                 code='site/xsite/ops_ae.py:trunk_operator (xp/xlib.py:fit_op)')
    else:
        key = f'x1-{net}-trunk'
        raw = validate_operator(inputs, key)
        check_probe(raw['ids'], raw['labels'], ids, labels)
        require(raw['chain'] == TRUNK, f'{net}: unexpected trunk layer order')
        raw['provenance'] = inputs.provenance(key)
    for k in ('t', 'c', 'vals'):
        measured = raw[k]
        expected = compare[f'knn15_trunk_{k}'][index]
        if k == 'vals':
            expected = expected[:len(measured)]
        error = np.max(np.abs(measured - expected))
        require(error < 1e-8, f'{net}: archived trunk {k} mismatch ({error:.3g})')
    return raw


def package_trunk(root, id_, raw, *, net, dtype='i16'):
    """Write and verify a trunk for the ordinary CIFAR-10 viewer probe; return its decoded joint coordinates."""
    write_operator(root, id_, joint=raw['joint'], ids=raw['ids'], probe_labels=raw['labels'], chain=raw['chain'],
                   c=raw['c'], t=raw['t'], vals=raw['vals'], net=net, kernel=dict(rule='knn', param=15, label='k-NN 15'),
                   provenance=raw['provenance'], dtype=dtype)
    directory = root / 'ops' / id_
    op = read_operator(directory / 'op.json', ids=raw['ids'])
    for field, data in (('ids', ids_bytes(raw['ids'])), ('labels', probe_labels_bytes(raw['labels']))):
        require(op['probe'][f'{field}_sha256'] == hashlib.sha256(data).hexdigest(), f'{id_}: {field} digest mismatch')
    require(op['kinds']['joint']['dtype'] == dtype and op['chain'] == TRUNK, f'{id_}: packaged dtype or chain mismatch')
    return read_array(directory, op['kinds']['joint'])


def publish_trunks(root, staged):
    """Install only this page's trunks and register them in the site's required operator inventory."""
    if __package__:
        from .fetch import write_json
        from .ops import manifest_for
    else:
        from fetch import write_json
        from ops import manifest_for

    additions = manifest_for(staged)
    require(set(additions['ops']) == set(map(trunk_id, STORY_PANELS)), 'unexpected operators in staged AE trunks')
    manifest = root / 'MANIFEST.json'
    with (root.parent / f'.{root.name}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        catalog = json.loads(manifest.read_text()) if manifest.exists() else manifest_for(root)
        for rel, rec in additions['files'].items():
            dst = root / rel
            if catalog['files'].get(rel) == rec and dst.is_file() and dst.read_bytes() == (staged / rel).read_bytes():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            part = dst.with_name(dst.name + '.part')
            try:
                shutil.copyfile(staged / rel, part)
                part.replace(dst)
            finally:
                part.unlink(missing_ok=True)
        if any(catalog[k].get(name) != rec for k in ('ops', 'files') for name, rec in additions[k].items()) or not manifest.exists():
            for k in ('ops', 'files'):
                catalog[k].update(additions[k])
                catalog[k] = dict(sorted(catalog[k].items()))
            write_json(manifest, catalog)


def op_id(net):
    return f'x1-{net}-full' if net in (CLASSIFIER, UNTRAINED) else f'ae-{net}-full'


def drawn():
    return (CLASSIFIER, *AUTOENCODERS, UNTRAINED)


def metadata(inputs, net):
    """Network record for op.json; accuracy for classifiers, None otherwise (the autoencoders' PSNR is on the page)."""
    if net == UNTRAINED:
        return dict(id='r20s0', label='Untrained ResNet-20 · seed 0', step=0, train='none', acc=None)
    info = json.loads(inputs.file(f'{XP}/nets/{net}/info.json').read_text())
    require(info['name'] == net and info['log'][-1]['step'] == info['steps'], f'{net}: inconsistent training record')
    seed = net.rsplit('-s', 1)[1]
    if net == CLASSIFIER:
        return dict(id=net, label=f'Classifier · seed {seed}', step=info['steps'], train='CIFAR-10',
                    acc=info['log'][-1]['test_acc'])
    require(info.get('objective') == 'ae', f'{net}: not an autoencoder record')
    return dict(id=net, label=f'Autoencoder, {info["code"]}-number code · seed {seed}', step=info['steps'],
                train='CIFAR-10 (reconstruction)', acc=None)


def package(inputs, root):
    for net in drawn():
        key = op_id(net)
        rec = inputs.manifest['ops'][key]
        raw = validate_operator(inputs, key)
        require(raw['site'] is not None, f'{key}: no site-local coordinates in the raw operator')
        write_operator(root, key, joint=raw['joint'], ids=raw['ids'], probe_labels=raw['labels'], chain=raw['chain'],
                       c=raw['c'], t=raw['t'], vals=raw['vals'], tstar=raw['tstar'], legacy_basis=raw['legacy_basis'],
                       viewer_order=True, probe_id=rec['probe']['id'], net=metadata(inputs, net), kernel=rec['kernel'],
                       provenance=inputs.provenance(key), dtype='i8', site=raw['site'])
        print(f'{key}: packaged ({len(raw["chain"])} sites, K {raw["joint"].shape[-1]})')

    # A full operator rebuild must also include the linked-map packages. The generator
    # independently checks their displayed scores before adding them to an existing inventory.
    with np.load(inputs.file(f'{XP}/probes.npz'), allow_pickle=False) as probes:
        ids, labels = probes['c10_idx'], probes['c10_y']
    with np.load(inputs.file(f'{XP}/compare_ae/c10.npz'), allow_pickle=False) as z:
        compare = {k: z[k] for k in ('nets', 'knn15_trunk_t', 'knn15_trunk_c', 'knn15_trunk_vals')}
    for net in STORY_PANELS:
        raw = trunk_operator(inputs, compare, net, ids, labels)
        package_trunk(root, trunk_id(net), raw, net=metadata(inputs, net))
