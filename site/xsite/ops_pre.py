"""Package the six pretrained ViT-B/16 maps used by the pre-pipelines story."""

import errno
import fcntl
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

if __package__:
    from .fetch import sha256, write_json
    from .opdata import ids_bytes, probe_labels_bytes, quantize, read_array, read_operator, require
    from .ops import manifest_for, package_operator
    from .pre_maps import LAYER_NAMES, MAP_K, STORY_NETS, VIT_CHAIN, XP
    from .validate import check_probe, validate_operator
else:
    from fetch import sha256, write_json
    from opdata import ids_bytes, probe_labels_bytes, quantize, read_array, read_operator, require
    from ops import manifest_for, package_operator
    from pre_maps import LAYER_NAMES, MAP_K, STORY_NETS, VIT_CHAIN, XP
    from validate import check_probe, validate_operator


def op_id(net):
    return f'pre-{net}-free'


def package(inputs, root, *, staging=None):
    """Also discovered by ops.py --entry pre, which registers these in its site manifest."""
    root = Path(root)
    (root / 'ops').mkdir(parents=True, exist_ok=True)
    staging = root if staging is None else Path(staging)
    with np.load(inputs.file(f'{XP}/probes.npz'), allow_pickle=False) as z:
        ids, labels = z['c10_idx'], z['c10_y']
    hashes = dict(ids_sha256=hashlib.sha256(ids_bytes(ids)).hexdigest(),
                  labels_sha256=hashlib.sha256(probe_labels_bytes(labels)).hexdigest())
    manifest = json.loads(inputs.file(f'{XP}/pre_manifest.json').read_text())['networks']
    panels = {}
    for short, net in STORY_NETS.items():
        pkg = op_id(net)
        raw = validate_operator(inputs, pkg)
        check_probe(raw['ids'], raw['labels'], ids, labels)
        rec = manifest[net]
        require(raw['chain'] == rec['sites'] == VIT_CHAIN, f'{pkg}: unexpected ViT layer order')
        require(raw['joint'].shape == (len(VIT_CHAIN), len(ids), MAP_K), f'{pkg}: unexpected ViT shape')
        metadata = dict(id=net, label=rec['pipeline'], name=rec['name'], layerNames=LAYER_NAMES)
        directory = root / 'ops' / pkg
        if not directory.exists():
            package_operator(inputs, staging, pkg, raw, K=MAP_K, dtype='i16', net=metadata)
            directory = staging / 'ops' / pkg
        # Never replace a package in the shared data tree. Verify it is the intended one.
        op = read_operator(directory / 'op.json', ids=ids)
        require(op['probe']['id'] == 'c10up' and op['probe']['viewer_order']
                and op['probe']['sprite'] == '../../../d/sprite.webp' and op['probe']['sprite_cols'] == 50
                and all(op['probe'][k] == v for k, v in hashes.items()), f'{pkg}: viewer probe mismatch')
        require(op['net'] == metadata and op['chain'] == VIT_CHAIN and op['provenance'] == inputs.provenance(pkg),
                f'{pkg}: existing package metadata mismatch')
        joint = op['kinds']['joint']
        require(joint['dtype'] == 'i16', f'{pkg}: expected 16-bit coordinates')
        shown = read_array(directory, joint)
        q, scale = quantize(raw['joint'], 'i16')
        require(np.array_equal(shown, q * scale[:, None, :]), f'{pkg}: decoded coordinates differ from pinned modes')
        panels[short] = (raw['joint'].astype(np.float64, copy=False), shown)
    return panels


def _install(source, dest):
    try:
        source.rename(dest)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        # TMPDIR may be on a different volume. Copy beside sitex, outside its
        # inventory, then make the complete operator visible with one rename.
        with tempfile.TemporaryDirectory(dir=dest.parents[2], prefix='.pre-install-') as temp:
            copy = Path(temp) / dest.name
            shutil.copytree(source, copy)
            copy.rename(dest)


def publish(inputs, root):
    """Install and register only the six new operators; leave all other files and entries intact."""
    root = Path(root)
    manifest = root / 'MANIFEST.json'
    with (root.parent / f'.{root.name}.lock').open('a') as lock, tempfile.TemporaryDirectory(prefix='pre-ops-') as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stage = Path(tmp)
        panels = package(inputs, root, staging=stage)
        catalog = json.loads(manifest.read_text()) if manifest.exists() else manifest_for(root)
        require(catalog['schema'] == 1, 'Invalid operator manifest schema')
        changed = not manifest.exists()
        pending = []
        for net in STORY_NETS.values():
            pkg = op_id(net)
            dest = root / 'ops' / pkg
            directory = dest if dest.exists() else stage / 'ops' / pkg
            if directory != dest:
                pending.append((directory, dest))
            op = read_operator(directory / 'op.json')
            names = ['op.json', op['kinds']['joint']['file']]
            files = {(dest / n).relative_to(root).as_posix(): dict(bytes=(directory / n).stat().st_size,
                                                                  sha256=sha256(directory / n)) for n in names}
            record = dict(fp=op['fp'], overlays=[], paths=[], provenance=op['provenance'],
                          bytes=sum(f['bytes'] for f in files.values()))
            for section, updates in (('ops', {pkg: record}), ('files', files)):
                for name, value in updates.items():
                    require(name not in catalog[section] or catalog[section][name] == value,
                            f'{pkg}: existing manifest entry for {name} differs')
                    if name not in catalog[section]:
                        catalog[section][name] = value
                        changed = True
        installed = []
        try:
            for directory, dest in pending:
                _install(directory, dest)
                installed.append(dest)
            if changed:
                for section in ('ops', 'files'):
                    catalog[section] = dict(sorted(catalog[section].items()))
                write_json(manifest, catalog)
        except Exception:
            for dest in installed:
                shutil.rmtree(dest)
            raise
    return panels
