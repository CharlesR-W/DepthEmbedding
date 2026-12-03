"""Write the `pre-<net>-free` operator records of pre/SPEC.md into inputs.json, pinned to the staged files.

Run once after `fetch.py` has staged the pretrained-network outputs: `(cd site/xsite && python3 pin_pre.py)`.  One
record per viewer network: the joint operator of its head-free chain on the upsampled CIFAR-10 probe
(`c10up`, the viewer's images in the viewer's order).  The bundle also pins what the viewer export and the Experiments
entry read beside the operator (loader manifest, the network's metadata and DONE record, the compare outputs).
"""
from __future__ import annotations

import json

from fetch import FETCH, PRE_EXTRA, PRE_VIEWER, ROOT, write_json

XP = 'crw-depth-xp-results'


def main():
    path = ROOT / 'site/xsite/inputs.json'
    manifest = json.loads(path.read_text())
    ready = json.loads((FETCH / 'READY.json').read_text())
    for net in PRE_VIEWER:
        d = f'{XP}/embed/{net}/c10up'
        files = [f'{d}/op_knn15_free.npz', 'local/data/r20s0b/probe.npz', f'{d}/meta.npz', f'{d}/DONE',
                 f'{XP}/pre_manifest.json', f'{XP}/pre/probes/probes.json',
                 *(f'{XP}/compare_pre/{p}.npz' for p in ('c10up', 'inval'))]
        if net in PRE_EXTRA:
            files.append(f'{d}/knn.npy')
        with __import__('numpy').load(FETCH / files[0], allow_pickle=False) as z:
            sites = [str(s) for s in z['sites']]
        manifest['ops'][f'pre-{net}-free'] = {
            'file': files[0], 'volume': f'{XP}:embed/{net}/c10up/op_knn15_free.npz',
            'producer': 'xp/pretrained.py:op_pre_unit' if net in PRE_EXTRA else 'xp/pretrained.py:embed',
            'net': net, 'kernel': {'rule': 'knn', 'param': 15, 'label': 'k-NN 15'}, 'chain': 'free',
            'sites': sites, 'K': 16,
            'probe': {'id': 'c10up', 'dataset': 'cifar10-test upsampled to 224 px', 'ids_from': f'{d}/meta.npz:ids',
                      'labels_from': f'{d}/meta.npz:labels', 'viewer': 'local/data/r20s0b/probe.npz'},
            'checks': {'done': f'{d}/DONE', 'loader_manifest': f'{XP}/pre_manifest.json'},
            'bundle': {f: ready[f]['sha256'] for f in files},
        }
    write_json(path, manifest)
    print(f'pinned {len(PRE_VIEWER)} operators')


if __name__ == '__main__':
    main()
