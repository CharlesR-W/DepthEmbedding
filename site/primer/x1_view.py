"""Talk slide t-data: a player view of the X1 ResNet-20s (trained on different data) in the CIFAR-10 network's axes.

Inputs (all saved, nothing recomputed beyond one projection):
  data/sitex/ops/x1-<net>-trunk/{op.json,probe_joint.i8.gz}   pinned 16-coordinate joint embeddings, stem..b9, 2,000
                                                              CIFAR-10 test images (int8, value = q * scale[site][k])
  build/site/assets/x/x1-data.json:maps.panels[].R            Q in O(16) per network, fitted by least squares on the
                                                              fitting half over all layers (the cosine score's own Q)
Output: site/assets/primer/views/x1-data.{json,bin.gz} in the format of export_views.py (int16, (net, site, image, xy)).
Each network's coordinates Phi^B_l Q are projected on the reference's embedding coordinates 1 and 2.

Check (printed, must pass): Q refitted here from the decoded modes on the fitting half reproduces the stored Q, and the
cosine C at b9 on the scored half matches maps.panels[].agree and the facts file within the int8 display error.

Run: uv run --with numpy python site/primer/x1_view.py
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / 'data/sitex/ops'
X1 = ROOT / 'build/site/assets/x/x1-data.json'
FACTS = ROOT / 'build/site/assets/x/x1-data.facts.json'
OUT = ROOT / 'site/assets/primer/views'
SHOW = [('c10-s0', 'CIFAR-10 · reference'), ('c10-s1', 'CIFAR-10 · other seed'), ('in32-s0', 'ImageNet at 32 px'),
        ('c100-s0', 'CIFAR-100'), ('svhn-s0', 'SVHN digits'), ('init-s0', 'untrained')]
AX = (0, 1)                                       # the reference's embedding coordinates 1 and 2


def modes(net):
    op = json.loads((OPS / f'x1-{net}-trunk/op.json').read_text())
    k = op['kinds']['joint']
    q = np.frombuffer(gzip.decompress((OPS / f'x1-{net}-trunk' / k['file']).read_bytes()), np.int8).reshape(k['shape'])
    return q.astype(np.float64) * np.asarray(k['scale'])[:, None, :], op


def split(labels):
    """x1_split (site/xsite/validate.py): the same generator draws, returns (fit half, scored half)."""
    rng = np.random.default_rng(0)
    n = len(labels)
    rng.permutation(n)
    for c in np.unique(labels):
        rng.permutation(np.flatnonzero(labels == c))
    return tuple(np.sort(h) for h in np.split(rng.permutation(n), 2))


def cos(a, b):
    return np.einsum('lnk,lnk->l', a, b) / (np.linalg.norm(a, axis=(1, 2)) * np.linalg.norm(b, axis=(1, 2)))


def main():
    maps = {p['op']: p for p in json.loads(X1.read_text())['maps']['panels']}
    facts = json.loads(FACTS.read_text())
    ref, op = modes('c10-s0')
    labels = np.frombuffer((ROOT / 'site/d/labels.bin').read_bytes() if (ROOT / 'site/d/labels.bin').exists()
                           else (ROOT / 'build/site/d/labels.bin').read_bytes(), np.uint8)
    fit, test = split(labels)
    chain = op['chain']
    xy = []
    for net, _ in SHOW:
        b, _ = modes(net)
        Q = np.eye(16) if net == 'c10-s0' else np.asarray(maps[f'x1-{net}-trunk']['R'])
        if net != 'c10-s0':
            u, _, vt = np.linalg.svd(b[:, fit].reshape(-1, 16).T @ ref[:, fit].reshape(-1, 16))
            mine = cos(ref[:, test], b[:, test] @ (u @ vt))[-1]
            print(f'{net}: |Q refit - Q stored| = {np.abs(u @ vt - Q).max():.3f}; C_b9 scored half: refit Q {mine:.4f}, '
                  f'stored Q {cos(ref[:, test], b[:, test] @ Q)[-1]:.4f}, page {maps[f"x1-{net}-trunk"]["agree"][-1]:.4f}, '
                  f'fact {facts.get("ref." + net.replace("-", "_") + ".b9", {}).get("value", float("nan")):.4f}')
        xy.append((b @ Q)[:, :, AX])
    xy = np.stack(xy)                              # (net, site, image, 2)
    scale = np.abs(xy).max() / 32000
    blob = gzip.compress(np.rint(xy / scale).astype('<i2').tobytes(), 9)
    meta = dict(id='x1-data', hash='#x/x1-data', method='modes', K=16, ref='c10-s0', sites=chain, n=int(xy.shape[2]),
                q=32000, scale=float(scale), fixed=True, axes=['coordinate 1', 'coordinate 2'],
                source='site/primer/x1_view.py from data/sitex/ops/x1-*-trunk and assets/x/x1-data.json maps.panels[].R',
                nets=[dict(id=net, label=label, nsites=len(chain), resid=None, pos=chain) for net, label in SHOW])
    (OUT / 'x1-data.bin.gz').write_bytes(blob)
    (OUT / 'x1-data.json').write_text(json.dumps(meta))
    print(f'wrote {OUT}/x1-data.* ({len(blob) // 1024} kB)')


if __name__ == '__main__':
    main()
