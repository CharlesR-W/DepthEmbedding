"""Talk slide t-lm: a player view of the TransformerModes depth embeddings of Pythia-1b and OLMo-1B.

Reproduces the TransformerModes "Depth embedding" viewer at
  #depth?m=both&s=d08&t=tstar&x=1&y=2&c=text&o=none&fix=0&sq=0&lim=all&fit=pythia&fk=16
from the files that viewer ships (https://charlesr-w.github.io/TransformerModes/dd/, written by exp1/pack_depth.py in
~/Programming/TransformerModes); nothing is recomputed from model activations.

  dd/meta.json                          inventory {path: {bytes, sha256}} (checked), layer count
  dd/rows.json  sets.d08                the 2,048 tokens as [context index, position]; context index = source text
  dd/texts.json contexts.c00..c07       Pile subset of each source text (legend)
  dd/u/<model>/d08/tstar.json           int8 scales; dd/u/<model>/d08/tstar/set.bin  int8 (17, 2048, 16)
  dd/procrustes/procrustes.json         record set=d08, strength=tstar, k=16: R minimising |X_olmo R - X_pythia|

As in js/depth.js of that viewer: decoded x = sign(q) (q/127)^2 scale[l][k]; OLMo is drawn as X_olmo[:, :, :16] @ R,
columns 1 and 2; both panels use Pythia's per-layer axis limits (largest |value| of each Pythia coordinate at that
layer, "lim=all", "fix=0"), so OLMo tokens beyond them are drawn on the frame's edge.

Output: site/assets/primer/views/lm-depth.{json,bin.gz}, int16 (model, layer, token, xy) as in export_views.py, plus
the optional view fields the player reads for a non-CIFAR view: labels/classes (colour = source text), palette,
frame (per-layer [Rx, Ry]), aspect, dot, thumb, where, href.

Run: uv run --with numpy python site/primer/lm_view.py [--cache DIR]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'site/assets/primer/views'
BASE = 'https://charlesr-w.github.io/TransformerModes/dd/'
VIEWER = ('https://charlesr-w.github.io/TransformerModes/#depth?m=both&s=d08&t=tstar&x=1&y=2&c=text&o=none&fix=0'
          '&sq=0&lim=all&l=16.00&fit=pythia&fk=16')
SET, STRENGTH, K = 'd08', 'tstar', 16
MODELS = [('pythia', 'Pythia-1b', 'embedding coordinates 1 and 2'),
          ('olmo', 'OLMo-1B', "after one orthogonal alignment to Pythia-1b's first 16 coordinates")]
TEXTS = ['PubMed Central', 'GitHub 1', 'web text 1', 'web text 2', 'patents', 'DM Mathematics 1', 'GitHub 2',
         'DM Mathematics 2']        # c00..c07: Pile subsets PubMed Central, Github, Pile-CC, Pile-CC, USPTO Backgrounds, ...


def fetch(cache: Path, rel: str) -> bytes:
    p = cache / rel
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(BASE + rel) as r:
            p.write_bytes(r.read())
    return p.read_bytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', type=Path, default=Path('/var/tmp/tm_dd'))
    a = ap.parse_args()
    meta = json.loads(fetch(a.cache, 'meta.json'))
    rows = json.loads(fetch(a.cache, 'rows.json'))['sets'][SET]
    texts = json.loads(fetch(a.cache, 'texts.json'))['contexts']
    fits = json.loads(fetch(a.cache, 'procrustes/procrustes.json'))
    rec = next(r for r in fits['records'] if (r['set'], r['strength'], r['k']) == (SET, STRENGTH, K))
    R = np.asarray(rec['R'], np.float64)
    X = {}
    for m, _, _ in MODELS:
        u = json.loads(fetch(a.cache, f'u/{m}/{SET}/{STRENGTH}.json'))['files']['set']
        raw = fetch(a.cache, u['path'])
        inv = meta['files'].get(u['path'])
        if inv:
            assert hashlib.sha256(raw).hexdigest() == inv['sha256'], f'{u["path"]}: hash differs from meta.json'
        q = np.frombuffer(raw, np.int8).reshape(u['shape']).astype(np.float64)
        assert not (q == -128).any(), f'{m}: withheld coordinates'
        X[m] = np.sign(q) * (q / 127) ** 2 * np.asarray(u['scales'], np.float64)[:, None, :]
    L, N, _ = X['pythia'].shape
    ref = X['pythia'][:, :, :2]
    rot = (X['olmo'][:, :, :K] @ R)[:, :, :2]
    frame = np.abs(ref).max(axis=1)                           # (layer, 2): Pythia's largest |value| per axis
    beyond = (np.abs(rot) > frame[:, None, :] * (1 + 1e-9)).any(axis=2).sum(axis=1)
    print('OLMo tokens beyond the frame per layer:', beyond.tolist())
    xy = np.stack([ref, rot])                                 # (model, layer, token, 2)
    scale = np.abs(xy).max() / 32000
    blob = gzip.compress(np.rint(xy / scale).astype('<i2').tobytes(), 9)
    ctx = [c for c, _ in rows]
    assert sorted(set(ctx)) == list(range(8)), 'expected the 8 texts c00..c07'
    sites = [f'layer {l}' for l in range(L)]
    out = dict(id='lm-depth', hash='#', href=VIEWER, method='modes', K=K, ref='pythia', sites=sites, n=N, q=32000,
               scale=float(scale), fixed=False, axes=['coordinate 1', 'coordinate 2'],
               source='site/primer/lm_view.py from TransformerModes dd/ (d08, t*, Procrustes k = 16 onto Pythia-1b)',
               labels=ctx, classes=TEXTS, subsets=[texts[f'c{i:02d}']['subset'] for i in range(8)], palette='set',
               frame=np.rint(frame / scale).astype(int).tolist(), aspect=1.6, dot=2.6, thumb=False,
               where=[f'layer {l} of {L - 1}' for l in range(L)],
               nets=[dict(id=m, label=name, sub=sub, nsites=L, resid=None, pos=sites) for m, name, sub in MODELS])
    (OUT / 'lm-depth.bin.gz').write_bytes(blob)
    (OUT / 'lm-depth.json').write_text(json.dumps(out))
    print(f'wrote {OUT}/lm-depth.* ({len(blob) // 1024} kB)')


if __name__ == '__main__':
    main()
