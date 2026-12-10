"""Talk slide t-lm: the spectral projector distance between Pythia-1b's and OLMo-1B's depth embeddings at each layer.

Same definition as the image results slides (site/primer/talk_results_curves/curves2.py):
  D_l = |A A^T - B B^T|_F^2 / (|A A^T|_F^2 + |B B^T|_F^2),
A = Pythia's embedding rows at layer l (2,048 tokens x 16 modes) divided by their Frobenius norm, B likewise for OLMo;
no rotation (D is unchanged by any rotation of either model's 16 coordinates). 0 = same, about 1 = unrelated.
Control "shuffled": B's tokens permuted at random (mean over 3 permutations, default_rng(0)), as on the image slides.

Inputs: the same TransformerModes files as lm_view.py (construction set d08, strength t*, the first 16 modes), decoded
as the viewer does, x = sign(q) (q/127)^2 scale[l][k]. The two models' rows are the same tokens: one list of 2,048
(text, position) pairs (rows.json sets.d08) shared by both, and the TransformerModes spec asserts that both tokenizers
give identical token ids for every probe text.

Output: site/assets/talk/lm_curves.json {sites, K, lines: [{id: "olmo", proj}, {id: "shuffled", proj}]}.
Run: uv run --with numpy python site/primer/lm_curves.py [--cache DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lm_view import ROOT, SET, STRENGTH, K, fetch


def proj(A, B):                     # per layer; A, B: (layers, tokens, K), each layer already Frobenius-normalised
    out = []
    for a, b in zip(A, B):
        aa, bb, ab = a.T @ a, b.T @ b, a.T @ b
        na, nb = (aa ** 2).sum(), (bb ** 2).sum()
        out.append((na + nb - 2 * (ab ** 2).sum()) / (na + nb))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', type=Path, default=Path('/var/tmp/tm_dd'))
    a = ap.parse_args()
    meta = json.loads(fetch(a.cache, 'meta.json'))
    X, cut = {}, {}
    for m in ('pythia', 'olmo'):
        j = json.loads(fetch(a.cache, f'u/{m}/{SET}/{STRENGTH}.json'))
        u = j['files']['set']
        raw = fetch(a.cache, u['path'])
        inv = meta['files'].get(u['path'])
        if inv:
            assert hashlib.sha256(raw).hexdigest() == inv['sha256'], f'{u["path"]}: hash differs from meta.json'
        q = np.frombuffer(raw, np.int8).reshape(u['shape']).astype(np.float64)
        assert not (q == -128).any(), f'{m}: withheld coordinates'
        x = (np.sign(q) * (q / 127) ** 2 * np.asarray(u['scales'], np.float64)[:, None, :])[:, :, :K]
        X[m] = x / np.linalg.norm(x, axis=(1, 2), keepdims=True)
        cut[m] = j.get('cuts_band', {}).get(str(K))
    assert X['pythia'].shape == X['olmo'].shape
    L, N, _ = X['pythia'].shape
    d = proj(X['pythia'], X['olmo'])
    rng = np.random.default_rng(0)
    sh = np.mean([proj(X['pythia'], X['olmo'][:, rng.permutation(N)]) for _ in range(3)], axis=0)
    print('cuts a band at K=16:', cut)
    print('D     ', np.round(d, 3).tolist())
    print('shuf  ', np.round(sh, 3).tolist())
    r3 = lambda v: [round(float(x), 4) for x in v]
    out = dict(sites=[f'layer {l}' for l in range(L)], K=K, set=SET, strength=STRENGTH, n=N,
               source='site/primer/lm_curves.py', cuts_band=cut,
               lines=[dict(id='olmo', proj=r3(d)), dict(id='shuffled', proj=r3(sh))])
    p = ROOT / 'site/assets/talk/lm_curves.json'
    p.write_text(json.dumps(out))
    print('wrote', p)


if __name__ == '__main__':
    main()
