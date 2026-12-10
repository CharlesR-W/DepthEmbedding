"""Talk slide t-graph: the paired animation (graph at layer l | embedding at layer l) for ResNet-20 seed 0.

Inputs:
  CHECKPOINT   runs/resnet20-relu-seed0/checkpoints/step_64000.pt on the Modal volume cm-cifar-coherent
               (fetch: modal volume get cm-cifar-coherent runs/resnet20-relu-seed0/checkpoints/step_64000.pt <dir>)
  CIFAR10      cifar-10-batches-py/test_batch (any local copy; the probe indexes the CIFAR-10 test set)
  upstream/spectral_align/metadata/probe.npz    the 2,000 probe images (idx, labels; labels = site/d/labels.bin)
  site/assets/primer/views/depth-modes.{json,bin.gz}   embedding coordinates 1 and 2 per layer (net r20s0)
The network is zoo.models.ResNet20 (ModelZoo, CIFAR-10 mean/std); sites stem, b1..b9, pool, logits.

A subsample of SUB images (PER images from each of NCLS classes, the classes that sit furthest apart in coordinates
1-2 at the logits) is drawn. At every site: activations of all 2,000 images, centred on their mean over the 2,000 and
normalised, k-NN graph among the subsample in cosine distance (k = K), symmetrised (either nominates), symmetric
Sinkhorn P = DKD; the edge weight shown is P_ij / max P at that site. Node positions: spring layout of the last
three sites' graphs (fixed for the whole animation). Embedding positions: depth-modes coordinates 1, 2 divided by
the 99th-percentile radius of the 2,000 images at that site (the player's per-layer zoom).

Output: site/assets/talk/supra-anim.json
Run: uv run --with torch --with numpy --with scipy --with networkx python site/primer/supra_anim.py CHECKPOINT CIFARDIR
"""
from __future__ import annotations

import gzip
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ZOO = Path.home() / 'Programming/ModelZoo/src'
OUT = ROOT / 'site/assets/talk/supra-anim.json'
NCLS, PER, K, NTRACK = 5, 30, 5, 3
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


def activations(ckpt, cifar, idx):
    import torch
    sys.path.insert(0, str(ZOO))
    from zoo.models import ResNet20
    model = ResNet20()
    state = torch.load(ckpt, map_location='cpu', weights_only=False)
    for key in ('model', 'state_dict', 'model_state'):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
            break
    model.load_state_dict({k.removeprefix('module.').removeprefix('_orig_mod.'): v for k, v in state.items()})
    model.eval()
    with open(Path(cifar) / 'test_batch', 'rb') as f:
        batch = pickle.load(f, encoding='bytes')
    x = torch.tensor(batch[b'data'][idx].reshape(-1, 3, 32, 32), dtype=torch.float32) / 255.0
    x = (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
    acts = []
    with torch.no_grad():
        h = model.act(model.bn1(model.conv1(x)))
        acts.append(h)
        for block in model.blocks:
            h = block(h)
            acts.append(h)
        pool = h.mean((2, 3))
        logits = model.fc(pool)
        acts += [pool, logits]
    labels_cifar = np.asarray(batch[b'labels'])[idx]
    return [a.reshape(len(idx), -1).double().numpy() for a in acts], logits.argmax(1).numpy(), labels_cifar


def sinkhorn(Kmat, iters=500):
    d = np.ones(len(Kmat))
    for _ in range(iters):
        d = np.sqrt(d / (Kmat @ d))
    return d[:, None] * Kmat * d[None, :]


def main():
    ckpt, cifar = sys.argv[1], sys.argv[2]
    probe = np.load(ROOT / 'upstream/spectral_align/metadata/probe.npz')
    pidx, labels = probe['idx'], probe['labels'].astype(int)
    assert np.array_equal(labels, np.frombuffer((ROOT / 'build/site/d/labels.bin').read_bytes(), np.uint8))

    meta = json.loads((ROOT / 'site/assets/primer/views/depth-modes.json').read_text())
    La, N = len(meta['sites']), meta['n']
    raw = np.frombuffer(gzip.decompress((ROOT / 'site/assets/primer/views/depth-modes.bin.gz').read_bytes()), '<i2')
    emb = raw.reshape(len(meta['nets']), La, N, 2)[0].astype(np.float64)
    assert meta['nets'][0]['id'] == 'r20s0'
    emb /= np.quantile(np.hypot(emb[..., 0], emb[..., 1]), 0.99, axis=1)[:, None, None]

    # classes furthest apart in coordinates 1-2 at the logits (greedy max-min on class centroids)
    cent = np.array([emb[-1, labels == c].mean(0) for c in range(10)])
    chosen = [int(np.argmax(np.linalg.norm(cent, axis=1)))]
    while len(chosen) < NCLS:
        dmin = np.min([np.linalg.norm(cent - cent[c], axis=1) for c in chosen], axis=0)
        dmin[chosen] = -1
        chosen.append(int(np.argmax(dmin)))
    rng = np.random.default_rng(0)
    sub = np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == c), PER, replace=False) for c in sorted(chosen)]))
    n = len(sub)

    acts, pred, lab_c = activations(ckpt, cifar, pidx)
    assert np.array_equal(lab_c, labels), 'probe labels differ from CIFAR-10 test labels'
    print(f'accuracy on the 2,000 probe images: {(pred == labels).mean():.4f}')

    E, W = {}, []
    for a in acts:
        u = a - a.mean(0)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        u = u[sub]
        dist = 1 - u @ u.T
        np.fill_diagonal(dist, np.inf)
        nn = np.argsort(dist, axis=1)[:, :K]
        Km = np.zeros((n, n))
        Km[np.repeat(np.arange(n), K), nn.ravel()] = 1
        Km = np.maximum(Km, Km.T)
        P = sinkhorn(Km)
        P /= P.max()
        W.append(P)
        for i, j in zip(*np.nonzero(np.triu(Km))):
            E.setdefault((int(i), int(j)), len(E))
    edges = sorted(E)
    w = [[int(round(100 * P[i, j])) for i, j in edges] for P in W]

    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(n))
    late = sum(W[-3:])
    for i, j in zip(*np.nonzero(np.triu(late))):
        G.add_edge(int(i), int(j), weight=float(late[i, j]))
    pos = nx.spring_layout(G, seed=1, iterations=300, k=1.6 / np.sqrt(n))
    xy = np.array([pos[i] for i in range(n)])
    xy -= xy.min(0)
    xy /= xy.max()
    xy = xy * 0.9 + 0.05

    within = [sum(1 for (i, j), x in zip(edges, row) if x and labels[sub[i]] == labels[sub[j]]) / max(1, sum(1 for x in row if x))
              for row in w]
    print('within-class share of edges per site:', ' '.join(f'{s}:{v:.2f}' for s, v in zip(meta['sites'], within)))

    # tracked images: one per class (three classes), a typical end point and a long path
    se = emb[:, sub]
    track = []
    for c in sorted(chosen)[:: max(1, NCLS // NTRACK)][:NTRACK]:
        m = np.flatnonzero(labels[sub] == c)
        dend = np.linalg.norm(se[-1, m] - se[-1, m].mean(0), axis=1)
        ok = m[dend <= np.median(dend)]
        travel = np.linalg.norm(se[-1, ok] - se[0, ok], axis=1)
        track.append(int(ok[np.argmax(travel)]))

    out = dict(src='ResNet-20 seed 0, CIFAR-10 probe; see site/primer/supra_anim.py', sites=meta['sites'], n=n, k=K,
               N=N, classes=sorted(chosen), lab=[int(labels[i]) for i in sub], idx=[int(i) for i in sub],
               xy=np.round(xy, 4).tolist(), edges=[list(e) for e in edges], w=w,
               emb=np.round(se, 4).tolist(), track=track, within=[round(v, 3) for v in within])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(',', ':')))
    print(f'{OUT}: {OUT.stat().st_size:,} B, {len(edges)} edges, classes {sorted(chosen)}, track {track}')


if __name__ == '__main__':
    main()
