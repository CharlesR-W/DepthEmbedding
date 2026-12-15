"""Centroid-patching numbers for the cluster explorer: cg/results/pooled.json -> cx/data/cg.js (window.CG).

Per method and layer (b1..b9), target 32 clusters, pooled over 2 seeds x 2 fit/score splits:
  kl    median over images of KL(p_original || p_patched) in nats, activation fully replaced by its cluster mean (alpha = 1)
  kept  share of images whose top-1 prediction is unchanged
avgwalk = clusters of the average of the walks at layers l-2..l (a three-layer Coherent Modes bracket, not all 12 layers).

    python3 cx/prep_cg.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P = json.loads((ROOT / 'cg/results/pooled.json').read_text())['pooled']
LAYERS = [f'b{i}' for i in range(1, 10)]
METHODS = ['td_pairs', 'persite', 'avgwalk', 'sph', 'rand']
r4 = lambda d: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}
out = dict(what='Centroid patching, ResNet-20 CIFAR-10, 2 seeds x 2 fit/score splits; target 32 clusters; from cg/results/pooled.json',
           layers=LAYERS, k=32,
           methods={m: [dict(kl=r4(P[l]['32'][m]['raw']['kl_a1']), kept=r4(P[l]['32'][m]['raw']['kept_a1'])) for l in LAYERS] for m in METHODS})
(ROOT / 'cx/data/cg.js').write_text('window.CG = ' + json.dumps(out, separators=(',', ':')) + ';\n')
print({m: [o['kl']['mean'] for o in out['methods'][m]] for m in METHODS})
