"""k-means clusters of the Coherent Modes walks (cm_avg_{all,early,late}), for the talk's t-cm slide.

    uvx modal run sets_kmeans_modal.py            # -> data/sets/kmeans_cm.json   (about a minute)

Replays sets_modal.chi2_cm's k-means exactly (same operators from the volume, same coordinates phi = u[:, 1:48] * sigma[1:48]
of the walk without the lazy half-step, kmeans2 minit '++', best of 10 starts by retained chi2, seeds from one
np.random.default_rng(0) stream consumed in the same order: ranges all, early, late; kinds avg, prod; k = 2..16: 10 seeds,
then 5 permutations of 2,000), so the partition is the one chi2.json scores as "kmeans" for that operator.
Returns the cluster of every image for the k in KS, the 16 members nearest each cluster's centroid, and the retained chi2 (compare with chi2.json).
"""
from pathlib import Path
import json

import modal

HERE = Path(__file__).resolve().parent
KS = (8, 10, 12)
vol = modal.Volume.from_name('cm-cifar-coherent')
app = modal.App('depthembedding-sets-kmeans')
image = modal.Image.debian_slim(python_version='3.12').pip_install('numpy', 'scipy')


def _ret(p, a):
    import numpy as np
    return float(sum(((p[a == b].sum(0)) ** 2).sum() / (a == b).sum() for b in np.unique(a)) - 1)


@app.function(image=image, cpu=8, memory=24576, timeout=1800, retries=0, volumes={'/out': vol})
def kmeans_cm():
    import numpy as np
    from scipy.cluster.vq import kmeans2
    vol.reload()
    ms = np.stack([np.array(np.load(f'/out/work/r20s0b/operators_64000_{si}.npy', mmap_mode='r')[0], dtype=np.float64) for si in range(12)])
    rng = np.random.default_rng(0)
    out = {}
    for name, (a_, b_) in dict(all=(0, 12), early=(0, 6), late=(6, 12)).items():
        for kind in ('avg', 'prod'):
            if kind == 'avg':
                p = 2 * ms[a_:b_].mean(0) - np.eye(ms.shape[1])
                ev, u = np.linalg.eigh((p + p.T) / 2); u = u[:, ::-1]; sv = np.abs(ev[::-1])
                u = u * np.sign(u.sum(0) + 1e-300)
                phi = u[:, 1:48] * sv[1:48]
            for k in range(2, 17):
                seeds = [int(rng.integers(1 << 30)) for _ in range(10)]
                if kind == 'avg' and k in KS:
                    best = None
                    for sd in seeds:
                        _, lab = kmeans2(phi, k, minit='++', seed=sd)
                        if len(np.unique(lab)) < k:
                            continue
                        r0 = _ret(p, lab)
                        if best is None or r0 > best[0]:
                            best = (r0, lab)
                    lab = best[1]
                    near = []                                   # members nearest the cluster centroid in phi (typical images), 16 per cluster
                    for j in range(k):
                        idx = np.where(lab == j)[0]
                        d2 = ((phi[idx] - phi[idx].mean(0)) ** 2).sum(1)
                        near.append([int(i) for i in idx[np.argsort(d2)[:16]]])
                    out.setdefault(name, {})[k] = dict(retained=round(best[0], 5), labels=[int(x) for x in lab], nearest=near)
                for _ in range(5):
                    rng.permutation(2000)
    return out


@app.local_entrypoint()
def main():
    out = kmeans_cm.remote()
    (HERE / 'data/sets/kmeans_cm.json').write_text(json.dumps(out))
    print({n: {k: v['retained'] for k, v in d.items()} for n, d in out.items()})
