"""E1 K-sweep: is the optimal-weight embedding's instability at K = 16 explained by a small eigenvalue gap?

For K in KS, per network: H_l = L_l / (mean of first K nontrivial eigenvalues of L_l), w* = argmax F_K
(lib.maximise_F), the optimal frame and the uniform-weight frame (w_l = 1/10), the gap lambda_{K+1} - lambda_K
of each weighted operator, and the projector distance D from the reference network (lib.dist_curves).
Also the plain mean frame: lowest K nontrivial eigenvectors of (1/L) sum_l L_l = I - mean_l M_l (no per-layer
scaling), the simultaneous operator of CoherentModes THEORY.md 4.1 / explore/cifar_coherent SPEC.md.
Same construction as run.py e1; K = 1 and 16 reproduce e1.npz.

    uv run --with numpy --with scipy python cms/avg_ksweep.py        (from the DepthEmbedding root)
writes cms/out/avg_ksweep.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import NETS, OUT, SITES, avg_eval, dist_curves, eigs, maximise_F, walks  # noqa: E402

KS = [1, 2, 4, 8, 16]
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)


def main():
    L = len(SITES)
    res = {k: dict(w_opt={}, gap_opt={}, gap_uniform={}, gap_plain={}, lower={}, upper_thm11={}, uniform_FK_over_K={}) for k in KS}
    frames = {k: ({}, {}, {}) for k in KS}
    for n in NETS:
        ms = walks(n); lam, _ = eigs(n, ms)
        lap = np.eye(ms.shape[1])[None] - ms
        del ms
        plain = {k: avg_eval(lap, np.full(L, 1 / L), k) for k in KS}
        for k in KS:
            scale = (1 - lam[:, 1:1 + k]).mean(1)
            Hs = lap / scale[:, None, None]
            w, e, U, hist = maximise_F(Hs, k, log=lambda *a: log(n, *a))
            u = avg_eval(Hs, np.full(L, 1 / L), k)
            r = res[k]
            r['w_opt'][n] = np.round(w, 4).tolist(); r['gap_opt'][n] = e['gap']; r['gap_uniform'][n] = u['gap']; r['gap_plain'][n] = plain[k]['gap']
            r['lower'][n] = e['F'] / k; r['upper_thm11'][n] = float(e['g'].max() / k); r['uniform_FK_over_K'][n] = u['F'] / k
            frames[k][0][n] = e['Psi'][None]; frames[k][1][n] = u['Psi'][None]; frames[k][2][n] = plain[k]['Psi'][None]
            log(n, f'k={k} gap opt={e["gap"]:.3e} uniform={u["gap"]:.3e}')
            del Hs
        del lap
    for k in KS:
        res[k]['D_opt'] = {m: float(v[0]) for m, v in dist_curves(frames[k][0]).items()}
        res[k]['D_uniform'] = {m: float(v[0]) for m, v in dist_curves(frames[k][1]).items()}
        log(f'k={k} D opt', {m: round(v, 3) for m, v in res[k]['D_opt'].items()})
        res[k]['D_plain'] = {m: float(v[0]) for m, v in dist_curves(frames[k][2]).items()}
        log(f'k={k} D plain', {m: round(v, 3) for m, v in res[k]['D_plain'].items()})
        log(f'k={k} D uni', {m: round(v, 3) for m, v in res[k]['D_uniform'].items()})
    out = dict(Ks=KS, nets=NETS, ref=NETS[0], layers=SITES,
               note='per K: w* (opt), uniform w = 1/L on H_l, plain = uniform on L_l unscaled; gap = lambda_{K+1} - lambda_K of sum_l w_l H_l; '
                    'D = projector distance of the K-dim frame from the reference network (lib.proj_dist)',
               **{f'K{k}': res[k] for k in KS})
    (OUT / 'avg_ksweep.json').write_text(json.dumps(out, indent=1))
    log('wrote', OUT / 'avg_ksweep.json')


if __name__ == '__main__':
    main()
