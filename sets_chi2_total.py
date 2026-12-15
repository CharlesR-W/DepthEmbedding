"""Full spectrum of the through-depth supra-Laplacian at t*, for I(X;Y) of its heat kernel (the total in chi2.json).

    uv run --with numpy --with scipy python sets_chi2_total.py

L = blockdiag((I - M_l) / c_l) + t* (path Laplacian x I) on the 24,000 (layer, image) pairs (spacetime.apply_L).
P = exp(-s L) is symmetric and doubly stochastic, so I_chi2(X;Y) = |P|_F^2 - 1 = sum_i exp(-2 s lambda_i) - 1.
Writes data/sets/depth_64000_spectrum.npz (all eigenvalues per coupling factor).
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh

ROOT = Path(__file__).resolve().parent

S_HEAT = 1.0
SPEC = ROOT / 'data/sets/depth_64000_spectrum.npz'
JSON = ROOT / 'site/assets/talk/sets/chi2.json'
OPS = {0: 'supra_tstar'}                                               # coupling factor index -> operator in chi2.json


def spectrum():
    z = np.load(ROOT / 'data/sets/depth_64000.npz')
    c, tstar = z['c'].astype(np.float64), float(z['tstar'])
    ms = [np.array(np.load(ROOT / f'data/r20s0b/ops/operators_64000_{si}.npy', mmap_mode='r')[0], dtype=np.float64) for si in range(12)]
    nl, n = len(ms), ms[0].shape[0]
    out = {}
    for fi in OPS:
        a2 = tstar * float(z['factors'][fi]); start = time.time()
        L = np.zeros((nl * n, nl * n))
        idx = np.arange(n)
        for l in range(nl):
            b = slice(l * n, (l + 1) * n)
            L[b, b] = (np.eye(n) - (ms[l] + ms[l].T) / 2) / c[l]
            deg = (l > 0) + (l < nl - 1)
            L[l * n + idx, l * n + idx] += a2 * deg
            if l + 1 < nl:
                L[l * n + idx, (l + 1) * n + idx] = -a2; L[(l + 1) * n + idx, l * n + idx] = -a2
        assert np.abs(L.sum(1)).max() < 1e-8
        lam = eigvalsh(L, overwrite_a=True, check_finite=False)
        del L
        out[f'lam_{fi}'] = lam
        err = max(np.abs(lam - v).min() for v in z[f'vals_{fi}'])       # the 24 stored slice-mean-zero modes must be in the spectrum
        print(f'factor {fi} a2 {a2:.4f}: lam[:4] {lam[:4]} max {lam[-1]:.3f} stored-mode match {err:.2e} ({time.time() - start:.0f}s)', flush=True)
    np.savez_compressed(SPEC, **out)


def total(fi=0, s=S_HEAT):
    """I(X;Y) of exp(-s L) from the saved spectrum, or None when it has not been computed."""
    if not SPEC.exists(): return None
    z = np.load(SPEC)
    return float(np.exp(-2 * s * z[f'lam_{fi}']).sum() - 1) if f'lam_{fi}' in z.files else None


def patch():
    """Write the totals and retained / total into chi2.json (the supra curves had frac_total = null)."""
    doc = json.loads(JSON.read_text())
    for fi, op in OPS.items():
        T = total(fi)
        doc['operators'][op]['total'] = round(T, 4)
        for c in doc['curves']:
            if c['operator'] == op: c['frac_total'] = [round(r / T, 5) for r in c['retained']]
        print(op, 'total I(X;Y) =', round(T, 4), {c['partition']: c['frac_total'][-1] for c in doc['curves'] if c['operator'] == op and c['partition'] in ('kmeans', 'class', 'random')})
    doc['notes']['frac_total'] = FRAC_TOTAL_NOTE
    JSON.write_text(json.dumps(doc, separators=(',', ':')))


FRAC_TOTAL_NOTE = ('retained / I(X; Y), where I(X; Y) = |P|_F^2 - 1 = sum of the squared singular values after the first (operators[op].total): one divisor per '
                   'operator, the same at every k. Small because most of I(X; Y) sits in thousands of small singular values. supra_tstar: total = sum over the FULL '
                   'spectrum of L of exp(-2 s lambda) - 1 (sets_chi2_total.py; retained is still from the truncated mode list, so the ratio is a lower bound). '
                   'null for the other supra operators (total not computed).')

if __name__ == '__main__':
    if not SPEC.exists(): spectrum()
    patch()
