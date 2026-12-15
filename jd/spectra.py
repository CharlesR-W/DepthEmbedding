"""How each method's vectors spread over a layer's own eigenvectors: |<u_{l,j}, v_k>|^2 for the first 48 own eigenvectors.
Writes jd/out/spec.npz.  Run: uv run --with numpy python -u jd/spectra.py"""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
z = np.load(ROOT / 'jd/out/jd.npz')
g, v, vm = z['g'], z['v_jd'][:, :16], z['v_mean'][:, :16]
N = g.shape[1]
sp_mean, sp_supra, sp_jd, res_jd, res_supra, res_mean = [], [], [], [], [], []
for l in range(12):
    m = np.load(ROOT / f'data/r20s0b/ops/operators_64000_{l}.npy', mmap_mode='r')[0].astype(np.float64)
    m = (m + m.T) / 2
    w, u = np.linalg.eigh(m - 1.0 / N)
    u = u[:, ::-1][:, :48]
    f = g[l][:, :16] - g[l][:, :16].mean(0); f = f / np.linalg.norm(f, axis=0)
    sp_supra.append((u.T @ f) ** 2); sp_jd.append((u.T @ v) ** 2); sp_mean.append((u.T @ vm) ** 2)
    for x, out in ((v, res_jd), (f, res_supra), (vm, res_mean)):               # eigenvector residual: 0 for an eigenvector of layer l
        lx = x - m @ x; d = (x * lx).sum(0)
        out.append(np.linalg.norm(lx - x * d, axis=0) / np.linalg.norm(lx, axis=0))
    print(l, 'mass in first 48 own: supra', sp_supra[-1].sum(0).mean().round(2), 'jd', sp_jd[-1].sum(0).mean().round(2),
          '| residual supra', res_supra[-1].mean().round(2), 'jd', res_jd[-1].mean().round(2), flush=True)
np.savez_compressed(ROOT / 'jd/out/spec.npz', supra=np.array(sp_supra), jd=np.array(sp_jd), mean=np.array(sp_mean), res_jd=np.array(res_jd), res_supra=np.array(res_supra), res_mean=np.array(res_mean))
