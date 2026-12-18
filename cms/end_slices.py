"""Are the symmetric chain's end slices smoothed copies of their neighbours?

The chain solves A f = lambda B f with A[l+1, l] = Q_l = M_{l+1}^{1/2} M_l^{1/2} and B = diag(d), d = (1, 2, ..., 2, 1).
Its first and last block rows read (d = 1 there)
    f_1 = Q_1^T f_2 / lambda,        f_L = Q_{L-1} f_{L-1} / lambda,
so the stem slice and the block-9 slice are each fixed by the neighbouring slice after one walk step (half at each layer).
This checks the two identities on the stored frames (cms/out/e3.npz 'b__frames', which hold sqrt(d_l) f_l, float32)
with the walks and eigendecompositions from lib, and writes the largest relative error per network to cms/out/end_slices.json.

    uv run --with numpy --with scipy python cms/end_slices.py
"""
import json
import numpy as np
from lib import NETS, OUT, eigs, sqrt_walks

e3 = np.load(OUT / 'e3.npz')
res = {}
for i, n in enumerate(NETS):
    lam, vec = eigs(n)
    L = lam.shape[0]
    S = sqrt_walks(lam[[0, 1, L - 2, L - 1]], vec[[0, 1, L - 2, L - 1]])   # S_1, S_2, S_{L-1}, S_L
    d = np.array([1.0] + [2.0] * (L - 2) + [1.0])
    f = e3['b__frames'][i].astype(np.float64) / np.sqrt(d)[:, None, None]   # back to f_l
    w = e3[f'{n}__b__vals'].astype(np.float64)
    first = (S[0] @ (S[1] @ f[1])) / w                                       # Q_1^T f_2 / lambda
    last = (S[3] @ (S[2] @ f[L - 2])) / w                                    # Q_{L-1} f_{L-1} / lambda
    rel = lambda a, b: float((np.linalg.norm(a - b, axis=0) / np.linalg.norm(b, axis=0)).max())
    res[n] = dict(stem=rel(first, f[0]), block9=rel(last, f[L - 1]), vals=[float(x) for x in w])
    print(n, 'stem %.1e  block 9 %.1e' % (res[n]['stem'], res[n]['block9']), flush=True)
(OUT / 'end_slices.json').write_text(json.dumps(res, indent=1))
