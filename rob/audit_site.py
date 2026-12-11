"""Basis-change counterexamples, using the site's stored X3 modes and actual SEBA solver.
Run: OMP_NUM_THREADS=1 uv run --with numpy --with scipy --with torch python rob/audit_site.py
"""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "site/xsite")]
from opdata import read_array


def orth(x):
    return np.linalg.qr(x, mode="reduced")[0]


def pair_energy(u):
    w = (u * u).sum(0)
    return np.partition(w, -2, axis=0)[-2:].sum(0) / w.sum(0)


def gram_distance(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    pa, pb = a @ a.T, b @ b.T
    return np.linalg.norm(pa - pb) ** 2 / (np.linalg.norm(pa) ** 2 + np.linalg.norm(pb) ** 2)


def examples():
    rng = np.random.default_rng(50)
    d = ROOT / "data/sitex/ops/r20s0-c10-ea100"
    op = json.loads((d / "op.json").read_text())
    u = read_array(d, op["kinds"]["joint"]).astype(float)[..., :16]
    q = orth(rng.normal(size=(16, 16)))
    ur = u @ q
    out = {
        "X3_mode16_top2": [pair_energy(x)[-1] for x in [u, ur]],
        "X3_largest_row_energy_change": abs((u * u).sum(2) - (ur * ur).sum(2)).max(),
    }
    a = np.diag([1.0, 2.0])
    b = np.diag([2.0, 1.0])
    rot = orth(np.array([[1.0, 1.0], [1.0, -1.0]]))
    out["same_range_talk_distance"] = gram_distance(a, b)
    out["same_range_true_distance"] = gram_distance(orth(a), orth(b))
    out["intersecting_coord_cells"] = [np.abs(x).tolist() for x in [np.eye(2), rot]]
    x = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]) * [1.0, 3.0]
    e = np.array([[1.0, 0.0]])
    out["one_error_diagonal_standardization"] = [
        float(np.mean((err / ref.std(0)) ** 2)) for err, ref in [(e, x), (e @ rot, x @ rot)]
    ]
    out["coordinate_identity_residual"] = [
        float(np.linalg.norm(x - y) ** 2 / np.linalg.norm(x) ** 2) for y in (x, x @ rot)
    ]
    out["linear_half_sample_equivariance_error"] = float(
        np.linalg.norm((0.5 * x[1] + 0.5 * x[2]) @ rot - 0.5 * ((x @ rot)[1] + (x @ rot)[2]))
    )
    # JS scalar harmonic-mean slope limiter, embedding.js:317. Only the t=.5 midpoint is needed.
    knots = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0], [2.0, 2.0]])

    def midpoint(p):
        left, centre, right = np.diff(p, axis=0)

        def slope(a, b):
            return np.divide(2 * a * b, a + b, out=np.zeros_like(a), where=a * b > 0)

        return 0.5 * (p[1] + p[2]) + 0.125 * (slope(left, centre) - slope(centre, right))

    out["cubic_half_sample_equivariance_error"] = float(
        np.linalg.norm(midpoint(knots) @ rot - midpoint(knots @ rot))
    )
    # Actual solver, same constant direction and same nonconstant subspace.
    import torch
    from seba import seba

    torch.set_num_threads(1)
    rng = np.random.default_rng(7)
    z = rng.normal(size=(64, 4))
    z[:, 0] = 1.0
    z = orth(z)
    r = np.eye(4)
    r[1:, 1:] = orth(rng.normal(size=(3, 3)))
    s, t = [seba(torch.tensor(v), 4).numpy() for v in (z, z @ r)]
    aa = s.argmax(1)
    bb = t.argmax(1)
    co = np.bincount(aa * 4 + bb, minlength=16).reshape(4, 4)
    ia, ib = linear_sum_assignment(-co)
    out["SEBA_changed_rows_after_best_label_permutation"] = int(len(z) - co[ia, ib].sum())
    out["SEBA_max_weight_change_after_label_match"] = float(np.abs(s[:, ia] - t[:, ib]).max())
    return out


if __name__ == "__main__":
    print(json.dumps(examples(), indent=2))
