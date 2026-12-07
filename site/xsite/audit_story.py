"""Numerical primitives shared by the two training-goal story audits."""
import gzip
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist


def halves(labels, seed):
    n = len(labels)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    within = np.arange(n)
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        within[rows] = rng.permutation(rows)
    h = rng.permutation(n)
    return perm, within, np.sort(h[:n // 2]), np.sort(h[n // 2:])


def score_turned(a, b, turn, score):
    a, b = a[:, score], b[:, score] @ turn
    return np.einsum('lnk,lnk->l', a, b) / (
        np.linalg.norm(a, axis=(1, 2)) * np.linalg.norm(b, axis=(1, 2)))


def share(a, b, fit, score):
    # Learn a single Procrustes turn across layers on the fit half only.
    k = a.shape[-1]
    normal = b[:, fit].reshape(-1, k).T @ a[:, fit].reshape(-1, k)
    left, _, right = np.linalg.svd(normal)
    turn = left @ right
    return turn, score_turned(a, b, turn, score)


def nn5(x):
    # argmin takes the first column on ties. Remove each winner and repeat;
    # no need to sort all 2,000 candidates to keep just the first five.
    d = cdist(x, x, 'sqeuclidean')
    np.fill_diagonal(d, np.inf)
    rows = np.arange(len(x))
    nearest = np.empty((len(x), 5), dtype=np.intp)
    for j in range(5):
        best = d.argmin(axis=1)
        nearest[:, j] = best
        d[rows, best] = np.inf
    return nearest


def load_package(meta_path):
    path = Path(meta_path)
    meta = json.loads(path.read_text(encoding='utf-8'))
    joint = meta['kinds']['joint']
    if joint['dtype'] != 'i16':
        raise ValueError(f'{path}: expected i16 coordinates')
    with gzip.open(path.with_name(joint['file']), 'rb') as f:
        coordinates = np.frombuffer(f.read(), dtype='<i2').reshape(joint['shape'])
    scale = np.asarray(joint['scale'], dtype=np.float64)
    if scale.shape != (coordinates.shape[0], coordinates.shape[-1]) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError(f'{path}: invalid package scale')
    norms = np.asarray(meta['site_norm']['joint'], dtype=np.float64)
    if norms.shape != (coordinates.shape[0],) or not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError(f'{path}: invalid browser normalization')
    return coordinates * scale[:, None, :]


def rounded(value, places):
    """Round once from the unrounded binary value, including negative ties."""
    number = Decimal(float(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    return format(number, 'f').replace('-', '−')


def judge_story(actual, record, places, *, percent=False, group=False, raw_atol=None):
    def fmt(value):
        if group:
            return f'{int(value):,}'.replace('-', '−')
        return rounded(value * 100 if percent else value, places) + ('%' if percent else '')

    def raw_ok(calc, stored):
        tol = (0 if group or isinstance(calc, int) else 1e-7) if raw_atol is None else raw_atol
        return type(stored) in (int, float) and math.isfinite(calc) and math.isfinite(stored) and abs(calc - stored) <= tol

    def fmt_range(lo, hi):
        lo, hi = fmt(lo), fmt(hi)
        return lo if lo == hi else f'{lo}–{hi}'

    if isinstance(actual, tuple):
        lo, hi = actual
        expected = fmt_range(lo, hi)
        stored = record.get('lo'), record.get('hi')
        matches = (lo <= hi and raw_ok(lo, stored[0]) and raw_ok(hi, stored[1])
                   and stored[0] <= stored[1] and fmt_range(*stored) == record['value'] == expected)
    else:
        expected = fmt(actual)
        stored = record['value']
        matches = raw_ok(actual, stored) and fmt(stored) == expected
    ok = matches and record['text'] == expected
    reason = 'exact story rendering and raw-value replay'
    if not ok:
        reason = f'expected {expected!r}; stored value {stored!r}'
        if isinstance(actual, tuple):
            reason += f'; stored range label {record["value"]!r}'
    return ok, reason


def agree_figure(add, key, actual, stored, tier, *paths, atol=1e-7):
    """One row per semantic field, comparing every element, not only its mean."""
    a, b = np.asarray(actual), np.asarray(stored)
    label = f'all values match (atol={atol:g})'
    if a.shape != b.shape:
        result = f'expected shape {a.shape}, found {b.shape}'
    elif b.dtype.kind not in 'iuf' or not np.isfinite(a).all() or not np.isfinite(b).all():
        result = 'non-numeric/non-finite figure value'
    else:
        delta = abs(a.astype(float) - b.astype(float))
        max_delta = delta.max(initial=0.)
        label = f'max |Δ|={max_delta:.3g} (limit {atol:g})'
        result = True
        if max_delta > atol:
            i = np.unravel_index(delta.argmax(), delta.shape)
            result = f'{tuple(int(x) for x in i)}: computed {a[i]:.12g}, shipped {b[i]:.12g}, Δ={max_delta:.3g}'
    add(key, result, tier, *(str(p) for p in paths), literal=(label, True))
