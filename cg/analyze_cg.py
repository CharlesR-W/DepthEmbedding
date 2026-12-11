"""Local summary of the centroid-patching units (cg/SPEC.md).

    uv run --with modal python cg/modal_cg.py fetch cg/units cg/out/units
    uv run --with numpy python cg/analyze_cg.py [cg/out/units] [cg/out/summary.json]

Per unit (net, fit-eval, site), target and method, for both centroid variants (raw, resc):
  kl_a1, kept_a1, disp_a1      median KL at alpha = 1, share of top-1 kept, median displacement / D_l
  *_by_alpha                   the same at every alpha
  kept_med, kl_med, disp_med   the medoid (a real fit member) patched in
  vs_<ref>                     paired, displacement-matched comparison with method <ref> (rand; ref = the unit's
                               reference partition, td_pairs or persite at the stem; sph; ball): per eval image, both
                               alpha curves (log KL linear in displacement d between alpha points) are evaluated at
                               N_GRID displacements spanning the overlap of their d ranges; the mean difference
                               log KL - log KL_ref (antisymmetric).  Reported: mean over images with a 95% bootstrap
                               interval over images (conditional on the fitted partitions and the random draw), the
                               share of images below 0 (method gentler), coverage.
  defect                       per later site m: median delta over sets, and at equal radius and size the offset of
                               log delta_m = a + b log radius + c log size + offset(method) (least squares, pooled over
                               methods) relative to rand and to the reference, as a ratio exp(diff), with a 95%
                               bootstrap interval over sets (resampled within method; ball sets overlap, so their interval is too narrow).
                               Pooled defect uses the raw mean (DEFECT_VARIANT): rescaling changes the norm, so the
                               rescaled defect is non-zero even where the suffix is affine.
td_full_src comes from a separate pass (cg/out/units_src), merged per unit.
Pooled (summary['pooled'][site][target][method][variant]): the replicate-level means of vs_rand and vs_ref and kept_a1
over the four replicates (2 seeds x 2 disjoint splits): mean, min, max, number of replicates with CI excluding 0 on
each side.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

METHODS = ['td_pairs', 'td_traj', 'td_site', 'td_full', 'td_full_src', 'persite', 'avgwalk', 'sph', 'pca', 'sc_act', 'sc_grad',
           'ball', 'pixball', 'logit', 'class', 'rand']
VARIANTS = ['raw', 'resc']
FLOOR = 1e-9
N_BOOT = 1000
N_BOOT_DEFECT = 200
N_GRID = 7
DEFECT_VARIANT = 'raw'      # the commutation defect is reported for the plain mean (rescaling changes the norm)


def _curve_at(x, unit, lk, alphas):
    """log KL of one method's alpha curve at displacement x (n,), per image; unit = displacement per unit alpha."""
    f = x / np.maximum(unit, 1e-30)
    j = np.clip(np.searchsorted(alphas, f) - 1, 0, len(alphas) - 2)
    w = np.clip((f - alphas[j]) / (alphas[j + 1] - alphas[j]), 0, 1)
    cols = np.arange(len(x))
    return (1 - w) * lk[j, cols] + w * lk[j + 1, cols]


def per_image(z, pre, m, ref, v, n_grid=N_GRID):
    """Per-image displacement-matched log KL ratio of method m to ref: both alpha curves (log KL linear in
    displacement between alpha points) evaluated on a shared grid of n_grid displacements spanning the overlap of the
    two curves' ranges, mean difference (antisymmetric in m and ref); nan where the ranges do not overlap."""
    alphas = z['alphas']
    um = z[f'{pre}patch_{m}_disp'][v][-1] / alphas[-1]
    ur = z[f'{pre}patch_{ref}_disp'][v][-1] / alphas[-1]
    lm = np.log(np.maximum(z[f'{pre}patch_{m}_kl'][v], FLOOR))
    lr = np.log(np.maximum(z[f'{pre}patch_{ref}_kl'][v], FLOOR))
    lo = np.maximum(alphas[0] * um, alphas[0] * ur)
    hi = np.minimum(alphas[-1] * um, alphas[-1] * ur)
    ok = (hi >= lo) & (um > 0) & (ur > 0)
    acc = np.zeros(len(um))
    for g in range(n_grid):
        x = lo + (hi - lo) * g / (n_grid - 1)
        acc += _curve_at(x, um, lm, alphas) - _curve_at(x, ur, lr, alphas)
    return np.where(ok, acc / n_grid, np.nan)


def paired(z, pre, m, ref, v, rng):
    per = per_image(z, pre, m, ref, v)
    ok = np.isfinite(per)
    p = per[ok]
    if len(p) < 10:
        return dict(n=int(len(p)), coverage=float(ok.mean()))
    boots = p[rng.integers(0, len(p), (N_BOOT, len(p)))].mean(1)
    return dict(mean=float(p.mean()), lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)),
                below=float((p < 0).mean()), coverage=float(ok.mean()), n=int(len(p)))


def defect_fit(z, pre, v, methods, ref, rng):
    sites = [str(s) for s in z[pre + 'sites_after']]
    out = []
    methods = [m for m in methods if f'{pre}defect_{m}_delta' in z]
    for mi, s in enumerate(sites):
        rows = {m: (np.log(np.maximum(z[f'{pre}defect_{m}_delta'][v, :, mi], FLOOR)),
                    np.log(z[f'{pre}defect_{m}_radius']), np.log(z[f'{pre}defect_{m}_size'])) for m in methods}

        def fit(sel):
            y = np.concatenate([rows[m][0][sel[m]] for m in methods])
            X = np.column_stack([np.concatenate([rows[m][1][sel[m]] for m in methods]),
                                 np.concatenate([rows[m][2][sel[m]] for m in methods])] +
                                [np.concatenate([np.full(len(sel[q]), float(q == m)) for q in methods])
                                 for m in methods])
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            return coef[:2], dict(zip(methods, coef[2:]))

        slopes, off = fit({m: np.arange(len(rows[m][0])) for m in methods})
        rec = dict(site=s, slope_radius=float(slopes[0]), slope_size=float(slopes[1]),
                   median={m: float(np.exp(np.median(rows[m][0]))) for m in methods},
                   vs_rand={m: float(np.exp(off[m] - off['rand'])) for m in methods},
                   vs_ref={m: float(np.exp(off[m] - off[ref])) for m in methods})
        if s in ('logits', sites[0]):
            bs = [fit({m: rng.integers(0, len(rows[m][0]), len(rows[m][0])) for m in methods})[1]
                  for _ in range(N_BOOT_DEFECT)]
            for key, r0 in (('vs_rand', 'rand'), ('vs_ref', ref)):
                rec[key + '_ci'] = {m: [float(np.exp(np.percentile([b[m] - b[r0] for b in bs], q))) for q in (2.5, 97.5)]
                                    for m in methods}
        out.append(rec)
    return out


def load_unit(path, src_root):
    """The unit's arrays, with the td_full_src arrays of the separate 'src' pass merged in (checked to share the
    reference partition)."""
    z = dict(np.load(path))
    q = src_root / Path(*path.parts[-3:])
    if q.exists():
        zs = np.load(q)
        for t in z['targets']:
            pre = f't{t}_'
            assert np.array_equal(zs[f'{pre}labE_td_pairs'], z[f'{pre}labE_td_pairs']), (path, t)
            for k in zs.files:
                if k.startswith(pre) and 'td_full_src' in k:
                    z[k] = zs[k]
    return z


def summarise(path, info, src_root):
    z = load_unit(path, src_root)
    rng = np.random.default_rng(0)
    res = {}
    for t in z['targets']:
        pre = f't{t}_'
        ti = info['targets'][str(int(t))]
        ref = ti.get('ref', 'td_pairs')
        methods = [m for m in METHODS if f'{pre}patch_{m}_kl' in z]
        tr = dict(k_l=int(ti['k_l']), ref=ref, n_clusters=ti.get('n_clusters'), methods={})
        for m in methods:
            row = {}
            for vi, v in enumerate(VARIANTS):
                kl, kept, disp = (z[f'{pre}patch_{m}_{k}'][vi] for k in ('kl', 'kept', 'disp'))
                row[v] = dict(kl_a1=float(np.median(kl[-1])), kept_a1=float(kept[-1].mean()),
                              disp_a1=float(np.median(disp[-1])),
                              kl_by_alpha=[float(np.median(k)) for k in kl], kept_by_alpha=[float(k.mean()) for k in kept],
                              disp_by_alpha=[float(np.median(d)) for d in disp],
                              **{f'vs_{r}': paired(z, pre, m, rr, vi, rng)
                                 for r, rr in (('rand', 'rand'), ('ref', ref), ('sph', 'sph'), ('ball', 'ball'))
                                 if rr != m and f'{pre}patch_{rr}_kl' in z})
            row['kept_med'] = float(z[f'{pre}patch_{m}_kept_med'].mean())
            row['kl_med'] = float(np.median(z[f'{pre}patch_{m}_kl_med']))
            row['disp_med'] = float(np.median(z[f'{pre}patch_{m}_disp_med']))
            row['size_median'] = float(np.median(z[f'{pre}patch_{m}_size']))
            if f'{pre}defect_{m}_radius' in z:
                row['radius_median'] = float(np.median(z[f'{pre}defect_{m}_radius']))
                row['n_sets'] = int(len(z[f'{pre}defect_{m}_size']))
                row['purity_median'] = float(np.median(z[f'{pre}defect_{m}_purity']))
            tr['methods'][m] = row
        tr['defect'] = {v: defect_fit(z, pre, vi, methods, ref, rng) for vi, v in enumerate(VARIANTS)}
        res[str(int(t))] = tr
    return res


def pool(units):
    """units: {(net, split, site): summary}.  Replicate-level aggregation per site/target/method/variant."""
    out = {}
    for (net, split, site), s in units.items():
        for t, tr in s.items():
            for m, row in tr['methods'].items():
                for v in VARIANTS:
                    slot = out.setdefault(site, {}).setdefault(t, {}).setdefault(m, {}).setdefault(v, {})
                    slot.setdefault('kept_a1', []).append(row[v]['kept_a1'])
                    slot.setdefault('kl_a1', []).append(row[v]['kl_a1'])
                    slot.setdefault('disp_a1', []).append(row[v]['disp_a1'])
                    for r in ('rand', 'ref', 'sph', 'ball'):
                        c = row[v].get(f'vs_{r}')
                        if c and 'mean' in c:
                            slot.setdefault(f'vs_{r}', []).append((c['mean'], c['lo'], c['hi']))
                slot0 = out[site][t][m]
                slot0.setdefault('k_l', []).append(tr['k_l'])
                slot0.setdefault('ref', tr['ref'])
                d = {x['site']: x for x in tr['defect'][DEFECT_VARIANT]}
                if 'logits' in d:
                    slot0.setdefault('defect_logits_vs_rand', []).append(d['logits']['vs_rand'].get(m))
                    slot0.setdefault('defect_logits_vs_ref', []).append(d['logits']['vs_ref'].get(m))
    fin = {}
    for site, a in out.items():
        for t, b in a.items():
            for m, c in b.items():
                rec = dict(ref=c['ref'], k_l=c['k_l'])
                for key in ('defect_logits_vs_rand', 'defect_logits_vs_ref'):
                    if key in c and all(x is not None for x in c[key]):
                        g = np.exp(np.mean(np.log(c[key])))
                        rec[key] = dict(geomean=float(g), min=float(min(c[key])), max=float(max(c[key])), n=len(c[key]))
                for v in VARIANTS:
                    e = c[v]
                    r = {k: dict(mean=float(np.mean(e[k])), min=float(np.min(e[k])), max=float(np.max(e[k])), n=len(e[k]))
                         for k in ('kept_a1', 'kl_a1', 'disp_a1')}
                    for rr in ('rand', 'ref', 'sph', 'ball'):
                        if f'vs_{rr}' in e:
                            arr = np.array(e[f'vs_{rr}'])
                            r[f'vs_{rr}'] = dict(mean=float(arr[:, 0].mean()), min=float(arr[:, 0].min()),
                                                 max=float(arr[:, 0].max()), n=len(arr),
                                                 n_below=int((arr[:, 2] < 0).sum()), n_above=int((arr[:, 1] > 0).sum()))
                    rec[v] = r
                fin.setdefault(site, {}).setdefault(t, {})[m] = rec
    return fin


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else 'cg/out/units')
    dest = Path(sys.argv[2] if len(sys.argv) > 2 else 'cg/out/summary.json')
    src_root = root.parent / (root.name + '_src')
    units, out = {}, {}
    paths = sorted(root.glob('*/*/*.npz'))
    infos = [json.loads(p.with_suffix('.json').read_text()) for p in paths]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor() as ex:
        sums = list(ex.map(summarise, paths, infos, [src_root] * len(paths)))
    for p, info, s in zip(paths, infos, sums):
        net, fe, site = p.parts[-3], p.parts[-2], p.stem
        units[(net, fe, site)] = s
        out.setdefault('units', {}).setdefault(net, {}).setdefault(fe, {})[site] = dict(info=info['info'], targets=s)
    out['pooled'] = pool(units)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
