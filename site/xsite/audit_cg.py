"""Independent audit of the centroid-patching story page (Experiments entry `cg-patching`).

Does not import the generator. Two tiers:
  R  per-unit values recomputed here from the unit arrays (cg/out/units/<net>/<split>/<site>.npz, with the
     td_full_src arrays of cg/out/units_src merged in): output-change scores at equal distance moved, top-1 kept,
     displacement, the commutation defect, image counts; then pooled over the replicates here.
  P  values that rest on the per-unit bootstrap intervals (in how many replicates an interval excludes 0), read from
     cg/out/summary.json and pooled here.
Constants of the design are read from cg/stage_cg.py and cg/analyze_cg.py source text (tier S).
"""
import ast
import json
import math
import re
from decimal import Decimal, ROUND_HALF_UP

import numpy as np

import audit_cg_carry
from audit_story import agree_figure, rounded

ENTRY = 'cg-patching'
DOC = f'site/assets/x/{ENTRY}.json'
FRAG = f'site/content/experiments/{ENTRY}.html'
UNITS = 'cg/out/units'
UNITS_SRC = 'cg/out/units_src'
SUMMARY = 'cg/out/summary.json'
STAGE = 'cg/stage_cg.py'
ANALYZE = 'cg/analyze_cg.py'
# How the output change toward a set's average is compared at equal distance moved, as run by cg/analyze_cg.py
# for the summary in use: 'alpha' = the method's own alpha points matched into the reference's alpha curve (before
# the 2026-12-10 rerun); 'grid' = both curves on a shared grid of N_GRID distances over the overlap (after).
MATCHING = 'grid'
DEFECT_VARIANT = 0          # 0 = plain mean, 1 = rescaled; the pooled defect's variant
V = 0                       # the page plots the plain (raw) average
SITES = ('stem', *(f'b{i}' for i in range(1, 10)))
TARGET = '32'
ACT = ('td_pairs', 'td_traj', 'td_site', 'persite', 'avgwalk', 'sph', 'pca', 'sc_act', 'ball')
ALONE = ('persite', 'sph', 'pca', 'sc_act')
REF = ('td_full', 'logit', 'class')
PERCENTS = frozenset(('kept.rand.lo', 'kept.rand.hi', 'kept.rand.early.lo', 'kept.rand.early.hi', 'kept.early.lo', 'kept.early.hi', 'kept.td.l9', 'kept.td.l10',
                      'kept.full.l6', 'kept.src.l9', 'kept.own.l9')) | audit_cg_carry.PERCENTS
GROUPED = frozenset(('img.fit', 'img.eval', 'img.eval_class', 'boot.n'))

# Which line is which: the label each method must carry, in this order (main lines, then the "more" toggle).
MAIN = (('td_pairs', 'through-depth clusters (1…ℓ)'), ('persite', 'layer ℓ’s own neighbour graph'),
        ('sph', 'spherical k-means at layer ℓ'), ('sc_act', 'Michaud et al. (adapted)'),
        ('sc_grad', 'Michaud et al., grads (labels)'), ('ball', 'nearest-neighbour balls at ℓ'),
        ('td_full', 'all layers + output'), ('td_full_src', 'all layers, assigned at ℓ'),
        ('logit', 'k-means on the output scores'))
MORE = (('td_traj', 'through-depth, whole paths'), ('td_site', 'through-depth coordinates at ℓ'),
        ('avgwalk', 'average graph of layers ℓ−2…ℓ'), ('pca', 'k-means on 32 principal comps.'),
        ('pixball', 'neighbour balls in pixels'), ('class', 'class labels'))
RANDOM = ('rand', 'random sets (through-depth sizes)')


def text(value, places, pct=False):
    v = Decimal(float(value) * (100 if pct else 1)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    return (format(v if v else abs(v), 'f') + ('%' if pct else '')).replace('-', '−')


def plus(value):
    s = text(value, 2)
    return s if s.startswith('−') or set(s) <= set('0.') else '+' + s


def constants(root):
    names = {}
    for path, wanted in ((STAGE, {'VOTE_K', 'ALPHAS'}), (ANALYZE, {'N_GRID', 'N_BOOT', 'FLOOR'})):
        for stmt in ast.parse((root / path).read_text()).body:
            if isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    if isinstance(t, ast.Name) and t.id in wanted:
                        names[t.id] = ast.literal_eval(stmt.value)
    src = (root / STAGE).read_text()
    names['PCA'] = int(re.search(r'first (\d+) principal components', src)[1])
    starts = set(re.findall(r'SpectralClustering\([^)]*n_init=(\d+)', src))
    if len(starts) != 1:
        raise ValueError(f'{STAGE}: expected one SpectralClustering n_init, found {starts}')
    names['STARTS'] = int(starts.pop())
    return names


def curve(knots, values, q):
    """Piecewise-linear value per column: knots, values (4, n) with knots increasing down each column; q (n,)."""
    j = np.clip((q[None, :] > knots[1:-1]).sum(0), 0, knots.shape[0] - 2)
    cols = np.arange(q.shape[0])
    x0, x1 = knots[j, cols], knots[j + 1, cols]
    w = np.clip((q - x0) / np.where(x1 > x0, x1 - x0, 1), 0, 1)
    return values[j, cols] * (1 - w) + values[j + 1, cols] * w


def matched(z, pre, m, r, floor, n_grid, v=V):
    """Mean over scored images of ln KL(m) - ln KL(r) at equal distance moved (this page's score), or None."""
    a = z['alphas'].astype(float)
    dm, dr = z[f'{pre}patch_{m}_disp'][v].astype(float), z[f'{pre}patch_{r}_disp'][v].astype(float)
    km = np.log(np.maximum(z[f'{pre}patch_{m}_kl'][v], floor)).astype(float)
    kr = np.log(np.maximum(z[f'{pre}patch_{r}_kl'][v], floor)).astype(float)
    if MATCHING == 'alpha':
        f = dm / dr[-1][None, :]                                  # m's distances in units of r's full move
        ok = (f >= a[0]) & (f <= a[-1])
        alpha = np.broadcast_to(a[:, None], f.shape)
        diffs = [km[i] - curve(alpha, kr, f[i]) for i in range(len(a))]
        d = np.where(ok, np.array(diffs), 0.)
        per = np.where(ok.any(0), d.sum(0) / np.maximum(ok.sum(0), 1), np.nan)
    else:
        um, ur = dm[-1] / a[-1], dr[-1] / a[-1]
        lo, hi = np.maximum(a[0] * um, a[0] * ur), np.minimum(a[-1] * um, a[-1] * ur)
        good = (hi >= lo) & (um > 0) & (ur > 0)
        xm, xr = a[:, None] * um[None, :], a[:, None] * ur[None, :]
        per = sum(curve(xm, km, q) - curve(xr, kr, q)
                  for q in (lo + (hi - lo) * g / (n_grid - 1) for g in range(n_grid))) / n_grid
        per = np.where(good, per, np.nan)
    per = per[np.isfinite(per)]
    return float(per.mean()) if len(per) >= 10 else None


def defect(z, pre, methods):
    """exp(offset(m) - offset(rand)) at the logits from ln delta = slope * ln radius + slope * ln size + offset."""
    sites = [str(s) for s in z[f'{pre}sites_after']]
    if 'logits' not in sites:
        return {}
    col = sites.index('logits')
    have = [m for m in methods if f'{pre}defect_{m}_delta' in z]
    if 'rand' not in have:
        return {}
    others = [m for m in have if m != 'rand']
    ys, xs = [], []
    for m in have:
        delta = z[f'{pre}defect_{m}_delta'][DEFECT_VARIANT, :, col].astype(float)
        n = len(delta)
        ys.append(np.log(np.maximum(delta, 1e-9)))
        xs.append(np.column_stack([np.ones(n), np.log(z[f'{pre}defect_{m}_radius']), np.log(z[f'{pre}defect_{m}_size'])]
                                  + [np.full(n, float(m == q)) for q in others]))
    coef = np.linalg.lstsq(np.vstack(xs), np.concatenate(ys), rcond=None)[0]
    return {m: float(np.exp(coef[3 + i])) for i, m in enumerate(others)} | {'rand': 1.0}


def replay(root, names, note):
    """Per unit and target: the recomputed values, keyed (site, target, method)."""
    rows, counts, paths = {}, {}, sorted((root / UNITS).glob('*/*/*.npz'))
    if len(paths) != 2 * 2 * len(SITES):
        raise ValueError(f'{UNITS}: expected {4 * len(SITES)} unit files, found {len(paths)}')
    for path in paths:
        net, split, site = path.parts[-3], path.parts[-2], path.stem
        z = dict(np.load(path))
        extra = root / UNITS_SRC / net / split / path.name
        if extra.is_file():
            with np.load(extra) as e:
                z.update({k: e[k] for k in e.files if 'td_full_src' in k})
        counts.setdefault('fit', set()).add(len(z['fit_y']))
        counts.setdefault('eval', set()).add(len(z['eval_y']))
        counts.setdefault('class', set()).update(np.bincount(z['eval_y']).tolist())
        counts.setdefault('alphas', set()).add(tuple(z['alphas'].tolist()))
        if np.intersect1d(z['fit_idx'], z['eval_idx']).size:
            raise ValueError(f'{path}: fit and scored images overlap')
        for t in z['targets']:
            t = str(int(t))
            pre = f't{t}_'
            methods = [m for m in sorted({k[len(pre) + 6:-3] for k in z if k.startswith(pre + 'patch_') and k.endswith('_kl')})
                       if not m.endswith('_kl')]
            ref = 'td_pairs' if 'td_pairs' in methods else 'persite'
            dfx = defect(z, pre, methods)
            for m in methods:
                rec = dict(kept_a1=float(z[f'{pre}patch_{m}_kept'][V][-1].mean()),
                           disp_a1=float(np.median(z[f'{pre}patch_{m}_disp'][V][-1])))
                for key, r in (('vs_rand', 'rand'), ('vs_ref', ref)):
                    if r != m and r in methods:
                        val = matched(z, pre, m, r, names['FLOOR'], names['N_GRID'])
                        if val is not None:
                            rec[key] = val
                if t == TARGET and m != 'rand':           # the other centroid variant, for the note's comparison
                    val = matched(z, pre, m, 'rand', names['FLOOR'], names['N_GRID'], v=1 - V)
                    if val is not None:
                        rec['vs_rand_other'] = val
                if m in dfx:
                    rec['defect'] = dfx[m]
                rows.setdefault((site, t, m), []).append(((net, split), rec))
    note(f'{ENTRY}: replayed {len(paths)} units ({MATCHING} matching)')
    return rows, counts, paths


def intervals(root):
    """From the per-unit summary: for each (site, target, method, key), the replicates' (lo, hi) interval ends."""
    units = json.loads((root / SUMMARY).read_text())['units']
    out = {}
    for net, splits in units.items():
        for split, sites in splits.items():
            for site, u in sites.items():
                for t, tr in u['targets'].items():
                    for m, row in tr['methods'].items():
                        for key in ('vs_rand', 'vs_ref'):
                            c = row[('raw', 'resc')[V]].get(key)
                            if c and 'mean' in c:
                                out.setdefault((site, t, m, key), []).append((c['mean'], c['lo'], c['hi']))
    return out


def story(add, note, *, root):
    doc = json.loads((root / DOC).read_text())
    frag = (root / FRAG).read_text()
    names = constants(root)
    rows, counts, paths = replay(root, names, note)
    ci = intervals(root)
    npz = f'{UNITS}/*/*/*.npz'

    def stat(site, t, m, key):
        vals = [r[key] for _, r in rows.get((site, t, m), []) if key in r]
        if not vals:
            return None
        if len(vals) != 4:
            raise ValueError(f'{site}/{t}/{m}/{key}: {len(vals)} replicates')
        if key == 'defect':
            return dict(mean=float(np.exp(np.mean(np.log(vals)))), min=min(vals), max=max(vals))
        out = dict(mean=float(np.mean(vals)), min=min(vals), max=max(vals))
        if key in ('vs_rand', 'vs_ref'):
            c = ci[(site, t, m, key)]
            if len(c) != 4 or max(abs(a - b[0]) for a, b in zip(sorted(vals), sorted(c))) > 1e-9:
                raise ValueError(f'{site}/{t}/{m}/{key}: summary means disagree with the replay')
            out['below'] = sum(hi < 0 for _, _, hi in c)
            out['above'] = sum(lo > 0 for _, lo, _ in c)
        return out

    def fact(key, value, places=0, tier='R', *files):
        add(key, value, tier, *(files or (npz,)), places=places, raw_atol=1e-9)

    def gather(methods, layers, key, t=TARGET, field='mean'):
        return [s[field] for m in methods for layer in layers if (s := stat(SITES[layer - 1], t, m, key))]

    def pair(name, methods, layers, places, key='vs_rand', tier='R'):
        vals = gather(methods, layers, key)
        fact(f'{name}.lo', min(vals), places, tier)
        fact(f'{name}.hi', max(vals), places, tier)

    # Design and counts.
    nets = {p.parts[-3] for p in paths}
    splits = {p.parts[-2] for p in paths}
    fact('rep.seeds', len(nets))
    fact('rep.splits', len(splits))
    fact('rep.n', len({(p.parts[-3], p.parts[-2]) for p in paths}))
    for key, what in (('img.fit', 'fit'), ('img.eval', 'eval'), ('img.eval_class', 'class')):
        if len(counts[what]) != 1:
            raise ValueError(f'{key}: unequal counts {counts[what]}')
        fact(key, next(iter(counts[what])))
    alphas = next(iter(counts['alphas']))
    if len(counts['alphas']) != 1 or alphas != tuple(names['ALPHAS']):
        raise ValueError(f'alphas differ: {counts["alphas"]} vs {names["ALPHAS"]}')
    shown = ', '.join(format(a, 'g') for a in alphas[:-1]) + ' and ' + format(alphas[-1], 'g')
    add('alphas', shown, 'R', npz, STAGE)
    fact('k.vote', names['VOTE_K'], 0, 'S', STAGE)
    fact('pca.k', names['PCA'], 0, 'S', STAGE)
    fact('sc.starts', names['STARTS'], 0, 'S', STAGE)
    fact('grid.n', names['N_GRID'], 0, 'S', ANALYZE)
    fact('boot.n', names['N_BOOT'], 0, 'S', ANALYZE)
    exp = round(math.log10(names['FLOOR']))
    if 10. ** exp != names['FLOOR']:
        raise ValueError('KL floor is not a power of ten')
    add('kl.floor', '10' + str(exp).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')), 'S', ANALYZE)
    targets = sorted({t for (_, t, _) in rows}, key=int)
    for t in targets:
        fact('k.target' if t == TARGET else f'k.t{t}', int(t))
    k_l = json.loads((root / SUMMARY).read_text())['units']
    ks = [k for n in k_l.values() for s in n.values() for u in s.values() for k in [u['targets'][TARGET]['k_l']]]
    k_json = [json.loads(p.with_suffix('.json').read_text())['targets'][TARGET]['k_l'] for p in paths]
    if sorted(ks) != sorted(k_json):
        raise ValueError('cluster counts differ between the summary and the unit records')
    fact('k.lo', min(k_json), 0, 'R', f'{UNITS}/*/*/*.json')
    fact('k.hi', max(k_json), 0, 'R', f'{UNITS}/*/*/*.json')

    # Against random sets.
    pair('stem', ACT, [1], 2)
    pair('early', ACT, [2, 3, 4], 2)
    pair('late', ACT, [6, 7, 8, 9], 1)
    pair('l9', ACT, [9], 1)
    cells = [s for m in ACT for layer in range(5, 11) if (s := stat(SITES[layer - 1], TARGET, m, 'vs_rand'))]
    fact('late.cells', len(cells))
    fact('late.all', sum(s['below'] == 4 for s in cells), 0, 'P', SUMMARY)
    td9 = stat('b8', TARGET, 'td_pairs', 'vs_rand')['mean']
    fact('td.l9', td9, 1)
    fact('td.l9.times', math.exp(-td9), 0)
    pix = gather(['pixball'], range(4, 11), 'vs_rand', t='128')
    fact('pix.t128.lo', min(pix), 1)
    fact('pix.t128.hi', max(pix), 1)
    # Against the through-depth clusters.
    pair('alone', ALONE, range(2, 11), 1, 'vs_ref')
    pair('own', ['persite'], range(5, 11), 2, 'vs_ref')
    pair('ref', REF, [7, 8, 9], 1, 'vs_ref')
    # All-layers clusters assigned from layer l alone, against through-depth, the own graph and every activation grouping.
    for layer in (7, 8, 9, 10):
        fact(f'src.l{layer}', stat(SITES[layer - 1], TARGET, 'td_full_src', 'vs_ref')['mean'], 2)
    below = [stat(SITES[layer - 1], TARGET, 'td_full_src', 'vs_ref')['below'] for layer in (7, 8, 9)]
    fact('src.below', min(below), 0, 'P', SUMMARY)
    own = [stat(SITES[l - 1], TARGET, 'td_full_src', 'vs_ref')['mean'] - stat(SITES[l - 1], TARGET, 'persite', 'vs_ref')['mean']
           for l in (8, 9)]
    fact('srcown.lo', min(own), 1)
    fact('srcown.hi', max(own), 1)
    fact('kept.src.l9', stat('b8', TARGET, 'td_full_src', 'kept_a1')['mean'])
    fact('kept.own.l9', stat('b8', TARGET, 'persite', 'kept_a1')['mean'])
    pair('late.other', ACT, [6, 7, 8, 9], 1, 'vs_rand_other')
    # Top class kept, distance moved.
    pair('kept.rand', ['rand'], range(1, 11), 0, 'kept_a1')
    pair('kept.rand.early', ['rand'], [1, 2, 3, 4], 1, 'kept_a1')
    pair('kept.early', ACT, [1, 2, 3, 4], 1, 'kept_a1')
    fact('kept.td.l9', stat('b8', TARGET, 'td_pairs', 'kept_a1')['mean'])
    fact('kept.td.l10', stat('b9', TARGET, 'td_pairs', 'kept_a1')['mean'])
    fact('kept.full.l6', stat('b5', TARGET, 'td_full', 'kept_a1')['mean'])
    every = sorted({m for (_, t, m) in rows if t == TARGET} - {'rand'})
    pair('disp', every, range(1, 11), 2, 'disp_a1')
    pair('disp.rand', ['rand'], range(1, 11), 2, 'disp_a1')
    # Commutation defect at the logits.
    pair('defect.l67', ACT, [6, 7], 2, 'defect')
    pair('defect.other', ACT, [1, 2, 3, 4, 5, 8, 9], 2, 'defect')

    # Charts: which line is which, every value, every readout.
    def lines(t, key, specs, kind):
        labels, ys, los, his, disp = [], [], [], [], []
        for m, label in specs:
            col = [None if kind == 'ref' and s == 'stem' else stat(s, t, m, key) for s in SITES]
            if all(c is None for c in col):
                continue
            f = 100 if kind == 'kept' else 1
            labels.append(label)
            ys.append([f * c['mean'] if c else np.nan for c in col])
            los.append([f * c['min'] if c else np.nan for c in col])
            his.append([f * c['max'] if c else np.nan for c in col])
            disp.append([readout(c, kind) if c else '' for c in col])
        return labels, ys, los, his, disp

    def readout(c, kind):
        if kind == 'kept':
            return f'{text(c["mean"], 0, True)} ({text(c["min"], 0, True)}–{text(c["max"], 0, True)})'
        if kind == 'ref':
            if c['below'] == 4:
                return f'{plus(c["mean"])} (gentler in all 4)'
            if c['above'] == 4:
                return f'{plus(c["mean"])} (harsher in all 4)'
            bits = [f'gentler in {c["below"]}'] * bool(c['below']) + [f'harsher in {c["above"]}'] * bool(c['above'])
            return f'{plus(c["mean"])} ({", ".join(bits) + " of 4" if bits else "clear in none of 4"})'
        return f'{plus(c["mean"])} ({plus(c["min"])} to {plus(c["max"])})'

    def shipped(series, field):
        return np.array([[np.nan if v is None else v for v in s[field]] for s in series], dtype=float)

    def check_chart(name, t, key, main, more, kind, floor):
        spec = doc[name]
        for group, specs in (('series', main), ('extra', more)):
            labels, ys, los, his, disp = lines(t, key, specs, kind)
            got = spec[group]
            add(f'@{name}.{group}.labels', True if [s['label'] for s in got] == labels else
                f'{[s["label"] for s in got]} != {labels}', 'R', DOC, literal=('labels in order', True))
            if [s['label'] for s in got] != labels:
                continue
            for field, want in (('y', ys), ('pairs0', los), ('pairs1', his)):
                have = shipped(got, 'y') if field == 'y' else np.array(
                    [[np.nan if v is None else v for v in s['pairs'][int(field[-1])]] for s in got], dtype=float)
                gaps = np.isnan(np.array(want, dtype=float)) == np.isnan(have)
                add(f'@{name}.{group}.{field}.gaps', True if gaps.all() else 'gaps differ', 'R', DOC,
                    literal=('gaps match', True))
                agree_figure(add, f'@{name}.{group}.{field}', np.nan_to_num(np.array(want, dtype=float)),
                             np.nan_to_num(have), 'R', npz, DOC, atol=5.1e-5 * (100 if kind == 'kept' else 1))
            add(f'@{name}.{group}.display', True if [s['display'] for s in got] == disp else 'readouts differ',
                'P' if kind == 'ref' else 'R', npz, SUMMARY, DOC, literal=('readouts match', True))
        vals = [v for g in ('series', 'extra') for s in spec[g] for arr in (s['y'], *s['pairs']) for v in arr if v is not None]
        lo, hi = spec['yrange']
        add(f'@{name}.yrange', True if lo <= min(vals) and max(vals) <= hi else f'{min(vals)}..{max(vals)} outside {lo}..{hi}',
            'R', DOC, literal=('every value inside the axis', True))
        add(f'@{name}.floor', True if spec.get('floor', {}).get('y') == floor else f'floor {spec.get("floor")}', 'R', DOC,
            literal=('reference line', True))
        add(f'@{name}.x', True if spec['x'] == [str(i) for i in range(1, 11)] else 'layers differ', 'R', DOC,
            literal=('layers 1-10', True))

    for t in targets:
        check_chart('patch' if t == TARGET else f'patch_t{t}', t, 'vs_rand', MAIN, MORE, 'rand', 0)
    check_chart('vsref', TARGET, 'vs_ref', MAIN[1:], tuple(x for x in MORE if x[0] != 'pixball'), 'ref', 0)
    check_chart('kept', TARGET, 'kept_a1', (*MAIN, RANDOM), MORE, 'kept', None)

    # Card: the answer and the three numbers, as tokens.
    card = doc['card']
    tok = lambda k: '{{fact:x.' + ENTRY + '.' + k + '}}'
    want = [f'Layers 6–9, about {tok("k.target")} clusters, against random sets: {tok("late.lo")} to {tok("late.hi")} (natural log of the output-change ratio)',
            f'Layer-alone groupings minus through-depth clusters: {tok("alone.lo")} to {tok("alone.hi")}',
            f'Clusters using the output, and class labels, at layers 7–9: {tok("ref.lo")} to {tok("ref.hi")} against through-depth']
    add('@card.numbers', True if card['numbers'] == want else f'{card["numbers"]!r}', 'R', DOC,
        literal=('card numbers', True))
    h2 = re.search(r'<h2>(.*?)</h2>', frag)[1]
    add('@card.title', True if card['title'] == h2 else f'{card["title"]!r} != {h2!r}', 'R', DOC, FRAG,
        literal=('card title is the heading', True))
    audit_cg_carry.story(add, note, root=root)
