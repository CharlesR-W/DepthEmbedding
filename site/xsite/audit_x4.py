"""Recount the X4 straight-walk story directly from the archived measurements."""
import ast
import json
import math
import re
from decimal import Decimal, ROUND_HALF_UP
from filecmp import cmp

import numpy as np
from scipy.special import softmax

from audit_story import rounded


ENTRY = 'x4-paths'
DOC = f'site/assets/x/{ENTRY}.json'
FRAG = f'site/content/experiments/{ENTRY}.html'
SPRITE = 'assets/fig/x_x4-paths_ends.png'
CLASSES = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
LAYERS = ('stem', *(f'b{i}' for i in range(1, 10)))
LAYER = {name: i for i, name in enumerate(LAYERS, 1)}
STARTS = ('pixels', 'stem', 'b3', 'b6', 'b8', 'b9')
REFINE_FACTOR = 4
TEMP_CONTROL = 2
STILL_CUTOFF = .25
PERCENTS = frozenset(('jvp.l4.scores', 'jvp.l4.p99', 'relu.step_any', 'leaves.pixels.share',
                     'leaves.b3.share', 'leaves.b6.share', 'third.pixels.share', 'third.b3.share',
                     'third.b9.share'))
GROUPED = frozenset(('paths.total', 'probe.n'))
BOUND_WORD = {3: 'three'}


def judge_bound(actual, record):
    word = BOUND_WORD.get(actual)
    return (actual == record['value'] and word is not None and word == record['text'],
            f'expected smallest strict upper integer {actual} ({word!r}); stored {record["value"]!r}')


def pace(d):
    d = np.asarray(d, dtype=np.float64)
    return d / d.mean(axis=-1, keepdims=True)


def probability_peak(p):
    tv = 0.5 * np.abs(np.diff(p, axis=1)).sum(axis=-1)
    return pace(tv).max(axis=-1)


def cliff(p):
    end = np.flatnonzero(p < .1)
    return [int(np.flatnonzero(p < .9)[0]), int(end[0])] if end.size else None


def significant(values, digits):
    def one(value):
        decimal = Decimal(float(value))
        unit = Decimal(1).scaleb(decimal.adjusted() - digits + 1)
        return float(decimal.quantize(unit, rounding=ROUND_HALF_UP))

    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise ValueError('non-finite independently computed plot sample')
    return np.fromiter(map(one, values.flat), dtype=float, count=values.size).reshape(values.shape).tolist()


def diff_values(expected, actual, where='', atol=0):
    """Compare structure and every leaf; identify the index of each difference."""
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            yield f'{where}: expected length {len(expected)}, shipped {len(actual)}'
        for i, (want, got) in enumerate(zip(expected, actual)):
            yield from diff_values(want, got, f'{where}[{i}]', atol)
        return
    if isinstance(expected, dict) and isinstance(actual, dict):
        for k in sorted(expected.keys() | actual.keys()):
            yield from diff_values(expected.get(k, MISSING), actual.get(k, MISSING), f'{where}.{k}', atol)
        return
    numeric = type(expected) in (int, float) and type(actual) in (int, float)
    if numeric:
        same = math.isclose(expected, actual, rel_tol=0, abs_tol=atol)
    else:
        same = type(expected) is type(actual) and expected == actual
    if not same:
        yield f'{where or "value"}: expected {expected!r}, shipped {actual!r}'


MISSING = '<missing>'


def story(add, note, *, root, staged):
    doc = json.loads((root / DOC).read_text())
    frag = (root / FRAG).read_text()
    script = 'site/js/xwalk.js'
    js = (root / script).read_text()
    base = 'xp/out/x4'
    fetch = 'crw-depth-xp-results/x4'
    pairs = f'{base}/pairs.npz'
    paths = {s: f'{base}/paths_{s}.npz' for s in STARTS}
    sources = tuple(paths.values())

    def fact(key, value, *files, places=0, tier='P'):
        add(key, value, tier, *files, places=places, raw_atol=1e-11)

    def compare(key, expected, actual, *files, tier='P', atol=0):
        differences = '; '.join(diff_values(expected, actual, atol=atol))
        add('@' + key, differences or True, tier, *files, literal=('all values match', True))

    def check(key, valid, failure, *files, tier='P'):
        add('@' + key, True if valid else failure, tier, *files, literal=('condition holds', True))

    for path in (pairs, *sources):
        rel = f'{fetch}/{path.rsplit("/", 1)[1]}'
        if (root / 'data/fetch' / rel).is_file():
            pinned = staged(rel)
            # The fetched file is already checked against READY.json by staged().
            if not cmp(root / path, root / pinned, shallow=False):
                raise ValueError(f'{path}: differs from {pinned}')

    with np.load(root / pairs, allow_pickle=False) as archive:
        ids, labels, kind = (archive[k] for k in ('pair_idx', 'labels', 'kind'))
    diff = labels[:, 0] != labels[:, 1]
    np.testing.assert_array_equal(kind, diff.astype(kind.dtype), err_msg='pairs: kind versus endpoint labels')
    counts = np.bincount(kind, minlength=2).tolist()
    compare('pairs.strata', [150, 150], counts, pairs, tier='R')
    per_kind = int(diff.sum())
    fact('pairs.per_kind', per_kind, pairs, tier='R')
    fact('pairs.unique_endpoints', np.unique(ids).size, pairs, tier='R')
    fact('paths.total', len(STARTS) * len(ids), pairs, *sources, tier='R')
    fact('walks.diff.n', len(STARTS) * per_kind, pairs, *sources, tier='R')

    stage = 'xp/stage_x4.py'
    names = {}
    for stmt in ast.parse((root / stage).read_text()).body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id in {'MARGIN_MIN', 'KERNEL'}:
                    names[target.id] = ast.literal_eval(stmt.value)
    cutoff = names['MARGIN_MIN']
    fact('pairs.margin_min', cutoff, stage, places=3, tier='S')
    fact('emb.perplexity', int(re.fullmatch(r'ea(\d+)', names['KERNEL'])[1]), stage, tier='S')

    walks = {}
    gain_max, relu_tap, relu_any, rise, still, layer_peak = [], [], [], [], [], []
    step_grid, dot_grid, refinement = None, None, None
    for s, path in paths.items():
        with np.load(root / path, allow_pickle=False) as z:
            for name, expected in [('pair_idx', ids), ('labels', labels), ('kind', kind)]:
                np.testing.assert_array_equal(z[name], expected, err_msg=f'{path}: {name}')
            sites = z['sites'].tolist()
            layer_cols = [i for i, name in enumerate(sites) if name in LAYER]
            score_col = sites.index('logits')
            d = z['d_raw'].astype(np.float64)
            grid, grid64 = z['s256'], z['s64']
            ref = z['ref_rows']
            if s == 'pixels':
                step_grid, dot_grid, refinement = grid, grid64, np.unique(ref)
                steps = len(grid) - 1
                fact('grid.steps', steps, path, tier='R')
                fact('grid.draw', len(grid64), path, tier='R')
                fact('probe.n', z['probe_idx'].size, path, tier='R')
                fact('emb.k', z['probe_site_y'].shape[-1], path, tier='R')
                check('probe.disjoint', not np.intersect1d(z['probe_idx'], ids).size,
                      'probe and walk endpoint IDs overlap', path, pairs, tier='R')
                margin = z['margin'][:, [0, -1]].min()
                fact('margin.min_obs', margin, path, places=3)
                check('margin.eligibility', margin > cutoff, f'{margin} is not above {cutoff}', path, stage)
            else:
                np.testing.assert_array_equal(grid, step_grid, err_msg=f'{path}: fine grid')
                np.testing.assert_array_equal(grid64, dot_grid, err_msg=f'{path}: dot grid')
                np.testing.assert_array_equal(np.unique(ref), refinement, err_msg=f'{path}: refined pairs')
            if len(ref) != len(refinement) or not np.isin(ref, np.arange(len(labels))).all():
                raise ValueError(f'{path}: repeated or invalid refined row IDs')
            d1024 = z['d1024_raw']
            expected_shape = (len(ref), len(sites), steps * REFINE_FACTOR)
            check(f'refine.{s}.grid', d1024.shape == expected_shape,
                  f'expected refined step lengths with shape {expected_shape}, found {d1024.shape}', path, tier='R')

            speed = z['speed'].astype(np.float64)
            q = pace(d)
            peaks = q.max(axis=-1)
            logits = z['logits'].astype(np.float64)
            p = softmax(logits, axis=-1)
            pred = logits.argmax(axis=-1)
            np.testing.assert_array_equal(pred, z['pred'], err_msg=f'{path}: archived winners versus scores')
            np.testing.assert_array_equal(pred[:, [0, -1]], labels, err_msg=f'{path}: endpoint winners')
            dots = speed[:, score_col] / (steps * d[:, score_col].mean(axis=-1, keepdims=True))
            walks[s] = dict(sites=sites, layer_cols=layer_cols, score_col=score_col, pace=q, peaks=peaks,
                            p=p, pred=pred, dots=dots, prob_peak=probability_peak(p))
            if layer_cols:
                layer_peak.append(peaks[:, layer_cols].max())
                still.append((q[:, layer_cols] < STILL_CUTOFF).sum(axis=-1).max())
            rise.append((pace(d1024).max(axis=-1) - peaks[ref]).max())
            # Note 5 compares start-to-scores gain only, not the b9 gain target.
            np.testing.assert_equal(z['gain_targets'][0], 'logits', err_msg=f'{path}: first gain target')
            gain = np.exp(np.ptp(z['gain_raw'][:, 0].astype(np.float64), axis=-1))
            gain_max.append(gain.max())
            flips = z['relu_prev'] > 0
            if flips.shape[1]:
                # The brief's fact averages walk × tap × step. The prose says
                # "some block output"; check that union claim separately below.
                relu_tap.append(flips.mean())
                relu_any.append(flips.any(axis=1).mean())

            if s in ('b3', 'b9'):
                coords = z['emb_site_y'][z['chain'].tolist().index('b9')].astype(np.float64)
                emb_d = np.linalg.norm(np.diff(coords, axis=1), axis=-1)
                # "Reach" in the map check continues the comparison of medians,
                # rather than changing the layer-10 quantity to a maximum.
                fact({'b3': 'map.l4', 'b9': 'map.l10'}[s], np.median(pace(emb_d[diff]).max(axis=-1)),
                     path, places=1)
            if s == 'b3':
                raw64 = z['d64_raw'][diff, sites.index('b9')]
                fact('map.raw.l4', np.median(pace(raw64).max(axis=-1)), path, places=1)
                fact('stretch.l4.median', np.median(gain[diff]), path, places=1)
                temp_peak = probability_peak(softmax(logits[diff] / TEMP_CONTROL, axis=-1))
                fact('temp.l4', np.median(temp_peak), path, places=1)
                for key, column in [('jvp.l4.scores', 'jvp_fd_med'), ('jvp.l4.p99', 'jvp_fd_p99')]:
                    fact(key, z[column][score_col], path, places=1, tier='S')
            if s == 'stem':
                rows = np.flatnonzero(diff)
                a = logits[rows, :, labels[rows, 0]]
                b = logits[rows, :, labels[rows, 1]]
                fact('classdiff.l1.max', pace(np.abs(np.diff(a - b, axis=-1))).max(), path, places=1)
            if s == 'b9':
                dev = np.abs(q - 1).max()
                fact('affine.step_dev', dev, path, places=5)
                check('affine.step_control', dev < 1e-3, f'maximum step deviation {dev}', path)
                relrange = (np.ptp(speed, axis=-1) / speed.mean(axis=-1)).max()
                check('affine.speed_control', relrange < 1e-6, f'maximum speed relative range {relrange}', path)
                check('affine.same_class', np.all(pred[~diff] == labels[~diff, :1]),
                      'a same-class layer-10 walk left its class', path)

    top = max(layer_peak)
    fact('pace.layers.max', top, *sources, places=1)
    fact('pace.layers.bound', math.floor(top) + 1, *sources)
    check('pace.layers.below_three', top < 3, f'layer maximum {top}', *sources)
    for key, site in [('pace.pooled.max', 'pool'), ('pace.max', 'logits')]:
        fact(key, max(w['peaks'][:, w['sites'].index(site)].max() for w in walks.values()), *sources, places=1)
    fact('dots.max', max(w['dots'].max() for w in walks.values()), *sources, places=1)
    fact('still.layers.max_steps', max(still), *sources)
    fact('stretch.max', max(gain_max), *sources, places=1)
    fact('relu.step_any', min(relu_tap), *sources, places=1)
    bound = float(rounded(100 * min(relu_tap), 1)) / 100
    check('relu.prose.lower_bound', min(relu_any) >= bound,
          f'lowest start-wise share with any tap changed {min(relu_any)} < displayed lower bound {bound}', *sources)
    fact('refine.pairs', len(refinement), *sources, tier='R')
    fact('refine.pace_increase', max(rise), *sources, places=2)

    l4, l10 = walks['b3'], walks['b9']
    first = np.median(l4['peaks'][diff, l4['sites'].index('b4')])
    score = np.median(l4['peaks'][diff, l4['score_col']])
    fact('peak.l4.first', first, paths['b3'], places=2)
    fact('peak.l4.scores', score, paths['b3'], places=1)
    medians = {s: np.median(w['prob_peak'][diff]) for s, w in walks.items()}
    for key, s in [('img', 'pixels'), ('l4', 'b3'), ('l7', 'b6'), ('l10', 'b9')]:
        fact(f'prob.{key}', medians[s], paths[s], places=1)
    all_prob = np.stack([w['prob_peak'][diff] for w in walks.values()])
    fact('prob.min', all_prob.min(), *sources, places=1)
    fact('prob.max', all_prob.max(), *sources)
    # "Beats" compares each walk's probability peak to that walk's scores peak,
    # not to a common threshold or to the median layer-10 control.
    fact('prob.beats.n', sum(np.count_nonzero(w['prob_peak'][diff] > w['peaks'][diff, w['score_col']])
                             for w in walks.values()), *sources)
    p4, p10 = l4['prob_peak'][diff], l10['prob_peak'][diff]
    fact('soft.l4.sharper', (p4 > p10).sum(), paths['b3'], paths['b9'])
    fact('soft.l4.ratio', np.median(p4 / p10), paths['b3'], paths['b9'], places=2)
    for s in ('pixels', 'b3', 'b6', 'b8'):
        leaves = (walks[s]['pred'][~diff] != labels[~diff, :1]).any(axis=-1)
        if s == 'b8':
            fact('leaves.b8.n', leaves.sum(), paths[s])
        else:
            fact(f'leaves.{s}.share', leaves.mean(), paths[s])
    for s in ('pixels', 'b3', 'b9'):
        pred = walks[s]['pred'][diff]
        third = ((pred != labels[diff, :1]) & (pred != labels[diff, 1:])).any(axis=-1)
        fact(f'third.{s}.share', third.mean(), paths[s])

    # Actual row number is the explicit tie-breaker, not the pair's image IDs.
    rank = (per_kind - 1) // 2
    score_peaks = l4['peaks'][:, l4['score_col']]
    selected = []
    for mask in (diff, ~diff):
        ordered = sorted(np.flatnonzero(mask).tolist(), key=lambda row: (score_peaks[row], row))
        selected.extend((ordered[rank], ordered[-1]))
    compare('walk.selection', [241, 293, 44, 96], selected, paths['b3'], pairs)
    example = selected[0]
    for key, s in [('l4', 'b3'), ('l10', 'b9')]:
        band = cliff(walks[s]['p'][example, :, labels[example, 0]])
        fact(f'ex.{key}.cliff_steps', band[1] - band[0] if band else -1, paths[s], paths['b3'], pairs)
    ex_cols = l4['layer_cols'] + [l4['score_col']]
    fact('ex.l4.max', l4['peaks'][example, ex_cols].max(), paths['b3'], pairs, places=1)

    walk_payload(compare, check, doc['walk'], walks, paths, pairs, labels, selected)
    peaks_payload(compare, check, doc['peaks'], walks, paths, diff)
    card_numbers(compare, doc['card'], top, medians, paths)
    page_literals(compare, frag, js, script, step_grid, dot_grid, walks, diff, medians,
                  sources, paths['b3'], rank, per_kind, labels[example])
    note('JVP percentiles are transcribed from the archived site summaries; pair eligibility and kernel '
         'perplexity are source settings. ReLU minimum over starts agrees for tap averaging and any-tap union.')


def walk_payload(compare, check, shipped, walks, paths, pairs, labels, selected):
    view_starts = ('b3', 'b9', 'pixels')
    for key, expected in {
        'classes': list(CLASSES), 'sprite': SPRITE,
        'starts': [{'id': 'l4', 'label': 'layer 4', 'at': 'at layer 4'},
                   {'id': 'l10', 'label': 'layer 10: scores move straight', 'at': 'at layer 10'},
                   {'id': 'img', 'label': 'the image (cross-fade)', 'at': 'in the image', 'image': True}],
        'note': 'Different classes, then the same class: in each, a pair whose largest score step from layer 4 is typical, then the pair where it is largest. Not chosen by probability.',
    }.items():
        compare(f'walk.{key}', expected, shipped.get(key, MISSING), DOC, paths['b3'], tier='R')
    entries = [dict(row=row, a=int(labels[row, 0]), b=int(labels[row, 1]),
                    label=' → '.join(CLASSES[c] for c in labels[row])) for row in selected]
    compare('walk.pairs', entries, shipped['pairs'], paths['b3'], pairs, DOC)
    views = shipped['views']
    compare('walk.view_shape', [len(view_starts)] * len(selected), [len(v) for v in views], DOC, tier='R')
    for i, row in enumerate(selected):
        a = labels[row, 0]
        name = CLASSES[a]
        for j, s in enumerate(view_starts):
            w = walks[s]
            cols = w['layer_cols']
            layers = [LAYER[w['sites'][c]] for c in cols]
            layer_pace = w['pace'][row, cols]
            score = w['pace'][row, w['score_col']]
            dots, p, winner = w['dots'][row], w['p'][row], w['pred'][row]
            band = cliff(p[:, a])
            low = p[:, a].min()
            if band is not None:
                pin_a = f'{name}: 90% → 10% in {band[1] - band[0]} steps'
            elif low >= .9:
                pin_a = f'{name} stays above 90%'
            else:
                pin_a = f'{name} dips to {rounded(100 * low, 0)}%'
            if cols:
                # For a tie, prefer the first site in plot order, then its first step.
                plotted = np.vstack((layer_pace, score))
                site, step = np.unravel_index(plotted.argmax(), plotted.shape)
                value = float(plotted[site, step])
                site_name = f'layer {layers[site]}' if site < len(layers) else 'scores'
                pin_b = dict(text=f'largest step: ×{rounded(value, 1)} ({site_name})', k=int(step), v=value)
            else:
                pin_b = dict(text='scores: an even pace throughout', k=None, v=1)
            where = f'walk.view[{i}][{j}]'
            sources = (paths[s], paths['b3'], pairs, DOC)
            check(f'{where}.starts_above_90', p[0, a] >= .9, f'{name}: p(0) = {p[0, a]}', *sources)
            maximum = max(score.max(), dots.max(), layer_pace.max(initial=0))
            check(f'{where}.plot_ceiling', maximum <= 3, f'plotted maximum {maximum} exceeds 3', *sources)
            expected = {
                'layers': [f'layer {k}' for k in layers],
                'bandKey': f'band: layers {layers[0]}–{layers[-1]} on this same walk, slowest to fastest' if layers else None,
                'lo': significant(layer_pace.min(axis=0), 3) if cols else None,
                'hi': significant(layer_pace.max(axis=0), 3) if cols else None,
                'layerPace': significant(layer_pace, 3),
                'score': significant(score, 3), 'dots': significant(dots, 3),
                'prob': [[c, significant(p[:, c], 3)] for c in range(len(CLASSES)) if (p[:, c] > .2).any()],
                'band': band, 'route': ' → '.join(CLASSES[c] for c in winner[np.r_[True, winner[1:] != winner[:-1]]]),
                'pinA': pin_a, 'pinB': pin_b,
            }
            actual = views[i][j] if i < len(views) and j < len(views[i]) else {}
            for key, value in expected.items():
                compare(f'{where}.{key}', value, actual.get(key, MISSING), *sources,
                        atol=1e-12 if key == 'pinB' else 0)


def peaks_payload(compare, check, shipped, walks, paths, diff):
    order = (*LAYERS, 'pool', 'logits', 'prob')
    x = [str(n) for n in range(1, len(LAYERS) + 1)] + ['pooled', 'scores', 'class prob.']
    compare('peaks.stage_labels', x, shipped['x'], paths['pixels'], DOC, tier='R')
    for key in ('xShort', 'xTick'):
        if key in shipped or key == 'xShort':
            compare(f'peaks.{key}', x, [' '.join(label.split()) for label in shipped.get(key, [])], DOC, tier='R')
    compare('peaks.mobile_keep', list(range(len(LAYERS) - 1, len(x))), shipped['xKeep'], DOC, tier='R')
    # The built chart uses separate median and single-walk axes. Accept either
    # layout, but require powers of two and ensure each active range fits the data.
    compare('peaks.log_base', 2, shipped['ylog'], DOC, tier='R')
    for mode, opts in [('median', shipped), ('single', shipped.get('pairsRange', shipped))]:
        lo, hi = opts['yrange']
        ticks = [2**i for i in range(7) if lo <= 2**i <= hi]
        compare(f'peaks.{mode}.ticks', ticks, opts['yticks'], DOC, tier='R')

    series = [('pixels', 'walk drawn in the image', 'image', 'wimg'),
              ('b3', 'drawn at layer 4', 'layer 4', 'wl4'),
              ('b6', 'drawn at layer 7', 'layer 7', 'wl7'),
              ('b9', 'drawn at layer 10 (scores move straight)', 'layer 10', 'wl10')]
    compare('peaks.series_count', len(series), len(shipped['series']), DOC, tier='R')
    for i, (start, label, short, key) in enumerate(series):
        w = walks[start]
        # Use raw archive row order after masking; no ranking in this chart.
        cols = {site: w['peaks'][diff, j] for j, site in enumerate(w['sites'])}
        cols['prob'] = w['prob_peak'][diff]
        number = np.count_nonzero(diff)
        median, single = [], []
        for site in order:
            if site in cols:
                median.append(float(np.median(cols[site])))
                single.append(significant(cols[site], 4))
            else:
                median.append(None)
                single.append([None] * number)
        actual = shipped['series'][i] if i < len(shipped['series']) else {}
        for field, val in dict(label=label, short=short, set=key, y=median, pairs=[list(r) for r in zip(*single)]).items():
            compare(f'peaks.{key}.{field}', val, actual.get(field, MISSING), paths[start], DOC,
                    atol=1e-12 if field == 'y' else 0)
        values = np.concatenate(list(cols.values()))
        check(f'peaks.{key}.range', values.min() >= 1 and values.max() <= 72,
              f'full-precision values range [{values.min()}, {values.max()}], expected [1, 72]', paths[start])
        for mode, opts, data in [('median', shipped, [n for n in median if n is not None]),
                                 ('single', shipped.get('pairsRange', shipped), values)]:
            low, high = opts['yrange']
            check(f'peaks.{key}.{mode}_visible', low <= min(data) and max(data) <= high,
                  f'data range [{min(data)}, {max(data)}] outside chart range [{low}, {high}]', paths[start], DOC)


def card_numbers(compare, card, top, medians, paths):
    expected = [f'Largest step at layers 1–10: ×{rounded(top, 1)} the walk’s average',
                f'Class probability’s largest step: ×{rounded(medians["b3"], 1)} (median, from layer 4)',
                f'From layer 10, scores moving evenly: still ×{rounded(medians["b9"], 1)}']
    expected_keys = ['pace.layers.max', 'prob.l4', 'prob.l10']
    tokens = [f'{{{{fact:x.{ENTRY}.{key}}}}}' for key in expected_keys]
    values = [rounded(v, 1) for v in (top, medians['b3'], medians['b9'])]
    actual = []
    for line in card['numbers']:
        for token, val in zip(tokens, values):
            line = line.replace(token, val)
        actual.append(line)
    # The catalogue's actual render is independently tied to the built card in
    # coverage(); this checks the fact references and quantities against replay.
    compare('card.numbers', expected, actual, *paths.values(), DOC)
    compare('card.numbers.tokens', tokens, re.findall(r'\{\{fact:[^}]+\}\}', '\n'.join(card['numbers'])), DOC, tier='R')
    compare('card.answer', 'Not in a burst across a whole layer: over {{fact:x.x4-paths.paths.total}} straight walks, no step at layers 1–10 was even {{fact:x.x4-paths.pace.layers.bound}} times that layer’s average, yet a class probability could fall sharply.', card['answer'], *paths.values(), DOC)


def page_literals(compare, frag, js, script, grid, grid64, walks, diff, medians, sources, b3, rank, per_kind, example):
    def captures(pattern):
        return re.findall(pattern, frag)

    steps, dot_steps = len(grid) - 1, len(grid64) - 1
    compare('literal.step_grid', [str(steps)] * 3, captures(r'(?:k/|dots,|frac\{1\}\{)(\d{3})'), FRAG, sources[0], tier='R')
    compare('literal.dot_grid', [str(dot_steps)], captures(r's_j = j/(\d+)'), FRAG, sources[0], tier='R')
    compare('literal.chart_step_count', [str(steps)], re.findall(r'\bconst N = (\d+)', js), script, sources[0], tier='R')
    compare('literal.chart_dot_grid', [str(dot_steps)], re.findall(r'X\(j / (\d+)\)', js), script, sources[0], tier='R')
    compare('literal.chart_dot_stride', [str(steps // dot_steps)], re.findall(r'Math\.round\(at / (\d+)\)', js),
            script, sources[0], tier='R')
    compare('literal.chart_ceiling', ['3'], re.findall(r'\bYMAX = (\d+)', js), script, tier='S')
    compare('literal.default_pair_start', [('0', '0')], re.findall(r'st: \{ pair: (\d+), start: (\d+)', js),
            script, b3, DOC, tier='R')
    compare('literal.path_grid_endpoints', [0, 1], [float(grid[0]), float(grid[-1])], FRAG, sources[0], tier='R')
    compare('literal.path_grid_uniform', np.linspace(0, 1, len(grid)).tolist(), grid.tolist(),
            FRAG, sources[0], tier='R')
    compare('literal.selection_rank_size', [(str(rank), str(per_kind))],
            captures(r'zero-based rank (\d+) of (\d+)'), FRAG, b3, tier='R')
    compare('literal.figure_stages', [str(i) for i in range(1, len(LAYERS) + 1)],
            captures(r'<i\b[^>]*>(\d+)</i>'), FRAG, sources[0], tier='R')
    compare('literal.score_count', [str(walks['pixels']['p'].shape[-1])] * 2,
            captures(r'\b(\d+) scores'), FRAG, sources[0], tier='R')
    compare('literal.example_classes', [CLASSES[c] for c in example],
            captures(r'aria-label="A CIFAR-10 test image of a (\w+)"'), FRAG, b3, tier='R')
    compare('literal.probability_cutoffs', [('90', '10'), ('90', '10'), ('90', '10')],
            captures(r'(?:from |below )(\d+)% to (?:the first point below )?(\d+)%'), FRAG, b3, tier='S')
    compare('literal.probability_show', ['20'], captures(r'(?:exceeds|above) (\d+)% (?:anywhere|somewhere)'),
            FRAG, b3, tier='S')
    if 'Typically, layers peak' in frag:
        # "Typically" continues the chart's different-class medians, not
        # an upper bound on individual walks. "About ten" is to the nearest ten.
        shown = ('pixels', 'b3', 'b6', 'b9')
        layer_medians = [v for s in shown if (cols := walks[s]['layer_cols'])
                         for v in np.median(walks[s]['peaks'][diff][:, cols], axis=0)]
        compare('literal.typical_layer_under_two', True,
                bool(max(layer_medians) < 2 and 'layers peak under twice' in frag), FRAG, *sources)
        compare('literal.typical_probability_about_ten', [10] * len(shown),
                [int(rounded(medians[s], -1)) for s in shown]
                if 'probability peaks at about ten times' in frag else [], FRAG, *sources)
    compare('literal.start_count', [len(STARTS)],
            [{'six': 6}.get(word, word) for word in captures(r'walked from (\w+) starts')], FRAG, *sources, tier='R')
    if 'starting points' in frag:
        compare('literal.answer_start_count', [len(STARTS)],
                [{'six': 6}.get(word, word) for word in captures(r'each from (\w+) starting points')],
                FRAG, *sources, tier='R')
    if 'data-key-band=' in frag:
        compare('literal.band_last_layer', [str(len(LAYERS))], captures(r'data-key-band="band: layers \{first\}–(\d+)\b'),
                FRAG, DOC, tier='R')
    for key, value, pattern in [
        ('refine_factor', REFINE_FACTOR, r'in (\w+) times as many steps'),
        ('temperature_divisor', TEMP_CONTROL, r'Dividing the scores by (\w+) before'),
        ('still_threshold', STILL_CUTOFF, r'below a (\w+) of the average pace'),
    ]:
        expected = {'four': 4, 'two': 2, 'quarter': .25}
        compare(f'literal.{key}', [value], [expected.get(text, text) for text in captures(pattern)], FRAG, tier='S')
    compare('literal.layer10_rounded_pace', [1.0], sorted(set(significant(walks['b9']['pace'][:, walks['b9']['score_col']].ravel(), 3)
                                                            + significant(walks['b9']['dots'].ravel(), 3))),
            FRAG, sources[-1])
    compare('literal.network_starts', [('1', '4', '7', '9', '10')],
            captures(r'the image, and layers (\d+), (\d+), (\d+), (\d+) and (\d+)'), FRAG, *sources, tier='R')
