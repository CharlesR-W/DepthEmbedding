"""Build the X4 straight-walk explorer, peak chart, facts, card and endpoint sprite.

Run from the repository root:
    uv run --quiet --with numpy --with scipy --with pillow python site/xsite/gen_x4.py
"""
import hashlib
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import softmax

from opdata import require
from xlib import Out

ID = 'x4-paths'
ROOT = Path(__file__).resolve().parents[2]
CANONICAL = Path('xp/out/x4')
MIRROR = Path('data/fetch/crw-depth-xp-results/x4')
HASHES = {
    'paths_pixels.npz': '98575a2734e8e852076c96a59946bdcd4089ebda56a6fa5f56f80475c4ccdfcb',
    'paths_stem.npz': 'd3470995c7d08dcf2695e856ad733b738466a8602d60d0fcf0db08d5a241646e',
    'paths_b3.npz': '3e40367d7ec27c7496a92754a4d5bddd8f0b4159bc09f7b1e5a1e9457d56eb26',
    'paths_b6.npz': 'a7eb15d982c143688b9540e5bceadb0ee57d463f9ab35596d2ae5adbb59d5f00',
    'paths_b8.npz': '136743026a90c1761a2301d48f1920354ca2b90ff3d58ccf54dc58f7892f7460',
    'paths_b9.npz': '20b296d257d15bd14a63517ed5e6349935cd65aa954b72c71962f3bfe59d4d69',
    'pairs.npz': '99d0ed300a28bb736f6be3d8e6493c4255693fec7afa9c32f722ba631e9a009d',
}
STARTS = ('pixels', 'stem', 'b3', 'b6', 'b8', 'b9')
LAYERS = ('stem', *(f'b{i}' for i in range(1, 10)))
SITES = (*LAYERS, 'pool', 'logits')
CLASSES = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
VIEW_STARTS = (
    ('b3', dict(id='l4', label='layer 4', at='at layer 4')),
    ('b9', dict(id='l10', label='layer 10: scores move straight', at='at layer 10')),
    ('pixels', dict(id='img', label='the image (cross-fade)', at='in the image', image=True)),
)
ALL_SOURCE = f'{CANONICAL}/paths_<start>.npz (six starts)'
EXPECTED_TEXT = {
    'pace.layers.bound': 'three', 'pace.layers.max': '2.6', 'pace.pooled.max': '3.5',
    'pace.max': '3.7', 'dots.max': '3.8', 'peak.l4.first': '1.05', 'peak.l4.scores': '1.8',
    'prob.l4': '11.4', 'prob.l10': '9.8', 'prob.img': '13.0', 'prob.l7': '13.8',
    'prob.min': '1.7', 'prob.max': '66', 'prob.beats.n': '900', 'walks.diff.n': '900',
    'soft.l4.sharper': '98', 'soft.l4.ratio': '1.38', 'temp.l4': '5.8',
    'still.layers.max_steps': '6', 'refine.pace_increase': '0.09', 'refine.pairs': '50',
    'jvp.l4.scores': '1.8%', 'jvp.l4.p99': '8.9%', 'classdiff.l1.max': '5.1',
    'stretch.l4.median': '1.6', 'stretch.max': '3.6', 'relu.step_any': '99.9%',
    'margin.min_obs': '0.066', 'map.l4': '5.3', 'map.raw.l4': '1.5', 'map.l10': '5.5',
    'ex.l4.cliff_steps': '9', 'ex.l10.cliff_steps': '20', 'ex.l4.max': '1.8',
    'affine.step_dev': '0.00018', 'grid.steps': '256',
}


def path_source(start, fields):
    return f'{CANONICAL}/paths_{start}.npz:{fields}'


def checked_archive(name):
    # the run's own output, or the staged copy of it; every copy present must match the pinned hash
    found = [c for c in (ROOT / CANONICAL / name, ROOT / MIRROR / name) if c.exists()]
    require(found, f'{name}: not found under {CANONICAL} or {MIRROR}')
    for candidate in found:
        with candidate.open('rb') as f:
            actual = hashlib.file_digest(f, 'sha256').hexdigest()
        require(actual == HASHES[name], f'{candidate}: SHA-256 {actual}, expected {HASHES[name]}')
    return np.load(found[0], allow_pickle=False)


def pace(d):
    d = np.asarray(d, dtype=np.float64)
    mean = d.mean(axis=-1, keepdims=True)
    require(np.isfinite(d).all() and (d >= 0).all() and (mean > 0).all(),
            'pace requires finite nonnegative steps with a positive mean')
    return d / mean


def probability_peak(p):
    steps = 0.5 * np.abs(np.diff(p, axis=-2)).sum(axis=-1)
    return pace(steps).max(axis=-1)


def load_paths(ids, kind, labels):
    paths = {}
    common = ('sites', 's256', 's64', 'd_raw', 'd1024_raw', 'ref_rows', 'speed', 'gain_raw',
              'logits', 'pred', 'taps', 'relu_prev')
    extra = {
        'pixels': ('margin', 'probe_idx'),
        'b3': ('chain', 'emb_site_y', 'd64_raw', 'jvp_fd_med', 'jvp_fd_p99', 'images'),
        'b9': ('chain', 'emb_site_y'),
    }
    for start in STARTS:
        with checked_archive(f'paths_{start}.npz') as z:
            for key, expected in (('pair_idx', ids), ('kind', kind), ('labels', labels)):
                require(np.array_equal(z[key], expected), f'{start}: {key} differs from pairs.npz')
            path = {key: z[key] for key in (*common, *extra.get(start, ()))}
        paths[start] = path
        sites = path['sites'].tolist()
        require(len(path['s256']) == 257 and len(path['s64']) == 65, f'{start}: unexpected grids')
        ref = path['ref_rows']
        require(ref.shape == (50,) and np.unique(ref).size == 50 and ((0 <= ref) & (ref < len(kind))).all()
                and np.array_equal(ref, paths['pixels']['ref_rows']), f'{start}: unexpected refined rows')
        d = path.pop('d_raw').astype(np.float64)
        p = path['prob'] = softmax(path['logits'].astype(np.float64), axis=-1)
        path['pace'] = pace(d)
        path['peak'] = path['pace'].max(axis=-1)
        path['prob_peak'] = probability_peak(p)
        refined = pace(path.pop('d1024_raw')).max(axis=-1)
        path['refine_increase'] = (refined - path['peak'][ref]).max()
        path['stretch'] = np.exp(np.ptp(path.pop('gain_raw')[:, 0, :].astype(np.float64), axis=-1))
        speed = path.pop('speed').astype(np.float64)
        if start == 'b9':
            relative_range = np.ptp(speed, axis=-1) / speed.mean(axis=-1)
            require((relative_range < 1e-6).all(), f'b9: speed relative range reaches {relative_range.max()}')
        m = sites.index('logits')
        path['dots'] = speed[:, m] / (256 * d[:, m].mean(axis=-1, keepdims=True))
        require(np.isfinite(path['dots']).all() and (path['dots'] >= 0).all(), f'{start}: invalid score dots')
        path['sites'] = sites
        path['layers'] = [i for i, site in enumerate(sites) if site in LAYERS]
    return paths


def fmt(value, digits, *, pct=False):
    v = Decimal(float(value) * 100 if pct else float(value))
    rounded = v.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return format(rounded if rounded else abs(rounded), ',f') + ('%' if pct else '')


def sig(values, digits):
    values = np.asarray(values)
    return np.fromiter((float(format(v, f'.{digits}g')) for v in values.flat), dtype=float).reshape(values.shape)


def choose_rows(z, kind):
    score_peak = z['peak'][:, z['sites'].index('logits')]
    rows = []
    for code in (1, 0):
        ranked = sorted(np.flatnonzero(kind == code).tolist(), key=lambda row: (score_peak[row], row))
        rows.extend([ranked[74], ranked[149]])
    require(rows == [241, 293, 44, 96], f'unexpected explorer rows: {rows}')
    return rows


def make_view(z, start, row, a):
    where = f'{start} row {row}'
    layer_pace = z['pace'][row, z['layers']]
    layer_numbers = [LAYERS.index(z['sites'][i]) + 1 for i in z['layers']]
    layers = [f'layer {n}' for n in layer_numbers]
    band_key = f'band: layers {layer_numbers[0]}–10 on this same walk, slowest to fastest' if layers else None
    score = z['pace'][row, z['sites'].index('logits')]
    dots = z['dots'][row]
    hi = layer_pace.max(axis=0) if layers else None
    lo = layer_pace.min(axis=0) if layers else None
    require(all(np.max(v) <= 3 for v in (hi, score, dots) if v is not None), f'{where}: pace exceeds chart range')

    p = z['prob'][row]
    pa = p[:, a]
    name = CLASSES[a]
    require(pa[0] >= 0.9, f'{where}: {name} starts at {pa[0]:.8g}, below 90%')
    band = None
    under10 = np.flatnonzero(pa < 0.1)
    if under10.size:
        band = [int(np.flatnonzero(pa < 0.9)[0]), int(under10[0])]
        pin_a = f'{name}: 90% → 10% in {band[1] - band[0]} steps'
    elif pa.min() >= 0.9:
        pin_a = f'{name} stays above 90%'
    else:
        pin_a = f'{name} dips to {fmt(pa.min(), 0, pct=True)}'

    winners = z['logits'][row].argmax(axis=-1)
    route = ' → '.join(CLASSES[i] for i in winners[np.r_[True, winners[1:] != winners[:-1]]])
    if start == 'b9':
        pin_b = dict(text='scores: an even pace throughout', k=None, v=1)
    else:
        curves = np.vstack([layer_pace, score])
        i, k = np.unravel_index(curves.argmax(), curves.shape)
        v = curves[i, k]
        site = (*layers, 'scores')[i]
        pin_b = dict(text=f'largest step: ×{fmt(v, 1)} ({site})', k=int(k), v=v)
    return dict(layers=layers, bandKey=band_key,
                lo=sig(lo, 3) if layers else None, hi=sig(hi, 3) if layers else None,
                layerPace=sig(layer_pace, 3), score=sig(score, 3), dots=sig(dots, 3),
                prob=[[i, sig(p[:, i], 3)] for i in range(len(CLASSES)) if p[:, i].max() > 0.2],
                band=band, route=route, pinA=pin_a, pinB=pin_b)


def walk_payload(paths, rows, labels, sprite):
    pairs, views = [], []
    for row in rows:
        a, b = map(int, labels[row])
        pairs.append(dict(row=row, a=a, b=b, label=f'{CLASSES[a]} → {CLASSES[b]}'))
        views.append([make_view(paths[start], start, row, a) for start, _ in VIEW_STARTS])
    return dict(classes=CLASSES, sprite=f'assets/fig/{sprite.name}', pairs=pairs, views=views,
                starts=[obj for _, obj in VIEW_STARTS],
                note='Different classes, then the same class: in each, a pair whose largest score step from layer 4 is typical, then the pair where it is largest. Not chosen by probability.')


def peaks_payload(paths, diff):
    series = []
    for start, label, short, key in (
        ('pixels', 'walk drawn in the image', 'image', 'wimg'),
        ('b3', 'drawn at layer 4', 'layer 4', 'wl4'),
        ('b6', 'drawn at layer 7', 'layer 7', 'wl7'),
        ('b9', 'drawn at layer 10 (scores move straight)', 'layer 10', 'wl10'),
    ):
        z = paths[start]
        sites = z['sites']
        first = len(SITES) - len(sites)
        require(tuple(sites) == SITES[first:], f'{start}: unexpected supporting chart sites: {sites}')
        values = np.column_stack([z['peak'][diff], z['prob_peak'][diff]])
        require(((1 <= values) & (values <= 72)).all(),
                f'{start}: peak outside [1, 72]: {values.min()}, {values.max()}')
        prefix = [None] * first
        series.append(dict(label=label, short=short, set=key,
                           y=prefix + np.median(values, axis=0).tolist(),
                           pairs=[prefix + row for row in sig(values, 4).tolist()]))
    x = [str(i) for i in range(1, 11)] + ['pooled', 'scores', 'class prob.']
    return dict(x=x, xTick=x[:-1] + ['class\nprob.'], xShort=x, xRotate=True, xKeep=[9, 10, 11, 12], ends=[],
                xlabel='layer, then the network’s outputs', ylabel='largest step ÷ the walk’s average step',
                ylog=2, yrange=[1, 20], yticks=[1, 2, 4, 8, 16], ytickFmt='×{v}', valueFmt='×{v}',
                pairsRange=dict(yrange=[1, 72], yticks=[1, 2, 4, 8, 16, 32, 64]),
                atText='Largest step at', idleText='Point at a stage to read the values there',
                pairsLabel='Show single walks', valueList=True, series=series)


def add_facts(out, paths, ids, labels, same, diff, walk):
    def fact(key, value, source, *, tier='P', digits=None, pct=False):
        out.fact(key, value, tier=tier, source=source)
        if digits is not None or pct:
            out.facts[key]['text'] = fmt(value, digits if digits is not None else 0, pct=pct)

    img, l4, l10 = (paths[s] for s in ('pixels', 'b3', 'b9'))
    pair_source = f'{CANONICAL}/pairs.npz'
    fact('pairs.per_kind', int(same.sum()), f'{pair_source}:kind; count per stratum')
    fact('pairs.unique_endpoints', np.unique(ids).size, f'{pair_source}:pair_idx; distinct test image IDs', tier='R')
    fact('pairs.margin_min', 1e-3, 'xp/stage_x4.py:MARGIN_MIN; configured eligibility criterion', tier='S', digits=3)
    fact('paths.total', len(ids) * len(paths), f'{ALL_SOURCE}:pair_idx; pairs × starts')
    fact('probe.n', len(img['probe_idx']), path_source('pixels', 'probe_idx length'), tier='R')
    fact('grid.steps', len(img['s256']) - 1, path_source('pixels', 's256 length minus one'), tier='R')
    fact('grid.draw', len(img['s64']), path_source('pixels', 's64 length'), tier='R')
    fact('emb.k', l4['emb_site_y'].shape[-1], path_source('b3', 'emb_site_y coordinate count'), tier='R')
    fact('emb.perplexity', 100, 'xp/stage_x4.py:KERNEL = ea100; configured Shannon-kernel perplexity', tier='S')
    fact('margin.min_obs', img['margin'][:, [0, 256]].min(), path_source('pixels', 'margin; min at endpoints'), digits=3)

    layers_max = max(z['peak'][:, z['layers']].max() for z in paths.values() if z['layers'])
    bound = int(layers_max) + 1
    require(bound == 3 and layers_max < 3, f'unexpected layer-pace bound: {layers_max}')
    fact('pace.layers.bound', bound, f'{ALL_SOURCE}:d_raw; smallest integer strictly above pace.layers.max')
    out.facts['pace.layers.bound']['text'] = 'three'
    fact('pace.layers.max', layers_max, f'{ALL_SOURCE}:d_raw; max peak pace at layers 1–10', digits=1)
    fact('pace.pooled.max', max(z['peak'][:, z['sites'].index('pool')].max() for z in paths.values()),
         f'{ALL_SOURCE}:d_raw at pool; max peak pace', digits=1)
    fact('pace.max', max(z['peak'].max() for z in paths.values()), f'{ALL_SOURCE}:d_raw; max peak pace at any site', digits=1)
    fact('dots.max', max(z['dots'].max() for z in paths.values()),
         f'{ALL_SOURCE}:speed and d_raw at logits; max speed divided by 256 × mean step', digits=1)
    fact('still.layers.max_steps', max((z['pace'][:, z['layers']] < 0.25).sum(axis=-1).max()
                                       for z in paths.values() if z['layers']),
         f'{ALL_SOURCE}:d_raw; max per-walk count with pace < 0.25 at layers 1–10')
    affine_dev = np.abs(l10['pace'] - 1).max()
    require(affine_dev < 1e-3, f'b9: step pace deviation is {affine_dev}')
    fact('affine.step_dev', affine_dev, path_source('b9', 'd_raw; max absolute deviation of pace from 1'), digits=5)
    for key, site, digits in (('first', 'b4', 2), ('scores', 'logits', 1)):
        fact(f'peak.l4.{key}', np.median(l4['peak'][diff, l4['sites'].index(site)]),
             path_source('b3', f'd_raw at {site}; median peak pace over different-class walks'), digits=digits)

    prob_src = f'{ALL_SOURCE}:logits; peak total-variation pace, different-class walks'
    p4, p10 = l4['prob_peak'][diff], l10['prob_peak'][diff]
    for start, key in (('pixels', 'img'), ('b3', 'l4'), ('b6', 'l7'), ('b9', 'l10')):
        fact(f'prob.{key}', np.median(paths[start]['prob_peak'][diff]),
             path_source(start, 'logits; median peak total-variation pace, different-class walks'), digits=1)
    fact('prob.min', min(z['prob_peak'][diff].min() for z in paths.values()), prob_src + '; min', digits=1)
    fact('prob.max', max(z['prob_peak'][diff].max() for z in paths.values()), prob_src + '; max', digits=0)
    fact('prob.beats.n', sum(np.count_nonzero(z['prob_peak'][diff] > z['peak'][diff].max(axis=-1))
                             for z in paths.values()), prob_src + '; count exceeding all recorded sites (d_raw)')
    fact('walks.diff.n', int(diff.sum()) * len(paths), f'{ALL_SOURCE}:kind; different-class pairs × starts')
    paired_src = f'{CANONICAL}/paths_b3.npz and paths_b9.npz:logits; paired different-class probability peaks'
    fact('soft.l4.sharper', np.count_nonzero(p4 > p10), paired_src + '; count layer 4 > layer 10')
    fact('soft.l4.ratio', np.median(p4 / p10), paired_src + '; median layer 4 ÷ layer 10', digits=2)
    fact('temp.l4', np.median(probability_peak(softmax(l4['logits'][diff].astype(np.float64) / 2, axis=-1))),
         path_source('b3', 'logits / 2 before softmax; median probability peak, different-class walks'), digits=1)
    z = paths['stem']['logits'].astype(np.float64)
    i = np.flatnonzero(diff)
    score_diff = z[i, :, labels[i, 0]] - z[i, :, labels[i, 1]]
    fact('classdiff.l1.max', pace(np.abs(np.diff(score_diff, axis=-1))).max(),
         path_source('stem', 'logits and labels; max pace of endpoint-class score difference, different-class walks'), digits=1)

    fact('refine.pace_increase', max(z['refine_increase'] for z in paths.values()),
         f'{ALL_SOURCE}:d1024_raw, d_raw[ref_rows]; largest increase in peak pace', digits=2)
    fact('refine.pairs', len(img['ref_rows']), f'{ALL_SOURCE}:ref_rows; distinct rows shared by all starts')
    for key, field in (('scores', 'jvp_fd_med'), ('p99', 'jvp_fd_p99')):
        fact(f'jvp.l4.{key}', l4[field][l4['sites'].index('logits')], path_source('b3', f'{field} at logits'),
             tier='S', digits=1, pct=True)
    fact('stretch.l4.median', np.median(l4['stretch'][diff]),
         path_source('b3', 'gain_raw[:,0,:]; median exp(range of log gain to scores), different-class walks'), digits=1)
    fact('stretch.max', max(z['stretch'].max() for z in paths.values()),
         f'{ALL_SOURCE}:gain_raw[:,0,:]; max exp(range of log gain to scores)', digits=1)
    fact('relu.step_any', min((z['relu_prev'] > 0).mean(dtype=np.float64) for z in paths.values() if z['taps'].size),
         f'{ALL_SOURCE}:relu_prev; min across nonempty starts of the fraction of walk × tap × step entries > 0',
         digits=1, pct=True)

    for start, key in (('b3', 'l4'), ('b9', 'l10')):
        z = paths[start]
        y = z['emb_site_y'][z['chain'].tolist().index('b9'), diff].astype(np.float64)
        steps = np.linalg.norm(np.diff(y, axis=-2), axis=-1)
        fact(f'map.{key}', np.median(pace(steps).max(axis=-1)),
             path_source(start, 'emb_site_y at b9; median peak Euclidean pace in 16 coordinates, different-class walks'), digits=1)
    fact('map.raw.l4', np.median(pace(l4['d64_raw'][diff, l4['sites'].index('b9')]).max(axis=-1)),
         path_source('b3', 'd64_raw at b9; median peak pace on 64 steps, different-class walks'), digits=1)
    for start in ('pixels', 'b3', 'b6', 'b8'):
        leave = (paths[start]['pred'][same] != labels[same, :1]).any(axis=-1)
        count = start == 'b8'
        fact(f'leaves.{start}.{"n" if count else "share"}', np.count_nonzero(leave) if count else leave.mean(),
             path_source(start, 'pred, labels, kind; same-class walks where another class ever wins'), pct=not count)
    for start in ('pixels', 'b3', 'b9'):
        other = (paths[start]['pred'][diff, :, None] != labels[diff, None]).all(axis=-1).any(axis=-1)
        fact(f'third.{start}.share', other.mean(),
             path_source(start, 'pred, labels, kind; different-class walks where a third class ever wins'), pct=True)
    for view, (start, cfg) in zip(walk['views'][0][:2], VIEW_STARTS):
        require(view['band'] is not None, f'{start}: default pair has no probability cliff')
        first, last = view['band']
        fact(f'ex.{cfg["id"]}.cliff_steps', last - first,
             path_source(start, 'logits, row 241; steps between first p_A < 90% and first p_A < 10%'))
    fact('ex.l4.max', walk['views'][0][0]['pinB']['v'], path_source('b3', 'd_raw, row 241; max pace at later layers and scores'), digits=1)
    for key, expected in EXPECTED_TEXT.items():
        record = out.facts[key]
        require(record['text'] == expected, f'{key}: {record["value"]} prints {record["text"]!r}, expected {expected!r}')


def build_card(out):
    def token(key):
        return '{{fact:x.' + ID + '.' + key + '}}'

    card = dict(
        title='When the network changes its answer, do its activations jump too?',
        answer='Not in a burst across a whole layer: over {T}paths.total{E} straight walks, no step at layers 1–10 was even {T}pace.layers.bound{E} times that layer’s average, yet a class probability could fall sharply.'.replace('{T}', '{{fact:x.' + ID + '.').replace('{E}', '}}'),
        numbers=[f'Largest step at layers 1–10: ×{token("pace.layers.max")} the walk’s average',
                 f'Class probability’s largest step: ×{token("prob.l4")} (median, from layer 4)',
                 f'From layer 10, scores moving evenly: still ×{token("prob.l10")}'],
    )
    thumb = out.fig_path('thumb')
    if thumb.is_file():
        card['thumb'] = f'assets/fig/{thumb.name}'
    return card


def main():
    with checked_archive('pairs.npz') as z:
        ids, kind, labels = (z[k] for k in ('pair_idx', 'kind', 'labels'))
    same, diff = kind == 0, kind == 1
    require(len(kind) == 300 and same.sum() == diff.sum() == 150, 'expected 150 pairs of each kind')
    require(np.array_equal(same, labels[:, 0] == labels[:, 1]), 'pair kinds disagree with labels')
    paths = load_paths(ids, kind, labels)
    rows = choose_rows(paths['b3'], kind)
    out = Out(ID)
    sprite = out.fig_path('ends', '.png')
    walk = walk_payload(paths, rows, labels, sprite)
    add_facts(out, paths, ids, labels, same, diff, walk)
    out.chart('walk', walk)
    out.chart('peaks', peaks_payload(paths, diff))
    out.chart('card', build_card(out))

    tiles = paths['b3']['images'][rows]
    require(tiles.shape == (4, 2, 3, 32, 32) and tiles.dtype == np.uint8, 'unexpected endpoint image format')
    strip = np.concatenate(tiles.reshape(8, 3, 32, 32).transpose(0, 2, 3, 1), axis=1)
    Image.fromarray(strip).save(sprite)
    out.write()

    print(f'Chosen rows: {rows}')
    for pair, views in zip(walk['pairs'], walk['views']):
        for start, view in zip(walk['starts'], views):
            print(f'{pair["row"]} {start["id"]} | {view["route"]} | {view["pinA"]} | {view["pinB"]["text"]}')
    for key, fact in out.facts.items():
        print(f'{key}: {fact["text"]}')


if __name__ == '__main__':
    main()
