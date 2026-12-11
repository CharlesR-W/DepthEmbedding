"""Build the centroid-patching story page's charts, facts and card (Experiments entry `cg-patching`).

Reads only cg/results/pooled.json (written by cg/analyze_cg.py from the 40 Modal units; cg/SPEC.md, cg/FINDINGS.md).
Every method present in the file is used; a method missing at a layer is a gap in its line.

Run from the repository root:
    uv run --with numpy python site/xsite/gen_cg.py
"""
import hashlib
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import gen_cg_carry
from opdata import require
from xlib import Out

ID = 'cg-patching'
ROOT = Path(__file__).resolve().parents[2]
FRAG = f'site/content/experiments/{ID}.html'
POOLED = 'cg/results/pooled.json'
# Pin the input; update the hash deliberately when cg/analyze_cg.py is rerun.
POOLED_SHA256 = 'c254545ab9487ce3a040a19cdebd1a90428c69c0e2db8b1d268faddd3677ffe7'
SITES = ('stem', *(f'b{i}' for i in range(1, 10)))          # layer 1 = stem, layer k + 1 = b_k
TARGETS = ('8', '16', '32', '64', '128')
MAIN_TARGET = '32'
VARIANT = 'raw'           # the plain mean of the fitted members (cg/stage_cg.py); 'resc' rescales it to their median norm
OTHER_VARIANT = 'resc'    # quoted once, in a note, to show it tells the same story
# Which centroid variant the pooled defect fields come from (analyze_cg.py: 'raw' since the 2026-12-10 rerun).
# Only used to describe the source.
DEFECT_VARIANT = 'raw'

# (id, label, short label for phones, colour set, dash, width). Order = order in the hover list.
MAIN = (
    ('td_pairs', 'through-depth clusters (1…ℓ)', 'through-depth', 'c10', None, 3),
    ('persite', 'layer ℓ’s own neighbour graph', 'own graph', 'c100', None, 2),
    ('sph', 'spherical k-means at layer ℓ', 'sph. k-means', 'in32', None, 2),
    ('sc_act', 'Michaud et al. (adapted)', 'Michaud adapt.', 'anim', None, 2),
    ('sc_grad', 'Michaud et al., grads (labels)', 'Michaud grad.', 'veh', 'dash', 2),
    ('ball', 'nearest-neighbour balls at ℓ', 'balls', 'c100c', None, 2),
    ('td_full', 'all layers + output', 'all layers', 'svhn', 'dot', 2),
    ('td_full_src', 'all layers, assigned at ℓ', 'all-layer at ℓ', 'svhn', 'dash', 2),
    ('logit', 'k-means on the output scores', 'output k-means', 'rand', 'dash', 2),
)
EXTRA = (
    ('td_traj', 'through-depth, whole paths', 'whole paths', 'c10', 'dash', 1.3),
    ('td_site', 'through-depth coordinates at ℓ', 'td coords at ℓ', 'c10', 'dot', 1.3),
    ('avgwalk', 'average graph of layers ℓ−2…ℓ', 'avg graph', 'c100', 'dash', 1.3),
    ('pca', 'k-means on 32 principal comps.', 'PCA k-means', 'in32', 'dash', 1.3),
    ('pixball', 'neighbour balls in pixels', 'pixel balls', 'c100c', 'dot', 1.3),
    ('class', 'class labels', 'class labels', 'rand', 'dot', 1.3),
)
RANDOM = ('rand', 'random sets (through-depth sizes)', 'random sets', 'rand', None, 2)
# Groupings made from the network's activations at layers <= l, without labels or later layers.
ACTIVATION = ('td_pairs', 'td_traj', 'td_site', 'persite', 'avgwalk', 'sph', 'pca', 'sc_act', 'ball')
ALONE = ('persite', 'sph', 'pca', 'sc_act')                    # made from layer l alone
REFERENCE = ('td_full', 'logit', 'class')                       # use later layers, the output or the labels
LAYERS = {name: i for i, name in enumerate(SITES, 1)}


def fmt(value, digits, *, pct=False):
    """Round once from the unrounded value, halves away from zero; U+2212 for negatives."""
    v = Decimal(float(value) * 100 if pct else float(value))
    r = v.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return (format(r if r else abs(r), 'f') + ('%' if pct else '')).replace('-', '−')


def signed(value, digits=2):
    text = fmt(value, digits)
    return text if text.startswith('−') or text.strip('0.') == '' else '+' + text


def load():
    raw = (ROOT / POOLED).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(digest == POOLED_SHA256, f'{POOLED}: sha256 {digest} differs from the pinned {POOLED_SHA256}')
    doc = json.loads(raw)
    require(set(doc['pooled']) == set(SITES), f'{POOLED}: unexpected sites {sorted(doc["pooled"])}')
    return doc


def cell(pooled, site, target, method, key, variant=VARIANT):
    """The pooled record of one method at one site, or None where it was not computed."""
    rec = pooled[site][target].get(method)
    if rec is None:
        return None
    return rec[variant].get(key) if variant else rec.get(key)


def present(pooled, method):
    return any(method in pooled[s][t] for s in SITES for t in TARGETS)


def counts_text(rec):
    n, below, above = rec['n'], rec['n_below'], rec['n_above']
    if below == n:
        return f'gentler in all {n}'
    if above == n:
        return f'harsher in all {n}'
    parts = [f'gentler in {below}'] * bool(below) + [f'harsher in {above}'] * bool(above)
    return ', '.join(parts) + f' of {n}' if parts else f'clear in none of {n}'


def series(pooled, target, spec, key, *, kind):
    """One chart line: the replicate mean, the lowest and highest replicate, and the readout strings."""
    method, label, short, colour, dash, width = spec
    mean, lo, hi, disp = [], [], [], []
    for site in SITES:
        rec = cell(pooled, site, target, method, key)
        if kind == 'ref' and site == 'stem':     # layer 1 has no through-depth clusters, so its reference differs
            rec = None
        if rec is None:
            mean.append(None); lo.append(None); hi.append(None); disp.append('')
            continue
        f = 100 if kind == 'kept' else 1         # top-1 kept is plotted in percent
        mean.append(round(f * rec['mean'], 4)); lo.append(round(f * rec['min'], 4)); hi.append(round(f * rec['max'], 4))
        if kind == 'kept':
            disp.append(f'{fmt(rec["mean"], 0, pct=True)} ({fmt(rec["min"], 0, pct=True)}–{fmt(rec["max"], 0, pct=True)})')
        elif kind == 'ref':
            disp.append(f'{signed(rec["mean"])} ({counts_text(rec)})')
        else:
            disp.append(f'{signed(rec["mean"])} ({signed(rec["min"])} to {signed(rec["max"])})')
    out = dict(label=label, short=short, set=colour, y=mean, pairs=[lo, hi], display=disp)
    if dash:
        out['dash'] = dash
    if width != 2:
        out['width'] = width
    return out


def chart(pooled, target, key, kind, groups, extra, yrange, yticks, floor, ylabel, *, random=False):
    main = [series(pooled, target, s, key, kind=kind) for s in groups if present(pooled, s[0])]
    more = [series(pooled, target, s, key, kind=kind) for s in extra if present(pooled, s[0])]
    if random:
        main.append(series(pooled, target, RANDOM, key, kind=kind))
    spec = dict(x=[str(i) for i in range(1, 11)], xlabel='layer of the move (1 = stem)', atText='Values at layer', ylabel=ylabel,
                yrange=yrange, yticks=yticks, ends=[], valueList=True, series=main, extra=more,
                extraLabel=f'Show {len(more)} more groupings', pairsLabel='Show lowest and highest replicate',
                idleText='Point at a layer to read the values there (mean, then the range over replicates)')
    if kind == 'ref':
        spec['idleText'] = 'Point at a layer to read the values there (mean, then in how many replicates it is clear)'
    if floor:
        spec['floor'] = floor
    return spec


def span(values):
    values = [v for v in values if v is not None]
    require(values, 'empty range')
    return min(values), max(values)


def scale(pooled, key, methods, targets, step):
    """A fixed y-range (multiples of step) holding every plotted mean, minimum and maximum."""
    vals = [r[q] for s in SITES for t in targets for m in methods
            if (r := cell(pooled, s, t, m, key)) is not None for q in ('min', 'max')]
    lo, hi = math.floor(min(vals) / step) * step, math.ceil(max(vals) / step) * step
    return [lo, hi], [v * step for v in range(int(lo / step), int(hi / step) + 1)]


def facts(out, doc):
    p, T = doc['pooled'], MAIN_TARGET
    src = f'{POOLED}:pooled'

    def fact(name, value, digits, source, *, tier='P', pct=False):
        out.fact(name, value, tier=tier, source=source)
        out.facts[name]['text'] = fmt(value, digits, pct=pct) if digits is not None else out.facts[name]['text']

    def means(methods, layers, key='vs_rand', field='mean', target=T):
        return [r[field] for m in methods for l in layers
                if (r := cell(p, SITES[l - 1], target, m, key)) is not None]

    def pair(name, methods, layers, digits, what, key='vs_rand', pct=False, field='mean', target=T):
        lo, hi = span(means(methods, layers, key, field, target))
        where = f'{src}[{",".join(SITES[l - 1] for l in layers)}][{target}][{"|".join(methods)}].{VARIANT}.{key}.{field}'
        fact(f'{name}.lo', lo, digits, f'{where}; min ({what})', pct=pct)
        fact(f'{name}.hi', hi, digits, f'{where}; max ({what})', pct=pct)

    ref_methods = [m for m in p['b5'][T] if m != 'rand']
    reps = {len(p[s][t][m]['k_l']) for s in SITES for t in TARGETS for m in p[s][t]}
    require(len(reps) == 1, f'unequal replicate counts {reps}')
    fact('rep.n', reps.pop(), None, f'{src}[*][*][*].k_l; replicates per cell')
    fact('rep.seeds', len(doc['info']), None, f'{POOLED}:info; networks (training seeds)')
    fact('rep.splits', len({sp for net in doc['info'].values() for sp in net}), None, f'{POOLED}:info[*]; fit/score splits')
    fact('img.fit', 2000, None, 'cg/SPEC.md: fit set P (the published 2,000-image probe) and P2', tier='S')
    fact('img.eval', 2000, None, 'cg/SPEC.md: scoring set H (2,000 other CIFAR-10 test images) and H2', tier='S')
    fact('img.eval_class', 200, None, 'cg/SPEC.md: H has 200 images per class', tier='S')
    fact('k.vote', 15, None, 'cg/stage_cg.py:VOTE_K', tier='S')
    fact('alphas', '0.25, 0.5, 0.75 and 1', None, 'cg/stage_cg.py:ALPHAS', tier='S')

    for t in TARGETS:
        fact(f'k.t{t}' if t != T else 'k.target', int(t), None, f'{src}[*][{t}]; target cluster count')
    fact('pca.k', 32, None, 'cg/stage_cg.py docstring: pca = k-means on the first 32 principal components', tier='S')
    fact('sc.starts', 30, None, 'cg/stage_cg.py: SpectralClustering(n_init=30)', tier='S')
    fact('grid.n', 7, None, 'cg/analyze_cg.py:N_GRID', tier='S')
    fact('boot.n', 1000, None, 'cg/analyze_cg.py:N_BOOT', tier='S')
    fact('kl.floor', '10⁻⁹', None, 'cg/analyze_cg.py:FLOOR', tier='S')
    k_l = [k for s in SITES for k in p[s][T]['rand']['k_l']]
    fact('k.lo', min(k_l), None, f'{src}[*][{T}][rand].k_l; min over layers and replicates')
    fact('k.hi', max(k_l), None, f'{src}[*][{T}][rand].k_l; max over layers and replicates')

    act = [m for m in ACTIVATION if present(p, m)]
    pair('stem', act, [1], 2, 'activation groupings at layer 1')
    pair('early', act, [2, 3, 4], 2, 'activation groupings at layers 2-4')
    pair('late', act, [6, 7, 8, 9], 1, 'activation groupings at layers 6-9')
    pair('l9', act, [9], 1, 'activation groupings at layer 9')
    cells = [cell(p, SITES[l - 1], T, m, 'vs_rand') for m in act for l in range(5, 11)]
    cells = [r for r in cells if r is not None]
    fact('late.cells', len(cells), None, f'{src}[b4..b9][{T}][activation groupings].{VARIANT}.vs_rand; cells')
    fact('late.all', sum(r['n_below'] == r['n'] for r in cells), None,
         f'{src}[b4..b9][{T}][activation groupings].{VARIANT}.vs_rand.n_below == n; count')
    td9 = cell(p, 'b8', T, 'td_pairs', 'vs_rand')['mean']
    fact('td.l9', td9, 1, f'{src}[b8][{T}][td_pairs].{VARIANT}.vs_rand.mean')
    fact('td.l9.times', math.exp(-td9), 0, f'{src}[b8][{T}][td_pairs].{VARIANT}.vs_rand.mean; exp(-mean)')

    pair('alone', [m for m in ALONE if present(p, m)], range(2, 11), 1,
         'layer-alone groupings vs through-depth', key='vs_ref')
    pair('own', ['persite'], range(5, 11), 2, 'own graph vs through-depth at layers 5-10', key='vs_ref')
    pair('ref', [m for m in REFERENCE if present(p, m)], [7, 8, 9], 1,
         'output/label groupings vs through-depth at layers 7-9', key='vs_ref')
    # All-layers clusters assigned from layer l alone (td_full_src) against through-depth, the own graph and the rest.
    for layer in (7, 8, 9, 10):
        site = SITES[layer - 1]
        fact(f'src.l{layer}', cell(p, site, T, 'td_full_src', 'vs_ref')['mean'], 2,
             f'{src}[{site}][{T}][td_full_src].{VARIANT}.vs_ref.mean')
    fact('src.below', min(cell(p, SITES[l - 1], T, 'td_full_src', 'vs_ref')['n_below'] for l in (7, 8, 9)), None,
         f'{src}[b6,b7,b8][{T}][td_full_src].{VARIANT}.vs_ref.n_below; min')
    own = [cell(p, SITES[l - 1], T, 'td_full_src', 'vs_ref')['mean'] - cell(p, SITES[l - 1], T, 'persite', 'vs_ref')['mean']
           for l in (8, 9)]
    fact('srcown.lo', min(own), 1, f'{src}[b7,b8][{T}][td_full_src - persite].{VARIANT}.vs_ref.mean; min')
    fact('srcown.hi', max(own), 1, f'{src}[b7,b8][{T}][td_full_src - persite].{VARIANT}.vs_ref.mean; max')
    fact('kept.src.l9', cell(p, 'b8', T, 'td_full_src', 'kept_a1')['mean'], 0,
         f'{src}[b8][{T}][td_full_src].{VARIANT}.kept_a1.mean', pct=True)
    fact('kept.own.l9', cell(p, 'b8', T, 'persite', 'kept_a1')['mean'], 0,
         f'{src}[b8][{T}][persite].{VARIANT}.kept_a1.mean', pct=True)
    other = [r['mean'] for m in act for l in (6, 7, 8, 9)
             if (r := cell(p, SITES[l - 1], T, m, 'vs_rand', OTHER_VARIANT)) is not None]
    where = f'{src}[b5..b8][{T}][activation groupings].{OTHER_VARIANT}.vs_rand.mean'
    fact('late.other.lo', min(other), 1, f'{where}; min')
    fact('late.other.hi', max(other), 1, f'{where}; max')
    pair('pix.t128', ['pixball'], range(4, 11), 1, 'pixel balls vs random at layers 4-10, k=128', target='128')

    pair('kept.rand', ['rand'], range(1, 11), 0, 'random sets, top-1 kept', key='kept_a1', pct=True)
    pair('kept.rand.early', ['rand'], [1, 2, 3, 4], 1, 'random sets, top-1 kept at layers 1-4', key='kept_a1', pct=True)
    pair('kept.early', act, [1, 2, 3, 4], 1, 'activation groupings, top-1 kept at layers 1-4', key='kept_a1', pct=True)
    fact('kept.td.l9', cell(p, 'b8', T, 'td_pairs', 'kept_a1')['mean'], 0, f'{src}[b8][{T}][td_pairs].{VARIANT}.kept_a1.mean', pct=True)
    fact('kept.td.l10', cell(p, 'b9', T, 'td_pairs', 'kept_a1')['mean'], 0, f'{src}[b9][{T}][td_pairs].{VARIANT}.kept_a1.mean', pct=True)
    fact('kept.full.l6', cell(p, 'b5', T, 'td_full', 'kept_a1')['mean'], 0, f'{src}[b5][{T}][td_full].{VARIANT}.kept_a1.mean', pct=True)

    nonrand = [m for m in ref_methods if present(p, m)]
    pair('disp', nonrand, range(1, 11), 2, 'median displacement at alpha=1 / D, all groupings', key='disp_a1')
    pair('disp.rand', ['rand'], range(1, 11), 2, 'median displacement at alpha=1 / D, random sets', key='disp_a1')

    def defect(name, layers, what):
        vals = [p[SITES[l - 1]][T][m]['defect_logits_vs_rand']['geomean'] for m in act for l in layers
                if m in p[SITES[l - 1]][T] and 'defect_logits_vs_rand' in p[SITES[l - 1]][T][m]]
        lo, hi = span(vals)
        where = f'{src}[{",".join(SITES[l - 1] for l in layers)}][{T}][activation groupings].defect_logits_vs_rand.geomean ({DEFECT_VARIANT} centroid)'
        fact(f'{name}.lo', lo, 2, f'{where}; min ({what})')
        fact(f'{name}.hi', hi, 2, f'{where}; max ({what})')
    defect('defect.l67', [6, 7], 'layers 6-7')
    defect('defect.other', [1, 2, 3, 4, 5, 8, 9], 'layers 1-5 and 8-9')


def token(key):
    return '{{fact:x.' + ID + '.' + key + '}}'


def build_card(out):
    card = dict(
        title='Does the network treat the images in a cluster alike?',
        answer=('From layer 5 on, more alike than random sets with the through-depth clusters’ sizes, but no more than groupings made from that '
                'layer alone.'),
        numbers=[f'Layers 6–9, about {token("k.target")} clusters, against random sets: {token("late.lo")} to {token("late.hi")} (natural log of the output-change ratio)',
                 f'Layer-alone groupings minus through-depth clusters: {token("alone.lo")} to {token("alone.hi")}',
                 f'Clusters using the output, and class labels, at layers 7–9: {token("ref.lo")} to {token("ref.hi")} against through-depth'],
    )
    thumb = out.fig_path('thumb')
    if thumb.is_file():
        card['thumb'] = f'assets/fig/{thumb.name}'
    return card


def main():
    doc = load()
    p = doc['pooled']
    out = Out(ID)
    plotted = [s[0] for s in (*MAIN, *EXTRA)]
    rand_range, rand_ticks = scale(p, 'vs_rand', plotted, TARGETS, 2)
    ylab = 'ln(change ÷ random set’s change)'
    zero = dict(y=0, label='0 = same as random sets')
    out.chart('patch', chart(p, MAIN_TARGET, 'vs_rand', 'rand', MAIN, EXTRA, rand_range, rand_ticks, zero, ylab))
    for t in TARGETS:
        if t != MAIN_TARGET:
            out.chart(f'patch_t{t}', chart(p, t, 'vs_rand', 'rand', MAIN, EXTRA, rand_range, rand_ticks, zero, ylab))
    vs_main = [s for s in MAIN if s[0] != 'td_pairs']
    vs_extra = [s for s in EXTRA if s[0] != 'pixball']
    ref_range, ref_ticks = scale(p, 'vs_ref', [s[0] for s in (*vs_main, *vs_extra)], (MAIN_TARGET,), 1)
    out.chart('vsref', chart(p, MAIN_TARGET, 'vs_ref', 'ref', vs_main, vs_extra, ref_range, ref_ticks,
                             dict(y=0, label='0 = same as through-depth'), 'ln(change ÷ through-depth’s change)'))
    kept = chart(p, MAIN_TARGET, 'kept_a1', 'kept', MAIN, EXTRA, [0, 125], [0, 25, 50, 75, 100], None,
                 'images whose top class is unchanged', random=True)
    kept['ytickFmt'] = '{v}%'
    # headroom above 100%: most lines end near the top, and their labels need room to spread
    out.chart('kept', kept)
    facts(out, doc)
    carry = gen_cg_carry.facts(out, ROOT, fmt)
    out.chart('card', build_card(out))
    gen_cg_carry.write_fragment(ROOT, FRAG, carry, ID, fmt)
    out.write()
    for key, f in out.facts.items():
        print(f'{key}: {f["text"]}')


if __name__ == '__main__':
    main()
