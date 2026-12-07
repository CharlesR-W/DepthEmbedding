"""Build the X1 entry from pinned trunk modes and the archived comparison outputs."""
from __future__ import annotations

from itertools import combinations
import json

import numpy as np

from ops_x1 import PREFIX, REF, load_operators, op_id, reference_rotations, site_cos, zoo_accuracy
from ops import net_metadata
from validate import Inputs, require, x1_split
from xlib import Out, PALETTE, dots, lines

GROUPS = dict(c10='CIFAR-10', c100='CIFAR-100', c100c='C100 coarse', in32='ImageNet-32',
              svhn='SVHN', anim='Animals', veh='Vehicles', rand='Shuffled labels', init='Untrained')
SUMMARY = 'local/xp/out/x1_summary.json'
RAW = 'data/fetch/crw-depth-xp-results/compare/c10.npz'
SELECT = [0, 3, 6, 9]
VIEWER = '#embedding?m=modes&lay=grid&nets=r20s0.c100-s0.svhn-s0.in32-s0&ref=r20s0&step=64000&v=own&c=3&K=16&norm=site&dm=frac&al=1&basis=pooled&ax=0.1.2&d3=0&color=class&depth=9'


def group(net):
    return net.split('-')[0].removesuffix('x')


def token(key):
    return '{{fact:x.x1-data.' + key + '}}'


def replay(v, perm, train, test):
    """Replay every ordered A/B fit after mapping B's rows by perm (possibly identity)."""
    k = v.shape[-1]
    a, b = v[:, :, train], v[:, :, perm[train]]
    at, bt = v[:, :, test], v[:, :, perm[test]]
    a, b = a.reshape(len(v), -1, k), b.reshape(len(v), -1, k)
    out = np.empty((len(v), len(v), v.shape[1]))
    for i in range(len(v)):
        u, _, vt = np.linalg.svd(b.transpose(0, 2, 1) @ a[i])
        for j, q in enumerate(u @ vt):
            out[i, j] = site_cos(at[i], bt[j] @ q)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Story page (2026-12): the linked maps, the comparison picture, the two charts, and the sample-image sprite.
STORY = [(REF, 'CIFAR-10 · the reference', 'c10', 'CIFAR-10'), ('c10-s1', 'another CIFAR-10 run', 'c10', 'another CIFAR-10 run'),
         ('c100-s0', 'CIFAR-100', 'c100', 'CIFAR-100'), ('in32-s0', 'ImageNet at 32 px', 'in32', 'ImageNet at 32 px'),
         ('svhn-s0', 'SVHN digits', 'svhn', 'SVHN digits'), ('init-s0', 'untrained', 'init', 'untrained')]
PROBES = 'crw-depth-xp-results/probes.npz'


def layer_axes(x):
    """Top two principal directions of one layer's coordinates (rows = images), as columns."""
    c = x - x.mean(0)
    _, vec = np.linalg.eigh(c.T @ c)
    return vec[:, :-3:-1]


def story(out, inputs, comp, nets, chain, rots, raw, null, indices, v, test, fact):
    from PIL import Image
    r, n_layers = nets.index(REF), len(chain)
    agree = comp[PREFIX + 'cos'][r]
    rng = np.random.default_rng(20261207)
    n = len(comp['labels'])
    picks = rng.choice(n, 8, replace=False).tolist()
    out.chart('maps', dict(
        type='xmaps', root='x/', k=5, start=n_layers - 1, picks=picks, phoneDefault=2, viewerLink=VIEWER,
        viewerText='Explore related networks in the viewer (it uses a different score) →',
        how='<b>One dot = one test image</b> · colour = what the image shows · score = match to the reference map, not accuracy',
        view='One rotation or reflection aligns each network at all ten layers. At each layer, all panels share the reference map’s '
             'two widest directions and the same zoom.',
        chooseHint='Compare with:', pickHint='Or pick an image:',
        layerNotes=['stem'] + [f'resblock {i}' for i in range(1, 10)],
        stripLabel='Closest 5 images in this network’s full map',
        outline='Outlined: the same image is also in the reference’s five.',
        after='Two networks can group the same kinds of images together without choosing the same five neighbours.',
        panels=[dict(op=op_id(net), title=title, set=key, short=short, R=None if net == REF else rots[nets.index(net)],
                     agree=None if net == REF else agree[nets.index(net)]) for net, title, key, short in STORY]))

    def pairs(a, b):
        ij = list(combinations(indices[a], 2)) if a == b else [tuple(sorted((i, j))) for i in indices[a] for j in indices[b]]
        return np.stack([raw[i, j] for i, j in ij])

    def series(a, b, label, short, key, **kw):
        p = pairs(a, b)
        return dict(label=label, short=short, set=key, y=p.mean(0), pairs=p, **kw)

    x = list(range(1, n_layers + 1))
    out.chart('story_trend', dict(
        type='xchart', x=x, xlabel='Layer', ylabel='Agreement (1 = same map)', yrange=[0, 1], yticks=[0, .25, .5, .75, 1],
        floor=dict(y=float(null[-1]), label='images shuffled ≈ 0'), pairsLabel='Show single pairs',
        series=[series('c10', 'c10', 'same training: two CIFAR-10 runs', '2 × CIFAR-10', 'c10', width=2.6),
                series('c10', 'c100', 'CIFAR-100', 'CIFAR-100', 'c100'),
                series('c10', 'in32', 'ImageNet at 32 px', 'ImageNet', 'in32'),
                series('c10', 'svhn', 'SVHN digits', 'SVHN', 'svhn'),
                series('c10', 'init', 'untrained', 'untrained', 'init', dash='dot')],
        extra=[series('c10', 'anim', 'animals only', 'animals only', 'anim'),
               series('c10', 'veh', 'vehicles only', 'vehicles only', 'veh'),
               series('c10', 'c100c', 'CIFAR-100, 20 labels', 'C-100, 20 labels', 'c100c'),
               series('c10', 'rand', 'shuffled labels', 'shuffled labels', 'rand', dash='dash')],
        extraLabel='Show 4 more conditions'))
    out.chart('story_labels', dict(
        type='xchart', x=x, xlabel='Layer', ylabel='Agreement (axis starts at 0.5)', yrange=[.5, 1], yticks=[.5, .75, 1],
        pairsLabel='Show single pairs',
        series=[series('c100', 'c100c', '100-label vs 20-label networks', '100 vs 20 labels', 'c100c', width=2.6),
                series('c100', 'c100', 'two 100-label runs', 'two 100-label runs', 'c100', dash='dash', width=1.6, thin=False),
                series('c100c', 'c100c', 'two 20-label runs', 'two 20-label runs', 'c100c', dash='dash', width=1.6, thin=False),
                series('c10', 'c100', 'for scale: CIFAR-100 vs CIFAR-10', 'CIFAR-100 vs CIFAR-10', 'init', width=1.6, thin=False)]))

    # facts
    last = n_layers - 1
    for net in ('init-s0', 'svhn-s0', 'c100-s0', 'in32-s0', 'c10-s1'):
        fact(f'ref.{net.replace("-", "_")}.b9', agree[nets.index(net), last],
             f'{RAW}:knn15_trunk_cos[{REF}, {net}] at b9 (rotation onto the reference, scored half)', digits=2)
    fact('ref.c10x_s0.stem', agree[nets.index('c10x-s0'), 0], f'{RAW}:knn15_trunk_cos[{REF}, c10x-s0] at stem', digits=2)
    for a, b in (('c10', 'c10'), ('c10', 'c100')):
        for l in (0, last):
            ij = list(combinations(indices[a], 2)) if a == b else [tuple(sorted((i, j))) for i in indices[a] for j in indices[b]]
            fact(f'nn.{a}_{b}.{chain[l]}', float(np.mean([comp['nn'][i, j, l, l] for i, j in ij])),
                 f'{RAW}:nn, {chain[l]} × {chain[l]}; mean over {a}|{b} run pairs', tier='S', pct=True)
    # agreement in the two drawn directions (chosen per layer from the reference) against all 16
    ax = layer_axes(v[r, last])
    for net in ('c100-s0', 'svhn-s0'):
        j = nets.index(net)
        a, b = v[r, last, test], v[j, last, test] @ rots[j]
        fact(f'projection.{net.replace("-", "_")}.b9.display_layer', site_cos((a @ ax)[None], (b @ ax)[None])[0],
             f'pinned X1 trunk modes; {REF} × {net}, b9, scored half, shared fitted Q; projected onto the reference’s top two '
             'principal directions at b9', digits=2)
    fact('layers', n_layers, 'length of the packaged trunk chain (stem, b1..b9)')
    # sample images: one row per dataset (6 each, fixed seed), then 24 of the CIFAR-10 test images
    with np.load(inputs.file(PROBES), allow_pickle=False) as z:
        rows = [z[f'{k}_x'][np.sort(rng.choice(len(z[f'{k}_x']), 6, replace=False))] for k in ('c10', 'c100', 'in32', 'svhn')]
        rows.append(z['c10_x'][np.sort(rng.choice(len(z['c10_x']), 24, replace=False))])
    tiles = np.concatenate(rows).transpose(0, 2, 3, 1)
    sheet = np.zeros((len(tiles) // 6 * 32, 6 * 32, 3), np.uint8)
    for i, t in enumerate(tiles):
        sheet[i // 6 * 32:(i // 6 + 1) * 32, i % 6 * 32:(i % 6 + 1) * 32] = t
    Image.fromarray(sheet).save(out.fig_path('samples'), lossless=True)
    return pairs


def story_facts(fact, pairs, summary):
    """Rounded forms used in the body text (the unrounded facts stay for the notes and definitions)."""
    fact('round.c10_init.stem', pairs('c10', 'init').mean(0)[0], f'{RAW}: mean of c10|init run pairs at stem, one decimal', digits=1)


def main():
    out, inputs = Out('x1-data'), Inputs()
    comp, modes, chain = load_operators(inputs)
    nets = comp['nets'].tolist()
    train, test = x1_split(comp['labels'], comp['perm'], comp['within'])
    rots, error, error_i8 = reference_rotations(comp, modes, train, test)
    r = nets.index(REF)
    panels = []
    for j, net in enumerate(nets):
        if net == REF:
            label = 'CIFAR-10 · seed 0 (reference)'
        elif net == 'c10-s1':
            label = 'CIFAR-10 · seed 1 (zoo)'
        elif net == 'c10x-s0':
            label = 'CIFAR-10 · seed 0 (X1 trainer)'
        elif net.startswith('init-'):
            label = f'Untrained · seed {net[-1]}'
        else:
            label = net_metadata(inputs, net)['label']
        panels.append(dict(op=op_id(net), label=label, R=rots[j],
                           stat=dict(label='joint agreement', values=comp[PREFIX + 'cos'][r, j])))
    defaults = [panels[nets.index(n)] for n in (REF, 'c100-s0', 'svhn-s0', 'in32-s0')]
    fig = dict(type='emb', schema=1, layout='row', panels=defaults, panelMenu=panels, kinds=['joint'], kind='joint', site='b9',
               K=16, dims=2, axes='pooled:0', norm='site', colour={'by': 'class'}, height=270,
               filmstrip=[chain[i] for i in SELECT], viewerLink=VIEWER)
    out.chart('emb_lead', fig)

    v = np.stack(modes)
    results = [replay(v, p, train, test) for p in (np.arange(len(comp['labels'])), comp['perm'], comp['within'])]
    for suffix, result in zip(('', '_perm', '_within'), results):
        err = np.max(np.abs(result - comp[PREFIX + 'cos' + suffix]))
        require(err < 1e-6, f'X1 all-pair agreement replay {suffix or "raw"}: {err:.3g}')
        print(f'X1 all-pair agreement replay {suffix or "raw"}: {err:.3g}')
    raw, perm, within = results
    indices = {g: [i for i, n in enumerate(nets) if group(n) == g] for g in GROUPS}
    # Match the archive's convention: for an unordered pair, use A/B in stored network order.
    def cell(a, b, metric=raw):
        pairs = list(combinations(indices[a], 2)) if a == b else [tuple(sorted((i, j))) for i in indices[a] for j in indices[b]]
        return np.stack([metric[i, j] for i, j in pairs]).mean(0)

    off = ~np.eye(len(nets), dtype=bool)
    null = perm[off].mean(0)
    cols = dict(zip(GROUPS, PALETTE['classes']))
    cols['rand'] = PALETTE['classes'][9]
    accent, mute = PALETTE['accent'], PALETTE['mute']

    def trace(a, b, name=None, color=None):
        return dict(name=name or f'{GROUPS[a]} × {GROUPS[b]}', y=cell(a, b), color=color or cols[b],
                    dash='dot' if {a, b} & {'rand', 'init'} else a == b)

    def trend(series, site_names=chain, **kwargs):
        return lines(list(range(len(site_names))), series, 'Site', 'Joint agreement', yrange=(-.1, 1),
                     xticklabels=site_names, **kwargs)

    chance = dict(name='Unrestricted permutation', y=null, dash='dot', color=mute)
    out.chart('trend', trend([trace('c10', g, 'CIFAR-10 run pairs' if g == 'c10' else f'× {GROUPS[g]}')
                              for g in ('c10', 'c100', 'in32', 'svhn', 'init', 'rand')] + [chance]))
    out.chart('coarse', trend([trace('c100', 'c100c', 'Fine × coarse', accent),
                                trace('c100', 'c100', 'Fine seeds'), trace('c100c', 'c100c', 'Coarse seeds')]))
    # All pipeline pairs, with same-pipeline references in their own panel rather than one unreadable legend.
    groups = list(GROUPS)
    out.chart('all_pairs', {'panels': [trend([trace(a, b, f'× {GROUPS[b]}') for b in groups[i:]
                                             if a != b or len(indices[a]) > 1] + [chance],
                                            title=GROUPS[a]) for i, a in enumerate(groups)]})

    # A row for each pair of pipelines, including seed pairs. No use of the word ‘ceiling’:
    # comparisons across pipelines can exceed a within-pipeline seed reference.
    rows = [(a, b) for i, a in enumerate(groups) for b in groups[i:] if a != b or len(indices[a]) > 1]
    rows.sort(key=lambda ab: (ab[0] in ('rand', 'init') or ab[1] in ('rand', 'init'), ab[0] != ab[1],
                              -cell(*ab)[-1]))
    short = dict(c10='C10', c100='C100', c100c='C100 coarse', in32='I32', svhn='SVHN',
                 anim='Animals', veh='Vehicles', rand='Shuffle', init='Untrained')
    labels = [f'{short[a]} × {short[b]}' if a != b else f'{short[a]} seeds' for a, b in rows]
    labels[rows.index(('init', 'init'))] = 'Untrained pair'
    labels[rows.index(('c10', 'c10'))] = 'C10 run pairs'
    ladder = []
    for l in (0, len(chain) - 1):
        ladder.append(dots(labels, [dict(name='Observed', values=[cell(a, b)[l] for a, b in rows], color=accent),
                                     dict(name='Within-class shuffle', values=[cell(a, b, within)[l] for a, b in rows],
                                          marker='diamond', hollow=True, color=cols['svhn']),
                                     dict(name='Unrestricted permutation', values=[cell(a, b, perm)[l] for a, b in rows],
                                          marker='square', hollow=True, color=mute)],
                           'Joint agreement', title=chain[l], xrange=(-.1, 1)))
    out.chart('ladder', {'panels': ladder})

    # Reuse the live line frame as a scatter plot (no connecting segments). Each x is
    # an observed neighbour overlap, so no categorical spacing or binned aggregation.
    b = nets.index('c10-s1')
    diag = np.arange(len(chain))
    scatter_data = [(comp['nn'][r, b, diag, diag], raw[r, b], 'Matched images'),
                    (comp['nn_within'][r, b, :len(chain)], within[r, b], 'Within-class shuffle')]
    xs = sorted({0., 1.} | {float(x) for xx, *_ in scatter_data for x in xx})
    scatter = []
    for xx, yy, label in scatter_data:
        for loc, sites in [('stem', [0]), ('b1–b8', list(range(1, len(chain)-1))), ('b9', [len(chain)-1])]:
            vals = {float(xx[i]): yy[i] for i in sites}
            scatter.append(dict(name=f'{label} · {loc}', y=[vals.get(x) for x in xs], noline=True,
                                dots=5 if len(sites) == 1 else 3,
                                color=cols['svhn'] if label.startswith('Within') else accent))
    out.chart('overlap', lines(xs, scatter, 'Share of the same 15 neighbours', 'Joint agreement',
                               yrange=(0, 1), xticks=[0, .25, .5, .75, 1]))

    def fact(key, value, source, *, tier='R', **opts):
        out.fact(key, value, tier=tier, source=source, **opts)

    for a, b in [('c10', 'c10'), ('c10', 'c100'), ('c10', 'in32'), ('c100', 'in32'), ('c10', 'svhn'),
                 ('c10', 'init'), ('c10', 'rand'), ('c100', 'c100'), ('c100c', 'c100c'), ('c100', 'c100c'),
                 ('svhn', 'svhn'), ('in32', 'in32')]:
        for l in (0, 9):
            fact(f'pair.{a}_{b}.{chain[l]}', cell(a, b)[l],
                 f'{RAW}:knn15_trunk_cos replay, upper triangle in nets order, mean of {a}|{b} at {chain[l]}', digits=2)
    stem, last = chain.index('stem'), chain.index('b9')
    record = inputs.bundle(op_id(REF))
    compare = record['checks']['compare']
    with np.load(inputs.file(compare, pin=record['bundle'][compare]), allow_pickle=False) as z:
        stem_metrics = {'nn': comp['nn'][:, :, stem, stem], 'cka': z['cka'][:, :, stem, stem]}
    for g in ('c100', 'in32', 'svhn'):
        for key, metric in stem_metrics.items():
            fact(f'stem.{g}.{key}', cell('c10', g, metric),
                 f'{RAW}:{key}, stem × stem; mean of saved summaries over CIFAR-10 × {g} run pairs', tier='S', digits=3)
    cross = [raw[tuple(sorted((i, j)))][last] for i in indices['c100'] for j in indices['c100c']]
    for bound, reduce in (('min', min), ('max', max)):
        fact(f'coarse.b9.{bound}', reduce(cross), f'{RAW}: replayed b9 trunk cosine; {bound} over fine × coarse run pairs', digits=3)
    reference = v[r]
    scaled = (reference / np.linalg.norm(reference, axis=(1, 2))[:, None, None]).reshape(-1, v.shape[-1])
    _, axes = np.linalg.eigh(scaled.T @ scaled)
    axes = axes[:, -2:]
    for net, l in (('c100-s0', last), ('svhn-s0', last), ('c10-s1', stem)):
        j = nets.index(net)
        key = f'projection.{net.replace("-", "_")}.{chain[l]}'
        a, b = reference[l, test], v[j, l, test] @ rots[j]
        src = f'pinned X1 trunk modes; {REF} × {net}, {chain[l]}, scored half, shared fitted Q'
        fact(key + '.full', site_cos(a[None], b[None])[0], src, digits=3)
        fact(key + '.display', site_cos((a @ axes)[None], (b @ axes)[None])[0],
             src + '; project onto first two pooled reference PCs before quantisation', digits=3)
    i, j = (nets.index(n) for n in (REF, 'c10-s1'))
    for l in (0, 9):
        for k, m, suffix in [('raw', raw, ''), ('within', within, '_within')]:
            fact(f'zoo.{k}.{chain[l]}', m[i, j, l],
                 f'{RAW}:knn15_trunk_cos{suffix} replay, c10-s0 versus c10-s1 at {chain[l]}', digits=2)
    fact('replay.raw', error, f'{RAW}:knn15_trunk_cos, max absolute replay error over 18 reference rotations × 10 sites', digits=16)
    out.facts['replay.raw']['text'] = f'{error:.2g}'
    fact('replay.i8', error_i8, 'Same comparison with decoded int8 modes, raw rotations retained', digits=6)
    fact('sample.probe', len(comp['labels']), f'{RAW}:len(labels)')
    fact('sample.half', len(test), f'{RAW}:len(labels)//2 following stage_compare.py:run')
    fact('sample.networks', len(nets), f'{RAW}:len(nets)')
    fact('sample.modes', v.shape[-1], 'First 16 from the pinned raw trunk NPZ vecs, as in stage_compare.py:run')
    fact('null.perm.b9', null[-1], f'{RAW}:knn15_trunk_cos_perm replay, mean over off-diagonal ordered pairs at b9', digits=2)

    summary = json.loads(inputs.file(SUMMARY).read_text())
    acc = json.loads(inputs.file('crw-depth-xp-results/x3/DONE').read_text())['clean_acc']['c10-s1']
    fact('acc.c10_s1_x3', acc, 'xp/out/x3/DONE:clean_acc.c10-s1', tier='S', pct=True, digits=2)
    # Batch size is a fixed recipe setting, not an observed result.
    fact('schedule.batch', 128, 'xp/modal_train.py:train, bs (fixed recipe)', tier='S')
    for key, net in (('usual', 'c100-s0'), ('in32', 'in32-s0')):
        fact(f'schedule.{key}', summary['training'][net]['steps'],
             f'xp/out/x1_summary.json:training.{net}.steps', tier='S')
    for net in nets:
        if net.startswith('init-'):
            continue
        zoo = zoo_accuracy(net)
        if zoo:
            acc, source = zoo
        else:
            acc = net_metadata(inputs, net)['acc']
            require(acc == summary['training'][net]['test_acc'], f'{net}: test accuracy differs from X1 summary')
            source = f'xp/out/x1_summary.json:training.{net}.test_acc'
        fact('acc.' + net.replace('-', '_'), acc, source, tier='S', pct=True, digits=2)
        fact('acc1.' + net.replace('-', '_'), acc, source + '; one decimal', tier='S', pct=True, digits=1)
    for probe, pairs in {'svhn': [('c10','c10'), ('svhn','svhn'), ('c10','anim'), ('c10','veh'), ('c10','in32'),
                                  ('c10','svhn'), ('c10','init'), ('c10','rand')],
                         'in32': [('c100','in32'), ('c100','c100'), ('in32','in32'), ('c100','c100c'), ('c100c','c100c')]}.items():
        for a, b in pairs:
            z = summary['measures'][probe]['cells']['joint_knn15_trunk'][f'{a}|{b}']['mean']
            fact(f'probe.{probe}.{a}_{b}', z[9], f'xp/out/x1_summary.json:measures.{probe}.cells.joint_knn15_trunk.{a}|{b}.mean[9]', tier='S', digits=2)
    for a, b in [('c10', 'c10'), ('c10', 'c100'), ('c10', 'svhn'), ('c100', 'c100c')]:
        for variant in ('knn15_full', 'ea100_trunk'):
            z = summary['measures']['c10']['cells']['joint_' + variant][f'{a}|{b}']['mean']
            fact(f'{variant}.{a}_{b}.b9', z[9], f'xp/out/x1_summary.json:measures.c10.cells.joint_{variant}.{a}|{b}.mean[9]',
                 tier='S', digits=2)
    story_pairs = story(out, inputs, comp, nets, chain, rots, raw, null, indices, v, test, fact)
    story_facts(fact, story_pairs, summary)
    card = dict(answer='Networks trained on CIFAR-100 or ImageNet arrange CIFAR-10 test images much like a CIFAR-10 network does. '
                       'A network trained on house numbers agrees far less.',
                numbers=[token('pair.c10_c10.b9') + ' two CIFAR-10 runs, last layer', token('pair.c10_c100.b9') + ' CIFAR-10 vs CIFAR-100, last layer',
                         token('pair.c10_in32.b9') + ' CIFAR-10 vs ImageNet, last layer', token('pair.c10_svhn.b9') + ' CIFAR-10 vs SVHN, last layer'])
    thumb = out.fig_path('thumb')
    if thumb.exists():
        card['thumb'] = f'assets/fig/{thumb.name}'
    out.chart('card', card)
    out.write()
    print(f'X1 reference max errors: raw {error:.9g}; decoded shipping int8 {error_i8:.9g}')


if __name__ == '__main__':
    main()
