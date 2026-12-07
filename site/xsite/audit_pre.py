"""Independent pre-pipelines story replay; no generator or operator-builder imports."""
import hashlib
import json
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np

from audit_story import agree_figure, halves, load_package, nn5, score_turned, share

ROOT = Path(__file__).resolve().parents[2]
FETCH = 'data/fetch'
XP = 'crw-depth-xp-results'
READY = f'{FETCH}/READY.json'
FIGURE = 'site/assets/x/pre-pipelines.json'
FRAGMENT = 'site/content/experiments/pre-pipelines.html'
OPS = 'data/sitex/ops'
CACHE = 'xp/out/pre-pipelines'
VIT = dict(deit='vitb-sup-deit', augreg='vitb-sup-augreg', dino='vitb-dino', clip='vitb-clip',
           mae='vitb-mae', init='vitb-init', dinov2='vitb-dinov2', dinov3='vitb-dinov3')
PANEL = dict(deit='DeiT', augreg='AugReg', dino='DINO', clip='CLIP', mae='MAE', init='untrained')
SUP = ('r50-sup-tv1', 'r50-sup-tv2', 'r50-sup-a1')
SSL = ('r50-dino', 'r50-swav', 'r50-vicreg')
UNTRAINED = 'r50-init'
VIT_LAYERS = [*(f'b{i}' for i in range(1, 13)), 'out']
R50_LAYERS = ['stem', *(f'b{i}' for i in range(1, 17)), 'pool']
PROBES = ('c10up', 'inval')
MODES = 16


def _json(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def _read(path, *fields):
    with np.load(ROOT / path, allow_pickle=False) as z:
        return tuple(z[k] for k in fields)


def _span(values):
    values = list(values)
    return float(min(values)), float(max(values))


def story(add, note):
    """Check story-specific data. The legacy pre audit covers probe.n and raw read.inval.*."""
    emit = add

    def add(key, value, tier, *paths, places=2, **kwargs):
        emit(key, value, tier, *paths, places=places, **kwargs)

    pins = _json(READY)
    payload = _json(FIGURE)
    maps = payload['maps']

    def literal(key, actual, expected, *paths, tier='R'):
        add(f'@pre.{key}', actual, tier, *paths, literal=(str(expected), expected))

    def figure(key, actual, stored, tier, *paths, atol=1e-7):
        agree_figure(add, f'@pre.{key}', actual, stored, tier, FIGURE, *paths, atol=atol)

    def digest(path):
        with (ROOT / path).open('rb') as f:
            return hashlib.file_digest(f, 'sha256').hexdigest()

    @cache
    def staged(key):
        key = f'{XP}/{key}'
        path = f'{FETCH}/{key}'
        pin = pins[key]
        if (ROOT / path).stat().st_size != pin['bytes'] or digest(path) != pin['sha256']:
            raise ValueError(f'{path}: does not match {READY}')
        return path

    labels, ids, splits, archives = {}, {}, {}, {}
    for probe in PROBES:
        archives[probe] = path = staged(f'compare_pre/{probe}.npz')
        labels[probe], ids[probe], perm, within = _read(path, 'labels', 'ids', 'perm', 'within')
        splits[probe] = [halves(labels[probe], s) for s in range(21)]
        for key, actual, stored in zip(('perm', 'within'), splits[probe][0][:2], (perm, within)):
            np.testing.assert_array_equal(actual, stored, err_msg=f'{path}: seed-0 {key}')
    c10, photo = (archives[p] for p in PROBES)
    _, sizes = np.unique(labels['inval'], return_counts=True)
    if not np.all(sizes == sizes[0]):
        raise ValueError(f'{photo}: unequal class counts {sizes.tolist()}')
    add('inval.n', labels['inval'].size, 'R', photo, places=0)
    add('inval.kinds', sizes.size, 'R', photo, places=0)
    add('inval.per', sizes[0], 'R', photo, places=0)
    half_sizes = {len(part) for p in PROBES for row in splits[p] for part in row[2:]}
    if len(half_sizes) != 1:
        raise ValueError(f'fit/score sample sizes differ: {sorted(half_sizes)}')
    add('sample.half', half_sizes.pop(), 'R', c10, photo, places=0)

    @cache
    def meta(net, probe, chain):
        path = staged(f'embed/{net}/{probe}/meta.npz')
        sites, lab, idx = _read(path, 'sites', 'labels', 'ids')
        for actual, expected in ((lab, labels[probe]), (idx, ids[probe]), (sites, chain)):
            np.testing.assert_array_equal(actual, expected, err_msg=path)
        return path

    @cache
    def physical(net):
        path = staged(f'embed/{net}/c10up/op_knn15_free.npz')
        chain = R50_LAYERS if net.startswith('r50-') else VIT_LAYERS
        m = meta(net, 'c10up', tuple(chain))
        sites, vecs = _read(path, 'sites', 'vecs')
        np.testing.assert_array_equal(sites, chain, err_msg=path)
        vecs = vecs[:, :, :MODES].astype(np.float64, copy=True)
        if vecs.shape != (len(chain), len(labels['c10up']), MODES) or not np.isfinite(vecs).all():
            raise ValueError(f'{path}: invalid physical coordinates {vecs.shape}')
        return vecs, (path, m, c10)

    @cache
    def cached(net, probe, rule):
        # Provenance check, not a replay of the graph-to-coordinates construction.
        knn = 'knn.npy' if rule == 'cls' else 'knn_meanpatch.npy'
        raw = staged(f'embed/{net}/{probe}/{knn}')
        m = meta(net, probe, tuple(VIT_LAYERS))
        path = f'{CACHE}/{net}_{probe}_{rule}.npz'
        rev, vecs = _read(path, 'revision', 'vecs')
        expected = ['in-sample-knn15-free-K32-R16-v1', *(digest(p) for p in (raw, m, archives[probe]))]
        if rev.tolist() != expected:
            raise ValueError(f'{path}: cached build revision or input provenance mismatch')
        if (vecs.shape != (len(VIT_LAYERS), len(labels[probe]), MODES)
                or vecs.dtype != np.float64 or not np.isfinite(vecs).all()):
            raise ValueError(f'{path}: invalid cached coordinates {vecs.shape} {vecs.dtype}')
        return vecs, (path, raw, m, archives[probe], READY)

    def compare(a, b, probe='c10up', *, seed=0, shuffle=None):
        perm, within, fit, score = splits[probe][seed]
        if shuffle is not None:
            b = b[:, {'perm': perm, 'within': within}[shuffle]]
        return share(a, b, fit, score)

    note('Photo and averaged-patch results are P: fresh fits and cosine scores on cached in-sample coordinates; '
         'the cache revision/input SHA-256 provenance was checked, but this replay does not rebuild those graphs.')
    manifest = staged('pre_manifest.json')
    networks = _json(manifest)['networks']
    shown = tuple(VIT[n] for n in PANEL)
    trained = [n for n in shown if networks[n]['trained'] != 'nothing']
    literal('fragment.trained_vit', len(trained), 5, FRAGMENT, manifest)
    literal('fragment.published_networks', sum(r['trained'] != 'nothing' for r in networks.values()), 21,
            FRAGMENT, manifest)
    literal('fragment.extra_designs', sum(r['group'] == 'extra' for r in networks.values()), 8, FRAGMENT, manifest)
    literal('fragment.clip_training_set', networks[VIT['clip']]['data'], '400M image-text pairs',
            FRAGMENT, manifest, tier='S')
    literal('fragment.patch_positions', sorted({networks[n]['tokens']['patch'] for n in shown}), [196],
            FRAGMENT, manifest, tier='S')
    literal('fragment.non_clip_training_set', sorted({networks[n]['data'] for n in trained if n != VIT['clip']}),
            ['ImageNet-1k'], FRAGMENT, manifest, tier='S')
    note('ImageNet training size (1.3 million, rounded) is a dataset description in the prose; the staged '
         'manifest identifies ImageNet-1k but does not contain the original training roster.')

    rotations, scores, nulls, score_paths = {}, {}, [], {}
    photo_diagnostic = []
    for probe in PROBES:
        tier = 'R' if probe == 'c10up' else 'P'
        get = physical if probe == 'c10up' else lambda n: cached(n, probe, 'cls')
        a, ap = get(VIT['deit'])
        for net in tuple(PANEL)[1:]:
            b, bp = get(VIT[net])
            paths = score_paths[probe, net] = (*ap, *bp)
            q, y = compare(a, b, probe)
            rotations[probe, net], scores[probe, net] = q, y
            add(f'{probe}.{net}.l13', y[-1], tier, *paths)
            if probe == 'c10up' and net in ('augreg', 'mae'):
                add(f'{probe}.{net}.l1', y[0], tier, *paths)
            nulls.append((*paths, compare(a, b, probe, shuffle='perm')[1][-1]))
            if net in ('augreg', 'dino', 'clip'):
                add(f'{probe}.within.{net}.l13', compare(a, b, probe, shuffle='within')[1][-1], tier, *paths)
            if net in (('dino', 'mae') if probe == 'c10up' else ('clip', 'mae')):
                prefix = 'inval.' if probe == 'inval' else ''
                add(f'{prefix}splits.{net}.l13', _span(compare(a, b, probe, seed=s)[1][-1] for s in range(21)),
                    tier, *paths)
        if probe == 'inval':
            add('inval.within.deit.l13', compare(a, a, probe, shuffle='within')[1][-1], tier, *ap)
            lab = labels[probe]
            cls, inverse = np.unique(lab, return_inverse=True)
            for net in PANEL:
                cloud, _ = get(VIT[net])
                end = cloud[-1]
                means = np.stack([end[lab == c].mean(axis=0) for c in cls])
                scatter = np.square(end - means[inverse]).sum() / np.square(end - end.mean(axis=0)).sum()
                self_agree = compare(cloud, cloud, probe, shuffle='within')[1][-1]
                photo_diagnostic.append(f'{PANEL[net]} {scatter:.1%}/{self_agree:.3f}')
        trained_nonref = ('augreg', 'dino', 'clip', 'mae')
        order = sorted(trained_nonref, key=lambda n: scores[probe, n][-1])
        rank_paths = tuple(p for n in trained_nonref for p in score_paths[probe, n])
        literal(f'fragment.{probe}.trained_least', order[0], 'mae', FRAGMENT, FIGURE, *rank_paths, tier=tier)
        literal(f'fragment.{probe}.trained_most', order[-1], 'dino' if probe == 'c10up' else 'augreg',
                FRAGMENT, *rank_paths, tier=tier)
    note('Photo last-layer diagnostic on cached coordinates (P), class-centred scatter / total scatter and '
         'refitted self-agreement after within-kind exchange: ' + ', '.join(photo_diagnostic) + '.')
    add('perm.range', _span(row[-1] for row in nulls), 'P', *(p for row in nulls for p in row[:-1]))

    for first, second in [('deit', 'dinov2'), ('deit', 'dinov3'), ('mae', 'init'),
                          *combinations(('augreg', 'dino', 'clip'), 2)]:
        a, ap = physical(VIT[first])
        b, bp = physical(VIT[second])
        stem = f'c10up.{second}' if first == 'deit' else f'{first}_{second}'
        if first not in ('deit', 'mae'):
            stem = 'pair.' + stem
        add(f'{stem}.l13', compare(a, b)[1][-1], 'R', *ap, *bp)

    patch = []
    for probe in PROBES:
        a, ap = cached(VIT['deit'], probe, 'meanpatch')
        for net in ('augreg', 'dino', 'mae', 'init'):
            b, bp = cached(VIT[net], probe, 'meanpatch')
            value = compare(a, b, probe)[1][-1]
            if net in ('mae', 'init'):
                add(f'mp.{probe}.{net}.l13', value, 'P', *ap, *bp)
            else:
                patch.append((*ap, *bp, value))
    add('mp.range', _span(row[-1] for row in patch), 'P', *(p for row in patch for p in row[:-1]))

    chart = payload['story_sets']
    literal('story_sets.columns', chart['x'], ['enlarged CIFAR-10', 'ImageNet photos'], FIGURE, c10, photo)
    literal('story_sets.short_labels', [s['short'] for s in chart['series']], list(PANEL.values())[1:], FIGURE)
    literal('story_sets.labels', [s['label'] for s in chart['series']],
            ['AugReg · labels', 'DINO · matched crops', 'CLIP · captions', 'MAE · hidden patches', 'untrained'], FIGURE)
    for (net, _), row in zip(list(PANEL.items())[1:], chart['series']):
        literal(f'story_sets.{net}.length', len(row['y']), len(PROBES), FIGURE)
        for j, (probe, stored) in enumerate(zip(PROBES, row['y'])):
            figure(f'story_sets.{net}.{probe}', scores[probe, net][-1], stored,
                   'R' if j == 0 else 'P', *score_paths[probe, net])
    figure('story_sets.floor.y', 0, chart['floor']['y'], 'S', FRAGMENT)

    # Shipped maps: assess coordinates and ordering independently; figure agreements and rotations use the physical data.
    probes = staged('probes.npz')
    c10_idx, c10_y = _read(probes, 'c10_idx', 'c10_y')
    np.testing.assert_array_equal(c10_idx, ids['c10up'])
    np.testing.assert_array_equal(c10_y, labels['c10up'])
    ids_hash = hashlib.sha256(c10_idx.astype('<i8').tobytes()).hexdigest()
    label_hash = hashlib.sha256(c10_y.astype('i1').tobytes()).hexdigest()
    expected_ops = [f'pre-{VIT[n]}-free' for n in PANEL]
    literal('maps.panels', [p['op'] for p in maps['panels']], expected_ops, FIGURE)
    literal('maps.layers', maps['layers'], VIT_LAYERS, FIGURE, c10)
    literal('maps.start', maps['start'], len(VIT_LAYERS) - 1, FIGURE)
    literal('maps.k', maps['k'], 5, FIGURE)
    literal('maps.default_pick', maps['picks'][0], 1606, FIGURE)
    packages, displayed_same = [], {}
    ref, ref_paths = physical(VIT['deit'])
    _, _, fit, score = splits['c10up'][0]
    for (net, op_id), panel in zip(zip(PANEL, expected_ops), maps['panels']):
        path = f'{OPS}/{op_id}/op.json'
        op = _json(path)
        joint = op['kinds']['joint']
        coords = f'{OPS}/{op_id}/{joint["file"]}'
        packages.extend((path, coords))
        literal(f'maps.{net}.dtype', joint['dtype'], 'i16', path, coords)
        literal(f'maps.{net}.chain', op['chain'], VIT_LAYERS, path)
        literal(f'maps.{net}.ids_sha256', op['probe']['ids_sha256'], ids_hash, path, probes)
        literal(f'maps.{net}.labels_sha256', op['probe']['labels_sha256'], label_hash, path, probes)
        shown = load_package(ROOT / path)
        raw, paths = physical(VIT[net])
        if shown.shape != raw.shape:
            raise ValueError(f'{path}: decoded {shown.shape}, physical {raw.shape}')
        bins = float(np.max(np.abs(raw - shown) / np.asarray(joint['scale'])[:, None, :]))
        literal(f'maps.{net}.quantization', True if bins <= 0.50000001 else f'{bins:.8g} bins exceeds half bin',
                True, path, coords, *paths)
        if net == 'deit':
            shown_ref = shown
            for key in ('agree', 'R'):
                literal(f'maps.deit.{key}', panel[key], None, FIGURE, *paths)
        else:
            stored_q = np.asarray(panel['R'], dtype=np.float64)
            figure(f'maps.{net}.R', rotations['c10up', net], stored_q, 'R', *ref_paths, *paths)
            figure(f'maps.{net}.agree', scores['c10up', net], panel['agree'], 'R', *ref_paths, *paths)
            # Compare both the turn refitted on decoded coordinates and the
            # scores obtained by applying the shipped turn without refitting.
            q16, _ = share(shown_ref, shown, fit, score)
            figure(f'maps.{net}.decoded_R', q16, stored_q, 'R', *packages[:2], *packages[-2:], atol=1e-3)
            figure(f'maps.{net}.decoded_agree', score_turned(shown_ref, shown, stored_q, score),
                   panel['agree'], 'R', *packages[:2], *packages[-2:], atol=1e-3)
        near = nn5(shown[-1])
        displayed_same[net] = (c10_y[near] == c10_y[:, None]).sum(axis=1)
    add('map.k', ref.shape[-1], 'R', *ref_paths, *packages, places=0)
    summary = {net: float(count.mean()) for net, count in displayed_same.items()}
    add('same5.range', _span(summary[n] for n in ('deit', 'augreg', 'dino', 'clip')), 'R', probes, *packages, places=1)
    for net in ('mae', 'init'):
        add(f'same5.{net}', summary[net], 'R', probes, *(p for p in packages if f'pre-{VIT[net]}-free/' in p), places=1)
    pattern = [5, 5, 5, 5, 1, 0]
    pick = maps['picks'][0]
    literal('maps.default_pick.kind', int(c10_y[pick]), 7, FIGURE, probes)
    literal('maps.default_pick.same5', [int(a[pick]) for a in displayed_same.values()], pattern,
            FIGURE, probes, *packages)
    pattern_fraction = np.all(np.stack(list(displayed_same.values()), axis=1) == pattern, axis=1).mean()
    note(f'Last-layer default-pick pattern occurs for {100 * pattern_fraction:g}% of the 16-bit display sample; '
         'counts use stable Euclidean ties before the browser’s size normalization and rotation.')

    chart = payload['story_r50']
    groups = (('labels', 'labels: 2 other recipes', SUP[1:]), ('nolabels', 'no labels: DINO, SwAV, VICReg', SSL),
              ('init', 'untrained', (UNTRAINED,)))
    ref, ap = physical(SUP[0])
    literal('story_r50.layers', chart['x'], list(range(1, len(ref) + 1)), FIGURE, *ap)
    literal('story_r50.series', [s['label'] for s in chart['series']], [g[1] for g in groups], FIGURE)
    for (key, _, members), row in zip(groups, chart['series']):
        individual = []
        paths = [*ap]
        stored_pairs = row.get('pairs', [])
        literal(f'story_r50.{key}.pairs_count', len(stored_pairs), len(members) if len(members) > 1 else 0, FIGURE)
        for j, net in enumerate(members):
            b, bp = physical(net)
            paths.extend(bp)
            y = compare(ref, b)[1]
            individual.append(y)
            if j < len(stored_pairs):
                figure(f'story_r50.{net}', y, stored_pairs[j], 'R', *ap, *bp)
        y = np.mean(individual, axis=0)
        figure(f'story_r50.{key}.y', y, row['y'], 'R', *paths)
        add(f'r50.{key}.l18', y[-1], 'R', *paths)
    figure('story_r50.floor.y', compare(ref, ref, shuffle='perm')[1][-1], chart['floor']['y'], 'R', *ap)
    for key, members in (('lf_lf', SSL), ('sup_sup', SUP)):
        pairs = []
        paths = []
        for first, second in combinations(members, 2):
            a, ap = physical(first)
            b, bp = physical(second)
            paths.extend((*ap, *bp))
            pairs.append(compare(a, b)[1][-1])
        add(f'r50.{key}.range', _span(pairs), 'R', *paths)

    yard = staged('compare_ae/c10.npz')
    names, cos = _read(yard, 'nets', 'knn15_trunk_cos')
    u, v = (names.tolist().index(n) for n in ('c10x-s0', 'c10x-s1'))
    add('yard.r20.range', _span(cos[u, v, :10]), 'S', yard)
