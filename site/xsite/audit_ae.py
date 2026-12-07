"""Independent number audit for the AE story (spec_goal_r2.md, rev. 3)."""
from __future__ import annotations

import hashlib
import json
from itertools import permutations, product
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

from audit_story import agree_figure, halves, load_package, nn5, rounded, score_turned, share


ROOT = Path(__file__).resolve().parents[2]
FETCH = Path('data/fetch/crw-depth-xp-results')
PROBES = FETCH / 'probes.npz'
COMPARE = FETCH / 'compare_ae/c10.npz'
FIGURES = Path('site/assets/x/ae-objective.json')
OPS = Path('data/sitex/ops')
LAYERS = ('stem', *(f'b{i}' for i in range(1, 10)))
AE10 = ('ae10-s0', 'ae10-s1')
AE64 = ('ae64-s0', 'ae64-s1')
INIT = ('init-s0', 'init-s1')
CLF = ('c10x-s0', 'c10x-s1')
ZOO = ('c10-s0', 'c10-s1')
PANELS = (AE10[0], AE10[1], INIT[0], CLF[0])
K = 16


def _embed(net):
    return FETCH / 'embed' / net / 'c10'


def _rebuild(knn, archived_scales, coupling, expected_values):
    """Replay the in-sample eigenproblem with sparse edges and a rank-one floor.

    Recompute the site scales and check the archived coupling at the balance
    crossing, rather than running a search for the crossing from scratch.
    """
    depth, n, k = knn.shape
    if k != 15 or np.any((knn < 0) | (knn >= n) | (knn == np.arange(n)[None, :, None])):
        raise ValueError('invalid kNN indices for AE operator replay')
    floor = 1e-6
    rows = np.repeat(np.arange(n), k)
    layers = []
    for indices in knn:
        directed = csr_matrix((np.ones(n * k), (rows, indices.ravel())), shape=(n, n))
        if directed.nnz != n * k:
            raise ValueError('duplicate neighbour in AE operator replay')
        edges = (1 - floor) * directed.maximum(directed.T)
        weights = np.ones(n) / np.sqrt(k)
        for _ in range(1000):
            row_sum = weights * (edges @ weights + floor * (weights.sum() - weights))
            if np.max(np.abs(row_sum - 1)) < 5e-13:
                break
            weights /= np.sqrt(row_sum)
        else:
            raise ValueError('AE symmetric Sinkhorn replay did not converge')
        layers.append((edges, weights))

    def walk(edges, w, x):
        weighted = w * x
        return w * (edges @ weighted + floor * (weighted.sum() - weighted))

    scale_rank = 8
    scales = []
    for edges, w in layers:
        op = LinearOperator((n, n), matvec=lambda x: walk(edges, w, x), dtype=np.float64)
        spectrum = eigsh(op, k=scale_rank + 1, which='LA', tol=1e-10,
                         v0=np.random.default_rng(37).standard_normal(n), return_eigenvectors=False)
        scales.append(np.mean((1 - spectrum[:-1]) / 2))
    np.testing.assert_allclose(scales, archived_scales, rtol=0, atol=1e-8,
                               err_msg='AE replay disagrees with archived site scales')

    def centre(x):
        return x - x.mean(axis=1, keepdims=True)

    def matvec(v):
        x = v.reshape(depth, n)
        means = x.mean(axis=1, keepdims=True)
        z = x - means
        out = np.empty_like(z)
        for l, ((edges, w), c) in enumerate(zip(layers, scales)):
            out[l] = (z[l] - walk(edges, w, z[l])) / (2 * c)
        delta = coupling * (z[1:] - z[:-1])
        out[:-1] -= delta
        out[1:] += delta
        # Make the eliminated slice-constant directions expensive so they cannot
        # enter this lowest-eigenvalue solve, even with finite-precision iteration.
        return (centre(out) + 100 * means).ravel()

    op = LinearOperator((depth * n,) * 2, matvec=matvec, dtype=np.float64)
    v0 = centre(np.random.default_rng(37).standard_normal((depth, n))).ravel()
    eigenvalues, vectors = eigsh(op, k=K, which='SA', tol=1e-10, v0=v0, ncv=75)
    np.testing.assert_allclose(eigenvalues, expected_values[:K], rtol=0, atol=1e-7,
                               err_msg='AE replay eigenvalues disagree with archived c,t solution')
    temporal = coupling * (4 * np.sin(np.pi / (2 * depth)) ** 2)
    np.testing.assert_allclose(eigenvalues[0], temporal, rtol=0, atol=1e-8,
                               err_msg='AE archived coupling does not balance spatial and temporal modes')
    vectors = centre(vectors.reshape(depth, n, K)).reshape(-1, K)
    vectors /= np.linalg.norm(vectors, axis=0)
    # Match the archived basis convention for comparison of the R matrices.
    vectors *= np.sign(vectors[np.abs(vectors).argmax(axis=0), np.arange(K)])
    return vectors.reshape(depth, n, K)


def _overlap(a, b):
    return (a[..., :, None] == b[..., None, :]).any(axis=-1).sum(axis=-1)


def story(add, note):
    """Add rev. 3 rows; historical kNN, readout and PSNR rows come from ae()."""
    emit = add

    def add(key, value, tier, *paths, **kwargs):
        emit(key, value, tier, *(str(path) for path in paths), **kwargs)

    figures = json.loads((ROOT / FIGURES).read_text())
    with np.load(ROOT / PROBES) as probe:
        ids, labels, images = (probe[k] for k in ('c10_idx', 'c10_y', 'c10_x'))
    counts = np.unique(labels, return_counts=True)[1]
    if len(ids) != len(labels) or len(counts) != 10 or not np.all(counts == counts[0]):
        raise ValueError('AE probe must have ten equally sized classes and one ID per label')
    n = len(ids)
    with np.load(ROOT / COMPARE) as z:
        archive = {key: z[key] for key in z.files
                   if key in ('nets', 'labels', 'perm', 'within') or key.startswith('knn15_')}
    np.testing.assert_array_equal(labels, archive['labels'])
    ix = {net: i for i, net in enumerate(archive['nets'])}
    splits = [halves(labels, seed) for seed in range(21)]
    perm, within, fit, score = splits[0]
    np.testing.assert_array_equal(perm, archive['perm'])
    np.testing.assert_array_equal(within, archive['within'])

    # Keep track of physical-coordinate provenance separately from displayed assets.
    modes, paths = {}, {}

    def coords(chain, net):
        key = chain, net
        if key not in modes:
            path = _embed(net) / f'op_knn15_{chain}.npz'
            sites = LAYERS if chain == 'trunk' else (*LAYERS, 'pool', 'code' if net in (*AE10, *AE64) else 'logits')
            if (ROOT / path).is_file():
                with np.load(ROOT / path) as op:
                    np.testing.assert_array_equal(op['sites'], sites)
                    v = op['vecs'][:, :, :K].astype(np.float64)
            else:
                path = _embed(net) / 'knn.npy'
                prefix = f'knn15_{chain}_'
                i = ix[net]
                c, t, vals = (archive[prefix + field][i] for field in ('c', 't', 'vals'))
                v = _rebuild(np.load(ROOT / path)[:len(sites)], c, t, vals)
            if v.shape != (len(sites), n, K) or not np.isfinite(v).all():
                raise ValueError(f'{path}: bad physical coordinate array')
            modes[key], paths[key] = v, path
        return modes[key]

    def provenance(chain, pairs):
        return tuple(dict.fromkeys(paths[chain, net] for pair in pairs for net in pair))

    replay = {}

    def measure(chain, a, b, exchange=''):
        key = chain, a, b, exchange
        if key not in replay:
            va, vb = coords(chain, a), coords(chain, b)
            if exchange:
                vb = vb[:, {'within': within, 'perm': perm}[exchange]]
            rotation, value = share(va, vb, fit, score)
            field = f'knn15_{chain}_cos' + (f'_{exchange}' if exchange else '')
            stored = archive[field][ix[a], ix[b]]
            # Preserve failure diagnostics even if the figure disagrees too.
            agree_figure(add, f'@ae.archive.{field}.{a}.{b}', value, stored, 'R',
                         COMPARE, *provenance(chain, [(a, b)]), atol=1e-6)
            replay[key] = rotation, value
        return replay[key]

    pairs = {
        'ae_init': list(product(AE10, INIT)), 'ae_clf': list(product(AE10, CLF)),
        'ae_ae': [AE10], 'clf_init': list(product(CLF, INIT)), 'clf_clf': [CLF],
        'ae64_init': list(product(AE64, INIT)), 'ae64_clf': list(product(AE64, CLF)), 'ae64_ae': [AE64],
    }
    curves = {key: np.stack([measure('trunk', a, b)[1] for a, b in group]) for key, group in pairs.items()}
    chart_series = {
        'story_ref': {'series': ('ae_init', 'ae_clf', 'ae_ae'), 'extra': ('clf_init', 'clf_clf')},
        'story_width': {'series': ('ae64_init', 'ae64_clf', 'ae64_ae'), 'extra': ()},
    }
    line_labels = {
        'ae_init': 'untrained', 'ae_clf': 'classifier', 'ae_ae': 'another autoencoder',
        'clf_init': 'classifier vs untrained', 'clf_clf': 'two classifiers',
        'ae64_init': 'untrained', 'ae64_clf': 'classifier', 'ae64_ae': 'another autoencoder',
    }
    for chart, sections in chart_series.items():
        curve = figures[chart]
        agree_figure(add, f'@ae.{chart}.x', np.arange(1, len(LAYERS) + 1), curve['x'], 'R', FIGURES, atol=0)
        for section, groups in sections.items():
            actual = curve.get(section, [])
            if len(actual) != len(groups):
                raise ValueError(f'{chart}.{section}: expected {len(groups)} series, got {len(actual)}')
            for k, line in zip(groups, actual):
                expected = curves[k]
                files = (FIGURES, COMPARE, *provenance('trunk', pairs[k]))
                add(f'@ae.{chart}.{k}.label', line['label'], 'R', FIGURES,
                    literal=(line['label'], line_labels[k]))
                agree_figure(add, f'@ae.{chart}.{k}.y', expected.mean(axis=0), line['y'], 'R', *files)
                agree_figure(add, f'@ae.{chart}.{k}.pairs', expected, line['pairs'], 'R', *files)
    for key, value in curves.items():
        if key != 'ae64_ae':
            add(f'pair.{key}.l10', value[:, -1].mean(), 'R', COMPARE, *provenance('trunk', pairs[key]), places=2)
    for key in ('ae_ae', 'clf_clf'):
        (a, b), = pairs[key]
        add(f'within.{key}.l10', measure('trunk', a, b, 'within')[1][-1], 'R',
            COMPARE, *provenance('trunk', pairs[key]), places=2)
    for key in ('ae_init', 'ae_clf'):
        full = [measure('full', a, b)[1][9] for a, b in pairs[key]]
        add(f'full.{key}.l10', float(np.mean(full)), 'R', COMPARE, *provenance('full', pairs[key]), places=2)

    # The shuffle baseline is described in the chart label, not a separate fact.
    all_nets = (*ZOO, *CLF, *INIT, *AE10, *AE64)
    shuffled = np.stack([measure('trunk', a, b, 'perm')[1] for a, b in permutations(all_nets, 2)])
    floor = figures['story_ref']['floor']
    agree_figure(add, '@ae.story_ref.floor', 0, floor['y'], 'R', FIGURES, COMPARE, atol=0)
    add('@ae.story_ref.floor.label', floor['label'], 'R', FIGURES, COMPARE,
        literal=(floor['label'], 'images shuffled ≈ 0'))
    null_range = (float(shuffled.min()), float(shuffled.max()))
    add('@ae.story_ref.null.rounded_range', '–'.join(rounded(value, 2) for value in null_range), 'R',
        COMPARE, *provenance('trunk', permutations(all_nets, 2)), literal=('−0.03–0.01', '−0.03–0.01'))

    def gap(a, f, s, chain='trunk'):
        reference = coords(chain, a)
        init = [share(reference, coords(chain, b), f, s)[1] for b in INIT]
        clf = [share(reference, coords(chain, b), f, s)[1] for b in (*CLF, *ZOO)]
        return np.min(init, axis=0) - np.max(clf, axis=0)

    margin = min(float(gap(a, f, s).min()) for a in AE10 for _, _, f, s in splits)
    add('margin.min', margin, 'R', COMPARE, *provenance('trunk', product(AE10, (*INIT, *CLF, *ZOO))), places=2)
    for layer_scope, actual, files in (
        ('trunk.ae10', margin > 0, provenance('trunk', product(AE10, (*INIT, *CLF, *ZOO)))),
        ('trunk.ae64', all(np.all(gap(a, fit, score) > 0) for a in AE64),
         provenance('trunk', product(AE64, (*INIT, *CLF, *ZOO)))),
        ('full.ae10', all(np.all(gap(a, fit, score, 'full')[:10] > 0) for a in AE10),
         provenance('full', product(AE10, (*INIT, *CLF, *ZOO)))),
    ):
        agree_figure(add, f'@ae.order.{layer_scope}', int(actual), 1, 'R', COMPARE, *files, atol=0)
    full64 = np.stack([gap(a, fit, score, 'full')[:10] for a in AE64])
    switched = (np.flatnonzero((full64 < 0).any(axis=0)) + 1).tolist()
    agree_figure(add, '@ae.order.full.ae64.reversal_layers', switched, [6, 7, 8], 'R',
                 COMPARE, *provenance('full', product(AE64, (*INIT, *CLF, *ZOO))), atol=0)

    maps = figures['maps']
    op_ids = [f'ae-{net}-trunk' for net in PANELS]
    if [p['op'] for p in maps['panels']] != op_ids or tuple(maps['layers']) != LAYERS:
        raise ValueError('AE linked-map panel IDs/order or layer chain differs from spec')
    for field, expected in (('start', 0), ('k', 5), ('picks', [105, 19, 264, 334, 56, 1094, 545, 944])):
        agree_figure(add, f'@ae.maps.{field}', maps[field], expected, 'R', FIGURES, PROBES, atol=0)
    package = {net: OPS / op / 'op.json' for net, op in zip(PANELS, op_ids)}
    decoded = {}
    for net, path in package.items():
        meta = json.loads((ROOT / path).read_text())
        if meta['kinds']['joint']['dtype'] != 'i16' or tuple(meta['chain']) != LAYERS:
            raise ValueError(f'{path}: expected i16 trunk package')
        for key, data in (('ids_sha256', ids.astype('<i8')), ('labels_sha256', labels.astype('i1'))):
            digest = hashlib.sha256(data.tobytes()).hexdigest()
            add(f'@ae.maps.{net}.{key}', digest, 'R', PROBES, path, literal=(meta['probe'][key], meta['probe'][key]))
        decoded[net] = load_package(ROOT / path)
        if decoded[net].shape != (len(LAYERS), n, K) or not np.isfinite(decoded[net]).all():
            raise ValueError(f'{path}: invalid decoded coordinates')

    ref = PANELS[0]
    for net, panel in zip(PANELS, maps['panels']):
        matrix = np.asarray(panel['R'], dtype=np.float64)
        if net == ref:
            if panel['agree'] is not None:
                raise ValueError('AE reference panel must not display agreement')
            q = np.eye(K)
            stored = np.ones(len(LAYERS))
        else:
            q, value = measure('trunk', ref, net)
            stored = panel['agree']
            agree_figure(add, f'@ae.maps.{net}.agree', value, stored, 'R',
                         FIGURES, COMPARE, *provenance('trunk', [(ref, net)]))
            if net in (INIT[0], CLF[0]):
                key = 'init' if net == INIT[0] else 'clf'
                add(f'ref.{key}.l1', value[0], 'R', COMPARE, *provenance('trunk', [(ref, net)]), places=2)
        agree_figure(add, f'@ae.maps.{net}.R', q, matrix, 'R', FIGURES, COMPARE,
                     *provenance('trunk', [(ref, net)]))
        q16, _ = share(decoded[ref], decoded[net], fit, score)
        agree_figure(add, f'@ae.maps.{net}.decoded_R', q16, matrix, 'R', FIGURES, package[ref], package[net], atol=1e-3)
        agree_figure(add, f'@ae.maps.{net}.decoded_agree', score_turned(decoded[ref], decoded[net], matrix, score),
                     stored, 'R', FIGURES, package[ref], package[net], atol=1e-3)

    add('probe.n', n, 'R', PROBES, places=0)
    add('map.k', decoded[ref].shape[-1], 'R', package[ref], places=0)
    add('sample.half', len(fit), 'R', PROBES, COMPARE, places=0)
    neighbors = {net: np.stack([nn5(layer) for layer in x]) for net, x in decoded.items()}
    # Check the two examples chosen in the spec against the same i16 neighbours.
    for layer, expected in ((0, [2, 1, 0]), (9, [2, 0, 0])):
        observed = [_overlap(neighbors[ref][layer, 105], neighbors[net][layer, 105]) for net in PANELS[1:]]
        agree_figure(add, f'@ae.maps.pick105.l{layer+1}.overlap', observed, expected, 'R',
                     FIGURES, *package.values(), atol=0)
    for key, image, net, expected in (('dog.ae', 105, ref, 1), ('dog.clf', 105, CLF[0], 5),
                                     ('car.ae', 545, ref, 5)):
        observed = (labels[neighbors[net][-1, image]] == labels[image]).sum()
        agree_figure(add, f'@ae.maps.pick.{key}.same5.l10', observed, expected, 'R',
                     FIGURES, PROBES, package[net], atol=0)
    after = maps['afterLive']
    footer_text = ('At layer {n}, averaged over all ' + f'{n:,}' + ' images, the second autoencoder '
                   'shares {a} of these five, the untrained network {b} and the classifier {c}.')
    add('@ae.maps.afterLive.text', footer_text, 'R', FIGURES, PROBES, literal=(after['text'], after['text']))
    footer = after['values']
    if len(footer) != len(LAYERS) or any(len(row) != len(PANELS) - 1 for row in footer):
        raise ValueError('AE afterLive.values must have ten rows of three strings')
    foot_values = []
    for col, (key, net) in enumerate(zip(('ae2', 'init', 'clf'), PANELS[1:])):
        avg = _overlap(neighbors[ref], neighbors[net]).mean(axis=1)
        foot_values.append(avg)
        for l, value in enumerate(avg):
            files = package[ref], package[net]
            add(f'ov5.{key}.l{l+1}', value, 'R', *files, places=1)
            add(f'@ae.maps.afterLive.{key}.l{l+1}', rounded(value, 1), 'R', FIGURES, *files,
                literal=(repr(footer[l][col]), footer[l][col]))
    agree_figure(add, '@ae.maps.afterLive.order', int(np.all(foot_values[1] > foot_values[2])), 1, 'R',
                 FIGURES, *package.values(), atol=0)

    # Probe thumbnails: a 4x4 grid of 8x8 block means in each of three channels.
    thumb = images.astype(np.float64).reshape(n, 3, 4, 8, 4, 8).mean(axis=(3, 5)).reshape(n, 48)
    thumb -= thumb.mean(axis=0)
    thumb /= np.linalg.norm(thumb, axis=1, keepdims=True)
    thumb_nn = nn5(thumb)
    for key, net in zip(('ae', 'init', 'clf'), (ref, INIT[0], CLF[0])):
        nn = neighbors[net][-1]
        if key != 'init':
            add(f'same5.{key}.l10', (labels[nn] == labels[:, None]).sum(axis=1).mean(), 'R',
                PROBES, package[net], places=1)
        add(f'look5.{key}.l10', _overlap(nn, thumb_nn).mean(), 'R', PROBES, package[net], places=1)
    add('same5.chance', 5 * (counts[0] - 1) / (n - 1), 'R', PROBES, places=1)

    for net in CLF:
        path = FETCH / 'nets' / net / 'info.json'
        value = json.loads((ROOT / path).read_text())['log'][-1]['test_acc']
        add(f'acc.{net.replace("-", "_")}', value, 'S', path, places=1)
    path = FETCH / 'nets' / AE10[0] / 'info.json'
    add('train.steps', json.loads((ROOT / path).read_text())['steps'], 'S', path, places=0)
    note('AE story: physical replay uses staged operators when present. Otherwise it independently balances the '
         'neighbour kernels, recomputes the site scales, and checks the archived coupling at the spatial–temporal '
         f'crossing. The ordered-pair shuffled score range is [{null_range[0]:.6f}, {null_range[1]:.6f}].')
