"""Independently replay monotonicity figures and facts from archived measurements."""
import base64
import gzip
import json
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import orth, orthogonal_procrustes
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata, spearmanr
from audit_story import agree_figure

ROOT = Path(__file__).resolve().parents[2]
ENTRY = 'mono'
CASES = ('cifar', 'inval', 'c10up')
KS = (5, 10, 20, 40)
PERCENTS = frozenset([f'sp.{case}.away' for case in CASES] + [f'g.{case}.{k}' for case in CASES for k in ('nb', 'nb.side', 'nb.pix')])
GROUPED = frozenset({'n', 'pairs', 'g.pairs'})
END_REFERENCES = {
    'stem-logits': 'full',
    'pix-logits': 'full+pix',
    'stem-labels': 'full/labels',
    'pix-labels': 'full+pix/labels',
}
EXPLORER_RATIOS = ('1/100', '1/10', '1/3', '1', '10')
BALANCE = EXPLORER_RATIOS.index('1')
SQUARE_MEASURES = {
    'cka': 'linear CKA',
    'rsa': 'RSA similarity (rank correlation of pair distances)',
    'nn_overlap': 'shared nearest neighbours',
    'spectral_rsa': 'RSA similarity inside the joint map (at balance)',
}


def signed(key):
    if key == 'sq.inval.big' or (key.startswith('g.') and '.extra' in key):
        return True
    return key.startswith('rev.') or (key.startswith(('b.', 'r.')) and any(
        marker in key for marker in ('.maxstep', '.rise1', '.rise2', '.rise3', '.rise4', '.big.')))


def ari(a, b):
    _, a = np.unique(a, return_inverse=True)
    _, b = np.unique(b, return_inverse=True)
    counts = np.bincount(a * (b.max() + 1) + b, minlength=(a.max() + 1) * (b.max() + 1)).reshape(a.max() + 1, b.max() + 1).astype(np.float64)
    choose = lambda x: np.sum(x * (x - 1) / 2)
    x, y, both = choose(counts.sum(axis=1)), choose(counts.sum(axis=0)), choose(counts)
    total = len(a) * (len(a) - 1) / 2
    expected = x * y / total
    denom = (x + y) / 2 - expected
    return (both - expected) / denom if denom else 1.0


def site_name(name):
    if name.startswith('b') and name[1:].isdigit():
        return 'resblock ' + name[1:]
    return {'pool': 'pooled'}.get(name, name)


def unit_ranks(distances):
    ranks = rankdata(distances, axis=1)
    ranks -= ranks.mean(axis=1, keepdims=True)
    return ranks / np.linalg.norm(ranks, axis=1, keepdims=True)


def regroup(case, z, sites, base, chart, put, fig, lit):
    path = f'{base}/arrays.npz'
    archive_path = f'{base}/regroup.json'
    archive = json.loads((ROOT / archive_path).read_text())
    distances = z['progress/dissimilarities']
    pairs = z['progress/pairs']
    labels = z['true_labels']
    different = labels[pairs[0]] != labels[pairs[1]]
    ranked = unit_ranks(np.vstack((distances, different)))
    pixels, stem, logits = (sites.index(name) for name in ('pixels', 'stem', 'logits'))
    inner = range(stem + 1, logits)

    # Unit-length centered ranks turn residual R² into the squared projection norm.
    def projection(*predictors):
        return orth(ranked[list(predictors)].T)

    def score(response, basis):
        return np.sum(np.square(response @ basis), axis=-1)

    ends_basis = projection(stem, logits)
    ends = score(ranked[:-1], ends_basis)
    expanded = score(ranked[:-1], projection(stem, logits, pixels, -1))
    side = [score(ranked[i], projection(i - 1, i + 1)) for i in inner]
    weights = np.arange(101) / 100
    blended = (1 - weights[:, None]) * distances[stem] + weights[:, None] * distances[logits]
    blends = score(unit_ranks(blended), ends_basis)
    lowest = min(inner, key=ends.__getitem__)
    extra = expanded - ends
    expected_sites = [site_name(name) for name in sites]
    lit(f'{case}.regroup.sites', chart['sites'], expected_sites)
    lit(f'{case}.regroup.lowest', chart['lowest'], lowest)
    lit(f'{case}.regroup.either.availability',
        [i for i, value in enumerate(chart['either']) if value is not None], list(inner))
    fig(f'{case}.regroup.ends', ends, chart['ends'], path)
    fig(f'{case}.regroup.either', side, [value for value in chart['either'] if value is not None], path)
    fig(f'{case}.regroup.blend', min(blends), chart['blend'], path)
    fig(f'{case}.regroup.archive.blends', blends, archive['blends'], path, 1e-9, archive_path)
    fig(f'{case}.regroup.archive.extra', expanded,
        [row['ends_pixels_labels'] for row in archive['rows']], path, 1e-9, archive_path)
    put(f'g.{case}.low', ends[lowest], path)
    put(f'g.{case}.blend', min(blends), path)
    # Share of an image's 15 nearest neighbours that are in neither reference layer's 15 nearest
    # (vectorised: compare every neighbour against every reference neighbour).
    near = z['progress/neighbours']

    def neither(i, *refs):
        known = np.concatenate([near[j] for j in refs], axis=1)
        return float(np.mean(~(near[i][:, :, None] == known[:, None, :]).any(axis=2)))

    put(f'g.{case}.nb', neither(lowest, stem, logits), path)
    put(f'g.{case}.nb.side', neither(lowest, lowest - 1, lowest + 1), path)
    put(f'g.{case}.nb.pix', neither(pixels, stem, logits), path)
    extra_sites = list(inner)
    if case == 'c10up':
        b4 = sites.index('b4')
        put('g.c10up.extra.b4', extra[b4], path)
        extra_sites.remove(b4)
    put(f'g.{case}.extra', max(extra[extra_sites]), path)
    return lowest, side, pairs.shape[1]


def squares(case, z, sites, chains, base, chart, put, fig, lit):
    path = f'{base}/arrays.npz'
    archive_path = f'{base}/cka.npz'
    sites = [*sites, 'labels']
    labels = z['true_labels']
    a, b = z['progress/pairs']
    different = labels[a] != labels[b]
    ranked = unit_ranks(np.vstack((z['progress/dissimilarities'], different)))
    rsa = ranked @ ranked.T

    neighbours = z['progress/neighbours']
    overlap = np.eye(len(sites))
    for i, j in combinations(range(len(neighbours)), 2):
        common = (neighbours[i, :, :, None] == neighbours[j, :, None, :]).any(axis=2)
        overlap[i, j] = overlap[j, i] = common.mean()
    same_class_count = np.bincount(labels)[labels] - 1
    same_class_neighbours = (labels[neighbours] == labels[None, :, None]).sum(axis=2)
    overlap[:-1, -1] = overlap[-1, :-1] = (same_class_neighbours / same_class_count).mean(axis=1)

    chain = chains['full+pix']
    modes = chain['K']['32']
    frames = z['frames/full+pix'][:, :, :modes].astype(float)
    frames *= np.exp(-np.asarray(chain['eigenvalues'][:modes]))
    distances = [np.square(frame[a] - frame[b]).sum(axis=1) for frame in frames]
    spectral_ranks = unit_ranks(np.vstack((*distances, different)))
    spectral_rsa = spectral_ranks @ spectral_ranks.T
    lit(f'{case}.squares.sites', chart['sites'], [site_name(name) for name in sites])
    lit(f'{case}.squares.measures', sorted(chart['m']), sorted(SQUARE_MEASURES))
    with np.load(ROOT / archive_path) as archive:
        lit(f'{case}.squares.archive.sites', archive['sites'].tolist(), sites, archive_path)
        for key, matrix in [('rsa', rsa), ('nn_overlap', overlap), ('spectral_rsa', spectral_rsa)]:
            fig(f'{case}.squares.{key}', matrix, chart['m'][key], path, .0005001)
            fig(f'{case}.squares.archive.{key}', matrix, archive[key], path, 1e-7, archive_path)
        cka = archive['cka']
        debiased = archive['cka_debiased']
    fig(f'{case}.squares.cka', cka, chart['m']['cka'], archive_path, .0005001)
    # Geometry agreement uses the whole square, including the pixel and label references.
    upper = np.triu_indices(len(sites), 1)
    put(f'sq.{case}.rho', spearmanr(cka[upper], rsa[upper]).statistic, path, 'P')
    put(f'sq.{case}.rho.deb', spearmanr(cka[upper], debiased[upper]).statistic, archive_path, 'P')
    logits = sites.index('logits')
    stem = sites.index('stem')
    steps = -np.diff(cka[stem:logits + 1, logits])
    put(f'sq.{case}.rises', np.count_nonzero(steps > 0), archive_path, 'P')
    if case == 'inval':
        put('sq.inval.big', max(steps), archive_path, 'P')
        i = stem + int(np.argmax(steps))
        lit('inval.squares.big.edge', sites[i:i + 2], ['b12', 'b13'], archive_path)


def rms_trajectory(distances, samples):
    rms = np.sqrt(np.mean(distances**2, axis=1))
    curves = np.sqrt((distances**2) @ samples) / rms[0]
    return rms / rms[0], curves, rms[0]


def spectral(case, z, raw, raw_ci, chain, base, chart, spec, sweep, rng, put, fig, lit):
    path = f'{base}/coupling.npz'
    archive_path = f'{base}/coupling.json'
    archive = json.loads((ROOT / archive_path).read_text())
    sites = chain['sites']
    ratios = sweep['ratios']
    balance = ratios.tolist().index(1)
    lit(f'{case}.spectral.archive.sites', sweep['sites'].tolist(), sites, path)
    lit(f'{case}.spectral.probe_ids', np.array_equal(sweep['probe_ids'], z['probe_ids']), True, path)
    lit(f'{case}.spectral.ratios', spec['ratios'],
        [str(Fraction(ratio).limit_denominator(100)) for ratio in ratios], path)
    lit(f'{case}.spectral.balance', spec['balance'], balance, path)
    lit(f'{case}.spectral.sites', chart['sites'], [site_name(name) for name in sites])
    lit(f'{case}.spectral.row_count', len(chart['rows']), len(ratios))
    fig(f'{case}.spectral.raw', raw, chart['raw'], f'{base}/arrays.npz')

    n = len(z['probe_ids'])
    boot = archive['bootstrap']
    lit(f'{case}.spectral.bootstrap', boot, dict(draws=2000, seed=0, case_order=list(CASES), pointwise=True),
        archive_path)
    draws = rng.integers(n, size=(boot['draws'], n))
    samples = np.array([np.bincount(draw, minlength=n) for draw in draws]).T / n
    for i, (ratio, row, plotted) in enumerate(zip(ratios, archive['rows'], chart['rows'], strict=True)):
        key = f'{case}.spectral.{i}'
        lit(key + '.archive.ratio', row['ratio'], ratio, archive_path)
        if i == balance:
            modes = chain['K']['32']
            frames = z['frames/full'][:, :, :modes].astype(float)
            weight = np.exp(-np.asarray(chain['eigenvalues'][:modes]))
        else:
            exported = sweep[f'frames/{i}']
            frames = exported.astype(float)
            weight = np.exp(-sweep[f'eigenvalues/{i}'])

        energy = np.square(frames).sum(axis=1)
        effective = np.median(energy.sum(axis=0)**2 / np.square(energy).sum(axis=0))
        distances = np.linalg.norm((frames - frames[-1]) * weight, axis=2)
        curve, trials, stem_rms = rms_trajectory(distances, samples)
        band = np.quantile(trials, [.025, .975], axis=1).T
        step_band = np.quantile(np.diff(trials, axis=0), [.025, .975], axis=1).T
        rises = np.flatnonzero(step_band[:, 0] > 0).tolist()
        away = np.mean(np.any(np.diff(distances, axis=0) > 0, axis=0))

        # The trajectory archive precedes the float16 export. Bound the export's effect
        # on near-ties using half the larger adjacent float16 spacing at each coordinate.
        if i == balance:
            curve_atol = step_atol = band_atol = eff_atol = 1e-9
            away_bounds = (away, away)
        else:
            above = np.nextafter(exported, np.float16(np.inf)).astype(float)
            below = np.nextafter(exported, np.float16(-np.inf)).astype(float)
            half_step = np.maximum(above - frames, frames - below) / 2
            distance_error = np.linalg.norm((half_step + half_step[-1]) * weight, axis=2)
            distance_error[-1] = 0
            stem_error = np.sqrt(np.mean(distance_error[0]**2))
            # The RMS triangle inequality also applies within each bootstrap sample.
            rms_error = np.sqrt(np.mean(distance_error**2, axis=1))
            curve_atol = np.max((rms_error + curve * stem_error) / (stem_rms - stem_error)) + 1e-9
            step_atol = 2 * curve_atol
            trial_error = np.sqrt(distance_error**2 @ samples)
            band_atol = np.max((trial_error + trials * stem_error) / (stem_rms - stem_error)) + 1e-9
            margins = distance_error[1:] + distance_error[:-1]
            changes = np.diff(distances, axis=0)
            away_bounds = tuple(np.any(changes > margin, axis=0).mean() for margin in (margins, -margins))
            lower_energy = np.square(np.maximum(abs(frames) - half_step, 0)).sum(axis=1)
            upper_energy = np.square(abs(frames) + half_step).sum(axis=1)
            eff_lo = np.median(lower_energy.sum(axis=0)**2 / np.square(upper_energy).sum(axis=0))
            eff_hi = np.median(upper_energy.sum(axis=0)**2 / np.square(lower_energy).sum(axis=0))
            eff_atol = max(effective - eff_lo, eff_hi - effective) + 1e-9

        exact_curve = np.asarray(row['relative_to_stem'])
        exact_effective = row['effective_sites_25_50_75'][1]
        exact_away = row['any_away']
        exact_rises = [sites.index(rise['edge'][0]) for rise in row['resolved_rises']]
        fig(key + '.archive.curve', curve, exact_curve, path, curve_atol, archive_path)
        fig(key + '.archive.steps', np.diff(curve), row['signed_steps'], path, step_atol, archive_path)
        fig(key + '.archive.ci', band, row['curve_bootstrap_95'], path, band_atol, archive_path)
        fig(key + '.archive.step_ci', step_band, row['step_bootstrap_95'], path, 2 * band_atol, archive_path)
        fig(key + '.archive.eff', effective, exact_effective, path, eff_atol, archive_path)
        fig(key + '.archive.away', np.clip(exact_away, *away_bounds), exact_away, path, 1e-9, archive_path)
        lit(key + '.archive.rises', exact_rises, rises, archive_path)
        for field, exact in [('curve', exact_curve), ('steps', np.diff(exact_curve)),
                             ('ci', row['curve_bootstrap_95']), ('away', exact_away)]:
            fig(key + '.' + field, exact, plotted[field], archive_path)
        fig(key + '.eff', exact_effective, plotted['eff'], archive_path, .005001)
        lit(key + '.rises', plotted['rises'], rises)

        if ratio == .01:
            put(f'sp.{case}.eff', exact_effective, archive_path, 'P')
            put(f'sp.{case}.sites', len(sites), path)
        if i == balance:
            put(f'sp.{case}.away', away, f'{base}/arrays.npz')
        if case == 'cifar' and (i == balance or ratio == 1 / 3):
            left, right = (sites.index(name) for name in ('b8', 'b9'))
            suffix = 'bal' if i == balance else 'third'
            put(f'sp.cifar.drop.{suffix}', exact_curve[left] - exact_curve[right], archive_path, 'P')
            if i == balance:
                put('sp.cifar.drop.raw', raw[left] - raw[right], f'{base}/arrays.npz')
        if case != 'c10up' and ratio == .1:
            put(f'sp.{case}.tenth.rises', len(rises), path)
        if case == 'c10up' and (i == balance or ratio == .1):
            left, right = (sites.index(name) for name in ('b5', 'b13'))
            suffix = 'bal' if i == balance else 'tenth'
            put(f'sp.c10up.stall.{suffix}', exact_curve[left] - exact_curve[right], archive_path, 'P')
            if i == balance:
                put('sp.c10up.stall.raw', raw[left] - raw[right], f'{base}/arrays.npz')
            else:
                put('sp.c10up.tenth.rises', len(rises), path)
                lit(key + '.resolved_raw_rises_recovered',
                    [sites[j] for j in rises if raw_ci[j][0] > 0], ['b5', 'b8'], path)


def align(frames, target):
    modes = frames.shape[-1]
    rotation, _ = orthogonal_procrustes(frames.reshape(-1, modes), target.reshape(-1, modes))
    return frames @ rotation


def display_bytes(frames):
    sites, images, _ = frames.shape
    scaled = np.clip(frames[..., :2] * np.sqrt(sites * images) / 4, -1, 1)
    return np.rint((scaled + 1) * 127.5).astype(np.uint8)


def explorer(case, z, summary, base, sweep, meta, put_figure, lit):
    path = f'{base}/arrays.npz'
    partition_path = f'{base}/partitions.json'
    frame_path = f'{base}/ends_frames.npz'
    asset = f'site/assets/x/mono/{case}.json'
    doc = json.loads((ROOT / asset).read_text())
    partitions = json.loads((ROOT / partition_path).read_text())

    def check_bytes(key, expected, actual, source, file=asset):
        put_figure(key, expected.ravel(), actual, source, 0, file)

    labels = z['true_labels']
    full_class_names = z['class_names'].tolist()
    class_names = [name.split(',', 1)[0] for name in full_class_names]
    lit(f'{case}.explore.id', doc['case'], case, asset)
    lit(f'{case}.explore.file', meta['file'], f'assets/x/mono/{case}.json')
    lit(f'{case}.explore.title', meta['title'], doc['title'], asset)
    lit(f'{case}.explore.n', doc['n'], len(labels), asset)
    lit(f'{case}.explore.classes', doc['classes'], class_names, asset)
    lit(f'{case}.explore.archive.classes', partitions['classes'], full_class_names, partition_path)
    lit(f'{case}.explore.default_k', [meta['default_k'], doc['default_k']], [summary['k_default']] * 2, asset)
    lit(f'{case}.explore.pairs', sorted(doc['pairs']), sorted(END_REFERENCES), asset)
    lit(f'{case}.explore.ks', sorted(map(int, doc['groups'])), list(KS), asset)
    check_bytes(f'{case}.explore.truth', labels, decode_labels(doc['truth']), path)
    check_bytes(f'{case}.explore.archive.truth', labels, partitions['labels'], path, partition_path)
    with np.load(ROOT / frame_path) as ends:
        lit(f'{case}.explore.ends.probe_ids', np.array_equal(ends['probe_ids'], z['probe_ids']), True, frame_path)
        for name, ref in END_REFERENCES.items():
            row = doc['pairs'][name]
            key = f'{case}.explore.{name}'
            sites = summary['chains'][ref]['sites']
            left = z[f'frames/{ref}'].astype(float)
            right = ends[f'frames/{name}'].astype(float)
            shared = ends[f'sites/{name}'].tolist()
            lit(key + '.end_sites', shared, [sites[0], sites[-1]], frame_path)
            lit(key + '.sites', row['sites'], [site_name(site) for site in sites], asset)
            lit(key + '.ref', row['ref'], ref, asset)
            lit(key + '.L', row['L'], len(sites), asset)
            anchor = left[[sites.index(site) for site in shared]]
            turned = align(right, anchor)
            fit = [[np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(2)] for a, b in zip(anchor, turned)]
            put_figure(key + '.fit', fit, row['fit'], frame_path, .005001, asset)
            check_coords(key + '.right', turned, row['right'], frame_path, check_bytes)
            settings = range(len(EXPLORER_RATIOS)) if name == 'stem-logits' else (BALANCE,)
            lit(key + '.couplings', sorted(map(int, row['left'])), list(settings), asset)
            for i in settings:
                frames, source = left, path
                if name == 'stem-logits':
                    ratio = float(Fraction(EXPLORER_RATIOS[i]))
                    index = sweep['ratios'].tolist().index(ratio)
                    frames = align(sweep[f'frames/{index}'].astype(float), left)
                    source = f'{base}/coupling.npz'
                check_coords(f'{key}.left.{i}', frames, row['left'][str(i)], source, check_bytes)

    for k in KS:
        groups = doc['groups'][str(k)]
        lit(f'{case}.explore.k{k}.pairs', sorted(groups), sorted(END_REFERENCES), asset)
        for name, ref in END_REFERENCES.items():
            row = groups[name]
            key = f'{case}.explore.k{k}.{name}'
            every = z[f'partition/32/{k}/{ref}']
            two = z[f'partition/32/{k}/{name}'][0]
            contingency = np.zeros((k, k), dtype=int)
            np.add.at(contingency, (two, every[0]), 1)
            candidate_ids, reference_ids = linear_sum_assignment(contingency, maximize=True)
            matched = np.empty(k, dtype=np.uint8)
            matched[candidate_ids] = reference_ids
            check_bytes(key + '.every', every[0], decode_labels(row['every']), path)
            check_bytes(key + '.ends', matched[two], decode_labels(row['ends']), path)
            saved = partitions['by_k'][str(k)][name]['matched_to'][ref]['labels']
            check_bytes(key + '.archive.ends', matched[two], saved, path, partition_path)
            put_figure(key + '.ari', ari(two, every[0]), row['ari'], path, .000051, asset)
            scores = [ari(a, b) for a, b in combinations(every, 2)]
            restart = [np.mean(scores), *np.quantile(scores, [.05, .95])]
            put_figure(key + '.restart', restart, row['restart'], path, .000051, asset)


def decode_labels(encoded):
    return np.frombuffer(base64.b64decode(encoded, validate=True), dtype=np.uint8)


def check_coords(key, frames, file, source, check_bytes):
    path = ROOT / 'site' / file
    with gzip.open(path, 'rb') as archive:
        actual = np.frombuffer(archive.read(), dtype=np.uint8)
    check_bytes(key, display_bytes(frames), actual, source, f'site/{file}')


def story(add, note):
    doc = json.loads((ROOT / 'site/assets/x/mono.json').read_text())
    facts = json.loads((ROOT / 'site/assets/x/mono.facts.json').read_text())
    def put(key, value, source, tier='R'):
        text = facts[key]['text'].lstrip('+').rstrip('%').replace('−', '-')
        places = len(text.split('.')[1]) if '.' in text else 0
        add(key, float(value), tier, source, places=places)
    def fig(key, a, b, source, atol=0.000051, target='site/assets/x/mono.json'):
        agree_figure(add, '@' + key, a, b, 'R', source, target, atol=atol)
    def lit(key, a, b, source='site/assets/x/mono.json'):
        result = True if a == b else f'expected {b!r}, found {a!r}'
        add('@' + key, result, 'R', source, literal=('exact match', True))
    def ranks(z):
        ranks = unit_ranks(z['progress/dissimilarities'])
        return 1 - ranks @ ranks.T

    explore = doc['explore']
    for name in ('regroup', 'squares', 'spectral', 'explore'):
        lit(name + '.case_order', [row['id'] for row in doc[name]['cases']], list(CASES))
    lit('squares.measure_order', doc['squares']['measures'],
        [dict(id=key, name=name) for key, name in SQUARE_MEASURES.items()])
    lit('explore.ends', explore['ends'], list(END_REFERENCES))
    lit('explore.ks', explore['ks'], list(KS))
    lit('explore.coupling_order', explore['couplings'], list(EXPLORER_RATIOS))
    lit('explore.balance', explore['balance'], BALANCE)
    rng = np.random.default_rng(0)
    side_scores = []
    for case in CASES:
        base = f'data/mono/{case}'
        path = f'{base}/arrays.npz'; src = f'{base}/summary.json'
        s = json.loads((ROOT / src).read_text()); z = np.load(ROOT / path)
        sites = s['progress']['sites']
        regroup_chart = next(row for row in doc['regroup']['cases'] if row['id'] == case)
        lowest, sides, pair_count = regroup(case, z, sites, base, regroup_chart, put, fig, lit)
        side_scores.extend(sides)
        squares_chart = next(row for row in doc['squares']['cases'] if row['id'] == case)
        squares(case, z, sites, s['chains'], base, squares_chart, put, fig, lit)
        D = ranks(z); curve = D[:, -1]; steps = np.diff(curve[1:]); nr = s['progress']['targets']['logits']['native_rise']
        rises = np.flatnonzero(steps > 0); ci = nr['all_step_bootstrap_95']
        spectral_chart = next(row for row in doc['spectral']['cases'] if row['id'] == case)
        meta = next(row for row in explore['cases'] if row['id'] == case)
        with np.load(ROOT / base / 'coupling.npz') as sweep:
            raw = curve[1:] / curve[1]
            spectral(case, z, raw, ci, s['chains']['full'], base, spectral_chart, doc['spectral'], sweep, rng, put, fig, lit)
            explorer(case, z, s, base, sweep, meta, fig, lit)
        d = next(x for x in doc['depth']['cases'] if x['id'] == case)
        lit(case+'.depth.sites', d['sites'], [site_name(x) for x in sites])
        lit(case+'.depth.lowest', d['lowest'], lowest)
        fig(case+'.depth', curve, d['distance'], path)
        fig(case+'.steps', steps, d['steps'], path, 0.0000051)
        for target, index in [('stem', 1), ('pixels', 0)]: fig(case+'.depth.'+target, D[:, index], d['others'][target], path)
        fig(case+'.pixel_step', [curve[1]-curve[0]], [d['pixel_step']], path, 0.0000051)
        fig(case+'.intervals', ci, d['ci'], src, 0.0000051)
        lit(case+'.rises', d['rises'], rises.tolist())
        lit(case+'.resolved', d['resolved'], [i for i in rises if ci[i][0] > 0])
        put(f'b.{case}.rises',len(rises),path); put(f'b.{case}.resolved',sum(ci[i][0]>0 for i in rises),src,'S')
        put(f'b.{case}.maxstep',max(steps),path)
        for bound,v in zip(('lo','hi'),nr['selected_step_bootstrap_95']): put(f'b.{case}.maxstep.{bound}',v,src,'S')
        for j,i in enumerate(rises,1):
            put(f'b.{case}.rise{j}',steps[i],path)
            for bound,v in zip(('lo','hi'),ci[i]): put(f'b.{case}.rise{j}.{bound}',v,src,'S')
        for name,i in [('stem',1),('pool',-2)]: put(f'b.{case}.d.{name}',curve[i],path)
        if case == 'cifar':
            i=np.argmin(steps)
            put('b.cifar.drop.from',curve[i+1],path); put('b.cifar.drop.to',curve[i+2],path)
        if case == 'c10up':
            i=np.argmax(steps)
            for target,j in [('stem',1),('pixels',0)]: put('b.c10up.big.'+target,D[i+2,j]-D[i+1,j],path)
        rev=next(x for x in doc['reversal']['cases'] if x['id']==case)
        er=s['controls']['exact_reversal']
        for field in ('ordered_mix', 'backtracking_mix'):
            fig(case+'.reversal.'+field, er[field], rev[field], src, 1e-9)
        lit(case+'.reversal.planted', rev['planted'], er['planted_edge_indices'], src)
        start,end=z['progress/dissimilarities'][[1,-1]]
        for kind in ('ordered','backtracking'):
            target=rankdata(end); target-=target.mean(); target/=np.linalg.norm(target)
            vals=[]
            for mix in er[kind+'_mix']:
                v=rankdata((1-mix)*start+mix*end); v-=v.mean(); v/=np.linalg.norm(v); vals.append(1-v@target)
            fig(case+'.reversal.'+kind, vals, rev[kind],path)
            if case=='cifar' and kind=='backtracking':
                for j,i in enumerate((1,3),1): put(f'rev.cifar.rise{j}',vals[i+1]-vals[i],path)
        for k in KS:
            def part(name): return z[f'partition/32/{k}/{name}'][0]
            for group,ends,full,crop in [('stem','stem-logits','full','full@ends'),('pix','pix-logits','full+pix','full+pix@ends')]:
                row=next(x for x in doc['ends']['by_k'][str(k)] if x['case']==case and x['group']==group)
                values=[ari(part(ends),part(full)),ari(part(crop),part(full)),ari(part(ends),part(crop))]
                fig(f'{case}.{k}.{group}.ends',values,[row['ends_full'],row['crop_full'],row['ends_crop']],path)
                shuffled=s['partitions']['32'][str(k)]['comparisons'][ends][full]['shuffled']['ari']['mean']
                fig(f'{case}.{k}.{group}.shuffled', [shuffled], [row['shuffled']], src)
                for label,name in [('full',full),('ends',ends),('crop',crop)]:
                    batch=z[f'partition/32/{k}/{name}']; scores=[ari(a,b) for a,b in combinations(batch,2)]
                    vals=[np.mean(scores),*np.quantile(scores,[.05,.95])]
                    fig(f'{case}.{k}.{group}.restart.{label}',vals,row['restart'][label],path)
                    if k==10 and label!='crop': put(f'a.{case}.{group}.rs.{label}',vals[0],path)
                if k==10:
                    for name,v in zip(('ends','crop','reembed'),values): put(f'a.{case}.{group}.{name}',v,path)
            if k in (10,40):
                for name in ('stem-labels','pix-labels','stem-logits'):
                    put(f'cls.{case}.k{k}.'+name.replace('-','_'),ari(part(name),z['true_labels']),path)
        put(f'cls.{case}.n',len(np.unique(z['true_labels'])),path)
        layers=z['layer/10/full']; layerdoc=next(x for x in doc['layers']['cases'] if x['case']==case)
        lit(case+'.layers.sites', layerdoc['sites'], [site_name(x) for x in s['layer_partitions']['full']['10']['sites']])
        fig(case+'.layers.first',[ari(x,layers[0]) for x in layers],layerdoc['first'],path)
        fig(case+'.layers.last',[ari(x,layers[-1]) for x in layers],layerdoc['last'],path)
        plant=z['synthetic/plant']; ends=z['synthetic/10/ends'][0]; interp=z['synthetic/10/interpolated'][0]; planted=z['synthetic/10/planted'][0]
        idx=s['sensitivity']['planted_partition']['planted_site_index']
        vals=[ari(ends,interp),ari(ends,planted),ari(planted,interp),ari(planted,plant),ari(z['synthetic/layers/10/planted'][idx],plant)]
        row=next(x for x in doc['planted']['rows'] if x['case']==case)
        fig(case+'.planted',vals,[row[x] for x in ('before','after','moved','seen','alone')],path)
        for key,v in zip(('before','after'),vals): put(f'plant.{case}.{key}',round(v,4),path)
        if case=='cifar':
            put('n',len(z['true_labels']),path); put('pairs',z['progress/pairs'].shape[1],path); put('draws',s['progress']['bootstrap_draws'],src,'S')
            put('g.pairs', pair_count, path)
            regroup_pairs = pair_count
        else:
            lit(case + '.regroup.pairs', pair_count, regroup_pairs, path)
        z.close()
    put('g.side.lo', min(side_scores), 'data/mono/*/arrays.npz')
    put('g.side.hi', max(side_scores), 'data/mono/*/arrays.npz')
    for unit in ('cifar-seed1','cifar-500','inval-500','c10up-500'):
        path=f'data/mono/{unit}/arrays.npz'; src=f'data/mono/{unit}/summary.json'; z=np.load(ROOT/path); s=json.loads((ROOT/src).read_text())
        key='r.'+unit.replace('-','_'); nr=s['progress']['targets']['logits']['native_rise']; steps=np.diff(ranks(z)[1:,-1])
        put(key+'.maxstep',max(steps),path)
        for bound,v in zip(('lo','hi'),nr['selected_step_bootstrap_95']): put(key+'.maxstep.'+bound,v,src,'S')
        put(key+'.resolved',sum(a>0 for a,b in nr['all_step_bootstrap_95']),src,'S')
        put(key+'.ends',ari(z['partition/32/10/stem-logits'][0],z['partition/32/10/full'][0]),path)
    note('CKA and debiased CKA use saved matrices because the activation Grams are outside the audit archive. '
         'The rank agreement uses the upper triangle of the full comparison square, including pixels and labels.')
    note('Spectral trajectories and intervals are replayed from frames. For couplings exported in float16, '
         'the audit bounds the precision loss before checking displayed values against the full-precision archive.')
    note('The depth bootstrap intervals and draw count, and the shuffled ARI baselines, use summary.json. '
         'Explorer partitions use the stored k-means batches.')
