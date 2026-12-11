"""Independent audit of the "One partition at every layer" section of the cg-patching page (cg/SPEC_carry.md).

Does not import the generator or read cg/results/carry.json: every value is recomputed from the per-image arrays of
the 4 units (cg/out/carry/<net>/<split>.npz, written by cg/stage_carry.py). Per replicate and layer, a cell is the
mean over held-out images (NaN-skipping); pooled values are means over the replicates. The 0.5 bar is read from
cg/analyze_carry.py source text (tier S). Called from audit_cg.story.
"""
import ast
import html
import re
from pathlib import Path

import numpy as np

ENTRY = 'cg-patching'
FRAG = f'site/content/experiments/{ENTRY}.html'
UNITS = 'cg/out/carry'
NPZ = f'{UNITS}/*/*.npz'
ANALYZE = 'cg/analyze_carry.py'
PATCH = tuple(f'b{i}' for i in range(1, 10))                    # page layers 2..10
CARRIED = ('b_stem', *(f'b_b{i}' for i in range(1, 10)))         # page layers 1..10
LATE = PATCH[3:]                                                 # page layers 5..10
LAST = 'b_b9'
THROUGH = ('a1_traj', 'a1_traj_nl', 'a2_pairs', 'a2_pairs_nl')
# fact name -> arm id, as this audit reads the page's labels
ARMS = {'l10': 'b_b9', 'l9': 'b_b8', 'a1': 'a1_traj', 'a2': 'a2_pairs', 'pca': 'c_pca', 'walk': 'd_avgwalk',
        'logit': 'e_logit', 'class': 'e_class', 'a1nl': 'a1_traj_nl', 'a2nl': 'a2_pairs_nl', 'pcanl': 'c_pca_nl',
        'walknl': 'd_avgwalk_nl'}
# row label on the page -> arm id (tables and heatmap)
LABELS = {
    'layer 10’s clusters, carried': 'b_b9', 'layer 9’s clusters, carried': 'b_b8',
    'through-depth, whole path': 'a1_traj', 'through-depth, (image, layer) pairs': 'a2_pairs',
    'k-means on the path’s principal components': 'c_pca', 'k-means on the averaged walk': 'd_avgwalk',
    'k-means on the output scores': 'e_logit', 'class labels': 'e_class',
    'through-depth, whole path, without output': 'a1_traj_nl',
    'through-depth, (image, layer) pairs, without output': 'a2_pairs_nl',
    'k-means on the path’s principal components, without output': 'c_pca_nl',
    'k-means on the averaged walk, without output': 'd_avgwalk_nl',
    'whole path': 'a1_traj', 'image–layer pairs': 'a2_pairs', 'PCA path': 'c_pca', 'averaged walk': 'd_avgwalk',
    'output k-means': 'e_logit', **{f'layer {i + 1}': a for i, a in enumerate(CARRIED)},
}
PERCENTS = frozenset((*(f'carry.agree.{x}' for x in ('a1', 'a2', 'stem', 'lo', 'hi')), 'carry.agree_s.lo', 'carry.agree_s.hi'))
KEY = re.compile(r'k(\d+)_([WPS])_(.+)_(b\d)_(regret|labE|labF)$')


def replay(root):
    """reps -> {(k, rule, arm, site): {regret, labE, labF}} with only the fields needed."""
    files = sorted((root / UNITS).glob('*/*.npz'))
    if len(files) != 4:
        raise ValueError(f'{UNITS}: expected 4 units, found {len(files)}')
    reps = {}
    for f in files:
        z = np.load(f)
        cells = {}
        for key in z.files:
            m = KEY.match(key)
            if m:
                k, rule, arm, site, field = m.groups()
                cells.setdefault((k, rule, arm, site), {})[field] = z[key]
        reps[f'{f.parent.name}/{f.stem}'] = cells
    return reps


def reasonable(root):
    for stmt in ast.parse((root / ANALYZE).read_text()).body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'REASONABLE' for t in stmt.targets):
            return ast.literal_eval(stmt.value)
    raise ValueError(f'{ANALYZE}: REASONABLE not found')


def fmt(v, places):
    from audit_cg import text
    return text(v, places)


def story(add, note, *, root):
    reps = replay(root)
    names = list(reps)
    ks = sorted({c[0] for cells in reps.values() for c in cells}, key=int)
    frag = (root / FRAG).read_text()

    def fact(key, value, places=0, tier='R', *files):
        add(key, value, tier, *(files or (NPZ,)), places=places, raw_atol=1e-6)

    def per(k, arm, rule='W'):
        """rep -> array over PATCH of the per-image mean regret."""
        out = {}
        for r in names:
            vals = [reps[r].get((k, rule, arm, s), {}).get('regret') for s in PATCH]
            if any(v is None for v in vals):
                return None
            out[r] = np.array([float(np.nanmean(v)) for v in vals])
        return out

    fact('carry.rep.n', len(names))
    fact('carry.k.main', 32)
    fact('carry.k.coarse', 10)
    if ks != ['10', '32']:
        raise ValueError(f'{UNITS}: cluster counts {ks}')
    fact('carry.bar', reasonable(root), 1, 'S', ANALYZE)

    figure = {}
    for k in ks:
        arms = sorted({c[2] for cells in reps.values() for c in cells if c[0] == k and c[1] == 'W'})
        P = {a: p for a in arms if (p := per(k, a)) is not None}
        pooled = {a: np.mean([p[r] for r in names], axis=0) for a, p in P.items()}
        summ = {a: dict(mean=np.mean([p[r].mean() for r in names]), worst=np.mean([p[r].max() for r in names]),
                        late=np.mean([p[r][3:].mean() for r in names])) for a, p in P.items()}
        for name, arm in ARMS.items():
            if arm not in P:
                continue
            for f in ('mean', 'worst', 'late'):
                fact(f'carry.k{k}.{name}.{f}', summ[arm][f], 2)
            if arm != LAST:
                fact(f'carry.k{k}.{name}.worse', sum(P[arm][r].mean() > P[LAST][r].mean() and
                                                     P[arm][r].max() > P[LAST][r].max() for r in names))
        fact(f'carry.k{k}.best.l10', sum(all(P[LAST][r].mean() <= P[a][r].mean() and P[LAST][r].max() <= P[a][r].max()
                                             for a in CARRIED) for r in names))
        wl = [int(np.argmax(P[a][r])) for a in P if a != 'ctl_perm' for r in names]
        fact(f'carry.k{k}.worst10', sum(i == len(PATCH) - 1 for i in wl))
        fact(f'carry.k{k}.worst.n', len(wl))
        cells = [(x, y) for a in THROUGH for x, y in zip(pooled[a], pooled[LAST])]
        fact(f'carry.k{k}.td.below', sum(x < y for x, y in cells))
        fact(f'carry.k{k}.td.cells', len(cells))
        before, after = [], {}
        for m, arm in enumerate(CARRIED, 1):
            for l, v in zip(range(2, 11), pooled[arm]):
                if l < m:
                    before.append(v)
                elif l > m:
                    after.setdefault(l - m, []).append(v)
        fact(f'carry.k{k}.before.neg', sum(v < 0 for v in before))
        fact(f'carry.k{k}.before.n', len(before))
        fact(f'carry.k{k}.after.d1', np.mean(after[1]), 2)
        fact(f'carry.k{k}.after.d9', np.mean(after[9]), 2)
        # Known-answer control: layer 6's clusters with permuted ids score exactly as layer 6's clusters.
        ctl = max(abs(P['ctl_perm'][r] - P['b_b5'][r]).max() for r in names)
        diag = max(abs(P['b_b5'][r][4]) for r in names)
        add(f'@carry.k{k}.control', True if ctl < 1e-5 and diag < 1e-5 else f'diff {ctl:.2e}, diagonal {diag:.2e}',
            'R', NPZ, literal=('permuted ids give the same regret; own layer is 0', True))
        # Prose claims checked here: only layer 10's carried row has no cell above 0; dropping the output scores.
        nonpos = [a for a in CARRIED if pooled[a].max() <= 0]
        add(f'@carry.k{k}.only_l10', True if nonpos == [LAST] else f'rows with no cell above 0: {nonpos}', 'R', NPZ,
            literal=('only layer 10’s carried row has no cell above 0', True))
        worse_nl = all(summ[a + '_nl'][f] > summ[a][f] for a in ('a1_traj', 'c_pca', 'd_avgwalk') for f in ('mean', 'worst'))
        d2 = [summ['a2_pairs_nl'][f] - summ['a2_pairs'][f] for f in ('mean', 'worst')]
        pairs_ok = max(map(abs, d2)) < 0.05 if k == '32' else max(d2) < 0
        add(f'@carry.k{k}.nl', True if worse_nl and pairs_ok else f'whole/PCA/walk worse: {worse_nl}; pairs diff {d2}',
            'R', NPZ, literal=('without output: whole path, PCA path, averaged walk worse; pairs same (32) / better (10)', True))
        # Prose claims checked here (wording round 2).
        bar = reasonable(root)
        allw = {a: sum(P[a][r].mean() > P[LAST][r].mean() and P[a][r].max() > P[LAST][r].max() for r in names)
                for a in THROUGH}
        add(f'@carry.k{k}.td.worse.all', True if set(allw.values()) == {len(names)} else str(allw), 'R', NPZ,
            literal=('both through-depth methods, with and without output, worse than layer 10 on both in every replicate', True))
        passing = sorted(a for a in THROUGH if summ[a]['worst'] <= bar)
        want = ['a2_pairs', 'a2_pairs_nl'] if k == '32' else []
        add(f'@carry.k{k}.bar', True if passing == want else f'below the bar: {passing}', 'R', NPZ, ANALYZE,
            literal=('which through-depth variants have worst regret within the bar', True))
        if k == '32':
            walk = [l for l, x, y in zip(range(2, 11), pooled['d_avgwalk'], pooled[LAST]) if x < y]
            add('@carry.k32.walk.below', True if walk == [4, 5, 6] else str(walk), 'R', NPZ,
                literal=('averaged walk below layer 10 only at layers 4-6', True))
            lg, l10 = summ['e_logit'], summ[LAST]
            add('@carry.k32.logit.tradeoff', True if lg['mean'] > l10['mean'] and lg['worst'] < l10['worst'] else str(lg),
                'R', NPZ, literal=('output k-means: higher mean, lower worst than layer 10', True))
            rows = ('a1_traj', 'a2_pairs', 'c_pca', 'd_avgwalk')
            desc = (all(pooled[a][:7].max() < 0 and pooled[a][8] > 0 for a in rows) and pooled['e_logit'].max() < 0
                    and all(pooled[a].max() > 0 for a in CARRIED if a != LAST))
            add('@figure.carry.desc', True if desc else 'heatmap description does not hold', 'R', NPZ,
                literal=('heatmap text description', True))
        else:
            a1, a2 = summ['a1_traj'], summ['a2_pairs']
            add('@carry.k10.a1a2', True if a1['mean'] < a2['mean'] and a2['worst'] < a1['worst'] else f'{a1} {a2}',
                'R', NPZ, literal=('target 10: whole path better mean, pairs better worst', True))
        if k == '32':
            figure = {**{(a, s): v for a in (*CARRIED, 'a1_traj', 'a2_pairs', 'c_pca', 'd_avgwalk', 'e_logit')
                         for s, v in zip(PATCH, pooled[a])},
                      **{(a, f): summ[a][f] for a in summ for f in ('mean', 'worst')}}

    # The heatmap: every printed cell against the replay, with its row label.
    svg = re.search(r'<!-- gen:carry-map -->(.*?)<!-- /gen:carry-map -->', frag, re.S)[1]
    row, bad, seen = None, [], 0
    for attrs, body in re.findall(r'<text([^>]*)>(.*?)</text>', svg):
        body = html.unescape(body)
        cell = re.search(r'data-cell="([^"|]+)\|([^"]+)"', attrs)
        if cell is None:
            if body in LABELS:
                row = LABELS[body]
            continue
        arm, col = cell.groups()
        seen += 1
        want = fmt(figure[(arm, col)], 1 if col in PATCH else 2)
        if arm != row or body != want:
            bad.append(f'{arm}|{col}: printed {body!r} under {row}, replay {want!r}')
    want_n = (len(CARRIED) + 5) * (len(PATCH) + 2)
    add('@figure.carry', True if not bad and seen == want_n else f'{seen}/{want_n} cells; {bad[:4]}', 'R', NPZ, FRAG,
        literal=('heatmap cells and row labels', True))

    # The tables: each row's tokens belong to the arm its label names.
    bad = []
    for name in ('carry-table', 'carry-nl'):
        block = re.search(rf'<!-- gen:{name} -->.*?<tbody>(.*?)</tbody>.*?<!-- /gen:{name} -->', frag, re.S)[1]
        for label, cells in re.findall(r'<tr><th[^>]*>([^<]+)</th>(.*?)</tr>', block):
            arm = LABELS.get(html.unescape(label))
            used = set(re.findall(r'carry\.k\d+\.([a-z0-9]+)\.', cells))
            if arm is None or any(ARMS.get(u) != arm for u in used) or not used:
                bad.append(f'{name}: {label!r} uses {sorted(used)}')
    add('@table.carry', True if not bad else '; '.join(bad), 'R', FRAG, literal=('table rows match their labels', True))

    # Rule P (layers so far) against rule W: share of held-out labels that agree, at 32 clusters.
    agree = {}
    for arm in {c[2] for c in reps[names[0]] if c[0] == '32' and c[1] == 'P'}:
        if arm == 'ctl_perm':
            continue
        vals = [float(np.mean(reps[r][('32', 'W', arm, s)]['labE'] == reps[r][('32', 'P', arm, s)]['labE']))
                for r in names for s in PATCH if ('32', 'W', arm, s) in reps[r] and ('32', 'P', arm, s) in reps[r]]
        agree[arm] = float(np.mean(vals))
    fact('carry.agree.a1', agree['a1_traj'], 0)
    fact('carry.agree.a2', agree['a2_pairs'], 0)
    fact('carry.agree.stem', agree['b_stem'], 0)
    fact('carry.agree.lo', min(agree.values()), 0)
    fact('carry.agree.hi', max(agree.values()), 0)
    agree_s = {}
    for arm in {c[2] for c in reps[names[0]] if c[0] == '32' and c[1] == 'S'} - {'ctl_perm'}:
        agree_s[arm] = float(np.mean([float(np.mean(reps[r][('32', 'W', arm, s)]['labE'] == reps[r][('32', 'S', arm, s)]['labE']))
                                      for r in names for s in PATCH if ('32', 'S', arm, s) in reps[r]]))
    if set(agree_s) != set(agree):
        raise ValueError(f'rule S partitions {sorted(agree_s)} differ from rule P {sorted(agree)}')
    fact('carry.agree_s.lo', min(agree_s.values()), 0)
    fact('carry.agree_s.hi', max(agree_s.values()), 0)

    # Pairs: clusters with fitted members at each layer, 32 setting.
    per_layer = {(r, s): len(np.unique(lab[lab >= 0])) for r in names for s in PATCH
                 for lab in [reps[r][('32', 'W', 'a2_pairs', s)]['labF']]}
    fact('carry.a2.k.lo', min(per_layer.values()))
    fact('carry.a2.k.hi', max(per_layer.values()))
    fact('carry.a2.k.l10.lo', min(v for (r, s), v in per_layer.items() if s == 'b9'))
    fact('carry.a2.k.l10.hi', max(v for (r, s), v in per_layer.items() if s == 'b9'))
    note(f'carry: replayed {len(names)} units, {sum(len(c) for c in reps.values())} cells')
