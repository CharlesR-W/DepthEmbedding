"""Build the `mono` story payload, explorer assets and fact catalogue from the frozen monotonicity run (data/mono/)."""
from base64 import b64encode
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import gzip
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from opdata import require
from xlib import ROOT, SITE, Out

ID = 'mono'
DATA = Path('data/mono')
INDEX_PIN = 'd7580f434066eba2f258b86836cac8c43fb313990909481c13cb300e3841a8d5'
CASES = ('cifar', 'inval', 'c10up')
TITLE = {'cifar': 'ResNet-20 on CIFAR-10', 'inval': 'ResNet-50 on ImageNet', 'c10up': 'ResNet-50 on the CIFAR images'}
SHORT = {'cifar': 'ResNet-20 · CIFAR-10', 'inval': 'ResNet-50 · ImageNet', 'c10up': 'ResNet-50 · CIFAR images'}
KS = (5, 10, 20, 40)
KREF = '10'                                   # the shared k for the cross-case charts
SPRITE_TALK = Path('site/assets/talk/sets/sprite.png')     # the Talk tab's CIFAR sprite, byte-identical to data/mono/cifar
OUT_DIR = SITE / 'assets/x/mono'
ROBUST = ('cifar-seed1', 'cifar-500', 'inval-500', 'c10up-500')


def check_inputs():
    idx_path = ROOT / DATA / 'index.json'
    got = sha256(idx_path.read_bytes()).hexdigest()
    require(got == INDEX_PIN, f'{idx_path}: sha256 {got} does not match the pinned input')
    idx = json.loads(idx_path.read_text())
    for case in CASES:
        names = ['summary.json', 'partitions.json', 'arrays.npz', 'sprite.png', 'sprite.json',
                 'regroup.json', 'cka.npz', 'coupling.json', 'coupling.npz', 'ends_frames.npz']
        for name in names:
            want = idx['sha256'].get(f'{case}/{name}')
            require(want is not None, f'{case}/{name}: not listed in index.json')
            have = sha256((ROOT / DATA / case / name).read_bytes()).hexdigest()
            require(have == want, f'{case}/{name}: sha256 does not match index.json')
    for unit in ROBUST:
        want = idx['sha256'].get(f'{unit}/summary.json')
        have = sha256((ROOT / DATA / unit / 'summary.json').read_bytes()).hexdigest()
        require(want is not None and have == want, f'{unit}/summary.json: sha256 does not match index.json')
    for case in ('cifar', 'c10up'):
        require((ROOT / DATA / case / 'sprite.png').read_bytes() == (ROOT / SPRITE_TALK).read_bytes(),
                f'{case}: sprite differs from the Talk tab sprite')
    return idx


def fmt(value, digits, *, pct=False, sign=False):
    v = Decimal(float(value) * 100 if pct else float(value))
    rounded = v.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    text = format(rounded if rounded else abs(rounded), ',f')
    if sign and rounded > 0:
        text = '+' + text
    return text.replace('-', '−') + ('%' if pct else '')


def add(out, key, value, source, digits=3, *, sign=False, tier='S'):
    out.fact(key, float(value), tier=tier, source=source)
    out.facts[key]['text'] = fmt(value, digits, sign=sign)


def site_name(s):
    if s.startswith('b') and s[1:].isdigit():
        return 'resblock ' + s[1:]
    return {'pool': 'pooled', 'pixels': 'pixels', 'stem': 'stem', 'logits': 'logits', 'labels': 'labels'}[s]


def short_class(name):
    return name.split(',')[0].strip()


def b64(array):
    return b64encode(np.ascontiguousarray(array, dtype=np.uint8).tobytes()).decode('ascii')


def r(x, d=4):
    return round(float(x), d)


def restart(rs):
    return [r(rs['mean']), r(rs['interval_90'][0]), r(rs['interval_90'][1])]


# ---------------------------------------------------------------- depth curves (measure B)
def depth_payload(out, S):
    cases = []
    for case in CASES:
        p = S[case]['progress']
        sites = p['sites']
        t = p['targets']['logits']
        nr = t['native_rise']
        require(sites[0] == 'pixels' and sites[-1] == 'logits', f'{case}: progress sites')
        require(len(nr['all_steps']) == len(sites) - 2, f'{case}: native steps cover stem..logits')
        steps = [r(x, 5) for x in nr['all_steps']]
        ci = [[r(a, 5), r(b, 5)] for a, b in nr['all_step_bootstrap_95']]
        rises = [i for i, x in enumerate(nr['all_steps']) if x > 0]
        resolved = [i for i in rises if nr['all_step_bootstrap_95'][i][0] > 0]
        others = {tg: [r(x) for x in p['targets'][tg]['distance']] for tg in ('stem', 'pixels')}
        cases.append(dict(id=case, title=TITLE[case], sites=[site_name(x) for x in sites], lowest=sites.index(LOWEST[case]),
                          distance=[r(x) for x in t['distance']], steps=steps, ci=ci, rises=rises, resolved=resolved,
                          others=others, pixel_step=r(t['with_pixels_rise']['all_steps'][0], 5)))
        # facts
        src = f'{DATA}/{case}/summary.json'
        add(out, f'b.{case}.rises', len(rises), src, 0)
        add(out, f'b.{case}.resolved', len(resolved), src, 0)
        add(out, f'b.{case}.maxstep', nr['maximum_signed_step'], src, 4, sign=True)
        lo, hi = nr['selected_step_bootstrap_95']
        add(out, f'b.{case}.maxstep.lo', lo, src, 4, sign=True)
        add(out, f'b.{case}.maxstep.hi', hi, src, 4, sign=True)
        for j, i in enumerate(rises):
            add(out, f'b.{case}.rise{j + 1}', nr['all_steps'][i], src, 4, sign=True)
            add(out, f'b.{case}.rise{j + 1}.lo', nr['all_step_bootstrap_95'][i][0], src, 4, sign=True)
            add(out, f'b.{case}.rise{j + 1}.hi', nr['all_step_bootstrap_95'][i][1], src, 4, sign=True)
        add(out, f'b.{case}.d.stem', t['distance'][1], src)
        add(out, f'b.{case}.d.pool', t['distance'][-2], src)
    c = cases[0]
    big = int(np.argmin(c['steps']))
    add(out, 'b.cifar.drop.from', S['cifar']['progress']['targets']['logits']['distance'][big + 1], f'{DATA}/cifar/summary.json')
    add(out, 'b.cifar.drop.to', S['cifar']['progress']['targets']['logits']['distance'][big + 2], f'{DATA}/cifar/summary.json')
    require(c['sites'][big + 2] == 'resblock 9', 'CIFAR largest drop is expected at the last block')
    # The bridge's largest rise moves away from every target at once.
    cp = S['c10up']['progress']
    i = cases[2]['rises'][int(np.argmax([cases[2]['steps'][j] for j in cases[2]['rises']]))]
    for tg in ('stem', 'pixels'):
        d = cp['targets'][tg]['distance']
        add(out, f'b.c10up.big.{tg}', d[i + 2] - d[i + 1], f'{DATA}/c10up/summary.json', 4, sign=True)
    # The planted backtracking control (exact reversal).
    rev = []
    for case in CASES:
        er = S[case]['controls']['exact_reversal']
        require(er['passed'], f'{case}: reversal control did not pass')
        rev.append(dict(id=case, ordered=[r(x) for x in er['ordered_distance']],
                        backtracking=[r(x) for x in er['backtracking_distance']],
                        ordered_mix=er['ordered_mix'], backtracking_mix=er['backtracking_mix'],
                        planted=er['planted_edge_indices']))
    er = S['cifar']['controls']['exact_reversal']
    add(out, 'rev.cifar.rise1', er['backtracking_steps'][1], f'{DATA}/cifar/summary.json', 2, sign=True)
    add(out, 'rev.cifar.rise2', er['backtracking_steps'][3], f'{DATA}/cifar/summary.json', 2, sign=True)
    out.chart('reversal', dict(cases=rev))
    return dict(cases=cases, pairs=S['cifar']['progress']['sampled_pairs'], draws=S['cifar']['progress']['bootstrap_draws'])


# ---------------------------------------------------------------- ends versus whole path (measure A)
GROUPS = (('stem', 'stem-logits', 'full', 'full@ends'), ('pix', 'pix-logits', 'full+pix', 'full+pix@ends'))


def ends_payload(out, S):
    by_k = {}
    for k in KS:
        ks = str(k)
        rows = []
        for case in CASES:
            comp = S[case]['partitions']['32'][ks]['comparisons']
            for g, ends, full, crop in GROUPS:
                a = comp[ends][full]
                b = comp[crop][full]
                c = comp[ends][crop]
                rows.append(dict(case=case, group=g,
                                 ends_full=r(a['ari']), crop_full=r(b['ari']), ends_crop=r(c['ari']),
                                 shuffled=r(a['shuffled']['ari']['mean']),
                                 restart=dict(full=restart(a['restart_reference']), ends=restart(a['restart_candidate']),
                                              crop=restart(b['restart_candidate']))))
                if ks == KREF:
                    src = f'{DATA}/{case}/summary.json'
                    add(out, f'a.{case}.{g}.ends', a['ari'], src, 2)
                    add(out, f'a.{case}.{g}.crop', b['ari'], src, 2)
                    add(out, f'a.{case}.{g}.reembed', c['ari'], src, 2)
                    add(out, f'a.{case}.{g}.rs.full', a['restart_reference']['mean'], src, 2)
                    add(out, f'a.{case}.{g}.rs.ends', a['restart_candidate']['mean'], src, 2)
        by_k[ks] = rows
    return dict(ks=list(KS), default=KREF, by_k=by_k, titles=SHORT)


def planted_payload(out, S):
    rows = []
    for case in CASES:
        pp = S[case]['sensitivity']['planted_partition']['by_k'][KREF]
        i, p = pp['interpolated'], pp['planted']
        rows.append(dict(case=case, before=r(i['ends_vs_full']['ari']), after=r(p['ends_vs_full']['ari']),
                         moved=r(p['against_interpolated']['ari']),
                         seen=r(p['whole_chain_against_plant']['ari']),
                         alone=r(p['per_site_against_plant'][S[case]['sensitivity']['planted_partition']['planted_site_index']]['ari'])))
        src = f'{DATA}/{case}/summary.json'
        add(out, f'plant.{case}.before', rows[-1]['before'], src, 2)
        add(out, f'plant.{case}.after', rows[-1]['after'], src, 2)
    return dict(rows=rows, k=int(KREF))


def layers_payload(S):
    out = []
    for case in CASES:
        lp = S[case]['layer_partitions']['full'][KREF]
        out.append(dict(case=case, sites=[site_name(x) for x in lp['sites']],
                        first=[r(x) for x in lp['ari_to_first']], last=[r(x) for x in lp['ari_to_last']]))
    return out


def labels_facts(out, S):
    for case in CASES:
        cls = len(S[case]['classes'])
        for k in (10, 40):
            atc = S[case]['partitions']['32'][str(k)]['against_true_classes']
            for name in ('stem-labels', 'pix-labels', 'stem-logits'):
                add(out, f'cls.{case}.k{k}.' + name.replace('-', '_'), atc[name]['ari'], f'{DATA}/{case}/summary.json', 2)
        add(out, f'cls.{case}.n', cls, f'{DATA}/{case}/summary.json', 0)


def add_pct(out, key, value, source, digits=0, *, tier='S'):
    out.fact(key, float(value), tier=tier, source=source)
    out.facts[key]['text'] = fmt(value, digits, pct=True)


# ---------------------------------------------------------------- what the two ends predict (regroup.json)
LOWEST = {'cifar': 'b8', 'inval': 'b13', 'c10up': 'b13'}


def regroup_payload(out):
    cases, side = [], []
    for case in CASES:
        src = f'{DATA}/{case}/regroup.json'
        g = json.loads((ROOT / src).read_text())
        sites = [row['site'] for row in g['rows']]
        require(sites == g['sites'] and sites[0] == 'pixels' and sites[1] == 'stem' and sites[-1] == 'logits', f'{case}: regroup sites')
        low = g['lowest']['site']
        require(low == LOWEST[case], f'{case}: lowest R² expected at {LOWEST[case]}, found {low}')
        either = [r(row['either_side']) if 'either_side' in row else None for row in g['rows']]
        side += [row['either_side'] for row in g['rows'] if 'either_side' in row]
        cases.append(dict(id=case, title=TITLE[case], sites=[site_name(x) for x in sites], ends=[r(row['ends']) for row in g['rows']],
                          either=either, blend=r(g['blend_lowest']), lowest=sites.index(low)))
        add(out, f'g.{case}.low', g['lowest']['ends'], src, 2)
        add(out, f'g.{case}.blend', g['blend_lowest'], src, 2)
        rows = {row['site']: row for row in g['rows']}
        add_pct(out, f'g.{case}.nb', rows[low]['neither_end_neighbours'], src)
        add_pct(out, f'g.{case}.nb.side', rows[low]['neither_side_neighbours'], src)
        add_pct(out, f'g.{case}.nb.pix', rows['pixels']['neither_end_neighbours'], src)
        inner = [row for row in g['rows'] if row['site'] not in ('pixels', 'stem', 'logits')]
        extra = {row['site']: row['ends_pixels_labels'] - row['ends'] for row in inner}
        if case == 'c10up':
            add(out, 'g.c10up.extra.b4', extra.pop('b4'), src, 2, sign=True)
        add(out, f'g.{case}.extra', max(extra.values()), src, 2, sign=True)
    add(out, 'g.side.lo', min(side), 'data/mono/*/regroup.json', 2)
    add(out, 'g.side.hi', max(side), 'data/mono/*/regroup.json', 2)
    add(out, 'g.pairs', g['pairs'], f'{DATA}/c10up/regroup.json', 0)
    return dict(cases=cases)


# ---------------------------------------------------------------- layer x layer squares (cka.npz)
MEASURES = (('cka', 'linear CKA'), ('rsa', 'RSA similarity (rank correlation of pair distances)'),
            ('nn_overlap', 'shared nearest neighbours'), ('spectral_rsa', 'RSA similarity inside the joint map (at balance)'))


def squares_payload(out, S):
    cases = []
    for case in CASES:
        path = f'{DATA}/{case}/cka.npz'
        z = np.load(ROOT / path)
        sites = [str(x) for x in z['sites']]
        g = S[case]['geometry_comparison']
        require(sites == g['sites'] and sites[0] == 'pixels' and sites[-1] == 'labels' and sites[-2] == 'logits', f'{case}: square sites')
        mats = {}
        for m, _ in MEASURES:
            a = z[m]
            require(a.shape == (len(sites),) * 2 and np.allclose(a, a.T) and np.allclose(np.diag(a), 1), f'{case} {m}: square')
            mats[m] = [[r(x, 3) for x in row] for row in a]
        cases.append(dict(id=case, title=TITLE[case], sites=[site_name(x) for x in sites], m=mats))
        src = f'{DATA}/{case}/summary.json'
        ms = g['measures']
        add(out, f'sq.{case}.rho', g['matrix_spearman'][ms.index('cka')][ms.index('rsa')], src, 3)
        add(out, f'sq.{case}.rho.deb', g['matrix_spearman'][ms.index('cka')][ms.index('cka_debiased')], src, 3)
        steps = g['progress']['cka']['native_rise']['all_steps']
        add(out, f'sq.{case}.rises', sum(1 for x in steps if x > 0), src, 0)
        if case == 'inval':
            i = int(np.argmax(steps))
            require(sites[i + 1:i + 3] == ['b12', 'b13'], 'ImageNet largest CKA rise expected at b12 -> b13')
            add(out, 'sq.inval.big', steps[i], src, 3, sign=True)
    return dict(measures=[dict(id=m, name=n) for m, n in MEASURES], cases=cases)


# ---------------------------------------------------------------- trajectory in the joint map by coupling (coupling.json)
RATIO_NAMES = ('1/100', '1/30', '1/10', '1/3', '1', '3', '10', '30', '100')


def spectral_payload(out):
    cases = []
    for case in CASES:
        src = f'{DATA}/{case}/coupling.json'
        c = json.loads((ROOT / src).read_text())
        sites = c['sites']
        require(sites[0] == 'stem' and sites[-1] == 'logits', f'{case}: coupling sites')
        require(np.allclose(c['ratios'], [0.01, 1 / 30, 0.1, 1 / 3, 1, 3, 10, 30, 100]), f'{case}: coupling ratios')
        rows = []
        for row in c['rows']:
            rises = [sites.index(e['edge'][0]) for e in row['resolved_rises']]
            rows.append(dict(curve=[r(x) for x in row['relative_to_stem']], ci=[[r(a), r(b)] for a, b in row['curve_bootstrap_95']],
                             steps=[r(x) for x in row['signed_steps']], rises=rises,
                             eff=r(row['effective_sites_25_50_75'][1], 2), away=r(row['any_away'])))
        raw = c['raw']['rsa']
        require(abs(raw[0] - 1) < 1e-12 and abs(raw[-1]) < 1e-12, f'{case}: raw curve normalised to stem 1, logits 0')
        cases.append(dict(id=case, title=TITLE[case], sites=[site_name(x) for x in sites], rows=rows, raw=[r(x) for x in raw]))
        bal, L = c['rows'][4], len(sites)
        require(bal['ratio'] == 1.0, f'{case}: balance row')
        add(out, f'sp.{case}.eff', c['rows'][0]['effective_sites_25_50_75'][1], src, 1)
        add(out, f'sp.{case}.sites', L, src, 0)
        add_pct(out, f'sp.{case}.away', bal['any_away'], src)
        if case != 'c10up':
            add(out, f'sp.{case}.tenth.rises', len(c['rows'][2]['resolved_rises']), src, 0)
        if case == 'cifar':
            i = sites.index('b8')
            require(sites[i + 1] == 'b9', 'cifar b8 -> b9')
            add(out, 'sp.cifar.drop.bal', -bal['signed_steps'][i], src, 3)
            add(out, 'sp.cifar.drop.third', -c['rows'][3]['signed_steps'][i], src, 3)
            add(out, 'sp.cifar.drop.raw', raw[i] - raw[i + 1], src, 3)
        if case == 'c10up':
            a, b = sites.index('b5'), sites.index('b13')
            add(out, 'sp.c10up.stall.bal', bal['relative_to_stem'][a] - bal['relative_to_stem'][b], src, 3)
            add(out, 'sp.c10up.stall.tenth', c['rows'][2]['relative_to_stem'][a] - c['rows'][2]['relative_to_stem'][b], src, 3)
            add(out, 'sp.c10up.stall.raw', raw[a] - raw[b], src, 3)
            back = [e['edge'] for e in c['rows'][2]['resolved_rises']]
            require(['b5', 'b6'] in back and ['b8', 'b9'] in back, 'c10up: b5->b6 and b8->b9 resolve at 1/10')
            add(out, 'sp.c10up.tenth.rises', len(back), src, 0)
    return dict(ratios=list(RATIO_NAMES), balance=4, cases=cases)


# ---------------------------------------------------------------- explorer assets (one JSON per case + gz arrays)
# Each two-ends map is shown beside the every-layer map whose first and last sites are its two ends.
ENDS = (('stem-logits', 'full'), ('pix-logits', 'full+pix'), ('stem-labels', 'full/labels'), ('pix-labels', 'full+pix/labels'))
COUPLINGS = (0, 2, 3, 4, 6)                    # rows of coupling.json/npz shown: 1/100, 1/10, 1/3, 1 (balance), 10
DISPLAY_CLIP = 4.0                             # display convention: frame x sqrt(L n), first two modes, clipped at +-4


def procrustes(a, b):
    """Orthogonal Q minimising ||a Q - b|| (rows are points)."""
    u, _, vt = np.linalg.svd(a.T @ b)
    return u @ vt


def to_u8(xy):
    v = np.clip(xy / DISPLAY_CLIP, -1, 1)
    return np.rint((v + 1) * 127.5).astype(np.uint8)


def write_gz(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode='wb', mtime=0, compresslevel=9) as g:
        g.write(np.ascontiguousarray(array, np.uint8).tobytes())
    path.write_bytes(buf.getvalue())


def explorer_case(case, S, P, Z):
    n = S['n']
    classes = [short_class(c) for c in P['classes']]
    truth = np.asarray(P['labels'], np.uint8)
    require(truth.shape == (n,) and (truth == Z['true_labels']).all(), f'{case}: true labels disagree')
    E = np.load(ROOT / DATA / case / 'ends_frames.npz')
    require((E['probe_ids'] == Z['probe_ids']).all(), f'{case}: probe ids differ')
    CP = np.load(ROOT / DATA / case / 'coupling.npz')
    CJ = json.loads((ROOT / DATA / case / 'coupling.json').read_text())
    rel = lambda name: f'assets/x/mono/{case}/{name}.bin.gz'
    pairs = {}
    for name, ref in ENDS:
        F = Z[f'frames/{ref}'].astype(np.float64)
        L = F.shape[0]
        sites = S['chains'][ref]['sites']
        ends_sites = [str(x) for x in E[f'sites/{name}']]
        require(len(sites) == L and ends_sites == [sites[0], sites[-1]], f'{case} {name}: ends are not the first and last sites of {ref}')
        Fs = F * np.sqrt(L * n)
        left = {}
        if ref == 'full':
            require(CJ['sites'] == sites, f'{case}: coupling sweep sites differ from the full chain')
            for j, row in enumerate(COUPLINGS):
                require(abs(CJ['rows'][row]['ratio'] - (0.01, 1 / 30, 0.1, 1 / 3, 1, 3, 10, 30, 100)[row]) < 1e-9, f'{case}: coupling row {row}')
                G = CP[f'frames/{row}'].astype(np.float64) * np.sqrt(L * n)
                Q = procrustes(G.reshape(-1, 32), Fs.reshape(-1, 32))     # onto the balance frames, every site
                write_gz(OUT_DIR / case / f'left-{j}.bin.gz', to_u8((G.reshape(-1, 32) @ Q)[:, :2]))
                left[str(j)] = rel(f'left-{j}')
        else:
            stem = {'full+pix': 'pix', 'full/labels': 'lab', 'full+pix/labels': 'pixlab'}[ref]
            write_gz(OUT_DIR / case / f'left-{stem}.bin.gz', to_u8(Fs.reshape(-1, 32)[:, :2]))
            left[str(COUPLINGS.index(4))] = rel(f'left-{stem}')
        A = E[f'frames/{name}'].astype(np.float64) * np.sqrt(2 * n)
        B = Fs[[0, -1]]
        Q = procrustes(A.reshape(-1, 32), B.reshape(-1, 32))
        R = (A.reshape(-1, 32) @ Q)[:, :2].reshape(2, n, 2)
        write_gz(OUT_DIR / case / f'right-{name}.bin.gz', to_u8(R.reshape(-1, 2)))
        fit = [[r(np.corrcoef(R[e, :, d], B[e, :, d])[0, 1], 2) for d in (0, 1)] for e in (0, 1)]
        pairs[name] = dict(ref=ref, sites=[site_name(x) for x in sites], L=L, left=left, right=rel(f'right-{name}'), fit=fit)
    groups = {}
    for k in KS:
        ks = str(k)
        comp = S['partitions']['32'][ks]['comparisons']
        row = {}
        for name, ref in ENDS:
            if name not in P['by_k'][ks]:
                continue
            m_ref = P['by_k'][ks][ref]['matched_to'][ref]
            m = P['by_k'][ks][name]['matched_to'][ref]
            require(P['by_k'][ks][name]['reference'] == ref, f'{case} {name} k{ks}: reference')
            lab = np.asarray(m['labels'], np.uint8)
            require((lab == Z[f'matched/{ks}/{name}/against/{ref}']).all(), f'{case} {name} k{ks}: matched labels')
            c = comp[name][ref]
            row[name] = dict(ends=b64(lab), every=b64(np.asarray(m_ref['labels'], np.uint8)), ari=r(c['ari']),
                             restart=restart(c['restart_reference']))
        groups[ks] = row
    if case == 'inval':
        im = Image.open(ROOT / DATA / case / 'sprite.png').convert('RGB')
        im.save(OUT_DIR / case / 'sprite.webp', 'WEBP', quality=82, method=6)
        sprite = f'assets/x/mono/{case}/sprite.webp'
    else:
        sprite = 'assets/talk/sets/sprite.png'
    sj = json.loads((ROOT / DATA / case / 'sprite.json').read_text())
    require(sj['n'] == n and (np.asarray(sj['labels']) == truth).all(), f'{case}: sprite order differs from the probe order')
    doc = dict(case=case, title=TITLE[case], n=n, classes=classes, truth=b64(truth), default_k=S['k_default'],
               sprite=dict(url=sprite, tile=sj['tile'], cols=sj['cols'], rows=sj['rows']), pairs=pairs, groups=groups)
    (OUT_DIR / f'{case}.json').write_text(json.dumps(doc, separators=(',', ':')))
    return dict(id=case, title=TITLE[case], file=f'assets/x/mono/{case}.json', default_k=S['k_default'])


def robust_facts(out):
    for unit in ROBUST:
        t = json.loads((ROOT / DATA / unit / 'summary.json').read_text())
        nr = t['progress']['targets']['logits']['native_rise']
        key, src = unit.replace('-', '_'), f'{DATA}/{unit}/summary.json'
        add(out, f'r.{key}.maxstep', nr['maximum_signed_step'], src, 4, sign=True)
        lo, hi = nr['selected_step_bootstrap_95']
        add(out, f'r.{key}.maxstep.lo', lo, src, 4, sign=True)
        add(out, f'r.{key}.maxstep.hi', hi, src, 4, sign=True)
        add(out, f'r.{key}.resolved', sum(1 for a, _ in nr['all_step_bootstrap_95'] if a > 0), src, 0)
        add(out, f'r.{key}.ends', t['partitions']['32'][KREF]['comparisons']['stem-logits']['full']['ari'], src, 2)


def build_card(out):
    def token(k):
        require(k in out.facts, f'card references unknown fact {k}')
        return '{{fact:x.' + ID + '.' + k + '}}'
    card = dict(title='Is the network’s computation monotonic?',
                answer='Not as a blend of the two ends: late in each network the stem and the logits together '
                       'predict only about a quarter of how a layer orders its image pairs. But layers seldom move '
                       'back away from the logits.',
                numbers=[f'Stem and logits predict, at the lowest layer (R²): {token("g.cifar.low")} / '
                         f'{token("g.inval.low")} / {token("g.c10up.low")}',
                         f'A blend of the two ends would score at least {token("g.inval.blend")}',
                         f'ResNet-20 · CIFAR-10: every step toward the logits (largest change {token("b.cifar.maxstep")})',
                         f'ResNet-50 · CIFAR images: {token("b.c10up.resolved")} resolved steps away'])
    thumb = SITE / f'assets/fig/x_{ID}_thumb.webp'
    if thumb.is_file():
        card['thumb'] = thumb.relative_to(SITE).as_posix()
    return card


def main():
    check_inputs()
    S = {c: json.loads((ROOT / DATA / c / 'summary.json').read_text()) for c in CASES}
    out = Out(ID)
    explorer = []
    for case in CASES:
        P = json.loads((ROOT / DATA / case / 'partitions.json').read_text())
        Z = np.load(ROOT / DATA / case / 'arrays.npz')
        explorer.append(explorer_case(case, S[case], P, Z))
    out.chart('regroup', regroup_payload(out))
    out.chart('depth', depth_payload(out, S))
    out.chart('squares', squares_payload(out, S))
    out.chart('spectral', spectral_payload(out))
    out.chart('ends', ends_payload(out, S))
    out.chart('planted', planted_payload(out, S))
    out.chart('layers', dict(cases=layers_payload(S)))
    out.chart('explore', dict(cases=explorer, ends=[e for e, _ in ENDS], ks=list(KS),
                              couplings=[RATIO_NAMES[i] for i in COUPLINGS], balance=COUPLINGS.index(4)))
    labels_facts(out, S)
    robust_facts(out)
    add(out, 'n', S['cifar']['n'], f'{DATA}/cifar/summary.json', 0)
    add(out, 'pairs', S['cifar']['progress']['sampled_pairs'], f'{DATA}/cifar/summary.json', 0)
    add(out, 'draws', S['cifar']['progress']['bootstrap_draws'], f'{DATA}/cifar/summary.json', 0)
    out.chart('card', build_card(out))
    out.write()


if __name__ == '__main__':
    main()
