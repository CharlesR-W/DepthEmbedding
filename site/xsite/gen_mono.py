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
INDEX_PIN = '540ad5358373253a1aee50884db6cd527e4266c1bfcf88b16e912541534ac1af'
CASES = ('cifar', 'inval', 'c10up')
TITLE = {'cifar': 'ResNet-20 on CIFAR-10', 'inval': 'ResNet-50 on ImageNet', 'c10up': 'ResNet-50 on the CIFAR images'}
SHORT = {'cifar': 'ResNet-20 · CIFAR-10', 'inval': 'ResNet-50 · ImageNet', 'c10up': 'ResNet-50 · CIFAR images'}
KS = (5, 10, 20, 40)
KREF = '10'                                   # the shared k for the cross-case charts
FULL_CHAINS = ('full', 'full+pix', 'full/labels', 'full+pix/labels')   # chain-<i> files, in this order
# The explorer's "clusters from" rows (the owner's four comparisons plus the whole paths and the classes).
ROWS = ('full', 'full+pix', 'stem-logits', 'pix-logits', 'stem-labels', 'pix-labels', 'classes')
SPRITE_TALK = Path('site/assets/talk/sets/sprite.png')     # the Talk tab's CIFAR sprite, byte-identical to data/mono/cifar
OUT_DIR = SITE / 'assets/x/mono'
TYPICAL = 8
ROBUST = ('cifar-seed1', 'cifar-500', 'inval-500', 'c10up-500')


def check_inputs():
    idx_path = ROOT / DATA / 'index.json'
    got = sha256(idx_path.read_bytes()).hexdigest()
    require(got == INDEX_PIN, f'{idx_path}: sha256 {got} does not match the pinned input')
    idx = json.loads(idx_path.read_text())
    for case in CASES:
        names = ['summary.json', 'partitions.json', 'arrays.npz', 'sprite.png', 'sprite.json'] + \
                [f'chain-{i}-coords.bin.gz' for i in range(4)] + \
                [f'chain-{i}-k{k}-weights.bin.gz' for i in range(4) for k in KS]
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
        cases.append(dict(id=case, title=TITLE[case], sites=[site_name(x) for x in sites],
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


# ---------------------------------------------------------------- explorer assets (one JSON per case + gz arrays)
def talk_labels(case, chain_i, k, L, n):
    raw = gzip.open(ROOT / DATA / case / f'chain-{chain_i}-k{k}-weights.bin.gz').read()
    w = np.frombuffer(raw, np.uint8).reshape(k, L, n)
    require(set(np.unique(w)) <= {0, 255} and (w.max(0) == 255).all(), f'{case} chain-{chain_i} k{k}: weights not hard')
    lab = w.argmax(0)                                   # [L, n]
    # order the clusters by their mean depth, as the talk does (earliest first)
    centre = np.array([np.mean(np.nonzero(lab == j)[0]) if (lab == j).any() else 1e9 for j in range(k)])
    rank = np.empty(k, int)
    rank[np.argsort(centre, kind='stable')] = np.arange(k)
    return rank[lab].astype(np.uint8)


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
    chains = {}
    for i, name in enumerate(FULL_CHAINS):
        sites = S['chains'][name]['sites']
        L = len(sites)
        src = ROOT / DATA / case / f'chain-{i}-coords.bin.gz'
        coords = np.frombuffer(gzip.open(src).read(), np.uint8)
        require(coords.size == L * n * 3, f'{case} chain-{i}: coords shape')
        dst = OUT_DIR / case / f'coords-{i}.bin.gz'
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())
        talk = {}
        for k in KS:
            lab = talk_labels(case, i, k, L, n)
            write_gz(OUT_DIR / case / f'talk-{i}-k{k}.bin.gz', lab)
            talk[str(k)] = f'assets/x/mono/{case}/talk-{i}-k{k}.bin.gz'
        chains[name] = dict(sites=[site_name(x) for x in sites], L=L,
                            coords=f'assets/x/mono/{case}/coords-{i}.bin.gz', talk=talk)
    parts = {}
    for k in KS:
        ks = str(k)
        comp = S['partitions']['32'][ks]['comparisons']
        atc = S['partitions']['32'][ks]['against_true_classes']
        row = {}
        for name in ROWS:
            if name not in P['by_k'][ks]:
                continue
            ref = P['by_k'][ks][name]['reference']
            m = P['by_k'][ks][name]['matched_to'][ref]
            lab = np.asarray(m['labels'], np.uint8)
            require((lab == Z[f'matched/{ks}/{name}/against/{ref}']).all(), f'{case} {name} k{ks}: matched labels')
            cmp = comp[name][ref] if name != ref else None
            typ = m.get('typical_images')
            row[name] = dict(ref=ref, labels=b64(lab),
                             ari=r(cmp['ari']) if cmp else 1.0,
                             restart=restart(cmp['restart_candidate']) if cmp else restart(comp['stem-logits' if ref == 'full' else 'pix-logits'][ref]['restart_reference']) if ref in ('full', 'full+pix') else None,
                             classes=r(atc[name]['ari']), matched=r(m['matched_share']),
                             typical={c: v[:TYPICAL] for c, v in typ.items()} if typ else None,
                             counts=m['class_counts'])
        parts[ks] = row
    if case == 'inval':
        im = Image.open(ROOT / DATA / case / 'sprite.png').convert('RGB')
        im.save(OUT_DIR / case / 'sprite.webp', 'WEBP', quality=82, method=6)
        sprite = f'assets/x/mono/{case}/sprite.webp'
    else:
        sprite = 'assets/talk/sets/sprite.png'
    sj = json.loads((ROOT / DATA / case / 'sprite.json').read_text())
    require(sj['n'] == n and (np.asarray(sj['labels']) == truth).all(), f'{case}: sprite order differs from the probe order')
    doc = dict(case=case, title=TITLE[case], n=n, classes=classes, truth=b64(truth), default_k=S['k_default'],
               sprite=dict(url=sprite, tile=sj['tile'], cols=sj['cols'], rows=sj['rows']),
               chains=chains, parts=parts)
    (OUT_DIR / f'{case}.json').write_text(json.dumps(doc, separators=(',', ':')))
    return dict(id=case, title=TITLE[case], file=f'assets/x/mono/{case}.json', classes=len(classes), default_k=S['k_default'],
                ks=[k for k in KS], examples=[int(x) for x in np.flatnonzero(np.r_[True, truth[1:] != truth[:-1]])[:6]],
                sprite=doc['sprite'])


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
                answer='ResNet-20 on CIFAR-10 never measurably moves away from its logits’ geometry; ResNet-50 on '
                       'ImageNet takes no resolved step away, but on the CIFAR images it takes three.',
                numbers=[f'ResNet-20 · CIFAR-10: every step toward the logits (largest change {token("b.cifar.maxstep")})',
                         f'ResNet-50 · ImageNet: {token("b.inval.rises")} small steps away, none resolved',
                         f'ResNet-50 · CIFAR images: {token("b.c10up.resolved")} resolved steps away',
                         f'Two ends vs every layer (k = 10): {token("a.cifar.stem.ends")} / {token("a.inval.stem.ends")} / '
                         f'{token("a.c10up.stem.ends")}'])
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
    out.chart('depth', depth_payload(out, S))
    out.chart('ends', ends_payload(out, S))
    out.chart('planted', planted_payload(out, S))
    out.chart('layers', dict(cases=layers_payload(S)))
    out.chart('explore', dict(cases=explorer, rows=list(ROWS)))
    labels_facts(out, S)
    robust_facts(out)
    add(out, 'n', S['cifar']['n'], f'{DATA}/cifar/summary.json', 0)
    add(out, 'pairs', S['cifar']['progress']['sampled_pairs'], f'{DATA}/cifar/summary.json', 0)
    add(out, 'draws', S['cifar']['progress']['bootstrap_draws'], f'{DATA}/cifar/summary.json', 0)
    out.chart('card', build_card(out))
    out.write()


if __name__ == '__main__':
    main()
