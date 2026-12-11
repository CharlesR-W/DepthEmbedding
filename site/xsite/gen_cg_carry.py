"""The "One partition at every layer" section of the centroid-patching story page (cg/SPEC_carry.md).

Reads only cg/results/carry.json (written by cg/analyze_carry.py from the 4 Modal units). Adds facts to the page's Out,
and fills three generated blocks in the fragment: the regret heatmap (inline SVG), the summary table and the table of
the variants without the output scores. Called from gen_cg.py.
"""
import hashlib
import html
import json
import re

from opdata import require

CARRY = 'cg/results/carry.json'
# Pin the input; update the hash deliberately when cg/analyze_carry.py is rerun.
CARRY_SHA256 = 'ee5071ef8e8b81c1194ff7fb6d46df8b845bdcdbb91c124f0ad4620701e7fec2'
PATCH = tuple(f'b{i}' for i in range(1, 10))           # patched sites; page layers 2..10
CARRIED = ('b_stem', *(f'b_b{i}' for i in range(1, 10)))  # carried layer m = 1..10
LATE_FROM = 5                                          # carry.json 'late' = page layers 5-10
REASONABLE = 0.5                                       # cg/analyze_carry.py:REASONABLE
LAST = 'b_b9'                                          # layer 10's clusters, carried

# (id, fact name, table label, heatmap label)
SINGLE = (
    ('a1_traj', 'a1', 'through-depth, whole path', 'whole path'),
    ('a2_pairs', 'a2', 'through-depth, (image, layer) pairs', 'image–layer pairs'),
    ('c_pca', 'pca', 'k-means on the path’s principal components', 'PCA path'),
    ('d_avgwalk', 'walk', 'k-means on the averaged walk', 'averaged walk'),
    ('e_logit', 'logit', 'k-means on the output scores', 'output k-means'),
)
TABLE = (
    (LAST, 'l10', 'layer 10’s clusters, carried'),
    ('b_b8', 'l9', 'layer 9’s clusters, carried'),
    *((a, n, lab) for a, n, lab, _ in SINGLE),
    ('e_class', 'class', 'class labels'),
)
NO_OUTPUT = (
    ('a1_traj', 'a1', 'through-depth, whole path'),
    ('a2_pairs', 'a2', 'through-depth, (image, layer) pairs'),
    ('c_pca', 'pca', 'k-means on the path’s principal components'),
    ('d_avgwalk', 'walk', 'k-means on the averaged walk'),
)
KS = ('32', '10')
THROUGH = ('a1_traj', 'a1_traj_nl', 'a2_pairs', 'a2_pairs_nl')   # the through-depth partitions


def load(root):
    raw = (root / CARRY).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(digest == CARRY_SHA256, f'{CARRY}: sha256 {digest} differs from the pinned {CARRY_SHA256}')
    doc = json.loads(raw)
    require([str(k) for k in doc['ks']] == sorted(KS, key=int), f'{CARRY}: unexpected ks {doc["ks"]}')
    for k in KS:
        hm = doc['by_k'][k]['heatmap']
        require(tuple(hm['rows']) == CARRIED and tuple(hm['cols']) == PATCH, f'{CARRY}: unexpected heatmap axes')
    return doc


def page_layer(site):
    return 1 if site == 'stem' else int(site[1:]) + 1


def worse_on_both(W, arm, reps):
    """Replicates in which the arm is worse than layer 10's carried clusters on both the mean and the worst layer."""
    return sum(W[arm]['per_rep'][r]['all']['mean'] > W[LAST]['per_rep'][r]['all']['mean'] and
               W[arm]['per_rep'][r]['all']['worst'] > W[LAST]['per_rep'][r]['all']['worst'] for r in reps)


def facts(out, root, fmt):
    doc = load(root)
    reps = doc['replicates']
    src = f'{CARRY}:by_k'

    def fact(name, value, digits, source, *, tier='P', pct=False):
        out.fact(name, value, tier=tier, source=source)
        if digits is not None:
            out.facts[name]['text'] = fmt(value, digits, pct=pct)

    fact('carry.rep.n', len(reps), None, f'{CARRY}:replicates')
    fact('carry.k.main', 32, None, f'{CARRY}:ks')
    fact('carry.k.coarse', 10, None, f'{CARRY}:ks')
    fact('carry.bar', REASONABLE, 1, 'cg/analyze_carry.py:REASONABLE (cg/SPEC_carry.md, Verdict)', tier='S')
    for k in KS:
        K = doc['by_k'][k]
        W = K['rules']['W']
        best = sum(all(W[LAST]['per_rep'][r]['all'][f] <= W[a]['per_rep'][r]['all'][f] for a in CARRIED for f in ('mean', 'worst'))
                   for r in reps)
        fact(f'carry.k{k}.best.l10', best, None,
             f'{src}[{k}].rules.W[b_*].per_rep[*].all.{{mean,worst}}; replicates where {LAST} is lowest on both')
        for arm, name, _ in (*TABLE, *((a + '_nl', n + 'nl', lab) for a, n, lab in NO_OUTPUT)):
            if arm not in W:
                continue
            where = f'{src}[{k}].rules.W[{arm}]'
            fact(f'carry.k{k}.{name}.mean', W[arm]['all']['mean'], 2, f'{where}.all.mean')
            fact(f'carry.k{k}.{name}.worst', W[arm]['all']['worst'], 2, f'{where}.all.worst')
            fact(f'carry.k{k}.{name}.late', W[arm]['late']['mean'], 2, f'{where}.late.mean (layers 5-10)')
            if arm != LAST:
                fact(f'carry.k{k}.{name}.worse', worse_on_both(W, arm, reps), None,
                     f'{where}.per_rep[*].all.{{mean,worst}} > {LAST}; replicates worse on both')
        # Every partition's worst layer (ctl_perm is a copy of layer 6's row).
        arms = [a for a in W if a != 'ctl_perm']
        wl = [x for a in arms for x in W[a]['worst_layers']]
        fact(f'carry.k{k}.worst10', sum(x == 10 for x in wl), None, f'{src}[{k}].rules.W[*].worst_layers == 10')
        fact(f'carry.k{k}.worst.n', len(wl), None, f'{src}[{k}].rules.W[*].worst_layers; partition-replicates')
        # Through-depth partitions against layer 10's carried row, layer by layer (pooled means).
        last_row = K['heatmap']['regret'][CARRIED.index(LAST)]
        cells = [(x, y) for a in THROUGH for x, y in zip(K['single_rows'][a]['regret'], last_row)]
        fact(f'carry.k{k}.td.below', sum(x < y for x, y in cells), None,
             f'{src}[{k}].single_rows[{",".join(THROUGH)}].regret < heatmap.regret[{LAST}]; cells')
        fact(f'carry.k{k}.td.cells', len(cells), None, f'{src}[{k}].single_rows[{",".join(THROUGH)}].regret; cells')
        # Carried clusters used before and after their own layer.
        H = K['heatmap']['regret']
        before, after = [], {}
        for i, row in enumerate(CARRIED):
            m = page_layer(row[2:])
            for j, col in enumerate(PATCH):
                l = page_layer(col)
                if l < m:
                    before.append(H[i][j])
                elif l > m:
                    after.setdefault(l - m, []).append(H[i][j])
        fact(f'carry.k{k}.before.neg', sum(v < 0 for v in before), None,
             f'{src}[{k}].heatmap.regret; cells with patched layer < carried layer, below 0')
        fact(f'carry.k{k}.before.n', len(before), None, f'{src}[{k}].heatmap.regret; cells with patched < carried layer')
        for d in (1, max(after)):
            fact(f'carry.k{k}.after.d{d}', sum(after[d]) / len(after[d]), 2,
                 f'{src}[{k}].heatmap.regret; mean over cells with patched layer = carried layer + {d}')
    # Pairs: clusters kept per layer at the 32 setting.
    info = doc['by_k']['32']['pairs_info']
    per = [int(v) for r in reps for v in info[r]['']['k_per_site'].values()]
    last = [int(info[r]['']['k_per_site']['9']) for r in reps]
    fact('carry.a2.k.lo', min(per), None, f'{src}[32].pairs_info[*][""].k_per_site; min over layers 2-10 and replicates')
    fact('carry.a2.k.hi', max(per), None, f'{src}[32].pairs_info[*][""].k_per_site; max')
    fact('carry.a2.k.l10.lo', min(last), None, f'{src}[32].pairs_info[*][""].k_per_site["9"]; layer 10, min')
    fact('carry.a2.k.l10.hi', max(last), None, f'{src}[32].pairs_info[*][""].k_per_site["9"]; layer 10, max')
    # Labels read off the layers so far (rule P), agreement with the whole-path rule W, at 32.
    agree = doc['by_k']['32']['rule_agreement']['P']
    fact('carry.agree.a1', agree['a1_traj']['label_agreement'], 0, f'{src}[32].rule_agreement.P.a1_traj.label_agreement', pct=True)
    fact('carry.agree.a2', agree['a2_pairs']['label_agreement'], 0, f'{src}[32].rule_agreement.P.a2_pairs.label_agreement', pct=True)
    fact('carry.agree.stem', agree['b_stem']['label_agreement'], 0, f'{src}[32].rule_agreement.P.b_stem.label_agreement', pct=True)
    vals = [v['label_agreement'] for a, v in agree.items() if a != 'ctl_perm']
    fact('carry.agree.lo', min(vals), 0, f'{src}[32].rule_agreement.P[all but ctl_perm]; min', pct=True)
    fact('carry.agree.hi', max(vals), 0, f'{src}[32].rule_agreement.P[all but ctl_perm]; max', pct=True)
    # The layer-only rule S, same comparison.
    vals = [v['label_agreement'] for a, v in doc['by_k']['32']['rule_agreement']['S'].items() if a != 'ctl_perm']
    fact('carry.agree_s.lo', min(vals), 0, f'{src}[32].rule_agreement.S[all but ctl_perm]; min', pct=True)
    fact('carry.agree_s.hi', max(vals), 0, f'{src}[32].rule_agreement.S[all but ctl_perm]; max', pct=True)
    ctl = doc['by_k']['32']['control']
    require(ctl['max_abs_diff_vs_b5'] < 1e-5 and abs(ctl['regret_at_b5']) < 1e-5, f'{CARRY}: control failed {ctl}')
    return doc


# ---------- figure and tables

def shade(v, clip=2.0):
    """Diverging fill centred at 0: blue below (better than the layer's own clusters), orange above."""
    a = min(1.0, abs(v) / clip) ** 0.75
    pct = round(70 * a)
    hue = 'var(--x-set-c100)' if v < 0 else 'var(--x-set-svhn)'
    return f'color-mix(in srgb, {hue} {pct}%, transparent)'


def heatmap_svg(doc, fmt, k='32'):
    K = doc['by_k'][k]
    W = K['rules']['W']
    H = K['heatmap']['regret']
    LW, CW, CH, GAP, SW = 100, 29, 19, 8, 38
    cx0 = LW
    mx = cx0 + 9 * CW + GAP
    width = mx + 2 * SW
    parts = []
    t = lambda x, y, s, cls='xch-tick', anchor='middle', extra='': parts.append(
        f'<text x="{x:g}" y="{y:g}" class="{cls}" text-anchor="{anchor}"{extra}>{html.escape(s)}</text>')
    t(cx0 + 9 * CW / 2, 11, 'layer moved', 'xch-axis')
    for j, col in enumerate(PATCH):
        t(cx0 + (j + .5) * CW, 27, str(page_layer(col)))
    t(mx + SW / 2, 11, 'over layers', 'xch-axis')
    t(mx + SW / 2, 27, 'mean')
    t(mx + 1.5 * SW, 27, 'worst')

    def row(y, key, label, values, summ, bold=False):
        t(LW - 6, y + CH / 2 + 4, label, 'xch-end', 'end', ' style="fill:var(--fg);font-weight:600"' if bold else ' style="fill:var(--fg)"')
        for j, v in enumerate(values):
            x = cx0 + j * CW
            own = key == f'b_{PATCH[j]}'
            stroke = ';stroke:var(--fg);stroke-width:1.4' if own else ''
            parts.append(f'<rect x="{x + .5:g}" y="{y + .5:g}" width="{CW - 1}" height="{CH - 1}" rx="1.5" '
                         f'style="fill:{shade(v)}{stroke}"/>')
            t(x + CW / 2, y + CH / 2 + 3.5, fmt(v, 1), 'xch-tick', 'middle',
              f' data-cell="{key}|{PATCH[j]}" style="fill:var(--fg);font-size:10.5px"')
        for i, (name, v) in enumerate(summ):
            x = mx + i * SW
            parts.append(f'<rect x="{x + .5:g}" y="{y + .5:g}" width="{SW - 1}" height="{CH - 1}" rx="1.5" '
                         f'style="fill:{shade(v)}"/>')
            t(x + SW / 2, y + CH / 2 + 3.5, fmt(v, 2), 'xch-tick', 'middle',
              f' data-cell="{key}|{name}" style="fill:var(--fg);font-size:10.5px;font-weight:600"')

    y = 36
    t(0, y + 8, 'One layer’s clusters, carried to every layer', 'xch-end', 'start', ' style="fill:var(--ink-2);font-weight:600"')
    y += 14
    for i, key in enumerate(CARRIED):
        row(y, key, f'layer {page_layer(key[2:])}', H[i],
            [('mean', W[key]['all']['mean']), ('worst', W[key]['all']['worst'])], bold=key == LAST)
        y += CH
    y += 10
    t(0, y + 8, 'Other groupings', 'xch-end', 'start', ' style="fill:var(--ink-2);font-weight:600"')
    y += 14
    for arm, _, _, label in SINGLE:
        row(y, arm, label, K['single_rows'][arm]['regret'],
            [('mean', W[arm]['all']['mean']), ('worst', W[arm]['all']['worst'])])
        y += CH
    # legend: swatches at fixed values
    y += 12
    stops = (-2, -1, 0, 1, 2)
    sx = cx0
    t(sx - 6, y + 11, 'regret', 'xch-end', 'end')
    for i, v in enumerate(stops):
        x = sx + i * 34
        parts.append(f'<rect x="{x}" y="{y}" width="33" height="14" rx="1.5" style="fill:{shade(v)};stroke:var(--line);stroke-width:.6"/>')
        t(x + 16.5, y + 27, ('≤ ' if v == stops[0] else '≥ ' if v == stops[-1] else '') + fmt(v, 0))
    t(sx + 5 * 34 + 8, y + 11, '← better · worse →', 'xch-end', 'start')
    height = y + 34
    label = ('Heatmap of regret against each layer’s own clusters, a target of 32 clusters, mean of 4 replicates. '
             'Rows 1 to 10: one layer’s clusters used at every layer from 2 to 10. After averaging the replicates, each row '
             'is near 0 or blue at layers before its own and generally turns orange after it, darker the further; only the '
             'layer-10 row has no orange cell. Below, other groupings: the whole path, image–layer pairs, PCA path and '
             'averaged walk rows are below 0 at layers 2 to 8 and above 0 at layer 10; k-means on the output scores is '
             'below 0 everywhere.')
    return (f'<div class="x-tablewrap"><svg viewBox="0 0 {width:g} {height:g}" style="width:100%;min-width:420px;font-family:var(--sans);'
            f'max-width:{round(width * 1.3)}px;height:auto;display:block" role="img" aria-label="{html.escape(label)}">\n'
            + '\n'.join(parts) + '\n</svg></div>')


def tok(key, xid):
    return '{{fact:x.' + xid + '.' + key + '}}'


def table(doc, xid, rows, with_worse=True, with_late=True):
    cols = (['mean', 'worst'] + (['layers 5–10'] if with_late else []))
    head1 = (f'<tr><th></th>' + ''.join(
        f'<th colspan="{len(cols)}" style="text-align:center;border-bottom:1px solid var(--line)">{k} clusters</th>' for k in KS)
        + ('<th colspan="2" style="text-align:center;border-bottom:1px solid var(--line)">worse than layer 10 on both</th>'
           if with_worse else '') + '</tr>')
    head2 = (f'<tr><th>partition</th>' + ''.join(f'<th>{c}</th>' for _ in KS for c in cols)
             + (''.join(f'<th>{k}</th>' for k in KS) if with_worse else '') + '</tr>')
    body = []
    for arm, name, label in rows:
        cells = []
        for k in KS:
            present = arm in doc['by_k'][k]['rules']['W']
            for f in ('mean', 'worst', 'late')[:len(cols)]:
                cells.append(f'<td>{tok(f"carry.k{k}.{name}.{f}", xid)}</td>' if present else '<td>–</td>')
        if with_worse:
            for k in KS:
                present = arm in doc['by_k'][k]['rules']['W'] and arm != LAST
                cells.append(f'<td>{tok(f"carry.k{k}.{name}.worse", xid)} of {tok("carry.rep.n", xid)}</td>'
                             if present else '<td>–</td>')
        style = ';font-weight:700' if arm == LAST else ''
        body.append(f'<tr><th style="color:var(--fg){style}">'
                    f'{html.escape(label)}</th>' + ''.join(cells) + '</tr>')
    return ('<div class="x-tablewrap"><table class="x-mini" style="font-size:12.5px;white-space:nowrap">'
            f'<thead>{head1}{head2}</thead><tbody>' + ''.join(body) + '</tbody></table></div>')


def fill(page, blocks):
    for name, body in blocks.items():
        pat = re.compile(rf'(<!-- gen:{re.escape(name)} -->)(.*?)(<!-- /gen:{re.escape(name)} -->)', re.S)
        require(pat.search(page) is not None, f'missing gen block {name}')
        page = pat.sub(lambda m: m.group(1) + '\n' + body + '\n' + m.group(3), page)
    return page


def write_fragment(root, frag, doc, xid, fmt):
    path = root / frag
    page = path.read_text()
    blocks = {
        'carry-map': heatmap_svg(doc, fmt),
        'carry-table': table(doc, xid, TABLE),
        'carry-nl': table(doc, xid, [(a + '_nl', n + 'nl', lab + ', without output') for a, n, lab in NO_OUTPUT]
                          + [(a, n, lab) for a, n, lab in NO_OUTPUT], with_worse=False, with_late=False),
    }
    new = fill(page, blocks)
    if new != page:
        path.write_text(new)
