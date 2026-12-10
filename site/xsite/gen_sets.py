"""Build the two SEBA-set story pages: sets through depth (sets-depth) and sets over training (sets-training).

Reads the exported sets in site/assets/talk/sets/ (schema in its README.md), pins their SHA-256 hashes, writes
site/assets/x/<id>.json and <id>.facts.json, and draws the static figures into site/assets/fig/.

Run from the repository root:
    uv run --quiet --with numpy --with matplotlib --with pillow python site/xsite/gen_sets.py
"""
import gzip
import hashlib
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
from PIL import Image

from xlib import Out

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'site' / 'assets' / 'talk' / 'sets'
FILES = ('supra_sets_k16.json', 'supra_sets_k16_q.json', 'cm_sets.json', 'chi2.json', 'sprite.json', 'sprite.png',
         'train_sets_b9_lin_k16.json', 'train_sets_b5_lin_k16.json', 'train_sets_b9_log_k16.json',
         'train_weights_b9_lin_k16.bin.gz', 'train_coupling.json')
LAYER_NAMES = [str(i) for i in range(1, 13)]
SHORT = {'airplane': 'airplane', 'automobile': 'automobile'}
LR_DROPS = (32000, 48000)
TOP_SHOWN = 8


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fmt(value, digits, *, pct=False):
    v = Decimal(float(value) * 100 if pct else float(value))
    rounded = v.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    text = format(rounded if rounded else abs(rounded), ',f') + ('%' if pct else '')
    return text


def dec(value, digits):
    """Leading-zero-free decimal, the style the pages use for cosines and purities (.93)."""
    text = fmt(value, digits)
    return text[1:] if text.startswith('0.') else text


class Facts:
    def __init__(self, out, source):
        self.out, self.source = out, source

    def num(self, name, value, digits=None, *, tier='P', src=None, nolead=False, pct=False):
        value = float(value) if not isinstance(value, (int, np.integer)) else int(value)
        self.out.fact(name, value, tier=tier, source=src or self.source)
        if isinstance(value, int) and digits is None:
            text = f'{value:,}'
        else:
            text = dec(value, digits) if nolead else fmt(value, digits, pct=pct)
        self.out.facts[name]['text'] = text
        return text

    def word(self, name, text, *, tier='P', src=None):
        self.out.fact(name, text, tier=tier, source=src or self.source)
        return text


def load(name):
    return json.loads((SRC / name).read_text(encoding='utf-8'))


def sprite_tiles():
    meta = load('sprite.json')
    img = np.asarray(Image.open(SRC / 'sprite.png').convert('RGB'))
    t, cols = meta['tile'], meta['cols']

    def tile(i):
        r, c = divmod(int(i), cols)
        return img[r * t:(r + 1) * t, c * t:(c + 1) * t]
    return tile, meta


# ---------------------------------------------------------------- figures

def set_rows_figure(path, rows, slice_labels, *, xlabel, marks=(), mark_text=None, title=None, tick_every=1):
    """One row per set: name, a strip of the set's share at each slice, its top images at its peak slice."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    tile, _ = sprite_tiles()
    pal = json.loads((ROOT / 'site' / 'palette.json').read_text())
    cmap = LinearSegmentedColormap.from_list('seq', ['#ffffff', *pal['sequential']])
    n = len(rows)
    L = len(slice_labels)
    fig_h = 0.62 * n + 0.9
    fig = plt.figure(figsize=(12.0, fig_h), dpi=150)
    gs = fig.add_gridspec(n, 3, width_ratios=[2.3, 4.2, 5.0], wspace=0.04, hspace=0.18,
                          left=0.005, right=0.995, top=1 - 0.35 / fig_h, bottom=0.62 / fig_h)
    for r, row in enumerate(rows):
        ax = fig.add_subplot(gs[r, 0])
        ax.axis('off')
        ax.text(0.98, 0.62, row['name'], ha='right', va='center', fontsize=10.5, fontweight='bold', color='#222')
        ax.text(0.98, 0.18, row['sub'], ha='right', va='center', fontsize=8.5, color='#555')
        ax = fig.add_subplot(gs[r, 1])
        share = np.asarray(row['share'], float)
        ax.imshow(share[None, :] / share.max(), aspect='auto', cmap=cmap, vmin=0, vmax=1,
                  extent=(-0.5, L - 0.5, 0, 1), interpolation='nearest')
        for m in marks:
            ax.axvline(m, color='#e34948', lw=1.0, ls=(0, (3, 2)))
        if row.get('peak') is not None:
            ax.plot([row['peak']], [0.5], marker='v', ms=4, color='#222')
        ax.set_yticks([])
        ax.set_xlim(-0.5, L - 0.5)
        for s in ax.spines.values():
            s.set_color('#bbb')
        if r == n - 1:
            ticks = [i for i in range(L) if i % tick_every == 0 or i == L - 1]
            ax.set_xticks(ticks)
            ax.set_xticklabels([slice_labels[i] for i in ticks], fontsize=8)
            ax.set_xlabel(xlabel, fontsize=9)
        else:
            ax.set_xticks([])
        ax = fig.add_subplot(gs[r, 2])
        ax.axis('off')
        strip = np.concatenate([np.pad(tile(i), ((0, 0), (1, 1), (0, 0)), constant_values=255)
                                for i in row['images'][:TOP_SHOWN]], axis=1)
        ax.imshow(strip, interpolation='nearest', aspect='equal')
    if mark_text:
        fig.text(0.005, 0.12 / fig_h, mark_text, fontsize=8, color='#e34948', ha='left', va='bottom')
    fig.savefig(path, facecolor='white')
    plt.close(fig)


def controls_figure(path, sets, order, classes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pal = json.loads((ROOT / 'site' / 'palette.json').read_text())
    fig, ax = plt.subplots(figsize=(8.0, 3.2), dpi=150)
    xs = np.arange(len(order))
    seed = [sets[i]['match']['seed1'] for i in order]
    shuf = [sets[i]['match']['shuffled'] for i in order]
    ax.plot(xs, seed, 'o', color=pal['sets'][0], ms=6, label='another training seed')
    ax.plot(xs, shuf, 'o', mfc='white', mec=pal['sets'][1], mew=1.6, ms=6, label='layers shuffled before joining')
    n_late = sum(1 for i in order if sets[i]['peak_slice'] >= 6)
    ax.axvline(n_late - 0.5, color='#999', lw=0.8)
    ax.text(n_late / 2 - 0.5, 1.07, 'sets that last to layer 12', ha='center', fontsize=8.5, color='#444')
    ax.text(n_late + (len(order) - n_late) / 2 - 0.5, 1.07, 'sets that start at layer 1', ha='center', fontsize=8.5,
            color='#444')
    ax.set_xticks(xs)
    ax.set_xticklabels([classes[sets[i]['top_class']] if sets[i]['peak_slice'] >= 6 else 'mixed' for i in order],
                       rotation=55, ha='right', fontsize=8)
    ax.set_ylim(-0.03, 1.13)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_ylabel('best match (cosine)', fontsize=9)
    ax.grid(axis='y', color='#e5e5e5', lw=0.7)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(loc='center right', fontsize=8, frameon=False, bbox_to_anchor=(1.0, 0.55))
    fig.tight_layout()
    fig.savefig(path, facecolor='white')
    plt.close(fig)


def monitor_figure(path, mons):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pal = json.loads((ROOT / 'site' / 'palette.json').read_text())
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8.0, 4.6), dpi=150, sharex=True,
                                  gridspec_kw=dict(height_ratios=[3, 1.3], hspace=0.12))
    colors = {'b9': pal['sets'][0], 'b5': pal['sets'][1]}
    names = {'b9': 'layer 10', 'b5': 'layer 6'}
    for site, m in mons.items():
        x = np.asarray(m['mid_steps'])
        ax.plot(x, m['proj_dist'], '-o', ms=2.5, lw=1.4, color=colors[site], label=names[site])
    for a in (ax, ax2):
        for d in LR_DROPS:
            a.axvline(d, color='#e34948', lw=0.9, ls=(0, (3, 2)))
    ax.axhline(mons['b9']['proj_dist_shuffled'], color='#999', lw=0.8, ls=':')
    ax.text(64000, mons['b9']['proj_dist_shuffled'] - 0.03, 'unrelated (images shuffled)', ha='right', va='top',
            fontsize=8, color='#777')
    ax.text(32300, 0.62, 'learning rate ÷10', fontsize=8, color='#e34948', ha='left')
    ax.text(48300, 0.62, '÷10 again', fontsize=8, color='#e34948', ha='left')
    ax.set_ylim(0, 1.02)
    ax.set_ylabel('change D between\nconsecutive checkpoints', fontsize=9)
    ax.legend(loc='upper right', fontsize=8.5, frameon=False, bbox_to_anchor=(1.0, 0.86))
    ax.grid(axis='y', color='#eee', lw=0.7)
    m = mons['b9']
    acc = [(s, a) for s, a in zip(m['steps'], m['test_acc']) if a is not None]
    ax2.plot([s for s, _ in acc], [a for _, a in acc], '-', color='#444', lw=1.3)
    ax2.set_ylabel('test\naccuracy', fontsize=9)
    ax2.set_xlabel('training step', fontsize=9)
    ax2.set_xlim(0, 64000)
    ax2.set_xticks(range(0, 64001, 8000))
    ax2.set_xticklabels([f'{v:,}' for v in range(0, 64001, 8000)], fontsize=8)
    for a in (ax, ax2):
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
        a.tick_params(labelsize=8)
    fig.subplots_adjust(left=0.13, right=0.955, top=0.97, bottom=0.12)
    fig.savefig(path, facecolor='white')
    plt.close(fig)


# ---------------------------------------------------------------- page 1: depth

def depth_page():
    out = Out('sets-depth')
    F = Facts(out, 'site/assets/talk/sets/supra_sets_k16.json')
    d = load('supra_sets_k16.json')
    q = load('supra_sets_k16_q.json')
    cm = load('cm_sets.json')
    chi = load('chi2.json')
    sets, classes = d['sets'], d['classes']
    late = [s for s in sets if s['peak_slice'] >= 6]
    early = [s for s in sets if s['peak_slice'] < 6]
    assert len(late) + len(early) == 16

    F.num('n.images', d['n'], tier='S')
    F.num('n.layers', len(d['slices']), tier='S')
    F.num('n.pairs', d['n'] * len(d['slices']), tier='S')
    F.num('k', d['K'], tier='S')
    F.num('t.star', d['coupling']['t'], 2, tier='S')
    F.num('t.quarter', q['coupling']['t'], 2, tier='S', src='site/assets/talk/sets/supra_sets_k16_q.json')
    ev = np.asarray(d['eigenvalues'])
    ratios = ev[1:16] / ev[:15]
    F.num('eig.ratio1', ratios[0], 2)
    F.num('eig.ratio2', ratios[1], 2)
    F.num('eig.ratio_rest_max', ratios[2:].max(), 2)
    F.num('n.late', len(late))
    F.num('n.early', len(early))
    # late: purity at layer 12 per class
    for s in late:
        key = classes[s['top_class']].replace(' ', '_')
        if s['label'].endswith('dog + cat'):
            key = 'dogcat'
        F.num(f'late.purity.{key}', s['purity_by_slice'][-1], 2, nolead=True)
    F.num('late.start.min', min(s['span'][0] for s in late) + 1)
    F.num('late.start.max', max(s['span'][0] for s in late) + 1)
    F.num('early.end.min', min(s['span'][1] for s in early) + 1)
    F.num('early.end.max', max(s['span'][1] for s in early) + 1)
    ep = [s['purity_by_slice'][s['peak_slice']] for s in early]
    F.num('early.purity.min', min(ep), 2, nolead=True)
    F.num('early.purity.max', max(ep), 2, nolead=True)
    F.num('mid.quarter', sum(1 for s in q['sets'] if s['label'].startswith('middle')),
          src='site/assets/talk/sets/supra_sets_k16_q.json')
    F.num('mid.tstar', sum(1 for s in sets if s['label'].startswith('middle')))
    # controls
    seed = np.array([s['match']['seed1'] for s in sets])
    rel = np.array([s['reliability'] for s in sets])
    rec = seed >= 0.5
    F.num('seed.recur', int(rec.sum()))
    F.num('seed.cos.min', seed[rec].min(), 2, nolead=True)
    F.num('seed.cos.max', seed[rec].max(), 2, nolead=True)
    miss = int(np.flatnonzero(~rec)[0])
    F.num('seed.miss.cos', seed[miss], 2, nolead=True)
    F.num('seed.miss.rel', rel[miss], 2)
    F.word('seed.miss.least_reliable', 'yes' if rel[miss] == rel.min() else 'no')
    sh = d['control']['shuffled']
    F.num('shuf.eig1', sh['eigenvalues'][0], 2)
    F.num('real.eig1', d['eigenvalues'][0], 2)
    F.num('shuf.last_layer', max(s['span'][1] for s in sh['sets']) + 1)
    F.num('shuf.purity.max', max(s['purity_by_slice'][s['peak_slice']] for s in sh['sets']), 2, nolead=True)
    F.num('shuf.late.max', max(s['match']['shuffled'] for s in late), 2, nolead=True)
    F.num('shuf.early.min', min(s['match']['shuffled'] for s in early), 2, nolead=True)
    F.num('shuf.early.max', max(s['match']['shuffled'] for s in early), 2, nolead=True)
    # Coherent Modes comparison (one walk averaged over a layer range)
    src_cm = 'site/assets/talk/sets/cm_sets.json'
    er, lr_, ar = cm['ranges']['early_k8'], cm['ranges']['late_k8'], cm['ranges']['all_k8']
    early_match = [s for s in er['sets'] if sets[s['supra_set']]['peak_slice'] < 6]
    F.num('cm.early.k', er['K'], src=src_cm)
    F.num('cm.early.n_match', len(early_match), src=src_cm)
    best_e = [max(s['supra_cos_by_layer'][0:5]) for s in early_match]
    F.num('cm.early.cos.min', min(best_e), 2, nolead=True, src=src_cm)
    F.num('cm.early.cos.max', max(best_e), 2, nolead=True, src=src_cm)
    best_l = [max(s['supra_cos_by_layer'][7:10]) for s in lr_['sets']]
    F.num('cm.late.n_match', sum(1 for s in lr_['sets'] if sets[s['supra_set']]['peak_slice'] >= 6), src=src_cm)
    F.num('cm.late.cos.min', min(best_l), 2, nolead=True, src=src_cm)
    F.num('cm.late.cos.max', max(best_l), 2, nolead=True, src=src_cm)
    F.num('cm.all.purity.min', min(s['purity'] for s in ar['sets']), 2, nolead=True, src=src_cm)
    F.num('cm.all.purity.max', max(s['purity'] for s in ar['sets']), 2, nolead=True, src=src_cm)
    # chi-square
    src_c = 'site/assets/talk/sets/chi2.json'

    def curve(op, part):
        return next(c for c in chi['curves'] if c['operator'] == op and c['partition'] == part)

    def at(op, part, field, k=10):
        c = curve(op, part)
        return c[field][c['k'].index(k)]
    for op in ('avg_all', 'avg_late', 'avg_early', 'prod_all', 'prod_late', 'prod_early'):
        F.num(f'chi.{op}.seba', at('cm_' + op, 'seba_cm', 'frac_bound'), 2, nolead=True, src=src_c)
        F.num(f'chi.{op}.kmeans', at('cm_' + op, 'kmeans', 'frac_bound'), 2, nolead=True, src=src_c)
    cm_ops = [o for o in chi['operators'] if o.startswith('cm_')]
    rnd = [at(o, 'random', 'frac_bound') for o in cm_ops]
    F.num('chi.random.min', min(rnd), 2, nolead=True, src=src_c)
    F.num('chi.random.max', max(rnd), 2, nolead=True, src=src_c)
    un = [at(o, 'seba', 'unassigned') for o in cm_ops]
    kept = [at(o, 'seba', 'frac_bound') for o in cm_ops]
    F.num('chi.core.unassigned.min', min(un), 0, pct=True, src=src_c)
    F.num('chi.core.unassigned.max', max(un), 0, pct=True, src=src_c)
    F.num('chi.core.kept.min', min(kept), 2, nolead=True, src=src_c)
    F.num('chi.core.kept.max', max(kept), 2, nolead=True, src=src_c)
    F.num('chi.class.late', at('cm_avg_late', 'seba_cm', 'class_frac'), 2, nolead=True, src=src_c)
    F.num('chi.class.early', at('cm_avg_early', 'seba_cm', 'class_frac'), 2, nolead=True, src=src_c)
    s_all, s_km = curve('supra_tstar', 'seba_cm'), curve('supra_tstar', 'kmeans')
    F.num('chi.supra.seba.min', min(s_all['frac_bound']), 2, nolead=True, src=src_c)
    F.num('chi.supra.seba.max', max(s_all['frac_bound']), 2, nolead=True, src=src_c)
    F.num('chi.supra.kmeans.min', min(s_km['frac_bound']), 2, nolead=True, src=src_c)
    F.num('chi.supra.kmeans.max', max(s_km['frac_bound']), 2, nolead=True, src=src_c)

    # figures: late sets ordered by purity at layer 12, early sets by SEBA order
    late_o = sorted(late, key=lambda s: -s['purity_by_slice'][-1])
    early_o = early

    def row(s, late_set):
        top = s['top'][0]
        if late_set:
            name = 'dog + cat' if s['label'].endswith('dog + cat') else classes[s['top_class']]
            sub = f"{dec(s['purity_by_slice'][-1], 2)} one class at layer 12"
        else:
            name = 'mixed classes'
            mix = sorted(range(10), key=lambda c: -s['class_by_slice'][s['peak_slice']][c])[:2]
            sub = f"most common: {classes[mix[0]]}, {classes[mix[1]]}"
        return dict(name=name, sub=sub, share=s['share_by_slice'], images=top['images'], peak=s['peak_slice'],
                    slice=top['slice'])
    set_rows_figure(out.fig_path('late', '.png'), [row(s, True) for s in late_o], LAYER_NAMES, xlabel='layer')
    set_rows_figure(out.fig_path('early', '.png'), [row(s, False) for s in early_o], LAYER_NAMES, xlabel='layer')
    order = [s['id'] for s in late_o] + [s['id'] for s in early_o]
    controls_figure(out.fig_path('controls', '.png'), sets, order, classes)
    out.chart('sets', dict(slices=LAYER_NAMES, classes=classes, rows=[
        dict(id=s['id'], kind='late' if s['peak_slice'] >= 6 else 'early', share=s['share_by_slice'],
             purity=s['purity_by_slice'], top_images=s['top'][0]['images'][:TOP_SHOWN], top_slice=s['top'][0]['slice'],
             seed1=s['match']['seed1'], shuffled=s['match']['shuffled'], reliability=s['reliability'])
        for s in late_o + early_o]))

    T = lambda k: '{{fact:x.sets-depth.' + k + '}}'
    card = dict(
        title='Which groups of images stay together through the layers?',
        answer='Two kinds: groups that form from about the middle layers and are nearly one class at the last layer, and colour-and-background groups that hold from layer 1 and fade by about layer ' + T('early.end.max') + '.',
        numbers=[f'{T("n.late")} late sets, {T("late.purity.automobile")}–{T("late.purity.dogcat")} one class at layer 12',
                 f'{T("seed.recur")} of {T("k")} sets recur in another training seed',
                 f'Layers shuffled before joining: late sets match at most {T("shuf.late.max")}'])
    thumb = out.fig_path('thumb')
    if thumb.is_file():
        card['thumb'] = f'assets/fig/{thumb.name}'
    out.chart('card', card)
    out.write()
    return out


# ---------------------------------------------------------------- page 2: training

def phase_means(m):
    st = np.asarray(m['steps'])
    D = np.asarray(m['proj_dist'])
    a, b = st[:-1], st[1:]
    pre = (a >= st[1]) & (b <= LR_DROPS[0])
    mid = (a >= LR_DROPS[0]) & (b <= LR_DROPS[1])
    post = a >= LR_DROPS[1]
    drop = int(np.flatnonzero(a == LR_DROPS[0])[0])
    return dict(pre=D[pre].mean(), mid=D[mid].mean(), post=D[post].mean(), first=D[0], drop=D[drop],
                drop_a=int(a[drop]), drop_b=int(b[drop]), acc_a=m['test_acc'][drop], acc_b=m['test_acc'][drop + 1],
                n_pre=int(pre.sum()), n_mid=int(mid.sum()), n_post=int(post.sum()), pre_min=D[pre].min(),
                mid_max=D[mid].max())


def training_page():
    out = Out('sets-training')
    b9, b5, lg = (load(f) for f in ('train_sets_b9_lin_k16.json', 'train_sets_b5_lin_k16.json',
                                     'train_sets_b9_log_k16.json'))
    F = Facts(out, 'site/assets/talk/sets/train_sets_b9_lin_k16.json')
    classes = b9['classes']
    m9, m5 = b9['monitor'], b5['monitor']
    F.num('n.images', b9['n'], tier='S')
    F.num('ckpt.all', len(m9['all']['steps']), tier='S')
    F.num('ckpt.lin', len(b9['steps']), tier='S')
    F.num('ckpt.gap', b9['steps'][1] - b9['steps'][0], tier='S')
    F.num('steps.total', b9['steps'][-1], tier='S')
    F.num('lr.drop1', LR_DROPS[0], tier='S')
    F.num('lr.drop2', LR_DROPS[1], tier='S')
    F.num('k', b9['K'], tier='S')
    F.num('d.unrelated', m9['proj_dist_shuffled'], 2)
    for site, m, src in (('l10', m9, None), ('l6', m5, 'site/assets/talk/sets/train_sets_b5_lin_k16.json')):
        p = phase_means(m)
        for k in ('pre', 'mid', 'post', 'drop', 'first'):
            F.num(f'{site}.d.{k}', p[k], 3 if p[k] < 0.1 else 2, src=src)
        if site == 'l10':
            F.num('acc.before', p['acc_a'], 3)
            F.num('acc.after', p['acc_b'], 3)
            F.num('drop.from', p['drop_a'])
            F.num('drop.to', p['drop_b'])
            F.num('n.pre', p['n_pre'])
    F.num('acc.final', [a for a in m9['all']['test_acc'] if a is not None][-1], 3)
    F.num('l10.supra_d.max', max(m9['proj_dist_supra']), 3)
    F.num('l10.t.star', b9['coupling']['t'], 0)
    st = b9['steps']
    sets = b9['sets']

    def kind(s):
        lab = s['label']
        return 'early' if lab.startswith('early') else 'late' if lab.startswith(('late', 'mid-late')) else 'middle'
    early = [s for s in sets if kind(s) == 'early']
    late = [s for s in sets if kind(s) == 'late']
    middle = [s for s in sets if kind(s) == 'middle']
    F.num('l10.n.early', len(early))
    F.num('l10.n.late', len(late))
    F.num('l10.n.middle', len(middle))
    F.num('l10.early.end.min', min(st[s['span'][1]] for s in early))
    F.num('l10.early.end.max', max(st[s['span'][1]] for s in early))
    F.num('l10.late.start.min', min(st[s['span'][0]] for s in late))
    F.num('l10.late.start.max', max(st[s['span'][0]] for s in late))
    ep = [s['purity_by_slice'][s['peak_slice']] for s in early]
    F.num('l10.early.purity.min', min(ep), 2, nolead=True)
    F.num('l10.early.purity.max', max(ep), 2, nolead=True)
    F.word('l10.early.classes', ', '.join(classes[s['top_class']] for s in early))
    late_cls = sorted({classes[s['top_class']] for s in late} | ({'cat'} if any('cat' in s['label'] for s in late) else set()))
    F.num('l10.late.n_classes', len(late_cls))
    F.num('l10.shuf.eig1', b9['control']['shuffled']['eigenvalues'][0], 1)
    F.num('l10.eig1', b9['eigenvalues'][0], 2)
    F.num('l10.shuf.max', max(s['match']['shuffled'] for s in sets), 2, nolead=True)
    # same-class early vs late: Jaccard of the images with weight > 0.5 at each set's peak checkpoint
    W = np.frombuffer(gzip.open(SRC / b9['weights']['file']).read(), np.uint8).reshape(b9['weights']['shape']) / 255.
    jac = []
    for e in early:
        partners = [s for s in late if s['top_class'] == e['top_class']]
        if not partners:
            continue
        lt = partners[0]
        a = W[e['id'], e['peak_slice']] > b9['threshold']
        b = W[lt['id'], lt['peak_slice']] > b9['threshold']
        jac.append((a & b).sum() / (a | b).sum())
    F.num('l10.jaccard.n', len(jac))
    F.num('l10.jaccard.min', min(jac), 2, nolead=True)
    F.num('l10.jaccard.max', max(jac), 2, nolead=True)
    # coupling check and chi-square of the sets as partitions of (image, checkpoint) pairs
    src_cp, src_c = 'site/assets/talk/sets/train_coupling.json', 'site/assets/talk/sets/chi2.json'
    cp, chi = load('train_coupling.json'), load('chi2.json')
    for site, lay in (('b9', 'l10'), ('b5', 'l6')):
        for row in cp['sites'][site]:
            tag = {0.25: 'q', 1.0: 't', 4.0: 'x4', 16.0: 'x16'}[row['factor']]
            F.num(f'{lay}.cp.{tag}.split', row['start_only'] + row['middle'] + row['end_only'], src=src_cp)
            F.num(f'{lay}.cp.{tag}.whole', row['whole'], src=src_cp)
        cur = {c['partition']: c for c in chi['curves'] if c['operator'] == 'supra_train_' + site}
        F.num(f'{lay}.chi.seba', cur['seba_cm']['frac_bound'][cur['seba_cm']['k'].index(16)], 2, nolead=True, src=src_c)
        F.num(f'{lay}.chi.kmeans', cur['kmeans']['frac_bound'][cur['kmeans']['k'].index(16)], 2, nolead=True, src=src_c)
        F.num(f'{lay}.chi.class', cur['class']['frac_bound'][0], 2, nolead=True, src=src_c)
        F.num(f'{lay}.chi.class_half', cur['class_x_half']['frac_bound'][0], 2, nolead=True, src=src_c)
    x4 = next(r for r in cp['sites']['b9'] if r['factor'] == 4.0)
    F.num('l10.cp.x4.begin.min', min(a for a in x4['end_only_begins'] if a > 20000), src=src_cp)
    F.num('l10.cp.x4.begin.max', max(x4['end_only_begins']), src=src_cp)
    F.num('l10.cp.x4.begin.n', sum(a > 20000 for a in x4['end_only_begins']), src=src_cp)
    F.num('l10.cp.x4.end.min', min(x4['start_only_ends']), src=src_cp)
    F.num('l10.cp.x4.end.max', max(x4['start_only_ends']), src=src_cp)
    # second-half-only classes: classes that have a late set but no early or middle set
    has_before = {s['top_class'] for s in early + middle}
    only_late = [c for c in range(10) if c not in has_before and (
        any(s['top_class'] == c for s in late) or (c == classes.index('cat') and any('cat' in s['label'] for s in late)))]
    F.word('l10.only_late', ', '.join(classes[c] for c in only_late))
    # the other checkpoint subset
    src_lg = 'site/assets/talk/sets/train_sets_b9_log_k16.json'
    stl = lg['steps']
    late_lg = [s for s in lg['sets'] if s['label'].startswith(('late', 'mid-late'))]
    starts = np.array([stl[s['span'][0]] for s in late_lg])
    F.num('log.ckpt', len(stl), src=src_lg)
    F.num('log.mid.a', stl[len(stl) // 2 - 1], src=src_lg)
    F.num('log.mid.b', stl[len(stl) // 2], src=src_lg)
    near = starts >= 30000
    F.num('log.near.n', int(near.sum()), src=src_lg)
    F.num('log.near.min', int(starts[near].min()), src=src_lg)
    F.num('log.near.max', int(starts[near].max()), src=src_lg)
    F.num('log.early.n', int((~near).sum()), src=src_lg)
    F.num('log.early.min', int(starts[~near].min()), src=src_lg)
    F.num('log.early.max', int(starts[~near].max()), src=src_lg)
    F.num('lin.mid_step', st[len(st) // 2])
    # layer 6 sets
    src5 = 'site/assets/talk/sets/train_sets_b5_lin_k16.json'
    st5 = b5['steps']
    whole = [s for s in b5['sets'] if s['label'].startswith('all')]
    later = [s for s in b5['sets'] if s['label'].startswith(('late', 'mid-late'))]
    early5 = [s for s in b5['sets'] if s['label'].startswith('early')]
    F.num('l6.n.whole', len(whole), src=src5)
    F.num('l6.n.later', len(later), src=src5)
    F.num('l6.n.early', len(early5), src=src5)
    F.num('l6.later.start.min', min(st5[s['span'][0]] for s in later), src=src5)
    F.num('l6.later.start.max', max(st5[s['span'][0]] for s in later), src=src5)
    pur5 = [s['purity_by_slice'][s['peak_slice']] for s in b5['sets']]
    F.num('l6.purity.min', min(pur5), 2, nolead=True, src=src5)
    F.num('l6.purity.max', max(pur5), 2, nolead=True, src=src5)
    F.num('l6.t.star', b5['coupling']['t'], 0, src=src5)

    # figures
    monitor_figure(out.fig_path('monitor', '.png'), {'b9': m9, 'b5': m5})
    step_labels = [f'{s // 1000}k' if s else '0' for s in st]
    marks = [st.index(d) if d in st else int(np.searchsorted(st, d)) - 0.5 for d in LR_DROPS]

    def rows_for(data):
        stp = data['steps']

        def key(s):
            k = kind(s) if data is b9 else ('early' if s['label'].startswith('early') else
                                             'all' if s['label'].startswith('all') else 'late')
            order = {'early': 0, 'all': 1, 'middle': 1, 'late': 2}[k]
            return (order, stp[s['span'][1]] if order == 0 else stp[s['span'][0]])
        rows = []
        for s in sorted(data['sets'], key=key):
            mix = sorted(range(10), key=lambda c: -s['class_by_slice'][s['peak_slice']][c])
            pur = s['purity_by_slice'][s['peak_slice']]
            name = classes[mix[0]] if pur >= 0.6 else f'{classes[mix[0]]} + {classes[mix[1]]}'
            a, b = stp[s['span'][0]], stp[s['span'][1]]
            rows.append(dict(name=name, sub=f'steps {a:,}–{b:,} · {dec(pur, 2)} one class',
                             share=s['share_by_slice'], images=s['top'][0]['images'], peak=s['peak_slice']))
        return rows
    set_rows_figure(out.fig_path('l10', '.png'), rows_for(b9), step_labels, xlabel='training step',
                    marks=marks, tick_every=5,
                    mark_text='dashed red: learning rate divided by 10 (steps 32,000 and 48,000)')
    set_rows_figure(out.fig_path('l6', '.png'), rows_for(b5), step_labels, xlabel='training step',
                    marks=marks, tick_every=5,
                    mark_text='dashed red: learning rate divided by 10 (steps 32,000 and 48,000)')
    out.chart('monitor', dict(mid_steps=m9['mid_steps'], d_l10=m9['proj_dist'], d_l6=m5['proj_dist'],
                              steps=m9['steps'], test_acc=m9['test_acc'], lr_drops=list(LR_DROPS)))
    out.chart('sets_l10', dict(steps=st, rows=[dict(id=s['id'], label=s['label'], share=s['share_by_slice'],
                                                     top_images=s['top'][0]['images'][:TOP_SHOWN]) for s in sets]))

    T = lambda k: '{{fact:x.sets-training.' + k + '}}'
    card = dict(
        title='Do the groups of images change when training changes?',
        answer='At layers 6 and 10 the neighbour graph stops changing quickly when the learning rate drops; at layer 10 some classes get a group of their own only in the second half, but most groups keep the same images throughout.',
        numbers=[f'Change between checkpoints at layer 10: {T("l10.d.pre")} → {T("l10.d.mid")} → {T("l10.d.post")}',
                 f'Test accuracy {T("acc.before")} → {T("acc.after")} across the first drop',
                 f'Same-class early and late groups share {T("l10.jaccard.min")}–{T("l10.jaccard.max")} of images'])
    thumb = out.fig_path('thumb')
    if thumb.is_file():
        card['thumb'] = f'assets/fig/{thumb.name}'
    out.chart('card', card)
    out.write()
    return out


def main():
    hashes = {f: sha(SRC / f) for f in FILES}
    for out in (depth_page(), training_page()):
        out.charts['inputs'] = hashes
        out.write()
        print(f'== {out.id}')
        for k, v in out.facts.items():
            print(f'  {k}: {v["text"]}')


if __name__ == '__main__':
    main()
