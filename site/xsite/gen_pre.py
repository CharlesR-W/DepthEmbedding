"""Build the pre-pipelines entry (published networks at 224 px, pre/SPEC.md): facts, static figures, card.

Run from the repository root:
    uv run --with numpy --with pillow --with scipy --with matplotlib --with fonttools --with brotli \
        python site/xsite/gen_pre.py

Inputs (staged by fetch.py, verified against READY.json): the compare stage's outputs compare_pre/{c10up,inval}.npz
(xp/stage_compare_pre.py defines every array), each network's neighbour lists knn.npy and meta.npz, the head-free
operators op_knn15_free.npz (illustration only), the loader manifest pre_manifest.json and the probe record
probes.json.  Every number on the page is a fact written here at a prespecified site (pre/SPEC.md "Sites and readout
rules"); figures are lossless WebP at two image pixels per CSS pixel, text in the site's Inter.
"""
import io
import itertools
import json
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from opdata import require  # noqa: E402
from validate import Inputs  # noqa: E402
from xlib import Out, PALETTE  # noqa: E402

ID = 'pre-pipelines'
ROOT = Path(__file__).resolve().parents[2]
XP = 'crw-depth-xp-results'
PROBES = ('c10up', 'inval')
PROBE_NAME = {'c10up': 'CIFAR-10 images upsampled to 224 px', 'inval': 'ImageNet validation images'}
PROBE_SHORT = {'c10up': 'upsampled CIFAR-10', 'inval': 'ImageNet validation'}
CLASSES = ('airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
K = 15

R50 = ('r50-sup-tv1', 'r50-sup-tv2', 'r50-sup-a1', 'r50-dino', 'r50-swav', 'r50-vicreg', 'r50-init')
VIT = ('vitb-sup-deit', 'vitb-sup-augreg', 'vitb-dino', 'vitb-mae', 'vitb-init')
OTHER = ('vitb-dinov2', 'vitb-dinov3', 'vitb-clip')
EXTRA = ('r18-sup-tv1', 'r101-sup-tv1', 'cnxt-t-sup', 'cnxt-b-sup', 'vits-sup-deit', 'vits-dino', 'vits-dinov2',
         'vitl-dinov2')
ROSTER = R50 + VIT + OTHER + EXTRA
R50_SUP, R50_LF = R50[:3], R50[3:6]
VIT_SUP = VIT[:2]
# prespecified sites (pre/SPEC.md): the stem, the four stage ends and the readout; ViT blocks 1, 3, 6, 9, 12 and out
SITES = {'r50': ('stem', 'b3', 'b7', 'b13', 'b16', 'pool'), 'vit': ('b1', 'b3', 'b6', 'b9', 'b12', 'out')}
CHAIN = {'r50': ('stem', *(f'b{i}' for i in range(1, 17)), 'pool'), 'vit': (*(f'b{i}' for i in range(1, 13)), 'out')}
STAGES = (('stem', 'stem'), ('b1', 'b3'), ('b4', 'b7'), ('b8', 'b13'), ('b14', 'b16'), ('pool', 'pool'))
FOUR = ('r50-sup-tv1', 'r50-dino', 'vitb-sup-deit', 'vitb-dino')       # the 4 x 4 table, named in advance
EXAMPLE_CLASSES = (0, 3, 5, 8)                                          # figure 5: first probe image of each
EMB_SITES = ('b3', 'out')
RULE_SITES = {'chanmean': ('stem', 'b3', 'b7', 'b13', 'b16'), 'meanpatch': ('b1', 'b6', 'b12')}

SHORT = {'r50-sup-tv1': 'tv1', 'r50-sup-tv2': 'tv2', 'r50-sup-a1': 'a1', 'r50-dino': 'rdino', 'r50-swav': 'swav',
         'r50-vicreg': 'vicreg', 'r50-init': 'rinit', 'vitb-sup-deit': 'deit', 'vitb-sup-augreg': 'augreg',
         'vitb-dino': 'vdino', 'vitb-mae': 'mae', 'vitb-init': 'vinit', 'vitb-dinov2': 'dinov2',
         'vitb-dinov3': 'dinov3', 'vitb-clip': 'clip', 'r18-sup-tv1': 'r18', 'r101-sup-tv1': 'r101',
         'cnxt-t-sup': 'cnxtt', 'cnxt-b-sup': 'cnxtb', 'vits-sup-deit': 'deits', 'vits-dino': 'vdinos',
         'vits-dinov2': 'dinov2s', 'vitl-dinov2': 'dinov2l'}
LABEL = {'r50-sup-tv1': 'labels, torchvision V1', 'r50-sup-tv2': 'labels, torchvision V2', 'r50-sup-a1': 'labels, timm A1',
         'r50-dino': 'DINO', 'r50-swav': 'SwAV', 'r50-vicreg': 'VICReg', 'r50-init': 'untrained',
         'vitb-sup-deit': 'labels, DeiT', 'vitb-sup-augreg': 'labels, AugReg', 'vitb-dino': 'DINO',
         'vitb-mae': 'MAE', 'vitb-init': 'untrained', 'vitb-dinov2': 'DINOv2', 'vitb-dinov3': 'DINOv3',
         'vitb-clip': 'CLIP', 'r18-sup-tv1': 'R18 labels', 'r101-sup-tv1': 'R101 labels', 'cnxt-t-sup': 'ConvNeXt-T labels',
         'cnxt-b-sup': 'ConvNeXt-B labels', 'vits-sup-deit': 'ViT-S DeiT', 'vits-dino': 'ViT-S DINO',
         'vits-dinov2': 'ViT-S/14 DINOv2', 'vitl-dinov2': 'ViT-L/14 DINOv2'}
ATLAS_LABEL = {**{n: f'R50 {LABEL[n].replace("labels, ", "")}' for n in R50},
               **{n: f'ViT-B {LABEL[n].replace("labels, ", "")}' for n in VIT},
               'vitb-dinov2': 'ViT-B DINOv2', 'vitb-dinov3': 'ViT-B DINOv3', 'vitb-clip': 'ViT-B CLIP',
               **{n: LABEL[n].replace(' labels', '') for n in EXTRA}}
ATLAS_LABEL['r50-sup-tv1'], ATLAS_LABEL['r50-sup-tv2'], ATLAS_LABEL['r50-sup-a1'] = 'R50 tv V1', 'R50 tv V2', 'R50 timm A1'

INK, INK2, MUTE, GRID = PALETTE['fg'], '#3f3e3b', PALETTE['mute'], PALETTE['line']
SETS = PALETTE['sets']
# one colour per network across the whole page; the fragment's keys use the matching .x-sw.p-* classes
STYLE = {
    'r50-sup-tv1': dict(color='#16161a', lw=1.8), 'r50-sup-tv2': dict(color='#5b5b61', lw=1.6),
    'r50-sup-a1': dict(color='#a3a3a8', lw=1.6), 'r50-dino': dict(color=SETS[0], lw=2.0),
    'r50-swav': dict(color=SETS[2], lw=1.6), 'r50-vicreg': dict(color=SETS[6], lw=1.6),
    'r50-init': dict(color=SETS[1], lw=1.3, ls=(0, (1, 1.6))),
    'vitb-sup-deit': dict(color='#16161a', lw=1.8), 'vitb-sup-augreg': dict(color='#5b5b61', lw=1.6),
    'vitb-dino': dict(color=SETS[0], lw=2.0), 'vitb-mae': dict(color=SETS[7], lw=2.0),
    'vitb-mae/meanpatch': dict(color=SETS[7], lw=1.5, ls=(0, (4, 2))),
    'vitb-init': dict(color=SETS[1], lw=1.3, ls=(0, (1, 1.6))),
    'vitb-dinov2': dict(color=SETS[2], lw=1.6), 'vitb-dinov3': dict(color=SETS[5], lw=1.6),
    'vitb-clip': dict(color=SETS[3], lw=1.6),
}
CHANCE_KW = dict(color=MUTE, lw=1, ls=(0, (4, 3)))
PANEL = (330, 220)


# ---------------------------------------------------------------- figures
class Figs:
    """Fixed-size matplotlib canvases in CSS px (1 pt = 1 CSS px), saved as 2x lossless WebP (as gen_x4)."""

    def __init__(self, out, tmp):
        from fontTools.ttLib import TTFont
        font = TTFont(ROOT / 'site/vendor/fonts/inter-latin-opsz-normal.woff2')
        font.flavor = None
        self.ttf = Path(tmp) / 'inter.ttf'
        font.save(self.ttf)
        font_manager.fontManager.addfont(str(self.ttf))
        name = font_manager.FontProperties(fname=str(self.ttf)).get_name()
        plt.rcParams.update({
            'font.family': name, 'font.size': 10.5, 'text.color': INK, 'axes.labelcolor': INK2,
            'axes.labelsize': 10.5, 'axes.edgecolor': MUTE, 'axes.linewidth': .7, 'axes.spines.top': False,
            'axes.spines.right': False, 'xtick.color': MUTE, 'ytick.color': MUTE, 'xtick.labelcolor': INK2,
            'ytick.labelcolor': INK2, 'xtick.labelsize': 10, 'ytick.labelsize': 10, 'xtick.major.size': 3,
            'ytick.major.size': 3, 'xtick.major.width': .7, 'ytick.major.width': .7, 'axes.labelpad': 3,
            'lines.solid_capstyle': 'round', 'svg.fonttype': 'path'})
        self.out, self.sizes = out, {}

    @staticmethod
    def canvas(w, h, margins):
        left, bottom, right, top = margins
        fig = plt.figure(figsize=(w / 72, h / 72), dpi=72)
        ax = fig.add_axes([left / w, bottom / h, (w - left - right) / w, (h - bottom - top) / h])
        return fig, ax

    def save(self, fig, name, background=None):
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=144, transparent=background is None,
                    **({'facecolor': background} if background else {}))
        plt.close(fig)
        buf.seek(0)
        with Image.open(buf) as im:
            im.load()
            self.image(im, name, lossy=background is not None)
        return name

    def image(self, im, name, lossy=False):
        path = self.out.fig_path(name)
        if lossy:
            im.convert('RGB').save(path, 'WEBP', quality=85, method=6)
        else:
            im.save(path, 'WEBP', lossless=True, method=6)
        self.sizes[name] = (im.width // 2, im.height // 2)
        return path


def site_axis(ax, family, label=True):
    chain = CHAIN[family]
    ax.set_xlim(-.4, len(chain) - .6)
    ticks = [chain.index(s) for s in SITES[family]]
    ax.set_xticks(ticks, [('\n' + s) if s == 'pool' else s for s in SITES[family]])
    ax.set_xticks(range(len(chain)), minor=True)
    ax.tick_params(axis='x', which='minor', length=2, color=GRID)
    if family == 'r50':        # alternate shading by stage
        for i, (a, b) in enumerate(STAGES):
            if i % 2 == 1:
                ax.axvspan(chain.index(a) - .5, chain.index(b) + .5, color='#f1f0eb', zorder=0, lw=0)
    if label:
        ax.set_xlabel('site' if family == 'r50' else 'site (class token after block …)')


def pct_axis(ax, lo=0., hi=.9, label='neighbours shared'):
    ax.set_ylim(lo, hi)
    ticks = [t for t in np.arange(0, 1.01, .2) if lo - 1e-9 <= t <= hi + 1e-9]
    ax.set_yticks(ticks, [f'{t:.0%}' for t in ticks])
    if label:
        ax.set_ylabel(label)
    ax.grid(axis='y', color=GRID, lw=.6, zorder=0)


# ---------------------------------------------------------------- data access
class Compare:
    """One probe's compare outputs, read by name."""

    def __init__(self, inputs, probe):
        self.key = f'{XP}/compare_pre/{probe}.npz'
        with np.load(inputs.file(self.key), allow_pickle=False) as z:
            self.z = {k: z[k] for k in z.files}
        self.nets = [str(n) for n in self.z['nets']]
        require(self.nets == list(ROSTER), f'{self.key}: network roster or order differs from pre/SPEC.md')
        self.N = len(self.z['labels'])

    def idx(self, rule, net):
        sn, st = self.z[f'{rule}_site_net'], self.z[f'{rule}_site']
        ii = np.flatnonzero(sn == self.nets.index(net))
        return {str(st[i]): int(i) for i in ii}

    def pair(self, rule, a, b, sites, key='nn'):
        ia, ib = self.idx(rule, a), self.idx(rule, b)
        return np.array([self.z[f'{rule}_{key}'][ia[s], ib[s]] for s in sites])

    def readout(self, rule, net, sites):
        i = self.idx(rule, net)
        return np.array([self.z[f'{rule}_readout'][i[s]] for s in sites])


def main():
    inputs, out = Inputs(), Out(ID)
    C = {p: Compare(inputs, p) for p in PROBES}
    manifest = json.loads(inputs.file(f'{XP}/pre_manifest.json').read_text())['networks']
    probes_rec = json.loads(inputs.file(f'{XP}/pre/probes/probes.json').read_text())
    with np.load(inputs.file(f'{XP}/probes.npz'), allow_pickle=False) as z:
        images, c10_idx, c10_y = z['c10_x'], z['c10_idx'], z['c10_y']
    # probe binding: c10up is the viewer's probe in the viewer's order; ids and labels agree across files
    require(np.array_equal(C['c10up'].z['ids'], c10_idx) and np.array_equal(C['c10up'].z['labels'], c10_y),
            'c10up ids or labels differ from probes.npz')
    for net in ROSTER:
        require(manifest[net]['sites'] == list(CHAIN['r50' if net.startswith('r50') else 'vit']) or net not in R50 + VIT + OTHER,
                f'{net}: head-free sites differ from pre/SPEC.md')
    fact = out.fact
    src = {p: C[p].key for p in PROBES}

    # ------------------------------------------------ scope
    N = C['c10up'].N
    require(N == C['inval'].N == 2000, 'probe size')
    fact('probe.n', N, tier='R', source=f'{src["c10up"]}:labels length (both probes)')
    inval_lab = C['inval'].z['labels']
    fact('probe.inval.classes', len(np.unique(inval_lab)), tier='R', source=f'{src["inval"]}:labels, distinct')
    fact('probe.inval.per_class', int(np.bincount(inval_lab)[np.unique(inval_lab)].min()), tier='R',
         source=f'{src["inval"]}:labels, smallest class count')
    require(np.bincount(inval_lab)[np.unique(inval_lab)].max() == 50, 'inval classes are not 50 each')
    fact('k', K, tier='S', source='xp/pretrained.py K_NN')
    fact('nets.core', len(R50) + len(VIT), tier='S', source='xp/pretrained.py CORE')
    fact('nets.r50', len(R50), tier='S', source='xp/pretrained.py CORE (ResNet-50)')
    fact('nets.vit', len(VIT), tier='S', source='xp/pretrained.py CORE (ViT-B/16)')
    fact('nets.other', len(OTHER), tier='S', source='xp/pretrained.py OTHER')
    fact('nets.extra', len(EXTRA), tier='S', source='xp/pretrained.py EXTRA')
    fact('nets.total', len(ROSTER), tier='S', source='compare_pre nets')
    chance = float(C['c10up'].z['chance'])
    require(abs(chance - K / (N - 1)) < 1e-15, 'chance')
    fact('chance.nn', chance, 2, pct=True, tier='R', source='15 / (N - 1)')
    for p in PROBES:
        fact(f'chance.read.{p}', float(C[p].z['readout_chance']), 0 if p == 'c10up' else 1, pct=True, tier='R',
             source=f'{src[p]}:readout_chance (mean over images of (class size - 1) / (N - 1))')

    # ------------------------------------------------ pairwise overlap facts at the prespecified sites
    def fam(net):
        return 'r50' if net.startswith('r50') else 'vit'

    pairs = [*itertools.combinations(R50, 2), *itertools.combinations(VIT, 2),
             *((a, b) for a in ('vitb-sup-deit', 'vitb-dino') for b in OTHER), *itertools.combinations(OTHER, 2)]
    for p in PROBES:
        for a, b in pairs:
            S = SITES[fam(a)]
            v, e = C[p].pair('primary', a, b, S), C[p].pair('primary', a, b, S, 'nn_exp')
            for s, x, y in zip(S, v, e):
                key = f'{p}.{SHORT[a]}.{SHORT[b]}.{s}'
                fact(f'nn.{key}', float(x), pct=True, tier='P', source=f'{src[p]}:primary_nn, sites {a}/{s} x {b}/{s}')
                fact(f'ex.{key}', float(x - y), pct=True, tier='P', source=f'{src[p]}:primary_nn - primary_nn_exp')
                fact(f'e.{key}', float(y), pct=True, tier='P', source=f'{src[p]}:primary_nn_exp')
        for b in VIT[:3]:          # MAE under the mean-patch rule, both sides
            a, S = 'vitb-mae', SITES['vit']
            v = C[p].pair('meanpatch', b, a, S)
            for s, x in zip(S, v):
                fact(f'nnmp.{p}.{SHORT[b]}.mae.{s}', float(x), pct=True, tier='P',
                     source=f'{src[p]}:meanpatch_nn, {b}/{s} x {a}/{s}')

    # groups of ResNet-50 pairs: two supervised recipes, supervised x label-free, two label-free
    groups = {'sup_sup': list(itertools.combinations(R50_SUP, 2)), 'sup_lf': [(a, b) for a in R50_SUP for b in R50_LF],
              'lf_lf': list(itertools.combinations(R50_LF, 2)), 'mae_vit': [(a, 'vitb-mae') for a in VIT[:3]],
              'sup_init': [(a, 'r50-init') for a in R50[:6]], 'vit_init': [(a, 'vitb-init') for a in VIT[:4]],
              'r50_all': list(itertools.combinations(R50[:6], 2)), 'vit_all': list(itertools.combinations(VIT[:4], 2))}
    grp = {}
    for p in PROBES:
        for g, members in groups.items():
            S = SITES[fam(members[0][0])]
            for key, kind in (('nn', 'nn'), ('ex', None)):
                vals = np.array([C[p].pair('primary', a, b, S) - (C[p].pair('primary', a, b, S, 'nn_exp') if kind is None else 0)
                                 for a, b in members])
                grp[(p, g, key)] = vals
                for j, s in enumerate(S):
                    for red, f in (('lo', np.min), ('hi', np.max)):
                        fact(f'grp.{key}.{p}.{g}.{s}.{red}', float(f(vals[:, j])), pct=True, tier='P',
                             source=f'{src[p]}:primary_nn{"" if kind else " - primary_nn_exp"}, {red} over pairs ' +
                                    '; '.join(f'{a} x {b}' for a, b in members))

    for p in PROBES:     # how far DINO x DeiT is from AugReg x DeiT (percentage points, prespecified sites)
        d = (C[p].pair('primary', 'vitb-sup-deit', 'vitb-dino', SITES['vit'])
             - C[p].pair('primary', 'vitb-sup-deit', 'vitb-sup-augreg', SITES['vit']))
        fact(f'vitdiff.{p}', float(100 * np.abs(d).max()), 0, tier='P',
             source=f'{src[p]}:primary_nn; max over the prespecified ViT sites of |DeiT x DINO - DeiT x AugReg|, points')
        late = ('b13', 'b16', 'pool')     # spread of the five trained ResNet-50s' overlap with V1, late prespecified sites
        v = np.array([C[p].pair('primary', 'r50-sup-tv1', o, late) for o in R50[1:6]])
        fact(f'spread.{p}.r50late', float(100 * (v.max(0) - v.min(0)).max()), 0, tier='P',
             source=f'{src[p]}:primary_nn; max over b13, b16, pool of the range over the five trained networks x V1, points')

    # early-site stability of the ViT class token (pre/SPEC.md loader check 1, measured on the full probe)
    gaps, p5s, ties, cn_tr, cn_init = [], [], 0, [], []
    for p in PROBES:
        for net in R50 + VIT + OTHER:
            with np.load(inputs.file(f'{XP}/embed/{net}/{p}/meta.npz'), allow_pickle=False) as m:
                ties += int(m['ties15'].sum())
                if net in VIT:
                    gaps.append(float(m['gap15_median'][0]))
                    p5s.append(float(m['gap15_p5'][0]))
                    (cn_init if net == 'vitb-init' else cn_tr).append(float(m['cnorm_median'][0]))
    fact('stab.gap.lo', min(gaps), 4, tier='S', source='embed/<vit>/<probe>/meta.npz:gap15_median at b1, min over the 5 core ViTs and both probes')
    fact('stab.gap.hi', max(gaps), 4, tier='S', source='as stab.gap.lo, max')
    fact('stab.p5.min', min(p5s), 5, tier='S', source='embed/<vit>/<probe>/meta.npz:gap15_p5 at b1, min')
    fact('stab.ties', ties, tier='S', source='embed/<net>/<probe>/meta.npz:ties15 summed over all sites, 15 networks, both probes')
    fact('stab.cnorm.lo', min(cn_tr), 1, tier='S', source='embed/<vit>/<probe>/meta.npz:cnorm_median at b1, trained core ViTs, min')
    fact('stab.cnorm.hi', max(cn_tr), 1, tier='S', source='as stab.cnorm.lo, max')
    fact('stab.cnorm.init', min(cn_init), 1, tier='S', source='embed/vitb-init/<probe>/meta.npz:cnorm_median at b1, min over probes')

    # ------------------------------------------------ label readout
    for p in PROBES:
        for net in R50 + VIT + OTHER:
            S = SITES[fam(net)]
            for s, x in zip(S, C[p].readout('primary', net, S)):
                fact(f'read.{p}.{SHORT[net]}.{s}', float(x), pct=True, tier='P', source=f'{src[p]}:primary_readout, {net}/{s}')
        for s, x in zip(SITES['vit'], C[p].readout('meanpatch', 'vitb-mae', SITES['vit'])):
            fact(f'read.{p}.mae_mp.{s}', float(x), pct=True, tier='P', source=f'{src[p]}:meanpatch_readout, vitb-mae/{s}')
        for g, members in (('r50sup', R50_SUP), ('r50lf', R50_LF), ('vitsup', VIT_SUP)):
            S = SITES[fam(members[0])]
            vals = np.array([C[p].readout('primary', n, S) for n in members])
            for j, s in enumerate(S):
                for red, f in (('lo', np.min), ('hi', np.max)):
                    fact(f'readgrp.{p}.{g}.{s}.{red}', float(f(vals[:, j])), pct=True, tier='P',
                         source=f'{src[p]}:primary_readout, {red} over {", ".join(members)}')

    # ------------------------------------------------ endpoint atlas and the 4 x 4 table
    atlas = {}
    for p in PROBES:
        z = C[p].z
        e = z['endpoint']
        for i, net in enumerate(ROSTER):
            want = 'pool' if fam(net) == 'r50' or net.startswith(('r18', 'r101')) else 'out'
            require(str(z['primary_site'][e[i]]) == want and z['primary_site_net'][e[i]] == i, f'{net}: endpoint is not {want}')
        atlas[p] = (z['atlas_nn'], z['atlas_nn_exp'])
        for a, b in itertools.combinations(FOUR, 2):
            ia, ib = ROSTER.index(a), ROSTER.index(b)
            fact(f'atlas.{p}.{SHORT[a]}.{SHORT[b]}', float(z['atlas_nn'][ia, ib]), pct=True, tier='P',
                 source=f'{src[p]}:atlas_nn[{a}, {b}] (endpoints)')
            fact(f'atlasx.{p}.{SHORT[a]}.{SHORT[b]}', float(z['atlas_nn'][ia, ib] - z['atlas_nn_exp'][ia, ib]), pct=True,
                 tier='P', source=f'{src[p]}:atlas_nn - atlas_nn_exp')

    # ------------------------------------------------ probe sensitivity (rank agreement at each prespecified site)
    rho = {}
    for f_, members in (('r50', R50[:6]), ('vit', VIT[:4])):
        P = list(itertools.combinations(members, 2))
        fact(f'rho.{f_}.pairs', len(P), tier='R', source='unordered pairs of trained core checkpoints in the family')
        for s in SITES[f_]:
            x = np.array([C['c10up'].pair('primary', a, b, [s])[0] for a, b in P])
            y = np.array([C['inval'].pair('primary', a, b, [s])[0] for a, b in P])
            r = float(spearmanr(x, y).statistic)
            rho[(f_, s)] = (x, y, r)
            fact(f'rho.{f_}.{s}', r, 2, tier='P', source=f'Spearman of primary_nn over {len(P)} pairs, c10up against inval')
        rs = [rho[(f_, s)][2] for s in SITES[f_]]
        fact(f'rho.{f_}.min', min(rs), 2, tier='P', source='min over the prespecified sites')
        fact(f'rho.{f_}.max', max(rs), 2, tier='P', source='max over the prespecified sites')

    # ------------------------------------------------ rule sensitivity
    for p in PROBES:
        for a, b in (('r50-sup-tv1', 'r50-sup-tv2'), ('r50-sup-tv1', 'r50-dino'), ('r50-dino', 'r50-swav')):
            for s in RULE_SITES['chanmean']:
                fact(f'rule.{p}.chanmean.{SHORT[a]}.{SHORT[b]}.{s}', float(C[p].pair('chanmean', a, b, [s])[0]), pct=True,
                     tier='P', source=f'{src[p]}:chanmean_nn')
        for a, b in (('vitb-sup-deit', 'vitb-sup-augreg'), ('vitb-sup-deit', 'vitb-dino')):
            for s in RULE_SITES['meanpatch']:
                fact(f'rule.{p}.meanpatch.{SHORT[a]}.{SHORT[b]}.{s}', float(C[p].pair('meanpatch', a, b, [s])[0]),
                     pct=True, tier='P', source=f'{src[p]}:meanpatch_nn')

    # ------------------------------------------------ CKA (supporting)
    for p in PROBES:
        for a, b, f_ in (('r50-sup-tv1', 'r50-sup-tv2', 'r50'), ('r50-sup-tv1', 'r50-dino', 'r50'),
                         ('vitb-sup-deit', 'vitb-dino', 'vit'), ('vitb-sup-deit', 'vitb-mae', 'vit'),
                         ('vitb-sup-deit', 'vitb-init', 'vit'), ('r50-sup-tv1', 'r50-init', 'r50')):
            last = SITES[f_][-1]
            for key in ('cka', 'cka_within', 'cka_perm'):
                fact(f'{key}.{p}.{SHORT[a]}.{SHORT[b]}.{last}', float(C[p].pair('primary', a, b, [last], key)[0]), 2,
                     tier='P', source=f'{src[p]}:primary_{key}')

    for p in PROBES:
        fact(f'ckamp.{p}.deit.mae.b6', float(C[p].pair('meanpatch', 'vitb-sup-deit', 'vitb-mae', ['b6'], 'cka')[0]), 2,
             tier='P', source=f'{src[p]}:meanpatch_cka')
        fact(f'cka.{p}.deit.mae.b6', float(C[p].pair('primary', 'vitb-sup-deit', 'vitb-mae', ['b6'], 'cka')[0]), 2,
             tier='P', source=f'{src[p]}:primary_cka')

    # ------------------------------------------------ scores (loader manifest)
    gaps = []
    for net in R50 + VIT + OTHER + EXTRA:
        row = manifest[net]
        meas, pub = row.get('score_measured'), row.get('score_published') or {}
        if meas:
            require(meas['label'] == 'ImageNet-1k validation, 256 px mirror' and meas['images'] == 50000, f'{net}: score record')
            fact(f'score.{SHORT[net]}.top1', float(meas['top1']), 1, tier='S', source=f'{XP}/pre_manifest.json:{net}.score_measured.top1')
            gaps.append(float(meas['published']) - float(meas['top1']))
        if pub.get('value') is not None:
            fact(f'score.{SHORT[net]}.pub', float(pub['value']), 1, tier='S', source=f'{XP}/pre_manifest.json:{net}.score_published.value')
    fact('score.gap.min', min(gaps), 1, tier='S', source='published minus measured top-1, min over measured networks')
    fact('score.gap.max', max(gaps), 1, tier='S', source='published minus measured top-1, max over measured networks')
    fact('score.measured.n', len(gaps), tier='S', source='networks with a mirror measurement')

    # ------------------------------------------------ worked example and figure 5: neighbours at `out`
    knn_out = {}
    for net in VIT[:4]:
        key = f'{XP}/embed/{net}/c10up/knn.npy'
        k = np.load(inputs.file(key)).astype(np.int64)
        with np.load(inputs.file(f'{XP}/embed/{net}/c10up/meta.npz'), allow_pickle=False) as m:
            require([str(s) for s in m['sites']] == list(CHAIN['vit']) and np.array_equal(m['ids'], c10_idx), f'{net}: meta')
        knn_out[net] = k[CHAIN['vit'].index('out')]
    examples = [int(np.flatnonzero(c10_y == c)[0]) for c in EXAMPLE_CLASSES]
    for c, i in zip(EXAMPLE_CLASSES, examples):
        ref = set(knn_out['vitb-sup-deit'][i].tolist())
        fact(f'ex5.{CLASSES[c]}.pos', i, tier='R', source=f'{XP}/probes.npz:c10_y; first probe position of class {c}')
        for net in VIT[:4]:
            nb = knn_out[net][i]
            fact(f'ex5.{CLASSES[c]}.{SHORT[net]}.same', int((c10_y[nb] == c).sum()), tier='R',
                 source=f'{XP}/embed/{net}/c10up/knn.npy at out; neighbours with the image\'s label')
            if net != 'vitb-sup-deit':
                fact(f'ex5.{CLASSES[c]}.{SHORT[net]}.shared', len(ref & set(nb.tolist())), tier='R',
                     source=f'{XP}/embed/{net}/c10up/knn.npy and vitb-sup-deit at out; shared neighbours')

    # ------------------------------------------------ figures
    with tempfile.TemporaryDirectory() as tmp:
        figs = Figs(out, tmp)
        draw_curves(figs, C)
        draw_readout(figs, C)
        draw_neighbours(figs, images, c10_y, knn_out, examples)
        draw_atlas(figs, atlas)
        draw_probe_sensitivity(figs, rho)
        draw_rules(figs, C)
        draw_cka(figs, C)
        draw_embedding(figs, inputs, c10_y)
        draw_upsample(figs, images, examples[1])
        draw_thumb(figs, C)

    # ------------------------------------------------ published with the entry: the inval synsets and ordered ids
    inv = probes_rec['inval']
    out.chart('inval', dict(synsets=inv['synsets'], wnids=inv['wnids'], names=inv['names'],
                            ids=C['inval'].z['ids'].tolist(), labels=C['inval'].z['labels'].tolist(),
                            source='benjamin-paine/imagenet-1k-256x256 validation rows (row i = ILSVRC2012_val_{i+1:08d}), '
                                   'centre crop 224'))
    fact('inval.first_names', '; '.join(n.split(',')[0] for n in inv['names'][:40]), tier='S',
         source=f'{XP}/pre/probes/probes.json:inval.names')

    def token(name):
        return f'{{{{fact:x.{ID}.{name}}}}}'

    card = dict(
        answer='Late in a ResNet-50, the three published label-free checkpoints share more of each other\'s nearest '
               'neighbours than any other pairs do. In a ViT-B, DINO stays about as close to a supervised network as '
               'another supervised recipe; MAE\'s class token does not.',
        numbers=[f'{token("grp.nn.inval.lf_lf.pool.lo")}–{token("grp.nn.inval.lf_lf.pool.hi")} neighbours shared, on average, by two '
                 f'label-free ResNet-50s at pool (supervised × label-free: {token("grp.nn.inval.sup_lf.pool.lo")}–'
                 f'{token("grp.nn.inval.sup_lf.pool.hi")}; ImageNet images)',
                 f'{token("nn.inval.deit.vdino.out")} DINO × DeiT at the ViT output, against '
                 f'{token("nn.inval.deit.augreg.out")} for two supervised ViTs',
                 f'{token("nn.inval.deit.mae.out")} MAE × DeiT at the output (untrained ViT: {token("nn.inval.deit.vinit.out")})',
                 f'{token("read.inval.vdino.out")} vs {token("read.inval.mae.out")} of neighbours share the class: '
                 f'ViT DINO vs MAE, last site'])
    thumb_file = out.fig_path('thumb')
    if thumb_file.exists():
        card['thumb'] = f'assets/fig/{thumb_file.name}'
    out.chart('card', card)
    out.chart('figsizes', {k: list(v) for k, v in figs.sizes.items() if k != 'thumb'})
    frag = ROOT / f'site/content/experiments/{ID}.html'
    if frag.exists():
        import re
        text = ' '.join([frag.read_text(), (ROOT / 'site/content/experiments/_lede.html').read_text(),
                         card['answer'], *card['numbers']])
        used = set(re.findall(r'\{\{fact:x\.' + re.escape(ID) + r'\.([a-z0-9_.]+)\}\}', text))
        missing = used - out.facts.keys()
        require(not missing, f'page uses unknown facts: {sorted(missing)}')
        out.facts = {k: v for k, v in out.facts.items() if k in used}
    out.write()
    print(f'{len(out.facts)} facts, {len(figs.sizes)} figures')


# ---------------------------------------------------------------- drawing
def margins(family):
    return (46, 50 if family == 'r50' else 40, 8, 8)


def curve_panel(figs, name, C, family, anchor, others, minus=False, ylim=(0, .9)):
    fig, ax = figs.canvas(*PANEL, margins(family))
    site_axis(ax, family)
    pct_axis(ax, *ylim, label='shared − class-only' if minus else 'neighbours shared')
    chain = CHAIN[family]
    x = np.arange(len(chain))
    if minus:
        ax.axhline(0, color=MUTE, lw=1, ls=(0, (4, 3)), zorder=3)
        ax.text(-.2, .012, 'class-only expectation', ha='left', va='bottom', fontsize=9, color=MUTE, zorder=6)
    else:
        ax.axhline(C.z['chance'], **CHANCE_KW, zorder=3)
        ax.text(-.2, C.z['chance'] + .012, 'random neighbours', ha='left', va='bottom', fontsize=9, color=MUTE, zorder=6)
    for o in others:
        rule, net = ('meanpatch', 'vitb-mae') if o == 'vitb-mae/meanpatch' else ('primary', o)
        y = C.pair(rule, anchor, net, chain)
        if minus:
            y = y - C.pair(rule, anchor, net, chain, 'nn_exp')
        ax.plot(x, y, **STYLE[o], zorder=4 + (o in ('r50-dino', 'vitb-dino', 'vitb-mae')))
    return figs.save(fig, name)


def draw_curves(figs, C):
    specs = {
        'r50_tv1': ('r50', 'r50-sup-tv1', ('r50-sup-tv2', 'r50-sup-a1', 'r50-dino', 'r50-swav', 'r50-vicreg', 'r50-init')),
        'r50_tv2': ('r50', 'r50-sup-tv2', ('r50-sup-tv1', 'r50-sup-a1', 'r50-dino', 'r50-swav', 'r50-vicreg', 'r50-init')),
        'r50_dino': ('r50', 'r50-dino', ('r50-sup-tv1', 'r50-sup-tv2', 'r50-sup-a1', 'r50-swav', 'r50-vicreg')),
        'vit_deit': ('vit', 'vitb-sup-deit', ('vitb-sup-augreg', 'vitb-dino', 'vitb-mae', 'vitb-mae/meanpatch', 'vitb-init')),
        'vit_dino': ('vit', 'vitb-dino', ('vitb-sup-deit', 'vitb-sup-augreg', 'vitb-mae', 'vitb-mae/meanpatch', 'vitb-init')),
        'other_deit': ('vit', 'vitb-sup-deit', ('vitb-dino', 'vitb-dinov2', 'vitb-dinov3', 'vitb-clip')),
    }
    for key, (family, anchor, others) in specs.items():
        for p in PROBES:
            curve_panel(figs, f'{key}_{p}', C[p], family, anchor, others)
            curve_panel(figs, f'{key}_{p}_x', C[p], family, anchor, others, minus=True)


def draw_readout(figs, C):
    for family, nets in (('r50', R50), ('vit', (*VIT, 'vitb-mae/meanpatch'))):
        for p in PROBES:
            fig, ax = figs.canvas(*PANEL, margins(family))
            site_axis(ax, family)
            pct_axis(ax, 0, 1, 'same label')
            chain = CHAIN[family]
            ch = float(C[p].z['readout_chance'])
            ax.axhline(ch, **CHANCE_KW, zorder=3)
            for n in nets:
                rule, net = ('meanpatch', 'vitb-mae') if n == 'vitb-mae/meanpatch' else ('primary', n)
                ax.plot(np.arange(len(chain)), C[p].readout(rule, net, chain), **STYLE[n],
                        zorder=4 + (n in ('r50-dino', 'vitb-dino', 'vitb-mae')))
            figs.save(fig, f'read_{family}_{p}')


def tile(img, size):
    return Image.fromarray(img.transpose(1, 2, 0)).resize((size, size), Image.NEAREST)


def draw_neighbours(figs, images, labels, knn_out, examples):
    """For each example image: the image, then one row per network of its 15 nearest neighbours at `out` (2x px).
    Ring: also among DeiT's 15; grey bar under a tile: a different label."""
    font = ImageFont.truetype(str(figs.ttf), 30)
    bold = ImageFont.truetype(str(figs.ttf), 30)
    T, gap, left = 44, 4, 170
    nets = VIT[:4]
    names = {'vitb-sup-deit': 'DeiT', 'vitb-sup-augreg': 'AugReg', 'vitb-dino': 'DINO', 'vitb-mae': 'MAE'}
    for c, i in zip(EXAMPLE_CLASSES, examples):
        W = left + K * (T + gap)
        H = len(nets) * (T + 14 + gap) + 8
        im = Image.new('RGBA', (W, H), (255, 255, 255, 0))
        d = ImageDraw.Draw(im)
        ref = set(knn_out['vitb-sup-deit'][i].tolist())
        for r, net in enumerate(nets):
            y = r * (T + 14 + gap) + 4
            d.text((0, y + T / 2), names[net], font=bold if net == 'vitb-sup-deit' else font, fill=INK, anchor='lm')
            for j, nb in enumerate(knn_out[net][i]):
                x = left + j * (T + gap)
                im.paste(tile(images[nb], T), (x, y))
                if net != 'vitb-sup-deit' and int(nb) in ref:
                    d.rectangle([x - 3, y - 3, x + T + 2, y + T + 2], outline=PALETTE['accent'], width=3)
                if labels[nb] != labels[i]:
                    d.rectangle([x, y + T + 3, x + T - 1, y + T + 8], fill='#9a9aa0')
        figs.image(im, f'nb_{CLASSES[c]}')
        q = tile(images[i], 96)
        figs.image(q.convert('RGBA'), f'nb_{CLASSES[c]}_query')


def draw_atlas(figs, atlas):
    for p in PROBES:
        A, E = atlas[p]
        n = len(ROSTER)
        fig, ax = figs.canvas(660, 640, (150, 132, 70, 8))
        M = A.copy()
        np.fill_diagonal(M, np.nan)
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list('seq', PALETTE['sequential'])
        cmap.set_bad('#ffffff')
        imh = ax.imshow(M, cmap=cmap, vmin=0, vmax=.8, interpolation='nearest')
        labels = [ATLAS_LABEL[x] for x in ROSTER]
        ax.set_xticks(range(n), labels, rotation=90, fontsize=10.5)
        ax.set_yticks(range(n), labels, fontsize=10.5)
        ax.tick_params(length=0)
        for b in (len(R50), len(R50) + len(VIT), len(R50) + len(VIT) + len(OTHER)):
            ax.axhline(b - .5, color=INK, lw=.8)
            ax.axvline(b - .5, color=INK, lw=.8)
        for a in FOUR:
            ia = ROSTER.index(a)
            for b in FOUR:
                ib = ROSTER.index(b)
                if ia != ib:
                    ax.add_patch(plt.Rectangle((ib - .5, ia - .5), 1, 1, fill=False, ec=PALETTE['accent'], lw=1.4))
        for s in ax.spines.values():
            s.set_visible(False)
        cax = fig.add_axes([(660 - 52) / 660, 132 / 640, 12 / 660, 240 / 640])
        cb = fig.colorbar(imh, cax=cax)
        cb.set_ticks([0, .2, .4, .6, .8], labels=['0%', '20%', '40%', '60%', '80%'])
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=10, length=2)
        figs.save(fig, f'atlas_{p}')


def draw_probe_sensitivity(figs, rho):
    shades = PALETTE['ordinal'][1:7]
    for f_ in ('r50', 'vit'):
        fig, ax = figs.canvas(300, 280, (52, 44, 10, 10))
        for j, s in enumerate(SITES[f_]):
            x, y, r = rho[(f_, s)]
            ax.scatter(x, y, s=18, color=shades[j], edgecolor='white', lw=.4, zorder=4, label=s)
        ax.plot([0, 1], [0, 1], color=MUTE, lw=.8, ls=(0, (4, 3)), zorder=2)
        ax.set_xlim(0, .9)
        ax.set_ylim(0, .9)
        t = [0, .2, .4, .6, .8]
        ax.set_xticks(t, [f'{v:.0%}' for v in t])
        ax.set_yticks(t, [f'{v:.0%}' for v in t])
        ax.set_xlabel('shared on upsampled CIFAR-10')
        ax.set_ylabel('shared on ImageNet validation')
        ax.grid(color=GRID, lw=.5, zorder=0)
        ax.legend(loc='lower right', fontsize=8.5, frameon=False, handletextpad=.1, borderaxespad=.2, ncol=2,
                  columnspacing=.6, title='site', title_fontsize=8.5)
        figs.save(fig, f'probe_{f_}')


def draw_rules(figs, C):
    specs = {'r50': ('chanmean', 'r50-sup-tv1', ('r50-sup-tv2', 'r50-sup-a1', 'r50-dino', 'r50-swav', 'r50-vicreg')),
             'vit': ('meanpatch', 'vitb-sup-deit', ('vitb-sup-augreg', 'vitb-dino', 'vitb-mae'))}
    for f_, (rule, anchor, others) in specs.items():
        S = RULE_SITES[rule]
        for p in PROBES:
            fig, ax = figs.canvas(*PANEL, (46, 40, 8, 8))
            x = np.arange(len(S))
            ax.set_xlim(-.3, len(S) - .7)
            ax.set_xticks(x, S)
            ax.set_xlabel('site')
            pct_axis(ax, 0, .9)
            for o in others:
                st = STYLE[o]
                ax.plot(x, C[p].pair('primary', anchor, o, S), color=st['color'], lw=1.6, marker='o', ms=3.5, zorder=4)
                ax.plot(x, C[p].pair(rule, anchor, o, S), color=st['color'], lw=1.3, ls=(0, (3, 2)), marker='o', ms=3.5,
                        mfc='white', zorder=4)
            figs.save(fig, f'rule_{f_}_{p}')


def draw_cka(figs, C):
    specs = {'r50': ('r50-sup-tv1', ('r50-sup-tv2', 'r50-sup-a1', 'r50-dino', 'r50-swav', 'r50-vicreg', 'r50-init')),
             'r50tv2': ('r50-sup-tv2', ('r50-sup-tv1', 'r50-sup-a1', 'r50-dino', 'r50-swav', 'r50-vicreg', 'r50-init')),
             'vit': ('vitb-sup-deit', ('vitb-sup-augreg', 'vitb-dino', 'vitb-mae', 'vitb-mae/meanpatch', 'vitb-init')),
             'vitdino': ('vitb-dino', ('vitb-sup-deit', 'vitb-sup-augreg', 'vitb-mae', 'vitb-mae/meanpatch', 'vitb-init'))}
    for key, (anchor, others) in specs.items():
        f_ = 'r50' if key.startswith('r50') else 'vit'
        chain = CHAIN[f_]
        x = np.arange(len(chain))
        for p in PROBES:
            fig, ax = figs.canvas(*PANEL, margins(f_))
            site_axis(ax, f_)
            ax.set_ylim(0, 1.02)
            ax.set_yticks([0, .25, .5, .75, 1], ['0', '0.25', '0.5', '0.75', '1'])
            ax.set_ylabel('linear CKA')
            ax.grid(axis='y', color=GRID, lw=.6, zorder=0)
            prim = [o for o in others if '/' not in o]
            w = np.array([C[p].pair('primary', anchor, o, chain, 'cka_within') for o in prim])
            q = np.array([C[p].pair('primary', anchor, o, chain, 'cka_perm') for o in prim])
            ax.fill_between(x, w.min(0), w.max(0), color='#d3d2cc', alpha=.8, lw=0, zorder=1)
            ax.fill_between(x, q.min(0), q.max(0), color='#ecebe6', alpha=1, lw=0, zorder=1)
            for o in others:
                rule, net = ('meanpatch', 'vitb-mae') if o == 'vitb-mae/meanpatch' else ('primary', o)
                ax.plot(x, C[p].pair(rule, anchor, net, chain, 'cka'), **STYLE[o], zorder=4)
            figs.save(fig, f'cka_{key}_{p}')


def draw_embedding(figs, inputs, labels):
    """Viewer-style picture of each network's own through-depth modes: the first 8 joint modes, each site divided
    by its Frobenius norm, projected on the two leading axes of all sites pooled (fixed through depth); no rotation
    between networks."""
    cols = PALETTE['classes']
    for net in ('vitb-sup-deit', 'vitb-dino', 'vitb-mae'):
        key = f'{XP}/embed/{net}/c10up/op_knn15_free.npz'
        with np.load(inputs.file(key), allow_pickle=False) as z:
            sites = [str(s) for s in z['sites']]
            y = np.asarray(z['vecs'][:, :, :8], np.float64)
        y /= np.linalg.norm(y, axis=(1, 2), keepdims=True)
        flat = y.reshape(-1, 8)
        w, V = np.linalg.eigh(flat.T @ flat)
        ax2 = V[:, ::-1][:, :2]
        ax2 *= np.sign(ax2[np.argmax(np.abs(ax2), 0), range(2)])
        xy = y @ ax2
        for s in EMB_SITES:      # each panel zoomed to its own extent (the scale differs between panels)
            fig, ax = figs.canvas(220, 220, (6, 6, 6, 6))
            P = xy[sites.index(s)]
            P = P - np.median(P, 0)
            lim = np.percentile(np.abs(P), 99.5) * 1.08
            order = np.random.default_rng(0).permutation(len(P))
            ax.scatter(P[order, 0], P[order, 1], s=4, c=[cols[c] for c in labels[order]], lw=0, alpha=.85)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            figs.save(fig, f'emb_{SHORT[net]}_{s}')


def draw_upsample(figs, images, i):
    img = Image.fromarray(images[i].transpose(1, 2, 0))
    figs.image(img.resize((128, 128), Image.NEAREST).convert('RGBA'), 'up_32')
    figs.image(img.resize((224, 224), Image.BICUBIC).resize((128, 128), Image.LANCZOS).convert('RGBA'), 'up_224')


def draw_thumb(figs, C):
    """Card thumbnail (400 x 200 CSS px, white): the ResNet-50s against DINO on ImageNet images, the figure that
    shows the late grouping by training kind."""
    fig, ax = figs.canvas(400, 200, (10, 10, 10, 10))
    chain = CHAIN['r50']
    x = np.arange(len(chain))
    for i, (a, b) in enumerate(STAGES):
        if i % 2 == 1:
            ax.axvspan(chain.index(a) - .5, chain.index(b) + .5, color='#f1f0eb', zorder=0, lw=0)
    for o in ('r50-sup-tv1', 'r50-sup-tv2', 'r50-sup-a1', 'r50-swav', 'r50-vicreg'):
        st = STYLE[o]
        ax.plot(x, C['inval'].pair('primary', 'r50-dino', o, chain), color=st['color'], lw=st['lw'] * 1.6, zorder=3)
    ax.set_xlim(-.4, len(chain) - .6)
    ax.set_ylim(.1, .9)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    figs.save(fig, 'thumb', background='white')


if __name__ == '__main__':
    main()
