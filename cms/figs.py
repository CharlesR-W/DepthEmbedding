"""Figures from cms/out/*.npz.  python cms/figs.py [gif] [static]"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import NETS, OUT, REF, ROOT, SITES, labels, layer_unit, rotate_to  # noqa: E402

PAL = json.loads((ROOT / 'site/palette.json').read_text())
CLS = PAL['classes']
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
FG, MUTE = '#16161a', '#6b6b70'
NAME = {'c10-s0': 'CIFAR-10 (reference)', 'c10-s1': 'CIFAR-10, other seed', 'in32-s0': 'ImageNet',
        'c100-s0': 'CIFAR-100', 'svhn-s0': 'SVHN digits', 'init-s0': 'untrained', 'shuffled': 'images shuffled (control)'}
COL = {'c10-s0': FG, 'c10-s1': '#3f3e3b', 'in32-s0': '#3fb3e8', 'c100-s0': '#b07cf0', 'svhn-s0': '#e34948',
       'init-s0': MUTE, 'shuffled': MUTE}
STYLE = {'c10-s1': dict(lw=1.4, alpha=.8), 'init-s0': dict(lw=1.6), 'shuffled': dict(lw=1.6, ls='--')}
DLABEL = 'spectral projector distance from the CIFAR-10 network\n$D_l = |P_A - P_B|_F^2\\,/\\,(|P_A|_F^2 + |P_B|_F^2)$'
CONS = {'e0': 'Supra-Laplacian at $t = t^*$ (the talk\'s embedding)',
        'e3a': 'Transfer-operator chain, literal ($A_{l,l+1} = M_l$)',
        'e3b': 'Transfer-operator chain, symmetric ($A_{l+1,l} = M_{l+1}^{1/2} M_l^{1/2}$)'}

plt.rcParams.update({'font.size': 12, 'axes.edgecolor': '#9a9a9e', 'axes.labelcolor': FG, 'text.color': FG,
                     'xtick.color': FG, 'ytick.color': FG, 'axes.titlesize': 13, 'axes.grid': True,
                     'grid.color': '#e4e3de', 'grid.linewidth': .8, 'axes.axisbelow': True,
                     'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'axes.spines.top': False,
                     'axes.spines.right': False})


def class_legend(fig, y=0.01):
    h = [Line2D([], [], marker='o', ls='', color=c, ms=7) for c in CLS]
    fig.legend(h, CLASSES, loc='lower center', ncol=10, frameon=False, bbox_to_anchor=(.5, y),
               title='dots = the 2,000 probe images, coloured by CIFAR-10 class', fontsize=11, title_fontsize=11)


def net_legend(fig, keys, y=0.0, **kw):
    h = [Line2D([], [], color=COL[k], marker='o', ms=5, **{a: b for a, b in STYLE.get(k, {}).items() if a != 'alpha'},
                **({} if k == 'shuffled' else {})) for k in keys]
    fig.legend(h, [NAME[k] for k in keys], loc='lower center', ncol=len(keys), frameon=False, bbox_to_anchor=(.5, y), **kw)


def frames_of(kind):
    if kind == 'e0':
        z = np.load(OUT / 'e0.npz'); return np.stack([z[f'{n}__vecs'] for n in NETS])
    z = np.load(OUT / 'e3.npz'); return z[f'{kind[-1]}__frames'].astype(np.float64)


def rotated_2d(F):
    """F (6, L, N, K) raw slices -> (6, L, N, 2): coordinates 1-2 after one orthogonal rotation per network
    (over all layers) onto the reference; per-layer unit Frobenius, times sqrt(N)."""
    U = np.stack([layer_unit(f) for f in F])
    A = U[NETS.index(REF)]
    out = np.stack([(u @ rotate_to(A, u))[..., :2] for u in U])
    return out * np.sqrt(U.shape[2])


# ------------------------------------------------------------------ 1. GIFs

def gif(kind, sub=4):
    X = rotated_2d(frames_of(kind)); lab = labels(); col = np.array(CLS)[lab]
    L = X.shape[1]
    lim = np.array([np.percentile(np.abs(X[:, l]), 99.5) * 1.15 for l in range(L)])
    seq = []
    for l in range(L):
        seq.append((l, 0.0))
        if l < L - 1:
            seq += [(l, s / sub) for s in range(1, sub)]
    order = np.random.default_rng(0).permutation(X.shape[2])
    imgs, durs = [], []
    for l, s in seq:
        x = X[:, l] if s == 0 else (1 - s) * X[:, l] + s * X[:, l + 1]
        lm = lim[l] if s == 0 else (1 - s) * lim[l] + s * lim[l + 1]
        fig, axs = plt.subplots(2, 3, figsize=(16, 10.4), dpi=100)
        for i, (n, ax) in enumerate(zip(NETS, axs.flat)):
            ax.scatter(x[i, order, 0], x[i, order, 1], s=5, c=col[order], lw=0, alpha=.85)
            ax.set_xlim(-lm, lm); ax.set_ylim(-lm, lm); ax.set_aspect('equal')
            ax.set_title(NAME[n], color=COL[n], fontweight='bold')
            ax.set_xlabel('coordinate 1 (after rotation onto the reference)', fontsize=10)
            ax.set_ylabel('coordinate 2', fontsize=10)
            ax.tick_params(labelsize=9)
        name = SITES[l] if s == 0 else f'{SITES[l]} → {SITES[l + 1]}'
        fig.suptitle(f'{CONS[kind]}\nthe six ResNet-20s at layer  {name}', fontsize=15, fontweight='bold')
        fig.text(.5, .875, 'coordinates 1-2 of the K = 16 embedding at this layer; each network rotated by one orthogonal 16×16 matrix\n'
                 '(least squares over all layers) onto the CIFAR-10 network; one zoom per layer, shared by all panels',
                 ha='center', fontsize=11.5, color=MUTE)
        class_legend(fig)
        fig.tight_layout(rect=(0, .06, 1, .865))
        buf = io.BytesIO(); fig.savefig(buf, format='png'); plt.close(fig)
        im = Image.open(buf).convert('RGB')
        imgs.append(im.quantize(colors=128, method=Image.Quantize.MEDIANCUT)); durs.append(900 if s == 0 else 110)
        if l == 0 and s == 0:
            im.save(OUT / f'gif_{kind}_first.png')
    durs[-1] = 1800
    imgs[0].save(OUT / f'gif_{kind}.gif', save_all=True, append_images=imgs[1:], duration=durs, loop=0)
    print('wrote', OUT / f'gif_{kind}.gif')


# ------------------------------------------------------------------ 2. dist_layers

def dist_lines(ax, D, x):
    for k in NETS[1:] + ['shuffled']:
        st = dict(lw=2.2); st.update(STYLE.get(k, {}))
        ax.plot(x, D[k], color=COL[k], marker='o' if k != 'shuffled' else None, ms=4, **st)


def dist_layers():
    e0, e3 = np.load(OUT / 'e0.npz'), np.load(OUT / 'e3.npz')
    sets = {'e0': {k: e0[f'D__{k}'] for k in NETS[1:] + ['shuffled']},
            'e3a': {k: e3[f'D__a__{k}'] for k in NETS[1:] + ['shuffled']},
            'e3b': {k: e3[f'D__b__{k}'] for k in NETS[1:] + ['shuffled']}}
    fig, axs = plt.subplots(1, 3, figsize=(16, 6.2), dpi=100, sharey=True)
    x = np.arange(len(SITES))
    for ax, (kind, D) in zip(axs, sets.items()):
        dist_lines(ax, D, x)
        ax.set_title(CONS[kind], fontsize=12); ax.set_xticks(x, SITES); ax.set_xlabel('layer')
        ax.set_ylim(0, 1.02)
    axs[0].set_ylabel(DLABEL)
    fig.suptitle('How far each network\'s K = 16 embedding is from the CIFAR-10 network\'s, layer by layer, '
                 'under three through-depth constructions\n(0 = same 16-dimensional subspace of image functions; '
                 'about 1 = unrelated, as for images shuffled)', fontsize=13.5)
    net_legend(fig, NETS[1:] + ['shuffled'], fontsize=11.5)
    fig.tight_layout(rect=(0, .06, 1, 1)); fig.savefig(OUT / 'dist_layers.png'); plt.close(fig)


# ------------------------------------------------------------------ 3-5. weighted average

def avg_static():
    z = np.load(OUT / 'e1.npz'); lab = labels(); col = np.array(CLS)[lab]
    fig, axs = plt.subplots(2, 6, figsize=(16, 7.2), dpi=100)
    order = np.random.default_rng(0).permutation(len(lab))
    for r, tag in enumerate(('', 'u_')):
        P = np.stack([z[f'{n}__k16__{tag}Psi'].astype(np.float64)[None] for n in NETS])
        X = rotated_2d(P)[:, 0]
        lm = np.percentile(np.abs(X), 99.5) * 1.15
        for i, n in enumerate(NETS):
            ax = axs[r, i]
            ax.scatter(X[i, order, 0], X[i, order, 1], s=3, c=col[order], lw=0, alpha=.85)
            ax.set_xlim(-lm, lm); ax.set_ylim(-lm, lm); ax.set_aspect('equal'); ax.tick_params(labelsize=8)
            if r == 0:
                ax.set_title(NAME[n], color=COL[n], fontweight='bold', fontsize=11.5)
            ax.set_xlabel('coordinate 1', fontsize=9)
            if i == 0:
                ax.set_ylabel(('optimal weights $w^*$' if r == 0 else 'uniform weights $w_l = 1/10$') + '\ncoordinate 2', fontsize=10.5)
    fig.suptitle('Weighted average of the ten layer Laplacians, $\\sum_l w_l H_l$: one embedding per network '
                 '(the same at every layer), coordinates 1-2 of the K = 16 lowest eigenvectors\n'
                 'each network rotated by one orthogonal 16×16 matrix onto the CIFAR-10 network; '
                 '$H_l = L_l / $(mean of the first 16 nontrivial eigenvalues of $L_l$)', fontsize=12.5)
    class_legend(fig)
    fig.tight_layout(rect=(0, .1, 1, 1)); fig.savefig(OUT / 'avg_static.png'); plt.close(fig)


def avg_weights():
    z = np.load(OUT / 'e1.npz')
    fig, axs = plt.subplots(2, 6, figsize=(16, 7.4), dpi=100, sharey='row')
    x = np.arange(len(SITES))
    for i, n in enumerate(NETS):
        ax = axs[0, i]
        ax.bar(x - .2, z[f'{n}__k1__w'], .4, color='#9ec5f4', label='K = 1 (the paper)')
        ax.bar(x + .2, z[f'{n}__k16__w'], .4, color='#184f95', label='K = 16 (Ky Fan extension)')
        ax.set_title(NAME[n], color=COL[n], fontweight='bold', fontsize=11.5)
        ax.set_xticks(x, SITES, rotation=90, fontsize=9)
        ax = axs[1, i]
        ax.plot(x, z[f'{n}__k16__score'], color='#184f95', marker='o', ms=4, lw=2, label='optimal weights $w^*$')
        ax.plot(x, z[f'{n}__k16__u_score'], color='#eb6834', marker='s', ms=4, lw=2, label='uniform weights')
        ax.axhline(z[f'{n}__k16__lower'], color='#184f95', ls=':', lw=1.3)
        ax.set_xticks(x, SITES, rotation=90, fontsize=9); ax.set_ylim(bottom=1)
    axs[0, 0].set_ylabel('$w^*_l$ = optimal weight of layer $l$')
    axs[1, 0].set_ylabel('per-layer roughness of the frame\n$s_l = \\mathrm{tr}(\\Psi^T H_l \\Psi)/K$, K = 16\n(1 = as smooth as layer $l$\'s own best)')
    top = max(max(z[f'{n}__k16__score'].max(), z[f'{n}__k16__u_score'].max()) for n in NETS)
    axs[1, 0].set_ylim(1, top * 1.04)
    for ax in axs[1]:
        ax.set_xlabel('layer')
    axs[0, 5].legend(fontsize=9.5, loc='upper right', frameon=False)
    axs[1, 5].legend(fontsize=9.5, loc='upper left', frameon=False)
    fig.suptitle('Which layers the optimal weighted average leans on (top), and how rough its frame is at each layer (bottom)\n'
                 '$w^* = \\arg\\max_w$ (sum of the K lowest nontrivial eigenvalues of $\\sum_l w_l H_l$); '
                 'dotted = lower bound $F_K(w^*)/K$: the minimax equalises the roughest layers', fontsize=12.5)
    fig.tight_layout(); fig.savefig(OUT / 'avg_weights.png'); plt.close(fig)


def avg_dist():
    z, e0 = np.load(OUT / 'e1.npz'), np.load(OUT / 'e0.npz')
    keys = NETS[1:] + ['shuffled']
    fig, ax = plt.subplots(figsize=(16, 6), dpi=100)
    y = np.arange(len(keys))[::-1]
    for yy, k in zip(y, keys):
        ax.plot([0, 1], [yy, yy], color='#efeee9', lw=1, zorder=0)
        ax.scatter(z[f'D__k16__{k}'], yy, s=110, color=COL[k], zorder=3, label=None)
        ax.scatter(z[f'D__k16__u_{k}'], yy, s=110, facecolor='white', edgecolor=COL[k], lw=2, zorder=3)
        ax.scatter(e0[f'D__{k}'].mean(), yy, s=140, marker='|', color=COL[k], lw=2.5, zorder=3)
    ax.set_yticks(y, [NAME[k] for k in keys]); ax.set_xlim(0, 1.02)
    for t, c in zip(ax.get_yticklabels(), keys):
        t.set_color(COL[c])
    ax.set_xlabel('spectral projector distance from the CIFAR-10 network,  '
                  '$D = |P_A - P_B|_F^2 / (|P_A|_F^2 + |P_B|_F^2)$,  K = 16')
    h = [Line2D([], [], marker='o', ls='', color=FG, ms=10), Line2D([], [], marker='o', ls='', mfc='white', mec=FG, mew=2, ms=10),
         Line2D([], [], marker='|', ls='', color=FG, ms=12, mew=2.5)]
    ax.legend(h, ['weighted average, optimal weights $w^*$', 'weighted average, uniform weights',
                  'supra-Laplacian at $t^*$ (the talk), mean of $D_l$ over layers'], loc='upper center', bbox_to_anchor=(.45, -.14),
              ncol=3, frameon=False, fontsize=11.5)
    ax.set_title('Weighted-average embedding (one per network): distance of each network from the CIFAR-10 network', fontsize=13.5)
    fig.tight_layout(); fig.savefig(OUT / 'avg_dist.png'); plt.close(fig)


# ------------------------------------------------------------------ 6. coupling

def coupling():
    z = np.load(OUT / 'e2.npz'); m = z['mult']
    fig = plt.figure(figsize=(16, 10), dpi=100)
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.35], hspace=.42)
    for i, n in enumerate(NETS):
        ax = fig.add_subplot(gs[0, i])
        ax.plot(m, z[f'{n}__A'], color='#184f95', marker='o', ms=3.5, lw=2, label='A(t): within-layer roughness')
        ax.plot(m, z[f'{n}__B'], color='#eb6834', marker='s', ms=3.5, lw=2, label='B(t): between-layer change')
        ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.axvline(1, color=MUTE, ls=':', lw=1.2)
        ax.set_title(NAME[n], color=COL[n], fontweight='bold', fontsize=11.5); ax.set_xlabel('$t / t^*$', fontsize=10)
        ax.tick_params(labelsize=8.5)
        if i == 0:
            ax.set_ylabel('energy of the K = 16 frame F\n$A = \\mathrm{tr}(F^T \\mathrm{blockdiag}(H_l) F)$\n'
                          '$B = \\mathrm{tr}(F^T (D_{path} \\otimes I) F)$', fontsize=10)
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .935), ncol=2,
               frameon=False, fontsize=11)
    ax = fig.add_subplot(gs[1, 1:5])
    for k in NETS[1:] + ['shuffled']:
        st = dict(lw=2.2); st.update(STYLE.get(k, {}))
        ax.plot(m, z[f'D__{k}'].mean(1), color=COL[k], marker='o' if k != 'shuffled' else None, ms=4, label=NAME[k], **st)
    ax.set_xscale('log', base=2); ax.axvline(1, color=MUTE, ls=':', lw=1.2)
    ax.text(1.05, .02, '$t^*$ (the talk)', color=MUTE, fontsize=10)
    ax.set_ylim(0, 1.02); ax.set_xlabel('coupling relative to each network\'s own balance point, $t / t^*$ (log scale)')
    ax.set_ylabel('mean over the 10 layers of\n' + DLABEL, fontsize=11)
    ax.legend(fontsize=10, loc='center left', bbox_to_anchor=(1.01, .5), frameon=False)
    fig.suptitle('Supra-Laplacian $L_t = \\mathrm{blockdiag}(L_l/c_l) + t\\,(D_{path} \\otimes I)$ along the coupling $t$: '
                 'the energy trade-off (top) and whether the talk\'s distance chart depends on $t$ (bottom)', fontsize=13)
    fig.savefig(OUT / 'coupling.png', bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    args = sys.argv[1:] or ['static']
    for a in args:
        if a.startswith('gif'):
            for k in (a.split(':')[1:] or ('e0', 'e3a', 'e3b')):
                gif(k)
        elif a == 'static':
            for f in (dist_layers, avg_static, avg_weights, avg_dist, coupling):
                try:
                    f(); print('wrote', f.__name__)
                except FileNotFoundError as e:
                    print('skip', f.__name__, e)
        else:
            globals()[a]()
