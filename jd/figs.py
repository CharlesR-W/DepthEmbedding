"""Figures for the joint-diagonalisation comparison, from jd/out/jd.npz. Writes jd/fig/*.png.

    uv run --with numpy --with matplotlib python jd/figs.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / 'jd/fig'
PAL = json.loads((ROOT / 'site/palette.json').read_text())
CLS = PAL['classes']
LAYERS = ['stem', 'b1', 'b2', 'b3', 'b4', 'b5', 'b6', 'b7', 'b8', 'b9', 'pool', 'logits']
C = dict(supra='#c2410c', jd='#2a78d6', mean='#7a8b12', own='#6b6b70')
NAME = dict(supra='supra-Laplacian (t = t*)', jd='joint diagonalisation', mean='mean Laplacian', own="layer's own eigenvectors")
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#8a8a8e', 'axes.labelcolor': '#16161a', 'xtick.color': '#55555a', 'ytick.color': '#55555a',
                     'figure.facecolor': 'white', 'savefig.dpi': 170, 'savefig.bbox': 'tight'})


def layer_axis(ax, every=1):
    ax.set_xticks(range(0, 12, every)); ax.set_xticklabels(LAYERS[::every], rotation=45 if every == 1 else 0, ha='right' if every == 1 else 'center')
    ax.set_xlabel('layer')


def scatter_fig(z, a, b, name):
    """Rows: supra slices, joint-diagonalisation coordinates with layer l's weights. Columns: layers."""
    cols = [0, 2, 4, 6, 8, 9, 11]
    g, v, d, lab = z['g'], z['v_jd'], z['d_jd'], z['labels']
    col = np.array(CLS)[lab]
    rng = np.random.default_rng(0); order = rng.permutation(len(lab))
    fig, axs = plt.subplots(2, len(cols), figsize=(15.5, 4.9), gridspec_kw=dict(wspace=.06, hspace=.14))
    lim_s = np.percentile(np.abs(g[:, :, [a, b]]), 99.9) * 1.05
    w = np.exp(-(d[:, [a, b]] - d[:, [a, b]].min(0)))                     # relative heat weight of the two modes at each layer
    lim_j = np.percentile(np.abs(v[:, [a, b]]), 99.9) * 1.05
    for j, l in enumerate(cols):
        for r, (xy, lim) in enumerate(((g[l][:, [a, b]], lim_s), (v[:, [a, b]] * w[l], lim_j))):
            ax = axs[r, j]
            ax.scatter(xy[order, 0], xy[order, 1], s=2.2, c=col[order], lw=0, alpha=.8, rasterized=True)
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal')
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_color('#d8d7d2')
            if r == 0:
                ax.set_title(LAYERS[l], fontsize=11)
    axs[0, 0].set_ylabel(f'supra-Laplacian\nslice of modes {a + 1}, {b + 1}', fontsize=10.5, color=C['supra'])
    axs[1, 0].set_ylabel(f'joint diagonalisation\nmodes {a + 1}, {b + 1} × layer weight', fontsize=10.5, color=C['jd'])
    hs = [plt.Line2D([], [], marker='o', ls='', color=CLS[i], ms=5) for i in range(10)]
    fig.legend(hs, ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"], loc='lower center', ncol=10, frameon=False,
               fontsize=9, handletextpad=.1, columnspacing=1.1, bbox_to_anchor=(.5, -.03))
    fig.savefig(FIG / name); plt.close(fig)


def heat_fig(z):
    """Where each mode lives in depth: supra slice mass; Dirichlet energy of each mode at each layer for both."""
    kk = 16
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 3.9), gridspec_kw=dict(wspace=.28))
    seq = ListedColormap(PAL['sequential'])
    seq = matplotlib.colors.LinearSegmentedColormap.from_list('seq', ['#ffffff'] + PAL['sequential'][1:])
    im = axs[0].imshow(z['weight'][:, :kk].T, aspect='auto', cmap=seq, vmin=0, vmax=min(6, z['weight'][:, :kk].max()))
    axs[0].set_title('supra-Laplacian: mass of each mode per layer\n$L\\,\\|f_{k,l}\\|^2$  (1 = spread evenly)', fontsize=10.5, color=C['supra'])
    plt.colorbar(im, ax=axs[0], fraction=.04, pad=.02)
    vmax = float(max(z['ray_supra'][:, :kk].max(), z['ray_jd'][:, :kk].max()))
    for ax, key, nm in ((axs[1], 'ray_supra', 'supra'), (axs[2], 'ray_jd', 'jd')):
        im = ax.imshow(z[key][:, :kk].T, aspect='auto', cmap='magma_r', vmin=0, vmax=vmax)
        ttl = ('supra-Laplacian: Dirichlet energy of the unit slice\n$\\hat f_{k,l}^{\\top}(I-M_l)\\hat f_{k,l}$' if nm == 'supra'
               else 'joint diagonalisation: diagonal entry\n$v_k^{\\top}(I-M_l)\\,v_k$  (mass is even by construction)')
        ax.set_title(ttl, fontsize=10.5, color=C[nm])
        plt.colorbar(im, ax=ax, fraction=.04, pad=.02)
    for ax in axs:
        layer_axis(ax); ax.set_yticks(range(0, kk, 3)); ax.set_yticklabels(range(1, kk + 1, 3)); ax.set_ylabel('mode k')
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.savefig(FIG / 'modes_by_layer.png'); plt.close(fig)


def lap(z, key):
    """K x K Laplacian of each layer in an orthonormal frame, in units of that layer's scale c_l."""
    m = z[key]
    return (np.eye(m.shape[1])[None] - m) / z['c'][:, None, None]


def offshare(a):
    tot = (a ** 2).sum((1, 2))
    return (tot - (np.diagonal(a, axis1=1, axis2=2) ** 2).sum(1)) / tot


def frame_fig(z, info):
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 3.9), gridspec_kw=dict(wspace=.3))
    x = np.arange(12)
    for nm in ('supra', 'jd', 'mean'):
        st = z[f'stat16_{nm}']
        axs[0].plot(x, st[:, 1], color=C[nm], lw=2.2, marker='o', ms=4, label=NAME[nm])
        axs[1].plot(x, st[:, 0] / z['stat16_own'][:, 0], color=C[nm], lw=2.2, marker='o', ms=4)
    axs[0].axhline(1, color=C['own'], lw=1, ls=':'); axs[0].text(0, 1.02, "layer's own eigenvectors = 1", fontsize=8.5, color=C['own'])
    axs[0].axhline(16 / 1999, color=C['own'], lw=1, ls=':'); axs[0].text(11, 16 / 1999 + .02, 'random', ha='right', fontsize=8.5, color=C['own'])
    axs[0].set_ylim(0, 1.1); axs[0].set_ylabel("overlap with the span of layer l's own\nfirst 16 eigenvectors,  tr($P P_l$)/16")
    axs[1].axhline(1, color=C['own'], lw=1, ls=':'); axs[1].text(0, 1.03, 'minimum (Ky Fan) = 1', fontsize=8.5, color=C['own'])
    axs[1].set_ylim(.9, None); axs[1].set_ylabel('Dirichlet energy of the 16 vectors at layer l,\ntr($F^{\\top}(I-M_l)F$) / minimum')
    sp = np.load(ROOT / 'jd/out/spec.npz')
    for nm in ('supra', 'jd', 'mean'):
        axs[2].plot(x, sp[nm].sum(1).mean(1), color=C[nm], lw=2.2, marker='o', ms=4)
    axs[2].set_ylim(0, 1.1); axs[2].axhline(48 / 1999, color=C['own'], lw=1, ls=':'); axs[2].text(11, 48 / 1999 + .02, 'random', ha='right', fontsize=8.5, color=C['own'])
    axs[2].set_ylabel("share of each vector inside layer l's own\nfirst 48 eigenvectors, mean of 16")
    for ax in axs:
        layer_axis(ax)
    fig.legend(*axs[0].get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(.5, 1.04))
    fig.savefig(FIG / 'fit_by_layer.png'); plt.close(fig)


def matrix_fig(z):
    """Squared overlap of each vector with layer l's own eigenvectors: a diagonal streak means layer l's own modes are reproduced."""
    cols = [0, 2, 4, 6, 8, 9, 11]
    sp = np.load(ROOT / 'jd/out/spec.npz')
    seq = matplotlib.colors.LinearSegmentedColormap.from_list('seq', ['#ffffff'] + PAL['sequential'][1:])
    fig, axs = plt.subplots(2, len(cols), figsize=(15.5, 6.6), gridspec_kw=dict(wspace=.1, hspace=.12))
    for r, nm in enumerate(('supra', 'jd')):
        for ax, l in zip(axs[r], cols):
            a = sp[nm][l][:32]
            im = ax.imshow(a, cmap=seq, vmin=0, vmax=.6, aspect='auto')
            ax.set_xticks([]); ax.set_yticks([])
            ax.text(.97, .04, f'{100 * sp[nm][l][:16].sum(0).mean():.0f}% in own 1-16', transform=ax.transAxes, ha='right', fontsize=8.5, color='#55555a')
            for s_ in ax.spines.values():
                s_.set_visible(True); s_.set_color('#d8d7d2')
            if r == 0:
                ax.set_title(LAYERS[l], fontsize=11)
            if r == 1:
                ax.set_xlabel('vector k = 1..16', fontsize=9)
    axs[0, 0].set_ylabel("supra-Laplacian slices\nown eigenvector j = 1..32", color=C['supra'], fontsize=10.5)
    axs[1, 0].set_ylabel("joint diagonalisation\nown eigenvector j = 1..32", color=C['jd'], fontsize=10.5)
    cb = fig.colorbar(im, ax=axs, fraction=.012, pad=.012); cb.set_label('$\\langle u_{l,j},\\,v_k\\rangle^2$')
    fig.savefig(FIG / 'matrices.png'); plt.close(fig)


def cluster_fig(z, info):
    a = info['ari']
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 3.9), gridspec_kw=dict(wspace=.3))
    x = np.arange(12)
    ax = axs[0]
    ax.plot(x, a['supra_vs_own'], color=C['supra'], lw=2.2, marker='o', ms=4, label='supra-Laplacian, layer l')
    ax.plot(x, a['jd_vs_own'], color=C['jd'], lw=2.2, marker='o', ms=4, label='joint diagonalisation (one partition)')
    ax.set_ylabel("adjusted Rand index with clusters from\nlayer l's own eigenvectors")
    ax = axs[1]
    ax.plot(x, a['supra_vs_class'], color=C['supra'], lw=2.2, marker='o', ms=4); ax.plot(x, [a['jd_vs_class']] * 12, color=C['jd'], lw=2.2, marker='o', ms=4)
    ax.plot(x, a['own_vs_class'], color=C['own'], lw=1.6, ls='--', marker='o', ms=3, label="layer l's own eigenvectors")
    ax.set_ylabel('adjusted Rand index with the class labels')
    ax = axs[2]
    ax.plot(x, a['supra_vs_jd'], color='#16161a', lw=2.2, marker='o', ms=4)
    ax.set_ylabel('adjusted Rand index, supra-Laplacian\nclusters at layer l vs joint-diagonalisation clusters')
    for ax in axs:
        layer_axis(ax); ax.set_ylim(0, 1)
    hs = [h for ax in axs[:2] for h in ax.get_legend_handles_labels()[0]]; ls = [t for ax in axs[:2] for t in ax.get_legend_handles_labels()[1]]
    fig.legend(hs, ls, loc='upper center', ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(.5, 1.04))
    fig.savefig(FIG / 'clusters.png'); plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    z = dict(np.load(ROOT / 'jd/out/jd.npz'))
    info = json.loads((ROOT / 'jd/out/jd.json').read_text())
    scatter_fig(z, 0, 1, 'scatter_12.png'); scatter_fig(z, 2, 3, 'scatter_34.png')
    heat_fig(z); frame_fig(z, info); matrix_fig(z); cluster_fig(z, info)
    print('const share of supra modes 1-8:', np.round(z['const_share'][:8], 2))
    print('Laplacian off share jd', np.round(offshare(lap(z, 'mat_jd')), 2), 'mean', np.round(offshare(lap(z, 'mat_mean')), 2))
    for nm in ('supra', 'jd', 'mean'):
        print(nm, 'overlap16', np.round(z[f'stat16_{nm}'][:, 1], 2), 'energy/min', np.round(z[f'stat16_{nm}'][:, 0] / z['stat16_own'][:, 0], 2))


if __name__ == '__main__':
    main()
