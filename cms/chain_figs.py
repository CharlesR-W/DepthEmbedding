"""Render the five all-pairs figures after running chain.py.

uv run --no-project --with numpy --with scipy --with matplotlib --with pillow python cms/chain_figs.py
Optional arguments: static, global, local.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

import figs
from figs import COL, MUTE, STYLE, net_legend, plt
from lib import NETS, OUT, SITES, labels

TITLES = {
    'global': 'All-pairs transfer with one variance budget across the ten layers',
    'local': 'All-pairs transfer with each coordinate standardized at every layer',
}


def load_frames(method):
    key = {'global': 'F_global', 'local': 'X_local'}[method]
    frames = []
    for net in NETS:
        with np.load(OUT / f'chain_{net}.npz') as data:
            frames.append(data[key])
    return np.stack(frames)


def gif(method):
    # Adapt the shared renderer's fixed data source, title and filenames.
    # Its 99.5th-percentile zoom clips up to 23 of the 2,000 points here.
    # Use the full range with the same margin, shared across all six panels.
    for net in NETS:
        np.testing.assert_array_equal(labels(net), labels())
    plot_np = Mock(wraps=np, percentile=lambda values, percentile: np.max(values))
    with TemporaryDirectory(dir=OUT, prefix='chain_') as tmp:
        with (patch.object(figs, 'frames_of', load_frames),
              patch.object(figs, 'np', plot_np),
              patch.dict(figs.CONS, TITLES), patch.object(figs, 'OUT', Path(tmp))):
            figs.gif(method)
        path = OUT / f'chain_{method}.gif'
        (Path(tmp) / f'gif_{method}.gif').replace(path)
    print('wrote', path)


def lines(ax, report, field, ticks):
    x = np.arange(len(ticks))
    for net in NETS:
        style = {'lw': 2.2, **STYLE.get(net, {})}
        ax.plot(x, report['networks'][net][field], color=COL[net], marker='o', ms=4, **style)
    ax.set_xticks(x, ticks, fontsize=11)


def save(fig, name, keys=NETS):
    net_legend(fig, keys, fontsize=11.5)
    fig.tight_layout(rect=(0, .075, 1, .98), w_pad=2.5)
    path = OUT / f'chain_{name}.png'
    fig.savefig(path)
    plt.close(fig)
    print('wrote', path)


def distances(report):
    fig, axs = plt.subplots(1, 2, sharey=True, figsize=(16, 6.2), dpi=100)
    x = np.arange(len(SITES))
    for ax, method, title in zip(axs, ('global', 'local'),
                                 ('One global variance budget', 'Standardized at every layer')):
        figs.dist_lines(ax, report['distances'][method], x)
        ax.set(title=title, xlabel='layer', ylim=(0, 1.02))
        ax.set_xticks(x, SITES)
    axs[0].set_ylabel(figs.DLABEL)
    fig.suptitle('Distance from the CIFAR-10 reference in the all-pairs transfer embedding\n'
                 r'$P_A=AA^\top$ and $P_B=BB^\top$ for layer coordinates scaled to unit Frobenius norm'
                 r'  ·  $K=16$  ·  0 means identical image Gram matrices', fontsize=13.5)
    save(fig, 'dist', NETS[1:] + ['shuffled'])


def mass(report):
    fig, ax = plt.subplots(figsize=(16, 6.2), dpi=100)
    lines(ax, report, 'global_mass', SITES)
    ax.axhline(1 / len(SITES), color=MUTE, ls='--', lw=1.3)
    ax.text(.985, 1 / len(SITES), r'even share $1/L$', ha='right', va='bottom',
            transform=ax.get_yaxis_transform(), fontsize=11, color=MUTE,
            bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1})
    ax.set_ylim(bottom=0)
    ax.set_xlabel('layer')
    ax.set_ylabel('fraction of total squared norm\n' + r'$m_i=\Vert F_i\Vert_F^2/K$')
    fig.suptitle('Where the global all-pairs embedding places its variance in six ResNet-20s\n'
                 r'The $K=16$ coordinates share one budget across the ten layers'
                 r'  ·  $\sum_i m_i=1$ for each network', fontsize=13.5)
    save(fig, 'mass')


def change(report):
    fig, (left, right) = plt.subplots(1, 2, figsize=(16, 6.7), dpi=100)
    for ax, field in zip((left, right), ('delta', 'q')):
        lines(ax, report, field, report['links'])
        ax.set_xlabel('consecutive layers')
        ax.tick_params(axis='x', labelrotation=25)
    left.set_title('How far the same images move')
    left.set_ylim(bottom=0)
    left.set_ylabel('normalized squared coordinate change\n'
                    r'$\delta_i=\Vert X_{i+1}-X_i\Vert_F^2/(2K)$')
    right.set_title('How well neighboring scores predict one another')
    right.set_ylabel('mean fitted correlation along the walk\n'
                     r'$q_i=\mathrm{tr}(X_i^\top S_i S_{i+1} X_{i+1})/K$')
    fig.suptitle('Same-image movement and walk correlation in six ResNet-20s with locally standardized all-pairs fits\n'
                 r'$X_i$ has $K=16$ orthonormal columns at every layer'
                 r'  ·  $S_i=M_i^{1/2}$ for the lazy image walk $M_i$', fontsize=13.5)
    save(fig, 'change')


if __name__ == '__main__':
    for action in sys.argv[1:] or ['static', 'global', 'local']:
        if action == 'static':
            data = json.loads((OUT / 'chain_results.json').read_text())
            distances(data)
            # Differentiate the three neutral colors when both seeds are shown.
            with patch.dict(STYLE, {'c10-s1': dict(lw=1.7, ls='--'),
                                    'init-s0': dict(lw=2.2, ls=':')}):
                mass(data)
                change(data)
        elif action in TITLES:
            gif(action)
        else:
            raise SystemExit(f'Unknown action {action}')
