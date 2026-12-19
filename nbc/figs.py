"""Figures for nbc/ (reads nbc/out/scores.npz, sub.npz).   uv run --with numpy --with scipy --with matplotlib python nbc/figs.py"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parent / 'out'
z = np.load(OUT / 'scores.npz')
NETS, SITES = list(z['nets']), list(z['sites'])
L = len(SITES); d = np.arange(L)
XL = [str(i + 1) for i in range(10)] + ['pool', 'logit']
COL = dict(hard='#444444', row='#d1495b', glob='#2e86ab')
NAME = dict(hard='hard: uniform on the s nearest  (= |N_A ∩ N_B| / s)',
            row='soft, one width per image (perplexity s)',
            glob='soft, one width per layer (mean entropy log s)')
PAIR = {1: 'second CIFAR-10 seed', 3: 'CIFAR-100 network', 2: 'ImageNet-32 network', 4: 'SVHN network', 5: 'untrained network'}


def depth():
    fig, axs = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
    for r, b in enumerate((1, 3)):
        for c, s in enumerate((15, 50, 150)):
            ax = axs[r, c]
            for rule in ('hard', 'row', 'glob'):
                k = f'{rule}{s}'
                ax.plot(d, z[f'{k}_all'][0, b, d, d], '-o', ms=3.5, color=COL[rule], label=NAME[rule] if (r, c) == (0, 0) else None)
                ax.plot(d, z[f'{k}_within'][0, b], '--', lw=1.2, color=COL[rule], alpha=.65)
            ax.set_title(f'B = {PAIR[b]} · neighbourhood size s = {s}', fontsize=10)
            ax.set_xticks(d); ax.set_xticklabels(XL, fontsize=8); ax.set_ylim(0, 1); ax.grid(alpha=.25)
    axs[0, 0].plot([], [], '--', color='#888', label='same, B’s images permuted within class (mean of 3 draws)')
    fig.legend(loc='lower center', ncol=2, fontsize=9, frameon=False)
    fig.suptitle('Neighbour overlap between two networks at the same layer: hard cutoff against soft (Bhattacharyya) weights\n'
                 'A = CIFAR-10 ResNet-20 (reference); 2,000 CIFAR-10 test images; one line = one pair of networks', fontsize=11)
    fig.supxlabel('layer ℓ (ResNet-20: stem and residual blocks = 1–10, pooled, logits)', y=.085, fontsize=10)
    fig.supylabel('neighbour overlap: mean over images i of  Σ_j √( p_A(i,j) · p_B(i,j) )', fontsize=10)
    fig.tight_layout(rect=(0, .09, 1, .94))
    fig.savefig(OUT / 'depth.png', dpi=140); plt.close(fig)


def hard_vs_soft():
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    iu = np.triu_indices(len(NETS), 1)
    out = {}
    for ax, s in zip(axs, (15, 50, 150)):
        h = z[f'hard{s}_all'][:, :, d, d][iu].ravel()
        for rule in ('row', 'glob'):
            v = z[f'{rule}{s}_all'][:, :, d, d][iu].ravel()
            out[f'{rule}{s}'] = float(spearmanr(h, v)[0])
            ax.scatter(h, v, s=9, color=COL[rule], alpha=.7, label=f'{NAME[rule]}: Spearman ρ = {out[f"{rule}{s}"]:.3f}')
        ax.plot([0, 1], [0, 1], color='#999', lw=1); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=.25)
        ax.set_title(f's = {s}', fontsize=10); ax.legend(fontsize=7.5, loc='lower right', frameon=False)
        ax.set_xlabel('hard overlap |N_A ∩ N_B| / s')
    axs[0].set_ylabel('soft overlap Σ_j √(p_A p_B)')
    fig.suptitle('Soft against hard neighbour overlap: one dot = one pair of networks at one layer (15 pairs × 12 layers)', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(OUT / 'hard_vs_soft.png', dpi=140); plt.close(fig)
    return out


if __name__ == '__main__':
    depth()
    print(hard_vs_soft())
