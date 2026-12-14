"""Three check-in figures from one time-axis run (seed 0), marked DRAFT.  uv run --with numpy --with matplotlib python rhm/draft_check.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUN, PROBE, MAIN, HEAD = 'v8m8nc8L3s2_P16384_w256_seed0', 'n4416', 'knn15_c1_own_hidden', 'K24_k32'
S = json.loads((HERE / 'out/main/summary.json').read_text())
R = S['runs'][RUN]
parts = {int(k): v for k, v in S['an'][RUN][PROBE].items()}
steps = sorted(parts)
sites = ['layer 1', 'layer 2', 'layer 3', 'logits']
DN = ['depth 0: class\n(8 groups)', 'depth 1\n(32 groups)', 'depth 2\n(128 groups)']
out = HERE / 'out/main/draft'
out.mkdir(exist_ok=True)
scol = plt.cm.viridis(np.linspace(0, .9, 4))
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})

# ---- A. through training
cur = R['curve']
cx = [max(c['step'], .5) for c in cur]
xs = [max(s, .5) for s in steps]
rows = [('network\ntest error; 1 − sensitivity S', None),
        ('SLaTE clusters\n(default; K = 24, k = 32)', lambda r: r['slate'][MAIN]['pairs'][HEAD]['child']),
        ('k-means on activations\n(per layer, k = planted)', lambda r: r['base']['act']['child'][1:])]
fig, ax = plt.subplots(3, 3, figsize=(11, 7.2), sharex=True, sharey=True)
for d in range(3):
    a = ax[0, d]
    a.plot(cx, [c['test_err'] for c in cur], 'k--', lw=1.4, label='test error')
    for j in range(4):
        a.plot(cx, [1 - c['sens'][j + 1][d] for c in cur], color=scol[j], lw=1.4, label=f'{sites[j]}')
    a.set_title(DN[d].replace('\n', ' '), fontsize=10)
    for k in (1, 2):
        f = rows[k][1]
        for j in range(4):
            ax[k, d].plot(xs, [f(parts[s])[j][d] for s in steps], color=scol[j], lw=1.5, marker='.', ms=3)
        ax[k, d].axhline(0, color='0.7', lw=.5)
for k in range(3):
    ax[k, 0].set_ylabel(rows[k][0] + ('\n' if k else '') + ('within-parent AMI' if k else ''), fontsize=8)
ax[0, 0].legend(fontsize=7, loc='upper left', frameon=False)
for a in ax[-1]:
    a.set_xscale('log'); a.set_xlabel('training step (step 0 drawn at 0.5)'); a.set_ylim(-.08, 1.08)
fig.suptitle('DRAFT · one seed · RHM (v = m = n_c = 8, L = 3), P = 4 n_c m^L · agreement with the planted partition through training', fontsize=10)
fig.tight_layout(); fig.savefig(out / 'check_A_time.png', dpi=115); plt.close(fig)

# ---- B. end of training: layer x depth
last = parts[steps[-1]]
sl = last['slate']
cols = [('network: 1 − S\n(group collapsed at this layer)', [[1 - x for x in row] for row in cur[-1]['sens'][1:]]),
        ('k-means on activations\n(k = planted)', last['base']['act']['child'][1:]),
        ('SLaTE clusters, default\n(15-NN, t = t*)', sl[MAIN]['pairs'][HEAD]['child']),
        ('SLaTE, weak coupling\n(t = 0.1 t*)', sl['knn15_c0.1_own_hidden']['pairs'][HEAD]['child']),
        ('SLaTE, 30-NN graph', sl['knn30_c1_own_hidden']['pairs'][HEAD]['child']),
        ('SLaTE default, layers\nshuffled independently', sl['control_permuted_t']['pairs'][HEAD]['child'])]
fig, ax = plt.subplots(1, len(cols), figsize=(2.75 * len(cols), 2.9))
for a, (nm, m) in zip(ax, cols):
    m = np.array(m)
    a.imshow(m.T, vmin=0, vmax=1, cmap='viridis', aspect='auto')
    for (i, j), v in np.ndenumerate(m):
        a.text(i, j, f'{v:.2f}', ha='center', va='center', color='w' if v < .6 else 'k', fontsize=8)
    a.set_xticks(range(4)); a.set_xticklabels(['L1', 'L2', 'L3', 'logits'], fontsize=8)
    a.set_yticks(range(3)); a.set_yticklabels(['class', 'depth 1', 'depth 2'] if a is ax[0] else [], fontsize=8)
    a.set_title(nm, fontsize=8)
fig.suptitle('DRAFT · one seed · end of training · within-parent AMI with each planted level, per layer (first panel: the network\'s own invariance)', fontsize=9)
fig.tight_layout(); fig.savefig(out / 'check_B_end.png', dpi=115); plt.close(fig)

# ---- C. which level the clusters follow, against k (default, layers 2 and logits) and the settings table
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1, 1.5]))
a = ax[0]
dcol = ['#c44e52', '#4c72b0', '#55a868']
for K, ls in ((24, '-'), (64, '--'), (192, ':')):
    ks = [8, 16, 32, 64, 128, 256]
    for d in range(3):
        a.plot(ks, [np.mean([sl[MAIN]['pairs'][f'K{K}_k{k}']['child'][j][d] for j in range(4)]) for k in ks], ls, color=dcol[d],
               marker='o', ms=3, label=f'{["class", "depth 1", "depth 2"][d]}, K = {K}')
a.set_xscale('log', base=2); a.set_xlabel('k, number of clusters asked for'); a.set_ylabel('within-parent AMI, mean over layers')
a.set_ylim(-.05, 1.05); a.legend(fontsize=6, ncol=3, frameon=False, loc='upper center'); a.set_title('default setting: k and K', fontsize=9)
a = ax[1]
names = {'knn15_c1_own_hidden': 'default', 'knn15_c0.01_own_hidden': 't = 0.01 t*', 'knn15_c0.1_own_hidden': 't = 0.1 t*',
         'knn15_c10_own_hidden': 't = 10 t*', 'knn15_c100_own_hidden': 't = 100 t*', 'knn5_c1_own_hidden': '5-NN',
         'knn30_c1_own_hidden': '30-NN', 'knn60_c1_own_hidden': '60-NN', 'ea15_c1_own_hidden': 'Gaussian, perplexity 15',
         'ea50_c1_own_hidden': 'Gaussian, perplexity 50', 'knn15_c1_none_hidden': 'no per-layer scale',
         'control_permuted_t': 'layers shuffled (control)'}
M = np.array([np.array(sl[k]['pairs'][HEAD]['child']).ravel() for k in names])
a.imshow(M, vmin=0, vmax=1, cmap='viridis', aspect='auto')
for (i, j), v in np.ndenumerate(M):
    a.text(j, i, f'{v:.1f}'.replace('0.', '.'), ha='center', va='center', color='w' if v < .6 else 'k', fontsize=7)
a.set_yticks(range(len(names))); a.set_yticklabels(list(names.values()), fontsize=8)
a.set_xticks(range(12)); a.set_xticklabels(['c', 'd1', 'd2'] * 4, fontsize=7)
for j, s in enumerate(['layer 1', 'layer 2', 'layer 3', 'logits']):
    a.text(1 + 3 * j, -1.0, s, ha='center', fontsize=8)
    if j:
        a.axvline(3 * j - .5, color='w', lw=2)
for sp in a.spines.values():
    sp.set_visible(False)
a.set_title('one setting changed at a time (K = 24, k = 32): within-parent AMI\n', fontsize=9)
fig.suptitle('DRAFT · one seed · end of training', fontsize=9)
fig.tight_layout(); fig.savefig(out / 'check_C_settings.png', dpi=115); plt.close(fig)
print('ok')
