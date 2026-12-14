"""Draft figures (matplotlib PNG) from rhm/out/<tag>/summary.json, for checking the plots before the report is built.

    uv run --with numpy --with matplotlib python rhm/draft_figs.py <tag> <run> [probe]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
MAIN, HEAD = 'knn15_c1_own_hidden', 'K24_k32'
DCOL = ['#c44e52', '#4c72b0', '#55a868', '#8172b2']


def methods(r, score='child'):
    """{name: [site][depth]} for the hidden layers + logits of one analysis part."""
    sl = r['slate'][MAIN]
    idx = sl['site_index']
    return {
        f'SLaTE clusters (K=24, k=32)': sl['pairs'][HEAD][score],
        'SLaTE coordinates, k-means per layer (oracle k)': sl['slice']['K24'][score],
        "layer's own graph, k-means (oracle k)": sl['own']['K24'][score],
        'activations, k-means (oracle k)': [r['base']['act'][score][i] for i in idx],
    }


def main():
    tag, run = sys.argv[1], sys.argv[2]
    S = json.loads((HERE / 'out' / tag / 'summary.json').read_text())
    R = S['runs'][run]
    probe = sys.argv[3] if len(sys.argv) > 3 else next(iter(S['an'][run]))
    parts = {int(k): v for k, v in S['an'][run][probe].items()}
    steps = [s for s in sorted(parts) if 'error' not in parts[s]['slate'][MAIN]]
    first = parts[steps[0]]
    sites = [first['sites'][i] for i in first['slate'][MAIN]['site_index']]
    nd = len(first['ngroups'])
    out = HERE / 'out' / tag / 'draft'
    out.mkdir(exist_ok=True)
    xs = np.array([max(s, .5) for s in steps])

    # 1. through training: one column per planted depth, one row per method; lines = sites
    M = {s: methods(parts[s]) for s in steps}
    names = list(M[steps[0]])
    fig, ax = plt.subplots(len(names) + 1, nd, figsize=(4.2 * nd, 2.3 * (len(names) + 1)), sharex=True)
    cur = R['curve']
    cx = [max(c['step'], .5) for c in cur]
    scol = plt.cm.viridis(np.linspace(0, .9, len(sites)))
    for d in range(nd):
        a = ax[0, d]
        a.plot(cx, [c['test_err'] for c in cur], 'k-', lw=1.5, label='test error')
        for j, i in enumerate(first['slate'][MAIN]['site_index']):
            if d < len(cur[0]['sens'][0]):
                a.plot(cx, [c['sens'][i][d] for c in cur], color=scol[j], lw=1, label=f'sensitivity S, {sites[j]}')
        a.set_title(f"planted depth {d}: {first['ngroups'][d]} groups", fontsize=10)
        a.set_ylim(-.05, 1.15)
        if d == 0:
            a.set_ylabel('network', fontsize=8); a.legend(fontsize=6, loc='lower left')
        for k, nm in enumerate(names):
            a = ax[k + 1, d]
            for j, st in enumerate(sites):
                a.plot(xs, [M[s][nm][j][d] for s in steps], color=scol[j], lw=1.4, marker='.', ms=3, label=st)
            a.set_ylim(-.05, 1.05); a.axhline(0, color='0.6', lw=.5)
            if d == 0:
                a.set_ylabel(nm.replace(', ', ',\n').replace(' (', '\n('), fontsize=7)
            if k == 0 and d == 0:
                a.legend(fontsize=6)
    for a in ax[-1]:
        a.set_xscale('log'); a.set_xlabel('training step (step 0 drawn at 0.5)')
    fig.suptitle(f'{run}, probe {probe}: within-parent AMI with the planted partition', fontsize=10)
    fig.tight_layout(); fig.savefig(out / f'time_{probe}.png', dpi=110); plt.close(fig)

    # 2. end of training: site x depth for every method
    last = parts[steps[-1]]
    for score in ('child', 'ami'):
        Mm = methods(last, score)
        fig, ax = plt.subplots(1, len(Mm), figsize=(3.2 * len(Mm), 2.6))
        for a, (nm, m) in zip(ax, Mm.items()):
            m = np.array(m)
            a.imshow(m.T, vmin=0, vmax=1, cmap='viridis', aspect='auto', origin='lower')
            for (i, j), v in np.ndenumerate(m):
                a.text(i, j, f'{v:.2f}', ha='center', va='center', color='w' if v < .6 else 'k', fontsize=8)
            a.set_xticks(range(len(sites))); a.set_xticklabels(sites, fontsize=7)
            a.set_yticks(range(nd)); a.set_yticklabels([f'depth {d}' for d in range(nd)], fontsize=7)
            a.set_title(nm, fontsize=7)
        fig.suptitle(f'end of training (step {steps[-1]}): {"within-parent AMI" if score == "child" else "AMI"}', fontsize=9)
        fig.tight_layout(); fig.savefig(out / f'end_{score}_{probe}.png', dpi=110); plt.close(fig)

    # 3. equal number of clusters: score vs clusters realised at the site, end of training
    sl = last['slate'][MAIN]
    idx = sl['site_index']
    fig, ax = plt.subplots(nd, len(sites), figsize=(3 * len(sites), 2.2 * nd), sharex=True, sharey=True)
    for d in range(nd):
        for j, st in enumerate(sites):
            a = ax[d, j]
            for K, c in ((24, '#c44e52'), (64, '#dd8452'), (192, '#ccb974')):
                pts = sorted((v['ncl'][j], v['child'][j][d]) for key, v in sl['pairs'].items()
                             if key.startswith(f'K{K}_k'))
                if pts:
                    a.plot(*zip(*pts), color=c, marker='o', ms=3, label=f'SLaTE clusters, K={K}')
            ks = sorted(int(k[1:]) for k in last['base']['act_k'])
            a.plot(ks, [last['base']['act_k'][f'k{k}']['child'][idx[j]][d] for k in ks], 'k-', marker='.', label='activations k-means')
            a.plot(ks, [sl['own_k'][f'K24_k{k}']['child'][j][d] for k in ks], color='#4c72b0', marker='.', label="layer's own graph, K=24")
            a.axvline(last['ngroups'][d], color='0.6', lw=.6, ls=':')
            a.set_xscale('log')
            if d == 0:
                a.set_title(st, fontsize=9)
            if j == 0:
                a.set_ylabel(f'depth {d}\nwithin-parent AMI', fontsize=8)
            if d == nd - 1:
                a.set_xlabel('clusters at this layer', fontsize=8)
    ax[0, 0].legend(fontsize=5)
    fig.tight_layout(); fig.savefig(out / f'equal_k_{probe}.png', dpi=110); plt.close(fig)

    # 4. settings at every fully swept step: child score per depth, at the layer where activations k-means is best
    full = [s for s in steps if len(parts[s]['slate']) > 6]
    if full:
        fig, ax = plt.subplots(1, len(full), figsize=(4.6 * len(full), 5.2), sharey=True)
        ax = np.atleast_1d(ax)
        for a, s in zip(ax, full):
            r = parts[s]
            rows = [(nm, v) for nm, v in r['slate'].items()]
            for y, (nm, v) in enumerate(rows):
                if 'error' in v:
                    a.text(0.02, y, 'failed', fontsize=6, va='center'); continue
                for d in range(nd):
                    for key, mk in ((HEAD, 'o'),):
                        best = max(v['pairs'][key]['child'][j][d] for j in range(len(v['site_index'])))
                        a.plot(best, y, mk, color=DCOL[d], ms=5)
                    best = max(v['slice']['K24']['child'][j][d] for j in range(len(v['site_index'])))
                    a.plot(best, y, 's', color=DCOL[d], ms=5, mfc='none')
            a.set_yticks(range(len(rows))); a.set_yticklabels([nm for nm, _ in rows], fontsize=7)
            a.set_xlim(-.05, 1.05); a.set_title(f'step {s}', fontsize=9)
            a.set_xlabel('within-parent AMI, best layer\n(filled: clusters K24 k32; open: per-layer k-means on coordinates)', fontsize=7)
        fig.tight_layout(); fig.savefig(out / f'settings_{probe}.png', dpi=110); plt.close(fig)
    print('wrote', sorted(p.name for p in out.glob(f'*{probe}.png')))


if __name__ == '__main__':
    main()
