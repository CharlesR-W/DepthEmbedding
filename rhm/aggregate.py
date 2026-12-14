"""Collect one tag's parts (rhm/out/<tag>/) into rhm/out/<tag>/summary.json, and print the main tables.

    uv run --with numpy python rhm/aggregate.py <tag> [an-dir]

rhm/results/<tag>_page.json   the small tracked extract the site's `planted` report is generated from (see `page`)
summary.json
  runs[run]      cfg, P, pstar, converged, seconds, curve: step, epoch, train_loss, train_err, test_err, sens[site][depth]
  an[run][probe][step]   the analysis part (analyse.analyse output) minus the long arrays
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = 'knn15_c1_own_hidden'
HEAD = 'K24_k32'            # the headline pairs readout, fixed before the full run: the mainline K = 24, k = 32


def load(tag, an='an'):
    d = HERE / 'out' / tag
    runs = {f.stem: json.loads(f.read_text()) for f in sorted((d / 'runs').glob('*.json'))}
    parts = {}
    for f in sorted((d / an).glob('*/*.json')):
        r = json.loads(f.read_text())
        for s in r['slate'].values():
            s.pop('vals', None)
        parts.setdefault(r['run'], {}).setdefault(r['probe'], {})[int(r['step'])] = r
    return runs, parts


def fmt(m):
    return '  '.join('[' + ' '.join(f'{x:5.2f}' for x in row) + ']' for row in m)


def _pairs(sl, keys):
    return {k: {q: sl['pairs'][k][q] for q in ('child', 'ami', 'ncl', 'churn')} for k in keys if k in sl['pairs']}


def _setting(sl, full=False):
    """One setting of one analysis part, cut down to what the page plots.  full: every (K, k) readout, not only HEAD."""
    if 'error' in sl:
        return dict(setting=sl.get('setting'), error=sl['error'])
    keys = [k for k in sl['pairs'] if '_s0_' not in k] + [HEAD.replace('_k', '_s0_k')] if full else [HEAD]
    out = dict(setting=sl['setting'], tstar=sl['tstar'], t=sl['t'], resid=sl['resid'], site_index=sl['site_index'],
               pairs=_pairs(sl, keys))
    if full:
        out.update(slice={k: v['child'] for k, v in sl['slice'].items()}, own={k: v['child'] for k, v in sl['own'].items()},
                   own_k={k: v['child'] for k, v in sl['own_k'].items() if '_s0' not in k},
                   cka=sl['cka'], cka_res=sl['cka_res'], perp=sl['perp'], sinkhorn_err=sl['sinkhorn_err'])
    else:
        out.update(slice={'K24': sl['slice']['K24']['child']})
    return out


def _part(r, full_default=False):
    b = r['base']
    base = dict(act=b['act']['child'], act_k={k: v['child'] for k, v in b['act_k'].items()}, cka_act=b['cka_act'],
                cka_act_res=b['cka_act_res'], cka_cos=b['cka_cos'], ties15=b['ties15'], ref_ami=b['ref_ami'],
                ref_cka=b['ref_cka'], cka_sites=b['cka_sites'])
    return dict(n=r['n'], ngroups=r['ngroups'], sites=r['sites'], probe_in_train=r.get('probe_in_train'), base=base,
                slate={k: _setting(v, full_default and k == MAIN) for k, v in r['slate'].items()})


def page(runs, parts):
    """The extract the site report reads: training curves of every run; for the time-axis run the headline readout at
    every saved step and the whole settings sweep at the last step; the other probe sets and the other networks."""
    out = dict(head=HEAD, main=MAIN, runs={}, time={}, end={}, probes={}, finals={})
    for name, r in runs.items():
        out['runs'][name] = dict(cfg=r['cfg'], P=r['P'], P0=r['pstar'], pmax=r['pmax'], stop=r['stop'], sites=r['sites'],
                                 seconds=r['seconds'], steps_per_epoch=r['steps_per_epoch'],
                                 curve=[{k: c[k] for k in ('step', 'train_loss', 'train_err', 'test_err', 'sens')} for c in r['curve']])
    for run, probes in parts.items():
        role = runs[run]['cfg']['role']
        for probe, steps in probes.items():
            last = max(steps)
            if role == 'time' and probe == 'n4416':
                out['time'] = dict(run=run, probe=probe, steps=sorted(steps), slate=[], act=[], ncl=[], churn=[], tstar=[])
                for st in sorted(steps):
                    sl, pr = steps[st]['slate'][MAIN], steps[st]['slate'][MAIN]['pairs'][HEAD]
                    out['time']['slate'].append(pr['child']); out['time']['ncl'].append(pr['ncl'])
                    out['time']['churn'].append(pr['churn']); out['time']['tstar'].append(sl['tstar'])
                    out['time']['act'].append([steps[st]['base']['act']['child'][i] for i in sl['site_index']])
                out['end'] = dict(run=run, probe=probe, step=last, **_part(steps[last], full_default=True))
                out['start'] = dict(run=run, probe=probe, step=min(steps), **_part(steps[min(steps)]))
            elif role == 'time':
                out['probes'][probe] = {str(st): _part(steps[st]) for st in sorted(steps)}
            else:
                out['finals'][run] = dict(probe=probe, step=last, **_part(steps[last]))
    return out


def main():
    tag = sys.argv[1]
    an = sys.argv[2] if len(sys.argv) > 2 else 'an'
    runs, parts = load(tag, an)
    for name, r in runs.items():
        c = r['curve'][-1]
        print(f"{name}: P/P0={r['P'] / r['pstar']:.3g} steps={c['step']} converged={r['converged']} train={c['train_loss']:.1e} "
              f"test_err={c['test_err']:.3f} {r['seconds']:.0f}s")
    for run, probes in parts.items():
        for probe, steps in probes.items():
            print(f'\n== {run}  probe {probe}  ({len(steps)} steps)  [site][depth], sites = layers then logits')
            for step in sorted(steps):
                r = steps[step]
                sl = r['slate'].get(MAIN, {})
                if 'error' in sl or not sl:
                    print(f'  step {step}: default setting failed: {sl.get("error")}')
                    continue
                idx = sl['site_index']
                pr = sl['pairs'][HEAD]
                act = [r['base']['act']['child'][i] for i in idx]
                print(f"  step {step:6d} t*={sl['tstar']:.3g} n_cl={pr['ncl']} {sl['seconds']:.0f}s/{r['seconds']:.0f}s in_train={r.get('probe_in_train')}")
                print(f"     child  pairs {HEAD}: {fmt(pr['child'])}")
                print(f"     child  slice K24     : {fmt(sl['slice']['K24']['child'])}")
                print(f"     child  own   K24     : {fmt(sl['own']['K24']['child'])}")
                print(f"     child  act (oracle k): {fmt(act)}")
    out = HERE / 'out' / tag / 'summary.json'
    out.write_text(json.dumps(dict(runs=runs, an=parts)))
    print('\nwrote', out, f'{out.stat().st_size / 1e6:.1f} MB')
    res = HERE / 'results' / f'{tag}_page.json'
    res.parent.mkdir(exist_ok=True)
    res.write_text(json.dumps(page(runs, parts), indent=None, separators=(',', ':')) + '\n')
    print('wrote', res, f'{res.stat().st_size / 1e3:.0f} kB')


if __name__ == '__main__':
    main()
