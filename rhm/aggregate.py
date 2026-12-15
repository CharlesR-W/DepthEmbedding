"""Collect one tag's parts (rhm/out/<tag>/) into rhm/out/<tag>/summary.json, and print the main tables.

    uv run --with numpy python rhm/aggregate.py <tag> [an-dir]

rhm/results/<tag>_page.json   the small tracked extract the site's `planted` report is generated from (see `page`)
summary.json
  runs[run]      cfg, P, pstar, converged, seconds, curve: step, epoch, train_loss, train_err, test_err, sens[site][depth]
  an[run][probe][step]   the analysis part (analyse.analyse output) minus the long arrays
rhm/results/<tag>_page.json   time / end / start are keyed by seed; grid holds the replication (test error by grammar,
  P and seed, the threshold crossing P* per seed); probes (seed 0 only) holds the extra probe sets.
  avg[run][step]   the averaged-operator baseline (analyse.averaged): within-parent AMI [class, depth 1, depth 2] of the
                   block over all sites ('all') and of each adjacent pair ('win2'), read from the `avg` key of the parts or
                   from rhm/out/<tag>/an_avg/.
  pilot            if rhm/out/<tag>_pilot/runs exists: rows = last point of each pilot network (test error against P);
                   chance, thr = 0.1 × chance, pstar[seed] = threshold_crossing of that seed's rows.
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


AVG_KEEP = (HEAD, 'K64_k128')      # readouts of the averaged operator kept at every step; the end keeps every (K, k)


def _avg_block(b, full):
    keys = list(b['pairs']) if full else [k for k in AVG_KEEP if k in b['pairs']]
    return dict(sites=b['sites'], pairs={k: b['pairs'][k]['child'] for k in keys}, ncl={k: b['pairs'][k].get('ncl') for k in keys})


def load_avg(tag, parts):
    """run -> step -> raw `avg` dict, from the parts themselves or from rhm/out/<tag>/an_avg/ (probe n4416 only)."""
    out = {}
    for run, probes in parts.items():
        for st, r in probes.get('n4416', {}).items():
            if 'avg' in r:
                out.setdefault(run, {})[st] = r.pop('avg')
    for f in sorted((HERE / 'out' / tag / 'an_avg').glob('*/n4416_*.json')):
        r = json.loads(f.read_text())
        out.setdefault(r['run'], {})[int(r['step'])] = r['avg']
    return out


def avg_page(avg):
    res = {}
    for run, steps in avg.items():
        last = max(steps)
        res[run] = {str(st): dict(all=_avg_block(a['all'], st == last), win2=[_avg_block(w, st == last) for w in a['win2']])
                    for st, a in sorted(steps.items())}
    return res


def pilot(tag):
    d = HERE / 'out' / f'{tag}_pilot' / 'runs'
    rows = []
    for f in sorted(d.glob('*.json')):
        r = json.loads(f.read_text())
        c = r['curve'][-1]
        rows.append(dict(run=f.stem, P=r['P'], P0=r['pstar'], seed=r['cfg']['seed'], arch=r['cfg'].get('arch', 'cnn'),
                         depth=r['cfg'].get('depth'), err=c['test_err'], train_err=c['train_err'], step=c['step'], stop=r['stop'],
                         nc=r['cfg']['nc']))
    rows.sort(key=lambda x: (x['P'], x['seed']))
    if not rows:
        return {}
    chance = 1 - 1 / rows[0]['nc']
    pstar = {str(s): threshold_crossing([(x['P'], x['err']) for x in rows if x['seed'] == s], .1 * chance) for s in sorted({x['seed'] for x in rows})}
    return dict(rows=rows, chance=chance, thr=.1 * chance, pstar=pstar)


def fmt(m):
    return '  '.join('[' + ' '.join(f'{x:5.2f}' for x in row) + ']' for row in m)


def _pairs(sl, keys):
    return {k: {q: sl['pairs'][k][q] for q in ('child', 'ami', 'ncl', 'churn')} for k in keys if k in sl['pairs']}


def _setting(sl, full=False):
    """One setting of one analysis part, cut down to what the page plots.  full: every (K, k) readout, not only HEAD."""
    if 'error' in sl:
        return dict(setting=sl.get('setting'), error=sl['error'])
    keys = [k for k in sl['pairs'] if '_s0_' not in k] + [HEAD.replace('_k', '_s0_k')] if full else [HEAD, 'K64_k128']
    out = dict(setting=sl['setting'], tstar=sl['tstar'], t=sl['t'], resid=sl['resid'], site_index=sl['site_index'],
               pairs=_pairs(sl, keys), n_temporal=sl.get('n_temporal', {}).get('K24'))   # site-constant modes kept at K = 24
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


def gkey(c):
    return f"v{c['v']}m{c['m']}nc{c['nc']}L{c['L']}"


def threshold_crossing(pts, thr):
    """The paper's P* (Eq. 7) from a grid of (P, test error) of one seed: the first grid P with error below `thr`, and the
    crossing interpolated linearly in log P between it and the grid point before.  Returns dict(value, lo, hi, status):
    status 'crossed' (value set), 'below' (already below at the smallest P of the grid), 'above' (never below)."""
    pts = sorted(pts)
    i = next((j for j, (_, e) in enumerate(pts) if e < thr), None)
    if i is None:
        return dict(value=None, lo=pts[-1][0], hi=None, status='above')
    if i == 0:
        return dict(value=None, lo=None, hi=pts[0][0], status='below')
    (p0, e0), (p1, e1) = pts[i - 1], pts[i]
    f = (e0 - thr) / (e0 - e1)
    return dict(value=float(np.exp(np.log(p0) + f * (np.log(p1) - np.log(p0)))), lo=p0, hi=p1, status='crossed')


def grid(runs):
    """Replication of the paper's sample complexity: final test error of every network, by grammar, P and seed; P* per
    seed; the ratio P*/P0 and a least-squares slope of log P* against log P0 (seed-wise geometric means per grammar)."""
    g = {}
    for name, r in runs.items():
        c = r['cfg']
        if c['s'] != 2 or c.get('role') not in ('curve', 'time', 'final'):
            continue
        e = g.setdefault(gkey(c), dict(v=c['v'], m=c['m'], nc=c['nc'], L=c['L'], P0=r['pstar'], pmax=r['pmax'],
                                       chance=1 - 1 / c['nc'], pts=[]))
        last = r['curve'][-1]
        e['pts'].append(dict(run=name, P=r['P'], seed=c['seed'], err=last['test_err'], train_err=last['train_err'],
                             stop=r['stop'], step=last['step'], sens=last['sens']))
    g = {k: e for k, e in g.items() if len({p['P'] for p in e['pts']}) >= 3}      # a grid, not single networks (L = 4)
    fit = []
    for k, e in g.items():
        e['pts'].sort(key=lambda p: (p['P'], p['seed']))
        e['thr'] = 0.1 * e['chance']
        e['Ps'] = sorted({p['P'] for p in e['pts']})
        e['seeds'] = sorted({p['seed'] for p in e['pts']})
        e['pstar'] = {str(s): threshold_crossing([(p['P'], p['err']) for p in e['pts'] if p['seed'] == s], e['thr'])
                      for s in e['seeds']}
        vals = [v['value'] for v in e['pstar'].values() if v['status'] == 'crossed']
        e['pstar_gmean'] = float(np.exp(np.mean(np.log(vals)))) if len(vals) == len(e['seeds']) else None
        if e['pstar_gmean']:
            fit.append((e['P0'], e['pstar_gmean']))
    ratios = [v['value'] / e['P0'] for e in g.values() for v in e['pstar'].values() if v['status'] == 'crossed']
    x, y = np.log([f[0] for f in fit]), np.log([f[1] for f in fit])
    slope = float(np.polyfit(x, y, 1)[0]) if len(fit) > 1 else None
    return dict(grammars=g, fit=dict(const=float(np.exp(np.mean(np.log(ratios)))) if ratios else None,
                                     ratio_min=min(ratios, default=None), ratio_max=max(ratios, default=None),
                                     n_crossed=len(ratios), slope=slope, n_grammars=len(fit)))


def page(runs, parts):
    """The extract the site report reads: training curves of the analysed networks (last point only for the grid);
    the replication grid with P*; per seed of the time-axis network, the headline readout and couplings 0.1 and 10 at
    every analysed step and the whole settings sweep at the first and last; the other probe sets (seed 0) and the
    end-of-training networks."""
    out = dict(head=HEAD, main=MAIN, runs={}, grid=grid(runs), time={}, end={}, start={}, probes={}, finals={})
    for name, r in runs.items():
        keep = r['curve'] if r['cfg'].get('role') in ('time', 'final') else r['curve'][-1:]
        out['runs'][name] = dict(cfg=r['cfg'], P=r['P'], P0=r['pstar'], pmax=r['pmax'], stop=r['stop'], sites=r['sites'],
                                 seconds=r['seconds'], steps_per_epoch=r['steps_per_epoch'], saved_steps=r.get('saved_steps', []),
                                 curve=[{k: c[k] for k in ('step', 'train_loss', 'train_err', 'test_err', 'sens')} for c in keep])
    for run, probes in parts.items():
        role, seed = runs[run]['cfg']['role'], str(runs[run]['cfg']['seed'])
        for probe, steps in probes.items():
            last = max(steps)
            if role == 'time' and probe == 'n4416':
                tm = out['time'][seed] = dict(run=run, probe=probe, steps=sorted(steps), slate=[], act=[], ncl=[], churn=[],
                                              tstar=[], c01=[], c10=[])
                for st in sorted(steps):
                    sl, pr = steps[st]['slate'][MAIN], steps[st]['slate'][MAIN]['pairs'][HEAD]
                    tm['slate'].append(pr['child']); tm['ncl'].append(pr['ncl'])
                    tm['churn'].append(pr['churn']); tm['tstar'].append(sl['tstar'])
                    tm['act'].append([steps[st]['base']['act']['child'][i] for i in sl['site_index']])
                    for key, tag in (('c01', 'knn15_c0.1_own_hidden'), ('c10', 'knn15_c10_own_hidden')):
                        s = steps[st]['slate'].get(tag, {})
                        tm[key].append(s['pairs'][HEAD]['child'] if 'pairs' in s else None)
                out['end'][seed] = dict(run=run, probe=probe, step=last, **_part(steps[last], full_default=True))
                out['start'][seed] = dict(run=run, probe=probe, step=min(steps), **_part(steps[min(steps)]))
            elif role == 'time':
                out['probes'][probe] = {str(st): _part(steps[st]) for st in sorted(steps)}
                out['probe_seed'] = seed
            else:
                out['finals'][run] = dict(probe=probe, step=last, **_part(steps[last]))
    return out


def main():
    tag = sys.argv[1]
    an = sys.argv[2] if len(sys.argv) > 2 else 'an'
    runs, parts = load(tag, an)
    avg = load_avg(tag, parts)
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
    pg = page(runs, parts)
    pg['avg'] = avg_page(avg)
    pg['pilot'] = pilot(tag)
    res.write_text(json.dumps(pg, indent=None, separators=(',', ':')) + '\n')
    print('wrote', res, f'{res.stat().st_size / 1e3:.0f} kB')


if __name__ == '__main__':
    main()
