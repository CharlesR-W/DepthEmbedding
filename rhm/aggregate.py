"""Collect one tag's parts (rhm/out/<tag>/) into rhm/out/<tag>/summary.json, and print the main tables.

    uv run --with numpy python rhm/aggregate.py <tag> [an-dir]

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


if __name__ == '__main__':
    main()
