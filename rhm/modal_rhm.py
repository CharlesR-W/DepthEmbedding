"""RHM planted-structure test on Modal (rhm/SPEC.md).  Volume `crw-depth-rhm` (outputs under /results/<tag>/).

    uv run --with modal python rhm/modal_rhm.py deploy
    uv run --with modal python rhm/modal_rhm.py launch rhm/cfg_main.json     # detached coordinator; writes rhm/runs/<id>.json
    uv run --with modal python rhm/modal_rhm.py status <id>
    uv run --with modal python rhm/modal_rhm.py fetch <tag> rhm/out          # JSON only (curves, analyses) + kept arrays

cfg: {"tag": "main", "train": [<train cfg> ...], "analyse": {...}}.  A train cfg is rhm.train's cfg plus
  "role": "time" (every checkpoint analysed; saved) | "final" (last checkpoint analysed) | "curve" (not analysed).
Outputs
  /results/<tag>/runs/<run>.json      training curve, sensitivities (no weights)
  /results/<tag>/runs/<run>.pt        checkpoints {step: state_dict}
  /results/<tag>/an/<run>/<probe>_<step>.json   analyse.analyse output;  .npz next to it where arrays were kept
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
APP = os.environ.get('RHM_APP', 'crw-depth-rhm')
R = '/results'

image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('torch', 'numpy', 'scipy', 'scikit-learn')
         .env({'PYTHONPATH': '/root/cc/rhm:/root/cc:/root/cc/xp'})
         .add_local_dir(str(HERE / 'upstream'), remote_path='/root/cc/rhm/upstream')
         .add_local_file(str(HERE / 'rhm.py'), remote_path='/root/cc/rhm/rhm.py')
         .add_local_file(str(HERE / 'analyse.py'), remote_path='/root/cc/rhm/analyse.py')
         .add_local_file(str(ROOT / 'spacetime.py'), remote_path='/root/cc/spacetime.py')
         .add_local_file(str(ROOT / 'xp' / 'dm.py'), remote_path='/root/cc/xp/dm.py'))
app = modal.App(APP)
vol = modal.Volume.from_name('crw-depth-rhm', create_if_missing=True)

NESTED = {3: {'n4416': (4, 4, 16), 'n2264': (2, 2, 64), 'n8804': (8, 8, 4)}, 4: {'n3339': (3, 3, 3, 9)}, 2: {'n0832': (8, 32)}}
MAIN_PROBE = {3: 'n4416', 4: 'n3339', 2: 'n0832'}


def run_name(c):
    arch = f"_fcn{c['depth']}" if c.get('arch') == 'fcn' else ''
    return f"v{c['v']}m{c['m']}nc{c['nc']}L{c['L']}s{c['s']}_P{c['P']}_w{c['width']}{arch}_seed{c['seed']}"


@app.function(image=image, gpu='T4', cpu=4, memory=16384, timeout=2 * 3600, volumes={R: vol}, max_containers=40)
def train_unit(cfg: dict, tag: str):
    import torch
    import rhm
    assert torch.cuda.is_available()
    name = run_name(cfg)
    d = Path(R) / tag / 'runs'
    d.mkdir(parents=True, exist_ok=True)
    if (d / f'{name}.json').exists() and not cfg.get('force'):
        return name
    t0 = time.time()
    out = rhm.train(dict(cfg, save=cfg.get('role') in ('time', 'final'), per_octave=cfg.get('per_octave', 4)), device='cuda')
    ck = out.pop('ckpts')
    if cfg.get('role') == 'final' and ck:
        ck = {max(ck): ck[max(ck)]}
    if ck:
        torch.save(ck, d / f'{name}.pt')
    out['seconds'] = time.time() - t0
    out['saved_steps'] = sorted(ck)
    out['device'] = torch.cuda.get_device_name()
    (d / f'{name}.json').write_text(json.dumps(out))
    vol.commit()
    return name


def probe_set(g, name, seed):
    """name: a NESTED key or 'iid', optionally '<name>~<j>' for another shuffle of the same probe inputs.  The inputs
    are shuffled (k-NN ties are broken by array order, and the nested set is generated in planted order)."""
    import numpy as np
    name, _, shuf = name.partition('~')
    rng = np.random.default_rng(7000 + seed)
    if name == 'iid':
        p = g.sample(2048, rng)
        gid = g.strings_gid(p)
    else:
        p = g.nested(NESTED[g.L][name], rng)
        gid = p['gid']
    o = np.random.default_rng(7500 + seed + 100 * int(shuf or 0)).permutation(len(p['y']))
    p = dict(y=p['y'][o], rules=[r[o] for r in p['rules']], z=[z[o] for z in p['z']])
    keep = [x[o] for x in gid if len(set(x.tolist())) <= len(x) // 2]     # drop depths whose groups are (near) singletons
    return p, keep


@app.function(image=image, gpu='T4', cpu=4, memory=16384, timeout=2 * 3600, volumes={R: vol}, max_containers=40)
def analyse_unit(u: dict, tag: str):
    """u: run cfg, step, probe, full (bool), control (bool), keep (bool)."""
    import numpy as np
    import torch
    import analyse
    import rhm
    vol.reload()
    cfg = u['cfg']
    name = run_name(cfg)
    d = Path(R) / tag / u.get('out', 'an') / name
    d.mkdir(parents=True, exist_ok=True)
    part = d / f"{u['probe']}_{u['step']}.json"
    if part.exists() and not u.get('force'):
        return str(part)
    t0 = time.time()
    g = rhm.Grammar(cfg['v'], cfg['m'], cfg['L'], cfg['nc'], cfg['s'], seed=cfg['seed'])
    net = rhm.make_net(g, cfg['width'], cfg['seed'], bias=cfg.get('bias', True), arch=cfg.get('arch', 'cnn'), depth=cfg.get('depth'))
    ck = torch.load(Path(R) / tag / 'runs' / f'{name}.pt')
    net.load_state_dict(ck[u['step']])
    net = net.cuda().eval()
    p, gids = probe_set(g, u['probe'], cfg['seed'])
    train_keys = set(g.keys(*(lambda t: (t['y'], t['rules']))(g.sample(int(cfg['P']), np.random.default_rng(1000 + cfg['seed'])))))
    overlap = sum(k in train_keys for k in g.keys(p['y'], p['rules']))
    acts = [a.numpy() for a in rhm.activations(net, g.encode(p['z'][-1]).cuda())]
    keep = dict(K=24, dims=8, want=[(24, 16), (64, 32), (192, 128)]) if u.get('keep') else None
    res = analyse.analyse(acts, gids, full=bool(u.get('full')), keep=keep, control=bool(u.get('control')), only=u.get('only'))
    res.update(run=name, step=u['step'], probe=u['probe'], seconds=time.time() - t0, sites=rhm.site_names(rhm.n_layers(cfg)),
               probe_in_train=int(overlap))
    part.write_text(json.dumps(res))
    if keep and 'phi' in keep:
        np.savez_compressed(d / f"{u['probe']}_{u['step']}.npz", phi=keep['phi'], gid=np.stack(gids),
                            **{f'lab_{k}': v for k, v in keep.get('labels', {}).items()})
    vol.commit()
    return str(part)


def analysis_units(cfg: dict, curves: dict):
    """Which (run, step, probe) get analysed, from the training cfgs and the saved steps."""
    a = cfg.get('analyse', {})
    n_full = a.get('n_full', 4)
    units = []
    for c in cfg['train']:
        role = c.get('role', 'curve')
        steps = curves[run_name(c)]['saved_steps']
        if role == 'curve' or not steps:
            continue
        main = MAIN_PROBE[c['L']]
        if role == 'final':
            units.append(dict(cfg=c, step=steps[-1], probe=main, full=False, control=bool(a.get('final_control'))))
            continue
        pick = sorted({steps[round(i * (len(steps) - 1) / (n_full - 1))] for i in range(n_full)}) if n_full > 1 else steps[-1:]
        for s in steps:
            units.append(dict(cfg=c, step=s, probe=main, full=s in pick, control=s in ((steps[0], steps[-1]) if n_full > 1 else steps[-1:]),
                              keep=s in pick))
        for probe in list(NESTED[c['L']]) + ['iid', main + '~1']:
            if probe != main and a.get('probes', True):
                units += [dict(cfg=c, step=s, probe=probe, full=True) for s in (steps[0], steps[-1])]
    for u in units:
        u['out'] = a.get('out', 'an')
        if a.get('only'):                   # e.g. 'avg': only the averaged-operator baseline, for runs already analysed
            u.update(only=a['only'], full=False, control=False, keep=False)
    return units


@app.function(image=image, timeout=12 * 3600, volumes={R: vol})
def coordinator(cfg: dict):
    tag = cfg['tag']
    t0 = time.time()
    failed = []
    res = list(train_unit.map(cfg['train'], [tag] * len(cfg['train']), return_exceptions=True))
    failed += [dict(unit=c, error=repr(r)) for c, r in zip(cfg['train'], res) if isinstance(r, Exception)]
    vol.reload()
    curves = {}
    for c in cfg['train']:
        f = Path(R) / tag / 'runs' / f'{run_name(c)}.json'
        if f.exists():
            curves[run_name(c)] = json.loads(f.read_text())
    units = [u for u in analysis_units(dict(cfg, train=[c for c in cfg['train'] if run_name(c) in curves]), curves)]
    if cfg.get('analyse', {}).get('force'):
        units = [dict(u, force=True) for u in units]
    t1 = time.time()
    res = list(analyse_unit.map(units, [tag] * len(units), return_exceptions=True)) if units else []
    failed += [dict(unit={k: v for k, v in u.items() if k != 'cfg'} | dict(run=run_name(u['cfg'])), error=repr(r))
               for u, r in zip(units, res) if isinstance(r, Exception)]
    man = dict(tag=tag, n_train=len(cfg['train']), n_analyse=len(units), failed=failed, train_wall=t1 - t0,
               analyse_wall=time.time() - t1)
    (Path(R) / tag / 'MANIFEST.json').write_text(json.dumps(man, indent=1))
    vol.commit()
    return man


# ------------------------------------------------------------------ laptop side

def main():
    a = sys.argv[1:]
    if a[0] == 'deploy':
        import subprocess
        subprocess.run([sys.executable, '-m', 'modal', 'deploy', __file__], check=True)
    elif a[0] == 'launch':
        cfg = json.loads(Path(a[1]).read_text())
        call = modal.Function.from_name(APP, 'coordinator').spawn(cfg)
        rid = time.strftime('%Y%m%d-%H%M%S')
        (HERE / 'runs').mkdir(exist_ok=True)
        rec = dict(run_id=rid, call_id=call.object_id, cfg=a[1], tag=cfg['tag'], n_train=len(cfg['train']), launched=time.ctime())
        (HERE / 'runs' / f'{rid}.json').write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec))
    elif a[0] == 'status':
        rec = json.loads((HERE / 'runs' / f'{a[1]}.json').read_text())
        try:
            man = modal.FunctionCall.from_id(rec['call_id']).get(timeout=0)
            print('finished:', {k: v for k, v in man.items() if k != 'failed'}, 'failed:', len(man['failed']))
            for f in man['failed'][:10]:
                print('  FAILED', f)
        except TimeoutError:
            def count(sub):
                try:
                    return sum(1 for e in vol.listdir(f"/{rec['tag']}/{sub}", recursive=True) if e.path.endswith('.json'))
                except Exception:
                    return 0
            out = json.loads(Path(rec['cfg']).read_text()).get('analyse', {}).get('out', 'an')
            print(f"running: {count('runs')}/{rec['n_train']} trained, {count(out)} analysed")
    elif a[0] == 'fetch':
        tag, dest = a[1], Path(a[2]) / a[1]
        n = 0
        for e in vol.listdir(f'/{tag}', recursive=True):
            if e.type != modal.volume.FileEntryType.FILE or e.path.endswith('.pt'):
                continue
            target = dest / Path(e.path).relative_to(tag)
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b''.join(vol.read_file(e.path)))
            n += 1
        print(f'fetched {n} new files to {dest}')
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    main()
