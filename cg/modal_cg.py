"""Centroid patching (cg/SPEC.md) on Modal.  Volume `crw-depth-xp-results` (outputs under /results/cg/).

    uv run --with modal python cg/modal_cg.py deploy
    uv run --with modal python cg/modal_cg.py launch '<json cfg>'       # detached coordinator; prints the call id
    uv run --with modal python cg/modal_cg.py status <call_id>
    uv run --with modal python cg/modal_cg.py fetch <remote dir> <local dir>

cfg: {"units": [{"net": "c10-s0", "fit": "P", "eval": "H", "site": "b5"}, ...], "targets": [8, 16], "force": false}
The first unit of each (net, fit, eval) also saves the raw activations of both image sets (/results/cg/acts/).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
XP = HERE.parent / 'xp'
APP = os.environ.get('CG_APP', 'crw-depth-cg')
R = '/results'

image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('torch', 'numpy', 'scipy', 'scikit-learn')
         .env({'PYTHONPATH': '/root/src:/root/cc'})
         .add_local_dir(str(Path.home() / 'Programming/ModelZoo/src'), remote_path='/root/src')
         .add_local_file(str(HERE.parent / 'spacetime.py'), remote_path='/root/cc/spacetime.py'))
for f in ('common.py', 'xlib.py', 'dm.py'):
    image = image.add_local_file(str(XP / f), remote_path=f'/root/cc/{f}')
for f in ('stage_cg.py', 'stage_carry.py'):
    image = image.add_local_file(str(HERE / f), remote_path=f'/root/cc/{f}')
app = modal.App(APP)
vol = modal.Volume.from_name('crw-depth-xp-results')
src = modal.Volume.from_name('cm-cifar-coherent').read_only()
VOLS = {R: vol, '/out': src}


@app.function(image=image, gpu=['L4', 'A10G'], cpu=8, memory=49152, timeout=3 * 3600, volumes=VOLS, max_containers=16)
def unit(u: dict, cfg: dict):
    import stage_cg
    vol.reload()
    out = stage_cg.run(u, cfg)
    vol.commit()
    return out


@app.function(image=image, gpu=['L4', 'A10G'], cpu=8, memory=49152, timeout=3 * 3600, volumes=VOLS, max_containers=8)
def carry_unit(u: dict, cfg: dict):
    import stage_carry
    vol.reload()
    out = stage_carry.run(u, cfg)
    vol.commit()
    return out


@app.function(image=image, timeout=12 * 3600, volumes=VOLS)
def coordinator(cfg: dict):
    seen, units = set(), []
    for u in cfg['units']:
        key = (u['net'], u['fit'], u['eval'])
        units.append(dict(u, save_acts=key not in seen)); seen.add(key)
    out = [repr(r) if isinstance(r, Exception) else r
           for r in (carry_unit if cfg.get('kind') == 'carry' else unit).starmap([(u, cfg) for u in units],
                                                                              return_exceptions=True)]
    p = Path(R) / 'cg' / 'logs'; p.mkdir(parents=True, exist_ok=True)
    (p / f'run_{int(time.time())}.json').write_text(json.dumps(dict(cfg=cfg, out=out), default=str)); vol.commit()
    return out


def main():
    cmd = sys.argv[1]
    if cmd == 'deploy':
        import subprocess
        subprocess.run([sys.executable, '-m', 'modal', 'deploy', __file__], check=True)
    elif cmd == 'launch':
        cfg = json.loads(sys.argv[2])
        call = modal.Function.from_name(APP, 'coordinator').spawn(cfg)
        runs = HERE / 'runs'; runs.mkdir(exist_ok=True)
        (runs / f'{time.strftime("%Y%m%d-%H%M%S")}.json').write_text(
            json.dumps(dict(app=APP, cfg=cfg, call_id=call.object_id, launched=time.ctime()), indent=1))
        print(call.object_id)
    elif cmd == 'status':
        try:
            print(json.dumps(modal.FunctionCall.from_id(sys.argv[2]).get(timeout=0), default=str)[:int(sys.argv[3]) if len(sys.argv) > 3 else 8000])
        except TimeoutError:
            print('running')
    elif cmd == 'fetch':
        remote, dest = sys.argv[2].strip('/'), Path(sys.argv[3])
        n = 0
        for e in vol.listdir('/' + remote, recursive=True):
            if e.type != modal.volume.FileEntryType.FILE:
                continue
            target = dest / Path(e.path).relative_to(remote)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b''.join(vol.read_file(e.path)))
            n += 1
        print(f'fetched {n} files to {dest}')


if __name__ == '__main__':
    main()
