"""PRE (pre/SPEC.md): published pretrained networks at 224 px.  Modal app `crw-depth-pre`, volume
`crw-depth-xp-results` (shared with `crw-depth-xp`, whose app is left alone).

    uv run --with modal python xp/modal_pre.py deploy
    uv run --with modal python xp/modal_pre.py launch <stage> ['<json cfg>']     # detached; prints the call id
    uv run --with modal python xp/modal_pre.py status <call_id>
    uv run --with modal python xp/modal_pre.py fetch <remote dir> <local dir> [substring ...]

Stages (units skip work whose output exists unless cfg['force']):
  data          the mirror files, both probes (uint8 + SHA-256), inval synsets and ids
  check         loader checks 1 and 2, one unit per network (cfg nets); merges pre_manifest.json
  acc           mirror accuracy (check 3), one unit per scored network (cfg nets); merges pre_manifest.json
  embed_pre     one unit per (network, probe) (cfg nets, probes)
  op_pre        one c10up operator-only backfill per extra network (cfg nets)
  compare_pre   one unit per probe (cfg units, e.g. [{"probe": "inval"}] or [{"legacy": "c10"}]; cfg nets, out)
  controls      the chunked Gram against c10-s0's published Grams (control 1)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
APP = os.environ.get('PRE_APP', 'crw-depth-pre')
R = '/results'
STAGE_FILES = ['pretrained.py', 'stage_compare_pre.py', 'common.py', 'xlib.py', 'dm.py']

image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('torch==2.15.0', 'torchvision==0.29.2', 'timm==1.0.31', 'open_clip_torch==4.2.2',
                      'transformers==5.25.1', 'huggingface_hub', 'safetensors', 'pyarrow', 'pillow', 'numpy', 'scipy')
         .env({'PYTHONPATH': '/root/src:/root/cc', 'HF_HUB_DISABLE_PROGRESS_BARS': '1', 'TORCH_HOME': '/root/torch'})
         .add_local_dir(str(Path.home() / 'code/ModelZoo/src'), remote_path='/root/src')
         .add_local_file(str(HERE.parent / 'spacetime.py'), remote_path='/root/cc/spacetime.py'))
for f in STAGE_FILES:
    image = image.add_local_file(str(HERE / f), remote_path=f'/root/cc/{f}')
app = modal.App(APP)
vol = modal.Volume.from_name('crw-depth-xp-results', create_if_missing=False)
src = modal.Volume.from_name('cm-cifar-coherent').read_only()
VOLS = {R: vol, '/out': src}
_tok = os.environ.get('HF_TOKEN')
SECRETS = [modal.Secret.from_dict({'HF_TOKEN': _tok})] if _tok else []


@app.function(image=image, cpu=8, memory=32768, timeout=3600, volumes=VOLS, secrets=SECRETS)
def data(cfg: dict):
    import pretrained
    vol.reload()
    out = pretrained.data_unit(cfg)
    vol.commit()
    return out


@app.function(image=image, gpu=['L4', 'A10G'], cpu=4, memory=32768, timeout=1800, volumes=VOLS, secrets=SECRETS,
              max_containers=12, retries=modal.Retries(max_retries=1, initial_delay=5.0))
def check(net: str, cfg: dict):
    import pretrained
    vol.reload()
    out = pretrained.check_unit(net, cfg)
    vol.commit()
    return {k: out.get(k) for k in ('name', 'check1', 'check2', 'authors_hub_code', 'seconds', 'gpu')}


@app.function(image=image, gpu=['A10G', 'L4'], cpu=8, memory=32768, timeout=3600, volumes=VOLS, secrets=SECRETS,
              max_containers=13, retries=modal.Retries(max_retries=1, initial_delay=5.0))
def acc(net: str, cfg: dict):
    import pretrained
    vol.reload()
    out = pretrained.acc_unit(net, cfg, manifest=pretrained.read_manifest())
    vol.commit()
    return out


@app.function(image=image, gpu=['A100-40GB', 'A100-80GB'], cpu=8, memory=65536, timeout=3 * 3600, volumes=VOLS,
              secrets=SECRETS, max_containers=16, retries=modal.Retries(max_retries=2, initial_delay=5.0))
def embed_pre(net: str, probe: str, cfg: dict):
    import pretrained
    vol.reload()
    out = pretrained.embed_unit(net, probe, cfg, manifest=pretrained.read_manifest())
    vol.commit()
    return out


@app.function(image=image, cpu=8, memory=16384, timeout=600, volumes={R: vol}, max_containers=8)
def op_pre(net: str, cfg: dict):
    os.environ['OPENBLAS_NUM_THREADS'] = '8'
    import pretrained
    vol.reload()
    out = pretrained.op_pre_unit(net, cfg, manifest=pretrained.read_manifest())
    vol.commit()
    return out


@app.function(image=image, cpu=16, memory=98304, timeout=6 * 3600, volumes=VOLS, max_containers=4)
def compare_pre(unit: dict, cfg: dict):
    import stage_compare_pre
    vol.reload()
    out = stage_compare_pre.run(unit, cfg)
    vol.commit()
    return out


@app.function(image=image, gpu=['L4', 'A10G'], cpu=8, memory=32768, timeout=3600, volumes=VOLS)
def controls(cfg: dict):
    """Control 1: the chunked Gram (pretrained.gram64, small chunks so the accumulation is exercised) on c10-s0's
    activations against the published float64 Grams (/out/work/r20s0b) and the stored float32 embed Grams/knn."""
    import numpy as np
    import torch
    import pretrained
    from common import SITES, activations, load_net, normalize
    vol.reload()
    pz = np.load(Path(R) / 'probes.npz')
    x01 = torch.from_numpy(pz['c10_x']).float() / 255
    model, mean, std = load_net('c10-s0')
    store = [[] for _ in SITES]
    with torch.inference_mode():
        for at in range(0, len(x01), 250):
            for dst, a in zip(store, activations(model, normalize(x01[at:at + 250].cuda(), mean, std))[1:]):
                dst.append(a.flatten(1).float())
    old32 = np.load(Path(R) / 'embed/c10-s0/c10/gram.npy')
    oldknn = np.load(Path(R) / 'embed/c10-s0/c10/knn.npy')
    out = dict(sites=SITES, published=[], stored32=[], knn_rows_differ=[], chunk=int(cfg.get('chunk', 1000)))
    for i, parts in enumerate(store):
        X = torch.cat(parts)
        C, _ = pretrained.gram64(X, chunk=out['chunk'])
        idx, _ = pretrained.knn_and_gap(C)
        C = C.cpu().numpy()
        out['published'].append(float(np.abs(C - np.load(f'/out/work/r20s0b/gram_64000_{i}.npy')).max()))
        out['stored32'].append(float(np.abs(C.astype(np.float32) - old32[i]).max()))
        out['knn_rows_differ'].append(int((np.sort(idx.cpu().numpy(), 1) != np.sort(oldknn[i], 1)).any(1).sum()))
    out['max_published'] = max(out['published'])
    out['pass'] = out['max_published'] < 1e-5
    p = Path(R) / 'pre' / 'controls'; p.mkdir(parents=True, exist_ok=True)
    (p / 'gram_c10-s0.json').write_text(json.dumps(out, indent=1))
    vol.commit()
    return out


@app.function(image=image, timeout=24 * 3600, volumes=VOLS)
def coordinator(stage: str, cfg: dict):
    import pretrained

    def gather(gen):
        return [repr(r) if isinstance(r, Exception) else r for r in gen]

    t0 = time.time()
    if stage == 'data':
        out = data.remote(cfg)
    elif stage == 'controls':
        out = controls.remote(cfg)
    elif stage == 'check':
        nets = cfg.get('nets', list(pretrained.NETS))
        out = gather(check.starmap([(n, cfg) for n in nets], return_exceptions=True)) if nets else []
        vol.reload(); pretrained.merge_manifest('check'); vol.commit()
    elif stage == 'acc':
        nets = cfg.get('nets', pretrained.scored())
        out = gather(acc.starmap([(n, cfg) for n in nets], return_exceptions=True)) if nets else []
        vol.reload(); pretrained.merge_manifest('acc'); vol.commit()
    elif stage == 'embed_pre':
        units = cfg.get('units') or [(n, p) for n in cfg.get('nets', list(pretrained.NETS)) for p in cfg.get('probes', pretrained.PROBES)]
        out = gather(embed_pre.starmap([(n, p, cfg) for n, p in units], return_exceptions=True)) if units else []
    elif stage == 'op_pre':
        nets = list(dict.fromkeys(cfg.get('nets', pretrained.EXTRA)))
        out = gather(op_pre.starmap([(n, cfg) for n in nets], return_exceptions=True)) if nets else []
    elif stage == 'compare_pre':
        units = cfg['units']
        out = gather(compare_pre.starmap([(u, cfg) for u in units], return_exceptions=True)) if units else []
    else:
        raise ValueError(stage)
    vol.reload()
    p = Path(R) / 'logs'; p.mkdir(exist_ok=True)
    (p / f'pre_{stage}_{int(time.time())}.json').write_text(json.dumps(dict(cfg=cfg, wall_s=time.time() - t0, out=out), default=str))
    vol.commit()
    return out


def main():
    cmd = sys.argv[1]
    if cmd == 'deploy':
        import subprocess
        subprocess.run([sys.executable, '-m', 'modal', 'deploy', __file__], check=True)
    elif cmd == 'launch':
        stage = sys.argv[2]
        cfg = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
        call = modal.Function.from_name(APP, 'coordinator').spawn(stage, cfg)
        runs = HERE / 'runs'; runs.mkdir(exist_ok=True)
        (runs / f'{time.strftime("%Y%m%d-%H%M%S")}_pre_{stage}.json').write_text(
            json.dumps(dict(app=APP, stage=stage, cfg=cfg, call_id=call.object_id, launched=time.ctime()), indent=1))
        print(call.object_id)
    elif cmd == 'status':
        try:
            print(json.dumps(modal.FunctionCall.from_id(sys.argv[2]).get(timeout=0), default=str)[:int(sys.argv[3]) if len(sys.argv) > 3 else 6000])
        except TimeoutError:
            print('running')
    elif cmd == 'cancel':
        modal.FunctionCall.from_id(sys.argv[2]).cancel(terminate_containers=True)
    elif cmd == 'fetch':
        remote, dest = sys.argv[2].strip('/'), Path(sys.argv[3])
        n = 0
        entries = vol.listdir('/' + remote, recursive=True) if not remote.endswith(('.json', '.npz', '.npy')) else \
            [e for e in vol.listdir('/' + str(Path(remote).parent).lstrip('.')) if e.path.strip('/') == remote]
        for e in entries:
            if e.type != modal.volume.FileEntryType.FILE:
                continue
            if len(sys.argv) > 4 and not any(pat in e.path for pat in sys.argv[4:]):
                continue
            rp = Path(e.path.strip('/'))
            target = dest / (rp.relative_to(remote) if rp != Path(remote) else rp.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b''.join(vol.read_file(e.path)))
            n += 1
        print(f'fetched {n} files to {dest}')


if __name__ == '__main__':
    main()
