"""SEBA-set inputs on Modal (talk, 2026-12-09): walks through training at fixed sites, and supra-Laplacian modes.

    uvx modal run --detach sets_modal.py::main          # everything
    uvx modal run sets_modal.py::main --stage depth     # only the depth shuffle control

extract(step): ResNet-20 seed 0 (run resnet20-relu-seed0) at one training checkpoint; activations of the 2,000
  probe images at sites b5 and b9; the rule-0 walk (kNN k = 15, Sinkhorn, lazy) exactly as the stored operators
  (checked against operators_64000_<site>.npy at step 64000); the walk's first 16 nontrivial eigenvectors; test accuracy.
supra_train(site, name, steps): couples the chosen checkpoints at one site (identity link between consecutive
  checkpoints), relative units, t = t* x {1, 1/4}; 24 modes; and the same with images relabelled independently
  per checkpoint (control).
supra_depth(): the 12 sites at step 64000 from the stored operators: 24 modes at t* x {1, 1/4} and the shuffle control.
Outputs under cm-cifar-coherent:/work/r20s0b/sets/.
"""
from pathlib import Path
import json
import time

import modal

HERE = Path(__file__).resolve().parent
APP = 'depthembedding-sets'
RUN, TAG = 'resnet20-relu-seed0', 'r20s0b'
SITES = ['stem'] + [f'b{i}' for i in range(1, 10)] + ['pool', 'logits']
USE = {'b5': 5, 'b9': 9}
ALL_STEPS = (list(range(17)) + [32, 64, 128, 256, 512, 1024] + list(range(1280, 64001, 1280)))
SUBSETS = {
    'lin': [0] + list(range(1280, 64001, 1280)),                                           # 51, equal steps
    'log': [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024] + list(range(1280, 64001, 1280)),  # 62, doubling then equal
}
K = 24
FACTORS = (1.0, 0.25)

image = (modal.Image.debian_slim(python_version='3.12').pip_install('torch', 'numpy', 'scipy')
         .env({'PYTHONPATH': '/root/src:/root/cc'})
         .add_local_dir(str(Path.home() / 'Programming/ModelZoo/src'), remote_path='/root/src')
         .add_local_file(str(HERE / 'coherent.py'), remote_path='/root/cc/coherent.py')
         .add_local_file(str(HERE / 'seba.py'), remote_path='/root/cc/seba.py')
         .add_local_file(str(HERE / 'sets_fiedler.py'), remote_path='/root/cc/sets_fiedler.py')
         .add_local_file(str(HERE / 'spacetime.py'), remote_path='/root/cc/spacetime.py'))
app = modal.App(APP)
vol = modal.Volume.from_name('cm-cifar-coherent')
zoo = modal.Volume.from_name('crw-modelzoo-train').read_only()
OUT = Path('/out/work') / TAG / 'sets'


def rule_zero_walk(gram):
    """The rule-0 branch of the reference pipeline (copied from spacetime_vgg_modal.rule_zero_walk)."""
    import torch
    from coherent import symmetric_balance
    distances = 1 - gram.double()
    distances.diagonal().fill_(float('inf'))
    neighbours = distances.topk(15, largest=False, dim=1).indices
    mask = torch.zeros_like(gram, dtype=torch.bool)
    mask.scatter_(1, neighbours, True)
    weights = torch.where(mask | mask.T, torch.ones_like(gram), torch.full_like(gram, 1e-6))
    weights.diagonal().fill_(0)
    walk = symmetric_balance(torch.log(weights)) * .5
    walk.diagonal().add_(.5)
    return walk


@app.function(image=image, gpu='T4', cpu=4, memory=16384, timeout=1200, retries=1, max_containers=40,
              volumes={'/out': vol, '/zoo': zoo})
def extract(step: int):
    import numpy as np
    import torch
    from coherent import centred_cosine_gram
    from zoo.data import build_data
    from zoo.io import load_checkpoint
    from zoo.models import build_model
    start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    done = OUT / f'extract_{step}.json'
    if done.exists():
        return json.loads(done.read_text())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ck = load_checkpoint(Path(f'/out/runs/{RUN}/checkpoints/step_{step}.pt'))
    model = build_model(ck['config']); model.load_state_dict(ck['model_state']); model.eval().cuda()
    data = build_data(ck['config'], Path('/zoo/data'), 'cpu')
    y = data.test_y.numpy(); rng = np.random.RandomState(0)
    idx = np.sort(np.concatenate([rng.choice(np.where(y == c)[0], 200, replace=False) for c in range(10)]))
    probe = np.load(f'/out/analysis/{TAG}/probe.npz')
    np.testing.assert_array_equal(probe['idx'], idx)

    def acts(x):
        h = model.act(model.bn1(model.conv1(x))); out = [h]
        for block in model.blocks:
            h = block(h); out.append(h)
        pool = h.mean((2, 3))
        return out + [pool, model.fc(pool)]

    row = dict(step=step)
    with torch.inference_mode():
        correct = 0
        for at in range(0, len(y), 1000):
            correct += int((acts(data.normalize(data.test_x[at:at + 1000]).cuda())[-1].argmax(1).cpu() == data.test_y[at:at + 1000]).sum())
        row['test_acc'] = correct / len(y)
        store = {s: [] for s in USE}
        logits = []
        for at in range(0, len(idx), 250):
            aa = acts(data.normalize(data.test_x[idx[at:at + 250]]).cuda())
            for s, si in USE.items():
                store[s].append(aa[si].float().cpu())
            logits.append(aa[-1].argmax(1).cpu())
        row['probe_acc'] = float((torch.cat(logits).numpy() == y[idx]).mean())
        for s, si in USE.items():
            gram = centred_cosine_gram(torch.cat(store[s]).cuda())
            walk = rule_zero_walk(gram)
            if step == 64000:
                ref = torch.from_numpy(np.load(f'/out/work/{TAG}/operators_{step}_{si}.npy', mmap_mode='r')[0].copy()).cuda()
                row[f'ref_maxdiff_{s}'] = float((walk - ref).abs().max())
            w, v = torch.linalg.eigh((walk + walk.T) / 2)
            np.save(OUT / f'walk_{s}_{step}.npy', walk.cpu().numpy())
            np.save(OUT / f'emb_{s}_{step}.npy', v[:, -17:-1].flip(1).cpu().numpy().astype('f4'))
            row[f'lam_{s}'] = [float(x) for x in w.flip(0)[:33].cpu()]
    row['seconds'] = time.time() - start
    done.write_text(json.dumps(row)); vol.commit()
    print(row['step'], row['test_acc'], {k: v for k, v in row.items() if k.startswith('ref_')}, f"{row['seconds']:.0f}s", flush=True)
    return row


def _solve(ms, tag, log, extra=None, factors=FACTORS, shuffle=True):
    """Modes of the supra-Laplacian (relative units) at t* x FACTORS, plus the shuffle control. Saves one npz."""
    import numpy as np
    import spacetime as S
    nl = len(ms)
    lam, vec = S.site_eigs(ms)
    c = np.array([np.mean(1 - lam[l, 1:9]) for l in range(nl)])
    tstar = S.balance_direct(ms, c, eigs=(lam, vec))
    del vec
    log(tag, 'c', np.round(c, 4), 't*', tstar)
    res = dict(c=c, tstar=tstar, factors=np.array(factors), site_lam=lam[:, :33], **(extra or {}))
    for fi, f in enumerate(factors):
        vals, g = S.modes(ms, c, tstar * f, k=K)
        res[f'vals_{fi}'] = vals; res[f'vecs_{fi}'] = g.astype('f4')
        res[f'resid_{fi}'] = S.residual(ms, c, tstar * f, vals, g)
        log(tag, 'factor', f, 'vals', np.round(vals[:10], 4), 'resid', res[f'resid_{fi}'].max())
    rng = np.random.default_rng(0)
    mp = S.permute_sites(ms, rng) if shuffle else None
    for fi, f in enumerate(factors if shuffle else ()):
        vals, g = S.modes(mp, c, tstar * f, k=K)
        res[f'shuf_vals_{fi}'] = vals; res[f'shuf_vecs_{fi}'] = g.astype('f4')
        log(tag, 'shuffled factor', f, 'vals', np.round(vals[:10], 4))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f'{tag}.npz', **res); vol.commit()
    return dict(tag=tag, tstar=float(tstar))


@app.function(image=image, cpu=16, memory=65536, timeout=3600, retries=0, volumes={'/out': vol})
def supra_train(site: str, name: str, factors: tuple = FACTORS, suffix: str = '', shuffle: bool = True):
    import numpy as np
    start = time.time(); vol.reload()
    steps = SUBSETS[name]
    ms = np.stack([np.load(OUT / f'walk_{site}_{s}.npy') for s in steps])
    assert np.abs(ms.sum(1) - 1).max() < 1e-9 and np.abs(ms - ms.transpose(0, 2, 1)).max() < 1e-12
    out = _solve(ms, f'train_{site}_{name}{suffix}', lambda *a: print(*a, f'{time.time() - start:.0f}s', flush=True),
                 extra=dict(steps=np.array(steps)), factors=tuple(factors), shuffle=shuffle)
    out['seconds'] = time.time() - start
    return out


@app.function(image=image, cpu=8, memory=24576, timeout=3600, retries=0, volumes={'/out': vol})
def supra_depth():
    import numpy as np
    start = time.time(); vol.reload()
    ms = np.stack([np.array(np.load(f'/out/work/{TAG}/operators_64000_{si}.npy', mmap_mode='r')[0], dtype=np.float64)
                   for si in range(12)])
    out = _solve(ms, 'depth_64000', lambda *a: print(*a, f'{time.time() - start:.0f}s', flush=True))
    out['seconds'] = time.time() - start
    return out


@app.function(image=image, cpu=8, memory=24576, timeout=1800, retries=0, volumes={'/out': vol})
def cm_blocks():
    """Coherent Modes comparison: one walk for a range of layers (the average of the layer walks, and their product in
    depth order), first 17 eigenvectors / singular vectors. Ranges: all 12 sites, stem..b5, b6..logits."""
    import numpy as np
    vol.reload()
    ms = np.stack([np.array(np.load(f'/out/work/{TAG}/operators_64000_{si}.npy', mmap_mode='r')[0], dtype=np.float64)
                   for si in range(12)])
    res = {}
    for name, (a, b) in dict(all=(0, 12), early=(0, 6), late=(6, 12)).items():
        avg = ms[a:b].mean(0)
        w, v = np.linalg.eigh((avg + avg.T) / 2)
        res[f'avg_{name}_vals'] = w[::-1][:17]; res[f'avg_{name}_vecs'] = v[:, ::-1][:, :17].astype('f4')
        prod = ms[a]
        for m in ms[a + 1:b]:
            prod = prod @ m
        u, sv, vt = np.linalg.svd(prod)
        res[f'prod_{name}_vals'] = sv[:17]; res[f'prod_{name}_left'] = u[:, :17].astype('f4'); res[f'prod_{name}_right'] = vt[:17].T.astype('f4')
        print(name, 'avg', np.round(w[::-1][:10], 4), 'prod', np.round(sv[:10], 4), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / 'cm_blocks.npz', **res); vol.commit()
    return 'ok'


def _hard(w, thr):
    """w (k, n) set weights (max 1) -> block index per point; block k = unassigned (max weight <= thr)."""
    a = w.argmax(0); a[w.max(0) <= thr] = len(w)
    return a


def _chi2_parts(p, a, cls):
    """Uniform stationary law. Retained chi2 information of partition a for one step of p, and chi2 MI with class."""
    import numpy as np
    n = len(a); blocks = [b for b in np.unique(a)]
    ret = sum(((p[a == b].sum(0)) ** 2).sum() / (a == b).sum() for b in blocks) - 1
    tab = np.zeros((len(blocks), cls.max() + 1))
    for i, b in enumerate(blocks):
        tab[i] = np.bincount(cls[a == b], minlength=cls.max() + 1)
    tab /= n
    mi = (tab ** 2 / np.outer(tab.sum(1), tab.sum(0))).sum() - 1
    return float(ret), float(mi), len(blocks)


@app.function(image=image, cpu=8, memory=24576, timeout=1800, retries=0, volumes={'/out': vol})
def chi2_cm(cls: list, thr: float = 0.5, kmax: int = 16):
    """Chi2 measurements for the Coherent Modes operators (average and product of the layer walks over a layer range)."""
    import numpy as np, torch
    from scipy.cluster.vq import kmeans2
    from seba import seba
    vol.reload()
    cls = np.array(cls)
    ms = np.stack([np.array(np.load(f'/out/work/{TAG}/operators_64000_{si}.npy', mmap_mode='r')[0], dtype=np.float64)
                   for si in range(12)])
    rng = np.random.default_rng(0)
    out = dict(operators={}, curves=[])
    for name, (a_, b_) in dict(all=(0, 12), early=(0, 6), late=(6, 12)).items():
        prod = ms[a_]
        for m in ms[a_ + 1:b_]:
            prod = prod @ m
        for kind, p in (('avg', 2 * ms[a_:b_].mean(0) - np.eye(ms.shape[1])), ('prod', prod)):      # avg: without the lazy half-step
            op = f'cm_{kind}_{name}'
            if kind == 'avg':                                   # symmetric: order by eigenvalue, as the sets are built
                ev, u = np.linalg.eigh((p + p.T) / 2); u = u[:, ::-1]; sv = np.abs(ev[::-1]); neg = float(ev.min())
            else:
                u, sv, _ = np.linalg.svd(p); neg = 0.0
            u = u * np.sign(u.sum(0) + 1e-300)
            total = float((p ** 2).sum() - 1)
            s2 = sv ** 2
            out['operators'][op] = dict(family='coherent_modes', kind=kind, bracket=name, layers=[a_, b_ - 1], n=len(p),
                                        total=total, sigma2=[float(x) for x in s2[:40]], check_total=float(s2[1:].sum()), min_eig=neg, min_entry=float(p.min()),
                                        row_sum_err=float(np.abs(p.sum(1) - 1).max()), col_sum_err=float(np.abs(p.sum(0) - 1).max()))
            phi = u[:, 1:48] * sv[1:48]
            bound = lambda nb: float(np.sort(s2[1:])[::-1][:nb - 1].sum())
            rows = {k_: dict(operator=op, partition=k_, k=[], n_blocks=[], retained=[], frac_total=[], frac_bound=[],
                             class_chi2=[], class_frac=[], unassigned=[]) for k_ in ('seba_cm', 'seba', 'seba_all', 'kmeans', 'random')}

            def add(key, k, a, un=0.0, reps=None):
                vals = [_chi2_parts(p, x, cls) for x in (reps if reps is not None else [a])]
                ret = float(np.mean([v[0] for v in vals])); mi = float(np.mean([v[1] for v in vals])); nb = vals[0][2]
                r_ = rows[key]
                r_['k'].append(k); r_['n_blocks'].append(nb); r_['retained'].append(round(ret, 5)); r_['frac_total'].append(round(ret / total, 5))
                r_['frac_bound'].append(round(ret / bound(nb), 5)); r_['class_chi2'].append(round(mi, 5))
                r_['class_frac'].append(round(mi / (min(nb, 10) - 1), 5)); r_['unassigned'].append(round(un, 4))

            for k in range(2, kmax + 1):
                w = seba(torch.from_numpy(u[:, :k].copy()), k)
                w = (w[0] if isinstance(w, tuple) else w).numpy().T
                a = _hard(w, thr)
                add('seba', k, a, float((a == k).mean()))
                a2 = _hard(w, 0.0)
                add('seba_cm', k, a2.copy(), float((a2 == k).mean()))        # Coherent Modes' seba_labels(): argmax if weight > 0, else unassigned
                far = np.where(a2 == k)[0]                                   # zero-weight points: nearest set mean in phi
                if len(far):
                    cent = np.stack([phi[a2 == j].mean(0) for j in range(k)])
                    a2[far] = ((phi[far, None] - cent[None]) ** 2).sum(2).argmin(1)
                add('seba_all', k, a2, float(len(far) / len(a2)))
                best = None
                for it in range(10):
                    _, lab = kmeans2(phi, k, minit='++', seed=int(rng.integers(1 << 30)))
                    if len(np.unique(lab)) < k:
                        continue
                    r0 = _chi2_parts(p, lab, cls)[0]
                    if best is None or r0 > best[0]:
                        best = (r0, lab)
                add('kmeans', k, best[1])
                add('random', k, None, reps=[rng.permutation(a) for _ in range(5)])
                print(op, k, {kk: (rows[kk]['frac_bound'][-1], rows[kk]['class_frac'][-1]) for kk in rows}, flush=True)
            out['curves'] += list(rows.values())
            ret, mi, nb = _chi2_parts(p, cls, cls)
            out['curves'].append(dict(operator=op, partition='class', k=[10], n_blocks=[nb], retained=[round(ret, 5)], frac_total=[round(ret / total, 5)],
                                      frac_bound=[round(ret / bound(nb), 5)], class_chi2=[round(mi, 5)], class_frac=[round(mi / 9, 5)], unassigned=[0.0]))
    return out


@app.function(image=image, cpu=8, memory=24576, timeout=1800, retries=0, volumes={'/out': vol})
def fiedler_cm(cls: list, check: dict):
    """Recursive Fiedler bisection ('fiedler') on the Coherent Modes operators, scored by the same _chi2_parts / bound as chi2_cm.
    check = {operator: stored class-partition retained}, to confirm the operators are rebuilt identically."""
    import numpy as np
    from sets_fiedler import cut_dense, nested_fiedler, curve
    vol.reload()
    cls = np.array(cls)
    ms = np.stack([np.array(np.load(f'/out/work/{TAG}/operators_64000_{si}.npy', mmap_mode='r')[0], dtype=np.float64)
                   for si in range(12)])
    curves = []
    for name, (a_, b_) in dict(all=(0, 12), early=(0, 6), late=(6, 12)).items():
        prod = ms[a_]
        for m in ms[a_ + 1:b_]:
            prod = prod @ m
        for kind, p in (('avg', 2 * ms[a_:b_].mean(0) - np.eye(ms.shape[1])), ('prod', prod)):
            op = f'cm_{kind}_{name}'
            if kind == 'avg':
                ev = np.linalg.eigvalsh((p + p.T) / 2); sv = np.abs(ev[::-1]); S = (p + p.T) / 2
            else:
                sv = np.linalg.svd(p, compute_uv=False); S = p @ p.T; S = (S + S.T) / 2     # walk SEBA's left singular vectors diagonalise
            total = float((p ** 2).sum() - 1); s2 = sv ** 2
            bound = lambda nb: float(np.sort(s2[1:])[::-1][:nb - 1].sum())
            ret0 = _chi2_parts(p, cls, cls)[0]
            assert abs(ret0 - check[op]) < 1e-4, (op, ret0, check[op])
            parts, conds = nested_fiedler(len(p), lambda idx: cut_dense(S[np.ix_(idx, idx)]), 16)
            print(op, 'conductances', np.round(conds, 3), 'min entry of S', float(S.min()), flush=True)
            curves.append(curve(op, lambda a: _chi2_parts(p, a, cls), {k: parts[k] for k in range(2, 17)}, bound, total))
            print(op, curves[-1]['frac_bound'], flush=True)
    return dict(curves=curves)


@app.local_entrypoint()
def fiedler():
    import numpy as np
    cls = np.load(HERE / 'data/r20s0b/probe.npz')['labels'].astype(int).tolist()
    old = json.loads((HERE / 'site/assets/talk/sets/chi2.json').read_text())
    check = {c['operator']: c['retained'][0] for c in old['curves'] if c['partition'] == 'class' and c['operator'].startswith('cm_')}
    out = fiedler_cm.remote(cls, check)
    (HERE / 'data/sets/fiedler_cm.json').write_text(json.dumps(out))
    print('ok', len(out['curves']))


@app.local_entrypoint()
def chi2():
    import numpy as np
    cls = np.load(HERE / 'data/r20s0b/probe.npz')['labels'].astype(int).tolist()
    out = chi2_cm.remote(cls)
    (HERE / 'data/sets/chi2_cm.json').write_text(json.dumps(out))
    print({k: (round(v['total'], 3), [round(x, 3) for x in v['sigma2'][:6]], round(v['check_total'], 3)) for k, v in out['operators'].items()})


@app.local_entrypoint()
def train_strong():
    for r in supra_train.starmap([(s_, 'lin', (4.0, 16.0), '_strong', False) for s_ in ('b9', 'b5')], return_exceptions=True):
        print(r)


@app.local_entrypoint()
def train_only():
    for r in supra_train.starmap([(s_, n_) for s_ in ('b9', 'b5') for n_ in SUBSETS], return_exceptions=True):
        print(r)


@app.local_entrypoint()
def cm():
    print(cm_blocks.remote())


@app.function(image=image, cpu=.5, memory=2048, timeout=7200, volumes={'/out': vol})
def coordinate(stage: str = 'all'):
    import numpy as np
    out = {}
    depth = supra_depth.spawn() if stage in ('all', 'depth') else None
    if stage in ('all', 'train'):
        rows = [r for r in extract.map(ALL_STEPS, return_exceptions=True)]
        bad = [repr(r) for r in rows if isinstance(r, Exception)]
        print('extract done', len(rows), 'failed', bad, flush=True)
        rows = [r for r in rows if not isinstance(r, Exception)]
        assert len(rows) == len(ALL_STEPS), bad
        vol.reload(); OUT.mkdir(parents=True, exist_ok=True)
        (OUT / 'extract_all.json').write_text(json.dumps(rows)); vol.commit()
        for s in USE:
            np.save(OUT / f'emb_{s}_all.npy', np.stack([np.load(OUT / f'emb_{s}_{r["step"]}.npy') for r in rows]))
        vol.commit()
        jobs = [(s, n) for s in USE for n in SUBSETS]
        out['train'] = [r if not isinstance(r, Exception) else repr(r) for r in supra_train.starmap(jobs, return_exceptions=True)]
        print(out['train'], flush=True)
    if depth is not None:
        out['depth'] = depth.get(); print(out['depth'], flush=True)
    (OUT / f'coordinator_{stage}.json').write_text(json.dumps(out)); vol.commit()
    return out


@app.local_entrypoint()
def main(stage: str = 'all'):
    print(coordinate.remote(stage))
