"""Length stage: how much of the failure of the 15-neighbour average is its length?

For each held-out image h and site l, with the neighbour rule of stage_decode (15 nearest map images in the first
16 joint coordinates, `w_nn`), m = plain mean of the neighbours' centred activations.  Patches (mu + v, network
finishes):
  a  v = m                                   (reproduces stage_decode `nn|agree`)
  b  v = m * median map centred norm / |m|
  c  v = m * |x_h - mu| / |m|                (oracle length)
  d  v = m * mean neighbour centred norm / |m|
  e  v = unit-neighbour average rescaled to |x_h - mu|   (reproduces `nn|agree_on`)
  f  v = nearest map image's centred activation
  g  v = 0                                   (map mean only; reproduces `mean|agree`)
  h  v = m * exp(predicted log centred norm) / |m|, regressor fitted on map images' coordinates only
plus the true activation as a control.  Deterministic: the only random numbers are the CV fold permutation
(RandomState(0)); neighbour order is ascending float64 distance with ties broken by map position.

On Modal: `run(unit, cfg, mi)` (unit = {'site': ...}).  Locally: `python stage_length.py collect <dir>` writes
summary.json from the fetched per-site files.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

PSET, KNAME, K, KNN = 'P2', 'pr300', 16, 15
TAG = f'{PSET}__{KNAME}__L12'
VARIANTS = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']
ALPHAS = [10.0 ** e for e in range(-3, 4)]
KS = [1, 2, 4, 8, 16, 32, 64]
TOL_IMAGES = 2          # per site and variant, images allowed to differ from the stored run


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fit_length(Zm, logn, seed=0, folds=5):
    """Choose ridge (alpha) or kNN mean (k) for log centred norm from map coordinates by 5-fold CV on the map.

    Returns (predict function, selection record).  Ridge on coordinates standardised on the training part."""
    n = len(Zm)
    fold = np.random.RandomState(seed).permutation(n) % folds

    def ridge(Ztr, ytr, alpha):
        mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-12
        A = (Ztr - mu) / sd
        w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (ytr - ytr.mean()))
        return lambda Z: ytr.mean() + ((Z - mu) / sd) @ w

    def knn(Ztr, ytr, k):
        def f(Z):
            d = ((Z ** 2).sum(1)[:, None] + (Ztr ** 2).sum(1)[None] - 2 * Z @ Ztr.T)
            o = np.argsort(d, 1, kind='stable')[:, :k]
            return ytr[o].mean(1)
        return f

    cands = [('ridge', a) for a in ALPHAS] + [('knn', k) for k in KS]
    cv = {}
    for name, p in cands:
        err = np.empty(n)
        for f in range(folds):
            tr, va = fold != f, fold == f
            pred = (ridge if name == 'ridge' else knn)(Zm[tr], logn[tr], p)(Zm[va])
            err[va] = pred - logn[va]
        cv[f'{name}:{p}'] = float((err ** 2).mean())
    best = min(cv, key=cv.get)
    name, p = best.split(':')
    p = float(p) if name == 'ridge' else int(p)
    pred = (ridge if name == 'ridge' else knn)(Zm, logn, p)
    sel = dict(best=best, cv_mse=cv, var_log_norm=float(logn.var()))
    return pred, sel


def run(unit: dict, cfg: dict, mi):
    """unit = {'site': s}; cfg: run (output label, required), force, hash."""
    import torch
    import stage_decode as sd
    t0 = time.time()
    R = Path(mi.R)
    dev = 'cuda'
    assert torch.cuda.is_available()
    site = unit['site']
    out = R / 'length' / cfg['run'] / TAG; out.mkdir(parents=True, exist_ok=True)
    fout = out / f'{site}.npz'
    if fout.exists() and not cfg.get('force'):
        return 'cached'
    files = dict(splits=R / 'splits.npz', acts=R / 'acts/c10' / f'{site}.npy', logits=R / 'acts/c10/logits.npy',
                 modes=R / 'joint' / TAG / 'modes.npz', coords=R / 'joint' / TAG / 'coords_H.npz',
                 stored=R / 'decode' / TAG / f'{site}__{site}.npz',
                 checkpoint=Path(f'/out/runs/{mi.RUN}/checkpoints/step_{mi.STEP}.pt'))
    hashes = {k: sha256(v) for k, v in files.items()} if cfg.get('hash', True) else {}

    sp = dict(np.load(files['splits']))
    idx, hid = sp[PSET], sp['H']
    assert len(np.intersect1d(idx, hid)) == 0 and len(idx) == len(hid) == 2000
    z = np.load(files['modes'])
    sites = [str(s) for s in z['sites']]
    li = sites.index(site)
    cz = np.load(files['coords'])
    assert abs(float(cz['basis']) - float(np.abs(z['vals']).sum())) < 1e-12, 'stale coordinates'
    Z = torch.tensor(z['vecs'][li][:, :K], dtype=sd.DT, device=dev)              # (n, K) map coordinates
    Y = torch.tensor(cz['y'][li][:, :K], dtype=sd.DT, device=dev)                # (m, K) held-out coordinates
    acts = np.load(files['acts'])
    # centring and norms exactly as modal_invert.gram (its outputs are no longer on the volume): float64 mean over
    # the map images, norms of the float64 centred rows, mean stored as float32
    x64 = torch.from_numpy(acts).cuda().double()
    mu64 = x64[torch.from_numpy(idx).cuda()].mean(0)
    nrm = (x64 - mu64).norm(dim=1).cpu().numpy()
    del x64
    mu = mu64.float()
    nt = torch.tensor(nrm[idx], dtype=sd.DT, device=dev)                         # map centred norms
    ns = torch.tensor(nrm[hid], dtype=sd.DT, device=dev)                         # held-out centred norms
    Xc = torch.tensor(acts[idx], device=dev) - mu                                # as stage_decode lines 249-253
    Xn = Xc / nt.float()[:, None]
    xh = torch.tensor(acts[hid], device=dev) - mu                                # held-out centred activations
    lg = np.load(files['logits'])
    logp = torch.log_softmax(torch.tensor(lg[hid], device=dev).double(), 1)
    orig = logp.argmax(1)
    model, _ = mi.load_model()
    shape = mi.SHAPES[site]

    def patch(v):
        xv = mu + v
        with torch.inference_mode():
            outs = [mi.suffix(model, site, xv[a:a + 500].reshape(-1, *shape)) for a in range(0, len(xv), 500)]
        return torch.log_softmax(torch.cat(outs).double(), 1)

    # neighbours, exactly as stage_decode's nn decoder; saved order: ascending distance, ties -> lower map position
    W = sd.w_nn(Z, Y, KNN)
    D = torch.cdist(Y, Z).cpu().numpy()
    order = np.argsort(D, 1, kind='stable')[:, :KNN]
    dist = np.take_along_axis(D, order, 1)
    Wset = W.cpu().numpy() > 0
    set_ok = bool((Wset.sum(1) == KNN).all() and Wset[np.arange(len(hid))[:, None], order].all())
    nbr = torch.tensor(order, device=dev)

    Wf = W.float()
    m = Wf @ Xc                                                                   # plain mean (stage_decode line 295)
    u = Wf @ Xn                                                                   # unit-neighbour mean (line 289)
    nm = m.norm(dim=1, keepdim=True).clamp_min(1e-12)
    nu = u.norm(dim=1, keepdim=True).clamp_min(1e-12)
    L_med = float(np.median(nrm[idx]))                                           # mean of the middle two (n even)
    L_nbr = nt[nbr].mean(1)
    predf, hsel = fit_length(z['vecs'][li][:, :K].astype(np.float64), np.log(nrm[idx]))
    L_h = torch.tensor(np.exp(predf(cz['y'][li][:, :K].astype(np.float64))), dtype=sd.DT, device=dev)
    target = dict(b=torch.full_like(ns, L_med), c=ns, d=L_nbr, h=L_h)              # intended lengths of the rescalings
    V = dict(a=m, b=m * (L_med / nm), c=m * (ns.float()[:, None] / nm), d=m * (L_nbr.float()[:, None] / nm),
             e=ns.float()[:, None] * u / nu, f=Xc[nbr[:, 0]], g=torch.zeros_like(m),
             h=m * (L_h.float()[:, None] / nm))                                  # e: as stage_decode line 307

    res = dict(nbr_pos=order.astype(np.int16), nbr_id=idx[order].astype(np.int32), nbr_dist=dist,
               h_ids=hid, map_ids=idx, h_label=sp['labels'][hid], map_label=sp['labels'][idx],
               h_orig=orig.cpu().numpy(), map_orig=lg[idx].argmax(1),
               h_norm=nrm[hid], map_norm=nrm[idx], map_mean=mu.cpu().numpy(),
               cos_m_u=((m.double() * u.double()).sum(1) / (nm * nu)[:, 0].double()).cpu().numpy(),
               len_b=np.full(len(hid), L_med), len_d=L_nbr.cpu().numpy(), len_h=L_h.cpu().numpy())
    xhd = xh.double(); xhn = xhd.norm(dim=1); mdir = m.double() / m.double().norm(dim=1, keepdim=True)
    dir_err, len_err = {}, {}
    finite = bool(torch.isfinite(m).all() and torch.isfinite(u).all() and (nm > 1e-6).all() and (nu > 1e-6).all())
    for k, v in V.items():
        finite &= bool(torch.isfinite(v).all())
        lp = patch(v)
        res[f'{k}|agree'] = (lp.argmax(1) == orig).cpu().numpy()
        res[f'{k}|pred'] = lp.argmax(1).to(torch.int8).cpu().numpy()
        vd = v.double(); nv = vd.norm(dim=1)
        cos = (vd * xhd).sum(1) / (nv * xhn)
        res[f'{k}|cos'] = torch.where(nv > 0, cos, torch.full_like(cos, float('nan'))).cpu().numpy()
        res[f'{k}|ratio'] = (nv / ns).cpu().numpy()
        res[f'{k}|kl'] = (logp.exp() * (logp - lp)).sum(1).cpu().numpy()
        if k in target:                       # same direction as m, intended length
            dir_err[k] = float((vd / nv[:, None] - mdir).norm(dim=1).max())
            len_err[k] = float((nv / target[k] - 1).abs().max())
    lp = patch(xh)
    res['true|agree'] = (lp.argmax(1) == orig).cpu().numpy()
    res['true|kl'] = (logp.exp() * (logp - lp)).sum(1).cpu().numpy()
    res['a|cap'] = (1 - ((m.double() - xhd) ** 2).sum(1) / ns ** 2).cpu().numpy()

    # checks against the earlier run (per image, exact for top-class agreement)
    st = np.load(files['stored'])

    def bad(x, y):
        return [int(i) for i in np.where(x != y)[0]]

    def maxdiff(x, y):
        return float(np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64)).max())

    chk = dict(
        set_ok=set_ok, finite=finite,
        diff_a=bad(res['a|agree'], st['H|16|nn|agree']), diff_e=bad(res['e|agree'], st['H|16|nn|agree_on']),
        diff_g=bad(res['g|agree'], st['H|0|mean|agree']),
        diff_f_class=bad(res['f|pred'], res['map_orig'][order[:, 0]]),     # nearest image replays its own class
        kl_a=maxdiff(res['a|kl'], st['H|16|nn|kl']), kl_e=maxdiff(res['e|kl'], st['H|16|nn|kl_on']),
        kl_g=maxdiff(res['g|kl'], st['H|0|mean|kl']), kl_true=float(np.abs(res['true|kl']).max()),
        cos_a=maxdiff(res['a|cos'], st['H|16|nn|cos_raw']), cos_e=maxdiff(res['e|cos'], st['H|16|nn|cos']),
        cap_a=maxdiff(res['a|cap'], st['H|16|nn|cap_raw']),
        dir_err=dir_err, len_err=len_err, ratio_e=float(np.abs(res['e|ratio'] - 1).max()),
        true_agree=float(res['true|agree'].mean()))
    ok = (set_ok and finite and not (chk['diff_a'] or chk['diff_e'] or chk['diff_g'] or chk['diff_f_class'])
          and max(chk['kl_a'], chk['kl_e'], chk['kl_g']) < 1e-3 and chk['kl_true'] < 1e-6
          and chk['cos_a'] < 1e-4 and chk['cos_e'] < 1e-4 and chk['cap_a'] < 1e-3
          and max(dir_err.values()) < 1e-5 and max(len_err.values()) < 1e-5 and chk['ratio_e'] < 1e-5
          and chk['true_agree'] == 1.0)
    meta = dict(unit=unit, run=cfg['run'], site=site, tag=TAG, K=K, knn=KNN, checks=chk, ok=bool(ok), L_med=L_med,
                h_sel=hsel, hashes=hashes, files={k: str(v) for k, v in files.items()},
                gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                code_sha256={n: sha256(Path(__file__).parent / n) for n in ('stage_length.py', 'stage_decode.py')},
                seconds=time.time() - t0)
    np.savez(fout, **res)
    (out / f'{site}.json').write_text(json.dumps(meta, indent=1))
    mi.vol.commit()                                   # also on failure, so the diagnostics can be inspected
    if not ok:
        raise AssertionError(f'{site}: reproduction checks failed: {chk}')
    return dict(site=site, ok=ok, seconds=meta['seconds'], gpu=meta['gpu'])


# ------------------------------------------------------------------ local: summary.json

def collect(d, run_meta=None):
    """Summarise fetched per-site files in d; refuses unless all 11 sites are present, from one run, and passed."""
    d = Path(d)
    A = ['stem'] + [f'b{i}' for i in range(1, 10)] + ['pool']
    metas = {s: json.loads((d / f'{s}.json').read_text()) for s in A}
    runs = {m['run'] for m in metas.values()}
    assert len(runs) == 1 and all(m['ok'] for m in metas.values()), (runs, {s: m['ok'] for s, m in metas.items()})
    summ = dict(run=runs.pop(), sites=A, layer={s: (i + 1 if s != 'pool' else 'pooled') for i, s in enumerate(A)},
                n_images=None, per_site={})
    for s in A:
        z = np.load(d / f'{s}.npz'); meta = metas[s]
        summ['n_images'] = int(len(z['h_ids']))
        row = {}
        for k in VARIANTS:
            row[k] = dict(agree_pct=100 * float(z[f'{k}|agree'].mean()), cos_mean=float(np.nanmean(z[f'{k}|cos'])),
                          ratio_mean=float(z[f'{k}|ratio'].mean()), ratio_median=float(np.median(z[f'{k}|ratio'])),
                          kl_median=float(np.median(z[f'{k}|kl'])))
        lt = np.log(z['h_norm'])
        row['length_pred_rmse_log'] = {k: float(np.sqrt(((np.log(z[f'len_{k}']) - lt) ** 2).mean())) for k in 'bdh'}
        row['length_pred_rmse_log']['sd_log_true'] = float(lt.std())
        row['h_selection'] = meta['h_sel']['best']
        row['h_cv_mse'] = meta['h_sel']['cv_mse'][meta['h_sel']['best']]
        row['map_var_log_norm'] = meta['h_sel']['var_log_norm']
        row['cos_m_u_mean'] = float(z['cos_m_u'].mean())
        row['true_agree_pct'] = 100 * float(z['true|agree'].mean())
        row['checks'] = meta['checks']; row['gpu'] = meta['gpu']
        rng = np.random.RandomState(0)                    # paired bootstrap over images, 95% interval
        bs = rng.randint(0, len(lt), (2000, len(lt)))
        for p, q in (('c', 'a'), ('b', 'a'), ('d', 'a'), ('h', 'a'), ('e', 'c'), ('f', 'c')):
            diff = z[f'{p}|agree'].astype(float) - z[f'{q}|agree'].astype(float)
            row[f'diff_{p}_minus_{q}_pct'] = [100 * float(diff.mean())] + list(100 * np.percentile(diff[bs].mean(1), [2.5, 97.5]))
        summ['per_site'][s] = row
    (d / 'summary.json').write_text(json.dumps(summ, indent=1))
    meta = dict(run_meta or {}, per_site={s: {k: m[k] for k in ('hashes', 'code_sha256', 'gpu', 'torch', 'seconds', 'files', 'L_med')}
                                          for s, m in metas.items()})
    (d / 'meta.json').write_text(json.dumps(meta, indent=1))
    return summ


if __name__ == '__main__':
    if sys.argv[1] == 'collect':          # collect <dir> [<run meta json>]
        collect(sys.argv[2], json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else None)
