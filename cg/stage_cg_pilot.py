"""Centroid patching (cg/SPEC.md): does the network treat a cluster's members alike?

Runs on Modal (cg/modal_cg.py) as run(unit, cfg) in a GPU container; the xp/ helpers (common, xlib, dm) and
spacetime.py are on the path.

Unit {'net', 'fit', 'eval', 'site'}: clusters and centroids are fitted on image set `fit`, scored on the disjoint
set `eval`, with the source site `site` (where activations are replaced).  Output:
    /results/cg/units/<net>/<fit>-<eval>/<site>.npz   (+ .json summary)

Conventions
-----------
* Activations: raw (uncentred) post-ReLU block outputs, flattened, float32 network passes.  "Cosine space" at a
  site: centred on the fit-set mean, rows normalised (what the graph and the embedding see).
* D_m = rms distance of the fit set's raw activations to their mean at site m: one common unit for every method.
* Patch of eval image i towards centroid c: x_a = (1 - a) x_i + a c, a in ALPHAS.  Two centroids: 'raw' (plain mean
  of the fit members' raw activations) and 'resc' (that mean rescaled to the members' median raw norm).
  'med': the real fit member nearest the raw mean (a = 1 only).
* Output change: KL(p_clean(i) || p_patched(i)) in nats; top-1 kept = argmax unchanged.  disp = a |x_i - c| / D_l.
* Commutation defect of a set S of eval images (fixed membership, all assigned at the source site):
  delta_m(S) = |F_{l->m}(mean_l S) - mean_m S| / D_m for every later site m; radius_l(S) = rms |x - mean_l S| / D_l.
  'raw' uses mean_l S, 'resc' that mean rescaled to the members' median norm.

Methods (cluster count matched to the through-depth pair clusters' count at the source site, k_l):
  td_pairs  k-means on (image, site) pairs of the prefix operator (sites stem..l, knn15, t = t*), heat-weighted
            coordinates plus the slice-constant depth modes below the cut-off (the mainline clusters); membership
            = the label of the pair (i, l); clusters with fewer than MIN_FIT fit members at l are dropped.
            Eval images: Nystrom coordinates on the prefix chain, nearest centroid among the kept clusters.
  td_traj   k-means on the prefix trajectories (an image's heat-weighted coordinates at all prefix sites,
            concatenated), k = k_l.
  td_site   k-means on the prefix coordinates at site l only, k = k_l.
  sph       spherical k-means on the cosine-space activations at l, k = k_l; eval: largest cosine to a centroid.
  rand      td_pairs labels permuted over the fit images (sizes matched exactly), eval labels permuted likewise.
  ball      eval image i: its s_i nearest fit images by cosine at l, s_i = fit size of i's td_pairs cluster.
            (Defect sets: s_i nearest eval images of a sampled eval image.)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

R = '/results'
ALPHAS = (0.25, 0.5, 0.75, 1.0)
MIN_FIT = 5            # a cluster must have this many fit members at the source site
MIN_EVAL = 5           # a defect set must have this many eval members
K_MODES = 24
N_BALL_SETS = 300
METHODS = ['td_pairs', 'td_traj', 'td_site', 'sph', 'rand', 'ball']


# ------------------------------------------------------------------ image sets

def image_sets():
    """Disjoint sets of 2,000 CIFAR-10 test images (200 per class): P (the published probe), H, P2, H2."""
    pz = np.load(Path(R) / 'probes.npz')
    y = np.load(Path(R) / 'data/c10/test_y.npy')
    p = np.sort(pz['c10_idx'])
    rest = np.setdiff1d(np.arange(len(y)), p)
    rng = np.random.default_rng(20261210)
    out = dict(P=p, H=[], P2=[], H2=[])
    for c in range(10):
        idx = rng.permutation(rest[y[rest] == c])
        for j, name in enumerate(('H', 'P2', 'H2')):
            out[name].append(idx[200 * j:200 * (j + 1)])
    for name in ('H', 'P2', 'H2'):
        out[name] = np.sort(np.concatenate(out[name]))
    allidx = np.concatenate(list(out.values()))
    assert len(np.unique(allidx)) == 8000
    return out, y


def load_images(idx):
    import torch
    x = np.load(Path(R) / 'data/c10/test_x.npy', mmap_mode='r')[idx]
    return torch.from_numpy(np.ascontiguousarray(x)).float() / 255


def extract(model, mean, std, x01, bs=250):
    """[pixels, stem, b1..b9, pool, logits] raw activations, flattened, float32 on the GPU."""
    import torch
    from common import activations, normalize
    parts = None
    with torch.inference_mode():
        for at in range(0, len(x01), bs):
            a = activations(model, normalize(x01[at:at + bs].cuda(), mean, std))
            a = [t.flatten(1).float() for t in a]
            parts = [[t] for t in a] if parts is None else [p + [t] for p, t in zip(parts, a)]
    return [torch.cat(p) for p in parts]


def save_acts(net, name, acts, idx):
    """Raw activations to /results/cg/acts/<net>/<name>/<site>.npy (float32), unless present."""
    from common import ALL_SITES
    d = Path(R) / 'cg' / 'acts' / net / name
    if (d / 'DONE').exists():
        return str(d)
    d.mkdir(parents=True, exist_ok=True)
    for s, a in zip(ALL_SITES, acts):
        np.save(d / f'{s}.npy', a.cpu().numpy().astype(np.float32))
    np.save(d / 'test_idx.npy', idx)
    (d / 'DONE').write_text(json.dumps(dict(sites=ALL_SITES, n=len(idx), dtype='float32',
                                            what='raw activations, flattened, eval mode; pixels = normalised input')))
    return str(d)


# ------------------------------------------------------------------ clustering helpers

def kmeans_best(x, k, starts=6, seed=0):
    """scipy kmeans2 (minit ++), best of `starts` by within-cluster SSE; empty clusters allowed to fail a start."""
    from scipy.cluster.vq import kmeans2
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(starts):
        cen, lab = kmeans2(x, k, minit='++', seed=int(rng.integers(1 << 30)))
        if len(np.unique(lab)) < k:
            continue
        sse = float(((x - cen[lab]) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, cen, lab)
    if best is None:
        raise RuntimeError(f'k-means found no start with {k} non-empty clusters')
    return best[2], best[1]


def nearest(x, cen):
    return ((x ** 2).sum(1)[:, None] - 2 * x @ cen.T + (cen ** 2).sum(1)[None]).argmin(1)


def sph_kmeans(u, k, starts=6, iters=60, seed=0):
    """Spherical k-means on unit rows u (torch, GPU).  Returns labels (numpy) and unit centroids (torch)."""
    import torch
    g = torch.Generator(device='cpu').manual_seed(seed)
    n = len(u)
    best = None
    for _ in range(starts):
        cen = u[[int(torch.randint(n, (1,), generator=g))]]
        for _ in range(k - 1):                                    # k-means++ on 1 - cos
            d = (1 - u @ cen.T).min(1).values.clamp_min(0).cpu().double()
            cen = torch.cat([cen, u[[int(torch.multinomial(d / d.sum(), 1, generator=g))]]])
        for _ in range(iters):
            lab = (u @ cen.T).argmax(1)
            new = torch.zeros_like(cen).index_add_(0, lab, u)
            empty = new.norm(dim=1) == 0
            new[empty] = cen[empty]
            new = new / new.norm(dim=1, keepdim=True)
            if (new - cen).norm() < 1e-7:
                cen = new
                break
            cen = new
        lab = (u @ cen.T).argmax(1)
        score = float((u * cen[lab]).sum())
        if len(torch.unique(lab)) == k and (best is None or score > best[0]):
            best = (score, lab.cpu().numpy(), cen)
    if best is None:
        raise RuntimeError(f'spherical k-means found no start with {k} non-empty clusters')
    return best[1], best[2]


def depth_modes(nl, n, t, cut):
    """Heat-weighted slice-constant depth modes below the cut-off (as sets_kmeans.coordinates): (nl, n_depth)."""
    mu = 4 * np.sin(np.pi * np.arange(1, nl) / (2 * nl)) ** 2 * t
    keep = mu <= cut
    tv = np.stack([np.cos(np.pi * j * (np.arange(nl) + .5) / nl) * np.sqrt(2 / (nl * n)) for j in range(1, nl)], 1)
    return (tv[:, keep] * np.exp(-mu[keep])[None, :])          # (nl, n_depth): value at each slice


# ------------------------------------------------------------------ main

def run(unit, cfg):
    import torch
    import xlib
    from common import SITES, SHAPES, load_net, suffix_all
    t0 = time.time()
    net, fitn, evaln, site = unit['net'], unit['fit'], unit['eval'], unit['site']
    targets = cfg.get('targets', [8, 16])
    out_d = Path(R) / 'cg' / 'units' / net / f'{fitn}-{evaln}'
    out_d.mkdir(parents=True, exist_ok=True)
    if (out_d / f'{site}.json').exists() and not cfg.get('force'):
        return 'cached'
    sets, ytest = image_sets()
    model, mean, std = load_net(net)
    accF = extract(model, mean, std, load_images(sets[fitn]))
    accE = extract(model, mean, std, load_images(sets[evaln]))
    if unit.get('save_acts'):
        save_acts(net, fitn, accF, sets[fitn]); save_acts(net, evaln, accE, sets[evaln])
    A_F, A_E = accF[1:], accE[1:]                            # SITES order: stem, b1..b9, pool, logits
    del accF, accE
    l = SITES.index(site)
    nF, nE = len(A_F[0]), len(A_E[0])
    yE = ytest[sets[evaln]]
    D = [float(((a - a.mean(0)) ** 2).sum(1).mean().sqrt()) for a in A_F]
    logp_clean = torch.log_softmax(A_E[-1].double(), 1)
    top_clean = logp_clean.argmax(1)
    info = dict(unit=unit, D=D, acc_eval=float((top_clean.cpu().numpy() == yE).mean()))

    # ---- cosine space and the prefix operator (sites stem..l)
    Cs, cross, unitF, unitE = [], [], None, None
    for s in range(l + 1):
        C, mu, _, xn = xlib.probe_gram(A_F[s].double())
        cc, _ = xlib.cross_cos(A_E[s].double(), mu, xn)
        Cs.append(C.cpu().numpy()); cross.append(cc)
        if s == l:
            unitF = xn.float()
            unitE = ((A_E[s].double() - mu) / (A_E[s].double() - mu).norm(dim=1, keepdim=True)).float()
    t1 = time.time()
    kers = xlib.site_kernels(Cs, 'knn15')
    eigs = xlib.site_spectra(kers)
    nl = l + 1
    op = xlib.fit_op(kers, eigs, list(range(nl)), K=K_MODES, R=8)
    ext = xlib.Ext(op)
    emb = ext.embed(cross)
    vals, vecs = op['vals'], op['vecs']
    hF = vecs * np.exp(-vals)[None, None, :]                  # (nl, nF, K)
    hE = emb['y'].astype(np.float64) * np.exp(-vals)[None, None, :]
    dm_ = depth_modes(nl, nF, float(op['t']), float(vals[-1]))
    info.update(t=float(op['t']), vals=vals.tolist(), n_depth=int(dm_.shape[1]), op_s=time.time() - t1,
                ext_cond_max=float(ext.cond.max()))
    # Nystrom check: eval coordinates' scale against the fit set's at the source site
    info['ny_scale'] = float(np.sqrt((emb['y'][l] ** 2).sum(1).mean() / (vecs[l] ** 2).sum(1).mean()))
    pairF = np.concatenate([hF, np.repeat(dm_[:, None, :], nF, 1)], 2)              # (nl, nF, K + depth)
    pairE_l = np.concatenate([hE[l], np.repeat(dm_[l][None], nE, 0)], 1)

    # ---- partitions
    def td_pairs(target):
        """Smallest k_total (step 1 from target) whose clustering keeps >= target clusters at l."""
        X = pairF.reshape(nl * nF, -1)
        k_tot = target
        while True:
            lab, cen = kmeans_best(X, k_tot)
            labl = lab.reshape(nl, nF)[l]
            cnt = np.bincount(labl, minlength=k_tot)
            keep = np.where(cnt >= MIN_FIT)[0]
            if len(keep) >= target or k_tot > 20 * target:
                break
            k_tot += max(1, target // 4)
        remap = -np.ones(k_tot, int); remap[keep] = np.arange(len(keep))
        labF = remap[labl]
        labE = keep[nearest(pairE_l, cen[keep])]
        return labF, remap[labE], dict(k_total=int(k_tot), k_l=int(len(keep)), dropped_fit=int((labF < 0).sum()))

    results = {}
    for target in targets:
        t2 = time.time()
        rng = np.random.default_rng(1000 + target)
        P = {}
        P['td_pairs'] = td_pairs(target)
        k = P['td_pairs'][2]['k_l']
        lab, cen = kmeans_best(hF.transpose(1, 0, 2).reshape(nF, -1), k)
        P['td_traj'] = (lab, nearest(hE.transpose(1, 0, 2).reshape(nE, -1), cen), {})
        lab, cen = kmeans_best(hF[l], k)
        P['td_site'] = (lab, nearest(hE[l], cen), {})
        lab, cenu = sph_kmeans(unitF, k)
        P['sph'] = (lab, (unitE @ cenu.T).argmax(1).cpu().numpy(), {})
        labF0, labE0 = P['td_pairs'][0], P['td_pairs'][1]
        pf = labF0.copy(); okf = pf >= 0; pf[okf] = rng.permutation(pf[okf])
        P['rand'] = (pf, rng.permutation(labE0), {})
        sizeF = np.bincount(labF0[labF0 >= 0], minlength=k)
        s_i = sizeF[labE0]                                     # ball size per eval image
        res = dict(k_l=k, td_pairs_info=P['td_pairs'][2], partition_s=time.time() - t2)

        # ---- centroids per eval image (fit space, raw activations at l)
        xF, xE = A_F[l], A_E[l]
        nrmF = xF.norm(dim=1)
        cents = {}
        for m, (labF, labE, _) in P.items():
            labF_t = torch.as_tensor(labF, device=xF.device)
            ok = labF_t >= 0
            kk = int(labF.max()) + 1
            S = torch.zeros(kk, xF.shape[1], device=xF.device).index_add_(0, labF_t[ok], xF[ok])
            cnt = torch.bincount(labF_t[ok], minlength=kk).float()
            mean_ = S / cnt[:, None]
            med = torch.stack([nrmF[labF_t == j].median() if (labF_t == j).any() else torch.tensor(1.0, device=xF.device) for j in range(kk)])
            resc = mean_ * (med / mean_.norm(dim=1))[:, None]
            # medoid: fit member nearest the raw mean
            medoid = torch.empty(kk, dtype=torch.long, device=xF.device)
            for j in range(kk):
                idx = torch.where(labF_t == j)[0]
                medoid[j] = idx[((xF[idx] - mean_[j]) ** 2).sum(1).argmin()]
            le = torch.as_tensor(labE, device=xF.device)
            cents[m] = dict(raw=mean_[le], resc=resc[le], med=xF[medoid[le]],
                            size=cnt[le].cpu().numpy(), radius=None)
        # balls: s_i nearest fit images by cosine at l
        simEF = unitE @ unitF.T
        order = simEF.argsort(1, descending=True)
        braw = torch.empty_like(xE); bres = torch.empty_like(xE); bmed = torch.empty_like(xE)
        for i in range(nE):
            idx = order[i, :int(s_i[i])]
            mu_ = xF[idx].mean(0)
            braw[i] = mu_
            bres[i] = mu_ * (nrmF[idx].median() / mu_.norm())
            bmed[i] = xF[idx[((xF[idx] - mu_) ** 2).sum(1).argmin()]]
        cents['ball'] = dict(raw=braw, resc=bres, med=bmed, size=s_i.astype(float))
        del simEF, order

        # ---- patching
        def run_logits(h):
            outs = []
            with torch.inference_mode():
                for at in range(0, len(h), 500):
                    hb = h[at:at + 500].view(-1, *SHAPES[site])
                    outs.append(suffix_all(model, site, hb)[-1].double())
            return torch.cat(outs)

        def score(logits):
            lp = torch.log_softmax(logits, 1)
            kl = (logp_clean.exp() * (logp_clean - lp)).sum(1)
            return kl.cpu().numpy(), (lp.argmax(1) == top_clean).cpu().numpy()

        patch = {}
        for m, c in cents.items():
            r = dict(kl=np.zeros((2, len(ALPHAS), nE)), kept=np.zeros((2, len(ALPHAS), nE), bool),
                     disp=np.zeros((2, len(ALPHAS), nE)), size=c['size'])
            for v, key in enumerate(('raw', 'resc')):
                dvec = c[key] - xE
                dn = dvec.norm(dim=1).cpu().numpy() / D[l]
                for a_i, a in enumerate(ALPHAS):
                    kl, kept = score(run_logits(xE + a * dvec))
                    r['kl'][v, a_i], r['kept'][v, a_i], r['disp'][v, a_i] = kl, kept, a * dn
            kl, kept = score(run_logits(c['med']))
            r['kl_med'], r['kept_med'] = kl, kept
            r['disp_med'] = (c['med'] - xE).norm(dim=1).cpu().numpy() / D[l]
            patch[m] = r

        # ---- commutation defect on eval sets
        def eval_sets(m):
            if m == 'ball':
                cs = rng.choice(nE, min(N_BALL_SETS, nE), replace=False)
                simEE = unitE[cs] @ unitE.T
                return [simEE[j].argsort(descending=True)[:int(s_i[c_])].cpu().numpy() for j, c_ in enumerate(cs)]
            labE = P[m][1]
            return [np.where(labE == j)[0] for j in np.unique(labE[labE >= 0]) if (labE == j).sum() >= MIN_EVAL]

        later = list(range(l + 1, len(SITES)))
        defect = {}
        for m in P.keys() | {'ball'}:
            S_ = eval_sets(m)
            means = torch.stack([xE[torch.as_tensor(s, device=xE.device)].mean(0) for s in S_])
            meds = torch.stack([xE[torch.as_tensor(s, device=xE.device)].norm(dim=1).median() for s in S_])
            resc = means * (meds / means.norm(dim=1))[:, None]
            rad = np.array([float(((xE[torch.as_tensor(s, device=xE.device)] - means[j]) ** 2).sum(1).mean().sqrt()) / D[l]
                            for j, s in enumerate(S_)])
            d = np.zeros((2, len(S_), len(later)))
            for v, h in enumerate((means, resc)):
                with torch.inference_mode():
                    outs = suffix_all(model, site, h.view(-1, *SHAPES[site]))
                for mi, ms in enumerate(later):
                    tgt = torch.stack([A_E[ms][torch.as_tensor(s, device=xE.device)].mean(0) for s in S_])
                    d[v, :, mi] = ((outs[mi].flatten(1).float() - tgt).norm(dim=1) / D[ms]).cpu().numpy()
            defect[m] = dict(delta=d, radius=rad, size=np.array([len(s) for s in S_]),
                             purity=np.array([np.bincount(yE[s], minlength=10).max() / len(s) for s in S_]))
        res['patch'], res['defect'], res['sites_after'] = patch, defect, [SITES[i] for i in later]
        res['labels'] = {m: (P[m][0], P[m][1]) for m in P}
        res['seconds'] = time.time() - t2
        results[target] = res

    # ---- save
    arrs = dict(D=np.array(D), alphas=np.array(ALPHAS), eval_y=yE, top_clean=top_clean.cpu().numpy(),
                targets=np.array(targets))
    summ = dict(info=info, targets={})
    for target, res in results.items():
        pre = f't{target}_'
        arrs[pre + 'sites_after'] = np.array(res['sites_after'])
        for m, r in res['patch'].items():
            for key, a in r.items():
                arrs[f'{pre}patch_{m}_{key}'] = np.asarray(a)
        for m, r in res['defect'].items():
            for key, a in r.items():
                arrs[f'{pre}defect_{m}_{key}'] = np.asarray(a)
        for m, (lf, le) in res['labels'].items():
            arrs[f'{pre}labF_{m}'], arrs[f'{pre}labE_{m}'] = lf, le
        s = dict(k_l=res['k_l'], td_pairs=res['td_pairs_info'], seconds=res['seconds'], methods={})
        for m, r in res['patch'].items():
            dd = res['defect'][m]
            s['methods'][m] = dict(
                kl_resc_a1_median=float(np.median(r['kl'][1, -1])), kl_raw_a1_median=float(np.median(r['kl'][0, -1])),
                kept_resc_a1=float(r['kept'][1, -1].mean()), kept_raw_a1=float(r['kept'][0, -1].mean()),
                kept_med=float(r['kept_med'].mean()), disp_resc_a1_median=float(np.median(r['disp'][1, -1])),
                defect_raw_logits_median=float(np.median(dd['delta'][0, :, -1])),
                defect_resc_logits_median=float(np.median(dd['delta'][1, :, -1])),
                radius_median=float(np.median(dd['radius'])), n_sets=int(len(dd['size'])))
        summ['targets'][str(target)] = s
    summ['seconds'] = time.time() - t0
    np.savez_compressed(out_d / f'{site}.npz', **arrs)
    (out_d / f'{site}.json').write_text(json.dumps(summ, indent=1, default=float))
    return summ
