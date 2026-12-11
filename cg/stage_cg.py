"""Centroid patching (cg/SPEC.md): does the network treat a cluster's members alike?

Runs on Modal (cg/modal_cg.py) as run(unit, cfg) in a GPU container; the xp/ helpers (common, xlib, dm) and
spacetime.py are on the path.  The pilot version of this file is cg/stage_cg_pilot.py.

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

Methods.  k_l = number of reference clusters at the source site (td_pairs; at the stem, where there is no prefix
chain, persite); every other partition is asked for k_l clusters.
  td_pairs  k-means on (image, site) pairs of the prefix operator (sites stem..l, knn15, t = t*), heat-weighted
            coordinates phi = modes * exp(-lambda) plus the slice-constant depth modes below the cut-off (the mainline
            clusters, sets_kmeans.coordinates); membership = the label of the pair (i, l); clusters with fewer than
            MIN_FIT fit members at l are dropped; k_total raised until k_l reaches the target.  Eval: Nystrom
            coordinates on the prefix chain (xlib.Ext), nearest centroid among the kept clusters.
  td_traj   k-means on prefix trajectories (heat-weighted coordinates at all prefix sites, concatenated).
  td_site   k-means on the prefix coordinates at site l only.
  td_full   as td_pairs on the full chain stem..logits, asked for k_l (descriptive: uses later sites and the output,
            for fitting and for assigning eval images).
  td_full_src  td_full's fit labels; eval images assigned from the source activation only (majority of the VOTE_K
            nearest kept fit images by cosine at l).  Run separately (cfg tag 'src').
  persite   k-means on site l's own walk modes (first R_SITE nontrivial), weighted exp(-(1 - lam_P)/(2 c_l)) (the
            t -> 0 limit of the operator).  Eval: Nystrom (rows @ vec / lam_P, xlib.Ext site_y).
  avgwalk   the same on the average of the walks at sites max(0, l - 2)..l.  Eval: averaged rows.
  sph       spherical k-means on the cosine-space activations at l.  Eval: largest cosine to a centroid.
  pca       k-means on the first 32 principal components of the centred raw activations at l.
  sc_act    Michaud et al. 2023 (QDG; their repo experiments/clustering-0): angular similarity
            A = 1 - arccos(C)/pi of the cosine Gram C at l, sklearn SpectralClustering(affinity='precomputed',
            n_init=30).  Eval: majority of the VOTE_K nearest fit images by cosine.
  sc_grad   the same on unit-normalised per-sample gradients of the cross-entropy loss (true label) w.r.t. all
            parameters except BatchNorm's (their recipe excludes LayerNorm and embeddings; no centring).
  logit     k-means on the fit logits (uses the output).  Eval: nearest centroid.
  class     the true labels (10 clusters whatever k_l; uses the answer).
  rand      the reference labels permuted over the fit images (sizes matched exactly), eval labels likewise.
  ball      eval image i: its s_i nearest fit images by cosine at l, s_i = fit size of i's reference cluster.
  pixball   the same with nearest by cosine in pixel space (centred normalised input).
  Defect sets for the ball methods: s_i nearest eval images of N_BALL_SETS sampled eval images.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

R = '/results'
ALPHAS = (0.25, 0.5, 0.75, 1.0)
MIN_FIT = 5            # a cluster must have this many fit members at the source site
MIN_EVAL = 5           # a defect set must have this many eval members
K_MODES = 24
R_SITE = 24
N_BALL_SETS = 300
VOTE_K = 15
AVG_WINDOW = 3
KM_STARTS = 6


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


def grad_vectors(model, mean, std, x01, y, bs=50):
    """Unit-normalised per-sample gradients of the cross-entropy (true label) w.r.t. all non-BatchNorm parameters:
    (n, P) float32 on the GPU (model in eval mode, so BatchNorm uses its running statistics)."""
    import torch
    from torch.func import functional_call, grad, vmap
    from common import normalize
    bn = {f'{mn}.{pn}' if mn else pn for mn, m in model.named_modules()
          if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for pn, _ in m.named_parameters(recurse=False)}
    allp = {k: v.detach() for k, v in model.named_parameters()}
    train = {k: v for k, v in allp.items() if k not in bn}
    fixed = {k: v for k, v in allp.items() if k in bn}
    fixed.update({k: v.detach() for k, v in model.named_buffers()})

    def loss(p, x, t):
        out = functional_call(model, (p, fixed), (x[None],))
        return torch.nn.functional.cross_entropy(out, t[None])

    g = vmap(grad(loss), in_dims=(None, 0, 0))
    rows = []
    for at in range(0, len(x01), bs):
        xb = normalize(x01[at:at + bs].cuda(), mean, std)
        tb = torch.as_tensor(y[at:at + bs], device='cuda').long()
        gb = g(train, xb, tb)
        v = torch.cat([gb[k].flatten(1) for k in train], 1).float()
        rows.append(v / v.norm(dim=1, keepdim=True).clamp_min(1e-30))
    return torch.cat(rows), len(train), sum(v.numel() for v in train.values())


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
                                            what='raw activations, flattened, eval mode; pixels = normalised input; '
                                                 'rows follow test_idx (CIFAR-10 test-set indices)')))
    return str(d)


# ------------------------------------------------------------------ clustering helpers

def kmeans_t(x, k, starts=KM_STARTS, iters=200, seed=0):
    """Lloyd's k-means with k-means++ starts on the GPU (float64); best start by within-cluster SSE.
    Returns labels (n,) and centroids (k', d) as numpy, empty clusters removed and labels made contiguous."""
    import torch
    X = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float64, device='cuda')
    n = len(X)
    g = torch.Generator(device='cpu').manual_seed(seed)
    x2 = (X ** 2).sum(1)
    best = None
    for _ in range(starts):
        j0 = int(torch.randint(n, (1,), generator=g))
        cen = X[[j0]]
        dmin = (x2 - 2 * X @ X[j0] + x2[j0]).clamp_min(0)
        for _ in range(k - 1):
            j = int(torch.multinomial((dmin / dmin.sum()).cpu(), 1, generator=g))
            cen = torch.cat([cen, X[[j]]])
            dmin = torch.minimum(dmin, (x2 - 2 * X @ X[j] + x2[j]).clamp_min(0))
        lab = None
        for _ in range(iters):
            new = (x2[:, None] - 2 * X @ cen.T + (cen ** 2).sum(1)[None]).argmin(1)
            if lab is not None and torch.equal(new, lab):
                break
            lab = new
            cnt = torch.bincount(lab, minlength=k).double()
            s = torch.zeros_like(cen).index_add_(0, lab, X)
            cen = torch.where((cnt > 0)[:, None], s / cnt.clamp_min(1)[:, None], cen)
        d = x2[:, None] - 2 * X @ cen.T + (cen ** 2).sum(1)[None]
        lab = d.argmin(1)
        sse = float(d.gather(1, lab[:, None]).clamp_min(0).sum())
        if best is None or sse < best[0]:
            best = (sse, lab.cpu().numpy(), cen.cpu().numpy())
    lab, cen = best[1], best[2]
    used = np.unique(lab)
    remap = -np.ones(len(cen), int); remap[used] = np.arange(len(used))
    return remap[lab], cen[used]


def nearest(x, cen):
    return ((x ** 2).sum(1)[:, None] - 2 * x @ cen.T + (cen ** 2).sum(1)[None]).argmin(1)


def sph_kmeans(u, k, starts=KM_STARTS, iters=100, seed=0):
    """Spherical k-means on unit rows u (torch, GPU).  Returns labels (numpy) and unit centroids (torch)."""
    import torch
    g = torch.Generator(device='cpu').manual_seed(seed)
    n = len(u)
    best = None
    for _ in range(starts):
        cen = u[[int(torch.randint(n, (1,), generator=g))]]
        dmin = (1 - u @ cen[0]).clamp_min(0)
        for _ in range(k - 1):
            j = int(torch.multinomial((dmin / dmin.sum()).double().cpu(), 1, generator=g))
            cen = torch.cat([cen, u[[j]]])
            dmin = torch.minimum(dmin, (1 - u @ u[j]).clamp_min(0))
        for _ in range(iters):
            lab = (u @ cen.T).argmax(1)
            new = torch.zeros_like(cen).index_add_(0, lab, u)
            empty = new.norm(dim=1) == 0
            new[empty] = cen[empty]
            new = new / new.norm(dim=1, keepdim=True)
            done = (new - cen).norm() < 1e-7
            cen = new
            if done:
                break
        lab = (u @ cen.T).argmax(1)
        score = float((u * cen[lab]).sum())
        if len(torch.unique(lab)) == k and (best is None or score > best[0]):
            best = (score, lab.cpu().numpy(), cen)
    if best is None:
        raise RuntimeError(f'spherical k-means found no start with {k} non-empty clusters')
    return best[1], best[2]


def spectral_qdg(C, k, seed=0):
    """Michaud et al. 2023 (QDG) clustering of a cosine Gram C (numpy): A = 1 - arccos(C)/pi,
    sklearn SpectralClustering(affinity='precomputed', n_init=30); labels made contiguous."""
    from sklearn.cluster import SpectralClustering
    A = 1 - np.arccos(np.clip(C, -1, 1)) / np.pi
    lab = SpectralClustering(n_clusters=k, affinity='precomputed', n_init=30, random_state=seed).fit_predict(A)
    return np.unique(lab, return_inverse=True)[1]


def vote(sim, labF, kk=VOTE_K):
    """Majority label among each row's kk most similar fit images (sim: torch (m, nF)); ties to the nearest."""
    import torch
    k = int(labF.max()) + 1
    idx = sim.topk(kk, dim=1).indices
    lab = torch.as_tensor(labF, device=sim.device).long()[idx]
    cnt = torch.zeros(len(sim), k, device=sim.device).scatter_add_(1, lab, torch.ones(lab.shape, device=sim.device))
    cnt = cnt + 1e-3 * torch.nn.functional.one_hot(lab[:, 0], k).float()        # tie-break: the nearest image
    return cnt.argmax(1).cpu().numpy()


def depth_modes(nl, n, t, cut):
    """Heat-weighted slice-constant depth modes below the cut-off (as sets_kmeans.coordinates): (nl, n_depth)."""
    if nl < 2:
        return np.zeros((nl, 0))
    mu = 4 * np.sin(np.pi * np.arange(1, nl) / (2 * nl)) ** 2 * t
    keep = mu <= cut
    tv = np.stack([np.cos(np.pi * j * (np.arange(nl) + .5) / nl) * np.sqrt(2 / (nl * n)) for j in range(1, nl)], 1)
    return tv[:, keep] * np.exp(-mu[keep])[None, :]


def pairs_search(hF, hEl, dm_, l, target):
    """k-means on (image, site) pairs (coordinates hF (nl, nF, K) plus depth modes dm_ (nl, n_depth)); smallest tried
    k_total whose clustering keeps >= target clusters with >= MIN_FIT fit members at site l (k_total raised
    proportionally, at most 8 tries).  Eval images (coordinates hEl at l) go to the nearest kept centroid.
    Returns fit labels at l (-1 = in a dropped cluster), eval labels, info."""
    nl, nF, _ = hF.shape
    X = np.concatenate([hF, np.repeat(dm_[:, None, :], nF, 1)], 2).reshape(nl * nF, -1)
    XE = np.concatenate([hEl, np.repeat(dm_[l][None], len(hEl), 0)], 1)
    k_tot, tries = target, []
    for _ in range(8):
        lab, cen = kmeans_t(X, k_tot)
        labl = lab.reshape(nl, nF)[l]
        keep = np.where(np.bincount(labl, minlength=len(cen)) >= MIN_FIT)[0]
        tries.append((k_tot, len(keep)))
        if len(keep) >= target:
            break
        k_tot = int(math.ceil(k_tot * target / max(len(keep), 1) * 1.05)) + 1
    remap = -np.ones(len(cen), int); remap[keep] = np.arange(len(keep))
    labF = remap[labl]
    labE = np.arange(len(keep))[nearest(XE, cen[keep])]
    return labF, labE, dict(k_total=int(k_tot), k_l=int(len(keep)), dropped_fit=int((labF < 0).sum()), tries=tries)


# ------------------------------------------------------------------ main

def run(unit, cfg):
    import torch
    import xlib
    from common import SITES, SHAPES, load_net, suffix_all
    t0 = time.time()
    net, fitn, evaln, site = unit['net'], unit['fit'], unit['eval'], unit['site']
    targets = cfg.get('targets', [8, 16, 32, 64, 128])
    skip = set(cfg.get('skip_methods', []))
    out_d = Path(R) / 'cg' / ('units' + (f"_{cfg['tag']}" if cfg.get('tag') else '')) / net / f'{fitn}-{evaln}'
    out_d.mkdir(parents=True, exist_ok=True)
    if (out_d / f'{site}.json').exists() and not cfg.get('force'):
        return 'cached'
    sets, ytest = image_sets()
    model, mean, std = load_net(net)
    xF01, xE01 = load_images(sets[fitn]), load_images(sets[evaln])
    yF, yE = ytest[sets[fitn]], ytest[sets[evaln]]
    accF = extract(model, mean, std, xF01)
    accE = extract(model, mean, std, xE01)
    if unit.get('save_acts'):
        save_acts(net, fitn, accF, sets[fitn]); save_acts(net, evaln, accE, sets[evaln])
    pixF, pixE = accF[0], accE[0]
    A_F, A_E = accF[1:], accE[1:]                            # SITES order: stem, b1..b9, pool, logits
    del accF, accE
    l = SITES.index(site)
    nS = len(SITES)
    nF, nE = len(A_F[0]), len(A_E[0])
    D = [float(((a - a.mean(0)) ** 2).sum(1).mean().sqrt()) for a in A_F]
    logp_clean = torch.log_softmax(A_E[-1].double(), 1)
    top_clean = logp_clean.argmax(1)
    info = dict(unit=unit, D=D, acc_eval=float((top_clean.cpu().numpy() == yE).mean()))

    # ---- cosine space at every site (fit Grams, eval cross-cosines), kernels, spectra
    t1 = time.time()
    Cs, cross = [], []
    for s in range(nS):
        C, mu, _, xn = xlib.probe_gram(A_F[s].double())
        cc, _ = xlib.cross_cos(A_E[s].double(), mu, xn)
        Cs.append(C.cpu().numpy()); cross.append(cc)
        if s == l:
            unitF = xn.float()
            dE = A_E[s].double() - mu
            unitE = (dE / dE.norm(dim=1, keepdim=True)).float()
    Cl = Cs[l]
    kers = xlib.site_kernels(Cs, 'knn15')
    eigs = xlib.site_spectra(kers)
    del Cs
    info['kernel_s'] = time.time() - t1

    def chain(sel):
        """Heat-weighted joint coordinates on the chain `sel` (stem first): fit (nl, nF, K), eval (nl, nE, K),
        depth modes (nl, n_depth), the operator dict, the Ext and the eval embedding."""
        op = xlib.fit_op(kers, eigs, sel, K=K_MODES, R=R_SITE)
        ext = xlib.Ext(op)
        emb = ext.embed([cross[s] for s in sel])
        w = np.exp(-op['vals'])[None, None, :]
        return (op['vecs'] * w, emb['y'].astype(np.float64) * w,
                depth_modes(len(sel), nF, float(op['t']), float(op['vals'][-1])), op, ext, emb)

    t1 = time.time()
    if l >= 1:
        hF, hE, dmP, opP, extP, embP = chain(list(range(l + 1)))
        info.update(prefix_t=float(opP['t']), prefix_vals=opP['vals'].tolist(), prefix_n_depth=int(dmP.shape[1]),
                    prefix_cond_max=float(extP.cond.max()),
                    prefix_ny_scale=float(np.sqrt((embP['y'][l] ** 2).sum(1).mean() /
                                                  (opP['vecs'][l] ** 2).sum(1).mean())))
        del extP, embP
    hfF, hfE, dmF, opF, extF, embF = chain(list(range(nS)))
    info.update(full_t=float(opF['t']), full_n_depth=int(dmF.shape[1]), full_cond_max=float(extF.cond.max()))
    # per-site walk modes at l (t -> 0 limit), Nystrom eval coordinates from Ext.site
    lamP, c_l = opF['site_lam'][l], float(opF['c'][l])
    wsite = np.exp(-(1 - lamP) / (2 * c_l))
    psF = opF['site_vec'][l].astype(np.float64) * wsite
    psE = embF['site_y'][l].astype(np.float64) * wsite
    # window-averaged walk at sites max(0, l - AVG_WINDOW + 1)..l
    win = list(range(max(0, l - AVG_WINDOW + 1), l + 1))
    Pbar = np.mean([kers[s]['P'] for s in win], 0)
    lw, vw = np.linalg.eigh((Pbar + Pbar.T) / 2)
    lw, vw = lw[::-1][1:R_SITE + 1], vw[:, ::-1][:, 1:R_SITE + 1]
    c_w = float(((1 - lw[:8]) / 2).mean())                # same unit as xlib's c (lazy-walk gaps)
    with torch.no_grad():
        pbarE = torch.stack([extF.rows(s, cross[s].to(extF.c.device, torch.float64)) for s in win]).mean(0)
    ww = np.exp(-(1 - lw) / (2 * c_w))
    awF, awE = vw * ww, (pbarE.cpu().numpy() @ vw / lw) * ww
    del pbarE, Pbar, kers, eigs, cross
    info['operators_s'] = time.time() - t1

    # ---- gradients (sc_grad), pixel space (pixball), principal components (pca)
    t1 = time.time()
    if 'sc_grad' not in skip:
        gF, n_ten, n_par = grad_vectors(model, mean, std, xF01, yF)
        gE, _, _ = grad_vectors(model, mean, std, xE01, yE)
        CgF = (gF.double() @ gF.double().T).clamp(-1, 1).cpu().numpy()
        simGE = gE @ gF.T
        del gF, gE
        info.update(grad_s=time.time() - t1, grad_tensors=n_ten, grad_params=n_par)
    pm = pixF.double().mean(0)

    def pix_unit(a):
        d_ = a.double() - pm
        return (d_ / d_.norm(dim=1, keepdim=True)).float()
    pixuF, pixuE = pix_unit(pixF), pix_unit(pixE)
    muF = A_F[l].double().mean(0)
    _, _, Vh = torch.linalg.svd(A_F[l].double() - muF, full_matrices=False)
    pcF = ((A_F[l].double() - muF) @ Vh[:32].T).cpu().numpy()
    pcE = ((A_E[l].double() - muF) @ Vh[:32].T).cpu().numpy()
    del Vh
    lgF, lgE = A_F[-1].double().cpu().numpy(), A_E[-1].double().cpu().numpy()
    simAct = unitE @ unitF.T

    results = {}
    for target in targets:
        t2 = time.time()
        rng = np.random.default_rng(1000 + target)
        Pt = {}
        if l >= 1:
            Pt['td_pairs'] = pairs_search(hF, hE[l], dmP, l, target)
            ref, k = 'td_pairs', Pt['td_pairs'][2]['k_l']
        else:
            ref, k = 'persite', target
        lab, cen = kmeans_t(psF, k)
        Pt['persite'] = (lab, nearest(psE, cen), {})
        if l >= 1:
            lab, cen = kmeans_t(hF.transpose(1, 0, 2).reshape(nF, -1), k)
            Pt['td_traj'] = (lab, nearest(hE.transpose(1, 0, 2).reshape(nE, -1), cen), {})
            lab, cen = kmeans_t(hF[l], k)
            Pt['td_site'] = (lab, nearest(hE[l], cen), {})
        Pt['td_full'] = pairs_search(hfF, hfE[l], dmF, l, k)
        if 'td_full_src' not in skip:
            lf = Pt['td_full'][0]
            kept_fit = np.where(lf >= 0)[0]
            le = vote(simAct[:, torch.as_tensor(kept_fit, device=simAct.device)], lf[kept_fit])
            Pt['td_full_src'] = (lf, le, {})
        lab, cen = kmeans_t(awF, k)
        Pt['avgwalk'] = (lab, nearest(awE, cen), {})
        lab, cenu = sph_kmeans(unitF, k)
        Pt['sph'] = (lab, (unitE @ cenu.T).argmax(1).cpu().numpy(), {})
        lab, cen = kmeans_t(pcF, k)
        Pt['pca'] = (lab, nearest(pcE, cen), {})
        if 'sc_act' not in skip:
            lab = spectral_qdg(Cl, k)
            Pt['sc_act'] = (lab, vote(simAct, lab), {})
        if 'sc_grad' not in skip:
            lab = spectral_qdg(CgF, k)
            Pt['sc_grad'] = (lab, vote(simGE, lab), {})
        lab, cen = kmeans_t(lgF, k)
        Pt['logit'] = (lab, nearest(lgE, cen), {})
        Pt['class'] = (yF.astype(int), yE.astype(int), {})
        labF0, labE0 = Pt[ref][0], Pt[ref][1]
        pf = labF0.copy(); okf = pf >= 0; pf[okf] = rng.permutation(pf[okf])
        Pt['rand'] = (pf, rng.permutation(labE0), {})
        sizeF = np.bincount(labF0[labF0 >= 0], minlength=int(labF0.max()) + 1)
        s_i = np.maximum(sizeF[labE0], 2)                         # ball size per eval image
        ref_info, full_info = Pt[ref][2], Pt['td_full'][2]
        Pt = {m: v for m, v in Pt.items() if m not in skip}
        res = dict(k_l=k, ref=ref, ref_info=ref_info, td_full_info=full_info,
                   n_clusters={m: int(len(np.unique(v[0][v[0] >= 0]))) for m, v in Pt.items()},
                   partition_s=time.time() - t2)

        # ---- centroids per eval image (fit raw activations at l)
        xF, xE = A_F[l], A_E[l]
        nrmF = xF.norm(dim=1)
        cents = {}
        for m, (labF, labE, _) in Pt.items():
            labF_t = torch.as_tensor(labF, device=xF.device)
            ok = labF_t >= 0
            kk = int(labF.max()) + 1
            S = torch.zeros(kk, xF.shape[1], device=xF.device).index_add_(0, labF_t[ok], xF[ok])
            cnt = torch.bincount(labF_t[ok], minlength=kk).float()
            mean_ = S / cnt.clamp_min(1)[:, None]
            med = torch.ones(kk, device=xF.device)
            medoid = torch.zeros(kk, dtype=torch.long, device=xF.device)
            for j in range(kk):
                idx = torch.where(labF_t == j)[0]
                if len(idx):
                    med[j] = nrmF[idx].median()
                    medoid[j] = idx[((xF[idx] - mean_[j]) ** 2).sum(1).argmin()]
            resc = mean_ * (med / mean_.norm(dim=1).clamp_min(1e-12))[:, None]
            le = torch.as_tensor(labE, device=xF.device)
            assert bool((cnt[le] > 0).all()), m
            cents[m] = dict(raw=mean_[le], resc=resc[le], med=xF[medoid[le]], size=cnt[le].cpu().numpy())
        for m, sim in dict(ball=simAct, pixball=None).items():
            if m in skip:
                continue
            if sim is None:
                sim = pixuE @ pixuF.T
            order = sim.topk(int(s_i.max()), dim=1).indices
            braw = torch.empty_like(xE); bres = torch.empty_like(xE); bmed = torch.empty_like(xE)
            for i in range(nE):
                idx = order[i, :int(s_i[i])]
                mu_ = xF[idx].mean(0)
                braw[i] = mu_
                bres[i] = mu_ * (nrmF[idx].median() / mu_.norm())
                bmed[i] = xF[idx[((xF[idx] - mu_) ** 2).sum(1).argmin()]]
            cents[m] = dict(raw=braw, resc=bres, med=bmed, size=s_i.astype(float))
            del order

        # ---- patching
        def run_logits(h):
            outs = []
            with torch.inference_mode():
                for at in range(0, len(h), 500):
                    outs.append(suffix_all(model, site, h[at:at + 500].view(-1, *SHAPES[site]))[-1].double())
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
            if m in ('ball', 'pixball'):
                u = unitE if m == 'ball' else pixuE
                cs = rng.choice(nE, min(N_BALL_SETS, nE), replace=False)
                sim = u[cs] @ u.T
                return [sim[j].argsort(descending=True)[:int(s_i[c_])].cpu().numpy() for j, c_ in enumerate(cs)]
            labE = Pt[m][1]
            return [np.where(labE == j)[0] for j in np.unique(labE[labE >= 0]) if (labE == j).sum() >= MIN_EVAL]

        later = list(range(l + 1, nS))
        defect = {}
        for m in cents:
            S_ = [torch.as_tensor(s, device=xE.device) for s in eval_sets(m)]
            if not S_:
                continue
            means = torch.stack([xE[s].mean(0) for s in S_])
            meds = torch.stack([xE[s].norm(dim=1).median() for s in S_])
            resc = means * (meds / means.norm(dim=1).clamp_min(1e-12))[:, None]
            rad = np.array([float(((xE[s] - means[j]) ** 2).sum(1).mean().sqrt()) / D[l] for j, s in enumerate(S_)])
            d = np.zeros((2, len(S_), len(later)))
            tgts = [torch.stack([A_E[ms][s].mean(0) for s in S_]) for ms in later]
            for v, h in enumerate((means, resc)):
                with torch.inference_mode():
                    outs = []
                    for at in range(0, len(h), 500):
                        outs.append(suffix_all(model, site, h[at:at + 500].view(-1, *SHAPES[site])))
                    outs = [torch.cat([o[mi] for o in outs]) for mi in range(len(later))]
                for mi, ms in enumerate(later):
                    d[v, :, mi] = ((outs[mi].flatten(1).float() - tgts[mi]).norm(dim=1) / D[ms]).cpu().numpy()
            sets_np = [s.cpu().numpy() for s in S_]
            defect[m] = dict(delta=d, radius=rad, size=np.array([len(s) for s in sets_np]),
                             purity=np.array([np.bincount(yE[s], minlength=10).max() / len(s) for s in sets_np]))
        res['patch'], res['defect'], res['sites_after'] = patch, defect, [SITES[i] for i in later]
        res['labels'] = {m: (Pt[m][0], Pt[m][1]) for m in Pt}
        res['seconds'] = time.time() - t2
        results[target] = res

    # ---- save
    arrs = dict(D=np.array(D), alphas=np.array(ALPHAS), eval_y=yE, fit_y=yF, top_clean=top_clean.cpu().numpy(),
                targets=np.array(targets), fit_idx=sets[fitn], eval_idx=sets[evaln])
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
        s = dict(k_l=res['k_l'], ref=res['ref'], ref_info=res['ref_info'], td_full=res['td_full_info'],
                 n_clusters=res['n_clusters'], seconds=res['seconds'], partition_s=res['partition_s'], methods={})
        for m, r in res['patch'].items():
            s['methods'][m] = dict(kl_resc_a1_median=float(np.median(r['kl'][1, -1])),
                                   kept_resc_a1=float(r['kept'][1, -1].mean()), kept_med=float(r['kept_med'].mean()))
        summ['targets'][str(target)] = s
    summ['seconds'] = time.time() - t0
    np.savez_compressed(out_d / f'{site}.npz', **arrs)
    (out_d / f'{site}.json').write_text(json.dumps(summ, indent=1, default=float))
    return dict(site=site, net=net, split=f'{fitn}-{evaln}', seconds=summ['seconds'],
                k_l={t: r['k_l'] for t, r in results.items()})
