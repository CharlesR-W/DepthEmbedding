"""One partition scored at every layer (cg/SPEC_carry.md).  One Modal unit = (net, fit set, score set).

For each cluster count k and each partition (fit labels on the fit set, fixed), at every source site l in b1..b9:
score images are given labels by one of three rules (W natural/whole path, P prefix vote over sites <= l, S vote at l
alone), each score image's activation at l is moved toward its cluster's fit-set average at l (alpha in ALPHAS), and
the output change is compared, displacement-matched on a shared grid, with the same partition's labels shuffled
(random sets with that partition's size distribution).  Saved per (k, partition, rule, l): per-image score, kept and
displacement at alpha = 1 for the partition and its random sets.
"""
from __future__ import annotations

import json
import time
import zlib
from pathlib import Path

import numpy as np

import stage_cg as sc

R = '/results'
ALPHAS = sc.ALPHAS
N_GRID = 7
FLOOR = 1e-9
PCA_DIM = 32
RULES = ('W', 'P', 'S')
N_RAND = 2                          # shuffles per (partition, rule, site); score = mean over them
CTL_SITE = 5                        # known-answer control: b5's partition with its cluster ids permuted
PATCH_SITES = range(1, 10)          # b1..b9 (page layers 2-10)


def score_vs(kl_m, d_m, kl_r, d_r):
    """Per-image displacement-matched log KL ratio (as analyze_cg.per_image): kl_*, d_* (len(ALPHAS), n)."""
    a = np.asarray(ALPHAS)
    um, ur = d_m[-1] / a[-1], d_r[-1] / a[-1]
    lm, lr = np.log(np.maximum(kl_m, FLOOR)), np.log(np.maximum(kl_r, FLOOR))
    lo, hi = np.maximum(a[0] * um, a[0] * ur), np.minimum(a[-1] * um, a[-1] * ur)
    ok = (hi >= lo) & (um > 0) & (ur > 0)
    acc = np.zeros(len(um))
    for g in range(N_GRID):
        x = lo + (hi - lo) * g / (N_GRID - 1)
        acc += _curve_at(x, um, lm, a) - _curve_at(x, ur, lr, a)
    return np.where(ok, acc / N_GRID, np.nan)


def _curve_at(x, unit, lk, alphas):
    f = x / np.maximum(unit, 1e-30)
    j = np.clip(np.searchsorted(alphas, f) - 1, 0, len(alphas) - 2)
    w = np.clip((f - alphas[j]) / (alphas[j + 1] - alphas[j]), 0, 1)
    cols = np.arange(len(x))
    return (1 - w) * lk[j, cols] + w * lk[j + 1, cols]


def pairs_family(hF, hE, dm_, k, sites):
    """One k-means on (image, site) pairs over the chain; k_total raised until the median over `sites` of clusters
    with >= MIN_FIT fit members is >= k.  Returns {l: (fit labels at l (-1 dropped), W score labels at l)}, info."""
    nl, nF, _ = hF.shape
    X = np.concatenate([hF, np.repeat(dm_[:, None, :], nF, 1)], 2).reshape(nl * nF, -1)
    k_tot, tries = k, []
    for _ in range(8):
        lab, cen = sc.kmeans_t(X, k_tot)
        lab = lab.reshape(nl, nF)
        kept = [np.where(np.bincount(lab[l], minlength=len(cen)) >= sc.MIN_FIT)[0] for l in sites]
        med = int(np.median([len(q) for q in kept]))
        tries.append((k_tot, med))
        if med >= k:
            break
        k_tot = int(np.ceil(k_tot * k / max(med, 1) * 1.05)) + 1
    out = {}
    for l, keep in zip(sites, kept):
        remap = -np.ones(len(cen), int); remap[keep] = np.arange(len(keep))
        XE = np.concatenate([hE[l], np.repeat(dm_[l][None], len(hE[l]), 0)], 1)
        out[l] = (remap[lab[l]], np.arange(len(keep))[sc.nearest(XE, cen[keep])])
    return out, dict(k_total=int(k_tot), tries=tries, k_per_site={int(l): int(len(q)) for l, q in zip(sites, kept)})


def run(unit, cfg):
    import torch
    import xlib
    from common import SITES, SHAPES, load_net, suffix_all
    t0 = time.time()
    net, fitn, evaln = unit['net'], unit['fit'], unit['eval']
    ks = cfg.get('ks', [32, 10])
    rules = cfg.get('rules', list(RULES))
    patch_sites = cfg.get('patch_sites', list(PATCH_SITES))
    out_d = Path(R) / 'cg' / ('carry' + (f"_{cfg['tag']}" if cfg.get('tag') else '')) / net
    out_d.mkdir(parents=True, exist_ok=True)
    stem = f'{fitn}-{evaln}'
    if (out_d / f'{stem}.json').exists() and not cfg.get('force'):
        return 'cached'
    sets, ytest = sc.image_sets()
    model, mean, std = load_net(net)
    accF = sc.extract(model, mean, std, sc.load_images(sets[fitn]))
    accE = sc.extract(model, mean, std, sc.load_images(sets[evaln]))
    yF, yE = ytest[sets[fitn]], ytest[sets[evaln]]
    A_F, A_E = accF[1:], accE[1:]
    del accF, accE
    nS, nF, nE = len(SITES), len(A_F[0]), len(A_E[0])
    D = [float(((a - a.mean(0)) ** 2).sum(1).mean().sqrt()) for a in A_F]
    logp_clean = torch.log_softmax(A_E[-1].double(), 1)
    top_clean = logp_clean.argmax(1)
    info = dict(unit=unit, D=D, acc_eval=float((top_clean.cpu().numpy() == yE).mean()))

    # ---- cosine space, kernels, full-chain operator; unit vectors per site for the votes
    Cs, cross, cum = [], [], []
    run_sim = None
    for s in range(nS):
        C, mu, _, xn = xlib.probe_gram(A_F[s].double())
        cc, _ = xlib.cross_cos(A_E[s].double(), mu, xn)
        Cs.append(C.cpu().numpy()); cross.append(cc)
        dE = A_E[s].double() - mu
        simS = ((dE / dE.norm(dim=1, keepdim=True)).float() @ xn.float().T)
        run_sim = simS.clone() if run_sim is None else run_sim + simS
        if s in patch_sites:
            cum.append((s, simS, run_sim / (s + 1)))
    sims = {s: (sS, sP) for s, sS, sP in cum}
    kers = xlib.site_kernels(Cs, 'knn15')
    eigs = xlib.site_spectra(kers)
    del Cs
    chains = {}
    for cname, sel in (('', list(range(nS))), ('_nl', list(range(nS - 1)))):      # whole path; without the logits
        op = xlib.fit_op(kers, eigs, sel, K=sc.K_MODES, R=sc.R_SITE)
        ext = xlib.Ext(op)
        emb = ext.embed([cross[s] for s in sel])
        w = np.exp(-op['vals'])[None, None, :]
        dm = sc.depth_modes(len(sel), nF, float(op['t']), float(op['vals'][-1]))
        chains[cname] = (sel, op, ext, emb, op['vecs'] * w, emb['y'].astype(np.float64) * w, dm)
        info[f'chain{cname}'] = dict(t=float(op['t']), n_depth=int(dm.shape[1]), cond_max=float(ext.cond.max()))
    _, op, ext, emb, hF, hE, dm = chains['']

    def persite(m):
        lam, c_m = op['site_lam'][m], float(op['c'][m])
        ws = np.exp(-(1 - lam) / (2 * c_m))
        return op['site_vec'][m].astype(np.float64) * ws, emb['site_y'][m].astype(np.float64) * ws

    # averaged walk over the chain's sites (no coupling); per-site PCA path (each block unit total variance)
    pcF_all, pcE_all = [], []
    for s in range(nS):
        muF = A_F[s].double().mean(0)
        _, _, Vh = torch.linalg.svd(A_F[s].double() - muF, full_matrices=False)
        V = Vh[:min(PCA_DIM, Vh.shape[0])].T
        f_, e_ = (A_F[s].double() - muF) @ V, (A_E[s].double() - muF) @ V
        sd = float(((f_ ** 2).sum(1).mean()).sqrt())
        pcF_all.append((f_ / sd).cpu().numpy()); pcE_all.append((e_ / sd).cpu().numpy())
        del Vh
    path = {}
    for cname, (sel, op_, ext_, emb_, hF_, hE_, dm_) in chains.items():
        Pbar = np.mean([kers[s]['P'] for s in sel], 0)
        lw, vw = np.linalg.eigh((Pbar + Pbar.T) / 2)
        lw, vw = lw[::-1][1:sc.R_SITE + 1], vw[:, ::-1][:, 1:sc.R_SITE + 1]
        c_w = float(((1 - lw[:8]) / 2).mean())
        with torch.no_grad():
            pbarE = torch.stack([ext_.rows(s, cross[s].to(ext_.c.device, torch.float64)) for s in sel]).mean(0)
        ww = np.exp(-(1 - lw) / (2 * c_w))
        path['d_avgwalk' + cname] = (vw * ww, (pbarE.cpu().numpy() @ vw / lw) * ww)
        path['c_pca' + cname] = (np.concatenate([pcF_all[s] for s in sel], 1), np.concatenate([pcE_all[s] for s in sel], 1))
        path['a1_traj' + cname] = (hF_.transpose(1, 0, 2).reshape(nF, -1), hE_.transpose(1, 0, 2).reshape(nE, -1))
        del pbarE, Pbar
    del kers, eigs, cross, pcF_all, pcE_all
    lgF, lgE = A_F[-1].double().cpu().numpy(), A_E[-1].double().cpu().numpy()
    info['operators_s'] = time.time() - t0

    # ---- partitions: name -> (fit labels, W score labels) or, for the pairs family, per-site dicts
    def km(XF, XE, k):
        lab, cen = sc.kmeans_t(XF, k)
        return lab, sc.nearest(XE, cen)

    parts = {}
    for k in ks:
        P_ = {f'b_{SITES[m]}': km(*persite(m), k) for m in range(0, 10)}        # carried layers first
        lf, lw_ = P_[f'b_{SITES[CTL_SITE]}']
        perm = np.random.default_rng(7).permutation(int(lf.max()) + 1)
        P_['ctl_perm'] = (perm[lf], perm[lw_])
        for name, (XF, XE) in path.items():
            P_[name] = km(XF, XE, k)
        P_['e_logit'] = km(lgF, lgE, k)
        if k <= 12:
            P_['e_class'] = (yF.astype(int), yE.astype(int))
        for cname, (sel, op_, ext_, emb_, hF_, hE_, dm_) in chains.items():
            fam, finfo = pairs_family(hF_, hE_, dm_, k, patch_sites)
            P_['a2_pairs' + cname] = fam
            finfo['dropped_fit'] = {int(l): int((v[0] < 0).sum()) for l, v in fam.items()}
            info[f'k{k}_pairs{cname}'] = finfo
        info[f'k{k}_n_clusters'] = {n: int(len(np.unique(v[0][v[0] >= 0]))) for n, v in P_.items()
                                    if not n.startswith('a2_pairs')}
        parts[k] = P_
    info['operators_s'] = time.time() - t0

    # ---- patching
    def run_logits(site, h):
        outs = []
        with torch.inference_mode():
            for at in range(0, len(h), 500):
                outs.append(suffix_all(model, site, h[at:at + 500].view(-1, *SHAPES[site]))[-1].double())
        return torch.cat(outs)

    def patch(l, labF, labE):
        site = SITES[l]
        xF, xE = A_F[l], A_E[l]
        lf = torch.as_tensor(labF, device=xF.device)
        ok = lf >= 0
        kk = int(labF.max()) + 1
        S = torch.zeros(kk, xF.shape[1], device=xF.device).index_add_(0, lf[ok], xF[ok])
        cnt = torch.bincount(lf[ok], minlength=kk).float()
        le = torch.as_tensor(labE, device=xF.device)
        assert bool((cnt[le] > 0).all())
        dvec = (S / cnt.clamp_min(1)[:, None])[le] - xE
        dn = dvec.norm(dim=1).cpu().numpy() / D[l]
        kl = np.zeros((len(ALPHAS), nE)); kept = np.zeros((len(ALPHAS), nE), bool); disp = np.zeros((len(ALPHAS), nE))
        for a_i, a in enumerate(ALPHAS):
            lp = torch.log_softmax(run_logits(site, xE + a * dvec), 1)
            kl[a_i] = (logp_clean.exp() * (logp_clean - lp)).sum(1).cpu().numpy()
            kept[a_i] = (lp.argmax(1) == top_clean).cpu().numpy()
            disp[a_i] = a * dn
        return kl, kept, disp

    def shuffled(labF, labE, rng):
        pf = labF.copy(); okf = pf >= 0; pf[okf] = rng.permutation(pf[okf])
        return pf, rng.permutation(labE)

    arrs = dict(D=np.array(D), eval_y=yE, fit_y=yF, top_clean=top_clean.cpu().numpy(), ks=np.array(ks),
                patch_sites=np.array(patch_sites))
    t1 = time.time()
    for k, P_ in parts.items():
        res = {}
        for name, val in P_.items():
            for l in patch_sites:
                labF, labW = val[l] if name.startswith('a2_pairs') else val
                okF = np.where(labF >= 0)[0]
                sS, sP = sims[l]
                for rule in rules:
                    if rule == 'W':
                        labE = labW
                    else:
                        sim = (sP if rule == 'P' else sS)[:, torch.as_tensor(okF, device=sS.device)]
                        labE = sc.vote(sim, labF[okF])
                    klm, keptm, dm_ = patch(l, labF, labE)
                    scores, kr = [], []
                    for r in range(N_RAND):
                        rng = np.random.default_rng(zlib.crc32(f'{k}|{name}|{l}|{rule}|{r}'.encode()))
                        rF, rE = shuffled(labF, labE, rng)
                        klr, keptr, dr = patch(l, rF, rE)
                        scores.append(score_vs(klm, dm_, klr, dr)); kr.append(keptr[-1].mean())
                    res[(name, rule, l)] = (klm, dm_)
                    pre = f'k{k}_{rule}_{name}_{SITES[l]}_'
                    arrs[pre + 'score'] = np.nanmean(scores, 0).astype(np.float32)
                    arrs[pre + 'score_r'] = np.array(scores, np.float32)
                    arrs[pre + 'kept'] = keptm[-1]
                    arrs[pre + 'kept_rand'] = np.array(kr)
                    arrs[pre + 'disp'] = dm_[-1].astype(np.float32)
                    arrs[pre + 'kl'] = klm[-1].astype(np.float32)
                    arrs[pre + 'labE'] = labE.astype(np.int16)
                    if name.startswith('a2_pairs') or l == patch_sites[0]:
                        arrs[pre + 'labF'] = labF.astype(np.int16)
        # direct, displacement-matched comparison with the layer's own clustering b_l under the same rule
        for (name, rule, l), (klm, dm_) in res.items():
            ko, do_ = res[(f'b_{SITES[l]}', rule, l)]
            arrs[f'k{k}_{rule}_{name}_{SITES[l]}_regret'] = score_vs(klm, dm_, ko, do_).astype(np.float32)
        del res
    info['patch_s'] = time.time() - t1
    info['seconds'] = time.time() - t0
    np.savez_compressed(out_d / f'{stem}.npz', **arrs)
    (out_d / f'{stem}.json').write_text(json.dumps(info, indent=1, default=float))
    return dict(net=net, split=stem, seconds=info['seconds'], patch_s=info['patch_s'])
