"""What SLaTE, per-site clustering and CKA recover of the planted tree, for one checkpoint and one probe set.

Inputs: per-site activations of the probe inputs (list of (N, D) arrays) and gid[depth] (N,), the planted partition of
the probe inputs by their depth-`depth` string (depth 0 = class).  Everything below is label-free except the scores.

SLaTE (mainline recipe: xp/dm.py, sets_kmeans.py): centred-cosine Gram per site -> kernel (default union 15-NN,
Sinkhorn) -> joint operator at t = coupling * t* with per-site scale 'own' -> lowest K modes -> coordinates
phi = modes * exp(-s lambda) plus the slice-constant depth modes below the cut-off -> k-means on (input, site) pairs.

Scores of a partition `lab` of the probe inputs against the planted partition at depth d
  ami     adjusted mutual information.  NOT a per-level score on a tree: a perfect partition at one depth scores
          0.57-0.78 against the other depths (`ref_ami`), so it credits a level for knowing its ancestor.
  child   within-parent AMI: `lab` restricted to the inputs of one depth-(d-1) group, against that group's children,
          averaged over parents.  0 when only the ancestor is known.  Depth 0: the ordinary AMI.
  hom, com   homogeneity, completeness.
What is scored
  pairs   the mainline output: k clusters of (input, site) pairs; at every site the induced partition of the inputs.
          k is label-free; `ncl` is the number of clusters realised at each site.
  slice   k-means on one site's slice of phi with k = the planted number of groups at that depth ("oracle k").
  cka     linear CKA between a site's slice of phi and the one-hot indicators of a planted depth; `cka_res` the same
          after removing the parent-group means from both (again so that knowing the ancestor scores 0).
Baselines, per site: `act` (k-means on the centred, row-normalised activations; oracle k, and `act_k` on the same k
grid as the pairs), `own` (k-means on K of the site's own walk modes: the kernel without any coupling between sites;
`own_k` on the k grid), `cka_act` / `cka_act_res` (CKA of the centred activations with the planted indicators),
`cka_sites` (CKA between sites).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import adjusted_mutual_info_score as ami_score
from sklearn.metrics import homogeneity_completeness_v_measure as hcv

for p in (Path(__file__).resolve().parent.parent, Path(__file__).resolve().parent.parent / 'xp'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import spacetime as st  # noqa: E402
import dm  # noqa: E402

KS_MODES = (8, 24, 64, 192)
KS_PAIRS = (8, 16, 32, 64, 128, 256)
DEFAULT = dict(kernel='knn15', coupling=1.0, scale='own', sites='hidden')


def cos_gram(x):
    x = np.asarray(x, np.float64)
    x = x - x.mean(0, keepdims=True)
    x = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)
    return np.clip(x @ x.T, -1, 1), x


def lin_gram(x):
    x = np.asarray(x, np.float64)
    x = x - x.mean(0, keepdims=True)
    return x @ x.T


def cka(ka, kb):
    """Linear CKA from two centred Gram matrices."""
    return float((ka * kb).sum() / np.sqrt((ka * ka).sum() * (kb * kb).sum()).clip(1e-300))


def indicator_gram(g):
    y = (g[:, None] == np.unique(g)[None, :]).astype(np.float64)
    y -= y.mean(0, keepdims=True)
    return y @ y.T


def km(x, k, seed=0, starts=3, iters=100):
    """Lloyd's k-means with k-means++ starts (torch, on the GPU when there is one); labels of the lowest-cost start."""
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    X = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
    X = (X - X.mean(0)) / X.std().clamp_min(1e-30)
    n = len(X)
    gen = torch.Generator(device=dev).manual_seed(seed)
    best = (float('inf'), None)
    for _ in range(starts):
        cen = X[torch.randint(n, (1,), generator=gen, device=dev)]
        d = ((X - cen) ** 2).sum(1)
        for _ in range(k - 1):
            i = torch.multinomial(d.clamp_min(0) + 1e-12, 1, generator=gen)
            cen = torch.cat([cen, X[i]])
            d = torch.minimum(d, ((X - X[i]) ** 2).sum(1))
        for _ in range(iters):
            lab = torch.cdist(X, cen).argmin(1)
            cnt = torch.bincount(lab, minlength=k).float()
            new = torch.zeros_like(cen).index_add_(0, lab, X) / cnt.clamp_min(1)[:, None]
            new = torch.where(cnt[:, None] > 0, new, cen)
            moved = float((new - cen).abs().max())
            cen = new
            if moved < 1e-6:
                break
        dist = torch.cdist(X, cen)
        lab = dist.argmin(1)
        cost = float((dist.gather(1, lab[:, None]) ** 2).sum())
        if cost < best[0]:
            best = (cost, lab.cpu().numpy())
    return best[1]


class Planted:
    """The planted partitions of one probe set, coarsest first, with what the scores need."""

    def __init__(self, gids):
        self.gids = [np.asarray(g) for g in gids]
        self.n = [int(len(np.unique(g))) for g in self.gids]
        self.parent = [np.zeros(len(self.gids[0]), int)] + self.gids[:-1]
        self.ind = [indicator_gram(g) for g in self.gids]
        self.ind_res = [lin_gram(centre_within((g[:, None] == np.unique(g)[None, :]).astype(np.float64), p))
                        for g, p in zip(self.gids, self.parent)]
        self.ref_ami = [[float(ami_score(a, b)) for b in self.gids] for a in self.gids]
        self.ref_cka = [[cka(a, b) for b in self.ind] for a in self.ind]


def centre_within(x, parent):
    """x (N, D) minus the mean of its parent group."""
    x = np.asarray(x, np.float64).copy()
    for q in np.unique(parent):
        i = parent == q
        x[i] -= x[i].mean(0, keepdims=True)
    return x


def child_ami(lab, g, parent):
    vals = []
    for q in np.unique(parent):
        i = parent == q
        if len(np.unique(g[i])) > 1:
            vals.append(ami_score(g[i], lab[i]))
    return float(np.mean(vals)) if vals else float('nan')


def score(lab, pl: Planted, depths=None, hc=False):
    """lab (N,) against the planted depths: dict of lists over depths."""
    out = dict(ami=[], child=[])
    if hc:
        out.update(hom=[], com=[])
    for d in (range(len(pl.gids)) if depths is None else depths):
        g = pl.gids[d]
        out['ami'].append(float(ami_score(g, lab)))
        out['child'].append(out['ami'][-1] if d == 0 else child_ami(lab, g, pl.parent[d]))
        if hc:
            h, c, _ = hcv(g, lab)
            out['hom'].append(float(h)); out['com'].append(float(c))
    return out


def oracle(x, pl: Planted):
    """k-means on x with k = the planted number of groups, one depth at a time: dict(ami, child), lists over depths."""
    sc = [score(km(x, pl.n[d]), pl, depths=[d]) for d in range(len(pl.gids))]
    return dict(ami=[s['ami'][0] for s in sc], child=[s['child'][0] for s in sc])


def stack(scores):
    """list over sites of dicts of lists over depths -> dict of [site][depth]."""
    return {k: [s[k] for s in scores] for k in scores[0]}


def tie_fraction(C, k=15):
    """Fraction of rows whose k-th and (k+1)-th nearest neighbours are at the same distance (so the k-NN set is
    decided by array order)."""
    d = np.sort(1 - C + 3 * np.eye(len(C)), axis=1)
    return float((np.abs(d[:, k] - d[:, k - 1]) < 1e-9).mean())


def coordinates(vecs, vals, t, K, s_heat=1.0):
    """phi (nl, n, m): the first K modes weighted exp(-s lambda), plus the slice-constant modes below the cut-off."""
    g, lam = vecs[:, :, :K], vals[:K]
    nl, n, _ = g.shape
    mu = 4 * np.sin(np.pi * np.arange(1, nl) / (2 * nl)) ** 2 * t
    tv = np.stack([np.repeat(np.cos(np.pi * j * (np.arange(nl) + .5) / nl) * np.sqrt(2 / (nl * n)), n) for j in range(1, nl)], 1)
    keep = mu <= lam[-1]
    v = np.concatenate([g.reshape(nl * n, -1), tv[:, keep]], 1)
    lam = np.concatenate([lam, mu[keep]])
    o = np.argsort(lam)
    return (v[:, o] * np.exp(-s_heat * lam[o])).reshape(nl, n, -1), int(keep.sum())


def joint(Ps, coupling, scale, kmax, t_fixed=None):
    """Modes of the joint operator at t = coupling * t* (or t_fixed).  Raises AssertionError when a walk is
    disconnected (no balance coupling) or the solve is not finite."""
    L, n, _ = Ps.shape
    ms = (Ps + np.eye(n)[None]) / 2
    lam, vec = st.site_eigs(ms)
    c = (1 - lam[:, 1:1 + st.SCALE_R]).mean(1) if scale == 'own' else np.ones(L)
    assert c.min() > 0, 'a site has no spectral scale'
    tstar = st.balance_direct(ms, c, eigs=(lam, vec)) if t_fixed is None else float('nan')
    t = coupling * tstar if t_fixed is None else float(t_fixed)
    assert np.isfinite(t) and t > 0, f'coupling {t} is not usable'
    vals, vecs = st.modes(ms, c, t, k=kmax, tol=1e-8)
    assert np.isfinite(vals).all() and np.isfinite(vecs).all(), 'modes are not finite'
    return dict(vals=vals, vecs=vecs, c=c, t=t, tstar=tstar, lam=lam, vec=vec,
                resid=float(st.residual(ms, c, t, vals, vecs).max()))


def unperm(x, perms):
    """Rows of every site back to the original input order.  x (nl, n, ...)."""
    if perms is None:
        return x
    o = np.empty_like(x)
    for j, p in enumerate(perms):
        o[j, p] = x[j]
    return o


def analyse_setting(kers, pl: Planted, setting, ks_modes=KS_MODES, ks_pairs=KS_PAIRS, perm_seed=None, t_fixed=None,
                    keep=None, heat=(1.0,), own=True):
    """One joint solve; scores for every K (a prefix of the modes) and every k.  kers: dm kernels, one per site."""
    t0 = time.time()
    Ps = np.stack([k['P'] for k in kers])
    nl, n, _ = Ps.shape
    perms = None
    if perm_seed is not None:                                   # control: inputs relabelled independently at every site
        rng = np.random.default_rng(perm_seed)
        perms = [rng.permutation(n) for _ in Ps]
        Ps = np.stack([P[np.ix_(p, p)] for P, p in zip(Ps, perms)])
    ks_modes = [K for K in ks_modes if K < n // 4]
    jm = joint(Ps, setting['coupling'], setting['scale'], max(ks_modes), t_fixed=t_fixed)
    out = dict(setting=setting, tstar=jm['tstar'], t=jm['t'], c=jm['c'].tolist(), vals=jm['vals'].tolist(),
               resid=jm['resid'], site_gap=(1 - jm['lam'][:, 1:13]).tolist(), perp=[float(k['perp']) for k in kers],
               sinkhorn_err=[float(np.abs(k['P'].sum(1) - 1).max()) for k in kers],
               pairs={}, slice={}, cka={}, cka_res={}, own={}, own_k={}, n_temporal={})
    for s_heat in heat:
        for K in ks_modes:
            phi, ntemp = coordinates(jm['vecs'], jm['vals'], jm['t'], K, s_heat)
            tag = f'K{K}' if s_heat == 1.0 else f'K{K}_s{s_heat:g}'
            out['n_temporal'][tag] = ntemp
            flat = phi.reshape(nl * n, -1)
            for k in ks_pairs:
                lab = unperm(km(flat, k).reshape(nl, n), perms)
                out['pairs'][f'{tag}_k{k}'] = dict(stack([score(lab[j], pl, hc=True) for j in range(nl)]),
                                                   ncl=[int(len(np.unique(lab[j]))) for j in range(nl)],
                                                   churn=(lab[1:] != lab[:-1]).mean(1).tolist())
                if keep is not None and s_heat == 1.0 and (K, k) in keep.get('want', ()):
                    keep.setdefault('labels', {})[f'{tag}_k{k}'] = lab.astype(np.int16)
            if s_heat != 1.0:
                continue
            sl = unperm(phi, perms)
            out['slice'][tag] = stack([oracle(sl[j], pl) for j in range(nl)])
            out['cka'][tag] = [[cka(lin_gram(sl[j]), i) for i in pl.ind] for j in range(nl)]
            out['cka_res'][tag] = [[cka(lin_gram(centre_within(sl[j], p)), i) for p, i in zip(pl.parent, pl.ind_res)]
                                   for j in range(nl)]
            if keep is not None and K == keep.get('K'):
                keep['phi'] = sl[:, :, :keep.get('dims', 6)].astype(np.float32)
    if own and perms is None:
        # the site's own walk modes (no coupling between sites): first K nontrivial eigenvectors, weighted
        # exp(-(1 - lambda) / c).  K modes PER SITE, so nl * K in all: more than the joint solve's K.
        for K in ks_modes:
            xs = [jm['vec'][j][:, 1:K + 1] * np.exp(-(1 - jm['lam'][j, 1:K + 1]) / jm['c'][j]) for j in range(nl)]
            out['own'][f'K{K}'] = stack([oracle(x, pl) for x in xs])
            if K in (24, 64):
                for k in ks_pairs:
                    out['own_k'][f'K{K}_k{k}'] = stack([score(km(x, k), pl) for x in xs])
    out['seconds'] = time.time() - t0
    return out


def baselines(acts, pl: Planted):
    """Per-site, kernel-free: k-means on normalised activations (oracle k and the k grid), linear CKA with the
    planted indicators and between sites.  acts: list over ALL sites."""
    lin = [lin_gram(a) for a in acts]
    cosx = [cos_gram(a) for a in acts]
    out = dict(act=stack([oracle(x, pl) for _, x in cosx]), act_k={}, cka_act=[], cka_act_res=[], cka_cos=[], within=[],
               ties15=[tie_fraction(C) for C, _ in cosx], ref_ami=pl.ref_ami, ref_cka=pl.ref_cka)
    for k in KS_PAIRS:
        out['act_k'][f'k{k}'] = stack([score(km(x, k), pl) for _, x in cosx])
    for (C, x), kl, a in zip(cosx, lin, acts):
        out['cka_act'].append([cka(kl, i) for i in pl.ind])
        out['cka_act_res'].append([cka(lin_gram(centre_within(a, p)), i) for p, i in zip(pl.parent, pl.ind_res)])
        out['cka_cos'].append([cka(C - C.mean(0, keepdims=True) - C.mean(1, keepdims=True) + C.mean(), i) for i in pl.ind])
        # mean centred cosine between two inputs of the same planted group, and of different groups, per depth
        w = []
        for g in pl.gids:
            same = g[:, None] == g[None, :]
            off = ~same
            np.fill_diagonal(same, False)
            w.append([float(C[same].mean()) if same.any() else float('nan'), float(C[off].mean())])
        out['within'].append(w)
    out['cka_sites'] = [[cka(a, b) for b in lin] for a in lin]
    return out


def averaged(kers, pl: Planted, ks_modes=KS_MODES, ks_pairs=KS_PAIRS):
    """CoherentModes' 'dynamic' operator on a block of sites: Mbar = mean_l M_l with M_l = (I + P_l) / 2, the same
    per-site walks SLaTE couples (I - Mbar is the averaged normalised graph Laplacian; Froyland's dynamic Laplacian with
    one trajectory per input).  Clusters: k-means on the first K nontrivial eigenvectors of Mbar.  One partition per
    block by construction.  Blocks: all the sites given ('all'), and each pair of adjacent sites ('win2')."""
    Ms = [0.5 * (np.eye(len(k['P'])) + k['P']) for k in kers]
    n = len(Ms[0])
    ks_modes = [K for K in ks_modes if K < n // 4]

    def block(idx):
        mbar = np.mean([Ms[i] for i in idx], 0)
        vals, vecs = np.linalg.eigh(0.5 * (mbar + mbar.T))
        vals, vecs = vals[::-1], vecs[:, ::-1]
        assert vals[1] < 1 - 1e-9, 'the averaged walk is disconnected'
        out = dict(sites=list(idx), vals=vals[:max(ks_modes) + 1].tolist(), pairs={}, slice={}, cka={})
        for K in ks_modes:
            x = vecs[:, 1:K + 1] * np.sqrt(n)
            out['slice'][f'K{K}'] = oracle(x, pl)
            out['cka'][f'K{K}'] = [cka(lin_gram(x), i) for i in pl.ind]
            for k in ks_pairs:
                lab = km(x, k)
                out['pairs'][f'K{K}_k{k}'] = dict(score(lab, pl, hc=True), ncl=int(len(np.unique(lab))))
        return out

    t0 = time.time()
    res = dict(all=block(range(len(Ms))), win2=[block((i, i + 1)) for i in range(len(Ms) - 1)])
    res['seconds'] = time.time() - t0
    return res


def site_subset(n_sites, which):
    """'hidden': every hidden layer and the logits (default); 'all': with the input; 'layers': hidden layers only."""
    return dict(hidden=list(range(1, n_sites)), all=list(range(n_sites)), layers=list(range(1, n_sites - 1)))[which]


def sweep(full: bool):
    """Settings varied one at a time around DEFAULT.  K (modes) and k (clusters) are varied inside every setting."""
    S = [dict(DEFAULT)]
    if not full:
        return S + [dict(DEFAULT, coupling=c) for c in (0.1, 10.0)]
    S += [dict(DEFAULT, coupling=c) for c in (0.01, 0.1, 10.0, 100.0)]
    S += [dict(DEFAULT, kernel=k) for k in ('knn5', 'knn30', 'knn60', 'ea15', 'ea50')]
    S += [dict(DEFAULT, scale='none'), dict(DEFAULT, sites='all'), dict(DEFAULT, sites='layers')]
    return S


def tag(setting):
    return f"{setting['kernel']}_c{setting['coupling']:g}_{setting['scale']}_{setting['sites']}"


def analyse(acts, gids, full=False, keep=None, control=False, log=print, only=None):
    """acts: list over all sites (input, layers, logits).  gids: planted partitions, coarsest (class) first; the
    all-singletons depth is dropped by the caller.  Returns a JSON-able dict.  A setting whose solve fails (a
    disconnected walk, a kernel that cannot reach its perplexity) is recorded as {'error': ...}; the rest run."""
    pl = Planted(gids)
    res = dict(n=int(len(acts[0])), ngroups=pl.n, slate={})
    if only is None:
        res['base'] = baselines(acts, pl)
    Call = [cos_gram(a)[0] for a in acts]
    kcache = {}

    def kernels(name, idx):
        for i in idx:
            if (name, i) not in kcache:
                kcache[name, i] = dm.build_kernel(Call[i], name)
        return [kcache[name, i] for i in idx]

    def run(name, s, **kw):
        idx = site_subset(len(acts), s['sites'])
        try:
            r = analyse_setting(kernels(s['kernel'], idx), pl, s, **kw)
            log(f"  {name}: t*={r['tstar']:.3g} resid={r['resid']:.1e} {r['seconds']:.0f}s")
        except (AssertionError, FloatingPointError, np.linalg.LinAlgError, ValueError, RuntimeError) as e:
            r = dict(setting=s, error=repr(e))
            log(f'  {name}: FAILED {e!r}')
        r['site_index'] = idx
        res['slate'][name] = r
        return r

    try:                             # averaged-operator baseline on the default's kernel and sites
        res['avg'] = averaged(kernels(DEFAULT['kernel'], site_subset(len(acts), DEFAULT['sites'])), pl)
        log(f"  averaged: {res['avg']['seconds']:.0f}s")
    except (AssertionError, FloatingPointError, np.linalg.LinAlgError, ValueError, RuntimeError) as e:
        res['avg'] = dict(error=repr(e))
        log(f'  averaged: FAILED {e!r}')
    if only == 'avg':
        return res
    for s in sweep(full):
        d = s == DEFAULT
        run(tag(s), s, keep=keep if d else None, heat=(1.0, 0.0) if d else (1.0,), own=s['coupling'] == 1.0)
    if control:                      # correspondence between sites destroyed: at its own t*, and at the default's t
        run('control_permuted', dict(DEFAULT), perm_seed=0)
        t = res['slate'][tag(DEFAULT)].get('t')
        if t is not None:
            run('control_permuted_t', dict(DEFAULT), perm_seed=0, t_fixed=t)
    return res
