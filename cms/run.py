"""Compute stages.  python cms/run.py prep|e0|e1|e3|e2  (each writes cms/out/<stage>.npz; frames under data/cms/)."""
from __future__ import annotations

import gzip
import json
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from lib import (CACHE, K, NETS, OUT, REF, ROOT, SITES, avg_eval, chain_modes, depth_share, dist_curves, eigs,  # noqa: E402
                 maximise_F, neighbour_cos, proj_dist, sqrt_walks, supra, supra_setup, sym_energy, walks)
import spacetime as st  # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)


def stored(net):
    """The talk's stored joint modes (int8), for the gate."""
    d = ROOT / 'data/sitex/ops' / f'x1-{net}-trunk'
    op = json.loads((d / 'op.json').read_text()); k = op['kinds']['joint']
    q = np.frombuffer(gzip.decompress((d / k['file']).read_bytes()), np.int8).reshape(k['shape'])
    return q.astype(np.float64) * np.asarray(k['scale'])[:, None, :], op


def prep():
    for n in NETS:
        ms = walks(n); eigs(n, ms); log('walks+eigs', n)


def e0():
    res = {}
    for n in NETS:
        ms, c, tstar = supra_setup(n)
        r = supra(ms, c, tstar)
        _, op = stored(n)
        log(n, f't*={tstar:.4f} (stored {op["tstar"]:.4f}); max|c-c_stored|={np.abs(c - op["c"]).max():.2e};',
            f'max|vals-stored|={np.abs(r["vals"] - op["vals"][:K]).max():.2e}; max resid={r["resid"].max():.1e}')
        res[n] = dict(r, c=c, tstar=tstar, stored_tstar=op['tstar'], stored_vals=np.array(op['vals'][:K]))
    frames = {n: res[n]['vecs'] for n in NETS}
    D = dist_curves(frames)
    talk = {l['id']: np.array(l['proj']) for l in json.loads((ROOT / 'site/assets/talk/results_curves.json').read_text())['data']['lines']}
    Dst = dist_curves({n: stored(n)[0] for n in NETS})
    for k in D:
        log(f'D {k:9s} mine', np.round(D[k], 3), f'| max|mine-talk|={np.abs(D[k] - talk[k]).max():.4f}',
            f'| max|stored-int8 recompute - talk|={np.abs(Dst[k] - talk[k]).max():.4f}')
    np.savez(OUT / 'e0.npz', **{f'{n}__{k}': np.asarray(v) for n in NETS for k, v in res[n].items()},
             **{f'D__{k}': v for k, v in D.items()}, **{f'Dtalk__{k}': v for k, v in talk.items()},
             depth_share=np.stack([depth_share(frames[n]) for n in NETS]),
             ncos=np.stack([neighbour_cos(frames[n]) for n in NETS]))


def e1():
    out = {}
    L = len(SITES)
    for n in NETS:
        ms = walks(n); lam, _ = eigs(n, ms)
        lap = np.eye(ms.shape[1])[None] - ms
        for k in (1, 16):
            scale = (1 - lam[:, 1:1 + k]).mean(1)          # mean of first k nontrivial eigenvalues of L_l
            Hs = lap / scale[:, None, None]
            w, e, U, hist = maximise_F(Hs, k, log=lambda *a: log(n, *a))
            u = avg_eval(Hs, np.full(L, 1 / L), k)
            p = f'{n}__k{k}__'
            out.update({p + 'w': w, p + 'F': e['F'], p + 'lower': e['F'] / k, p + 'upper': e['g'].max() / k,
                        p + 'lp_upper': U / k, p + 'gap': e['gap'], p + 'vals': e['vals'], p + 'score': e['g'] / k,
                        p + 'Psi': e['Psi'].astype(np.float32), p + 'nevals': len(hist),
                        p + 'u_F': u['F'], p + 'u_score': u['g'] / k, p + 'u_Psi': u['Psi'].astype(np.float32),
                        p + 'u_gap': u['gap'], p + 'u_vals': u['vals'], p + 'scale': scale})
            log(n, f'k={k} w*={np.round(w, 3)} lower={e["F"] / k:.4f} upper(Thm1.1)={e["g"].max() / k:.4f} '
                   f'LP={U / k:.4f} gap={e["gap"]:.2e} | uniform F/k={u["F"] / k:.4f} max score={u["g"].max() / k:.4f}')
        del lap
    for k in (1, 16):
        for tag in ('', 'u_'):
            fr = {n: out[f'{n}__k{k}__{tag}Psi'].astype(np.float64)[None] for n in NETS}
            D = dist_curves(fr)
            for m, v in D.items():
                out[f'D__k{k}__{tag}{m}'] = v[0]
            log(f'k={k} {tag or "opt "}D:', {m: round(float(v[0]), 3) for m, v in D.items()})
    np.savez(OUT / 'e1.npz', **out)


def e3():
    out = {}
    frames = {'a': {}, 'b': {}}
    for n in NETS:
        ms = walks(n); lam, vec = eigs(n, ms)
        b = st.PAPER_B(len(ms))
        # (a) literal
        w, f, res = chain_modes(ms, ms[:-1])
        lhs, own, nxt, ch = st.paper_terms(ms, f)
        err_a = np.abs((1 - w) - (own + nxt + ch)).max()
        frames['a'][n] = f * np.sqrt(b)[:, None, None]
        out[f'{n}__a__vals'] = w; out[f'{n}__a__resid'] = res
        out[f'{n}__a__terms'] = np.stack([own, nxt, ch])
        # (b) symmetric
        S = sqrt_walks(lam, vec)
        Q = np.matmul(S[1:], S[:-1])                     # Q_l = M_{l+1}^{1/2} M_l^{1/2}
        w2, f2, res2 = chain_modes(ms, Q)
        lhs2, own2, nxt2, ch2 = sym_energy(ms, S, f2)
        err_b = np.abs((1 - w2) - (own2 + nxt2 + ch2)).max()
        err_b2 = np.abs((1 - w2) - lhs2).max()
        sq_err = np.abs(np.matmul(S, S) - ms).max()
        assert err_b < 1e-7 and err_b2 < 1e-7 and sq_err < 1e-8, (err_b, err_b2, sq_err)
        frames['b'][n] = f2 * np.sqrt(b)[:, None, None]
        out[f'{n}__b__vals'] = w2; out[f'{n}__b__resid'] = res2
        out[f'{n}__b__terms'] = np.stack([own2, nxt2, ch2])
        out[f'{n}__b__identity_err'] = max(err_b, err_b2); out[f'{n}__a__identity_err'] = err_a
        log(n, f'a: vals {np.round(w[[0, 7, 15]], 4)} resid {res.max():.1e} id_err {err_a:.1e} | '
               f'b: vals {np.round(w2[[0, 7, 15]], 4)} resid {res2.max():.1e} id_err {max(err_b, err_b2):.1e} sqrt_err {sq_err:.1e}')
        del S, Q
    for v in 'ab':
        D = dist_curves(frames[v])
        for m, x in D.items():
            out[f'D__{v}__{m}'] = x
        out[f'{v}__depth_share'] = np.stack([depth_share(frames[v][n]) for n in NETS])
        out[f'{v}__ncos'] = np.stack([neighbour_cos(frames[v][n]) for n in NETS])
        out[f'{v}__frames'] = np.stack([frames[v][n] for n in NETS]).astype(np.float32)
        log(v, 'D:', {m: np.round(x, 3).tolist() for m, x in D.items()})
    # a vs b, and each vs E0 at t*, same network: projector distance per layer
    e0f = np.load(OUT / 'e0.npz')
    from lib import layer_unit
    for n in NETS:
        A0 = layer_unit(e0f[f'{n}__vecs']); Aa = layer_unit(frames['a'][n]); Ab = layer_unit(frames['b'][n])
        out[f'{n}__D_a_b'] = proj_dist(Aa, Ab); out[f'{n}__D_a_e0'] = proj_dist(Aa, A0); out[f'{n}__D_b_e0'] = proj_dist(Ab, A0)
        log(n, 'D(a,b)', np.round(out[f'{n}__D_a_b'], 3), 'D(a,E0)', np.round(out[f'{n}__D_a_e0'], 3), 'D(b,E0)', np.round(out[f'{n}__D_b_e0'], 3))
    np.savez(OUT / 'e3.npz', **out)


MULT = 2.0 ** np.linspace(-6, 4, 13)


def e2net(n):
    """One network along the coupling; t* and c taken from e0.npz (same computation)."""
    fdir = CACHE / 'e2frames'; fdir.mkdir(parents=True, exist_ok=True)
    z = np.load(OUT / 'e0.npz'); tstar, c = float(z[f'{n}__tstar']), z[f'{n}__c']
    ms = walks(n); rows = []
    for j, m in enumerate(MULT):
        r = supra(ms, c, m * tstar)
        np.save(fdir / f'{n}_{j:02d}.npy', r['vecs'].astype(np.float32))
        rows.append(r)
        log(n, f't/t*={m:.4g} A={r["A"]:.3f} B={r["B"]:.3f} lam1={r["vals"][0]:.4f} resid={r["resid"].max():.1e}')
    out = dict(tstar=tstar, c=c, t=MULT * tstar, A=np.array([r['A'] for r in rows]), B=np.array([r['B'] for r in rows]),
               vals=np.stack([r['vals'] for r in rows]), resid=np.stack([r['resid'] for r in rows]),
               A_mode=np.stack([r['A_mode'] for r in rows]), B_mode=np.stack([r['B_mode'] for r in rows]),
               depth_share=np.stack([depth_share(r['vecs']) for r in rows]),
               ncos=np.stack([neighbour_cos(r['vecs']) for r in rows]))
    np.savez(OUT / f'e2_{n}.npz', **out)


def e2merge():
    """Merge the 13-point sweeps and insert t = t* itself from e0.npz (the grid 2^linspace(-6, 4, 13) skips it)."""
    fdir = CACHE / 'e2frames'
    e0 = np.load(OUT / 'e0.npz')
    mult = np.sort(np.r_[MULT, 1.0]); j0 = int(np.searchsorted(mult, 1.0))
    out = dict(mult=mult, from_e0=(mult == 1.0))
    frames = {}
    for n in NETS:
        z = np.load(OUT / f'e2_{n}.npz')
        v = e0[f'{n}__vecs']
        extra = dict(t=float(e0[f'{n}__tstar']), A=float(e0[f'{n}__A']), B=float(e0[f'{n}__B']), vals=e0[f'{n}__vals'],
                     resid=e0[f'{n}__resid'], A_mode=e0[f'{n}__A_mode'], B_mode=e0[f'{n}__B_mode'],
                     depth_share=depth_share(v), ncos=neighbour_cos(v))
        for k in z.files:
            out[f'{n}__{k}'] = z[k] if k in ('tstar', 'c') else np.insert(z[k], j0, extra[k], axis=0)
        frames[n] = [np.load(fdir / f'{n}_{j:02d}.npy').astype(np.float64) for j in range(len(MULT))]
        frames[n].insert(j0, v)
    for j in range(len(mult)):
        D = dist_curves({n: frames[n][j] for n in NETS})
        for m, x in D.items():
            out.setdefault(f'D__{m}', []).append(x)
    for k in [k for k in out if k.startswith('D__')]:
        out[k] = np.stack(out[k])
    np.savez(OUT / 'e2.npz', **out)
    log('e2 merged; frames in', fdir, '(t* frames are in e0.npz)')
    for m in NETS[1:] + ['shuffled']:
        log(f'mean D {m:9s}', np.round(out[f'D__{m}'].mean(1), 3))



def summary():
    """Headline numbers -> cms/out/results.json."""
    r3 = lambda x: np.round(np.asarray(x, float), 4).tolist()
    e0, e1, e2, e3 = (np.load(OUT / f'{s}.npz') for s in ('e0', 'e1', 'e2', 'e3'))
    lines = NETS[1:] + ['shuffled']
    res = dict(nets=NETS, ref=REF, layers=SITES, K=K)
    res['E0'] = dict(
        tstar={n: float(e0[f'{n}__tstar']) for n in NETS},
        max_abs_tstar_vs_stored=max(abs(float(e0[f'{n}__tstar'] - e0[f'{n}__stored_tstar'])) for n in NETS),
        max_abs_vals_vs_stored=max(float(np.abs(e0[f'{n}__vals'] - e0[f'{n}__stored_vals']).max()) for n in NETS),
        D={m: r3(e0[f'D__{m}']) for m in lines},
        max_abs_D_vs_talk={m: float(np.abs(e0[f'D__{m}'] - e0[f'Dtalk__{m}']).max()) for m in lines})
    E1 = {}
    for k in (1, 16):
        E1[f'K{k}'] = dict(
            w_opt={n: r3(e1[f'{n}__k{k}__w']) for n in NETS},
            lower_FK_over_K={n: float(e1[f'{n}__k{k}__lower']) for n in NETS},
            upper_thm11_max_score={n: float(e1[f'{n}__k{k}__upper']) for n in NETS},
            upper_cutting_plane={n: float(e1[f'{n}__k{k}__lp_upper']) for n in NETS},
            eigengap_lamK1_minus_lamK={n: float(e1[f'{n}__k{k}__gap']) for n in NETS},
            score_opt={n: r3(e1[f'{n}__k{k}__score']) for n in NETS},
            uniform_FK_over_K={n: float(e1[f'{n}__k{k}__u_F']) / k for n in NETS},
            score_uniform={n: r3(e1[f'{n}__k{k}__u_score']) for n in NETS},
            D_opt={m: float(e1[f'D__k{k}__{m}']) for m in lines},
            D_uniform={m: float(e1[f'D__k{k}__u_{m}']) for m in lines})
    res['E1'] = E1
    Dm = {m: e2[f'D__{m}'] for m in lines}
    res['E2'] = dict(t_over_tstar=r3(e2['mult']), A={n: r3(e2[f'{n}__A']) for n in NETS}, B={n: r3(e2[f'{n}__B']) for n in NETS},
                     mean_D_over_layers={m: r3(v.mean(1)) for m, v in Dm.items()},
                     max_range_over_t_of_D_l={m: float((v.max(0) - v.min(0)).max()) for m, v in Dm.items()},
                     range_over_t_of_mean_D={m: float(np.ptp(v.mean(1))) for m, v in Dm.items()},
                     note='grid 2^linspace(-6,4,13) plus t = t* itself (taken from E0)')

    def readout(G):        # G (6, L, N, K) raw slices
        nc = np.stack([neighbour_cos(g) for g in G]); ds = np.stack([depth_share(g) for g in G])
        return dict(neighbour_cos_median={n: float(np.median(c)) for n, c in zip(NETS, nc)},
                    neighbour_cos_min={n: float(c.min()) for n, c in zip(NETS, nc)},
                    neighbour_cos_mode1={n: r3(c[0]) for n, c in zip(NETS, nc)},
                    depth_share_max_over_layers_median_over_modes={n: float(np.median(d.max(1))) for n, d in zip(NETS, ds)})
    E3 = dict(E0_readout=readout(np.stack([e0[f'{n}__vecs'] for n in NETS])))
    for v in 'ab':
        E3[v] = dict(D={m: r3(e3[f'D__{v}__{m}']) for m in lines}, **readout(e3[f'{v}__frames'].astype(np.float64)),
                     vals={n: r3(e3[f'{n}__{v}__vals']) for n in NETS},
                     max_resid=max(float(e3[f'{n}__{v}__resid'].max()) for n in NETS),
                     max_identity_err=max(float(e3[f'{n}__{v}__identity_err']) for n in NETS))
    E3['D_same_net'] = {f'{x}_vs_{y}': {n: r3(e3[f'{n}__D_{x}_{y}']) for n in NETS}
                        for x, y in (('a', 'b'), ('a', 'e0'), ('b', 'e0'))}
    res['E3'] = E3
    (OUT / 'results.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res['E3'][k]['neighbour_cos_median'] for k in ('E0_readout', 'a', 'b')}, indent=0))
    print(json.dumps({k: res['E3'][k]['neighbour_cos_min'] for k in ('E0_readout', 'a', 'b')}, indent=0))
    print(json.dumps({k: res['E3'][k]['depth_share_max_over_layers_median_over_modes'] for k in ('E0_readout', 'a', 'b')}, indent=0))
    print('E2 ranges', res['E2']['max_range_over_t_of_D_l'], res['E2']['range_over_t_of_mean_D'])

if __name__ == '__main__':
    if sys.argv[1] == 'e2net':
        for n in sys.argv[2:]:
            log('e2', n); e2net(n)
    else:
        for s in sys.argv[1:]:
            log('stage', s); globals()[s]()

