"""Is the adjacent-layer symmetric chain a supra-Laplacian at a particular coupling?

In coordinates g_l = d_l^{1/2} f_l (the slices the chain reports), its Rayleigh quotient is
    sum_l g_l^T L_l g_l + sum_l | M_l^{1/2} g_l / sqrt(d_l) - M_{l+1}^{1/2} g_{l+1} / sqrt(d_{l+1}) |^2 ,
so for slices that the walks barely smooth (M^{1/2} g ~ g) and interior links (d = 2) it is the
supra-Laplacian  sum_l g_l^T L_l g_l + (1/2) sum_l |g_l - g_{l+1}|^2 :  unscaled L_l (c_l = 1), t = 1/2.
In the talk's units (H_l = L_l / c_l) that is a per-layer coupling t_l = 1 / (2 c_l).

Runs, per network:  U  = supra-Laplacian with c_l = 1, t = 1/2   (the predicted equivalent)
                    Cm = supra-Laplacian with c_l = mean_l c_l, t = t*  (the talk without per-layer scaling)
and reports D per layer against the symmetric chain (e3 'b'), the literal chain ('a') and the talk (e0).
Writes cms/out/equiv.json and cms/out/equiv.npz (frames).
"""
import json
import numpy as np
from lib import NETS, REF, OUT, K, supra_setup, supra, layer_unit, proj_dist

e0 = np.load(OUT / 'e0.npz'); e3 = np.load(OUT / 'e3.npz')
fa = dict(zip(NETS, e3['a__frames'].astype(np.float64))); fb = dict(zip(NETS, e3['b__frames'].astype(np.float64)))
res, frames = {}, {'U': {}, 'Cm': {}}
for n in NETS:
    ms, c, ts = supra_setup(n)
    U = supra(ms, np.ones_like(c), 0.5)['vecs']
    Cm = supra(ms, np.full_like(c, c.mean()), ts)['vecs']
    frames['U'][n] = U; frames['Cm'][n] = Cm
    T = layer_unit(e0[f'{n}__vecs']); A = layer_unit(fa[n]); B = layer_unit(fb[n]); Uu = layer_unit(U); Cu = layer_unit(Cm)
    r = dict(c=c, tstar=ts, t_equiv=1 / (2 * c),
             D_U_chainsym=proj_dist(Uu, B), D_U_chainlit=proj_dist(Uu, A), D_U_talk=proj_dist(Uu, T),
             D_Cm_chainsym=proj_dist(Cu, B), D_Cm_talk=proj_dist(Cu, T), D_talk_chainsym=proj_dist(T, B),
             stem_b9=dict(talk=proj_dist(T[:1], T[-1:])[0], U=proj_dist(Uu[:1], Uu[-1:])[0], Cm=proj_dist(Cu[:1], Cu[-1:])[0],
                          chainsym=proj_dist(B[:1], B[-1:])[0]),
             link=dict(talk=proj_dist(T[:-1], T[1:]), U=proj_dist(Uu[:-1], Uu[1:]), Cm=proj_dist(Cu[:-1], Cu[1:]),
                       chainsym=proj_dist(B[:-1], B[1:])))
    res[n] = r
    print(n, 't*=%.2f' % ts, '\n  D(U, sym chain)', np.round(r['D_U_chainsym'], 3), '\n  D(talk, sym chain)', np.round(r['D_talk_chainsym'], 3),
          '\n  D(Cm, sym chain)', np.round(r['D_Cm_chainsym'], 3), '\n  D(U, talk)', np.round(r['D_U_talk'], 3),
          '\n  link U', np.round(r['link']['U'], 3), '\n  link chain', np.round(r['link']['chainsym'], 3), flush=True)
# D from the reference under U and Cm
for v in ('U', 'Cm'):
    A = layer_unit(frames[v][REF])
    for n in NETS[1:]:
        res[n][f'D_ref_{v}'] = proj_dist(A, layer_unit(frames[v][n]))
        print(v, n, 'D from reference', np.round(res[n][f'D_ref_{v}'], 3))


def js(o):
    if isinstance(o, dict): return {k: js(v) for k, v in o.items()}
    if isinstance(o, np.ndarray): return [round(float(x), 5) for x in o]
    return float(o)


(OUT / 'equiv.json').write_text(json.dumps(js(res), indent=1))
np.savez(OUT / 'equiv.npz', **{f'{v}__{n}': frames[v][n].astype(np.float32) for v in frames for n in NETS})
