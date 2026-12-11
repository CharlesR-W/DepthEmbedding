"""Pool the carry experiment (SPEC_carry.md) and apply the pre-registered verdict.

usage: python cg/analyze_carry.py [in_dir=cg/out/carry] [out=cg/results/carry.json]
in_dir holds <net>/<fit>-<eval>.npz from stage_carry.run; each file is one replicate.
"""
import json, re, sys
from pathlib import Path
import numpy as np

SITES = ['stem'] + [f'b{i}' for i in range(1, 10)] + ['pool', 'logits']
KEY = re.compile(r'^k(\d+)_([WPS])_(.+)_(' + '|'.join(SITES) + r')_([a-zA-Z_]+)$')
PATCH = [f'b{i}' for i in range(1, 10)]           # page layers 2..10
LATE = [f'b{i}' for i in range(4, 10)]            # page layers 5..10
CARRIED = [f'b_{s}' for s in ['stem'] + PATCH]
LAYER = {s: i + 1 for i, s in enumerate(SITES)}   # page layer number
REASONABLE = 0.5


def load(in_dir):
    reps = {}
    for f in sorted(Path(in_dir).glob('*/*.npz')):
        z = np.load(f)
        cells = {}
        for key in z.files:
            m = KEY.match(key)
            if m:
                k, rule, name, site, field = m.groups()
                cells.setdefault((int(k), rule, name, site), {})[field] = z[key]
        info = json.loads(f.with_suffix('.json').read_text())
        reps[f'{f.parent.name}/{f.stem}'] = (cells, info)
    return reps


def cellstats(c):
    return dict(regret=float(np.nanmean(c['regret'])), score=float(np.nanmean(c['score'])),
                kept=float(np.mean(c['kept'])), kept_rand=float(np.mean(c['kept_rand'])),
                win_rand=float(np.nanmean(c['score'] > 0)), win_own=float(np.nanmean(c['regret'] < 0)),
                disp=float(np.median(c['disp'])))


def summ(per_l, sites):
    r = np.array([per_l[s]['regret'] for s in sites])
    sc = np.array([per_l[s]['score'] for s in sites])
    return dict(mean=float(r.mean()), worst=float(r.max()), worst_layer=LAYER[sites[int(r.argmax())]],
                score_mean=float(sc.mean()), score_min=float(sc.min()),
                kept_mean=float(np.mean([per_l[s]['kept'] for s in sites])))


def main(in_dir='cg/out/carry', out='cg/results/carry.json'):
    reps = load(in_dir)
    names_r = list(reps)
    ks = sorted({c[0] for cells, _ in reps.values() for c in cells})
    res = dict(replicates=names_r, ks=ks, by_k={})
    for k in ks:
        per = {}   # rule -> name -> rep -> site -> stats
        for rep, (cells, _) in reps.items():
            for (kk, rule, name, site), c in cells.items():
                if kk == k and 'regret' in c:
                    per.setdefault(rule, {}).setdefault(name, {}).setdefault(rep, {})[site] = cellstats(c)
        K = dict(rules={})
        for rule, P in per.items():
            S = {}
            for name, R in P.items():
                if not all(set(PATCH) <= set(R[r]) for r in names_r if r in R) or len(R) != len(names_r):
                    continue
                reps_s = {r: dict(all=summ(R[r], PATCH), late=summ(R[r], LATE)) for r in names_r}
                pooled_l = {s: {f: float(np.mean([R[r][s][f] for r in names_r])) for f in R[names_r[0]][s]}
                            for s in PATCH}
                S[name] = dict(per_rep=reps_s, per_layer=pooled_l,
                               all={f: float(np.mean([reps_s[r]['all'][f] for r in names_r]))
                                    for f in ('mean', 'worst', 'score_mean', 'score_min', 'kept_mean')},
                               late={f: float(np.mean([reps_s[r]['late'][f] for r in names_r]))
                                     for f in ('mean', 'worst', 'score_mean', 'score_min', 'kept_mean')},
                               worst_layers=[reps_s[r]['all']['worst_layer'] for r in names_r])
            K['rules'][rule] = S
        W = K['rules'].get('W', {})
        # B*: carried layer chosen on the other replicates (leave-one-out), per criterion
        carried = [n for n in CARRIED if n in W]
        bstar = {}
        for crit in ('mean', 'worst'):
            rows = {}
            for r in names_r:
                others = [o for o in names_r if o != r] or [r]
                pick = min(carried, key=lambda n: np.mean([W[n]['per_rep'][o]['all'][crit] for o in others]))
                rows[r] = dict(pick=pick, mean=W[pick]['per_rep'][r]['all']['mean'],
                               worst=W[pick]['per_rep'][r]['all']['worst'])
            bstar[crit] = rows
        K['bstar'] = bstar
        K['best_carried_insample'] = {crit: min(carried, key=lambda n: W[n]['all'][crit]) for crit in ('mean', 'worst')}
        # verdicts
        verd = {}
        for a in ('a1_traj', 'a1_traj_nl', 'a2_pairs', 'a2_pairs_nl'):
            if a not in W:
                continue
            nl = a.endswith('_nl')
            comps = [c for c in (f'c_pca{"_nl" if nl else ""}', f'd_avgwalk{"_nl" if nl else ""}') if c in W]
            A = {r: W[a]['per_rep'][r]['all'] for r in names_r}
            # B* per replicate: selected by mean for the mean comparison, by worst for the worst comparison
            dB = dict(mean=[A[r]['mean'] - bstar['mean'][r]['mean'] for r in names_r],
                      worst=[A[r]['worst'] - bstar['worst'][r]['worst'] for r in names_r])
            dC = {c: dict(mean=[A[r]['mean'] - W[c]['per_rep'][r]['all']['mean'] for r in names_r],
                          worst=[A[r]['worst'] - W[c]['per_rep'][r]['all']['worst'] for r in names_r]) for c in comps}
            against = (np.mean(dB['mean']) >= 0 and np.mean(dB['worst']) >= 0) or \
                any(np.mean(d['mean']) >= 0 and np.mean(d['worst']) >= 0 for d in dC.values())
            n_rep = len(names_r)
            need = max(n_rep - 1, 1) if n_rep >= 4 else n_rep
            beats_B = sum(dB['mean'][i] < 0 and dB['worst'][i] < 0 for i in range(n_rep)) >= need
            beats_C = all(
                (sum(d['mean'][i] < 0 for i in range(n_rep)) >= need and np.mean(d['worst']) <= 0) or
                (sum(d['worst'][i] < 0 for i in range(n_rep)) >= need and np.mean(d['mean']) <= 0)
                for d in dC.values())
            verd[a] = dict(verdict='against' if against else ('for' if beats_B and beats_C else 'mixed'),
                           minus_bstar=dB, minus_comp=dC,
                           reasonable_every_layer=bool(W[a]['all']['worst'] <= REASONABLE))
        K['verdict'] = verd
        # heatmap: carried layer m (rows) -> patched layer l (cols), rule W, pooled mean regret and score
        K['heatmap'] = dict(rows=[n for n in carried], cols=PATCH,
                            regret=[[W[n]['per_layer'][s]['regret'] for s in PATCH] for n in carried],
                            score=[[W[n]['per_layer'][s]['score'] for s in PATCH] for n in carried],
                            kept=[[W[n]['per_layer'][s]['kept'] for s in PATCH] for n in carried])
        K['single_rows'] = {n: dict(regret=[W[n]['per_layer'][s]['regret'] for s in PATCH],
                                    score=[W[n]['per_layer'][s]['score'] for s in PATCH],
                                    kept=[W[n]['per_layer'][s]['kept'] for s in PATCH])
                            for n in W if n not in carried}
        # regret against |m - l|
        dist = {}
        for n in carried:
            m = LAYER[n[2:]]
            for s in PATCH:
                if n[2:] != s:
                    dist.setdefault(abs(m - LAYER[s]), []).append(W[n]['per_layer'][s]['regret'])
        K['regret_vs_distance'] = {int(d): float(np.mean(v)) for d, v in sorted(dist.items())}
        # control: ctl_perm must reproduce b_b5
        if 'ctl_perm' in W and 'b_b5' in W:
            K['control'] = dict(max_abs_diff_vs_b5=float(max(abs(W['ctl_perm']['per_layer'][s]['regret'] -
                                                                 W['b_b5']['per_layer'][s]['regret']) for s in PATCH)),
                                regret_at_b5=W['ctl_perm']['per_layer']['b5']['regret'])
        # recoverability: agreement of P / S held-out labels with W, and score change
        agree = {}
        for rule in ('P', 'S'):
            if rule not in per:
                continue
            for name in W:
                vals, dsc = [], []
                for rep, (cells, _) in reps.items():
                    for s in PATCH:
                        cw, cr = cells.get((k, 'W', name, s)), cells.get((k, rule, name, s))
                        if cw is not None and cr is not None:
                            vals.append(float(np.mean(cw['labE'] == cr['labE'])))
                            dsc.append(float(np.nanmean(cr['score']) - np.nanmean(cw['score'])))
                if vals:
                    agree.setdefault(rule, {})[name] = dict(label_agreement=float(np.mean(vals)),
                                                            score_change=float(np.mean(dsc)))
        K['rule_agreement'] = agree
        K['n_clusters'] = {r: info.get(f'k{k}_n_clusters') for r, (_, info) in reps.items()}
        K['pairs_info'] = {r: {c: info.get(f'k{k}_pairs{c}') for c in ('', '_nl')} for r, (_, info) in reps.items()}
        res['by_k'][str(k)] = K
    res['seconds'] = {r: info.get('seconds') for r, (_, info) in reps.items()}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    for k in ks:
        K = res['by_k'][str(k)]
        W = K['rules']['W']
        print(f'\n== k={k}  rule W  (regret vs own-layer clustering; mean / worst over layers 2-10; late = 5-10)')
        for n in sorted(W, key=lambda n: W[n]['all']['mean']):
            a, lt = W[n]['all'], W[n]['late']
            print(f"{n:16s} mean {a['mean']:+.3f} worst {a['worst']:+.3f} @L{W[n]['worst_layers']}  "
                  f"late {lt['mean']:+.3f}/{lt['worst']:+.3f}  vsRand {a['score_mean']:+.2f} min {a['score_min']:+.2f}  kept {a['kept_mean']:.2f}")
        print('B*:', {c: [v['pick'] for v in K['bstar'][c].values()] for c in K['bstar']})
        print('verdict:', {a: v['verdict'] for a, v in K['verdict'].items()})
        print('control:', K.get('control'))
        print('regret vs |m-l|:', {d: round(v, 3) for d, v in K['regret_vs_distance'].items()})


if __name__ == '__main__':
    main(*sys.argv[1:])
