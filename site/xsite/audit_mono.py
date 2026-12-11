"""Independently replay monotonicity figures and facts from archived measurements."""
import base64
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from audit_story import agree_figure

ROOT = Path(__file__).resolve().parents[2]
ENTRY = 'mono'
PERCENTS = frozenset()
GROUPED = frozenset({'n', 'pairs'})
CASES = ('cifar', 'inval', 'c10up')
KS = (5, 10, 20, 40)


def signed(key):
    return key.startswith('rev.') or (key.startswith(('b.', 'r.')) and any(
        marker in key for marker in ('.maxstep', '.rise1', '.rise2', '.rise3', '.rise4', '.big.')))


def ari(a, b):
    _, a = np.unique(a, return_inverse=True)
    _, b = np.unique(b, return_inverse=True)
    counts = np.bincount(a * (b.max() + 1) + b, minlength=(a.max() + 1) * (b.max() + 1)).reshape(a.max() + 1, b.max() + 1).astype(np.float64)
    choose = lambda x: np.sum(x * (x - 1) / 2)
    x, y, both = choose(counts.sum(axis=1)), choose(counts.sum(axis=0)), choose(counts)
    total = len(a) * (len(a) - 1) / 2
    expected = x * y / total
    denom = (x + y) / 2 - expected
    return (both - expected) / denom if denom else 1.0


def site_name(name):
    if name.startswith('b') and name[1:].isdigit():
        return 'resblock ' + name[1:]
    return {'pool': 'pooled'}.get(name, name)


def story(add, note):
    doc = json.loads((ROOT / 'site/assets/x/mono.json').read_text())
    facts = json.loads((ROOT / 'site/assets/x/mono.facts.json').read_text())
    def put(key, value, source, tier='R'):
        text = facts[key]['text'].lstrip('+').replace('−', '-')
        places = len(text.split('.')[1]) if '.' in text else 0
        add(key, float(value), tier, source, places=places)
    def fig(key, a, b, source, atol=0.000051):
        agree_figure(add, '@' + key, a, b, 'R', source, 'site/assets/x/mono.json', atol=atol)
    def lit(key, a, b, source='site/assets/x/mono.json'):
        add('@' + key, a == b, 'R', source, literal=(f'expected {b!r}, found {a!r}', True))
    def ranks(z):
        ranks = np.array([rankdata(row) for row in z['progress/dissimilarities']])
        ranks -= ranks.mean(axis=1, keepdims=True)
        ranks /= np.linalg.norm(ranks, axis=1, keepdims=True)
        return 1 - ranks @ ranks.T
    for case in CASES:
        path = f'data/mono/{case}/arrays.npz'; src = f'data/mono/{case}/summary.json'
        s = json.loads((ROOT / src).read_text()); z = np.load(ROOT / path)
        D = ranks(z); curve = D[:, -1]; steps = np.diff(curve[1:]); nr = s['progress']['targets']['logits']['native_rise']
        rises = np.flatnonzero(steps > 0); ci = nr['all_step_bootstrap_95']
        d = next(x for x in doc['depth']['cases'] if x['id'] == case)
        lit(case+'.depth.sites', d['sites'], [site_name(x) for x in s['progress']['sites']])
        fig(case+'.depth', curve, d['distance'], path)
        fig(case+'.steps', steps, d['steps'], path, 0.0000051)
        for target, index in [('stem', 1), ('pixels', 0)]: fig(case+'.depth.'+target, D[:, index], d['others'][target], path)
        fig(case+'.pixel_step', [curve[1]-curve[0]], [d['pixel_step']], path, 0.0000051)
        fig(case+'.intervals', ci, d['ci'], src, 0.0000051)
        lit(case+'.rises', d['rises'], rises.tolist())
        lit(case+'.resolved', d['resolved'], [i for i in rises if ci[i][0] > 0])
        put(f'b.{case}.rises',len(rises),path); put(f'b.{case}.resolved',sum(ci[i][0]>0 for i in rises),src,'S')
        put(f'b.{case}.maxstep',max(steps),path)
        for bound,v in zip(('lo','hi'),nr['selected_step_bootstrap_95']): put(f'b.{case}.maxstep.{bound}',v,src,'S')
        for j,i in enumerate(rises,1):
            put(f'b.{case}.rise{j}',steps[i],path)
            for bound,v in zip(('lo','hi'),ci[i]): put(f'b.{case}.rise{j}.{bound}',v,src,'S')
        for name,i in [('stem',1),('pool',-2)]: put(f'b.{case}.d.{name}',curve[i],path)
        if case == 'cifar':
            i=np.argmin(steps)
            put('b.cifar.drop.from',curve[i+1],path); put('b.cifar.drop.to',curve[i+2],path)
        if case == 'c10up':
            i=np.argmax(steps)
            for target,j in [('stem',1),('pixels',0)]: put('b.c10up.big.'+target,D[i+2,j]-D[i+1,j],path)
        rev=next(x for x in doc['reversal']['cases'] if x['id']==case)
        er=s['controls']['exact_reversal']
        for field in ('ordered_mix', 'backtracking_mix'):
            fig(case+'.reversal.'+field, er[field], rev[field], src, 1e-9)
        lit(case+'.reversal.planted', rev['planted'], er['planted_edge_indices'], src)
        start,end=z['progress/dissimilarities'][[1,-1]]
        for kind in ('ordered','backtracking'):
            target=rankdata(end); target-=target.mean(); target/=np.linalg.norm(target)
            vals=[]
            for mix in er[kind+'_mix']:
                v=rankdata((1-mix)*start+mix*end); v-=v.mean(); v/=np.linalg.norm(v); vals.append(1-v@target)
            fig(case+'.reversal.'+kind, vals, rev[kind],path)
            if case=='cifar' and kind=='backtracking':
                for j,i in enumerate((1,3),1): put(f'rev.cifar.rise{j}',vals[i+1]-vals[i],path)
        for k in KS:
            def part(name): return z[f'partition/32/{k}/{name}'][0]
            for group,ends,full,crop in [('stem','stem-logits','full','full@ends'),('pix','pix-logits','full+pix','full+pix@ends')]:
                row=next(x for x in doc['ends']['by_k'][str(k)] if x['case']==case and x['group']==group)
                values=[ari(part(ends),part(full)),ari(part(crop),part(full)),ari(part(ends),part(crop))]
                fig(f'{case}.{k}.{group}.ends',values,[row['ends_full'],row['crop_full'],row['ends_crop']],path)
                shuffled=s['partitions']['32'][str(k)]['comparisons'][ends][full]['shuffled']['ari']['mean']
                fig(f'{case}.{k}.{group}.shuffled', [shuffled], [row['shuffled']], src)
                for label,name in [('full',full),('ends',ends),('crop',crop)]:
                    batch=z[f'partition/32/{k}/{name}']; scores=[ari(a,b) for a,b in combinations(batch,2)]
                    vals=[np.mean(scores),*np.quantile(scores,[.05,.95])]
                    fig(f'{case}.{k}.{group}.restart.{label}',vals,row['restart'][label],path)
                    if k==10 and label!='crop': put(f'a.{case}.{group}.rs.{label}',vals[0],path)
                if k==10:
                    for name,v in zip(('ends','crop','reembed'),values): put(f'a.{case}.{group}.{name}',v,path)
            if k in (10,40):
                for name in ('stem-labels','pix-labels','stem-logits'):
                    put(f'cls.{case}.k{k}.'+name.replace('-','_'),ari(part(name),z['true_labels']),path)
        put(f'cls.{case}.n',len(np.unique(z['true_labels'])),path)
        layers=z['layer/10/full']; layerdoc=next(x for x in doc['layers']['cases'] if x['case']==case)
        lit(case+'.layers.sites', layerdoc['sites'], [site_name(x) for x in s['layer_partitions']['full']['10']['sites']])
        fig(case+'.layers.first',[ari(x,layers[0]) for x in layers],layerdoc['first'],path)
        fig(case+'.layers.last',[ari(x,layers[-1]) for x in layers],layerdoc['last'],path)
        plant=z['synthetic/plant']; ends=z['synthetic/10/ends'][0]; interp=z['synthetic/10/interpolated'][0]; planted=z['synthetic/10/planted'][0]
        idx=s['sensitivity']['planted_partition']['planted_site_index']
        vals=[ari(ends,interp),ari(ends,planted),ari(planted,interp),ari(planted,plant),ari(z['synthetic/layers/10/planted'][idx],plant)]
        row=next(x for x in doc['planted']['rows'] if x['case']==case)
        fig(case+'.planted',vals,[row[x] for x in ('before','after','moved','seen','alone')],path)
        for key,v in zip(('before','after'),vals): put(f'plant.{case}.{key}',round(v,4),path)
        explorer=json.loads((ROOT/f'site/assets/x/mono/{case}.json').read_text())
        lit(case+'.truth',base64.b64decode(explorer['truth']),z['true_labels'].tobytes(),path)
        for name,row in explorer['parts']['10'].items():
            ref=row['ref']; v=ari(z[f'partition/32/10/{name}'][0],z[f'partition/32/10/{ref}'][0])
            fig(f'{case}.explorer.{name}',[v],[row['ari']],path)
            fig(f'{case}.explorer.classes.{name}', [ari(z[f'partition/32/10/{name}'][0],z['true_labels'])], [row['classes']],path)
        if case=='cifar':
            put('n',len(z['true_labels']),path); put('pairs',z['progress/pairs'].shape[1],path); put('draws',s['progress']['bootstrap_draws'],src,'S')
    for unit in ('cifar-seed1','cifar-500','inval-500','c10up-500'):
        path=f'data/mono/{unit}/arrays.npz'; src=f'data/mono/{unit}/summary.json'; z=np.load(ROOT/path); s=json.loads((ROOT/src).read_text())
        key='r.'+unit.replace('-','_'); nr=s['progress']['targets']['logits']['native_rise']; steps=np.diff(ranks(z)[1:,-1])
        put(key+'.maxstep',max(steps),path)
        for bound,v in zip(('lo','hi'),nr['selected_step_bootstrap_95']): put(key+'.maxstep.'+bound,v,src,'S')
        put(key+'.resolved',sum(a>0 for a,b in nr['all_step_bootstrap_95']),src,'S')
        put(key+'.ends',ari(z['partition/32/10/stem-logits'][0],z['partition/32/10/full'][0]),path)
    note('Batch-0 ARIs, restart distributions, sampled-pair Spearman distances, reversal and planted/layer partitions are recomputed from arrays. Bootstrap intervals and counts of resolved steps, and bootstrap draw count, are transcribed from summary.json.')
