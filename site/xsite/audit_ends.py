"""Independent replay of the ends story from archived frames and measurements."""
import base64
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from audit_story import agree_figure, rounded

ROOT = Path(__file__).resolve().parents[2]
ENTRY = 'ends'
DATA = 'data/ends'
DOC = 'site/assets/x/ends.json'
NETS = tuple(f'r{d}s{s}' for d in (20, 32, 56) for s in (0, 1))
SITES = ('stem', 'logits')
SWEEP = ('ends@0.0625x', 'ends@0.25x', 'ends@1x', 'ends@4x', 'ends@16x')
NONPERCENT = {'probe.n', 'nbrs.k', 'modes.k', 'nets.n', 'sites.r20', 'sites.r32', 'sites.r56',
              'pairing.gain.stem', 'pairing.gain.logits', 'own.gain.stem', 'own.gain.logits',
              'sv.fifth.max', 'tfull.ratio.min', 'tfull.ratio.max'}
# Catalogue membership alone does not decide whether a new number is a percentage.
PERCENTS = frozenset({'chance', 'chance.measured', 'repro.min', 'sv.share4.min', 'sv.share4.max'} |
    {f'{prefix}.{site}' for prefix in ('broken', 'own4', 'tfull', 'gap', 'sweepmax', 'ends1', 'k3.ends', 'k16.ends') for site in SITES} |
    {f'ends.logits.r{d}' for d in (20, 32, 56)} |
    {f'purity.{c}.{site}' for c in ('full', 'ends') for site in SITES} |
    {'tfull.purity.stem'} |
    {f'viewer8.{site}.{bound}' for site in SITES for bound in ('min', 'max')} |
    {f'ex.{prefix}{site}' for prefix in ('full.', 'ends.', 'own.', 'purity.full.', 'purity.ends.', 'purity.own.', 'pca.') for site in SITES} |
    {f'main.{c}.{site}' for c in ('ends', 'interior', 'own', 'seed') for site in SITES} |
    {f'pix.{c}.{site}' for c in ('ends', 'interior', 'own') for site in ('pixels', 'logits')} |
    {f'kept.{k}.{site}{suffix}' for k in (3, 4, 6) for site in SITES for suffix in (('', '.min', '.max') if k == 6 else ('',))} |
    {f'sweep.{factor}.{site}.{metric}' for factor in ('0_0625', '0_25', '1', '4', '16') for site, metric in (('stem', 'agree'), ('logits', 'agree'), ('stem', 'purity'))})
GROUPED = frozenset({'probe.n'})


def neighbours(frame):
    d = cdist(np.asarray(frame, dtype=np.float64), np.asarray(frame, dtype=np.float64), 'sqeuclidean')
    np.fill_diagonal(d, np.inf)
    candidates = np.argpartition(d, 14, axis=1)[:, :15]
    order = np.argsort(np.take_along_axis(d, candidates, axis=1), axis=1, kind='stable')
    return np.take_along_axis(candidates, order, axis=1)


def overlap(a, b):
    return (a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1)


def story(add, note):
    summary = json.loads((ROOT / DATA / 'summary.json').read_text())
    doc = json.loads((ROOT / DOC).read_text())
    labels = np.fromfile(ROOT / 'build/site/d/labels.bin', dtype=np.uint8)
    archives = {n: np.load(ROOT / DATA / (n + '.npz')) for n in NETS}
    comp = np.load(ROOT / DATA / 'comparisons.npz')
    vals, sources, tiers = {}, {}, {}
    def put(key, val, tier='P', source=DATA + '/*.npz; data/ends/comparisons.npz'):
        vals[key], tiers[key], sources[key] = float(val), tier, (DATA + '/summary.json' if tier == 'S' else source)
    def literal(key, actual, expected, source=DOC):
        add('@' + key, actual == expected, 'R', source, literal=(f'expected {expected!r}, found {actual!r}', True))
    def figure(key, expected, actual, source=DATA + '/*.npz; data/ends/comparisons.npz'):
        agree_figure(add, '@' + key, expected, actual, 'P', source, DOC, atol=1e-9)
    def saved(net, chain, site, k=8, metric='neighbour_agreement'):
        if metric == 'neighbour_agreement':
            name = f'{chain}/agreement.{site}.{k}'
            ckey = f'{net}/{name}'
            if name in archives[net]:
                return float(archives[net][name].mean() / 15)
            if ckey in comp:
                return float(comp[ckey].mean() / 15)
            if chain == 'ends@sweep-max':
                return max(saved(net, c, site, k) for c in SWEEP)
        return summary['networks'][net][chain][site][str(k)][metric]
    def values(chain, site, metric='neighbour_agreement', k=8, nets=NETS):
        return [saved(n, chain, site, k, metric) for n in nets]
    def mean(chain, site, metric='neighbour_agreement', k=8):
        return float(np.mean(values(chain, site, metric, k)))
    for k,v in [('probe.n', len(labels)), ('nbrs.k', summary['neighbours']), ('modes.k', 8), ('nets.n', len(NETS))]: put(k,v,'R')
    for d in (20,32,56): put(f'sites.r{d}', len(summary['chain_metadata'][f'r{d}s0']['full']['selected_sites']), 'P')
    put('chance', 15/(len(labels)-1), 'R'); put('chance.measured', mean('chance', 'stem'))
    # Recompute all headline neighbour sets from actual eight-dimensional frames.
    nn = {}
    for n in NETS:
        for c in ('full', 'ends', 'own'):
            for i, site in enumerate(SITES):
                nn[n,c,site] = neighbours(archives[n][c+'/frames'][i,:,:8])
                ref = nn[n,'full',site]
                count = overlap(ref, nn[n,c,site])
                figure(f'counts.{n}.{c}.{site}', count, archives[n][f'{c}/agreement.{site}.8'], DATA+'/'+n+'.npz')
                figure(f'summary.{n}.{c}.{site}', [count.mean()/15], [saved(n,c,site)], DATA+'/'+n+'.npz')
        put(f'ends.logits.{n[:3]}', np.mean([overlap(nn[m,'full','logits'],nn[m,'ends','logits']).mean()/15 for m in NETS if m[:3]==n[:3]]), 'R', DATA+'/'+n+'.npz') if n.endswith('s1') else None
    for c in ('full','ends'):
        for site in SITES:
            put(f'purity.{c}.{site}', np.mean([np.mean(labels[nn[n,c,site]] == labels[:,None]) for n in NETS]), 'R', DATA+'/*.npz')
    for site in SITES:
        for chain,key in [('broken','broken'),('ends@tfull','tfull'),('ends@gap','gap'),('ends@sweep-max','sweepmax'),('ends','ends1')]: put(f'{key}.{site}', mean(chain,site))
        for chain in ('broken','own'):
            put(f'{"pairing" if chain=="broken" else "own"}.gain.{site}',100*(mean('ends',site)-mean(chain,site)))
        i=SITES.index(site)
        put('own4.'+site,np.mean([overlap(nn[n,'full',site],neighbours(archives[n]['own/frames'][i,:,:4])).mean()/15 for n in NETS]),'R',DATA+'/*.npz')
        for k in (3,16): put(f'k{k}.ends.{site}',mean('ends',site,k=k))
        for b,fn in [('min',min),('max',max)]: put(f'viewer8.{site}.{b}',fn(values('reproduction-viewer8',site)), 'S')
    put('tfull.purity.stem',mean('ends@tfull','stem','class_purity'),'S')
    put('repro.min',min(saved(n,'reproduction-archive16',site) for n in NETS for site in SITES),'S')
    ss=[np.linalg.svd(archives[n]['ends/frames'][i,:,:8].astype(float), compute_uv=False) for n in NETS for i in (0,1)]
    shares=[sum(v[:4]**2)/sum(v**2) for v in ss]
    for b,fn in [('min',min),('max',max)]: put('sv.share4.'+b,fn(shares),'R',DATA+'/*.npz')
    put('sv.fifth.max',max(v[4] for v in ss),'R',DATA+'/*.npz')
    ratios=[summary['chain_metadata'][n]['ends@tfull']['t']/summary['chain_metadata'][n]['ends']['t'] for n in NETS]
    put('tfull.ratio.min',min(ratios)); put('tfull.ratio.max',max(ratios))
    maps=doc['maps']; literal('maps.labels',base64.b64decode(maps['labels']),labels.tobytes())
    literal('maps.sprites',maps['sprites'],{'probe':'d/sprite.webp','cols':50,'size':32})
    for site in SITES:
        ref=nn['r20s0','full',site]; i=SITES.index(site)
        figure('maps.nn.'+site,ref,np.frombuffer(base64.b64decode(maps['nn'][site]),'<u2').reshape(ref.shape),DATA+'/r20s0.npz')
        frame=archives['r20s0']['full/frames'][i,:,:8].astype(float); frame/=np.linalg.norm(frame); frame-=frame.mean(0)
        axes=np.linalg.svd(frame,full_matrices=False)[2][:2].T
        put('ex.pca.'+site,overlap(ref,neighbours(frame@axes)).mean()/15,'R',DATA+'/r20s0.npz')
        for c in ('full','ends','own'):
            nns=nn['r20s0',c,site]; matched=(ref[:,:,None]==nns[:,None,:]).any(axis=2)
            bits=(matched.astype(np.uint16)*(1 << np.arange(15,dtype=np.uint16))).sum(axis=1)
            figure(f'maps.kept.{c}.{site}',bits,np.frombuffer(base64.b64decode(maps['kept'][c][site]),'<u2'),DATA+'/r20s0.npz')
            agree=matched.mean(); purity=np.mean(labels[nns]==labels[:,None])
            put(f'ex.{c}.{site}',agree,'R',DATA+'/r20s0.npz'); put(f'ex.purity.{c}.{site}',purity,'R',DATA+'/r20s0.npz')
            literal(f'maps.share.{c}.{site}',maps['share'][c][site],rounded(100*agree,0)+'%')
            literal(f'maps.purity.{c}.{site}',maps['purity'][c][site],rounded(100*purity,0)+'%')
    for field, prefix, chainrows, sites in [('strip','main',[('ends','ends'),('interior','interior-replaced'),('own','own'),('seed','another-seed')],SITES),('pixstrip','pix',[('ends','pix-ends'),('interior','pix-interior-replaced'),('own','pix-own')],('pixels','logits'))]:
        for row,(name,chain) in zip(doc[field]['rows'],chainrows,strict=True):
            literal(field+'.row.id.'+name,row['id'],name)
            for i,site in enumerate(sites):
                ns=NETS[::2] if name=='seed' else NETS
                numbers=values(chain,site,nets=ns); avg=np.mean(numbers)
                put(f'{prefix}.{name}.{site}',avg)
                figure(f'{field}.{name}.{site}.points',np.array(numbers)*100,[p['v'] for p in row['points'][i]])
                literal(f'{field}.{name}.{site}.ids',[p['net'] for p in row['points'][i]],[n[:3] if name=='seed' else n for n in ns])
                literal(f'{field}.{name}.{site}.text',[p['text'] for p in row['points'][i]],[rounded(v*100,0)+'%' for v in numbers])
                figure(f'{field}.{name}.{site}.mean',[100*avg],[row['mean'][i]])
                literal(f'{field}.{name}.{site}.meanText',row['meanText'][i],rounded(100*avg,0)+'%')
    literal('kept.x', doc['kept']['x'], ['2', '3', '4', '6'])
    for i,site in enumerate(SITES):
        lines=np.array([[saved(n,c,site) for c in ('kept-2','kept-3','kept-4','kept-6')] for n in NETS])
        literal('kept.monotonic.'+site, bool(np.all(np.diff(lines, axis=1) > 0)), True, DATA+'/summary.json')
        for j,k in enumerate((3,4,6),1): put(f'kept.{k}.{site}',lines[:,j].mean())
        for b,fn in [('min',min),('max',max)]: put(f'kept.6.{site}.{b}',fn(lines[:,3]))
        figure(f'kept.{site}.y',100*lines.mean(axis=0),doc['kept']['series'][i]['y'])
        figure(f'kept.{site}.pairs',100*lines,doc['kept']['series'][i]['pairs'])
        literal(f'kept.{site}.display',doc['kept']['series'][i]['display'],[rounded(100*v,0)+'%' for v in lines.mean(axis=0)])
    literal('sweep.x', doc['sweep']['x'], ['1/16', '1/4', '1', '4', '16'])
    for i,(site,metric,tag) in enumerate((('stem','neighbour_agreement','agree'),('logits','neighbour_agreement','agree'),('stem','class_purity','purity'))):
        line=[mean(c,site,metric) for c in SWEEP]
        for c,v in zip(SWEEP,line): put(f'sweep.{c[5:-1].replace(".","_")}.{site}.{tag}',v, 'S' if tag=='purity' else 'P')
        figure(f'sweep.{site}.{tag}',np.array(line)*100,doc['sweep']['series'][i]['y'])
        literal(f'sweep.{site}.{tag}.display',doc['sweep']['series'][i]['display'],[rounded(100*v,0)+'%' for v in line])
    one={'purity.full.stem','purity.full.logits','purity.ends.stem','purity.ends.logits','sv.share4.min','sv.share4.max','sweepmax.stem','sweepmax.logits','ends1.stem','ends1.logits','pairing.gain.stem','pairing.gain.logits','own.gain.stem','own.gain.logits'}
    two={'chance','chance.measured','repro.min','sv.fifth.max'}
    for key,v in vals.items(): add(key,v,tiers[key],sources[key],places=2 if key in two else 1 if key in one else 0)
    note('Frame-recomputed: six-network full/ends/own neighbour sets, example masks and purity, own4 and singular values. Other agreement metrics aggregate saved per-image counts; reproduction/viewer and sweep-purity controls use summary scalars.')
