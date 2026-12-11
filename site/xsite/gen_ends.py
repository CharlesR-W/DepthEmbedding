"""Build the `ends` story payload and fact catalogue from the frozen ends-only run (data/ends/)."""
from base64 import b64encode
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from opdata import require
from xlib import ROOT, SITE, Out

ID = 'ends'
DATA = Path('data/ends')
PROBE_SPRITE = Path('build/site/d/sprite.webp')
PROBE_LABELS = Path('build/site/d/labels.bin')
PINS = {
    DATA / 'summary.json': '1b200131715baa2250e7646387b3768b24a6322c3cbd1227baa8179da334501b',
    DATA / 'comparisons.npz': '6b7a3f27a9045a5d927d6bded4d377f8de6ffb02cfd32ae5d702f92c8d566734',
    DATA / 'r20s0.npz': 'a568f41e9793707879f4bc857b1b8d37dfa710101b164db0d3515566a5ff9f60',
    DATA / 'r20s1.npz': '5764357dce1f41532000c84dc1aecbda45698dbf26f8f303c3a3da574778c9da',
    DATA / 'r32s0.npz': 'cc4f8a7cf4e36208477adc50feefe6660a5dd0608463ff2778eea52279a019e7',
    DATA / 'r32s1.npz': '78e48cf037107b9f99d2faab9cc0a9870e896463c0aa51bf640bc589bb65eb39',
    DATA / 'r56s0.npz': 'f493d84db9841009796b9ce4def1c5e30dc5602d549ab69a3f40dae2bbf6efb2',
    DATA / 'r56s1.npz': '13dacfbd15c1cbc86c994e0bfc4015deecacbd5ee97ae3cddb0fa0e42e628d0c',
    PROBE_LABELS: '5c1dd0bad0d2b9d8b6dc3158c13c7f28721d9063cc6023e8fa7ec81cb9be2565',
    PROBE_SPRITE: '73e876278c4bd4f48a804e3f79688cc435f8cc30a3c5b8e2ce5785e8ce2dbcb7',
}
NETS = ('r20s0', 'r20s1', 'r32s0', 'r32s1', 'r56s0', 'r56s1')
ARCH = {'r20': 'ResNet-20', 'r32': 'ResNet-32', 'r56': 'ResNet-56'}
NATIVE = {'r20': 12, 'r32': 18, 'r56': 30}
CLASSES = ['airplane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
EXAMPLE = 'r20s0'
K, NN, N, COLS, TILE = 8, 15, 2000, 50, 32
KEPT = ('kept-2', 'kept-3', 'kept-4', 'kept-6')
SWEEP = ('ends@0.0625x', 'ends@0.25x', 'ends@1x', 'ends@4x', 'ends@16x')
SEED_PAIRS = ('r20', 'r32', 'r56')


def check_inputs():
    for path, digest in PINS.items():
        got = sha256((ROOT / path).read_bytes()).hexdigest()
        require(got == digest, f'{path}: sha256 {got} does not match the pinned input')


def fmt(value, digits, *, pct=False):
    # One rounding operation from the unrounded float64 value, halves away from zero (as gen_x4 / gen_inv_back).
    v = Decimal(float(value) * 100 if pct else float(value))
    rounded = v.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return format(rounded if rounded else abs(rounded), ',f') + ('%' if pct else '')


def add(out, key, value, source, digits=None, *, pct=False, tier='S'):
    out.fact(key, value, tier=tier, source=source)
    if digits is not None or pct:
        out.facts[key]['text'] = fmt(value, 0 if digits is None else digits, pct=pct)


def nbrs(frame):
    return cKDTree(frame).query(frame, NN + 1)[1][:, 1:]


def shared(a, b):
    return np.array([len(set(x) & set(y)) for x, y in zip(a, b, strict=True)])


def b64(array, dtype):
    return b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode('ascii')


def metric(s, net, chain, site, name='neighbour_agreement', k=K):
    return s['networks'][net][chain][site][str(k)][name]


def mean_over(s, chain, site, nets=NETS, name='neighbour_agreement', k=K):
    vals = [metric(s, n, chain, site, name, k) for n in nets]
    return float(np.mean(vals)), vals


def seed_pair(s, arch, site, name='neighbour_agreement'):
    # The another-seed comparison is stored once per architecture, on the seed-0 network.
    return metric(s, arch + 's0', 'another-seed', site, name)


# ---------------------------------------------------------------- interactive maps (ResNet-20, seed 0)
def maps_payload(out, s, z, labels):
    sites = ('stem', 'logits')
    chains = (('full', 'Full map'), ('ends', 'Ends only'), ('own', 'Each end alone'))
    frames = {c: z[f'{c}/frames'][:, :, :K].astype(np.float64) for c, _ in chains}
    xy, kept, share, purity, pca_keep = {}, {}, {}, {}, {}
    ref_nn = {}
    for i, site in enumerate(sites):
        full = frames['full'][i]
        ref_nn[site] = nbrs(full)
        centred = full / np.linalg.norm(full)
        centred = centred - centred.mean(0)
        axes = np.linalg.svd(centred, full_matrices=False)[2][:2].T
        flat = {}
        for c, _ in chains:
            f = frames[c][i] / np.linalg.norm(frames[c][i])
            if c == 'ends':
                f = f @ z[f'ends/rotation.{K}'].astype(np.float64)
            elif c == 'own':
                f = f @ z[f'own/site_display_rotation.{site}.{K}'].astype(np.float64)
            flat[c] = (f - f.mean(0)) @ axes
            own_nn = nbrs(frames[c][i])
            counts = shared(ref_nn[site], own_nn)
            stored = z[f'{c}/agreement.{site}.{K}'].astype(int)
            require(np.array_equal(counts, stored), f'{c} {site}: recomputed neighbour counts differ from the stored ones')
            require(abs(counts.mean() / NN - metric(s, EXAMPLE, c, site)) < 1e-12, f'{c} {site}: mean differs from summary')
            pur = float(np.mean(labels[own_nn] == labels[:, None]))
            require(abs(pur - metric(s, EXAMPLE, c, site, 'class_purity')) < 1e-12,
                    f'{c} {site}: class purity differs from summary (probe label order?)')
            member = (ref_nn[site][:, :, None] == own_nn[:, None, :]).any(axis=2)
            require(np.array_equal(member.sum(1), counts), f'{c} {site}: kept mask disagrees with counts')
            mask = (member.astype(np.uint16) << np.arange(NN, dtype=np.uint16)).sum(axis=1).astype(np.uint16)
            kept.setdefault(c, {})[site] = b64(mask, '<u2')
            share.setdefault(c, {})[site] = fmt(counts.mean() / NN, 0, pct=True)
            purity.setdefault(c, {})[site] = fmt(pur, 0, pct=True)
            add(out, f'ex.{c}.{site}', counts.mean() / NN, f'{EXAMPLE} {c} {site}: mean shared neighbours / 15', pct=True, tier='P')
            add(out, f'ex.purity.{c}.{site}', pur, f'{EXAMPLE} {c} {site}: class purity', pct=True, tier='P')
        # 2-D display keeps only this share of the full map's own 8-D neighbours (a caveat on the picture)
        keep2 = shared(ref_nn[site], nbrs(flat['full'])).mean() / NN
        add(out, f'ex.pca.{site}', keep2, f'{EXAMPLE} full {site}: 2-D projection neighbours shared with 8-D', pct=True, tier='P')
        pca_keep[site] = keep2
        lim = max(np.abs(v).max() for v in flat.values()) * 1.02
        for c in flat:
            xy.setdefault(c, {})[site] = b64(np.round(flat[c] / lim * 32767), '<i2')

    counts = {(c, site): z[f'{c}/agreement.{site}.{K}'].astype(int) for c in ('ends', 'own') for site in sites}
    target = {site: int(round(metric(s, EXAMPLE, 'ends', site) * NN)) for site in sites}
    start = next(i for i in range(N) if counts['ends', 'stem'][i] == target['stem']
                 and counts['ends', 'logits'][i] == target['logits'] and labels[i] == 6
                 and counts['own', 'logits'][i] < target['logits'] - 1)
    return dict(sites=list(sites), siteLabels=['stem', 'logits'], chains=[dict(id=c, label=l) for c, l in chains],
                classes=CLASSES, labels=b64(labels, 'u1'), nn={k: b64(v, '<u2') for k, v in ref_nn.items()},
                xy=xy, kept=kept, share=share, purity=purity, start=start,
                sprites=dict(probe='d/sprite.webp', cols=COLS, size=TILE))


# ---------------------------------------------------------------- dot strips (six networks)
def net_label(n):
    return f'{ARCH[n[:3]]}, seed {n[-1]}'


def strip_payload(out, s, rows, sites, site_labels, prefix):
    nets = [dict(id=n, label=net_label(n), arch=n[:3]) for n in NETS]
    payload_rows = []
    for row in rows:
        if row['chain'].endswith('another-seed'):
            vals = {site: [seed_pair(s, a, site) if row['chain'] == 'another-seed'
                           else metric(s, a + 's0', row['chain'], site) for a in SEED_PAIRS] for site in sites}
            ids = [dict(id=a, label=f'{ARCH[a]}, seed 0 vs seed 1', arch=a) for a in SEED_PAIRS]
        else:
            vals = {site: [metric(s, n, row['chain'], site) for n in NETS] for site in sites}
            ids = nets
        means = {site: float(np.mean(v)) for site, v in vals.items()}
        for site in sites:
            add(out, f'{prefix}.{row["key"]}.{site}', means[site],
                f'mean over {len(vals[site])} of {row["chain"]} {site} neighbour agreement, K={K}', pct=True)
            agg = s['aggregates'].get(row['chain'], {}).get(site, {}).get(str(K), {}).get('neighbour_agreement')
            if agg is not None:
                require(abs(agg['mean'] - means[site]) < 1e-12, f'{row["chain"]} {site}: aggregate mean differs')
        payload_rows.append(dict(id=row['key'], label=row['label'], short=row['short'], ref=row.get('ref', False),
                                 points=[[dict(net=d['id'], label=d['label'], arch=d['arch'], v=100 * v,
                                               text=fmt(v, 0, pct=True)) for d, v in zip(ids, vals[site], strict=True)]
                                         for site in sites],
                                 mean=[100 * means[site] for site in sites],
                                 meanText=[fmt(means[site], 0, pct=True) for site in sites]))
    return dict(sites=site_labels, rows=payload_rows, arches=[dict(id=a, label=ARCH[a]) for a in SEED_PAIRS])


MAIN_ROWS = (
    dict(key='ends', chain='ends', label='Stem and logits only, tied directly', short='ends only'),
    dict(key='interior', chain='interior-replaced', label='Full length, inner graphs replaced by copies of the ends',
         short='inner graphs replaced'),
    dict(key='own', chain='own', label='Each end mapped alone, not tied', short='each end alone'),
    dict(key='seed', chain='another-seed', label='For scale: the full map of another training seed', short='another seed',
         ref=True),
)
PIX_ROWS = (
    dict(key='ends', chain='pix-ends', label='Pixels and logits only, tied directly', short='ends only'),
    dict(key='interior', chain='pix-interior-replaced', label='Full length, inner graphs replaced by copies of the ends',
         short='inner graphs replaced'),
    dict(key='own', chain='pix-own', label='Each end mapped alone, not tied', short='each end alone'),
)


# ---------------------------------------------------------------- line charts
def kept_payload(out, s):
    x = ['2', '3', '4', '6', 'all']
    series = []
    for site, label, sid in (('stem', 'stem', 'stem'), ('logits', 'logits', 'logits')):
        per = []
        for n in NETS:
            line = [metric(s, n, c, site) for c in KEPT] + [metric(s, n, 'full', site)]
            require(line[0] == metric(s, n, 'ends', site), f'{n} {site}: kept-2 differs from ends')
            require(line[-1] == 1.0, f'{n} {site}: full against itself is not 1')
            per.append(line)
        mean = np.mean(per, axis=0)
        for c, v in zip(KEPT[1:], mean[1:4], strict=True):
            add(out, f'kept.{c[5:]}.{site}', v, f'mean over 6 networks of {c} {site} neighbour agreement', pct=True)
        add(out, f'kept.6.{site}.min', min(p[3] for p in per), f'minimum over 6 networks of kept-6 {site}', pct=True)
        add(out, f'kept.6.{site}.max', max(p[3] for p in per), f'maximum over 6 networks of kept-6 {site}', pct=True)
        # The full map against itself (the last column) is 100% by definition, so it is not plotted.
        series.append(dict(id=sid, label=label, short=label, y=(100 * mean[:4]).tolist(),
                           display=[fmt(v, 0, pct=True) for v in mean[:4]],
                           pairs=[(100 * np.array(p[:4])).tolist() for p in per]))
        require(all(np.all(np.diff(p[:4]) > 0) for p in per), f'{site}: agreement does not rise at every step for every network')
    better = all(metric(s, n, 'kept-6', site) > metric(s, n, 'ends', site) for n in NETS for site in ('stem', 'logits'))
    require(better, 'kept-6 is not above ends for every network and end')
    return dict(x=x[:4], xTick=['2\n(ends)', '3', '4', '6'], xlabel='layers kept', atText='Layers kept:',
                ylabel='neighbours shared with the full map (%)', yrange=[0, 100], yticks=[0, 25, 50, 75, 100],
                series=series, pairsLabel='Show each network', ends=[])


def sweep_payload(out, s):
    mult = ['1/16', '1/4', '1', '4', '16']
    series = []
    for site, name, label, sid, dash in (('stem', 'neighbour_agreement', 'stem: neighbours shared', 'stem', None),
                                         ('logits', 'neighbour_agreement', 'logits: neighbours shared', 'logits', None),
                                         ('stem', 'class_purity', 'stem: same-class neighbours', 'stempurity', '5 4')):
        mean = [mean_over(s, c, site, name=name)[0] for c in SWEEP]
        series.append(dict(id=sid, set=site, label=label, short=label.replace('neighbours shared', 'shared').replace('same-class neighbours', 'same class'), y=[100 * v for v in mean],
                           display=[fmt(v, 0, pct=True) for v in mean], **({'dash': dash} if dash else {})))
        for c, v in zip(SWEEP, mean, strict=True):
            tag = c.split('@')[1].replace('.', '_').replace('x', '')
            add(out, f'sweep.{tag}.{site}.{"agree" if name == "neighbour_agreement" else "purity"}', v,
                f'mean over 6 networks of {c} {site} {name}', pct=True)
    return dict(x=mult, xlabel='multiple of the balance strength', atText='Tie strength ×', idleText='Point at a strength to read the values there', ylabel='% (mean of six networks)',
                yrange=[0, 100], yticks=[0, 25, 50, 75, 100], series=series, ends=[])


# ---------------------------------------------------------------- scalar facts
def facts(out, s, z_all):
    add(out, 'probe.n', N, 'probe images', tier='R')
    add(out, 'nbrs.k', NN, 'neighbours compared per image', tier='R')
    add(out, 'modes.k', K, 'map coordinates (K)', tier='R')
    add(out, 'nets.n', len(NETS), 'networks', tier='R')
    for a, n in NATIVE.items():
        add(out, f'sites.{a}', n, f'{ARCH[a]} native chain sites', tier='R')
        require(len(s['chain_metadata'][a + 's0']['full']['selected_sites']) == n, f'{a}: native site count')
    add(out, 'chance', NN / (N - 1), 'exact chance agreement 15/1999', 2, pct=True, tier='R')
    add(out, 'chance.measured', mean_over(s, 'chance', 'stem')[0], 'mean over 6 networks of chance stem agreement', 2, pct=True)

    # per-architecture logits agreement of the two-site map
    for a in SEED_PAIRS:
        v = np.mean([metric(s, a + sd, 'ends', 'logits') for sd in ('s0', 's1')])
        add(out, f'ends.logits.{a}', v, f'mean of two seeds of {a} ends logits agreement', pct=True)
    # class purity at the logits and stem
    for c in ('full', 'ends'):
        for site in ('stem', 'logits'):
            add(out, f'purity.{c}.{site}', mean_over(s, c, site, name='class_purity')[0],
                f'mean over 6 networks of {c} {site} class purity', 1, pct=True)
    # what the correct image pairing adds (ends minus broken, broken = mean of five permutations)
    for site in ('stem', 'logits'):
        ends, broken, own = (mean_over(s, c, site)[0] for c in ('ends', 'broken', 'own'))
        add(out, f'broken.{site}', broken, f'mean over 6 networks of broken {site}', pct=True)
        add(out, f'pairing.gain.{site}', 100 * (ends - broken), f'ends minus broken {site}, percentage points', 1)
        add(out, f'own.gain.{site}', 100 * (ends - own), f'ends minus own {site}, percentage points', 1)
        # each end alone with only its first four coordinates (recomputed here from the stored frames)
        own4 = []
        for n, z in z_all.items():
            i = 0 if site == 'stem' else 1
            full_nn = nbrs(z['full/frames'][i, :, :K].astype(np.float64))
            own4.append(shared(full_nn, nbrs(z['own/frames'][i, :, :4].astype(np.float64))).mean() / NN)
        add(out, f'own4.{site}', float(np.mean(own4)), f'mean over 6 networks: own {site}, first 4 coordinates only', pct=True)
    # four strong directions per end in the two-site map
    share4, sv5 = [], []
    for z in z_all.values():
        for i in (0, 1):
            sv = np.linalg.svd(z['ends/frames'][i, :, :K].astype(np.float64), compute_uv=False)
            share4.append(np.sum(sv[:4] ** 2) / np.sum(sv ** 2))
            sv5.append(sv[4])
    add(out, 'sv.share4.min', min(share4), 'two-site end frames: smallest share of squared norm in top 4 directions', 1, pct=True)
    add(out, 'sv.share4.max', max(share4), 'two-site end frames: largest share of squared norm in top 4 directions', 1, pct=True)
    add(out, 'sv.fifth.max', max(sv5), 'two-site end frames: largest fifth singular value', 2)
    # the full chain's per-link strength on the single link
    ratios = [s['chain_metadata'][n]['ends@tfull']['t'] / s['chain_metadata'][n]['ends']['t'] for n in NETS]
    add(out, 'tfull.ratio.min', min(ratios), 'full-chain t over two-site t*, minimum over 6 networks', 0)
    add(out, 'tfull.ratio.max', max(ratios), 'full-chain t over two-site t*, maximum over 6 networks', 0)
    for site in ('stem', 'logits'):
        add(out, f'tfull.{site}', mean_over(s, 'ends@tfull', site)[0], f'mean over 6 networks of ends@tfull {site}', pct=True)
        add(out, f'gap.{site}', mean_over(s, 'ends@gap', site)[0], f'mean over 6 networks of ends@gap {site}', pct=True)
        add(out, f'sweepmax.{site}', mean_over(s, 'ends@sweep-max', site)[0], f'mean over 6 networks of ends@sweep-max {site}', 1, pct=True)
        add(out, f'ends1.{site}', mean_over(s, 'ends', site)[0], f'mean over 6 networks of ends {site} (one decimal)', 1, pct=True)
    add(out, 'tfull.purity.stem', mean_over(s, 'ends@tfull', 'stem', name='class_purity')[0],
        'mean over 6 networks of ends@tfull stem class purity', pct=True)
    # cutoff sensitivity
    for k in (3, 16):
        for site in ('stem', 'logits'):
            add(out, f'k{k}.ends.{site}', mean_over(s, 'ends', site, k=k)[0], f'mean over 6 of ends {site} at K={k}', pct=True)
    # reproduction and rounding controls
    rep = [metric(s, n, 'reproduction-archive16', site) for n in NETS for site in ('stem', 'logits')]
    add(out, 'repro.min', min(rep), 'minimum over networks and ends of agreement with the archived 16-bit frames', 2, pct=True)
    for site in ('stem', 'logits'):
        v8 = [metric(s, n, 'reproduction-viewer8', site) for n in NETS]
        add(out, f'viewer8.{site}.min', min(v8), f'minimum over 6 of agreement with 8-bit viewer frames, {site}', pct=True)
        add(out, f'viewer8.{site}.max', max(v8), f'maximum over 6 of agreement with 8-bit viewer frames, {site}', pct=True)


def build_card(out):
    def token(k):
        require(k in out.facts, f'card references unknown fact {k}')
        return '{{fact:x.' + ID + '.' + k + '}}'

    card = dict(title='Does the map need the layers in between?',
                answer=f'For which images are neighbours, yes. Built from the stem and logits alone, the map keeps on average '
                       f'{token("main.ends.stem")} of an image’s nearest neighbours at the stem and '
                       f'{token("main.ends.logits")} at the logits; the class picture at the logits survives.',
                numbers=[f'Stem: {token("main.ends.stem")} of neighbours kept',
                         f'Logits: {token("main.ends.logits")} kept; same-class neighbours {token("purity.full.logits")} → '
                         f'{token("purity.ends.logits")}',
                         f'Inner graphs replaced by copies of the ends: {token("main.interior.stem")} / '
                         f'{token("main.interior.logits")}'])
    thumb = SITE / f'assets/fig/x_{ID}_thumb.webp'
    if thumb.is_file():
        card['thumb'] = thumb.relative_to(SITE).as_posix()
    return card


def main():
    check_inputs()
    s = json.loads((ROOT / DATA / 'summary.json').read_text())
    for name, digest in s['sha256'].items():
        require(PINS[DATA / name] == digest, f'{name}: summary.json records a different hash')
    require(s['n_probe'] == N and s['neighbours'] == NN, 'probe size or neighbour count changed')
    labels = np.fromfile(ROOT / PROBE_LABELS, dtype=np.uint8)
    require(labels.shape == (N,) and np.all(np.bincount(labels) == N // 10), 'probe labels: expected 200 per class')
    with Image.open(ROOT / PROBE_SPRITE) as im:
        require(im.format == 'WEBP' and im.size == (COLS * TILE, N // COLS * TILE), f'sprite geometry {im.size}')
    z_all = {n: np.load(ROOT / DATA / f'{n}.npz') for n in NETS}

    out = Out(ID)
    facts(out, s, z_all)
    out.chart('maps', maps_payload(out, s, z_all[EXAMPLE], labels))
    out.chart('strip', strip_payload(out, s, MAIN_ROWS, ('stem', 'logits'), ['stem', 'logits'], 'main'))
    out.chart('pixstrip', strip_payload(out, s, PIX_ROWS, ('pixels', 'logits'), ['pixels', 'logits'], 'pix'))
    out.chart('kept', kept_payload(out, s))
    out.chart('sweep', sweep_payload(out, s))
    out.chart('card', build_card(out))
    out.write()
    print(f'{len(PINS)} input pins; {len(out.facts)} facts; {len(out.charts)} payload keys; '
          f'start image {out.charts["maps"]["start"]}')


if __name__ == '__main__':
    main()
