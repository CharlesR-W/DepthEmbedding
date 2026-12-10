"""Write site/assets/talk/sets/: SEBA sets of the supra-Laplacian through depth and through training.

    uv run --with torch --with numpy --with scipy --with pillow --with matplotlib python sets_export.py depth
    uv run ... python sets_export.py train          # needs data/sets/train_<site>_<subset>.npz from sets_modal.py

Inputs: data/r20s0b/{probe.npz,meta.json,spacetime/st_64000_0.npz}, data/stnets/r20s1/st_64000_0.npz,
data/sets/depth_64000.npz (shuffle control), data/sets/train_*.npz, data/sets/extract_all.json, data/sets/emb_*_all.npy.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

import sets_analysis as A

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'site/assets/talk/sets'
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
COLORS = ['#4e79a7', '#f28e2b', '#59a14f', '#e15759', '#76b7b2', '#edc948', '#b07aa1', '#ff9da7', '#9c755f', '#bab0ac']
KEEP = -0.25
KEPT_RULE = f'kept = SEBA reliability (minimum of the unclipped vector, max scaled to 1) above {KEEP}; a flag only, nothing is removed'


def labels():
    return np.load(ROOT / 'data/r20s0b/probe.npz')['labels'].astype(int)


def sprite():
    from PIL import Image
    im = Image.open(ROOT / 'build/vsrc/d/sprite.webp').convert('RGB')
    assert im.size == (1600, 1280), im.size
    im.save(OUT / 'sprite.png', optimize=True)
    (OUT / 'sprite.json').write_text(json.dumps(dict(tile=32, cols=50, rows=40, n=2000, labels=labels().tolist(), classes=CLASSES)))
    return np.asarray(im)


def tile(sp, i):
    return sp[32 * (i // 50):32 * (i // 50) + 32, 32 * (i % 50):32 * (i % 50) + 32]


def unpermute(s, perms):
    """Shuffle-control weights back to original image order: index i of slice l holds image perms[l][i]."""
    out = np.zeros_like(s)
    for l, p in enumerate(perms):
        out[:, l, p] = s[:, l]
    return out


def shuffle_perms(nl, n=2000):
    rng = np.random.default_rng(0)                       # as sets_modal._solve
    return np.stack([rng.permutation(n) for _ in range(nl)])


def build(g, vals, k, slices, lab, extra, controls=None, shuf=None):
    """One JSON dict for K sets. controls: {name: (weights (k', L, N) in original image order, summary)}."""
    s, rel = A.seba_sets(g, k)
    sets = A.summarise(s, lab, slices, CLASSES, rel)
    for st in sets:
        st['kept'] = bool(st['reliability'] > KEEP)
        st['match'] = {}
    doc = dict(n=int(s.shape[2]), slices=[str(x) for x in slices], classes=CLASSES, K=k, threshold=A.THRESH,
               kept_rule=KEPT_RULE, eigenvalues=A.r(vals, 4), **extra, sets=sets, overlap=A.r(A.cosines(s, s)), control={})
    for name, (cs, crel, clab, cperms) in (controls or {}).items():
        csum = A.summarise(cs if cperms is None else cs, clab, slices, CLASSES, crel, perms=cperms)
        orig = cs if cperms is None else unpermute(cs, cperms)
        m = A.cosines(s, orig)
        for st in sets:
            st['match'][name] = round(float(m[st['id']].max()), 3)
            st['match'][name + '_set'] = int(m[st['id']].argmax())
        doc['control'][name] = dict(sets=csum, match_matrix=A.r(m))
    return doc, s


def write_weights(s, name):
    q = np.round(255 * s).astype(np.uint8)
    (OUT / name).write_bytes(gzip.compress(q.tobytes(), 6))
    return list(q.shape)


def preview(doc, s, sp, path, title, max_sets=16, xlabel='layer', perms=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sets = doc['sets'][:max_sets]
    nl = len(doc['slices'])
    order = sorted(range(len(sets)), key=lambda j: (sets[j]['peak_slice'], sets[j]['span'][0]))
    fig = plt.figure(figsize=(15, .95 * len(sets) + 1.2))
    gs = fig.add_gridspec(len(sets), 3, width_ratios=[3.2, 4, 4], hspace=.35, wspace=.06)
    x = np.arange(nl)
    for row, j in enumerate(order):
        st = sets[j]
        ax = fig.add_subplot(gs[row, 0])
        cls = np.array(st['class_by_slice']) * np.array(st['mass_by_slice'])[:, None]
        bottom = np.zeros(nl)
        for c in range(10):
            ax.bar(x, cls[:, c], bottom=bottom, color=COLORS[c], width=1.0, linewidth=0)
            bottom += cls[:, c]
        ax.set_xlim(-.5, nl - .5); ax.set_yticks([])
        ax.set_ylabel(f"{st['id']}", rotation=0, labelpad=12, va='center', fontsize=9)
        if row == len(sets) - 1:
            tk = x if nl <= 16 else x[::max(1, nl // 10)]
            ax.set_xticks(tk); ax.set_xticklabels([doc['slices'][i] for i in tk], fontsize=7, rotation=45 if nl > 16 else 0)
            ax.set_xlabel(f'{xlabel}  (bar = total weight, colour = class)', fontsize=8)
        else:
            ax.set_xticks([])
        ax.text(.01, .93, f"{st['label']}   rel {st['reliability']:+.2f}" + ''.join(f"  {k} {v:.2f}" for k, v in st['match'].items() if not k.endswith('_set')),
                transform=ax.transAxes, fontsize=7, va='top')
        for col, top in enumerate(st['top'][:2]):
            ax = fig.add_subplot(gs[row, 1 + col])
            strip = np.concatenate([tile(sp, i) for i in top['images'][:16]], 1)
            ax.imshow(strip); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"top images at {xlabel} {doc['slices'][top['slice']]}", fontsize=7, pad=1)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[c]) for c in range(10)]
    fig.legend(handles, CLASSES, ncol=10, loc='upper center', fontsize=8, frameon=False, bbox_to_anchor=(.5, .995 - .012))
    fig.suptitle(title, fontsize=10, y=.999)
    fig.savefig(path, dpi=110, bbox_inches='tight'); plt.close(fig)


def preview_bands(docs, path, title, xlabel='layer'):
    """Share of each set's weight per slice, one panel per (name, doc)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(docs), figsize=(5.2 * len(docs), 4.6), squeeze=False)
    for ax, (name, doc) in zip(axes[0], docs):
        sets = sorted(doc['sets'], key=lambda st: (st['peak_slice'], st['span'][0]))
        m = np.array([np.array(st['mass_by_slice']) for st in sets])
        im = ax.imshow(m, aspect='auto', cmap='magma', interpolation='nearest')
        nl = m.shape[1]
        tk = np.arange(nl) if nl <= 16 else np.arange(nl)[::max(1, nl // 10)]
        ax.set_xticks(tk); ax.set_xticklabels([doc['slices'][i] for i in tk], fontsize=7, rotation=45)
        ax.set_yticks(range(len(sets))); ax.set_yticklabels([f"{st.get('label', '')} ({st['id']})" for st in sets], fontsize=7)
        ax.set_title(name, fontsize=9); ax.set_xlabel(xlabel, fontsize=8)
        fig.colorbar(im, ax=ax, fraction=.04, label='total weight (images)')
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=110, bbox_inches='tight'); plt.close(fig)


def depth():
    sp = sprite()
    lab = labels()
    meta = json.loads((ROOT / 'data/r20s0b/meta.json').read_text()); slices = meta['sites']
    ctrl = np.load(ROOT / 'data/sets/depth_64000.npz') if (ROOT / 'data/sets/depth_64000.npz').exists() else None
    perms = shuffle_perms(len(slices))
    docs = {}
    for fi, suffix, fname, cfi in [(3, '', 't = t*', 0), (2, '_q', 't = t*/4', 1)]:
        g, vals, t, tstar = A.stored_modes(ROOT / 'data/r20s0b/spacetime/st_64000_0.npz', fi)
        g1, vals1, _, _ = A.stored_modes(ROOT / 'data/stnets/r20s1/st_64000_0.npz', fi)
        for k in (8, 16):
            controls = {}
            s1, rel1 = A.seba_sets(g1, k)
            controls['seed1'] = (s1, rel1, lab, None)
            if ctrl is not None:
                ss, srel = A.seba_sets(ctrl[f'shuf_vecs_{cfi}'].astype(np.float64), k)
                controls['shuffled'] = (ss, srel, lab[perms], perms)
            extra = dict(experiment='depth', net='ResNet-20 seed 0, CIFAR-10, final weights (step 64,000)',
                         coupling=dict(t=round(t, 4), t_over_tstar=round(t / tstar, 4)),
                         K_choice='No eigenvalue gap singles out a K (ratios of consecutive eigenvalues after the second are under 1.1), '
                                  'so K = 8 and K = 16 are both given; SEBA gets the constant vector and the first K - 1 '
                                  'slice-mean-zero eigenvectors, and each set carries its own reliability.')
            doc, s = build(g, vals, k, slices, lab, extra, controls)
            doc['control']['what'] = ('seed1: the same pipeline on ResNet-20 seed 1 (same 2,000 images, same sites); match = cosine between weight '
                                      'vectors on all (layer, image) pairs, best over the other network\'s sets. shuffled: images relabelled '
                                      'independently at every layer before coupling (each layer keeps its own graph; the correspondence between '
                                      'layers is destroyed), same coupling t; its sets are mapped back to the true image order before matching.')
            if ctrl is not None:
                doc['control']['shuffled']['eigenvalues'] = A.r(ctrl[f'shuf_vals_{cfi}'], 4)
                doc['control']['shuffled']['real_eigenvalues_recomputed'] = A.r(ctrl[f'vals_{cfi}'], 4)
            doc['control']['seed1']['eigenvalues'] = A.r(vals1, 4)
            doc['weights'] = dict(file=f'supra_weights_k{k}{suffix}.bin.gz', dtype='uint8', scale=255,
                                  shape=write_weights(s, f'supra_weights_k{k}{suffix}.bin.gz'))
            (OUT / f'supra_sets_k{k}{suffix}.json').write_text(json.dumps(doc, separators=(',', ':')))
            docs[(k, suffix)] = doc
            print(f'== depth K={k} {fname}'); A.describe(doc['sets'], slices)
            print('   seed1 match', [st['match'].get('seed1') for st in doc['sets']])
            print('   shuffled match', [st['match'].get('shuffled') for st in doc['sets']])
            if 'shuffled' in doc['control']:
                print('   shuffled sets:'); A.describe(doc['control']['shuffled']['sets'], slices)
            preview(doc, s, sp, OUT / f'preview_supra_k{k}{suffix}.png',
                    f'SEBA sets of the supra-Laplacian, ResNet-20 seed 0, CIFAR-10, K = {k}, {fname}  (rows ordered by peak layer; left number = set id)')
    (OUT / 'supra_sets.json').write_text((OUT / 'supra_sets_k16.json').read_text())
    preview_bands([('K = 16, t = t*', docs[(16, '')]), ('K = 16, t = t*/4', docs[(16, '_q')])] +
                  ([('shuffled control, K = 16, t = t*', dict(slices=slices, sets=docs[(16, '')]['control']['shuffled']['sets']))] if ctrl is not None else []),
                  OUT / 'preview_supra_bands.png', 'Where each set lives: total weight per layer')
    return docs


def cm():
    """Coherent Modes comparison: SEBA on the first K eigenvectors of ONE walk, the average of the layer walks over a
    layer range. One weight per image (no layer axis); compared with the supra sets layer by layer."""
    sp = sprite(); lab = labels()
    meta = json.loads((ROOT / 'data/r20s0b/meta.json').read_text()); slices = meta['sites']
    z = np.load(ROOT / 'data/sets/cm_blocks.npz')
    sup = json.loads((OUT / 'supra_sets_k16.json').read_text())
    w = np.frombuffer(gzip.decompress((OUT / sup['weights']['file']).read_bytes()), np.uint8).reshape(sup['weights']['shape']) / 255
    ranges = dict(all=(0, 12), early=(0, 6), late=(6, 12))
    out = dict(n=2000, classes=CLASSES, slices=[str(x) for x in slices], threshold=A.THRESH, kept_rule=KEPT_RULE,
               what='Coherent Modes sets: one walk per layer range (the average of the layer walks in the range), SEBA on its first K '
                    'eigenvectors (constant included). One weight per image, fixed over the range. supra_cos_by_layer[l] = cosine between '
                    'this set and the best-matching supra set (supra_sets_k16.json) restricted to layer l; supra_set = that set\'s id '
                    '(chosen by the mean cosine over the range).', ranges={})
    for name, (a, b) in ranges.items():
        for k in (8, 16):
            g = z[f'avg_{name}_vecs'].astype(np.float64)[None, :, 1:]          # (1, N, 16) nontrivial
            s, rel = A.seba_sets(g, k)
            sets = A.summarise(s, lab, [f'{slices[a]}..{slices[b - 1]}'], CLASSES, rel, n_top_slices=1)
            c = np.stack([A.cosines(s[:, 0], w[:, l]) for l in range(len(slices))], 2)          # (k, 16, L)
            for st in sets:
                st['kept'] = bool(st['reliability'] > KEEP)
                j = int(c[st['id'], :, a:b].mean(1).argmax())
                st['supra_set'] = j; st['supra_label'] = sup['sets'][j]['label']
                st['supra_cos_by_layer'] = A.r(c[st['id'], j])
                for key in ('mass_by_slice', 'size_by_slice', 'share_by_slice', 'class_by_slice', 'purity_by_slice', 'adjacent_cos', 'peak_slice', 'span'):
                    if key in st and key.endswith('_by_slice'):
                        st[key.replace('_by_slice', '')] = st.pop(key)[0]
                    else:
                        st.pop(key, None)
            doc = dict(layers=[a, b - 1], K=k, eigenvalues=A.r(z[f'avg_{name}_vals'], 4), sets=sets)
            doc['weights'] = dict(file=f'cm_weights_{name}_k{k}.bin.gz', dtype='uint8', scale=255, shape=write_weights(s, f'cm_weights_{name}_k{k}.bin.gz'))
            out['ranges'][f'{name}_k{k}'] = doc
            print(f'== cm {name} K={k}')
            for st in sorted(sets, key=lambda x: -x['size']):
                print(f"  {st['id']:2d} rel {st['reliability']:+.2f} size {st['size']:4d} purity {st['purity']:.2f} {st['label']:28s} "
                      f"-> supra {st['supra_set']:2d} [{st['supra_label']}] cos {' '.join(f'{x:.2f}' for x in st['supra_cos_by_layer'])}")
            if k == 16:
                d2 = dict(slices=[f'{slices[a]}..{slices[b - 1]}'], sets=A.summarise(s, lab, [f'{slices[a]}..{slices[b - 1]}'], CLASSES, rel, n_top_slices=1), classes=CLASSES)
                for st in d2['sets']:
                    st['match'] = {}
                preview(d2, s, sp, OUT / f'preview_cm_{name}_k16.png',
                        f'Coherent Modes sets (average walk over layers {slices[a]}..{slices[b - 1]}, then SEBA), ResNet-20 seed 0, K = 16')
    (OUT / 'cm_sets.json').write_text(json.dumps(out, separators=(',', ':')))


def coords():
    """2-D (3 stored) coordinates of the 2,000 images at every slice: slices of the first three slice-mean-zero supra
    eigenvectors, scaled to unit variance over all (slice, image) pairs, clipped at +-4, uint8."""
    def put(g, name):
        x = g[:, :, :3] * np.sqrt(g.shape[0] * g.shape[1])
        q = np.round((np.clip(x, -4, 4) / 4 + 1) * 127.5).astype(np.uint8)
        (OUT / name).write_bytes(gzip.compress(q.tobytes(), 6))
        print(name, q.shape, 'clipped share', float((np.abs(x) > 4).mean()))
    for fi, suffix in ((3, ''), (2, '_q')):
        put(A.stored_modes(ROOT / 'data/r20s0b/spacetime/st_64000_0.npz', fi)[0], f'supra_coords{suffix}.bin.gz')
    for site in ('b5', 'b9'):
        z = np.load(ROOT / f'data/sets/train_{site}_lin.npz')
        for fi, suffix in ((0, ''), (1, '_q')):
            put(z[f'vecs_{fi}'].astype(np.float64), f'train_coords_{site}{suffix}.bin.gz')


def coupling():
    """How the through-training sets split in time at four couplings (t*/4, t*, 4 t*, 16 t*), both sites, K = 16."""
    out = dict(what='Through-training SEBA sets (K = 16, lin checkpoints) at four couplings: how many sets live only at the start, '
                    'only in the middle, only at the end, or over the whole run. Span rule as in train_sets (run of checkpoints '
                    'around the peak with total weight at least a fifth of the peak). Steps are training steps.', sites={})
    for site in ('b5', 'b9'):
        rows = []
        for fn, key, fac in ((f'train_{site}_lin.npz', 'vecs_1', .25), (f'train_{site}_lin.npz', 'vecs_0', 1.),
                             (f'train_{site}_lin_strong.npz', 'vecs_0', 4.), (f'train_{site}_lin_strong.npz', 'vecs_1', 16.)):
            g = np.load(ROOT / 'data/sets' / fn)[key].astype(np.float64)
            st = A.summarise(A.seba_sets(g, 16)[0], np.zeros(g.shape[1], int), list(range(g.shape[0])), ['x'], np.zeros(16), with_top=False)
            sp = sorted((x['span'][0] * 1280, x['span'][1] * 1280) for x in st)
            end = (g.shape[0] - 1) * 1280
            rows.append(dict(factor=fac,
                             start_only=sum(a == 0 and b < end for a, b in sp), middle=sum(a > 0 and b < end for a, b in sp),
                             end_only=sum(a > 0 and b == end for a, b in sp), whole=sum(a == 0 and b == end for a, b in sp),
                             start_only_ends=[b for a, b in sp if a == 0 and b < end],
                             end_only_begins=[a for a, b in sp if a > 0 and b == end], spans=sp))
            print(site, fac, {k: rows[-1][k] for k in ('start_only', 'middle', 'end_only', 'whole')})
        out['sites'][site] = rows
    (OUT / 'train_coupling.json').write_text(json.dumps(out, separators=(',', ':')))


def finish():
    """train_sets.json (both sites) and the monitor / bands previews from the per-file JSONs already written."""
    docs = {p.stem[len('train_sets_'):]: json.loads(p.read_text()) for p in OUT.glob('train_sets_b*_k16*.json')}
    names = {'b5': 'layer 6 of 12 (residual block 5 of 9, the middle one)', 'b9': 'layer 10 of 12 (residual block 9, the last one)'}
    for sub, fn in (('lin', 'train_sets.json'), ('log', 'train_sets_log.json')):
        if f'b5_{sub}_k16' in docs and f'b9_{sub}_k16' in docs:
            (OUT / fn).write_text(json.dumps(dict(
                what='Through-training SEBA sets at two sites of the same network (ResNet-20 seed 0). Each entry of sites has the schema of '
                     'supra_sets.json with training checkpoints as slices (slices = steps), plus monitor.',
                sites=[dict(docs[f'{site}_{sub}_k16'], site_name=names[site]) for site in ('b5', 'b9')]), separators=(',', ':')))
            print('wrote', fn)
    preview_monitor(docs, OUT / 'preview_train_monitor.png')
    preview_bands([(k, docs[k]) for k in ('b5_lin_k16', 'b9_lin_k16', 'b9_log_k16', 'b9_lin_k16_q') if k in docs],
                  OUT / 'preview_train_bands.png', 'Where each set lives in training: total weight per checkpoint', xlabel='step')


def proj_dist(a, b):
    """curves2.py's D for two N x K blocks, each scaled to unit Frobenius norm."""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    aa, bb, ab = a.T @ a, b.T @ b, a.T @ b
    na, nb = (aa ** 2).sum(), (bb ** 2).sum()
    return float((na + nb - 2 * (ab ** 2).sum()) / (na + nb))


def train():
    from PIL import Image
    sp = np.asarray(Image.open(OUT / 'sprite.png').convert('RGB'))
    lab = labels()
    rows = sorted(json.loads((ROOT / 'data/sets/extract_all.json').read_text()), key=lambda r_: r_['step'])
    all_steps = [r_['step'] for r_ in rows]
    loss = {}
    for line in (ROOT / 'data/r20s0b/metrics.jsonl').read_text().splitlines():
        m = json.loads(line); loss[m['step']] = m
    rng = np.random.default_rng(0)
    docs = {}
    for site in ('b9', 'b5'):
        emb = np.load(ROOT / f'data/sets/emb_{site}_all.npy').astype(np.float64)          # (73, N, 16) in extract order
        order_ = json.loads((ROOT / 'data/sets/extract_all.json').read_text())
        emb = emb[np.argsort([r_['step'] for r_ in order_])]
        mon_all = dict(steps=all_steps, test_acc=[round(r_['test_acc'], 4) for r_ in rows],
                       proj_dist=[round(proj_dist(emb[i], emb[i + 1]), 4) for i in range(len(emb) - 1)],
                       proj_dist_shuffled=round(float(np.mean([proj_dist(emb[-1], emb[-2][rng.permutation(2000)]) for _ in range(3)])), 4),
                       note='all 73 saved checkpoints; gaps between checkpoints are unequal (1, 16..512, 256, then 1,280 steps)')
        for sub in ('lin', 'log'):
            path = ROOT / f'data/sets/train_{site}_{sub}.npz'
            if not path.exists():
                continue
            z = np.load(path)
            steps = [int(x) for x in z['steps']]; nl = len(steps)
            perms = shuffle_perms(nl)
            sel = [all_steps.index(x) for x in steps]
            for fi, suffix, fname in [(0, '', 't = t*'), (1, '_q', 't = t*/4')]:
                g = z[f'vecs_{fi}'].astype(np.float64); vals = z[f'vals_{fi}']
                t = float(z['tstar'] * z['factors'][fi])
                gk = g[:, :, :16]
                monitor = dict(
                    steps=steps,
                    mid_steps=[round(float((steps[i] + steps[i + 1]) / 2), 1) for i in range(nl - 1)],
                    proj_dist=[round(proj_dist(emb[sel[i]], emb[sel[i + 1]]), 4) for i in range(nl - 1)],
                    proj_dist_supra=[round(proj_dist(gk[i], gk[i + 1]), 4) for i in range(nl - 1)],
                    proj_dist_shuffled=mon_all['proj_dist_shuffled'],
                    test_acc=[round(rows[i]['test_acc'], 4) for i in sel],
                    train_loss=[round(float(np.mean([loss[x]['train_loss'] for x in range(max(10, s_ - 190), s_ + 1, 10) if x in loss])), 4) if s_ >= 10 else None for s_ in steps],
                    lr=[loss[s_]['lr'] if s_ in loss else (loss[10]['lr'] if s_ < 10 else None) for s_ in steps],
                    definition='proj_dist: D = |AA^T - BB^T|_F^2 / (|AA^T|_F^2 + |BB^T|_F^2) between consecutive checkpoints, A, B = each checkpoint\'s own first 16 '
                               'nontrivial eigenvectors of its walk at this site (2000 x 16, unit Frobenius norm); 0 = same subspace, about 0.99 for unrelated ones. '
                               'proj_dist_supra: the same between consecutive slices of the 16 supra-Laplacian eigenvectors. train_loss: mean of the logged '
                               'batch losses over the preceding 200 steps. proj_dist_shuffled: D between the last two checkpoints with one of them\'s images shuffled.',
                    all=mon_all)
                for k in (8, 16):
                    ss, srel = A.seba_sets(z[f'shuf_vecs_{fi}'].astype(np.float64), k)
                    extra = dict(experiment='training', net='ResNet-20 seed 0, CIFAR-10', site=site, steps=steps, subset=sub,
                                 coupling=dict(t=round(t, 4), t_over_tstar=float(z['factors'][fi])),
                                 K_choice='K = 8 and K = 16 both given, as for depth; SEBA gets the constant vector and the first K - 1 slice-mean-zero eigenvectors.')
                    doc, s = build(g, vals, k, steps, lab, extra, {'shuffled': (ss, srel, lab[perms], perms)})
                    doc['control']['what'] = ('shuffled: images relabelled independently at every checkpoint before coupling, same coupling t; '
                                              'its sets are mapped back to the true image order before matching (cosine on all (checkpoint, image) pairs).')
                    doc['control']['shuffled']['eigenvalues'] = A.r(z[f'shuf_vals_{fi}'], 4)
                    doc['monitor'] = monitor
                    name = f'{site}_{sub}_k{k}{suffix}'
                    doc['weights'] = dict(file=f'train_weights_{name}.bin.gz', dtype='uint8', scale=255, shape=write_weights(s, f'train_weights_{name}.bin.gz'))
                    (OUT / f'train_sets_{name}.json').write_text(json.dumps(doc, separators=(',', ':')))
                    docs[name] = doc
                    print(f'== train {name}'); A.describe(doc['sets'], steps)
                    print('   shuffled match', [st['match'].get('shuffled') for st in doc['sets']])
                    preview(doc, s, sp, OUT / f'preview_train_{name}.png',
                            f'SEBA sets of the through-training supra-Laplacian, ResNet-20 seed 0, site {site}, {nl} checkpoints ({sub}), K = {k}, {fname}',
                            xlabel='step')
    return docs


def preview_monitor(docs, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex='col')
    for col, (sub, xs) in enumerate([('lin', 'linear'), ('log', 'symlog')]):
        for site, colr in (('b9', '#d62728'), ('b5', '#1f77b4')):
            key = f'{site}_{sub}_k16'
            if key not in docs:
                continue
            m = docs[key]['monitor']
            axes[0, col].plot(m['mid_steps'], m['proj_dist'], '-o', ms=3, color=colr, label=f'{site}: consecutive checkpoints, own embeddings')
            axes[0, col].plot(m['mid_steps'], m['proj_dist_supra'], '--', color=colr, alpha=.6, label=f'{site}: consecutive slices of the supra embedding')
            if site == 'b9':
                axes[1, col].plot(m['steps'], m['test_acc'], '-k', label='test accuracy')
                ax2 = axes[1, col].twinx()
                ax2.plot(m['steps'], [x if x is not None else np.nan for x in m['train_loss']], '-', color='#888', label='train loss (200-step mean)')
                ax2.set_ylabel('train loss'); ax2.set_yscale('log')
                lr = np.array([x if x is not None else np.nan for x in m['lr']], dtype=float)
                for i in np.where(np.abs(np.diff(lr)) / lr[:-1] > .5)[0]:
                    for a in axes[:, col]:
                        a.axvline((m['steps'][i] + m['steps'][i + 1]) / 2, color='#2ca02c', lw=1, ls=':')
        axes[0, col].set_ylabel('projector distance D'); axes[0, col].set_title(f'checkpoint subset "{sub}"', fontsize=9)
        axes[1, col].set_ylabel('test accuracy'); axes[1, col].set_xlabel('training step')
        if xs == 'symlog':
            axes[1, col].set_xscale('symlog', linthresh=1)
        axes[0, col].legend(fontsize=7); axes[1, col].legend(fontsize=7, loc='lower right')
    fig.suptitle('Monitor: how much the neighbour-graph embedding changes between consecutive checkpoints (dotted green = learning-rate change)', fontsize=10)
    fig.savefig(path, dpi=110, bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1]
    if what == 'depth':
        depth()
    elif what == 'cm':
        cm()
    elif what == 'coords':
        coords()
    elif what == 'coupling':
        coupling()
    elif what == 'finish':
        finish()
    elif what == 'train':
        docs = train()
        preview_monitor(docs, OUT / 'preview_train_monitor.png')
        names = {'b5': 'layer 6 of 12 (residual block 5 of 9, the middle one)', 'b9': 'layer 10 of 12 (residual block 9, the last one)'}
        for sub, fn in (('lin', 'train_sets.json'), ('log', 'train_sets_log.json')):
            if f'b5_{sub}_k16' in docs and f'b9_{sub}_k16' in docs:
                (OUT / fn).write_text(json.dumps(dict(
                    what='Through-training SEBA sets at two sites of the same network (ResNet-20 seed 0). Each entry of sites has the schema of '
                         'supra_sets.json with training checkpoints as slices (slices = steps), plus monitor.',
                    sites=[dict(docs[f'{site}_{sub}_k16'], site_name=names[site]) for site in ('b5', 'b9')]), separators=(',', ':')))
        preview_bands([(k, docs[k]) for k in ('b9_lin_k16', 'b9_log_k16', 'b9_lin_k16_q') if k in docs],
                      OUT / 'preview_train_bands.png', 'Where each set lives in training: total weight per checkpoint', xlabel='step')
