"""Build the inv-back story payload, fact catalogue and held-out sprite from frozen runs."""
from base64 import b64encode
from decimal import Decimal, ROUND_HALF_UP
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist

from opdata import ids_bytes, require
from xlib import ROOT, SITE, Out

ID = 'inv-back'
LENGTH = Path('invert/runs/length')
FETCH = Path('data/fetch/crw-depth-invert-results')
INVERT = Path('data/invert')
OP = Path('data/sitex/ops/r20s0-p2-pr300')
PROBE_SPRITE = Path('build/site/d/sprite.webp')
SAMPLE_SPRITE = Path('data/sitex/sprites/inv_H.webp')
P2 = 'P2__pr300__L12'
P8 = 'P8__pr400__L12'
JOINT = FETCH / 'joint' / P2
DECODE = FETCH / 'decode' / P2
P8_SUMMARY = INVERT / 'decode' / P8 / 'summary.json'
P8_B4 = INVERT / 'ddm' / P8 / 'b4.json'
SITES = ('stem', *(f'b{i}' for i in range(1, 10)), 'pool')
ALL_SITES = (*SITES, 'logits')
LAYERS = [*(str(i) for i in range(1, 11)), 'pooled']
CLASSES = ['airplane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
VARIANTS = 'abcdefgh'
CHART_ORDER = 'fcdag'
STRIP_ORDER = 'fadc'
EARLY = slice(0, 5)
L5 = 4
START = 102
START_POS = 669
START_ID = 3310
K, K64, NN = 16, 64, 15
PROBE_N, HELD_N, SAMPLE_N = 2000, 2000, 300
TILE_SIZE = 32
PROBE_COLS, SAMPLE_COLS = 50, 20
FIXTURE_NN = [1680, 1635, 1491, 1386, 1656, 1377, 1758, 1262, 1746, 156, 1396, 275, 1205, 1035, 1296]
PICK_IDS = [398, 604, 84, 53, 159, 321, 311, 339, 191, 38]

# The manifest in the run is provenance, not an output inventory. Pin every
# archive and sidecar explicitly, including the legacy logits decode archive.
PINS = {
    LENGTH: {
        'stem.npz': '831e7169870feaea072f37cedb3726e7a8828fb13d5764b878c6b908b6c00849',
        'stem.json': '707683a7a5772dce12fc4e1c88e46ed9d01235d1dc3028bb31e7f3e6819a82b4',
        'b1.npz': '26a96091bcd037bf86a5b77e5db66262261dcdc38e6d6a18030141db4204e031',
        'b1.json': '7c6da636866e3021fe8b0ff267095b67ebc806510c8b90c24c145e043957faee',
        'b2.npz': '4b431f92584a60207dfe828cb8f6d95d42fca3ca4b250a8890d616c98de2f534',
        'b2.json': '293d64923a8671820a5a72ba4ad56ebb80d55d91d6c65c48507c4d88ceedfbe0',
        'b3.npz': 'c4e3e54c5f268e1b43f0918cec86b7932abe81e342736f32769939f90dcbc599',
        'b3.json': '248d97b8ccf34056bb7f19fee186b539a692c6e6649005802aa58d606b2a37aa',
        'b4.npz': 'b77734afc69b48c7672d7bf6edddd8bdbcf8a1747b39e0fc3ca055498c6be191',
        'b4.json': '73dab83915ac3eaeed099d0f39790a8b7ed731d2233f00b76c87389c11a3405a',
        'b5.npz': 'd34e4e16a9c57ad554e8492ba75e6f9365e3d9cc538c1f2098ee3fc1324d32d9',
        'b5.json': 'bb2c4d54733d334df24c094352c0a39fdb61c3b75639c743cc4cb569e682e55a',
        'b6.npz': '520338047116a65e5acbb0ac24abd6f9f48f3fb2be74cde0dafbdb52739c3d28',
        'b6.json': 'eb9d320a40e10b43e4bf30d436d8a80f011528a3ee5a31768e5d0eb1d1142ff7',
        'b7.npz': '185a2e8b828c159301a1bc4567c90b6e575f4780a5a7a1c71577d135ee05055e',
        'b7.json': '9b381f180629d4c52e41d96851a80e5d54433b83d3181b60e51c8bb4a22223c9',
        'b8.npz': 'fd9a9adff838a5ebf93dffc722691ac6a0337c9da05c29b4445558618fed18e0',
        'b8.json': '3bb1eebc63e95af5bb8ff662b24abb52241e12309ea37e97a6e31a53566b5494',
        'b9.npz': 'ec59fe09113a5032fba95257e43c2d68e038981d05e50f28b44eb81d91cb1fe0',
        'b9.json': '6a23b54961d7f3a42db8978bc963b36dfa8124f85ffcee815fdcae3797305223',
        'pool.npz': 'ebaed3f47e44b486d4bb1d3aff148aca79d3cea97a2c7495fa0f7bb749c76397',
        'pool.json': '50d80d3894607738820840b15856f364092b29581665d20f6bab480a9eb9d8b0',
        'summary.json': '75de90e9fde052d3a8e20fcb5efc548fc899836365b6ec054acc0935d82b870e',
        'meta.json': '2dba8a1a3ec8328f5b26df39bb8481b1012d97b1062a0241fa3583836c2988fb',
    },
    FETCH: {
        'decode/P2__pr300__L12/stem__stem.npz': 'b87d9a09e213f898bf01c483c3d132a5be3d3c86460918bc7b976d417eea4c4e',
        'decode/P2__pr300__L12/b1__b1.npz': '7eb7ebb402cb8522b9badece4e383544eb366ff69f4c050cfbe5d808e2163b63',
        'decode/P2__pr300__L12/b2__b2.npz': '8bede0d4dab767cbceb8d627dfcab1d00f9803554d1e93720ec1f413fd0dfcb8',
        'decode/P2__pr300__L12/b3__b3.npz': 'b7c8487abf0c405fa4bb12ad43d627f8adb8c7ce589aa563ed4e7b42b69ce1d7',
        'decode/P2__pr300__L12/b4__b4.npz': 'c447b2c7fb84836c0870daf92fb269343615ee99f7367a3d0ae26ed7edcfaa7a',
        'decode/P2__pr300__L12/b5__b5.npz': 'a956529fbc5f52fc6b9ef43b79c9b7f83ecb76e3306e094ace507cf0a684dc19',
        'decode/P2__pr300__L12/b6__b6.npz': '937e3a54b91f93d1696c0adcd145a0e921324b09e5aadb3a0391da46a91d7115',
        'decode/P2__pr300__L12/b7__b7.npz': 'a57732be73ad683b2ba7f97e96a794f2ab50205324684080ccbf03bd4349cb1d',
        'decode/P2__pr300__L12/b8__b8.npz': '09f36745800b4800d69e19c9c9dc9e4656567a8ca02bbc40bacac9b7d80cf3d0',
        'decode/P2__pr300__L12/b9__b9.npz': '93b829bd61df9edb882c03426aad6e1cad486b49b01e7dd6d610160a4dd1b853',
        'decode/P2__pr300__L12/pool__pool.npz': 'f6c6a751be16061b6d1615e33b8f8114a4e76ce10c95e190407882dedc004d75',
        'decode/P2__pr300__L12/logits__logits.npz': 'fc56366f808551147ff14792d731892baa3f49d934008fe28dcac624745d8efd',
        'splits.npz': 'c50a4ffb2a302e6076f98b87660264486f72d5497378225c9fd8c28d9d23b68f',
        'acts/c10/meta.npz': '352a987c41d08a70ed6244ff93ba0a9d21ca72ead81af552b7c0a3b7307a66e8',
        'joint/P2__pr300__L12/modes.npz': '81baff9b1a01ac5c3e355457c1d662858b79aa153930b6c5875909ea57b870ae',
        'joint/P2__pr300__L12/coords_H.npz': '605287657b2dd7a5be539d03f1c4506cc67bd4498c439c4f247b8669300c7020',
    },
    INVERT: {
        'results.json': 'b869ae33fec1e2fac62f1e32d0d97d19bef3e8e35a20d1706d97860eb2120b6c',
        'ddm_results.json': 'a60b91726216311b9fa77e77af87fe98006adf713ec2ed573996980372aceb32',
        'ddm/P8__pr400__L12/b4.json': '149986e3047e9836fc0b480c40d6cde7378372e0062fc4c28ab8c069f6bc48a7',
        'dw_results.json': '4694c16479847fe6967a47e313f8d3600cf40129cabcef3deed2536951e6d473',
        'decode/P8__pr400__L12/summary.json': '88f224e9e64aeb9848603c3e80f2f351f4a78e940e85938a6746a82c8b9cf55f',
    },
    OP: {
        'op.json': 'c6b954ae96a0b7e762184654bcdb909c59f8560325886601f460ea37b2372f75',
        'ov/H.json': '199fcf12443bc4efbf03b4d0cdb8120d403b1833cc2584a3b5606e736d4ec3fb',
    },
    Path("."): {
        PROBE_SPRITE: '73e876278c4bd4f48a804e3f79688cc435f8cc30a3c5b8e2ce5785e8ce2dbcb7',
        SAMPLE_SPRITE: '3928f3e50b18eae1d3cf5afc9e31c20b402ca289d261dd474955b1a54ccb818c',
    },
}


def check_inputs():
    for base, pins in PINS.items():
        for name, expected in pins.items():
            path = ROOT / base / name
            with path.open('rb') as f:
                actual = file_digest(f, 'sha256').hexdigest()
            require(actual == expected, f'{path}: SHA-256 is {actual}, expected {expected}')


def read_json(path):
    # The pinned length summary contains bare NaN; only its site order is used.
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def read_npz(path, *fields):
    with np.load(ROOT / path, allow_pickle=False) as z:
        return {k: z[k] for k in fields}


def decode_path(site):
    return DECODE / f'{site}__{site}.npz'


def load_length(site):
    """Translate length-run archive keys at the boundary and enforce the stored schema."""
    path = LENGTH / f'{site}.npz'
    with np.load(path, allow_pickle=False) as z:
        def field(name, dtype, shape=(HELD_N,)):
            a = z[name]
            require(a.dtype == np.dtype(dtype) and a.shape == shape,
                    f'{path}:{name}: expected {shape} {dtype}, got {a.shape} {a.dtype}')
            return a

        row = {name: {v: field(f'{v}|{stored}', dtype) for v in VARIANTS}
               for name, stored, dtype in [('kept', 'agree', 'bool'), ('cls', 'pred', 'int8'),
                                           ('cos', 'cos', 'float64'), ('lenr', 'ratio', 'float64')]}
        row['nn'] = field('nbr_pos', 'int16', (HELD_N, NN))
        for cohort, n in [('h', HELD_N), ('map', PROBE_N)]:
            for key in ('ids', 'orig', 'label', 'norm'):
                row[f'{cohort}_{key}'] = field(f'{cohort}_{key}', 'float64' if key == 'norm' else 'int64', (n,))
        row['lengths'] = {v: field(f'len_{v}', 'float64') for v in 'bdh'}
    sidecar = read_json(LENGTH / f'{site}.json')
    choice = sidecar['h_sel']
    cv = choice['cv_mse']
    expected_family = 'knn:16' if site in ('b9', 'pool') else 'ridge:'
    require(choice['best'] == min(cv, key=cv.__getitem__) and choice['best'].startswith(expected_family),
            f'{site}: unexpected map-only predictor selection {choice["best"]}')
    return row


def same(a, b, where):
    if not np.array_equal(a, b):
        a, b = np.asarray(a), np.asarray(b)
        detail = f'shapes {a.shape} vs {b.shape}'
        if a.shape == b.shape:
            bad = np.argwhere(a != b)
            idx = tuple(bad[0])
            detail = f'{len(bad)} mismatches, first at {idx}: {a[idx]} != {b[idx]}'
        raise ValueError(f'{where}: {detail}')


def check_identity_and_replay(run, split, pred, decode):
    p2, h, p8, labels = (split[k] for k in ('P2', 'H', 'P8', 'labels'))
    require((len(p2), len(h), len(p8)) == (PROBE_N, HELD_N, 8000), 'unexpected split sizes')
    require(not (np.intersect1d(p2, h).size or np.intersect1d(p8, h).size), 'held-out split overlaps map images')
    probe = read_json(OP / 'op.json')['probe']
    require(probe['n'] == PROBE_N and probe['sprite_cols'] == PROBE_COLS and probe['viewer_order'] is True,
            'unexpected operator probe geometry or order')
    require(sha256(ids_bytes(p2)).hexdigest() == probe['ids_sha256'], 'P2 order differs from the viewer probe order')
    modes = read_npz(JOINT / 'modes.npz', 'vecs', 'sites')
    same(modes['sites'], ALL_SITES, 'mode site order')
    coords = read_npz(JOINT / 'coords_H.npz', 'y')['y']
    require(coords.shape == modes['vecs'].shape and coords.shape[:2] == (len(ALL_SITES), HELD_N),
            'unexpected reconstruction coordinate geometry')

    for i, site in enumerate(SITES):
        row = run[site]
        for key, expected in [('h_ids', h), ('map_ids', p2), ('h_label', labels[h]), ('map_label', labels[p2]),
                              ('h_orig', pred[h]), ('map_orig', pred[p2])]:
            same(row[key], expected, f'{site}:{key}')
        distances = cdist(coords[i, :, :K], modes['vecs'][i, :, :K], metric='sqeuclidean')
        nearest = np.argsort(distances, axis=1, kind='stable')[:, :NN]
        same(row['nn'], nearest, f'{site}: ordered neighbour replay')
        require(np.all(np.diff(np.sort(row['nn'], axis=1), axis=1) > 0), f'{site}: repeated neighbour')
        for v, historical in REPLAY.items():
            same(row['kept'][v], decode[site][historical], f'{site}:{v} historical replay')
        same(row['cls']['f'], row['map_orig'][nearest[:, 0]], f'{site}: nearest class replay')
        for v in VARIANTS:
            require(np.all((0 <= row['cls'][v]) & (row['cls'][v] < len(CLASSES))), f'{site}:{v}: invalid class')
            same(row['kept'][v], row['cls'][v] == row['h_orig'], f'{site}:{v} class agreement')
            require(np.isfinite(row['lenr'][v]).all(), f'{site}:{v}: non-finite ratio')
            ok_cos = np.isnan(row['cos'][v]) if v == 'g' else np.isfinite(row['cos'][v])
            require(ok_cos.all(), f'{site}:{v}: invalid cosine values')
        require(np.all(row['lenr']['g'] == 0), f'{site}: map mean must have zero centred length')


def check_sprite(path, n, cols):
    require(n % cols == 0, f'{path}: expected no padding tiles')
    with Image.open(ROOT / path) as image:
        expected = (cols * TILE_SIZE, (n // cols) * TILE_SIZE)
        require(image.format == 'WEBP' and image.size == expected,
                f'{path}: expected WebP {expected}, got {image.format} {image.size}')
        image.load()


REPLAY = {'a': 'H|16|nn|agree', 'e': 'H|16|nn|agree_on', 'g': 'H|0|mean|agree'}
PCA_OFF, PCA_ON, PCA_COS = ('H|16|pca|agree', 'H|16|pca|agree_on', 'H|16|pca|cos_raw')
TUNED16, TUNED64 = 'H|16|krr|agree', 'H|64|krr|agree'
OOD_SETS = ('H', 'c100', 'svhn', 'noise20')
DECODE_FIELDS = (*REPLAY.values(), PCA_OFF, PCA_ON, PCA_COS, TUNED16, TUNED64,
                 *(f'{name}|16|krr|cos_raw' for name in OOD_SETS))


def fmt(value, digits, *, pct=False):
    # Match gen_x4: one rounding operation from the unrounded float64 value.
    v = Decimal(float(value) * 100 if pct else float(value))
    rounded = v.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return format(rounded if rounded else abs(rounded), ',f') + ('%' if pct else '')


def add_fact(out, key, value, source, digits=None, *, pct=False, tier='P'):
    out.fact(key, value, tier=tier, source=source)
    if digits is not None or pct:
        out.facts[key]['text'] = fmt(value, 0 if digits is None else digits, pct=pct)


def add_range(out, key, values, source, digits=None, **options):
    add_fact(out, key + '.min', min(values), source + '; minimum', digits, **options)
    add_fact(out, key + '.max', max(values), source + '; maximum', digits, **options)


def population(run):
    # All statistics here use full run arrays [site, image]. Never pass sample
    # positions into the population computations.
    kept = {v: np.array([run[s]['kept'][v].mean() for s in SITES]) for v in VARIANTS}
    cos = {v: np.array([run[s]['cos'][v].mean() for s in SITES]) for v in VARIANTS if v != 'g'}
    ratio = {v: np.array([run[s]['lenr'][v].mean() for s in SITES]) for v in VARIANTS}
    n_agree = np.stack([(r['map_orig'][r['nn']] == r['h_orig'][:, None]).sum(axis=1) for r in run.values()])
    return kept, cos, ratio, n_agree


def length_facts(out, run, kept, cos, ratio, n_agree):
    early = f'{LENGTH}/{{stem,b1,b2,b3,b4}}.npz'
    b4 = f'{LENGTH}/b4.npz'
    r = run['b4']
    for v in 'fa':
        add_range(out, f'kept.{v}.early', kept[v][EARLY], f'{early}:{v}|agree; mean over H', pct=True)
    for v in 'abcfh':
        add_fact(out, f'kept.{v}.l5', kept[v][L5], f'{b4}:{v}|agree; mean over H', pct=True)
    for v in 'af':
        add_fact(out, f'kept.{v}.l10', kept[v][9], f'{LENGTH}/b9.npz:{v}|agree; mean over H', pct=True)

    gap = (kept['f'] - kept['a'])[EARLY]
    require(np.all(gap > 0), f'nonpositive early nearest-minus-plain gap: {gap}')
    rec = {v: (kept[v][EARLY] - kept['a'][EARLY]) / gap for v in 'bcd'}
    recovery = {v: float(arr.mean()) for v, arr in rec.items()}
    stem_max = max(arr[0] for arr in rec.values())
    require(max(recovery.values()) >= .5 and recovery['c'] >= .5, f'decision check failed: {recovery}')
    require(stem_max < .5, f'layer-1 recovery bound failed: {stem_max}')
    require(np.all(cos['f'][EARLY] < cos['a'][EARLY]), 'nearest must point less like the original at each early layer')
    for v, value in recovery.items():
        add_fact(out, f'recover.{v}', value, f'{early}:mean over layers of ({v}|agree mean − a|agree mean) / '
                 '(f|agree mean − a|agree mean)', pct=True)
    add_range(out, 'recover', recovery.values(), f'{early}:equal-layer recoveries for b, c, d', pct=True)
    for i in (0, L5):
        add_fact(out, f'recover.b.l{i + 1}', float(rec['b'][i]), f'{LENGTH}/{SITES[i]}.npz:(b|agree mean − a|agree mean) / '
                 '(f|agree mean − a|agree mean) at this layer', pct=True)
    require(kept['a'][9] > kept['f'][9], 'plain average must beat the nearest image at layer 10')

    for i in (0, L5):
        add_fact(out, f'gap.fc.l{i + 1}', 100 * (kept['f'][i] - kept['c'][i]),
                 f'{LENGTH}/{SITES[i]}.npz:f|agree and c|agree; difference of means in percentage points', 0)
    for v in 'af':
        add_fact(out, f'cos.{v}.l5', cos[v][L5], f'{b4}:{v}|cos; mean over H', 2)
    add_fact(out, 'cd.diff.l5', 100 * abs(kept['c'][L5] - kept['d'][L5]),
             f'{b4}:c|agree and d|agree; absolute difference of means in percentage points', 1)
    add_range(out, 'len.a.early', ratio['a'][EARLY], f'{early}:a|ratio; mean over H', 2)
    a, c = (r['kept'][v] for v in 'ac')
    add_fact(out, 'c.gain.l5', int((c & ~a).sum()), f'{b4}:count(c|agree and not a|agree)')
    add_fact(out, 'c.loss.l5', int((~c & a).sum()), f'{b4}:count(a|agree and not c|agree)')
    for v in 'hb':
        err = np.log(r['lengths'][v] / r['h_norm'])
        add_fact(out, f'{v}.rmse.l5', np.sqrt(np.mean(err ** 2)),
                 f'{b4}:sqrt(mean(log(len_{v} / h_norm)^2)) over H', 3)
    add_range(out, 'agree.share15.early', n_agree[EARLY].mean(axis=1) / NN,
              f'{early}:mean fraction of neighbours (nbr_pos) with map_orig equal to h_orig', pct=True)
    n5 = int(n_agree[L5, START_POS])
    require(n5 == np.median(n_agree[L5]) == 13, f'layer-5 start count/median drift: {n5}/{np.median(n_agree[L5])}')
    add_fact(out, 'default.n5', n5, f'{b4}:map_orig[nbr_pos[669]] == h_orig[669]; count')
    orig = run['stem']
    add_fact(out, 'net.acc.held', (orig['h_orig'] == orig['h_label']).mean(),
             f'{LENGTH}/stem.npz:h_orig == h_label; mean over H', pct=True)
    return recovery, stem_max


def setup_and_identity_facts(out, split, overlay, run, n_agree):
    stem = run['stem']
    pos = np.asarray(overlay['sample']['pos'])
    require(pos.shape == (SAMPLE_N,) and pos.dtype.kind in 'iu' and np.all((0 <= pos) & (pos < HELD_N))
            and len(np.unique(pos)) == SAMPLE_N and overlay['sample']['of'] == HELD_N
            and overlay['n'] == SAMPLE_N and overlay['sprite_cols'] == SAMPLE_COLS, 'invalid H overlay sample or geometry')
    sample = {key: stem[field][pos] for key, field in [('test_id', 'h_ids'), ('label', 'h_label'), ('pred', 'h_orig')]}
    same(sample['test_id'], overlay['images']['ids'], 'H overlay sample/test ID order')
    start = (pos[START], sample['test_id'][START], sample['label'][START], sample['pred'][START])
    require(start == (START_POS, START_ID, 6, 6), f'start drift (H position, test ID, label, class): {start}')
    picks = []
    for c, name in enumerate(CLASSES):
        correct = np.flatnonzero((sample['label'] == c) & (sample['pred'] == c))
        require(correct.size > 0, f'no correctly classified sample for {name}')
        picks.append(int(correct[0]))
    same(sample['test_id'][picks], PICK_IDS, 'first correct sample test ID of each class')
    require(START not in picks, 'starting example coincides with a class pick')

    split_path = FETCH / 'splits.npz'
    for name, key in [('probe.n', 'P2'), ('held.n', 'H'), ('p8.n', 'P8')]:
        add_fact(out, name, len(split[key]), f'{split_path}:{key} length', tier='R')
    add_fact(out, 'sample.n', len(pos), f'{OP}/ov/H.json:sample.pos length', tier='R')
    add_fact(out, 'default.test_id', int(sample['test_id'][START]), f'{OP}/ov/H.json:images.ids[102]', tier='R')
    out.facts['default.test_id']['text'] = str(START_ID)  # Identifier, not a grouped count.
    constants = [
        ('emb.k', K, 'inv-back map coordinate count'), ('emb.k64', K64, 'earlier tuned decoder coordinate count'),
        ('nbrs.k', NN, 'length run neighbour count'), ('proj.k', K + 1, 'invert/stage_decode.py:w_pca(..., K + 1)'),
        ('kern.pr.p2', 300, f'{P2}: participation-ratio tag'), ('kern.pr.p8', 400, f'{P8}: participation-ratio tag'),
        ('sketch.n', 15, 'slide 1 sketch: number of unit arrows'),
        ('sketch.deg', 102, 'slide 1 sketch: angular half-span in degrees'),
    ]
    for key, value, source in constants:
        add_fact(out, key, value, source, tier='R')
    angles_deg = np.linspace(-102, 102, 15)
    radians = np.deg2rad(angles_deg)
    # Math axes: x to the right, y up; measure the angle from vertical.
    vectors = np.stack((np.sin(radians), np.cos(radians)), axis=1)
    mean = vectors.mean(axis=0)
    length = float(np.hypot(*mean))
    add_fact(out, 'sketch.len', length, 'slide 1 sketch: norm of mean unit vector at linspace(-102°, 102°, 15)', 2)
    setup = dict(start=START, test_id=START_ID, label=CLASSES[sample['label'][START]], pred=CLASSES[sample['pred'][START]],
                 site=SITES[L5], layer=L5, nn=run['b4']['nn'][START_POS], n_agree=int(n_agree[L5, START_POS]),
                 sketch=dict(n=15, deg=102, angles_deg=angles_deg, unit=vectors, mean=mean, length=length,
                             display=fmt(length, 2)))
    return setup, pos, sample, picks


def earlier_facts(out, decode, kept):
    result_path = INVERT / 'results.json'
    ddm_path = INVERT / 'ddm_results.json'
    dw_path = INVERT / 'dw_results.json'
    results = read_json(result_path)
    ddm = read_json(ddm_path)
    p8 = read_json(P8_SUMMARY)

    def means(key):
        return np.array([decode[s][key].mean(dtype=np.float64) for s in SITES])

    def p8_at(s, key):
        return p8[f'{s}__{s}'][key][0]

    def ddm_agree(embedding, method):
        return np.array([ddm['finals'][f'{embedding}|16'][s][method]['agree'][0] for s in SITES])

    for k, field in [('off', PCA_OFF), ('on', PCA_ON)]:
        add_fact(out, f'proj.l5.{k}', means(field)[L5], f'{decode_path("b4")}:{field}; mean over H', pct=True)
    add_fact(out, 'agree.tuned16.early.max', max(means(TUNED16)[EARLY]),
             f'{DECODE}/<s>__<s>.npz:{TUNED16}; maximum layer mean over stem–b4', pct=True)
    tuned64 = means(TUNED64)
    for key, sites, scope in [('early', EARLY, 'stem–b4'), ('late', slice(5, None), 'b5–pool')]:
        add_range(out, f'agree.tuned64.{key}', tuned64[sites],
                  f'{DECODE}/<s>__<s>.npz:{TUNED64}; layer means over {scope}', pct=True)

    joint_near = ddm_agree('joint', 'nn1')
    for key, emb, method in [('site.near', 'site', 'nn1'), ('site.blend', 'site', 'nn15'), ('p8.near', 'joint', 'nn1')]:
        add_range(out, f'{key}.early', ddm_agree(emb, method)[EARLY],
                  f'{ddm_path}:finals[{emb}|16].<s>.{method}.agree[0]; stem–b4', pct=True, tier='S')
    p8_curves = {'a': [p8_at(s, REPLAY['a']) for s in SITES], 'e': [p8_at(s, REPLAY['e']) for s in SITES],
                 'f': joint_near}
    max_diff = 100 * max(np.max(np.abs(p8_curves[v] - kept[v])) for v in 'aef')
    require(max_diff < 5, f'P8 vs P2 gap bound failed: {max_diff} points')
    p8_source = (f'{P8_SUMMARY}:H|16|nn|agree(_on), {ddm_path}:finals[joint|16].<s>.nn1.agree[0] vs '
                 f'{LENGTH}/<s>.npz:layer means for a/e/f, stem–pool; max absolute difference in points')
    add_fact(out, 'p8.vs.p2.max', max_diff, p8_source, 1)
    add_fact(out, 'p8.vs.p2.bound', 5, p8_source + '; asserted strict upper bound')

    rt = results['rt'][P2]
    rt_source = f'{result_path}:rt[{P2}]'

    def rt_at(s, key):
        val = rt[f'{s}__K16'][key]
        return val[0] if isinstance(val, list) else val

    def rt_fact(name, site, key, digits=None, pct=False):
        add_fact(out, name, rt_at(site, key), f'{rt_source}[{site}__K16][{key}]; H prefix of 256',
                 digits, pct=pct, tier='S')

    for k, field, precision, pct in [('share', 'E1|share_ll', 0, True), ('corr', 'E1|corr', 2, False)]:
        add_range(out, f'own.{k}', [rt_at(s, field) for s in SITES[:10]],
                  f'{rt_source}[<s>__K16][{field}]; stem–b9, H prefix of 256', precision, pct=pct, tier='S')
    for layer, site in [(5, 'b4'), (10, 'b9')]:
        rt_fact(f'rt.own.l{layer}', site, 'E2|krr|srel', 2)
        rt_fact(f'rt.joint.l{layer}', site, 'E2|krr|relerr_D', 2)
    p8_rt = read_json(P8_B4)['combos']['joint|16']['finals']['nn15']
    for k, field in [('own', 'rt_src'), ('joint', 'rt_joint')]:
        add_fact(out, f'rt8.{k}.l5', p8_rt[field][0], f'{P8_B4}:combos[joint|16].finals.nn15.{field}[0]', 2, tier='S')
    for layer in (2, 5, 7, 10):
        rt_fact(f'edit.l{layer}', SITES[layer - 1], 'E4|resid|p_b', pct=True)
    rt_fact('edit.swap', 'b4', 'E4|swap|p_b', pct=True)
    rt_fact('edit.match.l5', 'b4', 'E4|resid+match|p_b', pct=True)
    rt_fact('edit.miss.l5.before', 'b4', 'E4|resid|miss_S', 2)
    add_fact(out, 'edit.rand.max', max(rt_at(s, 'E4|rand~resid|p_b') for s in SITES),
             f'{rt_source}[<s>__K16][E4|rand~resid|p_b]; maximum over stem–pool', pct=True, tier='S')
    miss = rt_at('b4', 'E4|resid+match|miss_S')
    require(miss < .001, f'layer-5 steering miss bound failed: {miss}')
    add_fact(out, 'edit.miss.bound', .001, f'{rt_source}[b4__K16][E4|resid+match|miss_S]; asserted strict upper bound', 3)

    h_cos, c100, svhn, noise = (means(f'{name}|16|krr|cos_raw') for name in OOD_SETS)
    ood_source = f'{DECODE}/<s>__<s>.npz:<set>|16|krr|cos_raw; difference of means'
    for key, value, detail in [('c100.l1_7', max(abs(c100[:7] - h_cos[:7])), 'maximum absolute c100 − H over stem–b6'),
                               ('c100.l10', h_cos[9] - c100[9], 'H − c100 at b9'),
                               ('svhn.max', max(svhn[:8] - h_cos[:8]), 'maximum svhn − H over stem–b7'),
                               ('noise.l1', h_cos[0] - noise[0], 'H − noise20 at stem')]:
        add_fact(out, f'ood.{key}', value, f'{ood_source}; {detail}', 2)

    alt_source = f'{P8_SUMMARY}[<s>__<s>]:H|64|<method>|cos_raw[0]; stem–logits'
    for method in ('gh', 'lp', 'mlp'):
        gaps = [p8_at(s, 'H|64|krr|cos_raw') - p8_at(s, f'H|64|{method}|cos_raw') for s in ALL_SITES]
        if method == 'mlp':
            add_fact(out, 'alt.mlp.ahead', -min(gaps), f'{alt_source}; maximum mlp − krr', 3, tier='S')
            add_fact(out, 'alt.mlp.behind', max(gaps), f'{alt_source}; maximum krr − mlp', 3, tier='S')
        else:
            add_range(out, f'alt.{method}', gaps, f'{alt_source}; krr − {method}', 3, tier='S')
    dw = read_json(dw_path)['per_site']
    for k, method in [('dw', 'wbest|None'), ('lh', 'ridge')]:
        diffs = [dw[s]['q1'][c]['finals'][method]['d_vs_lead']['cos'][0]
                 for s in ALL_SITES for c in ('joint|64', 'source|64')]
        add_range(out, f'alt.{k}', diffs,
                  f'{dw_path}:per_site.<s>.q1[{{joint|64,source|64}}].finals[{method}].d_vs_lead.cos[0]; stem–logits',
                  3, tier='S')
    cut = ddm['func']['joint|64']['b4']['4']['cut']
    cut_source = f'{ddm_path}:func[joint|64].b4[4].cut'
    for k, m in [('lo', 256), ('hi', 4096)]:
        j = cut['cuts'].index(m)
        add_fact(out, f'ddm.m.{k}', cut['cuts'][j], f'{cut_source}.cuts[{j}]', tier='S')
        for name, field, digits, pct in [('cos', 'cos', 2, False), ('agree', 'agree', 0, True), ('size', 'norm_med', 2, False)]:
            add_fact(out, f'ddm.{name}.{k}', cut[field][j], f'{cut_source}.{field}[{j}] (cut {m})',
                     digits, pct=pct, tier='S')

    def top2(tag):
        return np.asarray(results['modeloc'][tag]['top2'], dtype=np.float64)[:K64]

    shannon = top2('P8__ea400__L12')
    require(len(shannon) == K64, 'Shannon summary has too few joint modes')
    for tag in (P2, P8):
        q = top2(tag)
        require(len(q) == K64 and np.all(q <= .1), f'{tag}: unexpected top-two localisation count')
    for k, threshold in [('two', .1), ('half', .5)]:
        add_fact(out, f'kern.shannon.{k}', int((shannon > threshold).sum()),
                 f'{result_path}:modeloc[P8__ea400__L12].top2[:64] > {threshold}; count', tier='S')
    add_fact(out, 'kern.modes.n', len(shannon), f'{result_path}:modeloc[P8__ea400__L12].top2[:64] length', tier='R')


def agree_payload(run, kept):
    labels = {
        'f': ('the nearest map image, as it is', 'nearest map image'),
        'c': ('the average of the 15 nearest, at this image\'s own length (borrowed from the test image)', 'own length'),
        'd': ('the same average, at its neighbours\' average length (available from the stored map-image activations)', "neighbours' length"),
        'a': ('the same average, as it comes', 'plain average'),
        'g': ("the map images' mean alone (a baseline)", 'map mean alone'),
    }
    series = [dict(id=v, label=labels[v][0], short=labels[v][1], y=(100 * kept[v]).tolist(),
                   display=[fmt(p, 0, pct=True) for p in kept[v]]) for v in CHART_ORDER]
    for line in series:
        v = line['id']
        expected = [100 * (np.count_nonzero(run[s]['kept'][v]) / HELD_N) for s in SITES]
        same(line['y'], expected, f'chart {v}: full means vs count/2,000')
    marks = ['solid line', 'dashed', 'dash-dot', 'thick line', 'thin line']
    legend = {v: f'{mark}: {labels[v][0]}' for v, mark in zip(CHART_ORDER, marks)}
    return dict(x=LAYERS, xlabel='layer that was rebuilt', ylabel='same answer as before (%)', yrange=[0, 100],
                yticks=[0, 25, 50, 75, 100], ends=[], series=series, labelAt=L5,
                labelGroups=[[1, 2]], xKeep=[0, 4, 5, 9, 10], legend=legend)


def ways_payload(decode, kept, cos, ratio):
    sites = ['stem', 'b4', 'b6', 'b9']
    rows = [
        ('a', 'as it comes', 'average'),
        ('b', 'at one fixed typical length', 'average'),
        ('d', "at its neighbours' average length", 'average'),
        ('h', 'at a length predicted from the place', 'average'),
        ('c', "at this image's own length (borrowed)", 'average'),
        ('e', "neighbours made equal length first, then this image's length", None),
        ('pca', 'as it comes', 'projection'),
        ('pca_on', 'at its own length (borrowed)', 'projection'),
        ('f', 'the nearest map image', None),
        ('g', "the map images' mean alone", None),
    ]
    ordered = []
    for v, label, group in rows:
        cells = []
        for site in sites:
            i = SITES.index(site)
            if group == 'projection':
                z = decode[site]
                p = z[PCA_OFF if v == 'pca' else PCA_ON].mean(dtype=np.float64)
                direction = z[PCA_COS].mean(dtype=np.float64)
                length = direction if v == 'pca' else 1.0
            else:
                p, direction, length = kept[v][i], (None if v == 'g' else cos[v][i]), ratio[v][i]
            agree = 100 * p
            cells.append(dict(agree=agree, cos=direction, ratio=length,
                              display=dict(agree=fmt(agree, 0), cos='—' if direction is None else fmt(direction, 2),
                                           ratio=fmt(length, 2))))
        ordered.append(dict(id=v, label=label, group=group, cells=cells))
    return dict(sites=sites, rows=ordered)


def b64(array, dtype):
    return b64encode(np.asarray(array, dtype=dtype).tobytes(order='C')).decode('ascii')


def explore_payload(run, n_agree, pos, sample, picks):
    def gather(name, v=None):
        values = [run[s][name] if v is None else run[s][name][v] for s in SITES]
        return np.stack([a[pos] for a in values], axis=1)

    nn = gather('nn')
    cls = {v: gather('cls', v) for v in 'adc'}
    kept = {v: [''.join('1' if x else '0' for x in row) for row in gather('kept', v)] for v in STRIP_ORDER}
    for v, strips in kept.items():
        for i, s in enumerate(SITES):
            emitted = np.array([strip[i] == '1' for strip in strips])
            same(emitted, run[s]['kept'][v][pos], f'explorer {s}:{v} sample strip')
    cos_a, len_a = ([[fmt(x, 2) for x in row] for row in gather(name, 'a')] for name in ('cos', 'lenr'))
    counts = n_agree[:, pos].T
    probe_pred = run['stem']['map_orig']
    fixture = dict(nn=nn[START, L5].tolist(), original=int(sample['pred'][START]),
                   f=int(probe_pred[nn[START, L5, 0]]), **{v: int(cls[v][START, L5]) for v in 'adc'},
                   cos_a=cos_a[START][L5], len_a=len_a[START][L5], n_agree=int(counts[START, L5]))
    expected = dict(nn=FIXTURE_NN, original=6, f=6, a=4, d=6, c=6, cos_a='0.55', len_a='0.55', n_agree=13)
    require(fixture == expected, f'frozen starting layer-5 fixture drift: {fixture}')
    payload = dict(layers=LAYERS, classes=CLASSES, sample=sample, probe_pred=b64(probe_pred, 'u1'), nn=b64(nn, '<u2'),
                   kept=kept, cls={v: b64(a, 'u1') for v, a in cls.items()}, cos_a=cos_a, len_a=len_a,
                   n_agree=counts, picks=picks, start=START,
                   sprites=dict(probe='d/sprite.webp', probe_cols=PROBE_COLS, sample='assets/sprites/inv_H.webp',
                                sample_cols=SAMPLE_COLS, size=TILE_SIZE))
    return payload, fixture


def aliases():
    routes = {'inv-decode': 'x-inv-back', 'inv-kernel': 'inv-back-n1', 'inv-sources': 'inv-back-n5',
              'inv-ood': 'inv-back-n9', 'inv-edits': 'inv-back-check', 'inv-wavelets': 'inv-back-appendix'}
    return {prefix + old: new for old, new in routes.items() for prefix in ('', 'x-')}


def build_card(out):
    def token(k):
        require(k in out.facts, f'card references unknown fact {k}')
        return '{{fact:x.' + ID + '.' + k + '}}'

    def span(k):
        return f'{token(k + ".min")}–{token(k + ".max")}'

    nearest, plain, recovery = (span(k) for k in ('kept.f.early', 'kept.a.early', 'recover'))
    n = token('nbrs.k')
    card = dict(title='Can the map be run backwards?',
                answer="Partly: the network often gives the same answer, but its activations are not recovered. At layer 5 "
                       f"the nearest map image keeps the answer for {token('kept.f.l5')} of test images, the plain average "
                       f"of the {n} nearest for {token('kept.a.l5')}, and the same average at one fixed typical length for "
                       f"{token('kept.b.l5')}.",
                numbers=[f'Nearest map image, layers 1–5: {nearest} keep the answer', f'Plain average of {n}, layers 1–5: {plain}',
                         f'Gap closed by length alone, averaged over layers 1–5: {recovery}'])
    thumb = SITE / 'assets/fig/x_inv-back_thumb.webp'
    if thumb.is_file():
        card['thumb'] = thumb.relative_to(SITE).as_posix()
    return card


def main():
    check_inputs()
    same(read_json(LENGTH / 'summary.json')['sites'], SITES, 'length summary site order')
    run = {s: load_length(s) for s in SITES}
    split = read_npz(FETCH / 'splits.npz', 'H', 'P2', 'P8', 'labels')
    pred = read_npz(FETCH / 'acts/c10/meta.npz', 'logits')['logits'].argmax(axis=1)
    decode = {s: read_npz(decode_path(s), *DECODE_FIELDS) for s in SITES}
    check_identity_and_replay(run, split, pred, decode)
    check_sprite(PROBE_SPRITE, PROBE_N, PROBE_COLS)
    check_sprite(SAMPLE_SPRITE, SAMPLE_N, SAMPLE_COLS)

    kept, cos, ratio, n_agree = population(run)
    out = Out(ID)
    recovery, stem_max = length_facts(out, run, kept, cos, ratio, n_agree)
    earlier_facts(out, decode, kept)
    out.chart('agree', agree_payload(run, kept))
    out.chart('ways', ways_payload(decode, kept, cos, ratio))
    setup, pos, sample, picks = setup_and_identity_facts(out, split, read_json(OP / 'ov/H.json'), run, n_agree)
    explore, fixture = explore_payload(run, n_agree, pos, sample, picks)
    out.chart('explore', explore)
    out.chart('setup', setup)
    out.chart('aliases', aliases())
    out.chart('card', build_card(out))

    # Reuse the byte-pinned atlas rather than re-encode its lossy WebP tiles.
    sprite = SITE / explore['sprites']['sample']
    sprite.parent.mkdir(parents=True, exist_ok=True)
    sprite_bytes = (ROOT / SAMPLE_SPRITE).read_bytes()
    if not sprite.exists() or sprite.read_bytes() != sprite_bytes:
        sprite.write_bytes(sprite_bytes)
    out.write()
    decision = ', '.join(f'{v}={r:.8f}' for v, r in recovery.items())
    print(f'Decision PASS: {decision}; layer-1 max={stem_max:.8f}')
    print(f'Fixture PASS (sample {START}, test {START_ID}, H position {START_POS}, layer 5): {fixture}')
    print(f'{sum(map(len, PINS.values()))} input pins; {len(SITES) * HELD_N:,} ordered neighbour lists; '
          f'{len(out.facts)} facts; {len(out.charts)} payload keys')


if __name__ == '__main__':
    main()
