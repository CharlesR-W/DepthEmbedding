"""Independent inversion numbers audit (spec_inv.md §§2, 5, 6, 8).

Only saved experiment outputs are replayed, not the activation patches or the
fitting code. The shipped JSON is a comparison target, never an input to a fact.
"""
import base64
import hashlib
import html
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from audit_story import rounded

ENTRY = 'inv-back'
ASSET = f'site/assets/x/{ENTRY}.json'
SPRITE = 'assets/sprites/inv_H.webp'
PROBE_SPRITE = 'd/sprite.webp'
LENGTH = Path(__file__).resolve().parents[2] / 'invert/runs/length'   # the controlled length run, staged in this checkout (git-ignored)
IV = 'crw-depth-invert-results'
P2, P8 = 'P2__pr300__L12', 'P8__pr400__L12'
SITES = ('stem', *(f'b{i}' for i in range(1, 10)), 'pool')
ALL = (*SITES, 'logits')
LABELS = [*(str(i) for i in range(1, 11)), 'pooled']
CLASSES = 'airplane car bird cat deer dog frog horse ship truck'.split()
VARIANTS = 'abcdefgh'
OP = 'data/sitex/ops/r20s0-p2-pr300/op.json'
OV = 'data/sitex/ops/r20s0-p2-pr300/ov/H.json'
DDM = 'data/invert/ddm_results.json'
RT = 'data/invert/results.json'
P8_DECODE = f'data/invert/decode/{P8}/summary.json'
DDM_B4 = f'data/invert/ddm/{P8}/b4.json'
DW = f'data/invert/dw/{P8}'
ALIASES = {alias: to for old, to in {
    'inv-decode': 'x-inv-back', 'inv-kernel': 'inv-back-n1', 'inv-sources': 'inv-back-n5',
    'inv-ood': 'inv-back-n9', 'inv-edits': 'inv-back-check', 'inv-wavelets': 'inv-back-appendix',
}.items() for alias in (old, f'x-{old}')}
REQUIRED = frozenset(('kept.f.early.min', 'kept.f.early.max', 'nbrs.k', 'kept.a.early.min',
                      'kept.a.early.max', 'recover.min', 'recover.max', 'kept.f.l5', 'kept.a.l5',
                      'kept.b.l5', 'cos.a.l5'))
# Facts are declared here at their precision, not at the producer's precision.
PERCENTS = frozenset({
    *(f'kept.{v}.early.{b}' for v in 'af' for b in ('min', 'max')),
    *(f'kept.{v}.l5' for v in 'abcfh'), *(f'recover.{v}' for v in ('b', 'c', 'd', 'min', 'max')),
    'kept.a.l10', 'kept.f.l10', 'recover.b.l1', 'recover.b.l5',
    *(f'{k}.{b}' for k in ('agree.share15.early', 'agree.tuned64.early', 'agree.tuned64.late',
                         'site.near.early', 'site.blend.early', 'p8.near.early', 'own.share') for b in ('min', 'max')),
    'net.acc.held', 'proj.l5.off', 'proj.l5.on', 'agree.tuned16.early.max',
    *(f'edit.{k}' for k in ('l2', 'l5', 'l7', 'l10', 'swap', 'match.l5', 'rand.max')),
    'ddm.agree.lo', 'ddm.agree.hi',
})
GROUPED = frozenset(('probe.n', 'held.n', 'p8.n', 'sample.n', 'c.gain.l5', 'c.loss.l5', 'ddm.m.lo', 'ddm.m.hi'))

# Frozen directly from the raw audit inputs. The staged NPZs are pinned via READY.json.
LENGTH_SHA256 = {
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
}
ARCHIVE_SHA256 = {
    'data/sitex/ops/r20s0-p2-pr300/op.json': 'c6b954ae96a0b7e762184654bcdb909c59f8560325886601f460ea37b2372f75',
    'data/sitex/ops/r20s0-p2-pr300/ov/H.json': '199fcf12443bc4efbf03b4d0cdb8120d403b1833cc2584a3b5606e736d4ec3fb',
    'data/invert/ddm_results.json': 'a60b91726216311b9fa77e77af87fe98006adf713ec2ed573996980372aceb32',
    'data/invert/results.json': 'b869ae33fec1e2fac62f1e32d0d97d19bef3e8e35a20d1706d97860eb2120b6c',
    'data/invert/decode/P8__pr400__L12/summary.json': '88f224e9e64aeb9848603c3e80f2f351f4a78e940e85938a6746a82c8b9cf55f',
    'data/invert/ddm/P8__pr400__L12/b4.json': '149986e3047e9836fc0b480c40d6cde7378372e0062fc4c28ab8c069f6bc48a7',
    'data/invert/ddm/P8__pr400__L12/stem.npz': 'a9cce33d12311421a097d56a4aace4b021e743b454d4df7d8978749006685c7b',
    'data/invert/ddm/P8__pr400__L12/b1.npz': 'bdc229ad665559e5f352e6a0a673ee06f590cd17e87e4e6797edf3c13da27284',
    'data/invert/ddm/P8__pr400__L12/b2.npz': 'd6f336beec4ca6e862fccae1c4e3b3f9e991419e82788f2c07ce6c633c5f8d31',
    'data/invert/ddm/P8__pr400__L12/b3.npz': '5526975de21f7e6dac1ef2737ce9118729d01ffd36ff47d126ae9f11e2e8f72a',
    'data/invert/ddm/P8__pr400__L12/b4.npz': 'bfb0bd7df2785dcda6e5b61ab74b154f9903639593d7e71ed98b879704f63fe4',
    'data/invert/ddm/P8__pr400__L12/b5.npz': '08e7fabb0ab33340ab1c443f2bb2ad8ab8d722db91e6da2fd65bdef46755acab',
    'data/invert/ddm/P8__pr400__L12/b6.npz': 'd313448f70f66630400d401d88988971ff6f832c273662636d4ce86430827fa1',
    'data/invert/ddm/P8__pr400__L12/b7.npz': 'f16fefdc3ab5a954cdf0fa08588bce8d7c52794e9f8373b554020fa8b4509b5d',
    'data/invert/ddm/P8__pr400__L12/b8.npz': 'be5b4222f3fa96d56aec579e21e8b4ce01227295e87b51378e38d28a2230a33e',
    'data/invert/ddm/P8__pr400__L12/b9.npz': '77a3d87eb7e81744195a40d5dc2f2c3f4b0feb276cb8bf8c3e34d7d90853cd94',
    'data/invert/ddm/P8__pr400__L12/pool.npz': 'c5605ab373a06ca7b250fb8a67b22a43af585c51940bfccbd9d1aecd27fa6001',
    'data/invert/rt/P2__pr300__L12/stem__K16.json': '5546c41787083b4b10dff09a268428d9eb60320e22643474c9ab9f7adfe2d6bb',
    'data/invert/rt/P2__pr300__L12/b1__K16.json': 'a597080f2dda72631d0ed490bf20fc3f26ca19490f18247caa638f38eda1903e',
    'data/invert/rt/P2__pr300__L12/b2__K16.json': '171b9dfd3749dd0f023fafda4ee7b815465a214148857c98596d6d045466b9dc',
    'data/invert/rt/P2__pr300__L12/b3__K16.json': '760629cb3f5e561613039a76bbfff5a330aced2b4a404cb83a9a0f7fcd2bc464',
    'data/invert/rt/P2__pr300__L12/b4__K16.json': '1b32d6334ba438a5f11fd9ba55f1ed7d98a2a026360a2a8df6bca3d3e1fefc93',
    'data/invert/rt/P2__pr300__L12/b5__K16.json': '68120a3c9df550fb9c6114b69a2be48fc6b6f797e98cc196daab996951a91f41',
    'data/invert/rt/P2__pr300__L12/b6__K16.json': '15916f45df96eec638c913eb7afa5e7bd23ed01483a8bfc300af453faf6f0430',
    'data/invert/rt/P2__pr300__L12/b7__K16.json': '81c8efaf67c5b08b854b3e578be807998eb95365c86979892e603229b19c80bf',
    'data/invert/rt/P2__pr300__L12/b8__K16.json': '561ebf3a3e54b56180e765887406a83206248b18b59fc12c045229a483033a72',
    'data/invert/rt/P2__pr300__L12/b9__K16.json': '5e0e01e3170dd7fa750b36726875194908c136a33790ea7811526251cf6d768a',
    'data/invert/rt/P2__pr300__L12/pool__K16.json': '8ba21b71f0b80910787ed26b60e9854e006159792559098a38ada6bebd41e5ee',
    'data/invert/dw/P8__pr400__L12/stem.npz': '1f54321e807e962ef139a7e81c25b30618bf6ae2bfd6b76e5532b22a4ca968a1',
    'data/invert/dw/P8__pr400__L12/b1.npz': '18a0bb5289485d813b2373accd9b4f80f0f99b399f1a6cb58ffdced172d4347a',
    'data/invert/dw/P8__pr400__L12/b2.npz': '9e0ccb8c89be3b4495e374641cd8a7b39a71ab075977dbe8893d07f33300dffb',
    'data/invert/dw/P8__pr400__L12/b3.npz': 'f4a7937be90aff45b4741fd8f18a2f603aa445687b939d04f794050721ea4d51',
    'data/invert/dw/P8__pr400__L12/b4.npz': 'edc53f5739e9914f738a2850085987922a8cacfb59345cf36cd7836e4dbb30a5',
    'data/invert/dw/P8__pr400__L12/b5.npz': 'c78bf291b4efa1f0f8d7c669c30ae423f03703157dbd794b92c642743644d41a',
    'data/invert/dw/P8__pr400__L12/b6.npz': '3bf5f149c9c584f4fe0f219bcefabbc8d1de8ca20db5f4c618c4553497152dac',
    'data/invert/dw/P8__pr400__L12/b7.npz': '9a0eee8ef30bff39bf1bb9fab40a122ae83228a346a27e2fe6cb7a6434ce32e9',
    'data/invert/dw/P8__pr400__L12/b8.npz': '81616e3434352cfe0c7e81e24984b02728de70708741f772bcd41206f8ec79c2',
    'data/invert/dw/P8__pr400__L12/b9.npz': '4b375e7dc22b8bc01494ce526df0b05afdb1754b513322d54cdab4894b8016c7',
    'data/invert/dw/P8__pr400__L12/pool.npz': '0d860701c9316eb8865a94d3c6feea844ed91983b7d02f0d066a660b05e5f97f',
    'data/invert/dw/P8__pr400__L12/logits.npz': 'e316fc316a43d38fab8284ef8d6ffec286f7b17b4ff01018f8c60b0e99815d47',
}
PROBE_SPRITE_SHA256 = '73e876278c4bd4f48a804e3f79688cc435f8cc30a3c5b8e2ce5785e8ce2dbcb7'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    def reject(value):
        raise ValueError(f'{path}: non-JSON literal {value}')
    return json.loads(path.read_text(encoding='utf-8'), parse_constant=reject)


def mean(a):
    return float(np.mean(a, dtype=np.float64))


def mismatch(expected, actual, name='', atol=1e-12):
    """Compare full structured payloads; return the first difference in each field."""
    if isinstance(expected, np.ndarray) or isinstance(actual, np.ndarray):
        return mismatch(expected.tolist() if isinstance(expected, np.ndarray) else expected,
                        actual.tolist() if isinstance(actual, np.ndarray) else actual, name, atol)
    if isinstance(expected, dict) and isinstance(actual, dict):
        if expected.keys() != actual.keys():
            return f'{name}: expected keys {sorted(expected)}, shipped {sorted(actual)}'
        for key, value in expected.items():
            if diff := mismatch(value, actual[key], f'{name}.{key}', atol):
                return diff
    elif isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return f'{name}: expected length {len(expected)}, shipped {len(actual)}'
        for i, (a, b) in enumerate(zip(expected, actual)):
            if diff := mismatch(a, b, f'{name}[{i}]', atol):
                return diff
    elif isinstance(expected, (float, np.floating)):
        if type(actual) not in (float, int) or not math.isclose(expected, actual, rel_tol=0, abs_tol=atol):
            return f'{name}: computed {expected!r}, shipped {actual!r}'
    elif type(expected) is not type(actual) or expected != actual:
        return f'{name}: computed {expected!r}, shipped {actual!r}'
    return None


def story(add, note, *, root, staged):
    doc = read_json(root / ASSET)
    def report(key, result, tier, *paths):
        add('@' + key, result, tier, *map(str, paths), literal=('all match', True))

    def field(key, expected, actual, tier, *paths):
        report(key, mismatch(expected, actual, key) or True, tier, *paths)

    def gate(key, ok, tier, *paths):
        report(key, True if ok else f'{key}: condition failed', tier, *paths)

    def fact(key, value, tier, *paths, places=0, raw_atol=None):
        add(key, value, tier, *map(str, paths), places=places, raw_atol=raw_atol)

    def extrema(key, values, tier, *paths, **fmt):
        fact(key + '.min', min(values), tier, *paths, **fmt)
        fact(key + '.max', max(values), tier, *paths, **fmt)

    # The length summary has bare NaN; hash its bytes but never parse it.
    for base, pins in [(LENGTH, LENGTH_SHA256), (root, ARCHIVE_SHA256)]:
        for rel, sha256 in pins.items():
            field(f'input.sha256.{rel}', sha256, digest(base / rel), 'R', base / rel)

    split = staged(f'{IV}/splits.npz')
    meta = staged(f'{IV}/acts/c10/meta.npz')
    joint = f'{IV}/joint/{P2}'
    modes = staged(f'{joint}/modes.npz')
    coords = staged(f'{joint}/coords_H.npz')
    length = {s: LENGTH / f'{s}.npz' for s in SITES}
    dec = {s: staged(f'{IV}/decode/{P2}/{s}__{s}.npz') for s in ALL}
    with np.load(root / split) as z:
        p2, p8, h, labels = (z[k] for k in ('P2', 'P8', 'H', 'labels'))
    with np.load(root / meta) as z:
        pred = z['logits'].argmax(axis=1)
        np.testing.assert_array_equal(labels, z['labels'])
    with np.load(root / modes) as z:
        gate('identity.sites', z['sites'].tolist() == list(ALL), 'R', modes)
        probe = z['vecs'][..., :16].astype(np.float64)
    with np.load(root / coords) as z:
        query = z['y'][..., :16].astype(np.float64)
    op, ov = (read_json(root / path) for path in (OP, OV))
    sample = np.asarray(ov['sample']['pos'])
    gate('identity.disjoint', not np.intersect1d(p2, h).size and not np.intersect1d(p8, h).size, 'R', split)
    gate('identity.sample.positions', sample.shape == (300,) and np.unique(sample).size == 300
         and (sample >= 0).all() and (sample < len(h)).all(), 'R', OV, split)
    field('identity.sample.ids', h[sample], ov['images']['ids'], 'R', OV, split)
    field('identity.probe.sha256', hashlib.sha256(p2.astype('<i8').tobytes()).hexdigest(),
          op['probe']['ids_sha256'], 'R', OP, split)
    for key, value, path in [('probe.n', len(p2), split), ('held.n', len(h), split), ('p8.n', len(p8), split),
                             ('sample.n', len(sample), OV), ('emb.k', 16, modes), ('emb.k64', 64, dec['b4']),
                             ('nbrs.k', 15, length['b4']), ('proj.k', 16 + 1, dec['b4']),
                             ('kern.pr.p2', int(P2.split('__')[1][2:]), modes),
                             ('kern.pr.p8', int(P8.split('__')[1][2:]), P8_DECODE)]:
        fact(key, value, 'R', path)

    run = {}
    replay = []
    for i, s in enumerate(SITES):
        path = length[s]
        with np.load(path) as z:
            run[s] = a = {k: z[k] for k in z.files if k != 'map_mean'}
        for key, expected in [('h_ids', h), ('map_ids', p2), ('h_label', labels[h]), ('map_label', labels[p2]),
                              ('h_orig', pred[h]), ('map_orig', pred[p2])]:
            field(f'identity.{s}.{key}', expected, a[key], 'R', path, split, meta)
        # Direct sums of squared differences in float64, stable by map position
        # on ties. Replay the whole H set, not merely the explorer's sample.
        d2 = cdist(query[i], probe[i], 'sqeuclidean')
        nn = np.argsort(d2, axis=1, kind='stable')[:, :15]
        replay.append(nn)
        field(f'replay.{s}.nn', nn, a['nbr_pos'], 'R', path, modes, coords)
        field(f'replay.{s}.nearest.class', pred[p2][nn[:, 0]], a['f|pred'], 'R', path, meta, modes, coords)
        for v in VARIANTS:
            field(f'replay.{s}.{v}.kept', a[f'{v}|pred'] == pred[h], a[f'{v}|agree'], 'R', path, meta)
        with np.load(root / dec[s]) as z:
            for v, key in [('a', 'H|16|nn|agree'), ('e', 'H|16|nn|agree_on'), ('g', 'H|0|mean|agree')]:
                field(f'replay.{s}.{v}.decode', z[key], a[f'{v}|agree'], 'P', path, dec[s])
        for v in 'bcdh':
            gate(f'replay.{s}.{v}.direction', np.max(abs(a[f'{v}|cos'] - a['a|cos'])) < 1e-7, 'P', path)
        site_path = path.with_suffix('.json')
        site = read_json(site_path)
        sel = site['h_sel']
        winner = min(sel['cv_mse'], key=sel['cv_mse'].get)
        gate(f'replay.{s}.predictor', sel['best'] == winner and
             (winner == 'knn:16' if s in ('b9', 'pool') else winner.startswith('ridge:')), 'S', site_path)
        gate(f'identity.{s}.parameters', site['tag'] == P2 and site['K'] == 16 and site['knn'] == 15,
             'S', site_path)

    nn = np.stack(replay, axis=1)
    votes = (pred[p2][nn] == pred[h, None, None]).sum(axis=-1)
    early, late = SITES[:5], SITES[5:]
    early_paths = [length[s] for s in early]
    kept = {v: np.array([mean(run[s][f'{v}|agree']) for s in SITES]) for v in VARIANTS}
    for v in 'af':
        extrema(f'kept.{v}.early', kept[v][:5], 'P', *early_paths)
    for v in 'abcfh':
        fact(f'kept.{v}.l5', kept[v][4], 'P', length['b4'])
    for v in 'af':
        fact(f'kept.{v}.l10', kept[v][9], 'P', length['b9'])
    gate('claim.layer10', kept['a'][9] > kept['f'][9], 'P', length['b9'])
    gap = (kept['f'] - kept['a'])[:5]
    recovery = {v: (kept[v][:5] - kept['a'][:5]) / gap for v in 'bcd'}
    for v, values in recovery.items():
        fact('recover.' + v, mean(values), 'P', *early_paths)
    extrema('recover', [mean(v) for v in recovery.values()], 'P', *early_paths)
    for k, i in [('l1', 0), ('l5', 4)]:
        fact(f'recover.b.{k}', recovery['b'][i], 'P', length[SITES[i]])
    gate('claim.recovery', (gap > 0).all() and max(map(mean, recovery.values())) >= .5 and
         mean(recovery['c']) >= .5 and max(v[0] for v in recovery.values()) < .5, 'P', *early_paths)
    gate('claim.jump', all(kept['a'][:5] < .5) and kept['a'][5] > .5, 'P', *early_paths, length['b5'])
    for k, i in [('l1', 0), ('l5', 4)]:
        fact(f'gap.fc.{k}', 100 * (kept['f'][i] - kept['c'][i]), 'P', length[SITES[i]])
    fact('cd.diff.l5', 100 * abs(kept['c'][4] - kept['d'][4]), 'P', length['b4'], places=1)
    b4 = run['b4']
    for v in 'af':
        fact(f'cos.{v}.l5', mean(b4[f'{v}|cos']), 'P', length['b4'], places=2)
    gate('claim.nearest.cos', all(mean(run[s]['f|cos']) < mean(run[s]['a|cos']) for s in early), 'P', *early_paths)
    extrema('len.a.early', [mean(run[s]['a|ratio']) for s in early], 'P', *early_paths, places=2)
    fact('c.gain.l5', int(np.count_nonzero(b4['c|agree'] & ~b4['a|agree'])), 'P', length['b4'])
    fact('c.loss.l5', int(np.count_nonzero(~b4['c|agree'] & b4['a|agree'])), 'P', length['b4'])
    for v in 'hb':
        fact(f'{v}.rmse.l5', math.sqrt(mean(np.log(b4[f'len_{v}'] / b4['h_norm']) ** 2)), 'P', length['b4'], places=3)
    extrema('agree.share15.early', (votes[:, :5] / 15).mean(axis=0), 'P', modes, coords, meta)
    fact('net.acc.held', mean(pred[h] == labels[h]), 'P', split, meta)

    # The spec fixes id 3310; median is a property, not a unique selection
    # rule (two correctly classified frog examples satisfy it in this sample).
    start = int(np.flatnonzero(h[sample] == 3310).item())
    start_pos = sample[start]
    default_votes = int(votes[start_pos, 4])
    fact('default.test_id', int(h[start_pos]), 'R', OV, split)
    fact('default.n5', default_votes, 'P', modes, coords, meta, OV)
    gate('claim.start', start == 102 and start_pos == 669 and pred[h[start_pos]] == labels[h[start_pos]] == 6
         and default_votes == np.median(votes[:, 4]), 'R', OV, split, meta, modes, coords)

    earlier(add, fact, extrema, gate, root, dec, kept, length)

    angles = np.linspace(-102, 102, 15)
    rad = np.deg2rad(angles)
    unit = np.stack((np.sin(rad), np.cos(rad)), axis=-1)
    avg = unit.mean(axis=0)
    sketch_length = float(np.linalg.norm(avg))
    fact('sketch.n', len(unit), 'R', 'spec_inv.md §3.2')
    fact('sketch.deg', int(angles[-1]), 'R', 'spec_inv.md §3.2')
    fact('sketch.len', sketch_length, 'R', 'spec_inv.md §3.2', places=2)
    setup = dict(start=start, test_id=int(h[start_pos]), label=CLASSES[labels[h[start_pos]]],
                 pred=CLASSES[pred[h[start_pos]]], site='b4', layer=4,
                 nn=nn[start_pos, 4], n_agree=default_votes,
                 sketch=dict(n=len(unit), deg=int(angles[-1]), angles_deg=angles, unit=unit, mean=avg,
                             length=sketch_length, display=rounded(sketch_length, 2)))
    field('setup', setup, doc['setup'], 'R', ASSET, OV, modes, coords, meta)
    field('aliases', ALIASES, doc['aliases'], 'S', ASSET)
    field('card', card(), {k: v for k, v in doc['card'].items() if k != 'thumb'}, 'S', ASSET)   # the thumbnail path is checked by the build
    field('fixture', [[1680, 1635, 1491, 1386, 1656, 1377, 1758, 1262, 1746, 156, 1396, 275, 1205, 1035, 1296],
                      6, 6, 6, 6, 4, '0.55', '0.55', 13],
          [nn[start_pos, 4].tolist(), int(pred[h[start_pos]]), int(pred[p2][nn[start_pos, 4, 0]]),
           *(int(b4[f'{v}|pred'][start_pos]) for v in 'dca'),
           *(rounded(b4[f'a|{key}'][start_pos], 2) for key in ('cos', 'ratio')), default_votes],
          'R', length['b4'], OV, modes, coords, meta)
    payloads(field, gate, root, doc, length, dec, kept, run, nn, votes, h, p2, labels, pred, sample, start)
    note('Stored predictions/cosines/lengths are not fresh patch inferences. The sketch length is R '
         '(analytic recomputation); the producer marks it P. See the inversion raw waivers for historical summaries.')


def earlier(add, fact, extrema, gate, root, dec, kept, length):
    def js(path):
        return read_json(root / path)

    def scalar(x):
        return x[0] if isinstance(x, list) else x

    def bound(key, value, limit, tier, *paths, places=0):
        fact(key, limit, tier, *paths, places=places)
        add('@' + key, True if value < limit else f'computed {value!r}, not below {limit!r}',
            tier, *map(str, paths), literal=(f'measurement < {limit:g}', True))

    def source_means(paths, fields):
        result = {key: [] for key in fields}
        for path in paths:
            with np.load(root / path) as z:
                for key in fields:
                    result[key].append(mean(z[key]))
        return {key: np.array(values) for key, values in result.items()}

    decode_paths = [dec[s] for s in SITES]
    d = source_means(decode_paths, ['H|16|pca|agree', 'H|16|pca|agree_on', 'H|16|krr|agree',
                                   'H|64|krr|agree', *(f'{v}|16|krr|cos_raw' for v in ('H', 'c100', 'svhn', 'noise20'))])
    for tag, suffix in [('off', ''), ('on', '_on')]:
        fact(f'proj.l5.{tag}', d[f'H|16|pca|agree{suffix}'][4], 'P', dec['b4'])
    fact('agree.tuned16.early.max', max(d['H|16|krr|agree'][:5]), 'P', *decode_paths[:5])
    gate('claim.tuned16.crosses.plain', min(d['H|16|krr|agree'] - kept['a']) < 0 <
         max(d['H|16|krr|agree'] - kept['a']), 'P', *decode_paths, *length.values())
    extrema('agree.tuned64.early', d['H|64|krr|agree'][:5], 'P', *decode_paths[:5])
    extrema('agree.tuned64.late', d['H|64|krr|agree'][5:], 'P', *decode_paths[5:])
    h, c, s, n = (d[f'{v}|16|krr|cos_raw'] for v in ('H', 'c100', 'svhn', 'noise20'))
    fact('ood.c100.l1_7', max(abs(h[:7] - c[:7])), 'P', *decode_paths[:7], places=2)
    fact('ood.c100.l10', h[9] - c[9], 'P', dec['b9'], places=2)
    fact('ood.svhn.max', max(s[:8] - h[:8]), 'P', *decode_paths[:8], places=2)
    fact('ood.noise.l1', h[0] - n[0], 'P', dec['stem'], places=2)

    ddm_files = [f'data/invert/ddm/{P8}/{s}.npz' for s in SITES]
    m = source_means(ddm_files, ['site|16|nn1|agree', 'site|16|nn15|agree', 'joint|16|nn1|agree'])
    for key, metric in [('site.near', 'site|16|nn1|agree'), ('site.blend', 'site|16|nn15|agree'),
                        ('p8.near', 'joint|16|nn1|agree')]:
        extrema(key + '.early', m[metric][:5], 'P', *ddm_files[:5])
    p8 = js(P8_DECODE)
    p8_rows = [p8[f'{s}__{s}'] for s in SITES]
    differences = [abs(m['joint|16|nn1|agree'] - kept['f'])]
    for v, key in [('a', 'H|16|nn|agree'), ('e', 'H|16|nn|agree_on')]:
        differences.append(abs(np.array([scalar(row[key]) for row in p8_rows]) - kept[v]))
    peak = 100 * np.max(differences)
    p8_paths = [P8_DECODE, *ddm_files, *length.values()]
    fact('p8.vs.p2.max', peak, 'P', *p8_paths, places=1)
    bound('p8.vs.p2.bound', peak, 5, 'P', *p8_paths)

    results = js(RT)
    rt_paths = {s: f'data/invert/rt/{P2}/{s}__K16.json' for s in SITES}
    rt = {s: js(path) for s, path in rt_paths.items()}
    # Use stage JSON, not the producer's collected results.json round-trip copy.
    for name, key, places in [('share', 'E1|share_ll', 0), ('corr', 'E1|corr', 2)]:
        extrema('own.' + name, [scalar(rt[s][key]) for s in SITES[:10]], 'S',
                *(rt_paths[s] for s in SITES[:10]), places=places)
    for suffix, s in [('l5', 'b4'), ('l10', 'b9')]:
        for name, key in [('own', 'E2|krr|srel'), ('joint', 'E2|krr|relerr_D')]:
            fact(f'rt.{name}.{suffix}', scalar(rt[s][key]), 'S', rt_paths[s], places=2)
    r8 = js(DDM_B4)['combos']['joint|16']['finals']['nn15']
    for name, key in [('own', 'rt_src'), ('joint', 'rt_joint')]:
        fact(f'rt8.{name}.l5', scalar(r8[key]), 'S', DDM_B4, places=2)
    for suffix, s in [('l2', 'b1'), ('l5', 'b4'), ('l7', 'b6'), ('l10', 'b9')]:
        fact(f'edit.{suffix}', scalar(rt[s]['E4|resid|p_b']), 'S', rt_paths[s])
    fact('edit.swap', scalar(rt['b4']['E4|swap|p_b']), 'S', rt_paths['b4'])
    fact('edit.match.l5', scalar(rt['b4']['E4|resid+match|p_b']), 'S', rt_paths['b4'])
    fact('edit.rand.max', max(scalar(row['E4|rand~resid|p_b']) for row in rt.values()), 'S', *rt_paths.values())
    fact('edit.miss.l5.before', scalar(rt['b4']['E4|resid|miss_S']), 'S', rt_paths['b4'], places=2)
    bound('edit.miss.bound', scalar(rt['b4']['E4|resid+match|miss_S']), .001, 'S', rt_paths['b4'], places=3)

    rows = [p8[f'{s}__{s}'] for s in ALL]
    gaps = {}
    for method in ('gh', 'lp', 'mlp'):
        gaps[method] = [scalar(row['H|64|krr|cos_raw']) - scalar(row[f'H|64|{method}|cos_raw']) for row in rows]
    for method in ('gh', 'lp'):
        extrema(f'alt.{method}', gaps[method], 'S', P8_DECODE, places=3)
    fact('alt.mlp.ahead', -min(gaps['mlp']), 'S', P8_DECODE, places=3)
    fact('alt.mlp.behind', max(gaps['mlp']), 'S', P8_DECODE, places=3)

    dw_files = [f'{DW}/{s}.npz' for s in ALL]
    # Reuse the retired wavelet audit's per-image contrasts (rather than the
    # collected dw_results differences); archives were reduced to float32.
    dw = source_means(dw_files, [f'q1|{cell}|{method}|cos' for cell in ('joint|64', 'source|64')
                                for method in ('lead|None', 'wbest|None', 'ridge')])
    for name, method in [('dw', 'wbest|None'), ('lh', 'ridge')]:
        delta = np.concatenate([dw[f'q1|{cell}|{method}|cos'] - dw[f'q1|{cell}|lead|None|cos']
                                for cell in ('joint|64', 'source|64')])
        extrema(f'alt.{name}', delta, 'P', *dw_files, places=3, raw_atol=2e-6)

    cut = js(DDM)['func']['joint|64']['b4']['4']['cut']
    for suffix, cut_size in [('lo', 256), ('hi', 4096)]:
        i = cut['cuts'].index(cut_size)
        fact(f'ddm.m.{suffix}', cut['cuts'][i], 'S', DDM)
        for name, key, places in [('cos', 'cos', 2), ('agree', 'agree', 0), ('size', 'norm_med', 2)]:
            fact(f'ddm.{name}.{suffix}', cut[key][i], 'S', DDM, places=places)

    # These are counts of squared mode mass on the two heaviest images.
    # Shannon's P8 modes and participation-ratio P8 modes are not staged.
    loc = results['modeloc']
    shannon = loc['P8__ea400__L12']['top2'][:64]
    fact('kern.modes.n', len(shannon), 'R', RT)
    for name, threshold in [('two', .1), ('half', .5)]:
        fact(f'kern.shannon.{name}', sum(v > threshold for v in shannon), 'S', RT)
    gate('claim.pr.concentration', all(len(loc[tag]['top2']) >= 64 and
         max(loc[tag]['top2'][:64]) <= .1 for tag in (P2, P8)), 'S', RT)


def card():
    def token(k):
        return '{{fact:x.inv-back.' + k + '}}'
    def span(k):
        return token(k + '.min') + '–' + token(k + '.max')
    near, plain, n = span('kept.f.early'), span('kept.a.early'), token('nbrs.k')
    return {'title': 'Can the map be run backwards?',
            'answer': "Partly: the network often gives the same answer, but its activations are not recovered. "
                      f"At layer 5 the nearest map image keeps the answer for {token('kept.f.l5')} of test images, "
                      f"the plain average of the {n} nearest for {token('kept.a.l5')}, and the same average at one "
                      f"fixed typical length for {token('kept.b.l5')}.",
            'numbers': [f'Nearest map image, layers 1–5: {near} keep the answer',
                        f'Plain average of {n}, layers 1–5: {plain}',
                        f'Gap closed by length alone, averaged over layers 1–5: {span("recover")}']}


def payloads(field, gate, root, doc, length, dec, kept, run, nn, votes, h, p2, labels, pred, sample, start):
    agree, explore, ways = (doc[k] for k in ('agree', 'explore', 'ways'))
    chart_labels = {
        'f': ('solid line', 'the nearest map image, as it is', 'nearest map image'),
        'c': ('dashed', "the average of the 15 nearest, at this image's own length (borrowed from the test image)", 'own length'),
        'd': ('dash-dot', "the same average, at its neighbours' average length (available from the stored map-image activations)", "neighbours' length"),
        'a': ('thick line', 'the same average, as it comes', 'plain average'),
        'g': ('thin line', "the map images' mean alone (a baseline)", 'map mean alone'),
    }
    field('agree.axes', dict(x=LABELS, xlabel='layer that was rebuilt', ylabel='same answer as before (%)',
                            yrange=[0, 100], yticks=[0, 25, 50, 75, 100], ends=[],
                            labelAt=4, labelGroups=[[1, 2]], xKeep=[0, 4, 5, 9, 10]),
          {k: v for k, v in agree.items() if k not in ('series', 'legend')}, 'S', ASSET)
    field('agree.legend', {v: f'{style}: {label}' for v, (style, label, _) in chart_labels.items()},
          agree['legend'], 'S', ASSET)
    field('agree.series.order', list(chart_labels), [s['id'] for s in agree['series']], 'S', ASSET)
    for series in agree['series']:
        v = series['id']
        _, label, short = chart_labels[v]
        y = 100 * kept[v]
        field(f'agree.series.{v}', dict(id=v, label=label, short=short, y=y, display=[rounded(x, 0) + '%' for x in y]),
              series, 'P', ASSET, *length.values())
    gate('agree.population_not_sample', mean(run['b4']['a|agree'][sample]) * 100 != 100 * kept['a'][4],
         'P', OV, length['b4'])

    def b64(value, dtype, shape):
        return np.frombuffer(base64.b64decode(value, validate=True), dtype=dtype).reshape(shape)

    samples = h[sample]
    shape = (len(sample), len(SITES))
    field('explore.layers', LABELS, explore['layers'], 'S', ASSET)
    field('explore.classes', CLASSES, explore['classes'], 'S', ASSET)
    field('explore.sample', dict(test_id=samples, label=labels[samples], pred=pred[samples]),
          explore['sample'], 'R', ASSET, OV, *length.values())
    field('explore.probe_pred', pred[p2], b64(explore['probe_pred'], 'u1', (len(p2),)), 'R', ASSET, length['b4'])
    field('explore.nn', nn[sample], b64(explore['nn'], '<u2', (*shape, 15)), 'R', ASSET, OV, *length.values())
    field('explore.n_agree', votes[sample], explore['n_agree'], 'R', ASSET, OV, *length.values())
    field('explore.start', start, explore['start'], 'R', ASSET, OV)
    picks = [int(np.flatnonzero((labels[samples] == c) & (pred[samples] == c))[0]) for c in range(10)]
    field('explore.picks', picks, explore['picks'], 'R', ASSET, OV, length['b4'])
    field('explore.picks.ids', [398, 604, 84, 53, 159, 321, 311, 339, 191, 38], samples[picks], 'R', OV, length['b4'])
    field('explore.sprites', dict(probe=PROBE_SPRITE, probe_cols=50, sample=SPRITE, sample_cols=20, size=32),
          explore['sprites'], 'S', ASSET)
    strips = {}
    for v in 'fadc':
        matrix = np.stack([run[s][f'{v}|agree'][sample] for s in SITES], axis=1)
        strips[v] = [''.join('1' if keep else '0' for keep in row) for row in matrix]
    field('explore.kept', strips, explore['kept'], 'P', ASSET, OV, *length.values())
    field('explore.cls.keys', sorted('adc'), sorted(explore['cls']), 'S', ASSET)
    for v in 'adc':
        expect = np.stack([run[s][f'{v}|pred'][sample] for s in SITES], axis=1)
        field(f'explore.cls.{v}', expect, b64(explore['cls'][v], 'u1', shape), 'P', ASSET, OV, *length.values())
    for out, key in [('cos_a', 'a|cos'), ('len_a', 'a|ratio')]:
        values = np.stack([run[s][key][sample] for s in SITES], axis=1)
        field(f'explore.{out}', [[rounded(v, 2).replace('−', '-') for v in row] for row in values],
              explore[out], 'P', ASSET, OV, *length.values())

    configs = [('a', 'as it comes', 'average'), ('b', 'at one fixed typical length', 'average'),
               ('d', "at its neighbours' average length", 'average'), ('h', 'at a length predicted from the place', 'average'),
               ('c', "at this image's own length (borrowed)", 'average'),
               ('e', "neighbours made equal length first, then this image's length", None),
               ('pca', 'as it comes', 'projection'), ('pca_on', 'at its own length (borrowed)', 'projection'),
               ('f', 'the nearest map image', None), ('g', "the map images' mean alone", None)]
    sites = ['stem', 'b4', 'b6', 'b9']
    field('ways.sites', sites, ways['sites'], 'S', ASSET)
    field('ways.rows', [list(row) for row in configs], [[r['id'], r['label'], r['group']] for r in ways['rows']], 'S', ASSET)
    for s, col in zip(sites, range(len(sites))):
        with np.load(root / dec[s]) as z:
            proj_cos = mean(z['H|16|pca|cos_raw'])
            projection = {'pca': (mean(z['H|16|pca|agree']), proj_cos, proj_cos),
                          'pca_on': (mean(z['H|16|pca|agree_on']), proj_cos, 1.)}
        gate(f'ways.{s}.cells', all(len(row['cells']) == len(sites) for row in ways['rows']), 'S', ASSET)
        for (v, _, _), row in zip(configs, ways['rows']):
            if v in projection:
                agree, cos, ratio = projection[v]
            else:
                agree = kept[v][SITES.index(s)]
                cos = None if v == 'g' else mean(run[s][f'{v}|cos'])
                ratio = mean(run[s][f'{v}|ratio'])
            cell = dict(agree=100 * agree, cos=cos, ratio=ratio,
                        display=dict(agree=rounded(100 * agree, 0), cos='—' if cos is None else rounded(cos, 2),
                                     ratio=rounded(ratio, 2)))
            field(f'ways.{s}.{v}', cell, row['cells'][col], 'P', ASSET, dec[s] if v in projection else length[s])
        if s == 'b4':
            gate('claim.projection', projection['pca'][0] < projection['pca_on'][0] < .5 and
                 proj_cos > max(mean(run[s][f'{v}|cos']) for v in 'abcdeh'), 'P', dec[s], length[s])


def judge_fact(actual, record, places, key, raw_atol):
    """The inversion page's half-away-from-zero formatting uses ASCII minus."""
    def display(value):
        if key in GROUPED:
            return f'{int(value):,}'
        percent = key in PERCENTS
        return rounded(value * (100 if percent else 1), places).replace('−', '-') + ('%' if percent else '')

    expected = display(actual)
    stored = record['value']
    tol = (0 if isinstance(actual, int) else 1e-12) if raw_atol is None else raw_atol
    ok = (type(stored) in (int, float) and math.isfinite(stored) and abs(stored - actual) <= tol
          and display(stored) == expected == record['text'])
    return ok, ('exact formatting and raw-value replay' if ok else
                f'computed {actual!r} ({expected!r}); stored {stored!r} ({record["text"]!r}); raw tolerance {tol:g}')


def webp_size(path):
    # Read the WebP frame header without making Pillow a whole-site dependency.
    data = path.read_bytes()
    if data[:4] != b'RIFF' or data[8:12] != b'WEBP' or int.from_bytes(data[4:8], 'little') + 8 != len(data):
        raise ValueError(f'{path}: invalid WebP container')
    tag = data[12:16]
    if tag == b'VP8 ' and data[23:26] == b'\x9d\x01\x2a':
        return tuple(int.from_bytes(data[offset:offset+2], 'little') & 0x3fff for offset in (26, 28))
    if tag == b'VP8L' and data[20] == 0x2f:
        bits = int.from_bytes(data[21:25], 'little')
        return (bits & 0x3fff) + 1, ((bits >> 14) & 0x3fff) + 1
    if tag == b'VP8X':
        return tuple(int.from_bytes(data[offset:offset+3], 'little') + 1 for offset in (24, 27))
    raise ValueError(f'{path}: unrecognized WebP frame header')


def sprites(output):
    for rel, expected in ((PROBE_SPRITE, (1600, 1280)), (SPRITE, (640, 480))):
        path = output / rel
        if (size := webp_size(path)) != expected:
            yield f'{path}: expected sprite dimensions {expected}, shipped {size}'
    path = output / PROBE_SPRITE
    if digest(path) != PROBE_SPRITE_SHA256:
        yield f'{path}: differs from pinned P2 probe sprite'


def alias_problems(built):
    scripts = re.findall(r'<script\b[^>]*\bid="x-aliases"[^>]*>(.*?)</script>', built, re.S)
    if len(scripts) != 1:
        yield f'expected one built x-aliases script, got {len(scripts)}'
        return
    try:
        table = json.loads(scripts[0])
        if not isinstance(table, dict):
            raise ValueError('x-aliases must be an object')
        selected = {k: v for k, v in table.items() if k in ALIASES or v in ALIASES.values()}
    except ValueError as exc:
        yield f'cannot parse built alias map: {exc}'
        return
    if diff := mismatch(ALIASES, selected, 'built aliases'):
        yield diff
    for target in set(ALIASES.values()):
        if len(re.findall(rf'\bid="{re.escape(target)}"', built)) != 1:
            yield f'expected exactly one built alias target {target}'


def markup(add, note, *, fragment, root):
    """Numerical bindings in the static fragment, tied to the build by coverage()."""
    source = 'site/content/experiments/inv-back.html'
    doc = read_json(root / ASSET)  # independently checked by story(), not a source of numbers

    def check(key, expected, actual, *paths, atol=1e-12):
        add('@markup.' + key, mismatch(expected, actual, key, atol) or True, 'S', source, *paths,
            literal=('matches fragment', True))

    def plain(text):
        return ' '.join(html.unescape(re.sub(r'<[^>]*>', '', text)).replace('’', "'").split())

    setup = doc['setup']
    tiles = re.findall(r'--px:(\d+)px;--cols:(\d+);--c:(\d+);--r:(\d+);background-image:url\(([^)]+)\)', fragment)
    check('setup.tiles', [[40, 20, setup['start'] % 20, setup['start'] // 20, SPRITE],
                          *[[16, 50, n % 50, n // 50, PROBE_SPRITE] for n in setup['nn']]],
          [[int(px), int(cols), int(col), int(row), path] for px, cols, col, row, path in tiles], ASSET)
    place = re.findall(r'<span class="xi-place"[^>]*>(.*?)</span>', fragment, re.S)
    check('setup.place.width', [16], [v.count('<i ') for v in place])
    nets = re.findall(r'<div class="x-net xi-net"[^>]*>(.*?)<div class="x-net-brace\b[^\"]*"', fragment, re.S)
    check('setup.network.stages', [['image', *LABELS, 'scores'], [*LABELS[4:], 'scores']],
          [re.findall(r'<i[^>]*>([^<]+)</i>', net) for net in nets])
    check('setup.network.patched', ['5', '5'], re.findall(r'<i class="res (?:on|start)"[^>]*>([^<]+)</i>', fragment))

    # Endpoints are SVG pixels rounded to a tenth. Measure to the arrow tips,
    # not the end of the shaft hidden under each head.
    origin = re.findall(r'<path d="M([\d.]+),([\d.]+)L[^\"]+" class="xi-(?:u|m)"', fragment)
    tips = re.findall(r'<path d="M([\d.]+),([\d.]+)L[^\"]+" class="xi-(?:uh|mh)"', fragment)
    check('setup.sketch.count', [16, 16], [len(origin), len(tips)])
    if len(origin) == len(tips) == 16:
        o, p = (np.asarray(v, dtype=float) for v in (origin, tips))
        check('setup.sketch.origin', np.broadcast_to(o[0], o.shape), o)
        vectors = (p - o) * [1, -1]
        scale = float(np.linalg.norm(vectors[:-1], axis=1)[7])
        # Anchor scale to the centre unit arrow, whose endpoint is vertical.
        check('setup.sketch.arrows', [*setup['sketch']['unit'], setup['sketch']['mean']], vectors / scale,
              ASSET, atol=.1 / scale)

    labels = ['layer 1', 'layer 5', 'layer 7', 'layer 10']
    controls = re.findall(r'<label for="xi-ways-(\d+)">([^<]+)</label>', fragment)
    check('ways.controls', [[str(i), v] for i, v in enumerate(labels)], [list(x) for x in controls])
    check('ways.control.default', ['1'], re.findall(r'<input[^>]*id="xi-ways-(\d+)" checked>', fragment))
    tables = re.findall(r'<table class="xi-t"><caption>([^<]+)</caption>(.*?)</table>', fragment, re.S)
    check('ways.tables', labels, [caption for caption, _ in tables])
    group_title = {'average': 'the average of {{fact:x.inv-back.nbrs.k}}, one direction',
                   'projection': 'this image projected onto {{fact:x.inv-back.proj.k}} directions learned from the map images'}
    for col, (caption, table) in enumerate(tables[:4]):
        check(f'ways.{caption}.axis', ['0', '50', '100'], re.findall(r'<i>(\d+)</i>', table))
        expected_rows, actual_rows = [], []
        previous = None
        for row in doc['ways']['rows']:
            group, cell = row['group'], row['cells'][col]
            if group and group != previous:
                expected_rows.append([group_title[group]])
            previous = group
            d = cell['display']
            expected_rows.append([row['label'], f'direction match {d["cos"]} · length {d["ratio"]}',
                                  cell['agree'], d['agree'], d['cos'], d['ratio']])
        for item in re.findall(r'<tr[^>]*>(.*?)</tr>', table.partition('<tbody>')[2], re.S):
            if group := re.search(r'<th[^>]*scope="colgroup">(.*?)</th>', item, re.S):
                actual_rows.append([plain(group[1])])
            elif row := re.fullmatch(r'<th scope="row">(.*?)<small>(.*?)</small></th>\s*'
                                    r'<td[^>]*><span style="--v:([\d.]+)"><i></i></span><b>(.*?)</b></td>\s*'
                                    r'<td>(.*?)</td>\s*<td>(.*?)</td>', item.strip(), re.S):
                a, b, value, c, d, e = row.groups()
                actual_rows.append([plain(a), plain(b), float(value), plain(c), plain(d), plain(e)])
            else:
                actual_rows.append([plain(item)])
        check(f'ways.{caption}.rows', expected_rows, actual_rows, ASSET)
    legend = re.findall(r'<li><svg[^>]*>.*?</svg><span>(.*?)</span><b data-xch-val="([a-z])"></b></li>', fragment)
    expected_legend = [[v, doc['agree']['legend'][v].replace('15 nearest', '{{fact:x.inv-back.nbrs.k}} nearest')]
                       for v in 'fcdag']
    check('agree.legend', expected_legend, [[v, plain(s)] for s, v in legend], ASSET)
    check('notes.ids', [str(i) for i in range(1, 10)], re.findall(r'<li id="inv-back-n(\d+)">', fragment))
    # Non-token prose/controls where a number conveys an analytical claim
    # or a setup definition. Note 7's yardsticks, Note 8's count and the model
    # name are stated experimental conventions, not fresh inferences here.
    for key, snippet in {
        'model': 'ResNet-20: layer 1 is the stem, layers 2–10 are its nine residual blocks',
        'one-checkpoint': 'One ResNet-20 checkpoint, one map.',
        'sketch.unit': 'arrows of length 1',
        'answer.scope': 'At layer 5 the nearest map image’s activations keep the network’s answer',
        'answer.recovery': 'as often as with each image’s own length',
        'caption.patch': 'We replace only layer 5',
        'caption.minmax': 'the same is done at every layer from 1 to pooled',
        'chart.jump': 'their plain average usually loses it until layer 6',
        'chart.step': 'Step to layer 6, where the chart jumps',
        'explore.frog': 'yet their average makes the network say deer',
        'chart.overlap': 'at layer 5 their results differ by only',
        'explore.rank': 'data-key-one="1 = the nearest"',
        'explore.cos': '1 = identical direction; the same for all three averages',
        'explore.start': 'At layer 5 this frog has the median count',
        'ways.recovery': 'of the gap to the nearest image at layer 5, but only',
        'ways.layer10': 'By layer 10 the plain average edges ahead',
        'kernel.neighbours': "viewer’s (15 nearest neighbours)",
        'kernel.threshold': 'more than 10% of their squared weight on their two heaviest images',
        'kernel.half': 'put more than half there',
        'normalize.unit': 'each neighbour scaled to length 1',
        'roundtrip.scale': 'scores roughly 1 and an unrelated image roughly 2',
        'edit.n': 'Each of the first 256 held-out images is a',
        'gap.formula': 'At each of layers 1–5,',
    }.items():
        check(key, True, snippet in fragment)

