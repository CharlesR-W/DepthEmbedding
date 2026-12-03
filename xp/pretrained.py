"""PRE (pre/SPEC.md): published pretrained networks at 224 px.  Network table, loaders, taps, readout rules, the
chunked Gram, and the per-unit work of the Modal app `crw-depth-pre` (xp/modal_pre.py).  Runs on Modal: paths are
volume mounts (/results = crw-depth-xp-results).

Volume layout written here (the part under embed/ is the contract with LayerSpace, pre/SPEC.md "Storage"):

  pre/mirror/validation-0000{0,1}-of-00002.parquet   the 256 px ImageNet-1k validation mirror (50,000 rows, in the
                                                     official order: row i is ILSVRC2012_val_{i+1:08d})
  pre/probes/{c10up,inval}.npz                       x (2000, 3, 224, 224) uint8, y, ids (+ synsets for inval)
  pre/probes/probes.json                             SHA-256 of each x, recipes, ids hashes, synsets
  pre/check/<net>.json, pre/acc/<net>.json           loader checks 1-2 and check 3, one part per network
  pre_manifest.json                                  one row per network (merged from the parts by the coordinator)
  embed/<net>/<probe>/gram.npy                       (L, N, N) float32, primary rule, head-free sites named by `sites`
                      gram_<rule>.npy                same site order, rule in chanmean | meanpatch | alltok
                      gram_head.npy                  (H, N, N) head sites (`head_sites`), when the network has one
                      knn.npy, knn_<rule>.npy, knn_head.npy   (., N, 15) int16, from the float64 Grams
                      meta.npz                       norms (L, N), norms_<rule>, head_norms, labels, ids, sites,
                                                     head_sites, rules, probe_sha256, tap_sha256, stability summary
                      op_knn15_free.npz              joint modes of the head-free chain (extras on c10up only)
                      DONE                           json: timings, memory, bytes written, residual
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

R = '/results'
P = Path(R) / 'pre'
TAP_VERSION = 'pre-taps-1 (2026-12-03)'
PROBES = ['c10up', 'inval']
N_PROBE = 2000
K_NN = 15
# sha256 of the viewer's probe ids (data/r20s0b/probe.npz `idx`, int64 little-endian), computed 2026-12-03; equals
# the hash of probes.npz `c10_idx` on the volume.
VIEWER_IDX_SHA256 = '07f38bc93d121c33eb6bc7b8a06bb050ce5fcaca6e0e0d10ed10b743c74b6fe5'
MIRROR = dict(repo='benjamin-paine/imagenet-1k-256x256', revision='1bd0400450249a7fe90c0aece37d0d03e7ea956a',
              files=['data/validation-00000-of-00002.parquet', 'data/validation-00001-of-00002.parquet'])
IMNET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
FB = 'https://dl.fbaipublicfiles.com/'
TIMM_CSV = 'timm results/results-imagenet.csv @ 4e5207c7 (2025-10-30)'

# ---------------------------------------------------------------- the network table
# src: tv (torchvision weights enum) | timm (HF hub, timm format) | fb (authors' file loaded into torchvision's
# ResNet-50) | init (seed 0, nothing loaded).  score: kind own | linear | none; `tf` is the mirror transform of the
# pinned benchmark row.  ref: the independent feature reference of loader check 2.

def _tv(arch, weights, **kw):
    return dict(src='tv', id=arch, weights=weights, arch='resnet', head='logits', mean=IMNET[0], std=IMNET[1],
                trained='labels', data='ImageNet-1k', score=dict(kind='own', tf=dict(kind='tv'), published='tv'), **kw)


def _timm(tid, arch, **kw):
    d = dict(src='timm', id=tid, arch=arch, data='ImageNet-1k')
    d.update(kw)
    return d


NETS = {
    # ---- core, ResNet-50
    'r50-sup-tv1': _tv('resnet50', 'IMAGENET1K_V1', group='core', family='resnet50', pipeline='torchvision V1 (labels)'),
    'r50-sup-tv2': _tv('resnet50', 'IMAGENET1K_V2', group='core', family='resnet50',
                       pipeline='torchvision V2 (labels, long recipe with mixing)'),
    'r50-sup-a1': _timm('resnet50.a1_in1k', 'resnet', group='core', family='resnet50', head='logits',
                        trained='labels', pipeline='timm A1 (labels, BCE, LAMB)',
                        score=dict(kind='own', tf=dict(kind='timm', crop_pct=0.95), published=80.382,
                                   row=f'{TIMM_CSV}: resnet50.a1_in1k, 224, crop 0.95, bicubic')),
    'r50-dino': dict(src='fb', id='resnet50', url=FB + 'dino/dino_resnet50_pretrain/dino_resnet50_pretrain.pth',
                     arch='resnet', head=None, group='core', family='resnet50', trained='DINO v1', data='ImageNet-1k',
                     pipeline='DINO v1 (self-distillation)', mean=IMNET[0], std=IMNET[1],
                     unused_ok=('fc.',), hubref=('facebookresearch/dino:main', 'dino_resnet50'),
                     score=dict(kind='linear', head_url=FB + 'dino/dino_resnet50_pretrain/dino_resnet50_linearweights.pth',
                                tf=dict(kind='resize', size=256, interp='bicubic'), published=75.3,
                                row='DINO README, ResNet-50 linear (authors\' head, eval_linear.py: resize 256 bicubic, crop 224)')),
    'r50-swav': dict(src='fb', id='resnet50', url=FB + 'deepcluster/swav_800ep_pretrain.pth.tar', arch='resnet',
                     head=None, group='core', family='resnet50', trained='SwAV', data='ImageNet-1k',
                     pipeline='SwAV 800 ep (its fc is random and unused)', mean=IMNET[0], std=IMNET[1],
                     unused_ok=('fc.', 'projection_head.', 'prototypes.'), hubref=('facebookresearch/swav:main', 'resnet50'),
                     score=dict(kind='linear', head_url=FB + 'deepcluster/swav_800ep_eval_linear.pth.tar',
                                tf=dict(kind='resize', size=256, interp='bilinear'), published=75.3,
                                row='SwAV README, 800 ep linear (authors\' head, eval_linear.py: resize 256, crop 224)')),
    'r50-vicreg': dict(src='fb', id='resnet50', url=FB + 'vicreg/resnet50.pth', arch='resnet', head=None,
                       group='core', family='resnet50', trained='VICReg', data='ImageNet-1k', pipeline='VICReg',
                       mean=IMNET[0], std=IMNET[1], unused_ok=('fc.',), hubref=('facebookresearch/vicreg:main', 'resnet50'),
                       score=dict(kind='none', published=73.2, row='VICReg paper, linear (published; no head loaded)')),
    'r50-init': dict(src='init', id='resnet50', arch='resnet', head=None, group='core', family='resnet50',
                     trained='nothing', data='none', pipeline='torchvision default init, seed 0',
                     mean=IMNET[0], std=IMNET[1], score=dict(kind='none')),
    # ---- core, ViT-B/16
    'vitb-sup-deit': _timm('deit_base_patch16_224.fb_in1k', 'vit', group='core', family='vitb16', head='logits',
                           trained='labels', pipeline='DeiT (labels)',
                           score=dict(kind='own', tf=dict(kind='timm', crop_pct=0.9), published=81.980,
                                      row=f'{TIMM_CSV}: deit_base_patch16_224.fb_in1k, 224, crop 0.9, bicubic')),
    'vitb-sup-augreg': _timm('vit_base_patch16_224.augreg_in1k', 'vit', group='core', family='vitb16', head='logits',
                             trained='labels', pipeline='AugReg (labels, other recipe)',
                             score=dict(kind='own', tf=dict(kind='timm', crop_pct=0.9), published=79.154,
                                        row=f'{TIMM_CSV}: vit_base_patch16_224.augreg_in1k, 224, crop 0.9, bicubic')),
    'vitb-dino': _timm('vit_base_patch16_224.dino', 'vit', group='core', family='vitb16', head=None,
                       trained='DINO v1', pipeline='DINO v1 (self-distillation)',
                       ref=('dino-hub', 'dino_vitb16'),
                       score=dict(kind='linear', head_url=FB + 'dino/dino_vitbase16_pretrain/dino_vitbase16_linearweights.pth',
                                  tf=dict(kind='resize', size=256, interp='bicubic'), published=78.2,
                                  row='DINO README, ViT-B/16 linear (authors\' head on [class token, mean patch token] '
                                      'of the last block, n_last_blocks=1, avgpool_patchtokens=True)')),
    'vitb-mae': _timm('vit_base_patch16_224.mae', 'vit', group='core', family='vitb16', head=None,
                      trained='masked reconstruction', pipeline='MAE (encoder only, full image, no masking)',
                      ref=('mae-hf', 'facebook/vit-mae-base'),
                      note='MAE\'s class token gets no direct loss in pretraining (gradients reach it; its published '
                           'linear probe reads it)',
                      score=dict(kind='none', published=67.8, row='MAE paper, linear (published; no head loaded)')),
    'vitb-init': dict(src='init', id='vit_base_patch16_224', arch='vit', head=None, group='core', family='vitb16',
                      trained='nothing', data='none', pipeline='timm default init, seed 0', mean=IMNET[0], std=IMNET[1],
                      score=dict(kind='none')),
    # ---- other training data
    'vitb-dinov2': _timm('vit_base_patch14_dinov2.lvd142m', 'vit', kw=dict(img_size=224), posfix='dinov2',
                         group='other', family='vitb14', head=None, data='LVD-142M', trained='DINOv2',
                         pipeline='DINOv2 (distilled from a larger teacher)', ref=('dinov2-hub', 'dinov2_vitb14'),
                         score=dict(kind='none')),
    'vitb-dinov3': _timm('vit_base_patch16_dinov3.lvd1689m', 'vit', kw=dict(img_size=224, global_pool='token'),
                         group='other', family='vitb16', head=None, data='LVD-1689M', trained='DINOv3',
                         pipeline='DINOv3 (distilled; four register tokens)', score=dict(kind='none')),
    'vitb-clip': _timm('vit_base_patch16_clip_quickgelu_224.openai', 'vit', group='other', family='vitb16', head='proj',
                       data='400M image-text pairs', trained='CLIP', pipeline='OpenAI CLIP (QuickGELU)',
                       ref=('clip-openclip', 'ViT-B-16-quickgelu'), score=dict(kind='none')),
    # ---- extras for LayerSpace
    'r18-sup-tv1': _tv('resnet18', 'IMAGENET1K_V1', group='extra', family='resnet18', pipeline='torchvision V1 (labels)'),
    'r101-sup-tv1': _tv('resnet101', 'IMAGENET1K_V1', group='extra', family='resnet101', pipeline='torchvision V1 (labels)'),
    'cnxt-t-sup': _timm('convnext_tiny.fb_in1k', 'convnext', group='extra', family='convnext_tiny', head='logits',
                        trained='labels', pipeline='ConvNeXt (labels)',
                        score=dict(kind='own', tf=dict(kind='timm', crop_pct=0.875), published=82.066,
                                   row=f'{TIMM_CSV}: convnext_tiny.fb_in1k, 224, crop 0.875, bicubic')),
    'cnxt-b-sup': _timm('convnext_base.fb_in1k', 'convnext', group='extra', family='convnext_base', head='logits',
                        trained='labels', pipeline='ConvNeXt (labels)',
                        score=dict(kind='own', tf=dict(kind='timm', crop_pct=0.875), published=83.838,
                                   row=f'{TIMM_CSV}: convnext_base.fb_in1k, 224, crop 0.875, bicubic')),
    'vits-sup-deit': _timm('deit_small_patch16_224.fb_in1k', 'vit', group='extra', family='vits16', head='logits',
                           trained='labels', pipeline='DeiT (labels)',
                           score=dict(kind='own', tf=dict(kind='timm', crop_pct=0.9), published=79.856,
                                      row=f'{TIMM_CSV}: deit_small_patch16_224.fb_in1k, 224, crop 0.9, bicubic')),
    'vits-dino': _timm('vit_small_patch16_224.dino', 'vit', group='extra', family='vits16', head=None,
                       trained='DINO v1', pipeline='DINO v1', ref=('dino-hub', 'dino_vits16'), score=dict(kind='none')),
    'vits-dinov2': _timm('vit_small_patch14_dinov2.lvd142m', 'vit', kw=dict(img_size=224), posfix='dinov2',
                         group='extra', family='vits14', head=None, data='LVD-142M', trained='DINOv2',
                         pipeline='DINOv2 (distilled)', ref=('dinov2-hub', 'dinov2_vits14'), score=dict(kind='none')),
    'vitl-dinov2': _timm('vit_large_patch14_dinov2.lvd142m', 'vit', kw=dict(img_size=224), posfix='dinov2',
                         group='extra', family='vitl14', head=None, data='LVD-142M', trained='DINOv2',
                         pipeline='DINOv2', ref=('dinov2-hub', 'dinov2_vitl14'), score=dict(kind='none')),
}
for _n, _s in NETS.items():
    _s.setdefault('trained', 'labels')
    _s.setdefault('kw', {})
    _s['name'] = _n
CORE = [n for n, s in NETS.items() if s['group'] == 'core']
OTHER = [n for n, s in NETS.items() if s['group'] == 'other']
EXTRA = [n for n, s in NETS.items() if s['group'] == 'extra']
WITH_OP = CORE + OTHER                     # networks that get the operator on both probes
RULES = {'resnet': ['primary', 'chanmean'], 'convnext': ['primary', 'chanmean'],
         'vit': ['primary', 'meanpatch', 'alltok']}
BIG_RULE = {'resnet': 'primary', 'convnext': 'primary', 'vit': 'alltok'}     # flattened maps / all tokens
ENDPOINT = {'resnet': 'pool', 'convnext': 'out', 'vit': 'out'}


def scored():
    """Networks with something to score on the mirror (check 3)."""
    return [n for n, s in NETS.items() if s['score']['kind'] in ('own', 'linear')]


# ---------------------------------------------------------------- small helpers

def sha256_file(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(block), b''):
            h.update(b)
    return h.hexdigest()


def sha256_array(a):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def tap_sha256():
    """Version of the tap / transform code: TAP_VERSION and this file's text."""
    return hashlib.sha256((TAP_VERSION + Path(__file__).read_text()).encode()).hexdigest()


def rel(a, b):
    """Norm of the difference over the norm of the reference b (pre/SPEC.md, loader check 2)."""
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


def versions():
    import importlib
    out = {}
    for m in ('torch', 'torchvision', 'timm', 'open_clip', 'transformers', 'huggingface_hub', 'numpy', 'scipy'):
        try:
            out[m] = importlib.import_module(m).__version__
        except Exception:
            pass
    return out


def precision():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')


def download(url, dest_dir='/root/ckpt'):
    import torch
    d = Path(dest_dir); d.mkdir(parents=True, exist_ok=True)
    p = d / url.rsplit('/', 1)[1]
    if not p.exists():
        torch.hub.download_url_to_file(url, str(p), progress=False)
    return p


def state_hash(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def authors_pos_embed(pe, grid, offset=0.1):
    """DINOv2's own resampling of the positional grid (dinov2/models/vision_transformer.py interpolate_pos_encoding
    for the non-register hub models): bicubic, no antialiasing, scale factor (grid + 0.1) / M."""
    import torch
    import torch.nn.functional as F
    pe = pe.float()
    cls, patch = pe[:, :1], pe[:, 1:]
    n, dim = patch.shape[1], patch.shape[2]
    m = int(round(math.sqrt(n)))
    assert m * m == n
    s = float(grid + offset) / m
    out = F.interpolate(patch.reshape(1, m, m, dim).permute(0, 3, 1, 2), mode='bicubic', antialias=False,
                        scale_factor=(s, s))
    assert tuple(out.shape[-2:]) == (grid, grid), out.shape
    return torch.cat([cls, out.permute(0, 2, 3, 1).reshape(1, grid * grid, dim)], 1)


# ---------------------------------------------------------------- loading

def load(name, pin=None, device='cuda'):
    """(model in eval mode on device, info).  info: mean, std, weights (identifier, revision, file, sha256), load
    (missing / unexpected keys).  `pin` (a manifest row's `weights`) fixes the revision and checks the file hash."""
    import torch
    precision()
    spec = NETS[name]
    src = spec['src']
    info = dict(name=name)
    if src == 'tv':
        import torchvision
        W = torchvision.models.get_model_weights(spec['id'])[spec['weights']]
        model = torchvision.models.get_model(spec['id'], weights=W)
        path = Path(torch.hub.get_dir()) / 'checkpoints' / Path(W.url).name
        info['weights'] = dict(source='torchvision', id=f'{spec["id"]} {spec["weights"]}', url=W.url,
                               sha256=sha256_file(path))
        info['load'] = dict(strict=True, missing=[], unexpected=[])
        info['published_meta'] = dict(W.meta.get('_metrics', {}).get('ImageNet-1K', {}))
        info['mean'], info['std'] = tuple(W.transforms().mean), tuple(W.transforms().std)
    elif src == 'timm':
        import timm
        from huggingface_hub import HfApi, hf_hub_download
        repo = timm.models.get_pretrained_cfg(spec['id']).hf_hub_id
        api = HfApi()
        rev = pin['revision'] if pin else api.model_info(repo).sha
        files = api.list_repo_files(repo, revision=rev)
        fname = 'model.safetensors' if 'model.safetensors' in files else 'pytorch_model.bin'
        path = hf_hub_download(repo, fname, revision=rev)
        if fname.endswith('.safetensors'):
            from safetensors.torch import load_file
            sd = load_file(path)
        else:
            sd = torch.load(path, map_location='cpu', weights_only=True)
        model = timm.create_model(spec['id'], pretrained=False, **spec['kw'])
        posinfo = None
        if spec.get('posfix') == 'dinov2':
            from timm.layers import resample_abs_pos_embed
            grid = model.patch_embed.grid_size[0]
            raw = sd['pos_embed']
            ours = authors_pos_embed(raw, grid)
            timm_default = resample_abs_pos_embed(raw.float(), new_size=(grid, grid), num_prefix_tokens=1,
                                                  interpolation='bicubic', antialias=True)
            posinfo = dict(rule='authors (bicubic, no antialiasing, offset 0.1)', source_grid=int(round(math.sqrt(raw.shape[1] - 1))),
                           grid=grid, rel_timm_default_vs_authors=rel(timm_default, ours))
            sd['pos_embed'] = ours
        filtered = False
        try:
            res = model.load_state_dict(sd, strict=True)
        except RuntimeError:
            import sys
            fn = getattr(sys.modules[type(model).__module__], 'checkpoint_filter_fn')
            pe = sd.get('pos_embed')
            sd = fn(sd, model)
            if posinfo is not None:
                sd['pos_embed'] = authors_pos_embed(pe, model.patch_embed.grid_size[0])
            res = model.load_state_dict(sd, strict=True)
            filtered = True
        info['weights'] = dict(source='timm (HF hub)', id=spec['id'], repo=repo, revision=rev, file=fname,
                               sha256=sha256_file(path))
        info['load'] = dict(strict=True, missing=list(res.missing_keys), unexpected=list(res.unexpected_keys),
                            checkpoint_filter=filtered, kwargs=spec['kw'])
        if posinfo:
            info['pos_embed'] = posinfo
        info['mean'], info['std'] = tuple(model.pretrained_cfg['mean']), tuple(model.pretrained_cfg['std'])
    elif src == 'fb':
        import torchvision
        path = download(spec['url'])
        ck = torch.load(path, map_location='cpu', weights_only=False)
        ck = ck.get('state_dict', ck) if isinstance(ck, dict) else ck
        sd = {k.replace('module.', '', 1) if k.startswith('module.') else k: v for k, v in ck.items()}
        model = torchvision.models.resnet50(weights=None)
        res = model.load_state_dict(sd, strict=False)
        bad = [k for k in list(res.missing_keys) + list(res.unexpected_keys) if not k.startswith(spec['unused_ok'])]
        assert not bad, f'{name}: unexplained missing/unexpected keys {bad}'
        model.fc = torch.nn.Identity()            # the head is unused (absent, or random for SwAV)
        info['weights'] = dict(source='authors\' file (as torch.hub loads it, into torchvision resnet50)',
                               id=spec['url'], sha256=sha256_file(path), hub=list(spec['hubref']))
        info['load'] = dict(strict=False, missing=list(res.missing_keys), unexpected=sorted({k.split('.')[0] + '.*' for k in res.unexpected_keys}),
                            documented_unused=list(spec['unused_ok']))
        info['mean'], info['std'] = spec['mean'], spec['std']
    elif src == 'init':
        torch.manual_seed(0)
        if spec['arch'] == 'resnet':
            import torchvision
            model = torchvision.models.resnet50(weights=None)
        else:
            import timm
            model = timm.create_model(spec['id'], pretrained=False)
        info['weights'] = dict(source='init', id=f'{spec["id"]} default init, torch.manual_seed(0) on CPU',
                               sha256=state_hash(model))
        info['load'] = dict(strict=True, missing=[], unexpected=[])
        info['mean'], info['std'] = spec['mean'], spec['std']
    else:
        raise ValueError(src)
    if pin is not None and pin.get('sha256') and pin['sha256'] != info['weights']['sha256']:
        raise RuntimeError(f'{name}: weights hash {info["weights"]["sha256"]} differs from the manifest pin {pin["sha256"]}')
    info['mean'] = tuple(float(v) for v in info['mean'])
    info['std'] = tuple(float(v) for v in info['std'])
    return model.eval().to(device), info


def normalize(x01, mean, std):
    import torch
    m = torch.tensor(mean, device=x01.device, dtype=x01.dtype).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x01.device, dtype=x01.dtype).view(1, 3, 1, 1)
    return (x01 - m) / s


# ---------------------------------------------------------------- taps and readout rules

class StopForward(Exception):
    pass


class Taps:
    """Named sites of one network.  raw(x, need) -> {site: tensor}: block outputs (ResNet / ConvNeXt maps (B, C, H, W),
    ViT tokens (B, T, D)), derived `pool` (B, C) / `out` (ViT: normed tokens (B, T, D); ConvNeXt: (B, C)), and heads.
    The forward stops after the last module that is needed."""

    def __init__(self, name, model):
        spec = NETS[name]
        self.name, self.model, self.arch = name, model, spec['arch']
        self.head_sites = [spec['head']] if spec.get('head') else []
        m = model
        if self.arch == 'resnet':
            blocks = [b for layer in (m.layer1, m.layer2, m.layer3, m.layer4) for b in layer]
            self.hooked = [('stem', 'maxpool', m.maxpool)] + [(f'b{i + 1}', f'layer.block{i + 1}', b) for i, b in enumerate(blocks)]
            self.sites = [s for s, _, _ in self.hooked] + ['pool']
        elif self.arch == 'convnext':
            blocks = [b for st in m.stages for b in st.blocks]
            self.hooked = [('stem', 'stem', m.stem)] + [(f'b{i + 1}', f'stages.blocks{i + 1}', b) for i, b in enumerate(blocks)]
            self.sites = [s for s, _, _ in self.hooked] + ['pool', 'out']
        elif self.arch == 'vit':
            assert not isinstance(m.norm, __import__('torch').nn.Identity), 'ViT without a final norm'
            self.hooked = [(f'b{i + 1}', f'blocks.{i}', b) for i, b in enumerate(m.blocks)] + [('_norm', 'norm', m.norm)]
            self.sites = [f'b{i + 1}' for i in range(len(m.blocks))] + ['out']
            self.npre = int(m.num_prefix_tokens)
            self.ncls = 1 if getattr(m, 'cls_token', None) is not None else 0
            assert self.ncls == 1, 'ViT sites read the class token'
            self.nreg = self.npre - self.ncls
        self.rules = RULES[self.arch]
        self.endpoint = ENDPOINT[self.arch]

    def _needed(self, need):
        """Hooked names needed for the requested sites."""
        last = self.hooked[-1][0] if self.arch != 'vit' else self.hooked[-2][0]
        out = set()
        for s in need:
            if s in ('pool',) or (s == 'out' and self.arch == 'convnext') or (s in self.head_sites and self.arch != 'vit'):
                out.add(last)
            elif s == 'out' or s in self.head_sites:
                out.add('_norm')
            else:
                out.add(s)
        return out

    def raw(self, x, need=None):
        import torch
        need = list(self.sites) + list(self.head_sites) if need is None else list(need)
        want = self._needed(need)
        order = [s for s, _, _ in self.hooked]
        stop_at = max(order.index(s) for s in want)
        got, handles = {}, []

        def mk(site, stop):
            def hook(mod, inp, out):
                if site in want:
                    got[site] = out
                if stop:
                    raise StopForward
            return hook

        for i, (s, _, mod) in enumerate(self.hooked):
            if s in want or i == stop_at:
                handles.append(mod.register_forward_hook(mk(s, i == stop_at)))
        try:
            if self.arch == 'resnet':
                self.model(x)
            else:
                self.model.forward_features(x)
        except StopForward:
            pass
        finally:
            for h in handles:
                h.remove()
        m, res = self.model, {}
        for s in need:
            if s in got:
                res[s] = got[s]
        if self.arch == 'resnet':
            if 'pool' in need or self.head_sites and any(h in need for h in self.head_sites):
                pool = got[self.hooked[-1][0]].mean((2, 3))
                if 'pool' in need:
                    res['pool'] = pool
                if 'logits' in need:
                    res['logits'] = m.fc(pool)
        elif self.arch == 'convnext':
            if any(s in need for s in ('pool', 'out', 'logits')):
                pool = got[self.hooked[-1][0]].mean((2, 3))
                out = m.head.norm(pool[:, :, None, None]).flatten(1)
                for k, v in (('pool', pool), ('out', out)):
                    if k in need:
                        res[k] = v
                if 'logits' in need:
                    res['logits'] = m.head.fc(out)
        else:
            if '_norm' in got:
                tok = got['_norm']
                if 'out' in need:
                    res['out'] = tok
                for h in self.head_sites:
                    if h in need:
                        res[h] = m.head(m.fc_norm(tok[:, 0]))
        return res

    def is_big(self, site, rule):
        if site in self.head_sites:
            return False
        if self.arch == 'vit':
            return rule == 'alltok'
        return rule == 'primary' and site not in ('pool', 'out')

    def feat(self, site, rule, t):
        """Readout rule applied to the raw tensor t of `site` -> (B, D) float32."""
        if site in self.head_sites:
            return t
        if self.arch == 'vit':
            if rule == 'primary':
                return t[:, 0]
            if rule == 'meanpatch':
                return t[:, self.npre:].mean(1)
            if rule == 'alltok':
                return t.flatten(1)
        else:
            if t.dim() == 2:                     # pool / out: a vector already (chanmean = primary there)
                return t
            if rule == 'primary':
                return t.flatten(1)
            if rule == 'chanmean':
                return t.mean((2, 3))
        raise ValueError((site, rule))

    def describe(self, x1):
        """Tap modules and tensor shapes for one image."""
        import torch
        with torch.inference_mode():
            r = self.raw(x1)
        mods = {s: mname for s, mname, _ in self.hooked}
        out = {}
        for s in self.sites + self.head_sites:
            src = mods.get(s) or {'pool': 'mean of last block', 'out': 'final norm' if self.arch == 'vit' else 'head.norm(pool)',
                                 'logits': 'classifier(endpoint)', 'proj': 'head (projection) of out'}[s]
            out[s] = dict(module=src, shape=list(r[s].shape[1:]))
        tok = None
        if self.arch == 'vit':
            T = r['b1'].shape[1]
            tok = dict(cls=self.ncls, reg=self.nreg, patch=int(T - self.npre))
        return out, tok


# ---------------------------------------------------------------- probes

def load_probe(probe):
    import numpy as np
    z = np.load(P / 'probes' / f'{probe}.npz')
    meta = json.loads((P / 'probes' / 'probes.json').read_text())[probe]
    return z['x'], z['y'], z['ids'], meta


# ---------------------------------------------------------------- the chunked Gram

def gram64(X, chunk=16384):
    """X (N, D) float32 (or float64) torch on the GPU.  Same definition as xlib.probe_gram (centre on the probe mean,
    normalise rows, cosine Gram, clamp to [-1, 1]) in float64, accumulated over feature chunks so that no float64 copy
    of X is made.  Returns C (N, N) float64 and the centred norms (N,) float64, both on the GPU."""
    import torch
    N, D = X.shape
    mu = torch.empty(D, dtype=torch.float64, device=X.device)
    for a in range(0, D, chunk):
        mu[a:a + chunk] = X[:, a:a + chunk].double().mean(0)
    G = torch.zeros((N, N), dtype=torch.float64, device=X.device)
    for a in range(0, D, chunk):
        xc = X[:, a:a + chunk].double() - mu[a:a + chunk]
        G.addmm_(xc, xc.T)
        del xc
    nrm = G.diagonal().clamp_min(0).sqrt()
    nc = nrm.clamp_min(1e-12)
    C = (G / nc[:, None] / nc[None, :]).clamp(-1, 1)
    return C, nrm


def knn_and_gap(C, k=K_NN):
    """15 nearest neighbours (excluding self) as in modal_xp.embed, and the cosine gap between the 15th and 16th."""
    import torch
    M = C - 3 * torch.eye(len(C), device=C.device, dtype=C.dtype)
    idx = M.topk(k, dim=1).indices
    v = M.topk(k + 1, dim=1).values
    return idx, v[:, k - 1] - v[:, k]


# ---------------------------------------------------------------- embed unit

def has_op(net, probe):
    return net in WITH_OP or (net in EXTRA and probe == 'c10up')


def embed_files(net, with_op):
    """Every file a complete embed/<net>/<probe>/ directory holds besides DONE."""
    arch = NETS[net]['arch']
    out = ['meta.npz'] + [f'{k}{"" if r == "primary" else "_" + r}.npy' for r in RULES[arch] for k in ('gram', 'knn')]
    return out + (['op_knn15_free.npz'] if with_op else [])


def embed_valid(net, probe, manifest=None, *, with_op=None):
    """None if embed/<net>/<probe>/ is a complete generation made from the current probe pixels, tap version and
    pinned weights; otherwise the reason it is not.  Used on cache hits and by the compare stage."""
    import numpy as np
    d = Path(R) / 'embed' / net / probe
    if not (d / 'DONE').exists():
        return 'no DONE marker'
    if with_op is None:
        with_op = net in WITH_OP  # preserve the comparison stage's original input requirements
    lost = [f for f in embed_files(net, with_op) if not (d / f).exists()]
    if lost:
        return f'missing files {lost}'
    with np.load(d / 'meta.npz') as z:
        if 'tap_version' not in z or str(z['tap_version']) != TAP_VERSION:
            return 'tap version differs'
        canon = json.loads((P / 'probes' / 'probes.json').read_text())[probe]['sha256']
        if str(z['probe_sha256']) != canon:
            return 'probe pixels differ from probes.json'
        pin = ((manifest or {}).get(net, {}).get('weights') or {}).get('sha256')
        if pin and str(z['weights_sha256']) != pin:
            return 'weights differ from the manifest pin'
        lost = [f for f in ('gram_head.npy', 'knn_head.npy') if len(z['head_sites']) and not (d / f).exists()]
        if lost:
            return f'missing files {lost}'
    return None


def write_free_op(d, sites, Cs, K, neighbors=None):
    """Fit and write the head-free kNN-15 chain in relative site units at t = t*."""
    import numpy as np
    import dm
    import xlib
    t0 = time.time()
    kers = (xlib.site_kernels(Cs, 'knn15') if neighbors is None else
            [dm.knn_kernel(np.asarray(C, dtype=np.float64), K_NN, neighbors=nn) for C, nn in zip(Cs, neighbors, strict=True)])
    eigs = xlib.site_spectra(kers)
    op = xlib.fit_op(kers, eigs, list(range(len(sites))), K=K, R=16)
    resid, err = float(op['resid'].max()), float(max(k['err'] for k in kers))
    info = dict(t=float(op['t']), resid=resid, resid_ok=bool(0 <= resid < 1e-6),
                vals=op['vals'][:8].tolist(), sinkhorn_err=err)
    radii = op['ker_rk']
    if not (info['resid_ok'] and 0 <= err < 1e-10 and np.isfinite([info['t'], *info['vals']]).all()
            and np.all((radii >= 0) & (radii <= 2))):
        raise ValueError(f'{d}: invalid operator: {info}')
    part = d / 'op_knn15_free.part.npz'
    np.savez(part, sites=np.array(sites), **op)
    part.replace(d / 'op_knn15_free.npz')
    return dict(op=info, op_s=time.time() - t0)


def op_pre_unit(net, cfg, manifest):
    """Backfill an extra network's c10up operator from its completed embedding, without loading the model."""
    import numpy as np
    t0 = time.time()
    if net not in EXTRA:
        raise ValueError(f'{net}: op_pre only backfills the extra networks')
    probe = 'c10up'
    d = Path(R) / 'embed' / net / probe
    stale = embed_valid(net, probe, manifest, with_op=False)
    if stale is not None:
        raise ValueError(f'{net}/{probe}: cannot backfill the operator: {stale}')
    done_path = d / 'DONE'
    done = json.loads(done_path.read_text())
    if done['net'] != net or done['probe'] != probe or not manifest[net]['weights']['sha256']:
        raise ValueError(f'{net}/{probe}: inconsistent DONE or no loader weight pin')
    canon = json.loads((P / 'probes' / 'probes.json').read_text())[probe]
    with np.load(d / 'meta.npz') as z:
        sites, n = z['sites'].tolist(), len(z['ids'])
        if (sites != manifest[net]['sites'] or sha256_array(z['ids']) != canon['ids_sha256']
                or sha256_array(z['labels']) != canon['labels_sha256']):
            raise ValueError(f'{net}/{probe}: sites or ordered probe ids/labels differ from their pins')
    op_path = d / 'op_knn15_free.npz'
    K = int(cfg.get('K', 32))
    if not cfg.get('force') and op_path.is_file() and done.get('op', {}).get('resid_ok'):
        with np.load(op_path) as z:
            prev = done['op']
            if (z['sites'].tolist() == sites and len(z['vals']) == K and float(z['t']) == prev['t']
                    and z['vals'][:8].tolist() == prev['vals'] and float(z['resid'].max()) == prev['resid']):
                return dict(net=net, probe=probe, op=prev, cached=True, seconds=time.time() - t0)
    Cs = np.load(d / 'gram.npy', mmap_mode='r')
    nn = np.load(d / 'knn.npy')
    if (Cs.shape != (len(sites), n, n) or nn.shape != (len(sites), n, K_NN) or nn.dtype.kind not in 'iu'
            or nn.min() < 0 or nn.max() >= n or np.any(nn == np.arange(n)[None, :, None])
            or np.any(np.diff(np.sort(nn, axis=-1), axis=-1) == 0)):
        raise ValueError(f'{net}/{probe}: invalid archived Gram or neighbour indices')
    info = write_free_op(d, sites, Cs, K, neighbors=nn)
    info['op_source'] = 'gram.npy (float32 radii), knn.npy (original float64 top-15 graph)'
    done.update(info, bytes=sum(f.stat().st_size for f in d.iterdir() if f.is_file() and f != done_path))
    part = d / 'DONE.part'
    part.write_text(json.dumps(done, default=str))
    part.replace(done_path)
    return dict(net=net, probe=probe, **info, seconds=time.time() - t0)


def embed_unit(net, probe, cfg, manifest=None):
    """One (network, probe): Grams under every rule, neighbour lists, meta, the joint operator.  Returns info."""
    import resource
    import numpy as np
    import torch
    t0 = time.time()
    d = Path(R) / 'embed' / net / probe
    stale = embed_valid(net, probe, manifest)
    if stale is None and not cfg.get('force'):
        if net in EXTRA and probe == 'c10up' and cfg.get('op', True):
            return op_pre_unit(net, cfg, manifest or read_manifest())
        return 'cached'
    d.mkdir(parents=True, exist_ok=True)
    # A recompute starts from an empty directory (DONE first), so nothing from an earlier generation, such as an old
    # operator, can sit beside new Grams; DONE is rewritten last.  Readers must take only directories with DONE.
    (d / 'DONE').unlink(missing_ok=True)
    for f in d.iterdir():
        if f.is_file():
            f.unlink()
    spec = NETS[net]
    pin = (manifest or {}).get(net, {}).get('weights')
    model, linfo = load(net, pin=pin)
    taps = Taps(net, model)
    x8, y, ids, pmeta = load_probe(probe)
    assert sha256_array(x8) == pmeta['sha256'], 'probe bytes differ from probes.json'
    N = len(x8)
    bs = int(cfg.get('batch', 100))
    info = dict(net=net, probe=probe, gpu=torch.cuda.get_device_name(), weights=linfo['weights'],
                load_s=time.time() - t0, replaced=stale)
    torch.cuda.reset_peak_memory_stats()

    def batches():
        for a in range(0, N, bs):
            yield a, normalize(torch.from_numpy(x8[a:a + bs]).cuda().float() / 255, linfo['mean'], linfo['std'])

    sites, heads, rules = taps.sites, taps.head_sites, taps.rules
    small = [(s, r) for s in sites for r in rules if not taps.is_big(s, r)] + [(h, 'head') for h in heads]
    big = [(s, BIG_RULE[taps.arch]) for s in sites if taps.is_big(s, BIG_RULE[taps.arch])]
    res = {}                 # (site, rule) -> (C float64 numpy, norms, knn, gap)

    def finish(key, X):
        C, nrm = gram64(X, chunk=int(cfg.get('chunk', 16384)))
        idx, gap = knn_and_gap(C)
        res[key] = (C.cpu().numpy(), nrm.cpu().numpy(), idx.cpu().numpy().astype(np.int16), gap.cpu().numpy())
        del C

    # pass 1: every small feature (class tokens, means, pools, heads) in one forward pass
    t1 = time.time()
    with torch.inference_mode():
        bufs = {}
        need = sorted({s for s, _ in small}, key=lambda s: (sites + heads).index(s))
        for a, x in batches():
            raw = taps.raw(x, need)
            for s, r in small:
                f = taps.feat(s, r if r != 'head' else 'primary', raw[s]).float()
                if (s, r) not in bufs:
                    bufs[(s, r)] = torch.empty((N, f.shape[1]), dtype=torch.float32, device='cuda')
                bufs[(s, r)][a:a + len(f)] = f
        for key in small:
            finish(key, bufs.pop(key))
        del bufs
    info['small_s'] = time.time() - t1

    # passes 2..: the flattened sites, grouped under a memory budget, each pass stopping at its last site
    t1 = time.time()
    free = torch.cuda.mem_get_info()[1]
    budget = float(cfg.get('budget_gb', 0.35 * free / 2 ** 30)) * 2 ** 30
    with torch.inference_mode():
        x1 = next(batches())[1][:1]
        dims = {s: int(taps.feat(s, r, taps.raw(x1, [s])[s]).shape[1]) for s, r in big}
    groups, cur, size = [], [], 0
    for s, r in big:
        b = dims[s] * N * 4
        if cur and size + b > budget:
            groups.append(cur); cur, size = [], 0
        cur.append((s, r)); size += b
    if cur:
        groups.append(cur)
    info['passes'] = [[s for s, _ in g] for g in groups]
    for g in groups:
        with torch.inference_mode():
            bufs = {key: torch.empty((N, dims[key[0]]), dtype=torch.float32, device='cuda') for key in g}
            for a, x in batches():
                raw = taps.raw(x, [s for s, _ in g])
                for s, r in g:
                    f = taps.feat(s, r, raw[s])
                    bufs[(s, r)][a:a + len(f)] = f
                del raw
            for key in g:
                finish(key, bufs.pop(key))
            del bufs
        torch.cuda.empty_cache()
    info['big_s'] = time.time() - t1
    info['peak_gpu_gb'] = torch.cuda.max_memory_allocated() / 2 ** 30
    info['dims'] = {s: dims[s] for s in dims}

    # write
    t1 = time.time()
    meta = dict(labels=y, ids=ids, sites=np.array(sites), head_sites=np.array(heads), rules=np.array(rules),
                probe_sha256=np.array(pmeta['sha256']), tap_sha256=np.array(tap_sha256()),
                tap_version=np.array(TAP_VERSION),
                weights_sha256=np.array(linfo['weights']['sha256']), endpoint=np.array(taps.endpoint))
    for r in rules:
        stack = [res[(s, r)] for s in sites]
        tag = '' if r == 'primary' else f'_{r}'
        np.save(d / f'gram{tag}.npy', np.stack([c for c, _, _, _ in stack]).astype(np.float32))
        np.save(d / f'knn{tag}.npy', np.stack([k for _, _, k, _ in stack]))
        meta['norms' if r == 'primary' else f'norms_{r}'] = np.stack([n for _, n, _, _ in stack])
        gaps = np.stack([g for _, _, _, g in stack])
        meta[f'gap15{tag}_median'] = np.median(gaps, 1)
        meta[f'gap15{tag}_p5'] = np.percentile(gaps, 5, 1)
        meta[f'ties15{tag}'] = (gaps < 1e-9).sum(1)
    if heads:
        stack = [res[(h, 'head')] for h in heads]
        np.save(d / 'gram_head.npy', np.stack([c for c, _, _, _ in stack]).astype(np.float32))
        np.save(d / 'knn_head.npy', np.stack([k for _, _, k, _ in stack]))
        meta['head_norms'] = np.stack([n for _, n, _, _ in stack])
    # early-site stability (pre/SPEC.md loader check 1, measured here on the full probe): centred norm of the primary
    # feature relative to its uncentred norm, and the 15th/16th neighbour gap (above)
    nrm = meta['norms']
    meta['cnorm_median'] = np.median(nrm, 1)
    info['stability'] = {s: dict(cnorm_median=float(meta['cnorm_median'][i]), gap15_median=float(meta['gap15_median'][i]),
                                 gap15_p5=float(meta['gap15_p5'][i]), ties=int(meta['ties15'][i]))
                         for i, s in enumerate(sites) if i < 3 or i == len(sites) - 1}
    np.savez(d / 'meta.npz', **meta)
    info['write_s'] = time.time() - t1

    # The joint operator of the head-free chain (knn15, relative site units, t = t*).
    if has_op(net, probe) and cfg.get('op', True):
        Cs = [res[(s, 'primary')][0] for s in sites]
        del res
        info.update(write_free_op(d, sites, Cs, int(cfg.get('K', 32))))
        del Cs
    info['bytes'] = sum(f.stat().st_size for f in d.iterdir() if f.is_file())
    info['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    info['seconds'] = time.time() - t0
    lost = [f for f in embed_files(net, has_op(net, probe)) if not (d / f).exists()]
    if lost:                                   # e.g. cfg op=False on a network that should have an operator
        info['incomplete'] = lost
        return info
    (d / 'DONE').write_text(json.dumps(info, default=str))
    return info


# ---------------------------------------------------------------- data unit

def data_unit(cfg):
    """Mirror files, both probes as uint8 arrays with SHA-256, the inval synsets and ids."""
    import io
    import numpy as np
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    t0 = time.time()
    pj = P / 'probes' / 'probes.json'
    if pj.exists() and not cfg.get('force'):
        return 'cached'
    (P / 'probes').mkdir(parents=True, exist_ok=True)
    (P / 'mirror').mkdir(parents=True, exist_ok=True)
    out = {}
    # mirror
    files = []
    for f in MIRROR['files']:
        dst = P / 'mirror' / Path(f).name
        if not dst.exists():
            p = hf_hub_download(MIRROR['repo'], f, repo_type='dataset', revision=MIRROR['revision'])
            dst.write_bytes(Path(p).read_bytes())
        files.append(dict(file=str(dst.relative_to(R)), sha256=sha256_file(dst), bytes=dst.stat().st_size))
    import pyarrow.parquet as pq
    labels = np.concatenate([pq.read_table(P / 'mirror' / Path(f).name, columns=['label'])['label'].to_numpy()
                             for f in MIRROR['files']])
    assert len(labels) == 50000 and np.bincount(labels, minlength=1000).min() == 50, len(labels)
    np.save(P / 'mirror' / 'labels.npy', labels)
    # c10up
    pz = np.load(Path(R) / 'probes.npz')
    idx = pz['c10_idx'].astype('<i8')
    assert sha256_array(idx) == VIEWER_IDX_SHA256, 'c10 probe ids differ from the viewer probe'
    x = torch.from_numpy(pz['c10_x']).float() / 255
    up = F.interpolate(x, size=(224, 224), mode='bicubic', align_corners=False, antialias=False).clamp(0, 1)
    x_up = (up * 255).round().to(torch.uint8).numpy()
    np.savez(P / 'probes' / 'c10up.npz', x=x_up, y=pz['c10_y'], ids=idx)
    out['c10up'] = dict(sha256=sha256_array(x_up), shape=list(x_up.shape), ids_sha256=sha256_array(idx),
                        ids='CIFAR-10 test indices (probes.npz c10_idx; equal to the viewer probe.npz idx by hash)',
                        recipe='probes.npz c10_x uint8 -> float/255 -> F.interpolate bicubic 32->224, align_corners=False, '
                               'antialias=False (float32, CPU) -> clamp [0,1] -> *255, torch.round (half to even) -> uint8',
                        classes=10, labels_sha256=sha256_array(pz['c10_y'].astype('<i8')))
    # inval
    from timm.data import ImageNetInfo
    inet = ImageNetInfo()
    rng = np.random.default_rng(0)
    syn = np.sort(rng.choice(1000, 40, replace=False))
    rows = np.concatenate([np.where(labels == c)[0] for c in syn])
    assert len(rows) == 2000
    from PIL import Image
    imgs, at = [], 0
    for f in MIRROR['files']:
        t = pq.read_table(P / 'mirror' / Path(f).name, columns=['image'])
        n = t.num_rows
        sel = rows[(rows >= at) & (rows < at + n)] - at
        col = t['image']
        for r in sel:
            b = col[int(r)].as_py()['bytes']
            im = Image.open(io.BytesIO(b)).convert('RGB')
            assert im.size == (256, 256), im.size
            imgs.append((r + at, np.asarray(im.crop((16, 16, 240, 240))).transpose(2, 0, 1)))
        at += n
    order = {r: i for i, r in enumerate(rows)}
    imgs.sort(key=lambda t: order[t[0]])
    xi = np.ascontiguousarray(np.stack([a for _, a in imgs]))
    yi = labels[rows].astype(np.int64)
    np.savez(P / 'probes' / 'inval.npz', x=xi, y=yi, ids=rows.astype(np.int64), synsets=syn.astype(np.int64))
    out['inval'] = dict(sha256=sha256_array(xi), shape=list(xi.shape), ids_sha256=sha256_array(rows.astype('<i8')),
                        ids='row index in the mirror validation split (row i = ILSVRC2012_val_{i+1:08d}); grouped by '
                            'synset in ascending class index, mirror order within a class',
                        recipe='40 class indices np.random.default_rng(0).choice(1000, 40, replace=False), sorted; all '
                               '50 validation images of each from the 256 px mirror; PIL decode, RGB, centre crop 224 '
                               '(box 16..240)',
                        synsets=[int(s) for s in syn], wnids=[inet.index_to_label_name(int(s)) for s in syn],
                        names=[inet.index_to_description(int(s)) for s in syn], classes=40,
                        labels_sha256=sha256_array(yi.astype('<i8')))
    out['mirror'] = dict(MIRROR, local=files, rows=50000)
    out['seconds'] = time.time() - t0
    pj.write_text(json.dumps(out, indent=1))
    return {k: (v if k != 'inval' else {kk: v[kk] for kk in ('sha256', 'shape', 'wnids')}) for k, v in out.items()}


# ---------------------------------------------------------------- loader checks 1 and 2

def _hub(repo, entry, **kw):
    import torch
    return torch.hub.load(repo, entry, trust_repo=True, skip_validation=True, **kw)


def _hook_blocks(blocks, store):
    hs = []
    for i, b in enumerate(blocks):
        hs.append(b.register_forward_hook(lambda m, inp, out, i=i: store.__setitem__(i, out)))
    return hs


def check_unit(net, cfg):
    import numpy as np
    import torch
    t0 = time.time()
    part = P / 'check' / f'{net}.json'
    if part.exists() and not cfg.get('force'):
        return json.loads(part.read_text())
    part.parent.mkdir(parents=True, exist_ok=True)
    spec = NETS[net]
    model, linfo = load(net)
    taps = Taps(net, model)
    x8 = np.load(P / 'probes' / 'inval.npz')['x'][:16]
    x = normalize(torch.from_numpy(x8).cuda().float() / 255, linfo['mean'], linfo['std'])
    row = dict(name=net, group=spec['group'], family=spec['family'], arch=spec['arch'], pipeline=spec['pipeline'],
               trained=spec['trained'], data=spec['data'],
               primary_rule='class token' if spec['arch'] == 'vit' else 'flattened activations', rules=taps.rules,
               feature_reference=spec['ref'][0] + ':' + spec['ref'][1] if spec.get('ref') else 'no feature reference',
               **{k: v for k, v in linfo.items() if k != 'name'})
    row['sites'], row['head_sites'], row['endpoint'] = taps.sites, taps.head_sites, taps.endpoint
    row['taps'], row['tokens'] = taps.describe(x[:1])
    sc = spec['score']
    row['score_published'] = dict(kind=sc['kind'], value=sc.get('published'), row=sc.get('row'))
    if sc.get('published') == 'tv':
        row['score_published'].update(value=float(linfo['published_meta']['acc@1']),
                                      row=f'torchvision {spec["id"]} {spec["weights"]} meta acc@1 '
                                          f'({"resize 232" if spec["weights"] == "IMAGENET1K_V2" else "resize 256"}, crop 224, bilinear)')
    if spec.get('note'):
        row['note'] = spec['note']
    c1 = {}
    with torch.inference_mode():
        r = taps.raw(x)
        m = model
        if spec['arch'] == 'resnet':
            lib = {}
            pool_mod = m.avgpool if hasattr(m, 'avgpool') else m.global_pool
            h = pool_mod.register_forward_hook(lambda mod, i, o: lib.__setitem__('pool', o.flatten(1)))
            logits = m(x)
            h.remove()
            c1['pool_vs_library_pool'] = rel(r['pool'], lib['pool'])
            if 'logits' in taps.head_sites:
                c1['head_vs_library_logits'] = rel(r['logits'], logits)
        elif spec['arch'] == 'vit':
            feats = m.forward_features(x)
            pre = m.forward_head(feats, pre_logits=True)
            c1['out_vs_library_prelogits'] = rel(r['out'][:, 0], pre)
            for hname in taps.head_sites:
                c1[f'{hname}_vs_library_output'] = rel(r[hname], m(x))
        else:
            feats = m.forward_features(x)
            pre = m.forward_head(feats, pre_logits=True)
            c1['out_vs_library_prelogits'] = rel(r['out'], pre)
            c1['head_vs_library_logits'] = rel(r['logits'], m(x))
        # batch independence: image 0 alone against image 0 in the batch of 16, every site and rule
        r1 = taps.raw(x[:1])
        worst = 0.0
        for s in taps.sites + taps.head_sites:
            for rule in (taps.rules if s in taps.sites else ['primary']):
                worst = max(worst, rel(taps.feat(s, rule, r1[s]), taps.feat(s, rule, r[s][:1])))
        c1['batch_independence'] = worst
    c1['pass'] = all(v < 1e-4 for v in c1.values() if isinstance(v, float))
    row['check1'] = c1
    if spec.get('ref'):
        try:
            row['check2'] = parity(net, spec, model, taps, x, r)
        except Exception as e:          # recorded and reported: a failed reference is investigated, not hidden
            import traceback
            row['check2'] = dict(reference=':'.join(spec['ref']), error=traceback.format_exc()[-1500:], **{'pass': False})
    else:
        row['check2'] = dict(reference='no feature reference')
    if spec['src'] == 'fb':
        row['authors_hub_code'] = hub_r50(spec, x, r)
    row['versions'] = versions()
    row['gpu'] = torch.cuda.get_device_name()
    row['seconds'] = time.time() - t0
    part.write_text(json.dumps(row, indent=1, default=str))
    return row


def hub_r50(spec, x, r):
    """Extra (not check 2): the authors' torch.hub model code with their weights against our `pool`."""
    import torch
    try:
        hm = _hub(*spec['hubref'])
        if hasattr(hm, 'fc'):
            hm.fc = torch.nn.Identity()
        hm = hm.cuda().eval()
        with torch.inference_mode():
            o = hm(x)
        o = o[0] if isinstance(o, (tuple, list)) else o
        return dict(hub=list(spec['hubref']), pool_rel=rel(r['pool'], o.flatten(1)))
    except Exception as e:      # recorded, not fatal: the hub code is an extra, not the loader check
        return dict(hub=list(spec['hubref']), error=repr(e)[:400])


def mae_to_hf(sd, target_keys):
    """The authors' MAE checkpoint (models_vit / models_mae key names) -> transformers ViTMAEModel keys, following the
    renames of transformers' convert_vit_mae_to_pytorch.py (qkv split into query / key / value), in whichever module
    naming the installed transformers uses (4.x `encoder.layer.i.attention.attention.query`, 5.x
    `layers.i.attention.q_proj`)."""
    v5 = any(k.startswith('layers.0.attention.q_proj') for k in target_keys)
    out = {}
    D = sd['cls_token'].shape[-1]
    ren = {'cls_token': 'embeddings.cls_token', 'pos_embed': 'embeddings.position_embeddings',
           'patch_embed.proj.weight': 'embeddings.patch_embeddings.projection.weight',
           'patch_embed.proj.bias': 'embeddings.patch_embeddings.projection.bias',
           'norm.weight': 'layernorm.weight', 'norm.bias': 'layernorm.bias'}
    if v5:
        qkv = ('attention.q_proj', 'attention.k_proj', 'attention.v_proj')
        sub = {'norm1': 'layernorm_before', 'norm2': 'layernorm_after', 'attn.proj': 'attention.o_proj',
               'mlp.fc1': 'mlp.fc1', 'mlp.fc2': 'mlp.fc2'}
        layer = 'layers.{}.'
    else:
        qkv = ('attention.attention.query', 'attention.attention.key', 'attention.attention.value')
        sub = {'norm1': 'layernorm_before', 'norm2': 'layernorm_after', 'attn.proj': 'attention.output.dense',
               'mlp.fc1': 'intermediate.dense', 'mlp.fc2': 'output.dense'}
        layer = 'encoder.layer.{}.'
    for k, v in sd.items():
        if k in ren:
            out[ren[k]] = v
        elif k.startswith('blocks.'):
            _, i, rest = k.split('.', 2)
            pre = layer.format(i)
            if rest.startswith('attn.qkv.'):
                kind = rest.rsplit('.', 1)[1]
                for j, nm in enumerate(qkv):
                    out[pre + f'{nm}.{kind}'] = v[j * D:(j + 1) * D]
                continue
            for a, b in sub.items():
                if rest.startswith(a + '.'):
                    out[pre + b + rest[len(a):]] = v
                    break
            else:
                raise KeyError(k)
    return out


def parity(net, spec, model, taps, x, r):
    import torch
    kind, entry = spec['ref']
    out = dict(reference=f'{kind}:{entry}', tolerance=1e-4)
    with torch.inference_mode():
        if kind == 'dino-hub':
            hm = _hub('facebookresearch/dino:main', entry).cuda().eval()
            st = {}
            hs = _hook_blocks(hm.blocks, st)
            cls = hm(x)
            for h in hs:
                h.remove()
            out['blocks_max'] = max(rel(r[f'b{i + 1}'], st[i]) for i in range(len(hm.blocks)))
            out['out_cls'] = rel(r['out'][:, 0], cls)
        elif kind == 'dinov2-hub':
            hm = _hub('facebookresearch/dinov2', entry).cuda().eval()
            D = model.pos_embed.shape[-1]
            grid = hm.interpolate_pos_encoding(torch.zeros(1, model.pos_embed.shape[1], D, device='cuda'), 224, 224)
            out['pos_grid'] = rel(model.pos_embed, grid)
            st = {}
            blocks = [b for c in hm.blocks for b in (c if isinstance(c, torch.nn.ModuleList) or type(c).__name__ == 'BlockChunk' else [c])]
            blocks = [b for b in blocks if not isinstance(b, torch.nn.Identity)]
            hs = _hook_blocks(blocks, st)
            ff = hm.forward_features(x)
            for h in hs:
                h.remove()
            out['out_cls'] = rel(r['out'][:, 0], ff['x_norm_clstoken'])
            out['out_patch'] = rel(r['out'][:, taps.npre:], ff['x_norm_patchtokens'])
            out['blocks_max'] = max(rel(r[f'b{i + 1}'], st[i]) for i in range(len(blocks)))
        elif kind == 'clip-openclip':
            import open_clip
            cm = open_clip.create_model(entry, pretrained='openai').cuda().eval()
            lnp = {}
            h = cm.visual.ln_post.register_forward_hook(lambda mod, i, o: lnp.__setitem__('o', o))
            proj = cm.encode_image(x)
            h.remove()
            o = lnp['o']
            o = o[:, 0] if o.dim() == 3 else o
            out['proj'] = rel(r['proj'], proj)
            out['out_cls'] = rel(r['out'][:, 0], o)
            out['open_clip_pretrained'] = 'openai'
        elif kind == 'mae-hf':
            # facebook/vit-mae-base holds the authors' *visualize* checkpoint (mae_visualize_vit_base.pth), a
            # different network from timm's .mae (= mae_pretrain_vit_base.pth, the published linear-probe weights);
            # checked 2026-12-03.  The reference is therefore transformers' ViTMAEModel code, configured from
            # facebook/vit-mae-base, with the authors' pretrain file downloaded from fbaipublicfiles.
            from huggingface_hub import HfApi
            from transformers import ViTMAEConfig, ViTMAEModel
            rev = HfApi().model_info(entry).sha
            hcfg = ViTMAEConfig.from_pretrained(entry, revision=rev, mask_ratio=0.0, layer_norm_eps=1e-6)
            hm = ViTMAEModel(hcfg)
            fpath = download(FB + 'mae/pretrain/mae_pretrain_vit_base.pth')
            sd = torch.load(fpath, map_location='cpu', weights_only=False)['model']
            same = {k: bool(torch.equal(v.cpu(), sd[k])) for k, v in model.state_dict().items() if k in sd}
            out['authors_file'] = dict(url=FB + 'mae/pretrain/mae_pretrain_vit_base.pth', sha256=sha256_file(fpath),
                                       timm_tensors_equal=sum(same.values()), timm_tensors=len(model.state_dict()),
                                       authors_only=sorted(set(sd) - set(model.state_dict())))
            res = hm.load_state_dict(mae_to_hf(sd, hm.state_dict().keys()), strict=True)
            hm = hm.cuda().eval()
            npatch = (224 // 16) ** 2
            noise = torch.arange(npatch, device='cuda', dtype=torch.float32).expand(len(x), -1)
            o = hm(pixel_values=x, noise=noise, output_hidden_states=True)
            assert torch.equal(o.ids_restore.cpu(), torch.arange(npatch).expand(len(x), -1)), 'patch order not kept'
            out['revision'] = rev
            out['out_cls'] = rel(r['out'][:, 0], o.last_hidden_state[:, 0])
            out['out_patch'] = rel(r['out'][:, 1:], o.last_hidden_state[:, 1:])
            out['blocks_max'] = max(rel(r[f'b{i + 1}'], o.hidden_states[i + 1]) for i in range(len(o.hidden_states) - 1))
    vals = [v for k, v in out.items() if isinstance(v, float) and k != 'tolerance']
    out['max'] = max(vals)
    out['pass'] = out['max'] < 1e-4
    return out


# ---------------------------------------------------------------- check 3: mirror accuracy

def acc_transform(spec, model, linfo):
    sc = spec['score']
    tf = sc['tf']
    if tf['kind'] == 'tv':
        import torchvision
        return torchvision.models.get_model_weights(spec['id'])[spec['weights']].transforms(), 'torchvision weights.transforms()'
    if tf['kind'] == 'timm':
        import timm.data
        cfg = timm.data.resolve_data_config({'crop_pct': tf['crop_pct'], 'input_size': (3, 224, 224)}, model=model)
        return timm.data.create_transform(**cfg), f'timm create_transform {cfg}'
    import torchvision.transforms as T
    interp = dict(bicubic=T.InterpolationMode.BICUBIC, bilinear=T.InterpolationMode.BILINEAR)[tf['interp']]
    return (T.Compose([T.Resize(tf['size'], interpolation=interp), T.CenterCrop(224), T.ToTensor(),
                       T.Normalize(*IMNET)]), f'Resize({tf["size"]}, {tf["interp"]}), CenterCrop(224), ImageNet mean/std')


class _Mirror:
    def __init__(self, tf):
        import pyarrow as pa
        import pyarrow.parquet as pq
        self.t = pa.concat_tables([pq.read_table(P / 'mirror' / Path(f).name) for f in MIRROR['files']])
        self.col = self.t['image']
        self.labels = self.t['label'].to_numpy()
        self.tf = tf

    def __len__(self):
        return self.t.num_rows

    def __getitem__(self, i):
        import io
        from PIL import Image
        im = Image.open(io.BytesIO(self.col[i].as_py()['bytes'])).convert('RGB')
        return self.tf(im), int(self.labels[i])


def acc_unit(net, cfg, manifest=None):
    import numpy as np
    import torch
    t0 = time.time()
    part = P / 'acc' / f'{net}.json'
    if part.exists() and not cfg.get('force'):
        return json.loads(part.read_text())
    part.parent.mkdir(parents=True, exist_ok=True)
    spec = NETS[net]
    sc = spec['score']
    pin = (manifest or {}).get(net, {}).get('weights')
    model, linfo = load(net, pin=pin)
    tf, tf_desc = acc_transform(spec, model, linfo)
    out = dict(name=net, kind=sc['kind'], transform=tf_desc, published=sc.get('published'), row=sc.get('row'))
    heads = {}
    if sc['kind'] == 'linear':
        ck = torch.load(download(sc['head_url']), map_location='cpu', weights_only=False)
        sd = ck.get('state_dict', ck)
        sd = {k.replace('module.', '', 1): v for k, v in sd.items()}
        out['head_keys'] = {k: list(v.shape) for k, v in sd.items()}
        out['head_sha256'] = sha256_file(download(sc['head_url']))
        lin = torch.nn.Linear(sd['linear.weight'].shape[1], sd['linear.weight'].shape[0])
        lin.load_state_dict({'weight': sd['linear.weight'], 'bias': sd['linear.bias']})
        heads['lin'] = lin.cuda().eval()
        if any(k.startswith('bn.') for k in sd):
            raise RuntimeError(f'{net}: linear head with batch norm is not handled: {list(sd)}')
    ds = _Mirror(tf)
    n = int(cfg.get('limit', len(ds)))
    sub = torch.utils.data.Subset(ds, range(n))
    dl = torch.utils.data.DataLoader(sub, batch_size=250, num_workers=int(cfg.get('workers', 7)), pin_memory=True)
    correct, correct5, alt, seen = 0, 0, 0, 0
    t1 = time.time()
    with torch.inference_mode():
        for xb, yb in dl:
            xb, yb = xb.cuda(non_blocking=True), yb.cuda(non_blocking=True)
            if sc['kind'] == 'own':
                logits = model(xb)
            elif spec['arch'] == 'resnet':
                logits = heads['lin'](model(xb))            # model.fc is Identity: `pool`
            else:                                            # DINO eval_linear.py, n_last_blocks=1, avgpool_patchtokens
                tok = model.forward_features(xb)             # normed tokens of the last block
                cls, pm = tok[:, 0], tok[:, 1:].mean(1)
                feat = torch.cat((cls.unsqueeze(-1), pm.unsqueeze(-1)), dim=-1).reshape(len(tok), -1)
                logits = heads['lin'](feat)
                alt += int((heads['lin'](torch.cat([cls, pm], 1)).argmax(1) == yb).sum())   # diagnostic only
            correct += int((logits.argmax(1) == yb).sum())
            correct5 += int((logits.topk(5, 1).indices == yb[:, None]).any(1).sum())
            seen += len(yb)
    out.update(images=seen, top1=100 * correct / seen, top5=100 * correct5 / seen, label='ImageNet-1k validation, 256 px mirror',
               forward_s=time.time() - t1, gpu=torch.cuda.get_device_name())
    if alt:
        out['top1_concat_order_diagnostic'] = 100 * alt / seen
    if sc.get('published') is not None and sc['published'] != 'tv':
        out['gap'] = out['top1'] - sc['published']
    elif sc.get('published') == 'tv':
        out['published'] = float(linfo['published_meta']['acc@1'])
        out['gap'] = out['top1'] - out['published']
    if 'gap' in out:
        out['investigate'] = abs(out['gap']) > 1.0
    out['seconds'] = time.time() - t0
    part.write_text(json.dumps(out, indent=1))
    return out


def merge_manifest(kind):
    """Fold pre/check/*.json or pre/acc/*.json into /results/pre_manifest.json."""
    mp = Path(R) / 'pre_manifest.json'
    man = json.loads(mp.read_text()) if mp.exists() else dict(networks={})
    for f in sorted((P / kind).glob('*.json')):
        d = json.loads(f.read_text())
        row = man['networks'].setdefault(d['name'], {})
        if kind == 'check':
            keep = {k: row[k] for k in ('score_measured',) if k in row}
            row.clear(); row.update(d); row.update(keep)
        else:
            row['score_measured'] = d
    pj = P / 'probes' / 'probes.json'
    if pj.exists():
        man['probes'] = {k: v for k, v in json.loads(pj.read_text()).items() if k in PROBES}
    man['spec'] = 'pre/SPEC.md (DepthEmbedding)'
    man['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
    mp.write_text(json.dumps(man, indent=1, default=str))
    return man


def read_manifest():
    mp = Path(R) / 'pre_manifest.json'
    return json.loads(mp.read_text())['networks'] if mp.exists() else {}
