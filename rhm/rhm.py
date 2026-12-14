"""Random Hierarchy Model (Cagnetta et al., arXiv:2307.02129): data with its latent tree, the authors' CNN, training.

The grammar's rules and the network come from the authors' code (rhm/upstream/hierarchy-learning, commit 5f27e8e):
`sample_hierarchical_rules` and `models.cnn.CNN`.  Their sampler returns only (x, y), so the sampler here walks the
same rules top-down and keeps every level's string; `test_rhm.py` checks that it generates exactly their data set.

Indexing.  depth 0 = the class (one symbol), depth L = the input (s^L symbols).  "height" h = L - depth, so height 0 is
the input string and height L the class.  z[depth] is an (N, s^depth) array of symbols; rules[depth] an (N, s^depth)
array of which of the m productions each depth-`depth` symbol used (depth < L).
"""
from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import numpy as np
import torch

UP = Path(__file__).resolve().parent / 'upstream' / 'hierarchy-learning'
if str(UP) not in sys.path:
    sys.path.insert(0, str(UP))
from datasets.hierarchical import sample_hierarchical_rules  # noqa: E402
from models.cnn import CNN, NonOverlappingConv1d  # noqa: E402
from models.fcn import FCN, Linear1d  # noqa: E402


# ------------------------------------------------------------------ grammar

class Grammar:
    def __init__(self, v=8, m=8, L=3, nc=8, s=2, seed=0):
        self.v, self.m, self.L, self.nc, self.s, self.seed = v, m, L, nc, s, seed
        paths, tuples = sample_hierarchical_rules(v, L, m, nc, s, seed=seed)
        self.tuples = [t.numpy() for t in tuples]                    # tuples[d]: (n symbols used at depth d, m, s)
        self.row = []                                                # row[d][symbol] -> row of tuples[d]
        for d in range(L):
            used = list(set([i.item() for i in paths[d].flatten()]))   # the authors' construction, so the same order
            assert len(used) == len(self.tuples[d])
            r = np.full(max(v, nc), -1)
            r[used] = np.arange(len(used))
            self.row.append(r)
        self.pmax = nc * m ** ((s ** L - 1) // (s - 1))
        self.pstar = nc * m ** L                                     # the paper's sample complexity n_c m^L

    def expand(self, y, rules):
        """Strings at every depth from classes y (N,) and rules[d] (N, s^d)."""
        z = [np.asarray(y)[:, None]]
        for d in range(self.L):
            rows = self.row[d][z[d]]
            assert (rows >= 0).all()
            z.append(self.tuples[d][rows, rules[d]].reshape(len(y), -1))
        return z

    def sample(self, n, rng, unique=True, exclude=None):
        """n derivations drawn uniformly (without replacement when `unique`); `exclude`: set of keys to avoid."""
        ys, rs, keys = [], [[] for _ in range(self.L)], set() if exclude is None else set(exclude)
        got = 0
        while got < n:
            b = max(2 * (n - got), 64)
            y = rng.integers(self.nc, size=b)
            r = [rng.integers(self.m, size=(b, self.s ** d)) for d in range(self.L)]
            keep = np.ones(b, bool)
            if unique:
                for i, k in enumerate(self.keys(y, r)):
                    if k in keys:
                        keep[i] = False
                    else:
                        keys.add(k)
            idx = np.flatnonzero(keep)[: n - got]
            ys.append(y[idx])
            for d in range(self.L):
                rs[d].append(r[d][idx])
            got += len(idx)
        y = np.concatenate(ys); r = [np.concatenate(x) for x in rs]
        return dict(y=y, rules=r, z=self.expand(y, r))

    def keys(self, y, rules):
        flat = np.concatenate([np.asarray(y)[:, None]] + list(rules), 1).astype(np.uint8)
        return [row.tobytes() for row in flat]

    def exchange(self, data, depth, rng):
        """The paper's P_l: every depth-`depth` symbol's production replaced by one of its other m - 1 productions
        (a synonym); everything above is kept and everything below is derived afresh (new symbols need new rules)."""
        rules = [r.copy() for r in data['rules']]
        rules[depth] = (rules[depth] + rng.integers(1, self.m, size=rules[depth].shape)) % self.m
        for d in range(depth + 1, self.L):
            rules[d] = rng.integers(self.m, size=rules[d].shape)
        return dict(y=data['y'], rules=rules, z=self.expand(data['y'], rules))

    def nested(self, branching, rng):
        """A probe set that is a balanced subtree of derivations.  branching = (b_0, ..., b_{L-1}): every class gets
        b_0 distinct depth-1 strings, each of those b_1 distinct depth-2 strings, ..., each depth-(L-1) string b_{L-1}
        distinct inputs.  Returns the data plus gid[depth] (N,): which depth-`depth` string each input descends from
        (gid[0] = class; gid[L] = arange)."""
        assert len(branching) == self.L
        y = np.arange(self.nc)
        rules, gid = [], [np.arange(self.nc)]
        for d, b in enumerate(branching):
            width = self.s ** d
            assert b <= self.m ** width
            new = np.empty((len(y) * b, width), int)
            for i in range(len(y)):
                seen = set()
                while len(seen) < b:
                    seen.add(tuple(rng.integers(self.m, size=width)))
                new[i * b:(i + 1) * b] = sorted(seen)
            y = np.repeat(y, b)
            rules = [np.repeat(r, b, 0) for r in rules] + [new]
            gid = [np.repeat(g, b) for g in gid] + [np.arange(len(y))]
        out = dict(y=y, rules=rules, z=self.expand(y, rules), gid=gid)
        for d in range(self.L + 1):          # same group <=> same string, and distinct groups differ
            _, inv = np.unique(out['z'][d], axis=0, return_inverse=True)
            assert len(np.unique(inv)) == len(np.unique(gid[d])) and len(set(zip(inv.ravel(), gid[d]))) == len(np.unique(inv))
        return out

    def strings_gid(self, data):
        """gid[depth] for any data: inputs grouped by their full depth-`depth` string."""
        return [np.unique(z, axis=0, return_inverse=True)[1].ravel() for z in data['z']]

    def encode(self, z_input):
        """One-hot over v channels with the authors' whitening branch: entries 1 and -(v-1)^-1/2 (their code; this is
        not exactly zero mean and unit variance over channels, which is what the paper's text says)."""
        x = torch.nn.functional.one_hot(torch.as_tensor(z_input).long(), self.v).float().permute(0, 2, 1)
        a = (self.v - 1) ** -.5
        return x * (1 + a) - a


# ------------------------------------------------------------------ network

def fast_conv(self, x):
    """The authors' NonOverlappingConv1d.forward as a strided convolution: same parameters, same function, without
    their (batch, out, in, space, patch) intermediate (16 GiB at width 256, L = 4, batch 8192)."""
    y = torch.nn.functional.conv1d(x, self.weight[:, :, 0, :], stride=self.patch_size) / self.input_channels ** .5
    return y if self.bias is None else y + self.bias * 0.1


def fast_linear(self, x):
    """The authors' Linear1d forward without the (batch, out, in) intermediate."""
    y = torch.nn.functional.linear(x, self.weight) / self.input_channels ** .5
    return y if self.bias is None else y + self.bias * 0.1


def n_layers(cfg: dict):
    """Hidden layers: L for the tailored CNN; cfg['depth'] for the fully-connected network (paper Fig. 13: depth 6 > L)."""
    return cfg.get('depth') or cfg['L']


def make_net(g: Grammar, width: int, seed: int, bias=True, fast=True, arch='cnn', depth=None):
    """arch 'cnn': the authors' CNN tailored to the tree (patch s, stride s, L layers).  arch 'fcn': their
    fully-connected network on the flattened input, `depth` hidden layers, no locality or weight sharing."""
    torch.manual_seed(seed)
    if arch == 'fcn':
        net = FCN(input_channels=g.v * g.s ** g.L, h=width, out_dim=g.nc, num_layers=depth or g.L, bias=bias)
    else:
        assert arch == 'cnn' and depth in (None, g.L)
        net = CNN(input_channels=g.v, h=width, out_dim=g.nc, num_layers=g.L, patch_size=g.s, bias=bias)
    if fast:
        for mod in net.modules():
            if isinstance(mod, NonOverlappingConv1d):
                mod.forward = types.MethodType(fast_conv, mod)
            elif isinstance(mod, Linear1d):
                mod.forward = types.MethodType(fast_linear, mod)
    return net


@torch.no_grad()
def activations(net, x, batch=4096):
    """Flattened activations at every site: the input, each ReLU output, the logits.  List of (N, D_site) float32."""
    outs = None
    for i in range(0, len(x), batch):
        h = x[i:i + batch]
        cur = [h.flatten(1)]
        if isinstance(net, FCN):
            h = h.flatten(1)
        for j, layer in enumerate(net.hier):          # conv, relu, then Sequential(conv, relu) blocks
            h = layer(h)
            if j != 0:                                 # skip the first conv's pre-activation
                cur.append(h.flatten(1))
        cur.append((h.mean(-1) if h.dim() == 3 else h) @ net.beta / net.beta.size(0))
        outs = [[c.float().cpu()] for c in cur] if outs is None else [o + [c.float().cpu()] for o, c in zip(outs, cur)]
    return [torch.cat(o) for o in outs]


def site_names(L):
    return ['input'] + [f'layer {k}' for k in range(1, L + 1)] + ['logits']


@torch.no_grad()
def sensitivity(net, g: Grammar, data, rng, device):
    """S[site, depth] = <|f(x) - f(P_depth x)|^2> / <|f(x) - f(y)|^2> (the paper's Eq. 8).  P_depth gives every
    depth-`depth` symbol one of its OTHER m - 1 productions (the authors' code permutes, which can leave some
    unchanged); the denominator is the exact mean over all pairs of the set, 2 * total variance.  nan where it is 0."""
    base = activations(net, g.encode(data['z'][-1]).to(device))
    den = [2 * float(((a - a.mean(0)) ** 2).sum(1).mean()) for a in base]
    out = np.zeros((len(base), g.L))
    for d in range(g.L):
        ex = activations(net, g.encode(g.exchange(data, d, rng)['z'][-1]).to(device))
        out[:, d] = [float(((a - b) ** 2).sum(1).mean()) / dn if dn > 0 else float('nan') for a, b, dn in zip(base, ex, den)]
    return out


@torch.no_grad()
def evaluate(net, x, y, batch=8192):
    loss = err = 0.0
    for i in range(0, len(x), batch):
        o = net(x[i:i + batch])
        loss += float(torch.nn.functional.cross_entropy(o, y[i:i + batch], reduction='sum'))
        err += float((o.argmax(1) != y[i:i + batch]).sum())
    return loss / len(x), err / len(x)


def checkpoint_steps(max_steps, per_octave=2):
    s = {0, max_steps}
    j = 0
    while 2 ** (j / per_octave) < max_steps:
        s.add(int(round(2 ** (j / per_octave)))); j += 1
    return sorted(s)


def train(cfg: dict, device='cuda', log=print):
    """One network.  cfg: v, m, L, nc, s, seed (grammar and network), P, width; optional epochs, lr, batch.

    The paper's protocol (App. A): SGD, batch 128, learning rate 0.1 (times width, as in the authors' code, whose
    output is divided by the width) on a cosine schedule to 0.01 over 100 epochs, stop when the training loss reaches
    1e-3.  Momentum 0.9 and the 5e-4 mean-square penalty are the authors' code defaults; with that penalty the loss
    levels off near 2e-3 (pilot), so training also stops once the network interpolates and the loss has fallen under
    5% in ten epochs ('plateau'), or at the epoch cap.  Returns a dict with the
    training curve, the saved checkpoints (state dicts) and the sensitivity at every checkpoint.
    """
    g = Grammar(cfg['v'], cfg['m'], cfg['L'], cfg['nc'], cfg['s'], seed=cfg['seed'])
    rng = np.random.default_rng(1000 + cfg['seed'])
    P = int(cfg['P'])
    assert P <= 0.8 * g.pmax, 'leave a fifth of the data for the test set'
    tr = g.sample(P, rng)
    n_te = int(min(g.pmax - P, 20000))
    te = g.sample(n_te, rng, exclude=g.keys(tr['y'], tr['rules']))
    n_s = int(min(n_te, 1000))
    sens_data = dict(y=te['y'][:n_s], rules=[r[:n_s] for r in te['rules']], z=[z[:n_s] for z in te['z']])
    xtr, ytr = g.encode(tr['z'][-1]).to(device), torch.as_tensor(tr['y']).to(device)
    xte, yte = g.encode(te['z'][-1]).to(device), torch.as_tensor(te['y']).to(device)

    width = cfg['width']
    net = make_net(g, width, seed=cfg['seed'], bias=cfg.get('bias', True), arch=cfg.get('arch', 'cnn'), depth=cfg.get('depth')).to(device)
    lr0 = cfg.get('lr', 0.1) * width
    bs = min(cfg.get('batch', 128), P)
    spe = math.ceil(P / bs)
    epochs = cfg.get('epochs', 150)     # past the 100-epoch schedule the loss only creeps (pilot: 2.6e-3 at 250 for P = P0)
    opt = torch.optim.SGD(net.parameters(), lr=lr0, momentum=cfg.get('momentum', 0.9))
    wd = cfg.get('weight_decay', 5e-4)
    ck_steps = set(checkpoint_steps(epochs * spe, cfg.get('per_octave', 2)))
    save = cfg.get('save', True)

    curve, ckpts = [], {}
    srng = np.random.default_rng(2000 + cfg['seed'])

    def record(step, train_loss, keep=True):
        net.eval()
        te_loss, te_err = evaluate(net, xte, yte)
        tr_loss, tr_err = evaluate(net, xtr, ytr)
        S = sensitivity(net, g, sens_data, np.random.default_rng(3000 + cfg['seed']), device)
        curve.append(dict(step=step, epoch=step / spe, train_loss=tr_loss, train_err=tr_err, test_loss=te_loss,
                          test_err=te_err, run_loss=train_loss, sens=S.tolist()))
        if save and keep:
            ckpts[step] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        net.train()
        return tr_loss

    step, stop, ends = 0, None, []
    record(0, float('nan'))
    for ep in range(epochs):
        lr = lr0 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(ep, 100) / 100)))     # 0.1 -> 0.01 over 100 epochs
        for gp in opt.param_groups:
            gp['lr'] = lr
        perm = torch.as_tensor(srng.permutation(P), device=device)
        run = 0.0
        for b in range(spe):
            idx = perm[b * bs:(b + 1) * bs]
            loss = torch.nn.functional.cross_entropy(net(xtr[idx]), ytr[idx])
            run += float(loss)
            if wd:
                loss = loss + wd * sum(p.pow(2).mean() for p in net.parameters())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step in ck_steps and b != spe - 1:
                record(step, run / (b + 1))
        if not math.isfinite(run):
            raise FloatingPointError('training loss is not finite')
        if step in ck_steps or ep % 5 == 4 or run / spe < 1.2e-3:
            full = record(step, run / spe, keep=step in ck_steps)
            ends.append((ep, full, curve[-1]['train_err']))
            old = [l for e, l, _ in ends if e <= ep - 10]
            if full < 1e-3:
                stop = 'loss'                    # the paper's criterion
            elif ep >= 30 and curve[-1]['train_err'] == 0 and old and old[-1] <= 1.05 * full:
                stop = 'plateau'                 # interpolating, and under 5% lower loss than ten epochs ago
        if stop:
            break
    if curve[-1]['step'] != step:
        record(step, run / spe)
    if save and step not in ckpts:
        ckpts[step] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    log(f"{cfg}: {step} steps, train loss {curve[-1]['train_loss']:.2e}, test err {curve[-1]['test_err']:.3f}")
    return dict(cfg=cfg, P=P, pstar=g.pstar, pmax=g.pmax, steps_per_epoch=spe, curve=curve, ckpts=ckpts,
                converged=bool(stop), stop=stop or 'cap', sites=site_names(n_layers(cfg)))
