"""How much each embedding changes through depth: projector distance between a network's own stem and b9 slices.
`python cms/depth_change_fig.py compute` recomputes cms/out/depth_change.json from the stored embeddings; without it the figure is redrawn from the json."""
import json, sys
import numpy as np
sys.path.insert(0, 'cms')
import lib, figs
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

NETS = ['c10-s0', 'c10-s1', 'in32-s0', 'c100-s0', 'svhn-s0', 'init-s0']
CONS = [('own layer eigvecs (no coupling)', "each layer's own\n16 eigenvectors\n(no coupling)"),
        ('supra t*', "supra-Laplacian\nat $t = t^*$\n(the talk)"),
        ('chain literal', "transfer chain,\nadjacent layers,\nlink $M_l$"),
        ('chain symmetric', "transfer chain,\nadjacent layers,\nlink $M_{l+1}^{1/2}M_l^{1/2}$"),
        ('all-pairs global', "transfer chain,\nall pairs of layers,\none variance budget"),
        ('all-pairs local', "transfer chain,\nall pairs of layers,\nstandardised per layer")]


def depth_change():
    e0 = np.load('cms/out/e0.npz'); e3 = np.load('cms/out/e3.npz')
    pd = lambda a, b: float(lib.proj_dist(lib.layer_unit(a[None]), lib.layer_unit(b[None]))[0])
    out, frames = {}, {}
    for i, n in enumerate(NETS):
        ch = np.load(f'cms/out/chain_{n}.npz'); _, vec = lib.eigs(n)
        own = np.stack([vec[l][:, 1:17] for l in range(10)])
        cons = {'own layer eigvecs (no coupling)': own, 'supra t*': e0[f'{n}__vecs'], 'chain literal': e3['a__frames'][i],
                'chain symmetric': e3['b__frames'][i], 'all-pairs global': ch['F_global'], 'all-pairs local': ch['X_local']}
        out[n] = {}
        for k, F in cons.items():
            adj = [pd(F[l], F[l + 1]) for l in range(9)]      # layer l against layer l+1, one value per link
            vo = [pd(F[l], own[l]) for l in range(10)]
            out[n][k] = dict(stem_vs_b9=pd(F[0], F[9]), adjacent_mean=float(np.mean(adj)), adjacent=adj,
                             vs_own_mean=float(np.mean(vo)), vs_own=vo)
            frames.setdefault(k, {})[n] = F
    # D_l from the reference network, per construction, with the talk's shuffled control (lib.dist_curves)
    out['vs_ref'] = {k: {m: [float(x) for x in v] for m, v in lib.dist_curves(fr).items()} for k, fr in frames.items()}
    json.dump(out, open('cms/out/depth_change.json', 'w'), indent=1)
    return out


if __name__ == '__main__':
    r = depth_change() if 'compute' in sys.argv else json.load(open('cms/out/depth_change.json'))
    fig, ax = plt.subplots(figsize=(13, 5.6), dpi=125)
    x = np.arange(len(CONS))
    for n in NETS:
        ax.plot(x, [r[n][k]['stem_vs_b9'] for k, _ in CONS], '-o', color=figs.COL[n], lw=1.8, ms=6, label=figs.NAME[n])
    ax.set_xticks(x); ax.set_xticklabels([lab for _, lab in CONS], fontsize=10)
    ax.set_ylim(0, 1.02); ax.grid(alpha=.3)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.set_ylabel("spectral projector distance between a network's\nown stem slice and its own b9 slice\n"
                  r"$D = |P_{stem}-P_{b9}|_F^2\,/\,(|P_{stem}|_F^2+|P_{b9}|_F^2)$", fontsize=10.5)
    ax.set_title("How much each K = 16 embedding changes between the first and last trunk layer\n"
                 "(0 = the same 16-dimensional subspace at stem and b9, i.e. a static embedding; left column = the layers taken separately)",
                 fontsize=12)
    ax.legend(frameon=False, ncol=6, loc='upper center', bbox_to_anchor=(.5, -.26), fontsize=10)
    fig.tight_layout(); fig.savefig('cms/out/depth_change.png'); print('ok')
