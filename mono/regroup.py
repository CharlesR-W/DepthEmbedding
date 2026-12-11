"""How much of each layer's arrangement of images do the two ends predict?

For each case and each site, regress the ranks of that site's sampled pairwise dissimilarities
(`progress/dissimilarities` in arrays.npz, pairs in `progress/pairs`) on the ranks of the stem's and the logits'
dissimilarities for the same pairs, by ordinary least squares with an intercept, and report R^2: the share of the
variance of the layer's ranks that a weighted sum of the two ends' ranks reproduces.

References, computed the same way:
- `blend`: a synthetic layer whose dissimilarities are the average of the stem's and the logits' (the 50/50 mix of
  the page's toy chain). A layer that is a blend of its two ends scores close to 1.
- `blends`: the same for every mix (1 - w) * stem + w * logits, w = 0, 0.01, ..., 1; `blend_lowest` is the smallest
  R^2 over that family, the reference the page draws.
- `either_side`: the layer regressed on the two sites next to it in the chain (stem .. logits), showing what R^2
  looks like when the predictors do share the layer's structure.
- `ends_pixels_labels`: the two ends plus the pixels and the class labels (1 for pairs of different classes) as extra
  predictors.

Neighbours: for each image, the share of its 15 nearest neighbours at a site (`progress/neighbours`) that are among
neither its 15 nearest at the stem nor its 15 nearest at the logits, averaged over images; and the same with the
two sites either side as the reference.

R^2 is an in-sample fit (three coefficients on 65,536 pairs). The fit is linear in ranks; a nonlinear function of the ends might predict more (untested). No interval is estimated.

uv run --with numpy --with scipy python -m mono.regroup            # writes data/mono/<case>/regroup.json
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/mono"
CASES = ("cifar", "inval", "c10up")
K_NN = 15


def r2(y, predictors):
    x = np.column_stack([np.ones(len(y)), *predictors])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    centred = y - y.mean()
    return float(1 - resid @ resid / (centred @ centred)), [float(b) for b in beta]


def neither_share(nb, *refs):
    n = nb.shape[0]
    out = np.empty(n)
    for i in range(n):
        known = set()
        for ref in refs:
            known.update(ref[i].tolist())
        out[i] = sum(1 for j in nb[i].tolist() if j not in known) / nb.shape[1]
    return float(out.mean())


def run(case):
    z = np.load(DATA / case / "arrays.npz")
    summary = json.loads((DATA / case / "summary.json").read_text())
    sites = summary["progress"]["sites"]
    diss, pairs, nbrs = z["progress/dissimilarities"], z["progress/pairs"], z["progress/neighbours"]
    labels = z["true_labels"]
    assert diss.shape == (len(sites), pairs.shape[1]) and nbrs.shape[0] == len(sites) and nbrs.shape[2] == K_NN
    ranks = [rankdata(d) for d in diss]
    i_pix, i_stem, i_logits = sites.index("pixels"), sites.index("stem"), sites.index("logits")
    label_rank = rankdata((labels[pairs[0]] != labels[pairs[1]]).astype(float))
    ends = [ranks[i_stem], ranks[i_logits]]
    rows = []
    for i, name in enumerate(sites):
        row = dict(site=name)
        row["ends"], row["ends_coefficients"] = r2(ranks[i], ends)
        row["ends_pixels_labels"], _ = r2(ranks[i], ends + [ranks[i_pix], label_rank])
        row["neither_end_neighbours"] = neither_share(nbrs[i], nbrs[i_stem], nbrs[i_logits])
        if i_stem < i < i_logits:
            row["either_side"], _ = r2(ranks[i], [ranks[i - 1], ranks[i + 1]])
            row["neither_side_neighbours"] = neither_share(nbrs[i], nbrs[i - 1], nbrs[i + 1])
        rows.append(row)
    blend, _ = r2(rankdata(0.5 * diss[i_stem] + 0.5 * diss[i_logits]), ends)
    mixes = np.round(np.arange(101) / 100, 2)
    blends = [r2(rankdata((1 - w) * diss[i_stem] + w * diss[i_logits]), ends)[0] for w in mixes]
    inner = [r for r in rows if r["site"] not in ("pixels", "stem", "logits")]
    low = min(inner, key=lambda r: r["ends"])
    return dict(case=case, sites=sites, pairs=int(pairs.shape[1]), images=int(nbrs.shape[1]), k_nn=K_NN,
                blend=blend, blend_mixes=mixes.tolist(), blends=blends, blend_lowest=min(blends), rows=rows,
                lowest=dict(site=low["site"], ends=low["ends"], neither_end_neighbours=low["neither_end_neighbours"]),
                definition=__doc__.split("\n\n")[1].replace("\n", " "))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    index_path = DATA / "index.json"
    index = json.loads(index_path.read_text())
    for case in CASES:
        out = run(case)
        path = DATA / case / "regroup.json"
        path.write_text(json.dumps(out, indent=1) + "\n")
        index["sha256"][f"{case}/regroup.json"] = digest(path)
        low = out["lowest"]
        print(f"{case}: blend R2 {out['blend']:.3f} (lowest mix {out['blend_lowest']:.3f}); lowest {low['site']} R2 {low['ends']:.3f}, "
              f"neighbours at neither end {low['neither_end_neighbours']:.3f}")
    index_path.write_text(json.dumps(index, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
