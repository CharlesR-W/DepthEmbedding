"""Report `neighbour-overlap`: does a soft cutoff change neighbour overlap between networks?

The archived pages x1-data, ae-objective and pre-pipelines compare networks by hard 15-nearest-neighbour overlap of the
activations (no embedding).  nbc/ recomputes that statistic with soft neighbour weights (the Bhattacharyya coefficient of two
neighbour distributions) on the six ResNet-20s of the talk, at three neighbourhood sizes and three probe sizes.

Every number is read from nbc/out/summary.json (written by `nbc/run.py summary`); the one exception is the number of probe
images per class, read from the labels in nbc/out/scores.npz.  Nothing is typed here.

    uv run --with numpy python site/xsite/gen_rep_neighbour-overlap.py            # fragment, facts, card
    uv run --with numpy python site/xsite/gen_rep_neighbour-overlap.py --check    # exit 1 if any of the three is out of date
"""
from __future__ import annotations

import argparse
import hashlib
import html as H
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rep  # noqa: E402
from rep import COL, C, L, T, f1, formula, rnd, sub, svg  # noqa: E402

ROOT = rep.ROOT
ENTRY, PRE = "neighbour-overlap", "rn"
TITLE = "Does a soft cutoff change neighbour overlap between networks?"
PAGE = ROOT / f"site/content/experiments/{ENTRY}.html"
OUT_FACTS = ROOT / f"site/assets/x/{ENTRY}.facts.json"
OUT_CARD = ROOT / f"site/assets/x/{ENTRY}.json"
GH = "https://github.com/CharlesR-W/DepthEmbedding/blob/talk-tab/"
SRC = {"summary": ROOT / "nbc/out/summary.json", "scores": ROOT / "nbc/out/scores.npz"}
D = json.loads(SRC["summary"].read_text())
LABELS = np.load(SRC["scores"])["labels"]
F = rep.Facts(ENTRY)
tok, ft = F.tok, F.t

# ---------------------------------------------------------------- networks, layers, rules
NETS = D["nets"]
assert NETS == ["c10-s0", "c10-s1", "in32-s0", "c100-s0", "svhn-s0", "init-s0"], NETS
REF, SEED, C100 = "c10-s0", "c10-s1", "c100-s0"
NL = {"c10-s0": "reference (CIFAR-10)", "c10-s1": "second seed", "in32-s0": "ImageNet 32 × 32", "c100-s0": "CIFAR-100",
      "svhn-s0": "SVHN", "init-s0": "untrained"}
SITES = D["sites"]
assert SITES == ["stem"] + [f"b{i}" for i in range(1, 10)] + ["pool", "logits"], SITES
NLAY = len(SITES)
LNAME = [str(i + 1) for i in range(10)] + ["pooled", "logits"]          # the site's layer axis (rep.ax_layer)
SCALES = D["scales"]
assert SCALES == [15, 50, 150] and D["rules"] == ["hard", "row", "glob"]
S0 = SCALES[0]
RN = {"hard": "hard", "row": "soft, one width per image", "glob": "soft, one width per layer"}
RC = {"hard": COL["default"], "row": "var(--x-set-in32)", "glob": "var(--x-set-c100c)"}
SC = {15: COL["default"], 50: "var(--x-set-c100c)", 150: "var(--x-set-svhn)"}
PAIRS = [(a, b) for a in range(len(NETS)) for b in range(a + 1, len(NETS))]       # the 15 unordered pairs
SUBM = sorted((int(m) for m in D["sub"]["hard15"]), reverse=True)                 # [1000, 500]
NFULL = D["N"]
SHOW_L = [0, 9, 11]                                                               # layers 1, 10 and logits
# (N, s) points with an overlap for the seed pair, in order of s / N: full set at every s, subsets at s = 15 and 50
FRAC = sorted([(NFULL, s) for s in SCALES] + [(m, s) for m in SUBM for s in (15, 50)], key=lambda p: p[1] / p[0])
BRK = FRAC.index((NFULL, 50))                                                     # the near-tie step: N = 2,000, s = 50 → N = 500, s = 15

arr = lambda k, f: np.asarray(D["kernels"][k][f], float)


def src(path):
    return f"nbc/out/summary.json: {path}"


def fx(key, value, places=3, source="", text=None, tier="P"):
    value = int(value) if isinstance(value, (int, np.integer)) else float(value)
    F.new(key, value, text if text is not None else rnd(float(value), places), source, tier)
    return tok(key)


def grouped(n):
    return f"{int(n):,}"


def pk(a, b):
    return f"{NETS[a]}.{NETS[b]}"


def fkey(r, N, s, l):
    """Fact key of the seed pair's overlap under rule r at probe size N and s neighbours (subsets: mean over subsets)."""
    return f"ov.{r}{s}.{pk(0, 1)}.{l}" if N == NFULL else f"sub.{r}{s}.{N}.{l}"


# ---------------------------------------------------------------- facts
V = {}


def facts():
    fx("n", NFULL, 0, src("N"), grouped(NFULL))
    fx("nnets", len(NETS), 0, src("len(nets)"))
    fx("nlay", NLAY, 0, src("len(sites)"))
    fx("npairs", len(PAIRS), 0, "unordered pairs of the six networks")
    fx("ncells", len(PAIRS) * NLAY, 0, "pairs × layers")
    fx("draws", D["draws"], 0, src("draws"))
    for s in SCALES:
        fx(f"s.{s}", s, 0, src("scales"))
    counts = np.bincount(LABELS)
    assert len(set(counts.tolist())) == 1, counts
    fx("perclass", int(counts[0]), 0, "nbc/out/scores.npz: labels, images per class (all ten equal)")
    fx("nclass", len(counts), 0, "nbc/out/scores.npz: labels, number of classes")
    for m in SUBM:
        fx(f"m.{m}", m, 0, src(f"sub keys: probe size {m}"), grouped(m))
        fx(f"reps.{m}", len(D["sub"]["hard15"][str(m)]), 0, src(f"sub/hard15/{m}: number of disjoint subsets"))
    # every pair × layer, s = 15 (all three rules), plus the references
    for r in D["rules"]:
        for s in SCALES:
            k = f"{r}{s}"
            same, wit, perm = arr(k, "same"), arr(k, "within"), arr(k, "perm")
            for a, b in PAIRS:
                for l in range(NLAY):
                    if s == S0 or (a, b) == (0, 1):
                        fx(f"ov.{k}.{pk(a, b)}.{l}", same[a, b, l], 3, src(f"kernels/{k}/same[{a}][{b}][{l}]"))
                    if (a, b) in ((0, 1), (0, 3)):
                        fx(f"wi.{k}.{pk(a, b)}.{l}", wit[a, b, l], 3, src(f"kernels/{k}/within[{a}][{b}][{l}], mean of {D['draws']} draws"))
                        fx(f"pm.{k}.{pk(a, b)}.{l}", perm[a, b, l], 3, src(f"kernels/{k}/perm[{a}][{b}][{l}], mean of {D['draws']} draws"))
    iu = np.triu_indices(len(NETS), 1)
    h, rw, gl = (arr(f"{r}{S0}", "same")[iu] for r in ("hard", "row", "glob"))
    n_above = int(((rw > h) & (gl > h)).sum())
    assert n_above == h.size, "soft no longer above hard in every cell: rewrite panel 1"
    fx("above", n_above, 0, f"cells (pair, layer) where row{S0} and glob{S0} both exceed hard{S0}")
    fx("rowglob.max", float(np.abs(rw - gl).max()), 2, src(f"max over pairs and layers of |row{S0} − glob{S0}|"))
    # how far soft departs from hard's order: pairs of cells ordered one way by hard and the other way by soft
    hf = h.ravel()
    fx("ncellpairs", hf.size * (hf.size - 1) // 2, 0, "unordered pairs of the pair × layer cells", grouped(hf.size * (hf.size - 1) // 2))
    for r, x in (("row", rw), ("glob", gl)):
        xf = x.ravel()
        disc = int((np.triu(np.sign(hf[:, None] - hf[None]) * np.sign(xf[:, None] - xf[None]), 1) < 0).sum())
        fx(f"disc.{r}", disc, 0, src(f"kernels: pairs of cells that hard{S0} and {r}{S0} order oppositely"))
        fx(f"discpct.{r}", 100 * disc / (hf.size * (hf.size - 1) // 2), 1, src(f"disc.{r} as a percent of all pairs of cells"))
        # steps between neighbouring layers whose direction differs between hard and soft
        flip = int((np.sign(np.diff(h, axis=1)) * np.sign(np.diff(x, axis=1)) < 0).sum())
        fx(f"flip.{r}", flip, 0, src(f"kernels: (pair, neighbouring layers) steps where hard{S0} and {r}{S0} move in opposite directions"))
        pr = arr(f"{r}{S0}", "perm")[iu]
        fx(f"pm.{r}.lo", float(pr.min()), 3, src(f"kernels/{r}{S0}/perm, min over pairs and layers"))
        fx(f"pm.{r}.hi", float(pr.max()), 3, src(f"kernels/{r}{S0}/perm, max over pairs and layers"))
    fx("nsteps", h.shape[0] * (NLAY - 1), 0, "pairs × steps between neighbouring layers")
    for a, b in ((0, 1), (0, 3)):
        assert all((np.sign(np.diff(arr(f"hard{S0}", "same")[a, b])) == np.sign(np.diff(arr(f"{r}{S0}", "same")[a, b]))).all() for r in ("row", "glob"))
    # free permutation, hard: s/(N − 1) in expectation
    ph = arr(f"hard{S0}", "perm")[iu]
    fx("pm.hard.lo", float(ph.min()), 4, src(f"kernels/hard{S0}/perm, min over pairs and layers"))
    fx("pm.hard.hi", float(ph.max()), 4, src(f"kernels/hard{S0}/perm, max over pairs and layers"))
    fx("chance.hard", S0 / (NFULL - 1), 4, f"s/(N − 1) = {S0}/{NFULL - 1}: expected hard overlap of unrelated neighbourhoods")
    # Spearman
    for k, v in D["spearman"].items():
        fx(f"rho.{k}", v, 3, src(f"spearman/{k}"))
    fx("rho.lo", min(D["spearman"][f"row{S0}"], D["spearman"][f"glob{S0}"]), 3, src(f"spearman, min of row{S0}, glob{S0}"))
    fx("rho.hi", max(D["spearman"][f"row{S0}"], D["spearman"][f"glob{S0}"]), 3, src(f"spearman, max of row{S0}, glob{S0}"))
    for k, v in D["spearman_layer"].items():
        lo = min(range(NLAY), key=lambda l: v[l])
        V[f"rhol.{k}"] = lo
        fx(f"rhol.{k}.min", v[lo], 2, src(f"spearman_layer/{k}, min over layers (layer {LNAME[lo]})"))
        for l, x in enumerate(v):
            fx(f"rhol.{k}.{l}", x, 2, src(f"spearman_layer/{k}[{l}]"))
    for r, v in D["spearman_scale"].items():
        fx(f"rhos.{r}", v, 3, src(f"spearman_scale/{r}"))
    # probe size: seed pair, mean over disjoint subsets
    for r in ("hard", "row", "glob"):
        for s in (15, 50):
            k = f"{r}{s}"
            for m in SUBM:
                a = np.asarray(D["sub"][k][str(m)], float)                     # (reps, 6, 6, 12)
                for l in range(NLAY):
                    fx(f"sub.{k}.{m}.{l}", float(a[:, 0, 1, l].mean()), 3, src(f"sub/{k}/{m}, mean over subsets, [0][1][{l}]"))
        # sampling noise: SD over the 500-image subsets, median over pairs × layers
        a = np.asarray(D["sub"][f"{r}{S0}"][str(SUBM[-1])], float)
        sd = a.std(0, ddof=1)[iu].ravel()
        fx(f"sd.{r}", float(np.median(sd)), 3, src(f"sub/{r}{S0}/{SUBM[-1]}: sample SD over subsets, median over pairs × layers"))
        fx(f"sdmax.{r}", float(sd.max()), 3, src(f"sub/{r}{S0}/{SUBM[-1]}: sample SD over subsets, max over pairs × layers"))
    # s / N: the seven (N, s) points in order of s / N; does overlap rise along them in every pair and layer?
    for N, s in FRAC:
        pct = 100 * s / N
        fx(f"frac.{N}.{s}", pct, 2, f"s / N = {s} / {N}, in percent", text=f"{pct:.2f}".rstrip("0").rstrip("."), tier="S")
    for r in ("hard", "row", "glob"):
        A = np.stack([arr(f"{r}{s}", "same") if N == NFULL else np.asarray(D["sub"][f"{r}{s}"][str(N)], float).mean(0)
                      for N, s in FRAC])[:, iu[0], iu[1], :]                       # (7 points, 15 pairs, 12 layers)
        d = np.diff(A, axis=0)
        bad = np.argwhere(d <= 0)
        steps = sorted({int(k) for k in bad[:, 0]})
        V[f"brkstep.{r}"] = steps
        if r == "glob":
            fx("nbrklast.glob", int((d[-1] <= 0).sum()), 0, src("glob: pairs × layers that fall at the last step in s / N"))
        fx(f"mono.{r}", int((d > 0).all(0).sum()), 0, src(f"kernels/{r}<s>/same and sub/{r}<s>/<N>: pairs × layers whose overlap rises at every step in s / N"))
        fx(f"nbrk.{r}", int((~(d > 0).all(0)).sum()), 0, src(f"kernels/{r}<s>/same and sub/{r}<s>/<N>: pairs × layers with a fall at some step in s / N"))
        if len(bad):
            fx(f"brk.{r}", float(-d.min()), 3, src(f"largest fall between neighbouring s / N points, {r}"))
    # every break, hard or soft, is the one step from N = 2,000 at s = 50 to N = 500 at s = 15
    assert FRAC[BRK + 1] == (SUBM[-1], 15) and all(V[f"brkstep.{r}"] in ([], [BRK]) for r in ("hard", "row"))
    assert set(V["brkstep.glob"]) <= {BRK, len(FRAC) - 2}
    assert all(np.all(np.diff([F.v(fkey("hard", N, s, l)) for N, s in FRAC]) > 0) for l in SHOW_L)
    # s = 150: does the seed pair still fall in the late layers?
    h150 = arr("hard150", "same")[0, 1]
    V["min150"] = int(np.argmin(h150))
    fx("h150.min", float(h150.min()), 2, src(f"kernels/hard150/same[0][1], min over layers (layer {LNAME[V['min150']]})"))
    assert h150[-1] > h150[V["min150"]] and V["min150"] < 10
    h15 = arr("hard15", "same")[0, 1]
    assert np.all(np.diff(h15[8:]) < 0), "seed pair no longer falls over the late layers at s = 15"
    for s in SCALES:
        fx(f"wimax.hard{s}", float(arr(f"hard{s}", "within")[0, 1].max()), 2, src(f"kernels/hard{s}/within[0][1], max over layers"))


def fx2(key):
    k2 = key + ".r2"
    if k2 not in F.out:
        F.new(k2, F.v(key), rnd(float(F.v(key)), 2), F.out[key]["source"] + " (2 places)", F.out[key]["tier"])
    return tok(k2)


# ---------------------------------------------------------------- legends (HTML, so they wrap)
def legend(items, width=2.4):
    out = []
    for lab, col, d in items:
        dash = f"stroke-dasharray:{d};" if d else ""
        out.append(f'<span style="display:inline-flex;align-items:center;gap:5px;margin:0 14px 2px 0;white-space:nowrap">'
                   f'<svg width="20" height="8" aria-hidden="true"><line x1="1" y1="4" x2="19" y2="4" style="stroke:{col};'
                   f'stroke-width:{width};stroke-linecap:round;{dash}"/></svg>'
                   f'<span style="color:{col if col != COL["null"] else "var(--ink-2)"}">{lab}</span></span>')
    return f'<div style="font:12px/1.5 var(--sans);margin:0 0 6px">{"".join(out)}</div>'


def chart_head(s, col="var(--fg)"):
    return f'<div style="font:650 12.5px/1.3 var(--sans);color:{col};margin:0 0 2px">{s}</div>'


def grid(cells, minw=260):
    return (f'<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax({minw}px,1fr));gap:14px 18px">'
            + "".join(cells) + "</div>")


# ---------------------------------------------------------------- panel 1: schematic of the statistic
def sch_bc():
    W, Ht = 340, 236
    b = []
    nb, bw, gap, x0 = 12, 13, 4, 74
    hard_a = {0, 1, 2, 3, 4}
    hard_b = {0, 1, 3, 5, 6}
    soft_a = [math.exp(-.33 * j) for j in range(nb)]
    order_b = [0, 1, 3, 2, 5, 4, 6, 8, 7, 10, 9, 11]
    soft_b = [math.exp(-.3 * order_b.index(j)) for j in range(nb)]
    hmax = 24

    def bars(y, heights, col):
        for j, hgt in enumerate(heights):
            x = x0 + j * (bw + gap)
            b.append(L(x, y, x + bw, y, "stroke:var(--line);stroke-width:1"))
            if hgt > 0:
                b.append(f'<rect x="{f1(x)}" y="{f1(y - hgt * hmax)}" width="{bw}" height="{f1(hgt * hmax)}" rx="1.5" style="fill:{col};opacity:.85"/>')

    def block(y0, title, ha, hb, col):
        b.append(T(4, y0 - 8, title, "xch-label", "start", f"fill:{col}"))
        bars(y0 + 26, ha, col)
        bars(y0 + 60, hb, col)
        b.append(T(x0 - 8, y0 + 24, "p" + sub("A") + "(i, j)", "xch-end", "end"))
        b.append(T(x0 - 8, y0 + 58, "p" + sub("B") + "(i, j)", "xch-end", "end"))

    hard = [1 / math.sqrt(5) if j in hard_a else 0 for j in range(nb)]
    hardb = [1 / math.sqrt(5) if j in hard_b else 0 for j in range(nb)]
    block(18, "hard: uniform on the s nearest", [h * 1.6 for h in hard], [h * 1.6 for h in hardb], RC["hard"])
    block(108, "soft: p ∝ exp(−β d), perplexity s", soft_a, soft_b, RC["row"])
    b.append(T(x0, 190, "other images j, nearest to i (in A) first →", "xch-end", "start"))
    b.append(formula(4, 214, f"BC{sub('i')} = Σ{sub('j')} √(p{sub('A')}(i, j) p{sub('B')}(i, j))", "start", 14))
    b.append(formula(4, 232, f"overlap = mean over images i of BC{sub('i')}", "start", 14))
    return svg(W, Ht, "Schematic: for one image i, network A's and network B's distributions over the other images. Hard: "
               "uniform on the s nearest images, so BC is the fraction of shared neighbours. Soft: weights decaying with "
               "cosine distance. The overlap is the mean over images of the Bhattacharyya coefficient.", 420, b)


def sch_bc_note():
    return rep.note("Same layer ℓ in both networks; d = cosine distance between activations; i ranges over all N probe images.",
                    "Hard: BC_i = |N_A(i) ∩ N_B(i)| / s, the archived statistic.",
                    "Soft, one width per image: a separate β for each image i, set so that its row has perplexity s. One width per layer: one β, mean entropy log s.",
                    "1 − BC_i is the squared Hellinger distance.")


# ---------------------------------------------------------------- panel 1: through depth
def depth_chart(b, *, ylabel, labels):
    a = 0
    pkey = pk(a, b)
    series = []
    for r in ("glob", "row", "hard"):
        series.append({"pts": [(l + 1, F.v(f"ov.{r}{S0}.{pkey}.{l}")) for l in range(NLAY)], "colour": RC[r],
                       "width": 2.3 if r != "glob" else 1.6, "dots": r != "glob",
                       "title": f"{RN[r]}: " + ", ".join(ft(f"ov.{r}{S0}.{pkey}.{l}") for l in range(NLAY))})
    for r in ("hard", "row"):
        series.append({"pts": [(l + 1, F.v(f"wi.{r}{S0}.{pkey}.{l}")) for l in range(NLAY)], "colour": RC[r], "dash": "5 3",
                       "width": 1.3, "title": f"{RN[r]}, B permuted within class: " + ", ".join(ft(f"wi.{r}{S0}.{pkey}.{l}") for l in range(NLAY))})
    yax = {"lo": 0, "hi": 1, "ticks": [0, .25, .5, .75, 1], "label": ylabel}
    notes = []
    if labels:
        notes = [(1, .18, f"dashed: B’s images permuted within class", "start", "fill:var(--ink-2)"),
                 (1, .11, f"(mean of {ft('draws')} draws)", "start", "fill:var(--ink-2)")]
    lab = (f"Line chart: overlap of the reference network with the {NL[NETS[b]]} at each of {ft('nlay')} layers, s = {ft('s.15')}. "
           + "; ".join(f"{RN[r]}: " + ", ".join(ft(f"ov.{r}{S0}.{pkey}.{l}") for l in range(NLAY)) for r in ("hard", "row", "glob"))
           + "; within-class permutation, hard: " + ", ".join(ft(f"wi.hard{S0}.{pkey}.{l}") for l in range(NLAY))
           + "; soft per image: " + ", ".join(ft(f"wi.row{S0}.{pkey}.{l}") for l in range(NLAY)) + ".")
    return rep.lineplot(series, rep.ax_layer(), yax, W=400, Ht=262, right=26, top=22, maxw=520, label=lab, notes=notes)


def depth_fig():
    leg = legend([(RN["hard"], RC["hard"], None), (RN["row"], RC["row"], None), (RN["glob"], RC["glob"], None),
                  ("B permuted within class (same colour)", COL["null"], "5 3")])
    cells = [f"<div>{chart_head('reference × second seed')}{depth_chart(1, ylabel='overlap = mean over images of BC', labels=True)}</div>",
             f"<div>{chart_head('reference × CIFAR-100', NET_C100)}{depth_chart(3, ylabel='', labels=False)}</div>"]
    return leg + grid(cells, 280)


NET_C100 = rep.NET_COLOUR["c100_s0"]


# ---------------------------------------------------------------- panel 2: every pair and layer
def sch_rank():
    W, Ht = 320, 200
    b = []
    rng = random.Random(3)
    xs = sorted(rng.random() for _ in range(14))

    def mini(x0, pts, title):
        w, h, y0 = 120, 100, 30
        b.append(L(x0, y0 + h, x0 + w, y0 + h, "stroke:var(--mute);stroke-width:1.2"))
        b.append(L(x0, y0, x0, y0 + h, "stroke:var(--mute);stroke-width:1.2"))
        for x, y in pts:
            b.append(C(x0 + 6 + x * (w - 12), y0 + h - 6 - y * (h - 12), 3.2, "var(--ink-2)", "opacity:.85"))
        b.append(T(x0 + w / 2, y0 + h + 16, "hard", "xch-end", "middle"))
        b.append(T(x0 - 6, y0 + h / 2, "soft", "xch-end", "end"))
        b.append(T(x0, 14, title, "xch-label", "start"))

    mini(40, [(x, x ** .45) for x in xs], "ρ = 1")
    mini(196, [(x, rng.random()) for x in xs], "ρ near 0")
    b.append(T(40, 162, "same order, other values", "xch-end"))
    b.append(T(196, 162, "order changed", "xch-end"))
    b.append(formula(4, 190, "ρ = Pearson correlation of the ranks", "start", 14))
    return svg(W, Ht, "Schematic: Spearman's rank correlation. Left, soft is a rising function of hard: rho is 1 although the "
               "values differ. Right, soft scrambles the order: rho is near 0.", 400, b)


def scatter_fig(small=False):
    iu = np.triu_indices(len(NETS), 1)
    pts = []
    for a, b in PAIRS:
        for l in range(NLAY):
            x, y = F.v(f"ov.hard{S0}.{pk(a, b)}.{l}"), F.v(f"ov.row{S0}.{pk(a, b)}.{l}")
            pts.append({"x": x, "y": y, "colour": COL["default"], "r": 2.4 if small else 3,
                        "title": None if small else (f"{NL[NETS[a]]} × {NL[NETS[b]]}, layer {LNAME[l]}: hard {ft(f'ov.hard{S0}.{pk(a, b)}.{l}')}, "
                                                          f"soft {ft(f'ov.row{S0}.{pk(a, b)}.{l}')}")})
    xax = rep.ax_lin(0, 1, [0, .25, .5, .75, 1], f"hard overlap = shared neighbours / s, s = {ft('s.15')}")
    yax = {"lo": 0, "hi": 1, "ticks": [0, .25, .5, .75, 1], "label": "" if small else f"soft overlap, one width per image, perplexity {ft('s.15')}"}

    def under(X, Y):
        return [L(X(0), Y(0), X(1), Y(1), f"stroke:{COL['null']};stroke-width:1.3;stroke-dasharray:5 3"),
                T(X(1), Y(.86), "y = x", "xch-end", "end", "fill:var(--ink-2)")]
    notes = [] if small else [(.42, .1, f"Spearman ρ = {ft(f'rho.row{S0}')}", "start", "fill:var(--fg);font-weight:650"),
                              (.42, .04, f"one width per layer: ρ = {ft(f'rho.glob{S0}')}", "start", "fill:var(--ink-2)")]
    lab = (f"Scatter: soft overlap (one width per image) against hard overlap, s = {ft('s.15')}, one dot per pair of networks and layer "
           f"({ft('ncells')} dots). Spearman rho {ft(f'rho.row{S0}')}; every dot lies above y = x.")
    if small:
        return rep.scatter(pts, xax, yax, W=340, Ht=210, left=30, right=14, top=12, maxw=420, label=lab, under=under)
    return rep.scatter(pts, xax, yax, W=420, Ht=320, right=16, maxw=520, label=lab, under=under, notes=notes)


# ---------------------------------------------------------------- panel 3: s and N
def sch_size():
    W, Ht = 330, 216
    b = []
    rng = random.Random(7)
    full = [(rng.gauss(0, 1), rng.gauss(0, 1), int(rng.random() < .5)) for _ in range(64)]
    full = [(x + (1.1 if c else -1.1), y, c) for x, y, c in full]
    quarter = full[::4]

    def cloud(cx, pts, k, title):
        sc = 15
        q = (cx, 92)
        b.append(T(cx, 18, title, "xch-label", "middle"))
        i = min(range(len(pts)), key=lambda j: abs(pts[j][0] + 1.1) + abs(pts[j][1]))      # a point inside class 0
        px, py = pts[i][0], pts[i][1]
        dist = sorted(math.hypot(x - px, y - py) for j, (x, y, _) in enumerate(pts) if j != i)
        rad = (dist[k - 1] + dist[k]) / 2 * sc
        for j, (x, y, c) in enumerate(pts):
            b.append(C(q[0] + x * sc, q[1] + y * sc, 2.6 if j != i else 4, rep.RS.CLS(c) if j != i else "var(--fg)",
                       "stroke:var(--bg);stroke-width:.6"))
        b.append(f'<circle cx="{f1(q[0] + px * sc)}" cy="{f1(q[1] + py * sc)}" r="{f1(rad)}" '
                 'style="fill:none;stroke:var(--fg);stroke-width:1.3;stroke-dasharray:3 2"/>')

    cloud(55, full, 4, "N images, s")
    cloud(165, full, 14, "larger s")
    cloud(275, quarter, 4, "fewer images N")
    b.append(formula(W / 2, 178, "what matters: s / N", "middle", 14))
    b.append(T(W / 2, 196, "dashed circle: the s nearest images of the black dot", "xch-end", "middle"))
    b.append(T(W / 2, 211, "colour = class", "xch-end", "middle"))
    return svg(W, Ht, "Schematic: the s nearest images of one image, among N images of two classes. A larger s, or fewer "
               "images, makes the neighbourhood cover more of the image's class.", 420, b)


def ntxt(m):
    return ft("n") if m == NFULL else ft(f"m.{m}")


def scale_plot():
    series = []
    for s in SCALES:
        series.append({"pts": [(l + 1, F.v(f"ov.hard{s}.{pk(0, 1)}.{l}")) for l in range(NLAY)], "colour": SC[s], "dots": True,
                       "width": 2.2, "label": f"s = {ft(f's.{s}')}", "title": f"s = {ft(f's.{s}')}: " + ", ".join(ft(f"ov.hard{s}.{pk(0, 1)}.{l}") for l in range(NLAY))})
        series.append({"pts": [(l + 1, F.v(f"wi.hard{s}.{pk(0, 1)}.{l}")) for l in range(NLAY)], "colour": SC[s], "dash": "5 3",
                       "width": 1.3, "title": f"s = {ft(f's.{s}')}, B permuted within class: " + ", ".join(ft(f"wi.hard{s}.{pk(0, 1)}.{l}") for l in range(NLAY))})
    yax = {"lo": 0, "hi": 1, "ticks": [0, .25, .5, .75, 1], "label": "hard overlap = shared neighbours / s", "sub": "reference × second seed"}
    notes = [(1, .41, "dashed: B permuted within class,", "start", "fill:var(--ink-2)"),
             (1, .31, f"same colour ({ft('draws')} draws)", "start", "fill:var(--ink-2)")]
    lab = ("Line chart: hard overlap of the reference network and the second seed at each layer, s = "
           + ", ".join(ft(f"s.{s}") for s in SCALES) + ". " + "; ".join(
               f"s = {ft(f's.{s}')}: " + ", ".join(ft(f"ov.hard{s}.{pk(0, 1)}.{l}") for l in range(NLAY)) + "; within-class reference "
               + ", ".join(ft(f"wi.hard{s}.{pk(0, 1)}.{l}") for l in range(NLAY)) for s in SCALES) + ".")
    return rep.lineplot(series, rep.ax_layer(), yax, W=360, Ht=270, right=58, maxw=520, label=lab, notes=notes)


LW = {0: "layer 1", 9: "layer 10", 11: "logits"}
SHAPE_N = {2000: "circle", 1000: "square", 500: "triangle"}
LSHADE = {0: 45, 9: 72, 11: 100}                                                    # hard colour, lighter for earlier layers


def lcol(l):
    return RC["hard"] if LSHADE[l] == 100 else f"color-mix(in srgb, {RC['hard']} {LSHADE[l]}%, var(--bg))"
FRAC_TICKS = [(2000, 15), (1000, 15), (2000, 50), (1000, 50), (500, 50)]               # 0.75 %, 1.5 %, 2.5 %, 5 %, 10 %


def fpct(N, s):
    return f"{ft(f'frac.{N}.{s}')}%"


def tokpct(N, s):
    return f"{tok(f'frac.{N}.{s}')}%"


def ax_frac():
    lo, hi = math.log(FRAC[0][1] / FRAC[0][0]), math.log(FRAC[-1][1] / FRAC[-1][0])
    return {"pos": lambda v: (math.log(v) - lo) / (hi - lo), "ticks": [(s / N, fpct(N, s), False) for N, s in FRAC_TICKS],
            "label": "s / N (log scale)"}


def shape(kind, x, y, colour, title="", r=4.2):
    st = f'style="fill:{colour};stroke:var(--bg);stroke-width:1.2"'
    t = f"<title>{H.escape(title)}</title>" if title else ""
    if kind == "circle":
        return f'<circle cx="{f1(x)}" cy="{f1(y)}" r="{r}" {st}>{t}</circle>'
    if kind == "square":
        q = r * .9
        return f'<rect x="{f1(x - q)}" y="{f1(y - q)}" width="{f1(2 * q)}" height="{f1(2 * q)}" {st}>{t}</rect>'
    q = r * 1.25
    return (f'<path d="M{f1(x)},{f1(y - q)}L{f1(x + q * .95)},{f1(y + q * .7)}L{f1(x - q * .95)},{f1(y + q * .7)}Z" '
            f'{st}>{t}</path>')


def frac_plot():
    """Hard overlap of the seed pair against s / N: seven (N, s) points per layer, joined in order of s / N; shape = N."""
    series = []
    for l in SHOW_L:
        series.append({"pts": [(s / N, F.v(fkey("hard", N, s, l))) for N, s in FRAC], "colour": lcol(l), "width": 2,
                       "label": LW[l], "title": f"{LW[l]}, hard: " + ", ".join(f"{fpct(N, s)} {ft(fkey('hard', N, s, l))}" for N, s in FRAC)})
    series.append({"pts": [(s / N, s / (N - 1)) for N, s in FRAC], "colour": COL["null"], "dash": "5 3", "width": 1.3,
                   "label": "chance", "title": "s/(N − 1), the hard overlap of unrelated neighbourhoods"})
    yax = {"lo": 0, "hi": 1, "ticks": [0, .25, .5, .75, 1], "label": "hard overlap = shared neighbours / s", "sub": "reference × second seed"}
    pos = {}

    def under(X, Y):
        pos["X"], pos["Y"] = X, Y
        return []
    lab = ("Line chart: hard overlap of the reference network and the second seed against s / N, the share of the probe images "
           "inside the neighbourhood, at layer 1, layer 10 and the logits; marker shape gives the probe size N. "
           + "; ".join(f"{LW[l]}: " + ", ".join(f"{fpct(N, s)} (N = {ntxt(N)}, s = {ft(f's.{s}')}) {ft(fkey('hard', N, s, l))}"
                                                 for N, s in FRAC) for l in SHOW_L) + ".")
    out = rep.lineplot(series, ax_frac(), yax, W=360, Ht=270, right=62, maxw=520, label=lab, leaders=True, under=under)
    X, Y = pos["X"], pos["Y"]
    b = []
    for l in SHOW_L:
        for N, s in FRAC:
            b.append(shape(SHAPE_N[N], X(s / N), Y(F.v(fkey("hard", N, s, l))), lcol(l),
                           f"{LW[l]}, N = {ntxt(N)}, s = {ft(f's.{s}')}: {ft(fkey('hard', N, s, l))}"))
    x0, y0 = X(FRAC[3][1] / FRAC[3][0]) + 4, Y(.36)                                        # legend, under the logits line
    for j, N in enumerate(sorted(SHAPE_N, reverse=True)):
        b.append(shape(SHAPE_N[N], x0, y0 + j * 15, "var(--ink-2)"))
        b.append(T(x0 + 9, y0 + j * 15 + 4, f"N = {ntxt(N)}", "xch-end", "start", "fill:var(--ink-2)"))
    assert out.endswith("</svg>")
    return out[:-len("</svg>")] + "\n".join(b) + "\n</svg>"


def frac_table():
    head = ["reference × second seed, overlap at s / N →"] + [tokpct(N, s) for N, s in FRAC]
    rows = [["(N, s)"] + [f"{tok('n') if N == NFULL else tok(f'm.{N}')}, {tok(f's.{s}')}" for N, s in FRAC]]
    for r in ("hard", "row"):
        for l in SHOW_L:
            rows.append([f"{LW[l]}, {RN[r]}"] + [tok(fkey(r, N, s, l)) for N, s in FRAC])
    return rep.table(head, rows)


# ---------------------------------------------------------------- the page
def answer():
    return (f"<strong>Barely.</strong> Soft overlap ranks network pairs almost as hard does (Spearman {tok('rho.lo')}–"
            f"{tok('rho.hi')}, {tok('s.15')} neighbours); both rise with neighbourhood size as a fraction of the probe.")


def summary():
    s = pk(0, 1)
    cards = [
        rep.card("held", f"hard → soft, through depth, s = {tok('s.15')}", f"{fx2(f'ov.hard15.{s}.0')} → {fx2(f'ov.row15.{s}.0')}",
                 "overlap of two seeds at layer 1, hard → soft (one width per image)", f"{PRE}-depth",
                 f"logits: {fx2(f'ov.hard15.{s}.11')} → {fx2(f'ov.row15.{s}.11')} · same direction at every step through depth"),
        rep.card("held", f"every pair of networks and layer ({tok('ncells')})", f"ρ = {tok('rho.row15')}",
                 "Spearman correlation of soft with hard overlap", f"{PRE}-rank",
                 f"{tok('disc.row')} of {tok('ncellpairs')} pairs of cells change order · s = {tok('s.150')}: ρ = {tok('rho.row150')}"),
        rep.card("mixed", "neighbourhood as a share of the probe set, s / N",
                 f"{fx2(fkey('hard', *FRAC[0], 11))} → {fx2(fkey('hard', *FRAC[-1], 11))}",
                 f"hard overlap of two seeds at the logits, s / N = {tokpct(*FRAC[0])} → {tokpct(*FRAC[-1])}", f"{PRE}-size",
                 f"rises at every step in s / N: hard in {tok('mono.hard')} of {tok('ncells')} cells, soft in {tok('mono.row')}"),
    ]
    cap = (f"Each card: one panel’s statistic. Six ResNet-20s ({', '.join(NL[n] for n in NETS)}), compared on their activations at "
           f"the same layer, {tok('nlay')} layers, N = {tok('n')} CIFAR-10 test images, s = {tok('s.15')} neighbours unless stated.")
    return (f'<figure class="rp-summary" id="{PRE}-summary" style="--n:{len(cards)}">'
            + '<div class="rp-sumgrid ri-cards">' + "".join(cards) + "</div>"
            + f'<figcaption class="x-scope">{cap}</figcaption></figure>')


def panels():
    s = pk(0, 1)
    out = []
    lw = V["rhol.row15"]
    out.append(rep.panel(
        f"{PRE}-depth", None, "Soft overlap is higher than hard, with nearly the same depth profile", tag=f"Through depth · s = {tok('s.15')}",
        figures=[rep.schematic(sch_bc() + sch_bc_note(), "Overlap of image i’s neighbours in networks A and B"),
                 rep.plot(depth_fig(), "one line per rule · one point = one layer, mean over N images",
                          "Overlap through depth")],
        verdict_=rep.verdict("held", f"Soft is higher at every layer and moves with hard at every step here; soft rules differ by about "
                                     f"{tok('rowglob.max')}."),
        more=(f"<p>Soft is above hard in {tok('above')} of {tok('ncells')} cells (pairs × layers), under both soft rules. Reference × "
              f"second seed, hard → soft (one width per image): layer 1 {tok(f'ov.hard15.{s}.0')} → {tok(f'ov.row15.{s}.0')}, logits "
              f"{tok(f'ov.hard15.{s}.11')} → {tok(f'ov.row15.{s}.11')}. Over all {tok('npairs')} pairs, soft and hard move in opposite "
              f"directions between neighbouring layers in {tok('flip.row')} of {tok('nsteps')} steps (per image; per layer {tok('flip.glob')}). The dashed reference keeps B’s neighbourhoods but gives each "
              f"image the neighbours of another image of the same class (mean of {tok('draws')} draws), so it is the overlap that "
              f"class membership alone would give. Permuting B’s images freely gives the chance level: hard "
              f"{tok('pm.hard.lo')}–{tok('pm.hard.hi')} over all pairs and layers, against s/(N − 1) = {tok('chance.hard')}; soft per image "
              f"{tok('pm.row.lo')}–{tok('pm.row.hi')}, per layer {tok('pm.glob.lo')}–{tok('pm.glob.hi')}, so part of soft’s excess is a higher chance level.</p>")))
    out.append(rep.panel(
        f"{PRE}-rank", None, "Over all pairs and layers, soft orders them almost as hard does", tag=f"Every pair and layer · s = {tok('s.15')}",
        figures=[rep.schematic(sch_rank(), "Spearman’s rank correlation"),
                 rep.plot(scatter_fig(), f"one dot = one pair of networks at one layer ({tok('npairs')} × {tok('nlay')})",
                          "Soft against hard overlap")],
        verdict_=rep.verdict("held", f"ρ = {tok('rho.row15')} (one width per image), {tok('rho.glob15')} (per layer): "
                                     f"{tok('discpct.row')}% of pairs of cells change order."),
        more=(f"<p>Of the {tok('ncellpairs')} pairs of cells, hard and soft order {tok('disc.row')} oppositely (per image; per layer "
              f"{tok('disc.glob')}). Spearman ρ over the {tok('ncells')} cells, soft against hard at the same s: s = {tok('s.50')}: "
              f"{tok('rho.row50')} per image, {tok('rho.glob50')} per layer; s = {tok('s.150')}: {tok('rho.row150')} and "
              f"{tok('rho.glob150')}. Within one layer (the {tok('npairs')} pairs only), s = {tok('s.15')}: lowest ρ "
              f"{tok('rhol.row15.min')} (layer {LNAME[lw]}), both rules. Hard at s = {tok('s.15')} against hard at s = "
              f"{tok('s.150')}: ρ = {tok('rhos.hard')}; soft per image, same: {tok('rhos.row')}.</p>")))
    i150 = V["min150"]
    out.append(rep.panel(
        f"{PRE}-size", None, "Hard overlap rises with s/N across probe sizes; soft does too",
        tag="Neighbourhood size s · probe size N",
        figures=[rep.schematic(sch_size(), "What is varied"),
                 rep.plot(scale_plot(), f"one line per s · N = {tok('n')}", "(a) Neighbourhood size s"),
                 rep.plot(frac_plot(), "s/N = share of the probe images inside the neighbourhood · one mark = one (N, s) · one line = one layer",
                          "(b) Overlap against s / N")],
        verdict_=rep.verdict("mixed", f"Along s/N, hard rises at every step in {tok('mono.hard')} of {tok('ncells')} cells; "
                                      f"soft dips once in {tok('nbrk.row')}."),
        more=(f"<p>(a) At s = {tok('s.150')} the seed pair’s hard overlap is {tok(f'ov.hard150.{s}.0')} at layer 1, lowest "
              f"{tok('h150.min')} at layer {LNAME[i150]}, and {tok(f'ov.hard150.{s}.11')} at the logits; the within-class "
              f"reference rises to {tok(f'wi.hard150.{s}.11')} there. A class has {tok('perclass')} of the {tok('n')} probe images. "
              f"(b) Probe sizes below {tok('n')}: the images split into "
              f"{tok('reps.1000')} disjoint subsets of {tok('m.1000')} and {tok('reps.500')} of {tok('m.500')}, neighbours and widths "
              f"recomputed inside each; a point is the mean over subsets. Seven points per layer, in order of s / N; no two share s / N, so "
              f"this does not test whether s / N alone sets the overlap. Each cell below "
              f"is one pair of networks at one layer. For hard and soft per image, the one step that ever falls is {tokpct(*FRAC[BRK])} (N = {tok('n')}, s = "
              f"{tok('s.50')}) → {tokpct(*FRAC[BRK + 1])} (N = {tok('m.500')}, s = {tok('s.15')}): hard in {tok('nbrk.hard')} cells "
              f"(largest fall {tok('brk.hard')}), soft per image in {tok('nbrk.row')} (largest {tok('brk.row')}), soft per layer in {tok('nbrk.glob')} (largest fall {tok('brk.glob')}; "
              f"{tok('nbrklast.glob')} of these cells also fall at the last step, {tokpct(*FRAC[-2])} → {tokpct(*FRAC[-1])}). Sampling "
              f"noise: across the {tok('reps.500')} subsets of {tok('m.500')}, the sample standard deviation is "
              f"{tok('sd.hard')} (hard) and {tok('sd.row')} (soft per image), median over the {tok('ncells')} cells; largest "
              f"{tok('sdmax.hard')} and {tok('sdmax.row')}.</p>" + frac_table())))
    out.append('<aside class="x-interp" aria-label="Interpretation"><b>Our reading</b> The archived neighbour-overlap results stand as '
               f"measured, at {tok('s.15')} neighbours of {tok('n')} images. What to carry is the neighbourhood size as a fraction "
               "of the probe set, not hard versus soft.</aside>")
    return out


# ---------------------------------------------------------------- foot
def numbers():
    lay = LNAME
    out = []
    for r in ("hard", "row", "glob"):
        rows = [[f"{NL[NETS[a]]} × {NL[NETS[b]]}"] + [tok(f"ov.{r}{S0}.{pk(a, b)}.{l}") for l in range(NLAY)] for a, b in PAIRS]
        out.append(rep.table([f"{RN[r]}, s = {tok('s.15')}: overlap, layer →"] + lay, rows))
    rows = []
    for a, b in ((0, 1), (0, 3)):
        for r in ("hard", "row", "glob"):
            rows.append([f"{NL[NETS[b]]}, {RN[r]}: B permuted within class"] + [tok(f"wi.{r}{S0}.{pk(a, b)}.{l}") for l in range(NLAY)])
            rows.append([f"{NL[NETS[b]]}, {RN[r]}: B permuted freely"] + [tok(f"pm.{r}{S0}.{pk(a, b)}.{l}") for l in range(NLAY)])
    out.append(rep.table([f"references, s = {tok('s.15')}, reference network × …, mean of {tok('draws')} draws"] + lay, rows))
    rows = []
    for s in SCALES:
        for r in ("hard", "row", "glob"):
            rows.append([f"s = {tok(f's.{s}')}, {RN[r]}"] + [tok(f"ov.{r}{s}.{pk(0, 1)}.{l}") for l in range(NLAY)])
            rows.append([f"s = {tok(f's.{s}')}, {RN[r]}, B permuted within class"] + [tok(f"wi.{r}{s}.{pk(0, 1)}.{l}") for l in range(NLAY)])
    out.append(rep.table(["reference × second seed, by s"] + lay, rows))
    rows = []
    for s in (15, 50):
        for r in ("hard", "row", "glob"):
            for m in SUBM:
                rows.append([f"s = {tok(f's.{s}')}, {RN[r]}, N = {tok(f'm.{m}')} (mean of {tok(f'reps.{m}')})"]
                            + [tok(f"sub.{r}{s}.{m}.{l}") for l in range(NLAY)])
            rows.append([f"s = {tok(f's.{s}')}, {RN[r]}, N = {tok('n')}"] + [tok(f"ov.{r}{s}.{pk(0, 1)}.{l}") for l in range(NLAY)])
    out.append(rep.table(["reference × second seed, by probe size N"] + lay, rows))
    rows = [[f"{RN[r]}, s = {tok(f's.{s}')}"] + [tok(f"rhol.{r}{s}.{l}") for l in range(NLAY)] + [tok(f"rho.{r}{s}")]
            for r in ("row", "glob") for s in SCALES]
    out.append(rep.table(["Spearman ρ with hard at the same s"] + [f"layer {x}" for x in lay] + ["all layers"], rows))
    out.append(rep.table(["check", "value"], [
        [f"hard s = {tok('s.15')} against hard s = {tok('s.150')}, Spearman ρ over all cells", tok("rhos.hard")],
        [f"soft per image s = {tok('s.15')} against s = {tok('s.150')}", tok("rhos.row")],
        [f"soft per layer s = {tok('s.15')} against s = {tok('s.150')}", tok("rhos.glob")],
        [f"sample SD over {tok('reps.500')} subsets of {tok('m.500')}, median (max) over cells: hard", f"{tok('sd.hard')} ({tok('sdmax.hard')})"],
        ["same, soft per image", f"{tok('sd.row')} ({tok('sdmax.row')})"],
        ["same, soft per layer", f"{tok('sd.glob')} ({tok('sdmax.glob')})"],
        [f"max |soft per image − soft per layer| over cells, s = {tok('s.15')}", tok("rowglob.max")],
    ]))
    return "".join(out)


def definitions():
    return f"""<dl class="rp-dl">
<dt>Networks and layers</dt><dd>Six ResNet-20s: the reference (CIFAR-10, seed 0), a second CIFAR-10 seed, and networks trained on ImageNet 32 × 32, CIFAR-100 and SVHN, plus an untrained one. Layers 1–10 are the stem and residual blocks 1–9; then the pooled features and the logits. Probe: \\(N = {tok('n')}\\) CIFAR-10 test images, {tok('perclass')} per class.</dd>
<dt>Distance</dt><dd>\\(d_{{ij}} = 1 - \\cos(x_i, x_j)\\) between centred activations of images \\(i, j\\) at one layer; an image is never its own neighbour.</dd>
<dt>Overlap</dt><dd>For networks A, B at the same layer, \\(p_A(i,\\cdot)\\) a distribution over the other \\(N - 1\\) images: \\(\\mathrm{{BC}}_i = \\sum_j \\sqrt{{p_A(i,j)\\, p_B(i,j)}}\\), the Bhattacharyya coefficient (\\(1 - \\mathrm{{BC}}_i\\) is the squared Hellinger distance); overlap \\(= \\frac1N \\sum_i \\mathrm{{BC}}_i\\).</dd>
<dt>Hard</dt><dd>\\(p(i,\\cdot)\\) uniform on the \\(s\\) nearest images by \\(d\\). Then \\(\\mathrm{{BC}}_i = |N_A(i) \\cap N_B(i)| / s\\) exactly: the statistic of the archived pages at \\(s = {tok('s.15')}\\).</dd>
<dt>Soft, one width per image</dt><dd>\\(p(i,j) \\propto \\exp(-\\beta_i d_{{ij}})\\), \\(\\beta_i\\) set by bisection so that row \\(i\\) has perplexity \\(\\exp(H_i) = s\\).</dd>
<dt>Soft, one width per layer</dt><dd>\\(p(i,j) \\propto \\exp(-\\beta d_{{ij}})\\), one \\(\\beta\\) per network and layer, set so that the mean row entropy is \\(\\log s\\).</dd>
<dt>References</dt><dd>B’s images relabelled by a permutation \\(\\pi\\) (B’s image \\(\\pi(i)\\) plays image \\(i\\)), mean of {tok('draws')} draws: within class (\\(\\pi\\) maps each image to one of its own class; the overlap that class membership alone gives) or freely (chance; for hard, \\(s/(N-1)\\) in expectation).</dd>
<dt>Spearman ρ</dt><dd>Rank correlation over the {tok('ncells')} cells (the {tok('npairs')} unordered pairs of networks × {tok('nlay')} layers) of the soft overlap with the hard overlap at the same \\(s\\); per layer, over the {tok('npairs')} pairs.</dd>
<dt>Probe size</dt><dd>The {tok('n')} images split at random into {tok('reps.1000')} disjoint subsets of {tok('m.1000')} and {tok('reps.500')} of {tok('m.500')}; neighbours and widths recomputed inside each subset; values are means over subsets. Standard deviations are sample standard deviations (\\(n - 1\\)) over the {tok('reps.500')} subsets.</dd>
</dl>"""


def links():
    code = " · ".join(f'<a href="{GH}{p}">{p.split("/")[-1]}</a>' for p in
                      ["nbc/run.py", "nbc/README.md", "site/xsite/gen_rep_neighbour-overlap.py"])
    return (f"Code: {code}. Archived pages that use hard overlap: "
            '<a href="#experiments/x1-data">training data</a> · <a href="#experiments/ae-objective">autoencoder</a> · '
            '<a href="#experiments/pre-pipelines">big networks</a>.')


PHI = ("No Φ on this page: networks are compared on their activations directly, by each probe image’s nearest neighbours, the "
       "neighbourhoods the Graph step starts from. The archived pages "
       '<a href="#experiments/x1-data">x1-data</a>, <a href="#experiments/ae-objective">ae-objective</a> and '
       '<a href="#experiments/pre-pipelines">pre-pipelines</a> compare networks by hard 15-nearest-neighbour overlap; this report '
       "checks that statistic.")


def card():
    s = pk(0, 1)
    c = {"answer": re.sub(r"<[^>]+>", "", answer()),
         "numbers": [f"overlap of two seeds at layer 1: hard {tok(f'ov.hard15.{s}.0')}, soft {tok(f'ov.row15.{s}.0')}; same shape through depth",
                     f"Spearman ρ of soft with hard over {tok('ncells')} pairs × layers: {tok('rho.row15')} (per image), {tok('rho.glob15')} (per layer)",
                     f"hard overlap of two seeds at the logits: {tok(f'ov.hard15.{s}.11')} with {tok('n')} images, {tok('sub.hard15.500.11')} with {tok('m.500')}"],
         "figure": scatter_fig(small=True)}
    thumb = ROOT / f"site/assets/fig/x_{ENTRY}_thumb.webp"
    if thumb.exists():
        c["thumb"] = f"assets/fig/x_{ENTRY}_thumb.webp"
    pins = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in SRC.values()}
    return {"card": c, "pins": pins}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    facts()
    page = rep.report(ENTRY, TITLE, answer(), [rep.GRAPH], summary(), panels(), numbers(), definitions(), links(), PRE, phi=PHI)
    for bad in ("SLaTE", "b9", "b6", "row15", "glob15", "hard15", "k-NN"):
        hits = re.findall(r"[^<>]{0,30}\b" + bad + r"\b[^<>]{0,30}", re.sub(r"\{\{[^}]*\}\}", "", page))
        assert not hits, (bad, hits[:3])
    cardj = json.dumps(card(), indent=1, ensure_ascii=False) + "\n"
    used = F.tokens_ok(page + cardj)
    for problem in rep.check_limits(page):
        print("LIMIT:", problem, file=sys.stderr)
    ok_ = all([rep.write_or_check(PAGE, page, a.check), rep.write_or_check(OUT_FACTS, F.dumps(), a.check),
               rep.write_or_check(OUT_CARD, cardj, a.check)])
    print(f"{len(F.out)} facts, {len(used)} used on the page; {rep.visible_words(page)} visible words outside figures")
    if not ok_:
        sys.exit("out of date")


if __name__ == "__main__":
    main()
