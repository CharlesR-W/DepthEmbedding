"""Report `settings`: does the embedding depend on the method's settings?

Replaces the long pages `robustness` and `round-2026-12-10` (both stay on disk as the audited source).  Every number is copied
from `site/assets/x/robustness.facts.json` or read from `robustness.measurements.json`; nothing is typed here.

    uv run python site/xsite/gen_rep_settings.py            # writes the fragment, the facts and the card
    uv run python site/xsite/gen_rep_settings.py --check    # exit 1 if any of the three is out of date
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rep  # noqa: E402
import round_schem as RS  # noqa: E402
from rep import COL, KERNEL_COLOUR, NET_COLOUR, NET_DASH, NET_LABEL, T, f1, rnd  # noqa: E402


def sub(s):
    """Subscript inside SVG text. The reset rides on a zero-width space: Chromium does not apply a dy on an empty tspan, so the
    kit's `sub` (round_schem) lowers everything after it by 3 px per subscript."""
    return f'<tspan dy="3" style="font-size:.72em">{s}</tspan><tspan dy="-3">\u200b</tspan>'


def sup(s):
    return f'<tspan dy="-5" style="font-size:.72em">{s}</tspan><tspan dy="5">\u200b</tspan>'


def reworded(svg_text, *a, **k):
    """rep.reword on a kit schematic, with the kit's empty subscript resets made to apply (see `sub`)."""
    out = rep.reword(svg_text, *a, **k)
    return re.sub(r'<tspan dy="(-?\d+)"></tspan>', '<tspan dy="\\1">\u200b</tspan>', out)

ROOT = rep.ROOT
ENTRY, PRE = "settings", "rs"
TITLE = "Does the embedding depend on the method's settings?"
PAGE = ROOT / f"site/content/experiments/{ENTRY}.html"
OUT_FACTS = ROOT / f"site/assets/x/{ENTRY}.facts.json"
OUT_CARD = ROOT / f"site/assets/x/{ENTRY}.json"
SRC_MEAS = ROOT / "site/assets/x/robustness.measurements.json"
GH = "https://github.com/CharlesR-W/DepthEmbedding/blob/talk-tab/"

F = rep.Facts(ENTRY)
F.source("rob", "robustness")
RM = json.loads(SRC_MEAS.read_text())


def V(key):
    """Copy a robustness fact; return its unrounded value."""
    return F.cp("rob", key)


def tx(key):
    """Copy a robustness fact; return its text (for SVG labels)."""
    F.cp("rob", key)
    return F.t("rob." + key)


def tk(key):
    """Copy a robustness fact; return its page token."""
    F.cp("rob", key)
    return F.tok("rob." + key)


def new(key, value, places, source):
    """Register a number derived here; return its page token."""
    F.new(key, value, rnd(value, places) if places is not None else str(value), source)
    return F.tok(key)


OADJ = "o" + sub("adj")
PHI_L = "Φ" + sub("ℓ")
ARMS = ["knn15", "knn30", "knn10", "ea100", "sea150", "sea50", "sea15", "vmf5", "angular", "linear", "vmf20"]
LOCAL = ["knn30", "knn10", "ea100", "sea150", "sea50", "sea15"]          # k-NN and perplexity-Gaussian, besides the default itself
DENSE = ["vmf5", "angular", "linear", "vmf20"]                           # fixed kernels of the cosine, every pair weighted
SHORT = {"knn10": "10-NN", "knn15": "15-NN (default)", "knn30": "30-NN", "ea100": "entropic 100", "sea15": "SNEkhorn 15",
         "sea50": "SNEkhorn 50", "sea150": "SNEkhorn 150", "vmf5": "vMF κ = 5", "vmf20": "vMF κ = 20"}
KS = [4, 8, 16, 32, 64, 128, 256]
SPLIT_NETS = ["c10_s0", "c10_s1", "r56s0", "v16s0", "c100_s0", "svhn_s0", "rand_s0", "init_s0"]
PAIR_NETS = ["c10_s1", "r56s0", "v16s0", "c100_s0", "svhn_s0", "rand_s0", "init_s0"]
TS = [("t0_015625", 1 / 64, "1/64"), ("t0_0625", 1 / 16, "1/16"), ("t0_25", 1 / 4, "1/4"), ("t1", 1, "1"), ("t4", 4, "4"),
      ("t16", 16, "16"), ("t64", 64, "64")]
MKEY = {1 / 64: "0.015625", 1 / 16: "0.0625", 1 / 4: "0.25", 1: "1", 4: "4", 16: "16", 64: "64"}
# The fit maps B onto A (rob/metrics.py compare(): x = B, y = A, fitted = B · map), one map per layer of network B.
FITS = [f"Φ{sub('A')} ≈ Φ{sub('B')} Q", f"Φ{sub('A,ℓ')} ≈ s{sub('ℓ')} Φ{sub('B,ℓ')} Q", f"Φ{sub('A,ℓ')} ≈ Φ{sub('B,ℓ')} Q{sub('ℓ')}",
        f"Φ{sub('A,ℓ')} ≈ Φ{sub('B,ℓ')} M{sub('ℓ')}"]
FITS_TEX = [r"$\Phi_A \approx \Phi_B Q$", r"$\Phi_{A,\ell} \approx s_\ell\,\Phi_{B,\ell} Q$", r"$\Phi_{A,\ell} \approx \Phi_{B,\ell} Q_\ell$",
            r"$\Phi_{A,\ell} \approx \Phi_{B,\ell} M_\ell$"]
ALIGN = [("rotation", "one rotation Q", "Φ_A ≈ Φ_B Q"), ("scale", "+ scale per layer", "s_ℓ Φ_B,ℓ Q"),
         ("site_rotation", "rotation per layer", "Φ_B,ℓ Q_ℓ"), ("site_linear", "linear map per layer", "Φ_B,ℓ M_ℓ")]
ALIGN_NETS = [("v16s0", "VGG-16", "fig.ladder.v16s0."), ("c10_s1", "second seed", "pair.knn15.default.")]
CONTROLS = [("default", "default graph"), ("sites", "layer order permuted"), ("links", "coupling edges randomised")]


def aff(arm, field):
    return V(f"smooth.fresh.{arm}.{field}")


def spearman(xs, ys):
    """Spearman rank correlation with tied midranks (as rob/smooth_figures.py)."""
    def ranks(v):
        order, r, i = sorted(range(len(v)), key=lambda i: v[i]), [0.0] * len(v), 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    a, b = ranks(xs), ranks(ys)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    return sum((p - ma) * (q - mb) for p, q in zip(a, b)) / math.sqrt(sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))


# ---------------------------------------------------------------- 0 · the statistic
def fig_overlap():
    s = reworded(RS.sch_overlap(), [
        ("map A’s modes", "span of Φ" + sub("A")),
        ("map B’s modes", "span of Φ" + sub("B")),
        ("overlap = 1", "o = 1"), ("overlap = cos²θ", "o = cos²θ"), ("overlap = 0", "o = 0"), (">overlap = tr(", ">o = tr("),
    ], drop_note=True, aria="Schematic. Two K-dimensional subspaces drawn as lines through the origin. Same line: o = 1. Tilted by "
                            "angle theta: o = cos squared theta. Orthogonal: o = 0. Formula: o = trace of P_A P_B over K.")
    return s + rep.note("P_A = orthogonal projector onto the span of embedding A’s first K eigenvectors at one layer; o is averaged over layers",
                        "depends on the subspace only: rotating the eigenvectors inside it leaves P unchanged")


def ref_facts():
    """Chance levels: each raw overlap on the page is scored on a different number of images."""
    k = V("smooth.k")
    assert V("pair.knn15.default.design.k") == k
    new("chance.seed", k / (V("pair.knn15.default.design.n_test") - 1), 3,
        "c = K / (n − 1) with K = pair.knn15.default.design.k, n = pair.knn15.default.design.n_test")
    new("chance.split", k / (V("smooth.oos_images") - 1), 3, "c = K / (n − 1) with K = smooth.k, n = smooth.oos_images")
    new("recall.chance", V("smooth.neighbors") / (V("smooth.probe_images") - 1), 3,
        "smooth.neighbors / (n − 1) with n = smooth.probe_images: expected recall@15 of a random embedding")
    for kind, net in (("split", "c10_s0"), ("pair", "c10_s1")):
        c = RM["curves"][f"dev.knn15.{net}.default.{kind}"]["by_k"]["16"]["chance"]
        n = round(16 / c) + 1
        assert abs(16 / (n - 1) - c) < 1e-9, (kind, c)
        F.new(f"k.{kind}.images", n, f"{n:,}",
              f"n solving 16 / (n − 1) = robustness.measurements.json / curves['dev.knn15.{net}.default.{kind}'].by_k['16'].chance")
    draws = V("pair.knn15.default.design.draws")
    new("null.pool", draws + 1, None, "pair.knn15.default.design.draws + 1: the null draws and the measured value")
    new("null.order", math.ceil(.95 * (draws + 1)), None, "ceil(0.95 × (draws + 1)): rank of the threshold among the ordered values (rob/metrics.py calibrate)")
    scale_r = int(re.search(r"^SCALE_R = (\d+)", (ROOT / "spacetime.py").read_text(), re.M).group(1))
    new("method.scale_r", scale_r, None, "spacetime.py / SCALE_R: eigenvalues averaged for the per-layer scale c_ℓ")


def fig_ruler():
    """The two raw overlaps the page quotes most, each beside the chance level of the images it was scored on."""
    W, x0, x1 = 440, 20, 418
    X = lambda v: x0 + v * (x1 - x0)
    b = [T(0, 12, "subspace overlap o and its chance level c = K / (n − 1)", "xch-label")]
    rows = [("pair.knn15.default.fractional_overlap", "chance.seed", f"two seeds, n = {tx('pair.knn15.default.design.n_test')} images", 58),
            ("smooth.fresh.knn15.split16", "chance.split", f"two halves of the images, n = {tx('smooth.oos_images')} images", 120)]
    for key, ck, lab, y in rows:
        v, c = V(key), F.v(ck)
        b.append(T(x0, y - 20, lab, "xch-end", "start", "fill:var(--fg)"))
        b.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" style="stroke:var(--mute);stroke-width:1.6"/>')
        b.append(T(x0 - 6, y + 4, "0", "xch-tick", "end"))
        b.append(T(x1 + 6, y + 4, "1", "xch-tick", "start"))
        b.append(f'<line x1="{f1(X(.5))}" y1="{y}" x2="{f1(X(.5))}" y2="{y + 5}" style="stroke:var(--mute);stroke-width:1.2"/>')
        b.append(T(X(.5), y + 18, "0.5", "xch-tick", "middle"))
        b.append(f'<line x1="{f1(X(c))}" y1="{y - 10}" x2="{f1(X(c))}" y2="{y + 6}" style="stroke:var(--fg);stroke-width:1.4;stroke-dasharray:3 2"/>')
        b.append(T(x0, y + 18, f"chance c = {F.t(ck)}", "xch-end", "start", "fill:var(--ink-2)"))
        b.append(rep._dot(X(v), y, COL["default"], 4.6))
        b.append(T(X(v), y - 10, tx(key), "xch-end", "middle", f"fill:{COL['default']};font-weight:650"))
    b.append(rep.formula(W / 2, 166, f"{OADJ} = (o − c) / (1 − c)", "middle", 14))
    b.append(T(W / 2, 184, "chance-adjusted overlap, per layer: 0 = chance, 1 = identical", "xch-end", "middle", "fill:var(--ink-2)"))
    return rep.svg(W, 192, "Two number lines from 0 to 1 for the subspace overlap o at K = 16. Two seeds, scored on "
                   f"{tx('pair.knn15.default.design.n_test')} held-out images: {tx('pair.knn15.default.fractional_overlap')}, chance "
                   f"{F.t('chance.seed')}. Two halves of the probe images, scored on {tx('smooth.oos_images')} held-out images: "
                   f"{tx('smooth.fresh.knn15.split16')}, chance {F.t('chance.split')}. The chance-adjusted overlap is o minus c over 1 minus c.",
                   620, b) + rep.note("each plot says whether it shows o (as measured) or o_adj (chance-adjusted)")


# ---------------------------------------------------------------- 1 · affinity kernel
def fig_affinity_sch():
    """Three families of affinity kernel round one image (after round_schem.sch_affinity; kit colours and names)."""
    W, b = 400, []
    rng = [(0.0, 18), (0.7, 24), (1.5, 21), (2.3, 26), (3.1, 19), (3.8, 30), (4.6, 34), (5.4, 24),
           (0.35, 44), (1.1, 52), (2.0, 48), (2.75, 56), (3.5, 46), (4.25, 58), (5.0, 50), (5.8, 54)]
    fam = [("knn", "k-NN graph", f"K{sub('ij')} ∈ {{0, 1}}", ["k = 10, 15, 30", "15 = default"]),
           ("gauss", "Gaussian", f"K{sub('ij')} = e{sup('−d²/ε')}", ["ε set by perplexity", "15, 50, 100, 150"]),
           ("dense", "all pairs", f"K{sub('ij')} &gt; 0 for every pair", [f"vMF e{sup('κ(cos − 1)')}, κ = 5, 20", "1 − arccos/π;  1 + cos"])]
    for p, (f, nm, form, lines) in enumerate(fam):
        col = rep.FAMILY_COLOUR[f]
        cx, cy = 66 + p * 134, 80
        for i, (a, r) in enumerate(rng):
            x, y = cx + r * math.cos(a), cy + r * .9 * math.sin(a)
            op = (.9 if i < 8 else 0) if p == 0 else max(.08, math.exp(-((r - 16) / 16) ** 2)) if p == 1 else .25 + .35 * (1 - r / 60)
            if op:
                b.append(rep.L(cx, cy, x, y, f"stroke:{col};stroke-width:2.2;opacity:{f1(op)}"))
            b.append(rep.C(x, y, 3.6, "var(--mute)"))
        b.append(rep.C(cx, cy, 5.2, "var(--fg)"))
        b.append(T(cx, 14, nm, "xch-label", "middle", f"fill:{col}"))
        b.append(T(cx, 152, form, "xch-end", "middle", "font-style:italic;fill:var(--fg)"))
        for j, ln in enumerate(lines):
            b.append(T(cx, 170 + j * 15, ln, "xch-end", "middle"))
    b.append(rep.L(8, 198, W - 8, 198, "stroke:var(--line);stroke-width:1"))
    b.append(rep.formula(W / 2, 222, f"{OADJ}(Φ, Φ{sub('15-NN')})  and  {OADJ}({PHI_L}, PCA{sub('ℓ')}),   K = {tx('smooth.k')}", "middle", 14))
    s = rep.svg(W, 246, "Schematic: one image and its neighbours under three families of affinity kernel. k-NN graph: edges to the k "
                "nearest, k = 10, 15 (default), 30. Gaussian: weights e to the minus d squared over epsilon, with the bandwidth set by "
                "perplexity 15, 50, 100 or 150 (entropic and SNEkhorn). All pairs: every pair weighted, by the von Mises–Fisher kernel "
                "e to the kappa (cos − 1), by 1 − arccos over pi, or by 1 + cos. The 16-dimensional subspace of each joint embedding is "
                "compared with that of the 15-NN embedding, and each layer's block of the joint embedding with per-layer PCA.", 520, b)
    return s + rep.note("Φ_ℓ: layer ℓ’s block of the joint (coupled) embedding Φ; PCA_ℓ: the layer’s leading K principal directions",
                        "every kernel is Sinkhorn-normalised; eigenvectors and coupling as in the default")


KROWS = ["knn10", "knn15", "knn30", "ea100", "sea15", "sea50", "sea150", "vmf5", "vmf20", "angular", "linear"]
KLABEL = rep.KERNEL_LABEL.get


def fig_affinity():
    pca_recall = V("smooth.fresh.literal.pca_unit_recall15")
    cols = [
        {"title": [f"{OADJ} of Φ with", "15-NN Φ"], "lo": 0, "hi": 1, "ticks": [0, .5, 1], "get": lambda a: aff(a, "map_knn15"), "values": False},
        {"title": [f"{OADJ} of {PHI_L} with", "per-layer PCA"], "lo": 0, "hi": 1, "ticks": [0, .5, 1], "get": lambda a: aff(a, "pca_unit_joint"),
         "values": False},
        {"title": ["recall@15, cosine", "neighbours"], "lo": 0, "hi": .5, "ticks": [0, .25, .5], "get": lambda a: aff(a, "recall15"),
         "values": False, "refs": [(pca_recall, f"PCA: {tx('smooth.fresh.literal.pca_unit_recall15')}")]},
    ]
    label = ("Dot plot, 11 affinity kernels in rows, three columns. Chance-adjusted subspace overlap of the joint embedding with the 15-NN "
             f"embedding: {tx('smooth.fresh.knn10.map_knn15')} for 10-NN, {tx('smooth.fresh.knn30.map_knn15')} for 30-NN, "
             f"{tx('smooth.fresh.sea15.map_knn15')} to {tx('smooth.fresh.ea100.map_knn15')} for entropic and SNEkhorn kernels, "
             f"{tx('smooth.fresh.vmf20.map_knn15')} to {tx('smooth.fresh.vmf5.map_knn15')} for all-pairs kernels. Chance-adjusted overlap of "
             f"each layer's block of the joint embedding with per-layer PCA: {tx('smooth.fresh.knn15.pca_unit_joint')} for 15-NN, "
             f"{tx('smooth.fresh.angular.pca_unit_joint')} and {tx('smooth.fresh.linear.pca_unit_joint')} for 1 − arccos/π and 1 + cos, "
             f"{tx('smooth.fresh.vmf20.pca_unit_joint')} for vMF κ = 20; between {F.t('kernel.pca_joint.min')} and {F.t('kernel.pca_joint.max')} "
             f"for all 11. Recall at 15 of activation-cosine neighbours in the joint coordinates: {tx('smooth.fresh.knn15.recall15')} for 15-NN, "
             f"{tx('smooth.fresh.vmf20.recall15')} to {tx('smooth.fresh.linear.recall15')} for all-pairs kernels, "
             f"{tx('smooth.fresh.literal.pca_unit_recall15')} for per-layer PCA.")
    return rep.rowplot([(a, KLABEL(a)) for a in KROWS], cols, label=label, W=548, lw=174, rh=19, gapx=30,
                       row_colour=lambda a: KERNEL_COLOUR[a], default="knn15", breaks=[3, 7])


# ---------------------------------------------------------------- 2 · split-half overlap and recall against per-layer PCA
def fig_split_sch():
    s = reworded(RS.sch_split(), [
        ("map from half 1", "Φ from half 1"), ("map from half 2", "Φ from half 2"), (">split-half = tr(", ">o = tr("),
    ], drop_note=True, aria="Schematic: the probe images are cut into two disjoint halves; an embedding is built from each half; "
                            "both are extended to the same held-out images and their 16-dimensional subspaces compared. o = trace of "
                            "P_half1 P_half2 over 16.")
    return s + rep.note(f"split-half o: disjoint halves of {tx('smooth.half_images')} images, both extended to the same "
                        f"{tx('smooth.oos_images')} held-out images; chance c = {F.t('chance.split')}",
                        f"recall@15: share of an image’s {tx('smooth.neighbors')} nearest neighbours by activation cosine that are among its "
                        f"{tx('smooth.neighbors')} nearest in Φ_ℓ; a random embedding gives {F.t('recall.chance')}")


def fig_tradeoff():
    """Every kernel, and per-layer PCA with no graph, on the two scores at once."""
    lab = {"vmf20": dict(dx=8, dy=4), "sea15": dict(dx=8, dy=8), "knn10": dict(dx=9, dy=4), "knn15": dict(dx=12, dy=5),
           "sea50": dict(dx=-8, anchor="end", dy=6), "ea100": dict(dx=-7, dy=-7, anchor="end"), "knn30": dict(dx=9, dy=1),
           "sea150": dict(dx=-8, anchor="end", dy=4), "vmf5": dict(dx=8, dy=10), "angular": dict(dx=12, dy=1)}
    pts = []
    for a in ARMS:
        o = {"x": aff(a, "recall15"), "y": aff(a, "split16"), "colour": KERNEL_COLOUR[a], "ring": a == "knn15", "label": SHORT.get(a),
             "title": f"{rep.KERNEL_LABEL[a]}: split-half o {tx(f'smooth.fresh.{a}.split16')}, recall@15 {tx(f'smooth.fresh.{a}.recall15')}"}
        o.update(lab.get(a, {}))
        pts.append(o)
    pts[ARMS.index("angular")]["label"] = "1 − arccos/π and 1 + cos (2 kernels)"
    pr, ps = V("smooth.fresh.literal.pca_unit_recall15"), V("smooth.fresh.literal.pca_unit_split_overlap")
    pts.append({"x": pr, "y": ps, "colour": "var(--fg)", "hollow": True, "r": 5.5, "label": ["per-layer PCA,", "no graph"], "ink": "var(--fg)",
                "bold": True, "dx": -9, "dy": -24, "anchor": "end", "title": "per-layer PCA"})

    def under(X, Y):
        x1, y1 = X(aff("knn15", "recall15")), Y(aff("knn15", "split16"))
        x2, y2 = X(aff("knn30", "recall15")), Y(aff("knn30", "split16"))
        d = math.hypot(x2 - x1, y2 - y1)
        ux, uy = (x2 - x1) / d, (y2 - y1) / d
        return [RS.arrow(x1 + 8 * ux, y1 + 8 * uy, x2 - 7 * ux, y2 - 7 * uy, "var(--fg)", 1.5, 6)]

    xax = rep.ax_lin(.1, .45, [.1, .2, .3, .4], "recall@15 of activation-cosine neighbours in " + PHI_L)
    yax = {"lo": .6, "hi": 1, "ticks": [.6, .7, .8, .9, 1], "label": "split-half subspace overlap o",
           "sub": f"o as measured on {tx('smooth.oos_images')} held-out images, chance {F.t('chance.split')}"}
    label = ("Scatter of 11 affinity kernels and of per-layer PCA: split-half subspace overlap against recall at 15 of activation-cosine "
             f"neighbours. 15-NN: {tx('smooth.fresh.knn15.split16')} and {tx('smooth.fresh.knn15.recall15')}. 30-NN: "
             f"{tx('smooth.fresh.knn30.split16')} and {tx('smooth.fresh.knn30.recall15')}. Per-layer PCA with no graph: "
             f"{tx('smooth.fresh.literal.pca_unit_split_overlap')} and {tx('smooth.fresh.literal.pca_unit_recall15')}, above all seven k-NN and "
             f"Gaussian kernels on both. The all-pairs kernels 1 − arccos/π, 1 + cos and vMF κ = 5 have split-half overlap "
             f"{tx('smooth.fresh.angular.split16')}, {tx('smooth.fresh.linear.split16')} and {tx('smooth.fresh.vmf5.split16')} and recall "
             f"{tx('smooth.fresh.angular.recall15')}, {tx('smooth.fresh.linear.recall15')} and {tx('smooth.fresh.vmf5.recall15')}.")
    return rep.scatter(pts, xax, yax, label=label, Ht=360, under=under,
                       hrefs=[(ps, f"PCA: {tx('smooth.fresh.literal.pca_unit_split_overlap')}", {"dy": -5, "side": "left"})],
                       vrefs=[(pr, f"PCA: {tx('smooth.fresh.literal.pca_unit_recall15')}")],
                       notes=[(.104, .684, "arrow: 15 → 30 neighbours", "start", "fill:var(--fg)"),
                              (.104, .666, f"o {tx('smooth.fresh.knn15.split16')} → {tx('smooth.fresh.knn30.split16')}", "start", "fill:var(--fg)"),
                              (.104, .648, f"recall {tx('smooth.fresh.knn15.recall15')} → {tx('smooth.fresh.knn30.recall15')}", "start", "fill:var(--fg)")])


# ---------------------------------------------------------------- 3 · number of eigenvectors
def kcurve(net, kind, field="excess"):
    return [(k, V(f"k.{kind}.{net}.k{k}.{field}")) for k in KS]


def fig_k_sch():
    """The first K eigenvectors of the joint Laplacian (a sketch: the eigenvalues are not saved), and the statistic as a function of K."""
    W, b = 300, []
    x0, x1, y, n = 12, 288, 66, 64
    b.append(T(x0, 12, "eigenvalues of the joint Laplacian 𝓛" + sub("t") + ",", "xch-end"))
    b.append(T(x0, 26, "smallest first  (sketch, not data)", "xch-end"))
    for i in range(n):
        h = 4 + 34 * (1 - math.exp(-i / 18))
        b.append(f'<rect x="{f1(x0 + (x1 - x0) * i / n)}" y="{f1(y - h)}" width="{f1((x1 - x0) / n - 1)}" height="{f1(h)}" style="fill:var(--mute);opacity:.55"/>')
    for j, (K, t_) in enumerate(((4, "Φ = first K = 4 eigenvectors"), (16, "K = 16 (default)"), (48, "K = 64 … 256"))):
        xe, yy = x0 + (x1 - x0) * K / n, y + 13 + 16 * j
        b.append(rep.L(x0, yy, xe, yy, f"stroke:{COL['default']};stroke-width:3"))
        b.append(T(xe + 5, yy + 4, t_, "xch-end", style=f"fill:{COL['default']}" + (";font-weight:650" if K == 16 else "")))
    b.append(rep.formula(W / 2, 142, f"o(K) = tr(P{sub('A,K')} P{sub('B,K')}) / K", "middle", 14))
    b.append(rep.formula(W / 2, 164, "c(K) = K / (n − 1)", "middle", 14))
    b.append(rep.formula(W / 2, 186, f"{OADJ}(K) = (o − c) / (1 − c)", "middle", 14))
    return rep.svg(W, 196, "Schematic, not data: the eigenvalues of the joint Laplacian in increasing order, with nested brackets for the "
                   "first 4, 16 and 64 to 256 eigenvectors. Subspace overlap o of K is the trace of P_A,K P_B,K over K; chance c of K is "
                   "K over n minus 1; plotted is the chance-adjusted overlap, o minus c over 1 minus c.", 400, b) + rep.note(
        "A, B: two halves of the images (first plot) or two networks (second plot); n: images scored",
        "o compares whole K-dimensional subspaces: it does not say which eigenvectors agree")


def fig_k_split():
    ser = [{"pts": kcurve(n, "split"), "colour": COL["other"], "width": 1.1, "title": NET_LABEL[n]} for n in SPLIT_NETS[1:-1]]
    ser.append({"pts": kcurve("init_s0", "split"), "colour": "var(--fg)", "width": 1.8, "dash": "2 3", "title": NET_LABEL["init_s0"]})
    ser.append({"pts": kcurve("c10_s0", "split"), "colour": COL["default"], "width": 2.6, "dots": True, "ring": 16})
    assert SPLIT_NETS[-1] == "init_s0" and SPLIT_NETS[0] == "c10_s0"
    yax = {"lo": 0, "hi": 1, "ticks": [0, .5, 1], "label": f"split-half overlap {OADJ}",
           "sub": f"two halves of the images · n = {F.t('k.split.images')} held-out images"}
    label = ("Line chart: chance-adjusted split-half subspace overlap against the number of eigenvectors K, 4 to 256, for eight "
             f"networks, scored on {F.t('k.split.images')} held-out images. Reference ResNet-20: {tx('k.split.c10_s0.k4.excess')} at K = 4, "
             f"{tx('k.split.c10_s0.k16.excess')} at 16, {tx('k.split.c10_s0.k32.excess')} at 32, {tx('k.split.c10_s0.k64.excess')} at 64, "
             f"{tx('k.split.c10_s0.k256.excess')} at 256. The untrained network: {tx('k.split.init_s0.k16.excess')} at 16, "
             f"{tx('k.split.init_s0.k32.excess')} at 32, {tx('k.split.init_s0.k64.excess')} at 64. The other six networks follow the same "
             "curve. A line at 0.5 marks a chosen guide.")
    ink = "fill:var(--fg)"
    return rep.lineplot(ser, rep.ax_K(label="K, number of eigenvectors (log)"), yax, label=label, W=330, Ht=262, right=12, maxw=520,
                        hrefs=[(.5, "0.5: a chosen guide", {"side": "left", "dy": -5})],
                        notes=[(4.4, .33, f"at K = {F.t('k.largest_half')}:", "start", "fill:var(--ink-2)"),
                               (4.4, .245, f"reference ResNet-20  {tx('k.split.c10_s0.k32.excess')}", "start", f"fill:{COL['default']};font-weight:650"),
                               (4.4, .16, f"untrained (dotted)  {tx('k.split.init_s0.k32.excess')}", "start", ink),
                               (4.4, .075, f"{len(SPLIT_NETS) - 2} other networks (grey)", "start", "fill:var(--ink-2)")])


def fig_k_pair():
    ser = []
    for n in PAIR_NETS:
        ser.append({"pts": kcurve(n, "pair"), "colour": NET_COLOUR[n], "width": 2.4 if n == "c10_s1" else 1.5,
                    "dash": NET_DASH.get(n), "label": NET_LABEL[n], "title": NET_LABEL[n]})
    yax = {"lo": 0, "hi": 1, "ticks": [0, .5, 1], "label": f"overlap {OADJ} with the reference ResNet-20",
           "sub": f"n = {F.t('k.pair.images')} images · {tx('fig.k.pair.excess_nonincreasing')} of {tx('fig.k.pair.n')} curves never increase with K"}
    label = ("Line chart: chance-adjusted subspace overlap between the reference ResNet-20 and seven other networks against K, on "
             f"{F.t('k.pair.images')} images. At K = 16: " + ", ".join(f"{NET_LABEL[n]} {tx(f'k.pair.{n}.k16.excess')}" for n in PAIR_NETS)
             + f". {tx('fig.k.pair.excess_nonincreasing')} of the {tx('fig.k.pair.n')} curves never increase with K.")
    return rep.lineplot(ser, rep.ax_K(label="K, number of eigenvectors (log)"), yax, label=label, W=330, Ht=262, right=102, maxw=520,
                        leaders=True)


def k_facts():
    for k in (16, 32, 64):
        n = sum(V(f"k.split.{net}.k{k}.excess") >= .5 for net in SPLIT_NETS)
        new(f"k.above_half.k{k}", n, None, f"number of the 8 networks with k.split.<net>.k{k}.excess ≥ 0.5")
    new("k.nets", len(SPLIT_NETS), None, "networks with a split-half curve (k.split.*)")
    # is the order of the seven networks by overlap with the reference the same at every K?
    orders = {k: tuple(sorted(PAIR_NETS, key=lambda n: -V(f"k.pair.{n}.k{k}.excess"))) for k in KS}
    same = [k for k in KS if orders[k] == orders[16]]
    new("k.order.same_as_16", len(same), None, "number of K in 4…256 at which the seven networks rank by k.pair.<net>.k<K>.excess as at K = 16")
    F.new("k.order.same_list", same, ", ".join(str(k) for k in same), "the K at which that rank order equals the order at K = 16")
    new("k.count", len(KS), None, "number of K values measured")
    new("k.largest_half", max(k for k in KS if V(f"k.split.c10_s0.k{k}.excess") >= .5), None,
        "largest K in 4…256 with k.split.c10_s0.k<K>.excess ≥ 0.5 (reference network)")
    new("k.first_none", min(k for k in KS if all(V(f"k.split.{net}.k{k}.excess") < .5 for net in SPLIT_NETS)), None,
        "smallest K in 4…256 at which no network has k.split.<net>.k<K>.excess ≥ 0.5")
    assert F.v("k.largest_half") == 32 and F.v("k.first_none") == 64 and F.v("k.above_half.k16") == len(SPLIT_NETS)
    assert V("k.split.init_s0.k32.excess") >= .5, "the untrained network no longer passes at K = 32: rewrite the K panel"


# ---------------------------------------------------------------- 4 · coupling
def fig_coupling_sch():
    s = reworded(RS.sch_coupling(), [], drop_note=True)
    return s + rep.note("L_ℓ: graph Laplacian of layer ℓ; Δ_path joins each image to itself in the next layer",
                        "t from t*/64 to 64 t* (t* = default); also t = 0 (each layer embedded alone) and one operator averaged over layers")


COUP_NETS = ["r56s0", "c100-s0", "v16s0", "svhn-s0", "rand-s0", "init-s0"]


def fig_coupling():
    seed = [(t, V(f"coupling.seed.{k}.overlap")) for k, t, _ in TS]
    sep, avg = V("coupling.seed.tseparate.overlap"), V("coupling.seed.taverage.overlap")
    ser, marks = [], []
    for net in COUP_NETS:
        st, key = RM["couplings"][net]["settings"], net.replace("-", "_")
        pts = [(t, st[MKEY[t]]["fractional_overlap"]["observed"]) for _, t, _ in TS]
        ser.append({"pts": pts, "colour": NET_COLOUR[key], "width": 1.3, "dash": NET_DASH.get(key), "label": NET_LABEL[key], "title": NET_LABEL[key]})
        bx, by = max(pts, key=lambda q: q[1])
        marks.append({"x": bx, "y": by, "colour": NET_COLOUR[key], "r": 3, "title": f"{NET_LABEL[key]}: highest at {bx:g} t*"})
    ser.append({"pts": seed, "colour": COL["default"], "width": 2.6, "dots": True, "ring": 1, "label": "second seed"})
    best = max(seed, key=lambda q: q[1])
    xax = rep.ax_t([t for _, t, _ in TS], [s for _, _, s in TS], zero="0", tail="averaged", label="inter-layer coupling t / t*  (log; t* = default)")
    yax = {"lo": 0, "hi": 1, "ticks": [0, .5, 1], "label": "subspace overlap o with the reference ResNet-20",
           "sub": f"o as measured on {tx('pair.knn15.default.design.n_test')} held-out images, chance {F.t('chance.seed')} · small dot: a line’s maximum"}
    marks += [
        {"x": 0, "y": sep, "colour": COL["default"], "hollow": True, "dx": -8, "dy": -50, "anchor": "start",
         "label": [f"t = 0: {tx('coupling.seed.tseparate.overlap')}", "each layer alone;", "not the t → 0 limit"]},
        {"x": "tail", "y": avg, "colour": COL["default"], "hollow": True, "dx": 14, "dy": -50, "anchor": "end",
         "label": ["one operator", "averaged over", f"layers: {tx('coupling.seed.taverage.overlap')}"]},
    ]
    ink = f"fill:{COL['default']};font-weight:650"
    notes = [
        (1, seed[3][1] + .06, f"t*: {tx('coupling.seed.t1.overlap')}", "middle", ink),
        (best[0], best[1] + .05, f"{tx('coupling.seed.t4.overlap')}", "start", ink),
        (1 / 64, seed[0][1] - .085, f"{tx('coupling.seed.t0_015625.overlap')}", "middle", ink),
    ]
    assert best[0] == 4, "the seed curve no longer peaks at 4 t*: rewrite the labels"
    label = ("Line chart: subspace overlap between the reference ResNet-20 and seven other networks against the inter-layer coupling t "
             f"over the default t*, from 1/64 to 64 on a log scale. Second seed: {tx('coupling.seed.t0_015625.overlap')} at 1/64, "
             f"{tx('coupling.seed.t1.overlap')} at the default, {tx('coupling.seed.t4.overlap')} at 4, {tx('coupling.seed.t64.overlap')} at 64. "
             f"Detached points for the second seed: t = 0, each layer embedded alone, {tx('coupling.seed.tseparate.overlap')}; one operator "
             f"averaged over layers, {tx('coupling.seed.taverage.overlap')}. The other six networks: "
             + ", ".join(f"{NET_LABEL[n.replace('-', '_')]} {F.t(f'coupling.{n}.t1')} at the default and {F.t(f'coupling.{n}.t4')} at 4" for n in COUP_NETS)
             + f". {F.t('coupling.peak_at_4')} of the {F.t('coupling.pairs')} lines are highest at 4 t*, including the untrained and "
             "shuffled-label networks; VGG-16 is highest at 16 t*.")
    return rep.lineplot(ser, xax, yax, label=label, marks=marks, notes=notes, W=484, Ht=290, right=104, left=30, leaders=True)


def fig_card():
    """The overview card's figure: seed overlap against the coupling, with the uncoupled reference."""
    seed = [(t, V(f"coupling.seed.{k}.overlap")) for k, t, _ in TS]
    sep = V("coupling.seed.tseparate.overlap")
    xax = rep.ax_t([t for _, t, _ in TS], ["1/64", "", "", "1", "", "", "64"], zero="0", label="inter-layer coupling t / t*  (log)")
    yax = {"lo": 0, "hi": 1, "ticks": [0, .5, 1], "label": "subspace overlap o of two seeds"}
    ink = f"fill:{COL['default']};font-weight:650"
    marks = [{"x": 0, "y": sep, "colour": COL["default"], "hollow": True, "dx": 8, "dy": -10, "anchor": "end",
              "label": [tx("coupling.seed.tseparate.overlap")], "ink": COL["default"]}]
    notes = [(1, seed[3][1] + .08, f"default t*: {tx('coupling.seed.t1.overlap')}", "middle", ink),
             (1, .30, "t = 0, each layer alone → default t*:", "middle", "fill:var(--ink-2)"),
             (1, .19, f"{tx('coupling.seed.tseparate.overlap')} → {tx('coupling.seed.t1.overlap')}", "middle", "fill:var(--fg);font-weight:650")]
    label = (f"Line chart: subspace overlap between two seeds against the inter-layer coupling. {tx('coupling.seed.tseparate.overlap')} with "
             f"each layer embedded alone, {tx('coupling.seed.t1.overlap')} at the default coupling, {tx('coupling.seed.t4.overlap')} at 4 times "
             f"the default, {tx('coupling.seed.t64.overlap')} at 64 times.")
    return rep.lineplot([{"pts": seed, "colour": COL["default"], "width": 2.6, "dots": True, "ring": 1}], xax, yax, label=label,
                        marks=marks, notes=notes, W=320, Ht=186, right=12, left=30, maxw=400)


def coupling_facts():
    seed = {k: V(f"coupling.seed.{k}.overlap") for k, _, _ in TS}
    new("coupling.best_minus_default", max(seed.values()) - seed["t1"], 3, "max over t of coupling.seed.<t>.overlap, minus coupling.seed.t1.overlap")
    new("coupling.default_minus_separate", seed["t1"] - V("coupling.seed.tseparate.overlap"), 3,
        "coupling.seed.t1.overlap − coupling.seed.tseparate.overlap")
    peaks = {}
    for net in ["c10-s1", "r56s0", "c100-s0", "v16s0", "svhn-s0", "rand-s0", "init-s0"]:
        st = RM["couplings"][net]["settings"]
        vals = {t: st[MKEY[t]]["fractional_overlap"]["observed"] for _, t, _ in TS}
        peaks[net] = max(vals, key=vals.get)
        for k, t, _ in TS:
            F.new(f"coupling.{net}.{k}", vals[t], rnd(vals[t], 3),
                  f"robustness.measurements.json / couplings['{net}'].settings['{MKEY[t]}'].fractional_overlap.observed")
        for name in ("separate", "average"):
            v = st[name]["fractional_overlap"]["observed"]
            F.new(f"coupling.{net}.{name}", v, rnd(v, 3), f"robustness.measurements.json / couplings['{net}'].settings['{name}'].fractional_overlap.observed")
    assert abs(F.v("coupling.c10-s1.t1") - seed["t1"]) < 1e-12, "measurements and facts disagree on the seed pair"
    new("coupling.peak_at_4", sum(t == 4 for t in peaks.values()), None, "number of the 7 network pairs whose overlap is highest at t = 4 t*")
    new("coupling.pairs", len(peaks), None, "network pairs with a coupling sweep")
    new("coupling.best_t", peaks["c10-s1"], None, "t / t* at which the overlap between the two seeds is highest")
    assert [n for n, t in peaks.items() if t != 4] == ["v16s0"] and peaks["v16s0"] == 16, peaks
    new("coupling.v16.best_t", peaks["v16s0"], None, "t / t* at which the overlap of VGG-16 with the reference is highest")
    cos = {t: V(f"coupling.seed.{k}.cosine") for k, t, _ in TS}
    new("coupling.cosine_best_t", max(cos, key=cos.get), None, "t / t* at which coupling.seed.<t>.cosine is highest")
    assert F.v("coupling.cosine_best_t") == 1, "the cosine between seeds no longer peaks at t*: rewrite the coupling panel"


# ---------------------------------------------------------------- 5 · nulls and controls
def fig_null_sch():
    s = reworded(RS.sch_null(), [
        ("shuffle seed B’s image labels,", "permute seed B’s image indices,"), ("recompute the score, many times", f"recompute s, {tx('smooth.permutations')} times"),
        (">free<", ">all<"), ("the null scores", "the null values"), ("“beyond class?”", "a stricter null"),
        ("s₉₅ = 95th", "q₉₅ = 95th"),
    ], drop_note=True, aria="Schematic: images 1 to 9 in three classes for seed A and seed B. The within-class null permutes seed B's "
                            "images only among images of the same class; the unrestricted null permutes them all. q_95 is the 95th "
                            "percentile of the null values. Third statistic, d: the cosine similarity of the differences between "
                            "consecutive layers, after the same rotation Q.")
    d = f"d = cos(Φ{sub('A,ℓ+1')} − Φ{sub('A,ℓ')}, (Φ{sub('B,ℓ+1')} − Φ{sub('B,ℓ')}) Q)"
    s, n = re.subn(r">calibrated = max\(0, .*?</text>", lambda m: ">" + d + "</text>", s, count=1, flags=re.S)
    assert n == 1, "sch_null: the formula line was not found"
    return s + rep.note(f"s = cos(Φ_A, Φ_B Q) on {tx('pair.knn15.default.design.n_test')} held-out images; Q: one orthogonal Procrustes rotation "
                        f"fitted on the other {tx('pair.knn15.default.design.n_train')}",
                        "d: the same cosine for the change from each layer to the next")


def fig_null():
    P = "pair.knn15."
    col = lambda title, stat: {"title": title, "lo": 0, "hi": 1, "ticks": [0, .5, 1], "get": lambda c: V(f"{P}{c}.{stat}"),
                               "null": lambda c: V(f"{P}{c}.within_class.{stat}.threshold95"), "null_label": "null q₉₅", "null_values": True}
    cols = [col(["subspace", "overlap o"], "fractional_overlap"), col(["cosine", "similarity s"], "rotation_cosine"),
            col(["layer-to-layer", "change, cosine d"], "rotation_displacement")]
    label = ("Dot plot, two seeds, three rows, three statistics, each with the 95th percentile of its within-class permutation null. "
             f"Default graph: subspace overlap {tx(P + 'default.fractional_overlap')} (null {tx(P + 'default.within_class.fractional_overlap.threshold95')}), "
             f"cosine similarity after one rotation {tx(P + 'default.rotation_cosine')} (null {tx(P + 'default.within_class.rotation_cosine.threshold95')}), "
             f"cosine of the change between consecutive layers {tx(P + 'default.rotation_displacement')} (null "
             f"{tx(P + 'default.within_class.rotation_displacement.threshold95')}). Layer order permuted: {tx(P + 'sites.fractional_overlap')}, "
             f"{tx(P + 'sites.rotation_cosine')} and {tx(P + 'sites.rotation_displacement')}. Coupling edges randomised: "
             f"{tx(P + 'links.fractional_overlap')}, {tx(P + 'links.rotation_cosine')} and {tx(P + 'links.rotation_displacement')}.")
    return rep.rowplot(CONTROLS, cols, label=label, W=556, lw=182, rh=40, gapx=22,
                       row_sub={"default": "as in the method", "sites": "graph on shuffled layers", "links": "image → random image"})


# ---------------------------------------------------------------- 6 · alignment family
def fig_align_sch():
    """The four alignment families of the plot's rows, each fitting more parameters than the one above."""
    W, b = 400, []
    par = ["K(K − 1)/2", "+ L", "L · K(K − 1)/2", "L · K²"]
    b.append(T(14, 12, "map fitted from B to A", "xch-end"))
    b.append(T(170, 12, f"fit on {tx('pair.knn15.default.design.n_train')} images", "xch-end"))
    b.append(T(W - 14, 12, "parameters", "xch-end", "end"))
    for i, ((_, nm, fit), pr) in enumerate(zip(ALIGN, par)):
        y = 36 + i * 34
        b.append(f'<rect x="6" y="{y - 15}" width="{W - 12}" height="29" rx="5" style="fill:var(--surface);stroke:var(--line)"/>')
        b.append(T(14, y + 3, f"{i + 1} · {nm}", "xch-label"))
        b.append(T(170, y + 2, FITS[i], "xch-end", style="font-style:italic;fill:var(--fg)"))
        b.append(T(W - 14, y + 3, pr, "xch-end", "end"))
    b.append(rep.formula(W / 2, 190, f"s = cos(Φ{sub('A')}, fitted Φ{sub('B')})", "middle", 15))
    s = rep.svg(W, 200, "Schematic: four ways to map embedding B onto embedding A, each fitting more parameters. 1: one orthogonal "
                "rotation Q for all layers (Procrustes), K(K−1)/2 parameters. 2: plus one scale per layer, L more. 3: one rotation per "
                "layer. 4: one linear map per layer, L times K squared. s is the Frobenius cosine similarity between embedding A and the "
                "fitted embedding B on held-out images.", 520, b)
    return s + rep.note(f"s: Frobenius cosine on the {tx('pair.knn15.default.design.n_test')} images not used for the fit, after matching the "
                        "layers of B to those of A by dynamic time warping; row 1 is orthogonal Procrustes",
                        f"K = {tx('smooth.k')}, L = layers of network B; the null is refitted with the same map for every permutation")


def fig_align():
    def col(net, lab, pre):
        return {"title": f"{lab}: cosine s", "lo": .4, "hi": 1, "ticks": [.4, .6, .8, 1], "get": lambda a: V(f"{pre}{a}_cosine"),
                "null": lambda a: F.v(f"align.{net}.{a}.threshold95"), "null_label": "null q₉₅", "null_values": True}
    cols = [col(*n) for n in ALIGN_NETS]
    label = ("Dot plot: Frobenius cosine similarity with the reference ResNet-20 after four families of fitted map, each with the 95th "
             "percentile of its within-class permutation null. " + " ".join(
                 f"{lab}: " + ", ".join(f"{tx(f'{pre}{a}_cosine')} (null {F.t(f'align.{net}.{a}.threshold95')})" for a, _, _ in ALIGN) + "."
                 for net, lab, pre in ALIGN_NETS) + " Rows: one rotation, plus scale per layer, rotation per layer, linear map per layer.")
    return rep.rowplot([(a, f"{i + 1} · {lab}") for i, (a, lab, _) in enumerate(ALIGN)], cols, label=label, W=516, lw=174, rh=40, gapx=26)


def align_facts():
    for net, lab, pre in ALIGN_NETS:
        pair = RM["pairs"][f"dev.knn15.{net}.default"]
        for a, _, _ in ALIGN:
            assert abs(pair["observed"][f"{a}_cosine"] - V(f"{pre}{a}_cosine")) < 1e-12, (net, a)
            for fld in ("threshold95", "calibrated"):
                v = pair["within_class"][f"{a}_cosine"][fld]
                F.new(f"align.{net}.{a}.{fld}", v, rnd(v, 3),
                      f"robustness.measurements.json / pairs['dev.knn15.{net}.default'].within_class.{a}_cosine.{fld}")
        short = {"v16s0": "v16", "c10_s1": "seed"}[net]
        new(f"align.{short}.gain", V(f"{pre}site_linear_cosine") - V(f"{pre}rotation_cosine"), 3,
            f"{pre}site_linear_cosine − {pre}rotation_cosine")
        new(f"align.{short}.null_gain", F.v(f"align.{net}.site_linear.threshold95") - F.v(f"align.{net}.rotation.threshold95"), 3,
            f"align.{net}.site_linear.threshold95 − align.{net}.rotation.threshold95")
    assert abs(F.v("align.c10_s1.rotation.threshold95") - V("pair.knn15.default.within_class.rotation_cosine.threshold95")) < 1e-12
    path = RM["pairs"]["dev.knn15.v16s0.default"]["path"]["dtw"]["path"]
    src = "robustness.measurements.json / pairs['dev.knn15.v16s0.default'].path.dtw.path"
    new("align.v16.layers_a", len({i for i, _ in path}), None, "reference layers in " + src)
    new("align.v16.layers_b", len({j for _, j in path}), None, "distinct VGG-16 layers in " + src)
    new("align.v16.repeated", len(path) - len({j for _, j in path}), None, "VGG-16 layers matched more than once in " + src)


def kernel_facts():
    lo = min(LOCAL, key=lambda a: aff(a, "map_knn15"))
    hi = max(LOCAL, key=lambda a: aff(a, "map_knn15"))
    src = "smooth.fresh.<arm>.map_knn15 over 10-NN, 30-NN, entropic 100, SNEkhorn 15/50/150"
    new("kernel.local.min", aff(lo, "map_knn15"), 2, "min of " + src)
    new("kernel.local.max", aff(hi, "map_knn15"), 2, "max of " + src)
    src = "smooth.fresh.<arm>.map_knn15 over vMF κ 5 and 20, 1 − arccos/π, 1 + cos"
    new("kernel.dense.min", min(aff(a, "map_knn15") for a in DENSE), 2, "min of " + src)
    new("kernel.dense.max", max(aff(a, "map_knn15") for a in DENSE), 2, "max of " + src)
    src = "smooth.fresh.<arm>.pca_unit_joint over the 11 kernels (each layer's block of the joint embedding against per-layer PCA)"
    new("kernel.pca_joint.min", min(aff(a, "pca_unit_joint") for a in ARMS), 2, "min of " + src)
    new("kernel.pca_joint.max", max(aff(a, "pca_unit_joint") for a in ARMS), 2, "max of " + src)
    seven = LOCAL + ["knn15"]
    ps, pr = V("smooth.fresh.literal.pca_unit_split_overlap"), V("smooth.fresh.literal.pca_unit_recall15")
    below = [a for a in seven if aff(a, "split16") < ps and aff(a, "recall15") < pr]
    new("kernel.local.n", len(seven), None, "number of k-NN, entropic and SNEkhorn kernels")
    new("split.local_below_pca", len(below), None,
        "k-NN, entropic and SNEkhorn kernels with smooth.fresh.<arm>.split16 < smooth.fresh.literal.pca_unit_split_overlap and "
        "smooth.fresh.<arm>.recall15 < smooth.fresh.literal.pca_unit_recall15")
    assert len(below) == len(seven), "per-layer PCA no longer exceeds every k-NN and Gaussian kernel on both scores: rewrite the panel"
    new("split.dense_above_pca", sum(aff(a, "split16") > ps for a in DENSE), None,
        "all-pairs kernels with smooth.fresh.<arm>.split16 > smooth.fresh.literal.pca_unit_split_overlap")
    new("recall.below_pca", sum(aff(a, "recall15") < pr for a in ARMS), None,
        "kernels (of 11) with smooth.fresh.<arm>.recall15 < smooth.fresh.literal.pca_unit_recall15")
    new("kernel.n", len(ARMS), None, "affinity kernels compared")
    assert aff("knn30", "split16") > aff("knn15", "split16") and aff("knn30", "recall15") < aff("knn15", "recall15")
    split = [aff(a, "split16") for a in ARMS]
    assert abs(spearman(split, [aff(a, "pca_unit_independent") for a in ARMS])
               - V("smooth.fig.fresh.rho_all.split16.pca_unit_independent")) < 1e-9, "spearman() disagrees with the saved correlation"
    new("rho.split16.pca_unit_joint", spearman(split, [aff(a, "pca_unit_joint") for a in ARMS]), 2,
        "Spearman rank correlation, over the 11 kernels, of smooth.fresh.<arm>.split16 with smooth.fresh.<arm>.pca_unit_joint (computed here)")
    within = [a for a in ARMS if F.has("rob", f"affinity.dev.{a}.seed_within.calibrated")]
    vals = [V(f"affinity.dev.{a}.seed_within.calibrated") for a in within]
    new("within.n", len(within), None, "kernels with affinity.dev.<arm>.seed_within.calibrated (selection probe)")
    new("within.min", min(vals), 2, "min of affinity.dev.<arm>.seed_within.calibrated")
    new("within.max", max(vals), 2, "max of affinity.dev.<arm>.seed_within.calibrated")
    return within


# ---------------------------------------------------------------- the page
def summary():
    P = "pair.knn15.default."
    cards = [
        (rep.PROBE, [rep.card("none", "another dataset as probe", "–", "not varied: every probe is CIFAR-10 test images")]),
        (rep.GRAPH, [
            rep.card("mixed", f"affinity kernel, {F.tok('kernel.n')} tried", f"{F.tok('kernel.local.min')}–{F.tok('kernel.local.max')}",
                     "overlap o<sub>adj</sub> with the default Φ: k-NN and Gaussian kernels",
                     f"{PRE}-kernel", f"all-pairs kernels: {F.tok('kernel.dense.min')}–{F.tok('kernel.dense.max')}"),
            rep.card("against", "the same kernels against per-layer PCA", f"{F.tok('split.local_below_pca')} of {F.tok('kernel.local.n')}",
                     "k-NN and Gaussian kernels below PCA on both split-half overlap and recall@15", f"{PRE}-split",
                     f"15-NN {tk('smooth.fresh.knn15.split16')}, {tk('smooth.fresh.knn15.recall15')} · PCA "
                     f"{tk('smooth.fresh.literal.pca_unit_split_overlap')}, {tk('smooth.fresh.literal.pca_unit_recall15')}"),
        ]),
        (rep.EMBED, [rep.card("held", "number of eigenvectors K, 4 to 256", f"{F.tok('k.above_half.k32')} of {F.tok('k.nets')}",
                              f"networks with split-half o<sub>adj</sub> ≥ 0.5 (a chosen guide) at K = {F.tok('k.largest_half')}",
                              f"{PRE}-k", f"K = {F.tok('k.first_none')}: {F.tok('k.above_half.k64')} of {F.tok('k.nets')}")]),
        (rep.COUPLE, [rep.card("held", "coupling t, t*/64 to 64 t*", f"{tk('coupling.seed.tseparate.overlap')} → {tk('coupling.seed.t1.overlap')}",
                               "overlap o of two seeds: each layer alone → default coupling t*",
                               f"{PRE}-coupling", f"best tried: {tk('coupling.seed.t4.overlap')} at {F.tok('coupling.best_t')} t*")]),
        (rep.COMPARE, [
            rep.card("held", "permutation null and two controls", tk(P + "rotation_cosine"),
                     f"cosine s of two seeds; within-class null q<sub>95</sub> = {tk(P + 'within_class.rotation_cosine.threshold95')}",
                     f"{PRE}-null"),
            rep.card("mixed", "map fitted between networks", f"+{F.tok('align.v16.gain')}",
                     "s gained by a linear map per layer over one rotation, VGG-16", f"{PRE}-align",
                     f"its null q<sub>95</sub>: +{F.tok('align.v16.null_gain')}"),
        ]),
    ]
    cap = (f"Each card: one step varied, the rest at the default (Sinkhorn-normalised cosine 15-NN graph, K = {tk('smooth.k')}, coupling t*). "
           f"Kernels, coupling and nulls: two ResNet-20 seeds trained on CIFAR-10. K: {F.tok('k.nets')} networks. Fitted maps: the second seed "
           f"and VGG-16. N = {tk('smooth.probe_images')} CIFAR-10 test images, {tk('smooth.sites')} layers.")
    return rep.summary(cards, cap, f"{PRE}-summary")


def panels():
    P = "pair.knn15."
    out = []
    out.append(rep.panel(
        f"{PRE}-overlap", None, "Most plots show the overlap of two K-dimensional subspaces", tag="Read first",
        figures=[rep.schematic(fig_overlap(), "Subspace overlap o"), rep.plot(fig_ruler(), "dashed tick = chance for that number of images", "Two values and their chance levels")],
        small=True))
    out.append(rep.panel(
        f"{PRE}-kernel", rep.GRAPH,
        f"k-NN and Gaussian kernels overlap the default {F.tok('kernel.local.min')}–{F.tok('kernel.local.max')}; all-pairs kernels "
        f"{F.tok('kernel.dense.min')}–{F.tok('kernel.dense.max')}",
        figures=[rep.schematic(fig_affinity_sch()),
                 rep.plot(fig_affinity(), "one dot = one affinity kernel · o<sub>adj</sub> = chance-adjusted subspace overlap · ringed: default · "
                                          f"held-out probe, {tk('smooth.probe_images')} images")],
        verdict_=rep.verdict("mixed", "Neighbour count and bandwidth change the subspace little; weighting all pairs changes it. Joint "
                                      f"blocks against per-layer PCA: <b>{F.tok('kernel.pca_joint.min')}–{F.tok('kernel.pca_joint.max')}</b>."),
        more=f"<p>The middle column compares each layer’s block Φ<sub>ℓ</sub> of the joint embedding with per-layer PCA. Without coupling "
             f"(uncoupled graph eigenvectors against PCA: each layer’s own operator, embedded alone) the overlap is "
             f"{tk('smooth.fresh.angular.pca_unit_independent')} for 1 − arccos/π and {tk('smooth.fresh.linear.pca_unit_independent')} for "
             f"1 + cos, against {tk('smooth.fresh.angular.pca_unit_joint')} and {tk('smooth.fresh.linear.pca_unit_joint')} for their joint "
             f"blocks; for 15-NN, {tk('smooth.fresh.knn15.pca_unit_independent')} against {tk('smooth.fresh.knn15.pca_unit_joint')}.</p>"
             f"<p>Among all-pairs kernels the parameter matters: vMF κ = 5 has overlap {tk('smooth.fresh.vmf5.map_knn15')} with the default, "
             f"κ = 20 has {tk('smooth.fresh.vmf20.map_knn15')}. An earlier selection over {tk('selection.arms')} kernels by "
             f"(split-half o + calibrated s)/2 picked vMF κ = 5 ({tk('affinity.fresh.vmf5.score')} against {tk('affinity.fresh.knn15.score')} for "
             f"15-NN on held-out images). All {tk('sne.valid')} of {tk('sne.expected')} SNEkhorn fits passed their convergence checks.</p>"))
    out.append(rep.panel(
        f"{PRE}-split", rep.GRAPH,
        f"Per-layer PCA exceeds all {F.tok('split.local_below_pca')} k-NN and Gaussian kernels on both scores",
        figures=[rep.schematic(fig_split_sch(), "Two scores for one kernel"),
                 rep.plot(fig_tradeoff(), "one dot = one affinity kernel · colour = family · ringed: default · open circle: per-layer PCA · "
                                          "held-out probe")],
        verdict_=rep.verdict("against", f"15 → 30 neighbours: split-half o {tk('smooth.fresh.knn15.split16')} → {tk('smooth.fresh.knn30.split16')}, "
                                        f"recall@15 {tk('smooth.fresh.knn15.recall15')} → {tk('smooth.fresh.knn30.recall15')}. Per-layer PCA: "
                                        f"<b>{tk('smooth.fresh.literal.pca_unit_split_overlap')}</b> and "
                                        f"<b>{tk('smooth.fresh.literal.pca_unit_recall15')}</b>."),
        more=f"<p>On split-half overlap alone, {F.tok('split.dense_above_pca')} of the {len(DENSE)} all-pairs kernels exceed per-layer PCA "
             f"(1 + cos {tk('smooth.fresh.linear.split16')}, 1 − arccos/π {tk('smooth.fresh.angular.split16')}, vMF κ = 5 "
             f"{tk('smooth.fresh.vmf5.split16')}); on recall@15 all {F.tok('recall.below_pca')} kernels are below it. Split-half overlap is scored "
             f"on {tk('smooth.oos_images')} held-out images, recall on the {tk('smooth.probe_images')} images of the fit.</p>"
             f"<p>Across the {tk('smooth.fig.fresh.n_all')} kernels, split-half overlap has Spearman ρ = {F.tok('rho.split16.pca_unit_joint')} with the "
             f"overlap of Φ<sub>ℓ</sub> with per-layer PCA, and ρ = {tk('smooth.fig.fresh.rho_all.split16.pca_unit_independent')} with that of the "
             f"uncoupled graph eigenvectors against PCA. The effective number of neighbours (exponential of the row entropy) has ρ = "
             f"{tk('smooth.fig.fresh.rho_all.width.split16')} with split-half overlap, {tk('smooth.fig.fresh.rho_all.width.recall15')} with "
             f"recall@15 and {tk('smooth.fig.fresh.rho_all.width.seed_calibrated')} with the calibrated s between seeds. 30-NN has overlap "
             f"{tk('smooth.fresh.knn30.map_knn15')} with the 15-NN embedding.</p>"))
    out.append(rep.panel(
        f"{PRE}-k", rep.EMBED,
        f"Split-half o<sub>adj</sub> falls below 0.5 between K = {F.tok('k.largest_half')} and {F.tok('k.first_none')}",
        figures=[rep.schematic(fig_k_sch(), "What is varied: K"),
                 rep.plot(fig_k_split(), "one line = one network · selection probe from here on", "Two halves of the images"),
                 rep.plot(fig_k_pair(), "one line = one network · selection probe", "Two networks")],
        verdict_=rep.verdict("held", f"<b>{F.tok('k.above_half.k32')} of {F.tok('k.nets')}</b> networks exceed 0.5 (a chosen guide) at "
                                     f"K = {F.tok('k.largest_half')}, {F.tok('k.above_half.k64')} at {F.tok('k.first_none')}; the untrained network passes."),
        more=f"<p>At K = {tk('smooth.k')}, {F.tok('k.above_half.k16')} of {F.tok('k.nets')} networks exceed 0.5. The chance-adjusted split-half "
             f"overlap never increases with K for {tk('fig.k.split.excess_nonincreasing')} of {tk('fig.k.split.n')} networks; the adjusted overlap "
             f"with the reference never increases for {tk('fig.k.pair.excess_nonincreasing')} of {tk('fig.k.pair.n')}. The order of the seven "
             f"networks by overlap with the reference equals the order at K = 16 at {F.tok('k.order.same_as_16')} of {F.tok('k.count')} values of "
             f"K (K = {F.tok('k.order.same_list')}). The overlap compares whole subspaces, so it does not identify which eigenvectors agree.</p>"))
    out.append(rep.panel(
        f"{PRE}-coupling", rep.COUPLE,
        f"Coupling raises seed overlap from {tk('coupling.seed.tseparate.overlap')} to {tk('coupling.seed.t1.overlap')}",
        figures=[rep.schematic(fig_coupling_sch()),
                 rep.plot(fig_coupling(), "one line = the reference against one other network · ringed: default t* · open circles: second seed, off the log axis")],
        verdict_=rep.verdict("held", f"Best tried <b>{tk('coupling.seed.t4.overlap')}</b> at {F.tok('coupling.best_t')} t*, where "
                                     f"{F.tok('coupling.peak_at_4')} of {F.tok('coupling.pairs')} pairs peak, untrained and shuffled-label included; "
                                     "s peaks at t*."),
        more=f"<p>The point at t = 0 is not the limit of the curve: there each layer has its own {tk('smooth.k')} eigenvectors, while for any "
             f"t &gt; 0 the {tk('smooth.k')} eigenvectors are shared by all layers, and at t*/64 they agree less between seeds "
             f"({tk('coupling.seed.t0_015625.overlap')}). VGG-16 peaks at {F.tok('coupling.v16.best_t')} t*. The cosine similarity s between the "
             f"seeds is {tk('coupling.seed.t1.cosine')} at t*, {tk('coupling.seed.t4.cosine')} at 4 t* and {tk('coupling.seed.t64.cosine')} at "
             f"64 t*.</p>"))
    out.append(rep.panel(
        f"{PRE}-null", rep.COMPARE, "Two seeds agree far above the within-class permutation null",
        figures=[rep.schematic(fig_null_sch()), rep.plot(fig_null(), "dot = two seeds · dashed tick = q₉₅, the 95th percentile of the within-class permutation null, value beneath")],
        verdict_=rep.verdict("held", f"<b>s = {tk(P + 'default.rotation_cosine')}</b>, null {tk(P + 'default.within_class.rotation_cosine.threshold95')}. "
                                     f"d: {tk(P + 'default.rotation_displacement')}; layer order permuted {tk(P + 'sites.rotation_displacement')}; "
                                     f"coupling edges randomised {tk(P + 'links.rotation_displacement')}."),
        more=f"<p>Calibrated against the within-class null, max(0, (s − q<sub>95</sub>)/(1 − q<sub>95</sub>)), s is "
             f"{tk(P + 'default.within_class.rotation_cosine.calibrated')} ({tk(P + 'default.design.draws')} permutations, so p ≥ "
             f"{tk(P + 'default.within_class.rotation_cosine.p')}). The same calibrated value was measured for {F.tok('within.n')} of the "
             f"{F.tok('kernel.n')} kernels on the selection probe: {F.tok('within.min')}–{F.tok('within.max')}.</p>"))
    out.append(rep.panel(
        f"{PRE}-align", rep.COMPARE,
        f"Per-layer linear maps add {F.tok('align.v16.gain')} for VGG‑16 and {F.tok('align.v16.null_gain')} to its null",
        figures=[rep.schematic(fig_align_sch(), "What is varied: the map fitted from B to A"),
                 rep.plot(fig_align(), "dot = one network against the reference ResNet-20 · dashed tick = q₉₅ of the within-class null for that map, value beneath")],
        verdict_=rep.verdict("mixed", f"VGG-16: s {tk('fig.ladder.v16s0.rotation_cosine')} → <b>{tk('fig.ladder.v16s0.site_linear_cosine')}</b>, null "
                                      f"{F.tok('align.v16s0.rotation.threshold95')} → {F.tok('align.v16s0.site_linear.threshold95')}. Second seed: s "
                                      f"{tk('pair.knn15.default.rotation_cosine')} → {tk('pair.knn15.default.site_linear_cosine')}, null "
                                      f"{F.tok('align.c10_s1.rotation.threshold95')} → {F.tok('align.c10_s1.site_linear.threshold95')}."),
        more=f"<p>Calibrated against its own null, max(0, (s − q<sub>95</sub>)/(1 − q<sub>95</sub>)), VGG-16 goes from "
             f"{F.tok('align.v16s0.rotation.calibrated')} with one rotation to {F.tok('align.v16s0.site_linear.calibrated')} with a linear map per "
             f"layer; the second seed from {F.tok('align.c10_s1.rotation.calibrated')} to {F.tok('align.c10_s1.site_linear.calibrated')} "
             f"(s +{F.tok('align.seed.gain')}, null +{F.tok('align.seed.null_gain')}). Depth matching for VGG-16: {F.tok('align.v16.layers_b')} "
             f"VGG-16 layers matched to the reference’s {F.tok('align.v16.layers_a')}, {F.tok('align.v16.repeated')} of them twice.</p>"))
    return out


def numbers():
    P = "pair.knn15."
    within = [a for a in ARMS if F.has("rob", f"affinity.dev.{a}.seed_within.calibrated")]
    h = ["affinity kernel", "o<sub>adj</sub> of Φ with 15-NN Φ", "o<sub>adj</sub> of Φ<sub>ℓ</sub> (joint embedding) with per-layer PCA",
         "o<sub>adj</sub>, uncoupled graph eigenvectors against PCA", "recall@15", "split-half o", "effective neighbours", "s, two seeds",
         "s calibrated, within-class null (selection probe)"]
    rows = [[rep.KERNEL_LABEL[a]] +
            [tk(f"smooth.fresh.{a}.{f}") for f in ("map_knn15", "pca_unit_joint", "pca_unit_independent", "recall15", "split16",
                                                   "effective_neighbors", "seed_observed")]
            + [tk(f"affinity.dev.{a}.seed_within.calibrated") if a in within else "–"] for a in ARMS]
    rows.append(["per-layer PCA (no graph)", "–", "–", "–", tk("smooth.fresh.literal.pca_unit_recall15"),
                 tk("smooth.fresh.literal.pca_unit_split_overlap"), "–", "–", "–"])
    rows.append(["chance", "0", "0", "0", F.tok("recall.chance"), F.tok("chance.split"), "–", "–", "–"])
    t1 = ("<h4>Affinity kernels, held-out probe</h4>" + rep.table(h, rows)
          + f"<p>Spearman ρ of split-half o across the {F.tok('kernel.n')} kernels: {F.tok('rho.split16.pca_unit_joint')} with the joint column, "
            f"{tk('smooth.fig.fresh.rho_all.split16.pca_unit_independent')} with the uncoupled column.</p>")
    t2 = (f"<h4>Chance-adjusted split-half overlap o<sub>adj</sub> by K (n = {F.tok('k.split.images')} held-out images)</h4>"
          + rep.table(["network"] + [f"K = {k}" for k in KS], [[NET_LABEL[n]] + [tk(f"k.split.{n}.k{k}.excess") for k in KS] for n in SPLIT_NETS])
          + f"<h4>Chance-adjusted overlap o<sub>adj</sub> with the reference ResNet-20 by K (n = {F.tok('k.pair.images')} images)</h4>"
          + rep.table(["network"] + [f"K = {k}" for k in KS], [[NET_LABEL[n]] + [tk(f"k.pair.{n}.k{k}.excess") for k in KS] for n in PAIR_NETS]))
    nets = [("c10-s1", "second seed"), ("r56s0", "ResNet-56"), ("c100-s0", "CIFAR-100"), ("v16s0", "VGG-16"), ("svhn-s0", "SVHN"),
            ("rand-s0", "shuffled labels"), ("init-s0", "untrained")]
    t3 = (f"<h4>Subspace overlap o with the reference ResNet-20 by coupling t / t* (as measured; n = {tk('pair.knn15.default.design.n_test')} "
          f"held-out images, chance {F.tok('chance.seed')})</h4>"
          + rep.table(["network", "t = 0"] + [s for _, _, s in TS] + ["layer-averaged"],
                      [[lab, F.tok(f"coupling.{n}.separate")] + [F.tok(f"coupling.{n}.{k}") for k, _, _ in TS] + [F.tok(f"coupling.{n}.average")]
                       for n, lab in nets])
          + rep.table(["two seeds", ""] + [s for _, _, s in TS] + ["layer-averaged"],
                      [["cosine similarity s", "–"] + [tk(f"coupling.seed.{k}.cosine") for k, _, _ in TS] + [tk("coupling.seed.taverage.cosine")]]))
    st = [("fractional_overlap", "subspace overlap o"), ("rotation_cosine", "cosine similarity s"),
          ("rotation_displacement", "cosine d of the change between consecutive layers")]
    t4 = "<h4>Two seeds against the within-class permutation null</h4>" + rep.table(
        ["graph", "statistic", "measured", "null mean", "null q<sub>95</sub>", "calibrated"],
        [[lab, sl, tk(f"{P}{c}.{s}"), tk(f"{P}{c}.within_class.{s}.null_mean"), tk(f"{P}{c}.within_class.{s}.threshold95"),
          tk(f"{P}{c}.within_class.{s}.calibrated")] for c, lab in CONTROLS for s, sl in st])
    head = ["map", "fit"]
    for _, lab, _ in ALIGN_NETS:
        head += [f"{lab}: s", "null q<sub>95</sub>", "calibrated"]
    body = []
    for (a, lab, _), tex in zip(ALIGN, FITS_TEX):
        row = [lab, tex]
        for net, _, pre in ALIGN_NETS:
            row += [tk(f"{pre}{a}_cosine"), F.tok(f"align.{net}.{a}.threshold95"), F.tok(f"align.{net}.{a}.calibrated")]
        body.append(row)
    body.append(["none: subspace overlap o", "–", tk("fig.ladder.v16s0.fractional_overlap"), "–", "–", tk("pair.knn15.default.fractional_overlap"), "–", "–"])
    t5 = "<h4>Cosine similarity s with the reference ResNet-20 by fitted map, with the within-class null of each map</h4>" + rep.table(head, body)
    return t1 + t2 + t3 + t4 + t5


def definitions():
    return f"""<dl class="rp-dl">
<dt>Embedding Φ</dt><dd>At each of L = {tk('smooth.sites')} layers (1 = stem, 2–10 = residual blocks 1–9, then the pooled features and the logits), an affinity kernel on the activations of the N = {tk('smooth.probe_images')} probe images is Sinkhorn-normalised to a symmetric doubly stochastic matrix; $M_\\ell$ is its lazy random walk and $L_\\ell = (I - M_\\ell)/c_\\ell$, with $c_\\ell$ the mean of the first {F.tok('method.scale_r')} non-zero eigenvalues of $I - M_\\ell$. The layers are joined by $\\mathcal L_t = \\operatorname{{diag}}_\\ell(L_\\ell) + t\\,(\\Delta_{{\\text{{path}}}} \\otimes I_N)$, where $\\Delta_{{\\text{{path}}}}$ is the Laplacian of the path over layers. $\\Phi \\in \\mathbb R^{{LN \\times K}}$ holds the K eigenvectors of $\\mathcal L_t$ with the smallest eigenvalues among functions with zero mean at every layer, and $\\Phi_\\ell$ is the block of layer $\\ell$. Default: cosine 15-NN graph, K = {tk('smooth.k')}, t = t* (the coupling the method fixes per network).</dd>
<dt>Subspace overlap o</dt><dd>At one layer, $o = 2\\operatorname{{tr}}(P_A P_B)/(r_A + r_B)$, with $P_A$ the orthogonal projector onto the column span of the centred rows of $\\Phi_{{A,\\ell}}$ for the n scored images and $r_A$ its rank; this is $\\operatorname{{tr}}(P_A P_B)/K$ when both ranks are K. Two random subspaces of mean-zero functions on n images give $c = 2 r_A r_B / [(n-1)(r_A + r_B)]$ in expectation, which is $K/(n-1)$ for equal ranks. Chance-adjusted: $o_{{\\text{{adj}}}} = (o - c)/(1 - c)$, computed at each layer and then averaged over layers.</dd>
<dt>Which plots show o and which o<sub>adj</sub></dt><dd>As measured (o): the overlap between two networks in the coupling and null panels (n = {tk('pair.knn15.default.design.n_test')} held-out images, c = {F.tok('chance.seed')}) and the split-half overlap of the kernel panels (n = {tk('smooth.oos_images')}, c = {F.tok('chance.split')}). Chance-adjusted (o<sub>adj</sub>): both K sweeps (n = {F.tok('k.split.images')} for two halves, {F.tok('k.pair.images')} for two networks), the overlap with the 15-NN embedding and the overlaps with per-layer PCA (n = {tk('smooth.probe_images')}). The overlap with the 15-NN embedding uses the span of Φ stacked over all layers, and its chance level is the expectation under one permutation of the images shared by all layers.</dd>
<dt>Split-half overlap</dt><dd>Two embeddings of one network from disjoint halves of {tk('smooth.half_images')} images, both extended out of sample to the same {tk('smooth.oos_images')} held-out images; o is computed there per layer and averaged over layers and the {tk('smooth.seeds')} seeds.</dd>
<dt>Per-layer PCA</dt><dd>The leading K principal directions of one layer’s centred, unit-normalised activations (eigenvectors of the cosine Gram matrix), with no graph. The plots compare it with $\\Phi_\\ell$, the layer’s block of the joint embedding. “Uncoupled graph eigenvectors against PCA” (Details and All numbers only) compares it with the eigenvectors of that layer’s own operator, embedded alone.</dd>
<dt>Recall@15</dt><dd>The fraction of an image’s {tk('smooth.neighbors')} nearest neighbours by activation cosine at a layer that are also among its {tk('smooth.neighbors')} nearest neighbours in $\\Phi_\\ell$ (Euclidean distance), on the {tk('smooth.probe_images')} images of the fit, averaged over images, layers and seeds. A random embedding gives {tk('smooth.neighbors')}/(n − 1) = {F.tok('recall.chance')}.</dd>
<dt>Cosine similarity s after a fitted map</dt><dd>The layers of network B are matched to those of A by dynamic time warping. A map from B to A is fitted on {tk('pair.knn15.default.design.n_train')} images: one orthogonal Procrustes rotation $Q \\in O(K)$ by default, or a scale, rotation or linear map per layer of B. On the other {tk('pair.knn15.default.design.n_test')} images, $s = \\langle \\Phi_A, \\widehat\\Phi_B\\rangle_F / (\\lVert\\Phi_A\\rVert_F \\lVert\\widehat\\Phi_B\\rVert_F)$ is the Frobenius cosine between A and the fitted B, e.g. $\\widehat\\Phi_B = \\Phi_B Q$. The cosine d of layer-to-layer change is the same with $\\Phi_{{\\ell+1}} - \\Phi_\\ell$ in place of $\\Phi_\\ell$.</dd>
<dt>Permutation nulls</dt><dd>The images of network B are permuted, within each class (within-class null) or freely, and the depth matching, the fit and the statistic recomputed; {tk('pair.knn15.default.design.draws')} draws. $q_{{95}}$ is the {F.tok('null.order')}th smallest of the {F.tok('null.pool')} values (the draws and the measured one), and the smallest attainable p is {tk('pair.knn15.default.within_class.rotation_cosine.p')}. Calibrated value: $\\max(0, (s - q_{{95}})/(1 - q_{{95}}))$.</dd>
<dt>Controls</dt><dd>Layer order permuted: the same graph construction with the layers in a random order. Coupling edges randomised: each image is joined to a random image at the next layer instead of to itself.</dd>
<dt>Probes</dt><dd>Kernel comparisons (step 2) are on a held-out probe of {tk('smooth.probe_images')} CIFAR-10 test images, drawn after the kernels were chosen on a separate selection probe; the K, coupling, null and fitted-map results use the selection probe. No other dataset was used as a probe.</dd>
</dl>"""


def links():
    code = " · ".join(f'<a href="{GH}{p}">{p.split("/")[-1]}</a>' for p in
                      ["rob/affinity.py", "rob/metrics.py", "rob/coupling.py", "rob/smooth_report.py", "site/xsite/gen_rep_settings.py"])
    return (f'Code: {code}. Specification: <a href="{GH}rob/SPEC.md">SPEC.md</a>. Archived long pages: '
            '<a href="#experiments/x-robustness">all settings, with every table</a> · '
            '<a href="#experiments/x-round-2026-12-10">the 10 December round</a>.')


def answer():
    return (f"<strong>k-NN and Gaussian kernels overlap the default {F.tok('kernel.local.min')}–{F.tok('kernel.local.max')}; coupling raises seed "
            f"overlap {tk('coupling.seed.tseparate.overlap')} → {tk('coupling.seed.t1.overlap')}; per-layer PCA beats all "
            f"{F.tok('split.local_below_pca')} on split-half overlap and recall@15.</strong>")


def card():
    fig = fig_card()
    c = {"answer": re.sub(r"<[^>]+>", "", answer()),
         "numbers": [
             f"{F.tok('kernel.local.min')}–{F.tok('kernel.local.max')} chance-adjusted subspace overlap of k-NN and Gaussian kernels with the "
             f"default embedding; all-pairs kernels {F.tok('kernel.dense.min')}–{F.tok('kernel.dense.max')}",
             f"{F.tok('rob.coupling.seed.tseparate.overlap')} → {F.tok('rob.coupling.seed.t1.overlap')} subspace overlap between two seeds, each "
             f"layer alone → default coupling; best tried {F.tok('rob.coupling.seed.t4.overlap')}",
             f"{F.tok('k.above_half.k32')} of {F.tok('k.nets')} networks keep chance-adjusted split-half overlap above 0.5 at K = 32; "
             f"{F.tok('k.above_half.k64')} at K = 64",
             f"Per-layer PCA: split-half overlap {F.tok('rob.smooth.fresh.literal.pca_unit_split_overlap')} and recall@15 "
             f"{F.tok('rob.smooth.fresh.literal.pca_unit_recall15')}, above all {F.tok('split.local_below_pca')} k-NN and Gaussian kernels",
             f"{F.tok('rob.pair.knn15.default.rotation_cosine')} cosine similarity of two seeds; within-class permutation null "
             f"{F.tok('rob.pair.knn15.default.within_class.rotation_cosine.threshold95')}",
         ],
         "figure": fig}
    assert "{{" not in fig and fig.lstrip().startswith("<svg")
    pins = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (F.src["rob"][0], SRC_MEAS)}
    return {"card": c, "pins": pins}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    ref_facts(), kernel_facts(), k_facts(), coupling_facts(), align_facts()
    page = rep.report(ENTRY, TITLE, answer(), [rep.GRAPH, rep.EMBED, rep.COUPLE, rep.COMPARE], summary(), panels(), numbers(),
                      definitions(), links(), PRE)
    cardj = json.dumps(card(), indent=1, ensure_ascii=False) + "\n"
    used = F.tokens_ok(page + cardj)
    words = rep.visible_words(page)
    for problem in rep.check_limits(page):
        print("LIMIT:", problem, file=sys.stderr)
    ok = all([rep.write_or_check(PAGE, page, a.check), rep.write_or_check(OUT_FACTS, F.dumps(), a.check),
              rep.write_or_check(OUT_CARD, cardj, a.check)])
    print(f"{len(F.out)} facts, {len(used)} used on the page; {words} visible words outside figures")
    if not ok:
        sys.exit("out of date")


if __name__ == "__main__":
    main()
