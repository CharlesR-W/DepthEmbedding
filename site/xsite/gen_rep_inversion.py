"""Report `inversion`: can embedding coordinates be mapped back to activations?

Replaces the long page `inv-back` (it stays on disk as the audited source and the archive).  Every number is copied from
`site/assets/x/inv-back.facts.json` or read from the saved payload `site/assets/x/inv-back.json`; nothing is typed here.

    uv run python site/xsite/gen_rep_inversion.py            # writes the fragment, the facts and the card
    uv run python site/xsite/gen_rep_inversion.py --check    # exit 1 if any of the three is out of date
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
from rep import COL, L, T, f1  # noqa: E402

ROOT = rep.ROOT
ENTRY, PRE = "inversion", "ri"
TITLE = "Can embedding coordinates be mapped back to activations?"
PAGE = ROOT / f"site/content/experiments/{ENTRY}.html"
OUT_FACTS = ROOT / f"site/assets/x/{ENTRY}.facts.json"
OUT_CARD = ROOT / f"site/assets/x/{ENTRY}.json"
SRC_PAY = ROOT / "site/assets/x/inv-back.json"
GH = "https://github.com/CharlesR-W/DepthEmbedding/blob/talk-tab/"

# colours: the 1-NN copy is the series every panel follows (accent); the 15-NN mean family takes a token no other report uses;
# references that see the target are --fg (the kit's "ceiling"); mean ablation is the grey dashed null.
NN1 = COL["default"]
MEAN = "var(--c-class-4)"
REF = COL["seed"]

F = rep.Facts(ENTRY)
F.source("inv", "inv-back")
P = json.loads(SRC_PAY.read_text())
SER = {s["id"]: s for s in P["agree"]["series"]}        # top-1 agreement (%) at 11 sites, 2,000 held-out images
SITES = P["agree"]["x"]                                   # "1" … "10", "pooled"
ROW = {r["id"]: r for r in P["ways"]["rows"]}             # agreement, cosine, norm ratio at four layers
WSITES = P["ways"]["sites"]                               # stem, b4, b6, b9


def sub(s):
    """Subscript inside SVG text. The reset rides on a zero-width space: a dy on an empty tspan is not applied, so the kit's
    `sub` lowers everything after it by 3 px per subscript."""
    return f'<tspan dy="3" style="font-size:.72em">{s}</tspan><tspan dy="-3">\u200b</tspan>'


def sup(s):
    return f'<tspan dy="-5" style="font-size:.72em">{s}</tspan><tspan dy="5">\u200b</tspan>'


def layer_of(site):
    """stem = layer 1, residual block k = layer k + 1."""
    return 1 if site == "stem" else int(site[1:]) + 1


WLAYERS = [layer_of(s) for s in WSITES]                   # 1, 5, 7, 10


def V(key):
    """Copy an inv-back fact; return its unrounded value."""
    return F.cp("inv", key)


def tx(key):
    """Copy an inv-back fact; return its text (for SVG labels)."""
    F.cp("inv", key)
    return F.t("inv." + key)


def tk(key):
    """Copy an inv-back fact; return its page token."""
    F.cp("inv", key)
    return F.tok("inv." + key)


def ag(sid, i):
    """Register top-1 agreement of series `sid` at site index i (from the payload); return the key."""
    key = f"agree.{sid}.{SITES[i]}"
    F.new(key, SER[sid]["y"][i] / 100, SER[sid]["display"][i],
          f"inv-back.json:agree.series[{sid}].y[{i}] (site {SITES[i]}); share of the held-out images")
    return key


def cell(rid, layer, field):
    """A value of the four-layer table, unregistered (plot coordinates)."""
    return ROW[rid]["cells"][WLAYERS.index(layer)][field]


def way(rid, layer, field):
    """Register a value of the four-layer table (agree | cos | ratio); return the key."""
    c = ROW[rid]["cells"][WLAYERS.index(layer)]
    key = f"way.{rid}.l{layer}.{field}"
    value = c[field] / 100 if field == "agree" else c[field]
    F.new(key, value, c["display"][field] + ("%" if field == "agree" else ""),
          f"inv-back.json:ways.rows[{rid}].cells[{WSITES[WLAYERS.index(layer)]}].{field}; mean over the held-out images")
    return key


def rng(name, lo, hi, own=False):
    """Register "31–51%" from two facts' texts (copied from inv-back, or own=True: registered here); return the key."""
    a, b_ = (F.t(lo), F.t(hi)) if own else (tx(lo), tx(hi))
    text = (a[:-1] if a.endswith("%") and b_.endswith("%") else a) + "–" + b_
    F.new(name, text, text, f"the range {lo} to {hi}, written once")
    return name


RANGES = {"own": ("site.near.early.min", "site.near.early.max"), "joint8": ("p8.near.early.min", "p8.near.early.max"),
          "joint2": ("kept.f.early.min", "kept.f.early.max"), "mean": ("kept.a.early.min", "kept.a.early.max"),
          "share": ("agree.share15.early.min", "agree.share15.early.max"), "ownmean": ("site.blend.early.min", "site.blend.early.max")}
rt = lambda k: F.t(rng("range." + k, *RANGES[k]))            # text, for SVG
rk = lambda k: F.tok(rng("range." + k, *RANGES[k]))          # token, for page HTML
rn = lambda k: f'<span class="{PRE}-nb">{rk(k)}</span>'     # token that does not break at the dash
ct = lambda: F.t(rng("range.chance", "chance.min", "chance.max", own=True))
ck = lambda: F.tok(rng("range.chance", "chance.min", "chance.max", own=True))
wt = lambda rid, layer, field: F.t(way(rid, layer, field))        # text, for SVG
wk = lambda rid, layer, field: F.tok(way(rid, layer, field))      # token, for page HTML


def derived():
    """Numbers computed here from the saved payload, and checks that payload and facts agree."""
    near = lambda a, b: abs(a - b) < 1e-9
    assert near(SER["f"]["y"][4] / 100, V("kept.f.l5")) and SER["f"]["display"][4] == tx("kept.f.l5")
    assert near(SER["a"]["y"][4] / 100, V("kept.a.l5")) and SER["a"]["display"][4] == tx("kept.a.l5")
    assert near(cell("b", 5, "agree") / 100, V("kept.b.l5")) and near(cell("a", 5, "cos"), V("cos.a.l5"))
    assert near(cell("f", 5, "cos"), V("cos.f.l5")) and near(cell("pca", 5, "agree") / 100, V("proj.l5.off"))
    assert near(min(SER["f"]["y"][:5]) / 100, V("kept.f.early.min")) and near(max(SER["f"]["y"][:5]) / 100, V("kept.f.early.max"))
    # the largest cosine at layer 5 among decoders that start from the coordinates is the 15-NN mean's (rescaling keeps it)
    from_y = ["a", "b", "d", "h", "c", "e", "f"]
    assert max(cell(r, 5, "cos") for r in from_y) < V("cos.a.l5") + 5e-4
    assert all(ROW[r]["cells"][1]["display"]["cos"] == tx("cos.a.l5") for r in ("a", "b", "d", "h", "c", "e"))
    # mean ablation over the 11 sites: the chance reference
    g = SER["g"]["y"]
    lo, hi = g.index(min(g)), g.index(max(g))
    F.new("chance.min", g[lo] / 100, SER["g"]["display"][lo], "inv-back.json:agree.series[g].y; mean ablation, minimum over 11 sites")
    F.new("chance.max", g[hi] / 100, SER["g"]["display"][hi], "inv-back.json:agree.series[g].y; mean ablation, maximum over 11 sites")
    # cosine over the four saved layers
    for rid in ("a", "f", "pca"):
        cs = [cell(rid, l, "cos") for l in WLAYERS]
        for nm, pick in (("min", min), ("max", max)):
            l = WLAYERS[cs.index(pick(cs))]
            F.new(f"cos.{rid}.four.{nm}", pick(cs), F.t(way(rid, l, "cos")),
                  f"inv-back.json:ways.rows[{rid}].cells[*].cos; {nm}imum over layers {', '.join(map(str, WLAYERS))}")
    F.new("cos.layers", len(WLAYERS), str(len(WLAYERS)), "inv-back.json:ways.sites; number of layers with cosine saved")
    F.new("sites.n", len(SITES), str(len(SITES)), "inv-back.json:agree.x; sites with top-1 agreement saved (layers 1–10, pooled)")


# ---------------------------------------------------------------- small SVG helpers
def two(x, y, a, b_, colour, anchor="start"):
    """A two-line point label: name (bold, coloured), then the values."""
    return (T(x, y, a, "xch-end", anchor, f"fill:{colour};font-weight:650") +
            T(x, y + 13, b_, "xch-end", anchor, "fill:var(--ink-2)"))


def path(pts, colour, width=2, dash=None):
    d = f"stroke-dasharray:{dash};" if dash else ""
    return (f'<path d="M{"L".join(f"{f1(x)},{f1(y)}" for x, y in pts)}" style="fill:none;stroke:{colour};stroke-width:{width};'
            f'stroke-linejoin:round;stroke-linecap:round;{d}"/>')


def vec(x0, y0, ang, r, colour, w=1.6, head=6, op=1.0):
    """An arrow from (x0, y0), `ang` degrees clockwise from straight up, length r."""
    a = math.radians(ang)
    s = rep.arrow(x0, y0, x0 + r * math.sin(a), y0 - r * math.cos(a), colour, w, head)
    return f'<g style="opacity:{op}">{s}</g>' if op < 1 else s


# ---------------------------------------------------------------- summary: the pipeline as one sentence, then four cards
def flow():
    nodes = [
        ("held-out image", "<i>x</i><sub>ℓ</sub>", "its activation at layer ℓ, kept for scoring"),
        ("embedding coordinates", f"<i>y</i><sub>ℓ</sub> ∈ ℝ<sup>{tk('emb.k')}</sup>",
         "out-of-sample extension (Nyström); uses every layer, logits included"),
        ("decoder", "<i>x̂</i><sub>ℓ</sub> = <i>D</i>(<i>y</i><sub>ℓ</sub>)", f"built from the activations of {tk('probe.n')} probe images"),
        ("patch and run", "<i>f</i><sub>&gt;ℓ</sub>(<i>x̂</i><sub>ℓ</sub>)", "layer ℓ replaced, the rest of the network run"),
        ("scored against the true run", "<i>f</i>(<i>x</i>), <i>x</i><sub>ℓ</sub>",
         "top-1 agreement of the outputs; cosine similarity of <i>x̂</i><sub>ℓ</sub> and <i>x</i><sub>ℓ</sub>"),
    ]
    items = "".join(f'<div class="ri-node"><span class="ri-h">{h}</span><span class="ri-m">{m}</span><span class="ri-s">{s}</span></div>'
                    for h, m, s in nodes)
    return ('<div class="ri-flow" role="img" aria-label="Schematic of the experiment: a held-out image is placed in the embedding by '
            'out-of-sample extension, a decoder maps its coordinates at layer l back to an activation, the activation is patched in '
            'and the rest of the network run, and the result is scored against the true run by top-1 agreement and cosine similarity.">'
            '<div class="ri-flowhead"><b>What was done</b><span class="ri-kind">schematic</span></div>' + items + "</div>")


def summary():
    cards = [
        rep.card("mixed", "1-NN copy, layer 5", tk("kept.f.l5"),
                 "top-1 agreement: the nearest probe image in <i>y</i> has the same top-1 class", f"{PRE}-decoders",
                 f"cosine similarity with the true activation: {tk('cos.f.l5')}"),
        rep.card("mixed", f"{tk('nbrs.k')}-NN mean, layer 5", f"{tk('kept.a.l5')} → {tk('kept.b.l5')}",
                 "top-1 agreement before and after rescaling to the probe’s median norm", f"{PRE}-decoders",
                 f"norm of the mean: {wk('a', 5, 'ratio')} of the true norm"),
        rep.card("against", "every decoder tried, layer 5", f"≤ {tk('cos.a.l5')}",
                 "cosine similarity with the true activation, cos(<i>x̂</i> − <i>μ</i>, <i>x</i> − <i>μ</i>)", f"{PRE}-cosine",
                 f"rank-{tk('proj.k')} PCA of the true activation: {wk('pca', 5, 'cos')}"),
        rep.card("against", "each layer’s own embedding, layers 1–5", rk("own"),
                 f"1-NN top-1 agreement; joint embedding on the same probe: {rn('joint8')}",
                 f"{PRE}-layers", f"mean ablation (chance): {ck()}"),
    ]
    cap = (f"ResNet-20 trained on CIFAR-10, seed 0. Joint embedding of {tk('probe.n')} probe images over 12 layers, K = {tk('emb.k')}; "
           f"affinity kernel: Gaussian with a per-image bandwidth set to participation ratio {tk('kern.pr.p2')}, Sinkhorn-normalised "
           f"(not the default 15-NN graph). Scores are means over {tk('held.n')} held-out test images. The last card’s control used "
           f"{tk('p8.n')} probe images and participation ratio {tk('kern.pr.p8')}.")
    return (f'<figure class="rp-summary" id="{PRE}-summary" style="--n:{len(cards)}">' + flow()
            + '<div class="rp-sumgrid ri-cards">' + "".join(cards) + "</div>"
            + f'<figcaption class="x-scope">{cap}</figcaption></figure>')


# ---------------------------------------------------------------- read first: the scores and their references
def fig_score_sch():
    W, b = 400, []
    bar = lambda x, y, w, s: (f'<rect x="{x}" y="{y - 11}" width="{w}" height="22" rx="4" style="fill:var(--mute);opacity:.22"/>'
                              + T(x + w / 2, y + 4, s, "xch-end", "middle", "fill:var(--ink-2)"))
    ya, yb = 40, 112
    # the true run
    b.append(T(4, ya + 4, "image", "xch-end", "start", "fill:var(--ink-2)"))
    b.append(rep.arrow(40, ya, 54, ya))
    b.append(bar(56, ya, 76, "layers 1…ℓ"))
    b.append(rep.arrow(134, ya, 152, ya))
    b.append(rep.formula(166, ya + 5, f"x{sub('ℓ')}", "middle", 15))
    b.append(rep.arrow(182, ya, 200, ya))
    b.append(bar(202, ya, 104, "layers ℓ+1…logits"))
    b.append(rep.arrow(308, ya, 326, ya))
    b.append(rep.formula(330, ya + 5, "f(x)", "start", 15))
    # the patched run
    b.append(rep.formula(4, yb + 5, f"y{sub('ℓ')}", "start", 15))
    b.append(rep.arrow(26, yb, 54, yb))
    b.append(f'<rect x="56" y="{yb - 13}" width="76" height="26" rx="4" style="fill:none;stroke:var(--fg);stroke-width:1.5"/>')
    b.append(T(94, yb + 4, "decoder D", "xch-label", "middle"))
    b.append(rep.arrow(134, yb, 152, yb))
    b.append(rep.formula(166, yb + 5, f"x̂{sub('ℓ')}", "middle", 15))
    b.append(rep.arrow(182, yb, 200, yb))
    b.append(bar(202, yb, 104, "the same layers"))
    b.append(rep.arrow(308, yb, 326, yb))
    b.append(rep.formula(330, yb + 5, f"f{sub('&gt;ℓ')}(x̂{sub('ℓ')})", "start", 15))
    # the two comparisons
    for x in (166, 352):
        b.append(L(x, ya + 14, x, yb - 18, "stroke:var(--accent);stroke-width:1.6;stroke-dasharray:3 3"))
    b.append(T(158, 73, "cosine similarity,", "xch-end", "end", "fill:var(--accent);font-weight:650"))
    b.append(T(158, 87, "norm ratio", "xch-end", "end", "fill:var(--accent);font-weight:650"))
    b.append(T(344, 80, "top-1 agreement", "xch-end", "end", "fill:var(--accent);font-weight:650"))
    b.append(L(8, 142, W - 8, 142, "stroke:var(--line);stroke-width:1"))
    rows = [("top-1 agreement", f"P[ argmax f{sub('&gt;ℓ')}(x̂{sub('ℓ')}) = argmax f(x) ]"),
            ("cosine similarity", f"cos( x̂{sub('ℓ')} − μ{sub('ℓ')},  x{sub('ℓ')} − μ{sub('ℓ')} )"),
            ("norm ratio", f"‖x̂{sub('ℓ')} − μ{sub('ℓ')}‖ / ‖x{sub('ℓ')} − μ{sub('ℓ')}‖")]
    for j, (nm, fm) in enumerate(rows):
        b.append(T(8, 166 + j * 25, nm, "xch-label"))
        b.append(rep.formula(138, 167 + j * 25, fm, "start", 14))
    s = rep.svg(W, 228, "Schematic: the true run sends an image through layers 1 to l, giving the activation x, and on to the output f(x). "
                "The patched run decodes the embedding coordinates y to an activation x-hat, puts it in at layer l and runs the same "
                "remaining layers. Top-1 agreement is the probability that the two outputs have the same argmax; cosine similarity and "
                "norm ratio compare x-hat with x after subtracting the probe mean activation mu.", 520, b)
    return s + rep.note(f"μ_ℓ: mean activation of the probe images at layer ℓ. P and the means are over {tx('held.n')} held-out images.")


def fig_refs():
    rows = [("g", "mean ablation"), ("pca", f"rank-{tx('proj.k')} PCA of x"), ("pca_on", "… at the true norm")]
    subs = {"g": "x̂ = μ · cosine undefined", "pca": "sees the target x", "pca_on": "sees the target x"}
    disp = {}
    for rid, _ in rows:
        for fld in ("agree", "cos"):
            if cell(rid, 5, fld) is not None:
                disp[cell(rid, 5, fld)] = wt(rid, 5, fld)
    cols = [{"title": "top-1 agreement (%)", "lo": 0, "hi": 100, "ticks": [0, 50, 100], "get": lambda k: cell(k, 5, "agree"),
             "fmt": lambda v: disp[v], "refs": [(100, "x̂ = x: 100%")]},
            {"title": "cosine similarity", "lo": 0, "hi": 1, "ticks": [0, .5, 1], "get": lambda k: cell(k, 5, "cos"),
             "fmt": lambda v: disp[v], "refs": [(1, "x̂ = x: 1")]}]
    return rep.rowplot(rows, cols, W=470, lw=158, rh=38, row_sub=subs, gapx=40,
                       row_colour=lambda k: COL["null"] if k == "g" else REF,
                       label=f"Dot plot of the references at layer 5. Mean ablation, x-hat equal to the probe mean: top-1 agreement "
                             f"{wt('g', 5, 'agree')}, cosine undefined. Rank-{tx('proj.k')} PCA of the true activation: "
                             f"{wt('pca', 5, 'agree')} and cosine {wt('pca', 5, 'cos')}; at the true norm {wt('pca_on', 5, 'agree')}. "
                             "An identical activation would give 100% and 1.")


# ---------------------------------------------------------------- panel 1: three decoders at layer 5
FAN = (-96, -64, -32, 0, 32, 64, 96)


def fig_dec_sch():
    W, b = 400, []
    R, oy = 54, 108
    ratio = cell("a", 5, "ratio")
    cols = [(68, "1-NN copy", NN1), (200, f"{tx('nbrs.k')}-NN mean", MEAN), (332, "… rescaled", MEAN)]
    for p, (cx, nm, col) in enumerate(cols):
        b.append(T(cx, 14, nm, "xch-label", "middle", f"fill:{col}"))
        b.append(f'<path d="M{f1(cx - R)},{oy} A{R},{R} 0 0 1 {f1(cx + R)},{oy}" style="fill:none;stroke:var(--line);stroke-width:1.2;stroke-dasharray:3 3"/>')
        for a in FAN:
            if p == 0 and a == 32:
                continue
            b.append(vec(cx, oy, a, R, "var(--mute)", 1.2, 5, .7 if p < 2 else .35))
        if p == 0:
            b.append(vec(cx, oy, 32, R, NN1, 2.6, 8))
        elif p == 1:
            b.append(vec(cx, oy, 0, R * ratio, MEAN, 2.8, 8))
        else:
            b.append(vec(cx, oy, 0, R, MEAN, 2.8, 8))
        b.append(rep.C(cx, oy, 3.2, "var(--fg)"))
    b.append(T(68 - 7, oy + 15, "μ", "xch-end", "end", "fill:var(--ink-2);font-style:italic"))
    forms = [(68, f"x̂ = x{sup('(nn)')}", ["the nearest probe", "image’s activation"]),
             (200, "x̂ = μ + m", [f"m: mean of the {tx('nbrs.k')}", "nearest, centred"]),
             (332, "x̂ = μ + r · m / ‖m‖", ["r: probe median", "of ‖x − μ‖"])]
    for cx, fm, lines in forms:
        b.append(rep.formula(cx, 146, fm, "middle", 14))
        for j, ln in enumerate(lines):
            b.append(T(cx, 164 + j * 14, ln, "xch-end", "middle"))
    b.append(L(8, 190, W - 8, 190, "stroke:var(--line);stroke-width:1"))
    b.append(rep.formula(W / 2, 212, f"‖m‖ / ‖x − μ‖ = {wt('a', 5, 'ratio')} at layer 5   "
                                      f"({tx('len.a.early.min')}–{tx('len.a.early.max')} over layers 1–5)", "middle", 14))
    s = rep.svg(W, 224, f"Schematic of three decoders. Grey arrows: the centred activations of the nearest probe images. 1-NN copy: "
                f"the nearest probe image's activation is used as it is. {tx('nbrs.k')}-NN mean: the mean m of the "
                f"{tx('nbrs.k')} nearest is shorter than each of them, because their directions differ; measured, its norm is "
                f"{wt('a', 5, 'ratio')} of the true activation's at layer 5. Rescaled: the same direction, stretched to the probe's "
                "median norm.", 520, b)
    return s + rep.note("neighbours: the nearest probe images in the coordinates y_ℓ (Euclidean)",
                        "sketch: directions that differ average to a short vector; its length is drawn at the measured ratio")


def fig_scatter(small=False):
    """Top-1 agreement against cosine similarity, one point per decoder at layer 5. small=True: the overview card's figure."""
    W, Ht, left, right, top = (320, 188, 30, 10, 24) if small else (470, 318, 36, 16, 44)
    xax = rep.ax_lin(0, 1, [0, .25, .5, .75, 1], "cosine similarity with the true activation" + ("" if small else ",  cos(x̂ − μ, x − μ)"))
    yax = {"lo": 0, "hi": 100, "ticks": [0, 25, 50, 75, 100],
           "label": "top-1 agreement (%)" + (", layer 5" if small else "")}
    if not small:
        yax["sub"] = f"layer 5 · share of {tx('held.n')} held-out images whose top-1 class survives the patch"
    b, X, Y, bot = rep._frame(xax, yax, W, Ht, left, right, top)
    x0, x1 = left, W - right
    ch = cell("g", 5, "agree")
    chance = "mean ablation" if small else f"mean ablation, x̂ = μ: {wt('g', 5, 'agree')} (chance)"
    rep._refs(b, [(ch, chance, {"side": "right", "dy": -4 if small else 13})], X, Y, x0, x1)
    fx, fy = X(cell("f", 5, "cos")), Y(cell("f", 5, "agree"))
    ax_, ay = X(cell("a", 5, "cos")), Y(cell("a", 5, "agree"))
    bx, by = X(cell("b", 5, "cos")), Y(cell("b", 5, "agree"))
    b.append(rep.arrow(ax_, ay - 7, bx, by + 8, MEAN, 1.6, 7))
    if not small:
        px, py0, py1 = X(cell("pca", 5, "cos")), Y(cell("pca", 5, "agree")), Y(cell("pca_on", 5, "agree"))
        b.append(rep.arrow(px, py0 - 7, px, py1 + 8, REF, 1.2, 6))
        b.append(rep._dot(px, py0, REF, 3.6, hollow=True, title="rank-17 PCA of the true activation"))
        b.append(rep._dot(px, py1, REF, 3.6, hollow=True, title="rank-17 PCA of the true activation, at the true norm"))
        b.append(T(px + 9, py1 + 4, f"… at the true norm: {wt('pca_on', 5, 'agree')}", "xch-end", "start", "fill:var(--ink-2)"))
        b.append(T(px + 9, py0 - 21, f"rank-{tx('proj.k')} PCA of the true x", "xch-end", "start", "fill:var(--fg);font-weight:650"))
        b.append(T(px + 9, py0 - 8, f"{wt('pca', 5, 'agree')} · cos {wt('pca', 5, 'cos')} · reference: sees the target", "xch-end", "start", "fill:var(--ink-2)"))
        b.append(rep._dot(X(1), Y(100), REF, 3.6, hollow=True, title="identical activation"))
        b.append(T(X(1) - 9, Y(100) + 15, "x̂ = x: identical activation", "xch-end", "end", "fill:var(--ink-2)"))
    b.append(rep._dot(ax_, ay, MEAN, 4, hollow=True, title="15-NN mean"))
    b.append(rep._dot(bx, by, MEAN, 4, title="15-NN mean, rescaled to the probe's median norm"))
    b.append(rep._dot(fx, fy, NN1, 4, ring=not small, title="1-NN copy"))
    if small:
        b.append(T(fx - 4, fy - 9, "1-NN copy", "xch-end", "start", f"fill:{NN1};font-weight:650"))
        b.append(T(ax_ + 9, ay + 4, f"{tx('nbrs.k')}-NN mean", "xch-end", "start", f"fill:{MEAN};font-weight:650"))
        b.append(T(bx + 9, by + 4, "rescaled", "xch-end", "start", f"fill:{MEAN};font-weight:650"))
    else:
        b.append(two(fx - 5, fy - 24, "1-NN copy", f"{tx('kept.f.l5')} · cos {tx('cos.f.l5')}", NN1))
        b.append(two(ax_ - 10, ay - 4, f"{tx('nbrs.k')}-NN mean", f"{tx('kept.a.l5')} · cos {tx('cos.a.l5')}", MEAN, "end"))
        b.append(two(bx + 10, by - 2, f"{tx('nbrs.k')}-NN mean, rescaled", f"{tx('kept.b.l5')} · cos {wt('b', 5, 'cos')}", MEAN))
        my = (ay + by) / 2
        b.append(T(ax_ - 10, my + 10, "norm rescaled,", "xch-end", "end", "fill:var(--ink-2)"))
        b.append(T(ax_ - 10, my + 23, "direction unchanged", "xch-end", "end", "fill:var(--ink-2)"))
    lab = (f"Scatter at layer 5: top-1 agreement against cosine similarity with the true activation, one point per decoder. "
           f"1-NN copy: {tx('kept.f.l5')} agreement at cosine {tx('cos.f.l5')}. {tx('nbrs.k')}-NN mean: {tx('kept.a.l5')} at cosine "
           f"{tx('cos.a.l5')}; rescaled to the probe's median norm: {tx('kept.b.l5')} at the same cosine. Mean ablation: "
           f"{wt('g', 5, 'agree')}.")
    if not small:
        lab += (f" Reference, rank-{tx('proj.k')} PCA of the true activation: {wt('pca', 5, 'agree')}, and {wt('pca_on', 5, 'agree')} "
                f"at the true norm, cosine {wt('pca', 5, 'cos')}. An identical activation would sit at cosine 1, 100%.")
    return rep.svg(W, Ht, lab, 400 if small else 620, [x for x in b if x])


# ---------------------------------------------------------------- panel 2: by layer, and the single-layer control
def fig_layers_sch():
    W, b = 330, []
    names = [str(i) for i in range(1, 11)] + ["pooled", "logits"]
    bx = lambda i: 8 + i * 21 + (6 if i >= 10 else 0)
    k = 4                                               # the box drawn as "layer ℓ"

    def stack(y, joint):
        if joint:
            b.append(L(bx(0) + 8, y + 8, bx(11) + 8, y + 8, f"stroke:{NN1};stroke-width:2"))
        for i in range(12):
            on = joint or i == k
            st = (f"fill:{NN1};stroke:{NN1};stroke-width:1.5" + ("" if i == k else ";fill-opacity:.45")) if on else \
                "fill:var(--surface);stroke:var(--mute);stroke-width:1;stroke-dasharray:2 2"
            b.append(f'<rect x="{bx(i)}" y="{y}" width="16" height="16" rx="3" style="{st}"/>')
        for i, s in ((0, "1"), (k, "ℓ"), (9, "10"), (11, "logits")):
            b.append(T(bx(i) + 8, y + 30, s, "xch-tick", "middle", "font-size:11px"))
        b.append(rep.arrow(bx(11) + 20, y + 8, bx(11) + 34, y + 8))

    b.append(T(10, 14, "joint embedding", "xch-label"))
    stack(24, True)
    b.append(rep.formula(bx(11) + 39, 37, f"y{sub('ℓ')}", "start", 15))
    b.append(T(10, 72, "every layer enters y, the logits included", "xch-end"))
    b.append(T(10, 106, "layer ℓ’s own embedding", "xch-label"))
    stack(116, False)
    b.append(rep.formula(bx(11) + 39, 129, f"y{sub('ℓ')}{sup('own')}", "start", 15))
    b.append(T(10, 164, "only layer ℓ’s graph: no other layer enters", "xch-end"))
    s = rep.svg(W, 172, "Schematic: in the joint embedding the coordinates of an image at layer l are computed from its activations at "
                "all twelve sites, layers 1 to 10, the pooled features and the logits. In the control each layer is embedded on its "
                "own, so the coordinates at layer l use that layer's activations only.", 440, b)
    return s + rep.note("1-NN copy patches in a probe image’s own activation, so the output is that image’s prediction: "
                        "top-1 agreement = P[ nearest probe image in y_ℓ has the same top-1 class ].")


YAGREE = "1-NN copy: top-1 agreement (%)"


def fig_layers():
    W, Ht, left, right, top = 320, 276, 32, 22, 44
    xax = rep.ax_layer(tail=("pooled",))
    yax = {"lo": 0, "hi": 100, "ticks": [0, 25, 50, 75, 100], "label": YAGREE,
           "sub": f"joint · {tx('probe.n')}-image probe · participation ratio {tx('kern.pr.p2')}"}
    b, X, Y, bot = rep._frame(xax, yax, W, Ht, left, right, top)
    b.append(f'<rect x="{f1(X(1) - 9)}" y="{top}" width="{f1(X(5) - X(1) + 18)}" height="{f1(bot - top)}" style="fill:var(--fg);opacity:.06"/>')
    b.append(T((X(1) + X(5)) / 2, Y(52), "layers 1–5", "xch-end", "middle", "fill:var(--ink-2)"))
    b.append(T((X(1) + X(5)) / 2, Y(52) + 14, rt("joint2"), "xch-end", "middle",
               f"fill:{NN1};font-weight:650"))
    g = [(X(i + 1), Y(v)) for i, v in enumerate(SER["g"]["y"])]
    b.append(path(g, COL["null"], 1.3, "5 3"))
    b.append(T(W - right, Y(SER["g"]["y"][-1]) - 8, f"mean ablation (chance): {ct()}", "xch-end", "end", "fill:var(--ink-2)"))
    pts = [(X(i + 1), Y(v)) for i, v in enumerate(SER["f"]["y"])]
    b.append(path(pts, NN1, 2.4))
    for i, (x, y) in enumerate(pts):
        b.append(rep._dot(x, y, NN1, 3.2, title=f"layer {SITES[i]}: {F.t(ag('f', i))}"))
    for i, dx, dy, anchor in ((0, 0, 17, "start"), (4, 0, 17, "middle"), (10, 0, -9, "end")):
        b.append(T(pts[i][0] + dx, pts[i][1] + dy, F.t(ag("f", i)), "xch-end", anchor, f"fill:{NN1};font-weight:650"))
    return rep.svg(W, Ht, f"Line chart: top-1 agreement of the 1-NN copy by layer, joint embedding, {tx('probe.n')}-image probe. "
                   f"{F.t(ag('f', 0))} at layer 1, {F.t(ag('f', 4))} at layer 5, {F.t(ag('f', 9))} at layer 10, {F.t(ag('f', 10))} at the "
                   f"pooled features. Mean ablation stays at {ct()}.", 520, [x for x in b if x])


def fig_control():
    W, Ht, left, right, top = 320, 254, 32, 22, 44
    xs = {"own": .26, "joint": .7}
    xax = {"pos": lambda v: xs[v], "ticks": [("own", "layer ℓ’s own", False), ("joint", "joint, all layers", False)],
           "label": "embedding the coordinates come from"}
    yax = {"lo": 0, "hi": 100, "ticks": [0, 25, 50, 75, 100], "label": YAGREE,
           "sub": f"{tx('p8.n')}-image probe · participation ratio {tx('kern.pr.p8')} · K = {tx('emb.k')}"}
    b, X, Y, bot = rep._frame(xax, yax, W, Ht, left, right, top)
    rep._refs(b, [((F.v("chance.min") + F.v("chance.max")) * 50,
                   f"mean ablation, main series: {ct()}", {"side": "left", "dy": -6})], X, Y, left, W - right)
    for key, lo, hi, hollow in (("own", "site.near.early.min", "site.near.early.max", True),
                                ("joint", "p8.near.early.min", "p8.near.early.max", False)):
        x, ya, yb = X(key), Y(V(hi) * 100), Y(V(lo) * 100)
        fill = "var(--bg)" if hollow else NN1
        b.append(f'<rect x="{f1(x - 8)}" y="{f1(ya)}" width="16" height="{f1(yb - ya)}" rx="3" style="fill:{fill};stroke:{NN1};stroke-width:2"/>')
        b.append(T(x + 15, (ya + yb) / 2 + 4, rt("own" if hollow else "joint8"), "xch-label", "start", f"fill:{NN1}"))
    return rep.svg(W, Ht, f"Range plot: top-1 agreement of the 1-NN copy over layers 1 to 5, on a probe of {tx('p8.n')} images with "
                   f"participation ratio {tx('kern.pr.p8')}. Each layer's own embedding: {rt('own')}. "
                   f"Joint embedding: {rt('joint8')}.", 480,
                   [x for x in b if x])


# ---------------------------------------------------------------- panel 3: cosine similarity at the four saved layers
def fig_cos_sch():
    W, b = 400, []
    ox, oy = 46, 150
    b.append(rep.arrow(ox, oy, ox + 62, oy - 118, "var(--fg)", 2.2, 8))
    b.append(rep.arrow(ox, oy, ox + 122, oy - 44, MEAN, 2.6, 8))
    a0, a1, r = math.atan2(118, 62), math.atan2(44, 122), 44
    b.append(f'<path d="M{f1(ox + r * math.cos(a0))},{f1(oy - r * math.sin(a0))} A{r},{r} 0 0 1 {f1(ox + r * math.cos(a1))},{f1(oy - r * math.sin(a1))}" '
             'style="fill:none;stroke:var(--ink-2);stroke-width:1.3"/>')
    b.append(T(ox + 44, oy - 40, "θ", "xch-label", "start", "font-style:italic"))
    b.append(rep.C(ox, oy, 3.2, "var(--fg)"))
    b.append(T(ox - 6, oy + 15, f"μ{sub('ℓ')}", "xch-end", "end", "fill:var(--ink-2);font-style:italic"))
    b.append(rep.formula(ox + 68, oy - 122, f"x{sub('ℓ')}  true activation", "start", 14))
    b.append(rep.formula(ox + 128, oy - 42, f"x̂{sub('ℓ')}  decoded", "start", 14))
    b.append(L(8, 172, W - 8, 172, "stroke:var(--line);stroke-width:1"))
    b.append(rep.formula(W / 2, 195, f"cos θ = ⟨x̂{sub('ℓ')} − μ{sub('ℓ')}, x{sub('ℓ')} − μ{sub('ℓ')}⟩ / "
                                      f"( ‖x̂{sub('ℓ')} − μ{sub('ℓ')}‖ ‖x{sub('ℓ')} − μ{sub('ℓ')}‖ )", "middle", 13.5))
    s = rep.svg(W, 208, "Schematic: the true activation x and the decoded activation x-hat drawn as vectors from the probe mean mu, "
                "with the angle theta between them. Cosine similarity is the cosine of that angle; rescaling the decoded vector "
                "does not change it.", 520, b)
    return s + rep.note("cos θ = 1: same direction; rescaling x̂ − μ leaves θ unchanged",
                        f"reference: rank-{tx('proj.k')} PCA of x = projection of the true activation on the top {tx('proj.k')} principal "
                        "directions of the probe activations; it sees the target, the decoders do not")


def fig_cos():
    W, Ht, left, right, top = 500, 292, 34, 182, 44
    xax = rep.ax_layer(tail=())
    yax = {"lo": 0, "hi": 1, "ticks": [0, .25, .5, .75, 1], "label": "cosine similarity with the true activation",
           "sub": f"cos(x̂ − μ, x − μ), mean over {tx('held.n')} held-out images"}
    b, X, Y, bot = rep._frame(xax, yax, W, Ht, left, right, top)
    x1 = W - right
    rep._refs(b, [(1, "x̂ = x", {"side": "left", "dy": 13})], X, Y, left, x1)
    ser = [("pca", REF, True, [f"rank-{tx('proj.k')} PCA of x", "reference: sees the target"]),
           ("a", MEAN, False, [f"{tx('nbrs.k')}-NN mean (any norm)"]), ("f", NN1, False, ["1-NN copy"])]
    for rid, col, hollow, lines in ser:
        for l in WLAYERS:
            x, y = X(l), Y(cell(rid, l, "cos"))
            b.append(rep._dot(x, y, col, 4, hollow=hollow, title=f"layer {l}: {wt(rid, l, 'cos')}"))
            if l != WLAYERS[-1]:
                b.append(T(x + 8, y + 4, wt(rid, l, "cos"), "xch-end", "start", f"fill:{col};font-weight:600"))
        y = Y(cell(rid, WLAYERS[-1], "cos"))
        b.append(T(x1 + 9, y + 4, f"{wt(rid, WLAYERS[-1], 'cos')}  {lines[0]}", "xch-end", "start", f"fill:{col};font-weight:650"))
        for ln in lines[1:]:
            b.append(T(x1 + 9, y - 9, ln, "xch-end", "start", "fill:var(--ink-2)"))
    b.append(T(X(2) - 6, Y(.04), f"saved at layers {', '.join(map(str, WLAYERS[:-1]))} and {WLAYERS[-1]} only", "xch-end", "start",
               "fill:var(--ink-2)"))
    return rep.svg(W, Ht, "Dot plot of cosine similarity with the true activation at layers 1, 5, 7 and 10. "
                   + " ".join(f"{nm}: " + ", ".join(wt(rid, l, "cos") for l in WLAYERS) + "." for rid, nm in
                              (("a", f"{tx('nbrs.k')}-NN mean"), ("f", "1-NN copy"), ("pca", f"rank-{tx('proj.k')} PCA of the true activation")))
                   + " An identical activation would give 1.", 620, [x for x in b if x])


# ---------------------------------------------------------------- panels
def panels():
    read = rep.panel(
        f"{PRE}-read", None, "Two scores: does the output survive, and is the activation recovered?",
        [rep.schematic(fig_score_sch(), "How a decoded activation is scored"),
         rep.plot(fig_refs(), f"one dot = mean over {tk('held.n')} held-out images", "References at layer 5")],
        small=True, tag="Read first")
    dec = rep.panel(
        f"{PRE}-decoders", None, "A decoder can keep the top-1 class while missing the activation",
        [rep.schematic(fig_dec_sch(), "Three decoders from the coordinates"),
         rep.plot(fig_scatter(), "one point = one decoder at layer 5", "Both scores together")],
        rep.verdict("mixed", f"1-NN copy: <b>{tk('kept.f.l5')}</b> at cosine <b>{tk('cos.f.l5')}</b>. {tk('nbrs.k')}-NN mean: "
                             f"<b>{tk('kept.a.l5')} → {tk('kept.b.l5')}</b> on rescaling, cosine <b>{tk('cos.a.l5')}</b> throughout."),
        f"<p>Other ways of setting the norm of the {tk('nbrs.k')}-NN mean give the same result at layer 5: the neighbours’ mean norm "
        f"{wk('d', 5, 'agree')}, a norm regressed on the coordinates {tk('kept.h.l5')}, the true norm {tk('kept.c.l5')} (which uses the "
        f"target). Rescaling to the true norm restored the top-1 class for {tk('c.gain.l5')} of the {tk('held.n')} images and lost it "
        f"for {tk('c.loss.l5')}.</p>"
        f"<p>The plain mean fails only where its norm matters: {rk('mean')} at layers 1–5, "
        f"{F.tok(ag('a', 5))} at layer 6, {tk('kept.a.l10')} at layer 10. On average {rk('share')} "
        f"of an image’s {tk('nbrs.k')} neighbours share its top-1 class at layers 1–5. A kernel ridge "
        f"regression from the coordinates reached at most {tk('agree.tuned16.early.max')} at those layers.</p>",
        tag="Layer 5 · three decoders")
    lay = rep.panel(
        f"{PRE}-layers", rep.COUPLE,
        f"Each layer’s own embedding gives {rn('own')} where the joint one gives {rn('joint8')}",
        [rep.schematic(fig_layers_sch(), "Joint or own embedding"),
         rep.plot(fig_layers(), "one dot = one layer", "Main series"),
         rep.plot(fig_control(), "one bar = range over layers 1–5", "Control")],
        rep.verdict("against", "Joint coordinates use every layer, logits included: 1-NN agreement is a nearest-neighbour prediction "
                               "match. The control drops all other layers."),
        f"<p>The control removes every other layer from the coordinates at once, so it does not show how much of the gap is due to "
        f"the logits alone. It comes from a separate run with {tk('p8.n')} probe images and participation ratio {tk('kern.pr.p8')}; "
        f"the main series uses {tk('probe.n')} and {tk('kern.pr.p2')}. Only the range over layers 1–5 is saved in this repository, "
        f"so the control has no by-layer line. The joint curves of the two probes differ by at most {tk('p8.vs.p2.max')} points at "
        f"any layer.</p>"
        f"<p>With each layer’s own embedding the {tk('nbrs.k')}-NN mean gives {rk('ownmean')} "
        f"at layers 1–5. The network’s accuracy on the held-out images is {tk('net.acc.held')}.</p>")
    cos = rep.panel(
        f"{PRE}-cosine", None,
        f"Cosine similarity with the true activation: {F.tok('cos.a.four.min')}–{F.tok('cos.a.four.max')} at {F.tok('cos.layers')} layers",
        [rep.schematic(fig_cos_sch(), "What cosine similarity compares"),
         rep.plot(fig_cos(), "one dot = one decoder at one layer", "Cosine similarity by layer")],
        rep.verdict("against", f"From {tk('emb.k')} coordinates the centred activation is not recovered; a rank-{tk('proj.k')} PCA of "
                               f"the true activation reaches only {F.tok('cos.pca.four.min')}–{F.tok('cos.pca.four.max')}."),
        f"<p>Cosine similarity and norm ratio were saved at layers {', '.join(map(str, WLAYERS))} only; the points are not joined. "
        f"The 1-NN copy has the lower cosine ({F.tok('cos.f.four.min')}–{F.tok('cos.f.four.max')}) and the higher top-1 agreement at "
        f"layers 1–5.</p>",
        tag="Reconstruction · four layers")
    return [read, dec, lay, cos]


# ---------------------------------------------------------------- drop-downs
NAMES = [("f", "1-NN copy"), ("a", "15-NN mean"), ("b", "… rescaled to the probe’s median norm"),
         ("d", "… rescaled to the neighbours’ mean norm"), ("h", "… rescaled to a norm regressed on the coordinates"),
         ("c", "… rescaled to the true norm (uses the target)"),
         ("e", "mean of unit-norm neighbours, at the true norm (uses the target)"),
         ("pca", "rank-17 PCA of the true activation (uses the target)"), ("pca_on", "… at the true norm"),
         ("g", "mean ablation, x̂ = μ")]


def numbers():
    nm = dict(NAMES)
    assert tx("nbrs.k") == "15" and tx("proj.k") == "17"       # the row names above
    t1 = (f"<h4>Top-1 agreement by layer: joint embedding, {tk('probe.n')}-image probe, participation ratio {tk('kern.pr.p2')}, "
          f"K = {tk('emb.k')}, {tk('held.n')} held-out images</h4>"
          + rep.table(["decoder"] + [("layer " + s) if s.isdigit() else s for s in SITES],
                      [[nm[r]] + [F.tok(ag(r, i)) for i in range(len(SITES))] for r in ("f", "a", "d", "c", "g")]))
    t2 = "".join(
        f"<h4>{title} at the four layers where all three scores were saved</h4>"
        + rep.table(["decoder"] + [f"layer {l}" for l in WLAYERS],
                    [[n] + [wk(r, l, fld) if cell(r, l, fld) is not None else "–" for l in WLAYERS] for r, n in NAMES])
        for title, fld in (("Top-1 agreement", "agree"), ("Cosine similarity with the true activation", "cos"),
                           ("Norm ratio ‖x̂ − μ‖ / ‖x − μ‖", "ratio")))
    t3 = ("<h4>Control: 1-NN copy, top-1 agreement over layers 1–5</h4>"
          + rep.table(["embedding", "probe images", "participation ratio", "minimum", "maximum"],
                      [["each layer’s own", tk("p8.n"), tk("kern.pr.p8"), tk("site.near.early.min"), tk("site.near.early.max")],
                       ["joint", tk("p8.n"), tk("kern.pr.p8"), tk("p8.near.early.min"), tk("p8.near.early.max")],
                       ["joint, main series", tk("probe.n"), tk("kern.pr.p2"), tk("kept.f.early.min"), tk("kept.f.early.max")]]))
    return t1 + t2 + t3


def definitions():
    return f"""<dl class="rp-dl">
<dt>Joint embedding and out-of-sample extension</dt><dd>The activations of {tk('probe.n')} probe images at L = 12 sites (layers 1–10: the stem and residual blocks 1–9; then the pooled features and the logits) give one graph Laplacian per site; the sites are joined by the supra-Laplacian and its first K = {tk('emb.k')} non-constant eigenvectors are the embedding. A held-out image is given coordinates $y_\\ell \\in \\mathbb R^K$ at every site by the Nyström out-of-sample extension of that joint operator (one tridiagonal $L \\times L$ solve per eigenvector), which needs the image’s activations at all 12 sites, the logits included.</dd>
<dt>Affinity kernel used here</dt><dd>Not the default 15-NN graph. A Gaussian kernel in cosine distance with a bandwidth per image chosen so that the image’s conditional distribution over the others has participation ratio $1/\\sum_j p_{{j|i}}^2 = {tk('kern.pr.p2')}$ ({tk('kern.pr.p8')} on the {tk('p8.n')}-image probe); the kernel is averaged with its transpose and Sinkhorn-normalised.</dd>
<dt>Decoders</dt><dd>With $\\mu_\\ell$ the mean probe activation at layer $\\ell$ and the neighbours taken in $y_\\ell$ (Euclidean): the <i>1-NN copy</i> is the nearest probe image’s activation; the <i>{tk('nbrs.k')}-NN mean</i> is $\\hat x_\\ell = \\mu_\\ell + m$ with $m$ the mean of the {tk('nbrs.k')} nearest probe images’ centred activations; <i>rescaled</i> is $\\hat x_\\ell = \\mu_\\ell + r\\, m / \\lVert m \\rVert$ with $r$ the probe’s median centred norm (other choices of $r$ are in All numbers).</dd>
<dt>Top-1 agreement</dt><dd>$P[\\arg\\max f_{{>\\ell}}(\\hat x_\\ell) = \\arg\\max f(x)]$ over the {tk('held.n')} held-out images: the decoded activation replaces the activation at layer $\\ell$ and the remaining layers are run. For the 1-NN copy this is the probability that the nearest probe image has the same top-1 class.</dd>
<dt>Cosine similarity and norm ratio</dt><dd>$\\cos(\\hat x_\\ell - \\mu_\\ell,\\, x_\\ell - \\mu_\\ell)$ and $\\lVert \\hat x_\\ell - \\mu_\\ell \\rVert / \\lVert x_\\ell - \\mu_\\ell \\rVert$, averaged over the held-out images.</dd>
<dt>References</dt><dd><i>Mean ablation</i>: $\\hat x_\\ell = \\mu_\\ell$, the same for every image, so its agreement is chance and its cosine is undefined. <i>Rank-{tk('proj.k')} PCA of the true activation</i>: the projection of the true unit-norm centred activation on the top {tk('proj.k')} principal directions of the probe’s; it sees the target and is shown as a reference for what {tk('proj.k')} linear numbers can carry.</dd>
<dt>Control with each layer’s own embedding</dt><dd>The same kernel, K and decoders, with each layer embedded from its own graph alone. Run on {tk('p8.n')} probe images with participation ratio {tk('kern.pr.p8')}; only the minimum and maximum over layers 1–5 were saved here.</dd>
</dl>"""


def links():
    code = " · ".join(f'<a href="{GH}{p}">{p.split("/")[-1]}</a>' for p in
                      ["invert/stage_length.py", "invert/stage_decode.py", "invert/dm.py", "site/xsite/gen_rep_inversion.py"])
    return (f'Code: {code}. Specification: <a href="{GH}invert/SPEC.md">SPEC.md</a>. Archived long page, with every table and the '
            'variants not shown here: <a href="#experiments/x-inv-back">Can the map be run backwards?</a>')


def answer():
    return (f"<strong>Only the predicted class. At layer 5 a 1-NN copy gives {tk('kept.f.l5')} top-1 agreement at cosine similarity "
            f"{tk('cos.f.l5')}; no decoder tried exceeds {tk('cos.a.l5')}.</strong>")


def card():
    c = {"answer": re.sub(r"<[^>]+>", "", answer()),
         "numbers": [
             f"{tk('kept.f.l5')} top-1 agreement at layer 5 for the 1-NN copy, at cosine similarity {tk('cos.f.l5')}",
             f"{tk('kept.a.l5')} for the {tk('nbrs.k')}-NN mean, {tk('kept.b.l5')} after rescaling its norm; cosine similarity "
             f"{tk('cos.a.l5')} either way",
             f"{rk('own')} with each layer’s own embedding at layers 1–5; joint embedding on the same probe {rk('joint8')}",
             f"{ck()} for mean ablation (chance)",
         ],
         "figure": fig_scatter(small=True)}
    pins = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (F.src["inv"][0], SRC_PAY)}
    return {"card": c, "pins": pins}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    derived()
    page = rep.report(ENTRY, TITLE, answer(), [rep.COUPLE], summary(), panels(), numbers(), definitions(), links(), PRE)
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
