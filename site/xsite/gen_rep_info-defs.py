"""Report `info-defs`: which "information kept by a clustering" says that it coarse-grains the network's computation?

The construction (computational mechanics): the image Z is the hidden microstate, drawn uniformly; the network maps it
exactly; a read of layer l is t steps of that layer's walk P_l from Z (the walk is the noise); reads of different layers are
independent given Z.  A clustering B is scored by what its cluster says about a read: (a) of the same layer (the talk's
score), (b) of another layer, clustered by C (closure: cluster-then-step against step-then-cluster).  No SLaTE clusterings.

Every number is read from `site/assets/x/info-defs.data.json`, written by `info_defs.py` (repository root); nothing is
typed here.

    uv run python site/xsite/gen_rep_info-defs.py            # writes the fragment, the facts and the card
    uv run python site/xsite/gen_rep_info-defs.py --check    # exit 1 if any of the three is out of date
"""
from __future__ import annotations

import argparse
import hashlib
import html as H
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rep  # noqa: E402
from rep import COL, L, T, arrow, f1, formula, rnd, sub, sup  # noqa: E402

ROOT = rep.ROOT
ENTRY, PRE = "info-defs", "rid"
TITLE = "Which score says a clustering coarse-grains the network?"
PAGE = ROOT / f"site/content/experiments/{ENTRY}.html"
OUT_FACTS = ROOT / f"site/assets/x/{ENTRY}.facts.json"
OUT_CARD = ROOT / f"site/assets/x/{ENTRY}.json"
GH = "https://github.com/CharlesR-W/DepthEmbedding/blob/talk-tab/"
SRC = ROOT / "site/assets/x/info-defs.data.json"
SRCN = "info-defs.data.json"

D = json.loads(SRC.read_text())
TZ, NET = D["toy"], D["net"]
F = rep.Facts(ENTRY)
SL = NET["slices"]
NL, K, N = len(SL), NET["k"], NET["n"]
SLN = {"stem": "stem", "pool": "pooled", "logits": "logits", **{f"b{i}": f"block {i}" for i in range(1, 10)}}

# ---------------------------------------------------------------- names and colours (one colour per clustering, every figure)
PC = {"own": "var(--accent)", "pair": "var(--x-set-in32)", "class": "var(--x-set-c100)", "random": COL["null"],
      "stem": "var(--x-set-c100c)", "logits": "var(--x-set-veh)", "fut": "var(--fg)"}
PN = {"own": "Coherent Modes of ℓ", "pair": "Coherent Modes of ℓ, ℓ+1", "class": "grouped by class", "random": "random groups",
      "stem": "stem's Coherent Modes", "logits": "logits' Coherent Modes", "fut": "k-means on the futures"}
PDASH = {"random": "5 3"}
XCOL, YCOL = "var(--x-set-c100)", "var(--x-set-svhn)"          # schematics: the told side blue, the predicted side orange
BLOB_COL = ["var(--accent)", "var(--x-set-c100)", "var(--x-set-in32)", "var(--x-set-c100c)"]
MAPS = ["kept", "merged", "split", "shuffled within", "scrambled"]
MAPN = {"kept": "kept (rotated)", "merged": "two merged", "split": "one split", "shuffled within": "shuffled within",
        "scrambled": "scrambled"}


def ell(s="ℓ"):
    return s


def fx(key, value, places=2, source="", text=None, tier="P"):
    """Register a number computed here from the data file."""
    F.new(key, value, text if text is not None else rnd(value, places), f"{SRCN}: {source}", tier)
    return F.tok(key)


def ft(key):
    return F.t(key)


# ---------------------------------------------------------------- data access
def toy_row(m, walk="lazy", t=1):
    r = [r for r in TZ["rows"] if r["map"] == m and r["walk"] == walk and r["t"] == t]
    assert len(r) == 1, (m, walk, t)
    return r[0]


def inst(key="lazy:1"):
    return NET["inst"][key]


def frac(row, nm):
    return row["chi2"][nm] / row["total"]


# ---------------------------------------------------------------- the construction (summary figure)
def box(x, y, w, h, s, col="var(--fg)", fill="var(--bg)", dash=None, size=13, bold=False):
    d = f"stroke-dasharray:{dash};" if dash else ""
    return (f'<rect x="{f1(x)}" y="{f1(y)}" width="{f1(w)}" height="{f1(h)}" rx="6" style="fill:{fill};stroke:{col};stroke-width:1.5;{d}"/>'
            + T(x + w / 2, y + h / 2 + size * .36, s, "xch-end", "middle", f"font-size:{size}px;fill:{col};font-weight:{650 if bold else 500}"))


def i_(s):
    """Serif italic, for symbols inside sans text."""
    return f'<tspan style="font:italic 14px var(--serif)">{s}</tspan>'


def construction():
    """Z -> two lanes (layer l, layer m): network (exact), then t steps of the layer's walk (noise), then the clustering.
    Underneath, the two games: who is told what, what is predicted, and in which order clustering and stepping happen."""
    W, Ht = 780, 372
    b = []
    zx, zy = 56, 104
    lanes = [(56, "ℓ", "B", XCOL), (152, "m", "C", YCOL)]
    b.append(f'<rect x="{zx - 34}" y="{zy - 26}" width="68" height="52" rx="8" style="fill:var(--bg);stroke:var(--fg);stroke-width:1.8"/>')
    for i in range(4):          # a little image
        for j in range(3):
            b.append(f'<rect x="{zx - 26 + i * 13}" y="{zy - 19 + j * 11}" width="11" height="9" style="fill:var(--mute);opacity:{.15 + .2 * ((i * 3 + j * 5) % 4)}"/>')
    b.append(T(zx, zy + 44, "the image " + i_("Z"), "xch-label", "middle"))
    b.append(T(zx, zy + 60, "drawn uniformly", "xch-end", "middle"))
    b.append(T(zx, zy + 74, "from the n = " + str(N), "xch-end", "middle"))
    b.append(T(zx, zy + 88, "probe images", "xch-end", "middle"))
    xs = [130, 300, 520, 664]
    heads = ["network (exact)", "t steps of the layer's walk", "clustering"]
    for (y, l, c, col) in lanes:
        b.append(arrow(zx + 36, zy + (y - zy) * .35, xs[0], y + 0, "var(--ink-2)", 1.4))
        b.append(box(xs[0], y - 17, 112, 34, f"layer {l} activation", "var(--fg)"))
        b.append(arrow(xs[0] + 114, y, xs[1] + 52 - 2, y, "var(--ink-2)", 1.4))
        # the noisy read: a dot jittered off the activation
        b.append(box(xs[1] + 52, y - 17, 150, 34, "read " + i_(f"X{sub(l)}") + f" ~ " + i_(f"P{sub(l)}{sup('t')}(Z, ·)"), col, bold=True))
        b.append(arrow(xs[1] + 204, y, xs[3] - 2, y, "var(--ink-2)", 1.4))
        b.append(box(xs[3], y - 17, 100, 34, i_(f"{c}(X{sub(l)})"), col, bold=True))
    b.append(T(xs[0] + 56, 30, heads[0], "xch-label", "middle"))
    b.append(T(xs[1] + 127, 30, "+ noise: " + heads[1], "xch-label", "middle"))
    b.append(T(xs[3] + 50, 30, heads[2], "xch-label", "middle"))
    b.append(T(xs[1] + 127, 196, "reads of ℓ and m are independent given " + i_("Z") + ": joint law of (" + i_(f"X{sub('ℓ')}, X{sub('m')}") + ") = " + i_(f"P{sub('ℓ')}{sup('t')} P{sub('m')}{sup('t')}") + " / n",
                "xch-end", "middle"))
    # the two games
    y0 = 236
    b.append(L(10, y0 - 14, W - 10, y0 - 14, "stroke:var(--line);stroke-width:1"))
    rows = [
        ("(a) instantaneous", "the talk's score",
         [("told", i_("B(Z)") + ": the image's cluster, no noise", XCOL), ("predict", "a read " + i_(f"Y = X{sub('ℓ')}") + " of the same layer", YCOL)],
         "I(X;Y) − I(B(X);Y) = ‖(1 − Π" + sub("B") + ") Q‖²,  Q = P" + sub("ℓ") + sup("t")),
        ("(b) closure", "across layers ℓ → m",
         [("cluster, then step", "told " + i_(f"B(X{sub('ℓ')})") + ", predict " + i_(f"C(X{sub('m')})"), XCOL),
          ("step, then cluster", "told " + i_(f"X{sub('ℓ')}") + ", predict " + i_(f"C(X{sub('m')})"), YCOL)],
         "I(X" + sub("ℓ") + "; C(X" + sub("m") + ")) − I(B(X" + sub("ℓ") + "); C(X" + sub("m") + ")) = ‖(1 − Π" + sub("B") + ") Q Π" + sub("C") + "‖²,  Q = P" + sub("ℓ") + sup("t") + " P" + sub("m") + sup("t")),
    ]
    for r, (name, what, items, form) in enumerate(rows):
        y = y0 + r * 64
        b.append(T(10, y + 4, name, "xch-label"))
        b.append(T(10, y + 20, what, "xch-end"))
        for j, (k_, s, col) in enumerate(items):
            x = 160 + j * 300
            b.append(f'<rect x="{x}" y="{y - 10}" width="5" height="26" rx="2" style="fill:{col}"/>')
            b.append(T(x + 12, y + 1, k_, "xch-end", "start", f"fill:{col};font-weight:650"))
            b.append(T(x + 12, y + 16, s, "xch-end"))
        b.append(formula(160, y + 40, form, size=13.5))
    b.append(T(10, Ht - 4, "Π" + sub("B") + ": replace each row by its cluster's mean row.  Q/n is the joint law; every row of Q is one image's law of the future.", "xch-end"))
    return rep.svg(W, Ht, "Schematic of the construction. The image Z is drawn uniformly; the network maps it exactly to each layer's "
                   "activation; a read of layer l is t steps of that layer's walk from Z; reads of layers l and m are independent given Z. "
                   "Game (a), the talk's score: told the image's cluster B(Z), predict a read of the same layer; loss I(X;Y) minus I(B(X);Y). "
                   "Game (b), closure: told B(X_l) (cluster, then step) or X_l (step, then cluster), predict C(X_m); the closure error is "
                   "the difference.", 780, b)


# ---------------------------------------------------------------- figures
def reg(prefix, d, places=2):
    """A getter for rowplot that registers each value it hands out as a fact (so every printed number has a record)."""
    def get(key):
        v = d.get(key)
        if v is None:
            return None
        fx(f"plot.{prefix}.{key}".replace(" ", "_"), v, places, prefix)
        return v
    return get


def toy_clouds():
    """Six small scatter plots: the four clusters at layer l, then where each map sends every image at layer m."""
    x0, blob = TZ["x0"], TZ["blob"]
    keep = [i for i in range(len(blob)) if i % 4 == 0]             # every fourth image, to keep the SVG small
    W, cw, gap = 780, 118, 14
    b = []
    panels = [("layer ℓ", x0)] + [(MAPN[m], TZ["maps"][m]) for m in MAPS]
    for j, (name, xy) in enumerate(panels):
        ox = j * (cw + gap) + 4
        b.append(f'<rect x="{ox}" y="22" width="{cw}" height="{cw}" rx="4" style="fill:none;stroke:var(--line);stroke-width:1"/>')
        b.append(T(ox + cw / 2, 14, name, "xch-label" if j == 0 else "xch-end", "middle", "" if j == 0 else "font-weight:600;fill:var(--fg)"))
        for i in keep:
            px = ox + cw / 2 + xy[i][0] * cw / 15.5
            py = 22 + cw / 2 - xy[i][1] * cw / 15.5
            b.append(f'<circle cx="{f1(px)}" cy="{f1(py)}" r="1.9" style="fill:{BLOB_COL[blob[i]]};opacity:.85"/>')
        if j == 0:
            b.append(arrow(ox + cw + 2, 22 + cw / 2, ox + cw + gap - 1, 22 + cw / 2, "var(--ink-2)", 1.2, 5))
    b.append(T(4 + (cw + gap) * 1, cw + 40, "layer m under five maps (colour: the image's cluster B at layer ℓ)", "xch-end"))
    return rep.svg(W, cw + 46, "Synthetic toy: 400 points in four touching Gaussian blobs at layer l, coloured by blob; "
                   "at layer m the same images after five maps: rotated (kept), blob 2 moved onto blob 1 (merged), blob 4 cut into two "
                   "halves moved apart (split), images permuted within each blob (shuffled within), images permuted at random (scrambled).",
                   780, b)


def toy_rows():
    """Per map: the talk's score, the score against layer m, and the closure error with C = the clusters seen at m."""
    talk, one, onefut, half, two, err, nul = {}, {}, {}, {}, {}, {}, {}
    for m in MAPS:
        r = toy_row(m)
        talk[m] = r["parts"]["blobs"]["same"]["chi2"]
        one[m] = r["parts"]["blobs"]["one"]["chi2"]
        onefut[m] = r["parts"]["fut"]["one"]["chi2"]
        half[m] = r["blobs_seen"]["half_r"]["chi2"]
        two[m] = r["blobs_seen"]["two"]["chi2"]
        err[m] = half[m] - two[m]
        nul[m] = r["null"]["chi2"]
    return talk, one, onefut, half, two, err, nul


def toy_plot():
    talk, one, onefut, half, two, err, nul = toy_rows()
    hi = math.ceil(max(max(talk.values()), max(one.values()), max(half.values())))
    rows = [(m, MAPN[m]) for m in MAPS]
    f2 = lambda v: rnd(v, 2)
    Xl, Xm = "X" + sub("ℓ"), "X" + sub("m")
    leg = (f'<tspan style="fill:{XCOL};font-weight:650">● cluster, then step</tspan>   '
           f'<tspan style="fill:{YCOL};font-weight:650">● step, then cluster</tspan>')
    cols = [
        {"title": "(a) the talk’s score", "sub": "I(B(X);Y), Y a read of layer ℓ", "lo": 0, "hi": hi, "ticks": list(range(hi + 1)),
         "get": reg("toy.talk", talk), "fmt": f2},
        {"title": f"told B({Xl}), predict {Xm}", "sub": f"I(B({Xl}); {Xm})", "lo": 0, "hi": hi, "ticks": list(range(hi + 1)),
         "get": reg("toy.one", one), "null": reg("toy.null", nul), "null_label": "random groups", "fmt": f2},
        {"title": "(b) closure, C = groups at m", "sub": leg, "lo": 0, "hi": hi, "ticks": list(range(hi + 1)),
         "series": [{"colour": XCOL, "get": reg("toy.two", two)}, {"colour": YCOL, "get": reg("toy.half", half)}], "fmt": f2},
    ]
    return rep.rowplot(rows, cols, label="Toy, chi-squared information at one lazy step: the talk's score is the same for all five maps; "
                       "scores that read layer m separate them; the closure error (gap between the two dots) is large only for split and "
                       "scrambled.", W=860, lw=132, rh=34, maxw=900)


def heat_fig():
    """The identity on the toy: rows of Q (each image's law of where its read lands) and the rows replaced by cluster means."""
    cells = []
    for m in ("kept", "scrambled"):
        for k_, cap in (("q", "Q: one row per image"), ("mean", "Π<sub>B</sub>Q: rows → cluster mean")):
            cells.append(f'<div class="rid-heat"><img src="{TZ["pics"][f"{m}/{k_}"]}" alt="{H.escape(MAPN[m])}: {H.escape(re.sub("<[^>]+>", "", cap))}" '
                         f'width="300" height="300" loading="lazy"><span>{MAPN[m]}: {cap}</span></div>')
    return '<div class="rid-heats">' + "".join(cells) + "</div>"


class LogFmt:
    """y-axis tick text for log10 values."""
    def format(self, t):
        return f"{10 ** t:g}"


def ax_steps():
    ts = [t for t in NET["lazy_t"] if t > 0]
    return rep.ax_t(ts, [f"{t:g}" for t in ts], default=1, zero="0", label="t, steps of the stored (lazy) walk  (log scale)")


def layer_pts(vals, skip_none=True):
    return [(i + 1, v) for i, v in enumerate(vals) if v is not None]


def net_scale_plot(li):
    """Fraction kept I(B(X);Y)/I(X;Y) against the noise scale t, at one layer, every clustering."""
    ts = NET["lazy_t"]
    series = []
    for nm in ("own", "pair", "logits", "class", "stem", "random"):
        if li == 0 and nm == "stem" or li == NL - 1 and nm in ("pair", "logits"):
            continue
        pts = [(t, math.log10(inst(f"lazy:{t:g}")[li]["chi2"][nm] / inst(f"lazy:{t:g}")[li]["total"])) for t in ts]
        series.append({"pts": pts, "colour": PC[nm], "label": PN[nm], "dash": PDASH.get(nm), "width": 2.4 if nm == "own" else 1.6})
    yax = {"lo": -2.5, "hi": 0, "ticks": [-2, -1, 0], "fmt": LogFmt(), "label": "I(B(X);Y) / I(X;Y)  (log scale)",
           "sub": f"layer {SLN[SL[li]]}, Q = P{sub('ℓ')}{sup('t')}"}
    return rep.lineplot(series, ax_steps(), yax, W=460, Ht=270, right=168,
                        label=f"Fraction of I(X;Y) kept by each clustering at {SLN[SL[li]]}, against the number of lazy walk steps t.")


def net_matched_plot(target):
    rows = NET["matched"][str(target)]
    series = []
    for nm in ("own", "pair", "logits", "class", "stem", "random"):
        vals = [r["chi2"].get(nm) for r in rows]
        series.append({"pts": [(i + 1, v / r["total"]) for i, (v, r) in enumerate(zip(vals, rows)) if v is not None],
                       "colour": PC[nm], "label": PN[nm], "dash": PDASH.get(nm), "width": 2.4 if nm == "own" else 1.6})
    yax = {"lo": 0, "hi": 1, "ticks": [0, .25, .5, .75, 1], "label": "I(B(X);Y) / I(X;Y)",
           "sub": f"t chosen per layer so that I(X;Y) = {target}"}
    return rep.lineplot(series, rep.ax_layer(), yax, W=460, Ht=270, right=168,
                        label=f"Fraction kept by each clustering at every layer, with the walk scale matched so that I(X;Y) = {target} at every layer.")


def step_opt_plot():
    """Told the cluster of a read at l, predict the read at l+1: Coherent Modes against k-means on the futures and the bound."""
    st = NET["step"]
    one = NET["one"]["noisy"]
    series = [
        {"pts": layer_pts([s["bound"] for s in st]), "colour": PC["fut"], "label": "upper bound Σσ²", "dash": "2 3", "width": 1.4},
        {"pts": layer_pts([s["fut"] for s in st]), "colour": PC["fut"], "label": "k-means on futures", "width": 1.6},
        {"pts": layer_pts([one["pair"]["chi2"][l][l + 1] for l in range(NL - 1)]), "colour": PC["pair"], "label": PN["pair"], "width": 2},
        {"pts": layer_pts([one["own"]["chi2"][l][l + 1] for l in range(NL - 1)]), "colour": PC["own"], "label": PN["own"], "width": 2.4},
        {"pts": layer_pts([one["class"]["chi2"][l][l + 1] for l in range(NL - 1)]), "colour": PC["class"], "label": PN["class"], "width": 1.6},
        {"pts": layer_pts([one["random"]["chi2"][l][l + 1] for l in range(NL - 1)]), "colour": PC["random"], "label": PN["random"], "dash": "5 3", "width": 1.4},
    ]
    hi = math.ceil(max(s["bound"] for s in st))
    yax = {"lo": 0, "hi": hi, "ticks": list(range(0, hi + 1, 2)), "label": "I(B(X" + sub("ℓ") + "); X" + sub("ℓ+1") + ")",
           "sub": "χ² information, one lazy step per read"}
    return rep.lineplot(series, rep.ax_layer(label="from layer ℓ"), yax, W=460, Ht=280, right=168, leaders=True,
                        label="Told the cluster of a read at layer l, predict the read at l+1: Coherent Modes against k-means on the rows of Q and "
                              "the spectral upper bound, at every step.")


def closure_step_plot():
    """Both terms of the closure error at each step l -> l+1, B = CM(l), C = CM(l+1)."""
    c = NET["clo_own"]
    half = [c["half"][l][l + 1] for l in range(NL - 1)]
    two = [c["two"][l][l + 1] for l in range(NL - 1)]

    def under(X, Y):
        pts = [(X(l + 1), Y(half[l])) for l in range(NL - 1)] + [(X(l + 1), Y(two[l])) for l in reversed(range(NL - 1))]
        return [f'<path d="M{"L".join(f"{f1(x)},{f1(y)}" for x, y in pts)}Z" style="fill:var(--mute);opacity:.18"/>']
    series = [{"pts": layer_pts(half), "colour": YCOL, "label": "step, then cluster", "dots": True, "width": 2.2},
              {"pts": layer_pts(two), "colour": XCOL, "label": "cluster, then step", "dots": True, "width": 2.2}]
    yax = {"lo": 0, "hi": 8, "ticks": [0, 2, 4, 6, 8], "label": "χ² information about C(X" + sub("ℓ+1") + ")",
           "sub": "B = Coherent Modes of ℓ, C = of ℓ+1; grey = closure error"}
    return rep.lineplot(series, rep.ax_layer(label="from layer ℓ"), yax, W=440, Ht=280, right=130, under=under,
                        label="At each step l to l+1, I(X_l; C(X_l+1)) (step, then cluster) and I(B(X_l); C(X_l+1)) (cluster, then step), "
                              "with B and C the two layers' Coherent Modes; the grey band between them is the closure error.")


SPAN_STARTS = [0, 2, 4, 6, 8, 9]
SPAN_COL = ["var(--x-set-c100c)", "var(--x-set-anim)", "var(--accent)", "var(--x-set-in32)", "var(--x-set-c100)", "var(--x-set-veh)"]


def closure_span_plot():
    c = NET["clo_own"]
    series = []
    for j, l in enumerate(SPAN_STARTS):
        pts = [(m - l, c["half"][l][m] - c["two"][l][m]) for m in range(l, NL)]
        series.append({"pts": pts, "colour": SPAN_COL[j], "label": f"from {SLN[SL[l]]}", "dots": True, "width": 1.8})
    hi = math.ceil(max(max(p[1] for p in s["pts"]) for s in series))
    xax = rep.ax_lin(0, NL - 1, list(range(0, NL)), "span m − ℓ (layers)")
    yax = {"lo": 0, "hi": hi, "ticks": list(range(0, hi + 1)), "label": "closure error",
           "sub": "I(X" + sub("ℓ") + "; C(X" + sub("m") + ")) − I(B(X" + sub("ℓ") + "); C(X" + sub("m") + "))"}
    return rep.lineplot(series, xax, yax, W=440, Ht=280, right=100, leaders=True,
                        label="Closure error against the span m - l, for six starting layers; B = Coherent Modes of l, C = Coherent Modes of m; "
                              "span 0 is two reads of the same layer (the lumpability defect of the walk between clusters).")


def matrix_svg(M, title, sub_, label, colmark=True):
    """A 12 x 12 matrix of values; row = layer l where the partition is made and read, column = layer m that is predicted.
    Shade by value; the best row in each column is ringed."""
    M = [[float(v) for v in r] for r in M]
    lo = min(min(r) for r in M)
    hi = max(max(r) for r in M)
    cs, lx, ty = 26, 64, 50
    W = lx + NL * cs + 10
    Ht = ty + NL * cs + 46
    b = [T(0, 13, title, "xch-label"), T(0, 28, sub_, "xch-end")]
    short = ["stem"] + [f"b{i}" for i in range(1, 10)] + ["pool", "logits"]
    for i in range(NL):
        b.append(T(lx - 6, ty + i * cs + cs / 2 + 4, short[i], "xch-tick", "end"))
        b.append(T(lx + i * cs + cs / 2, ty + NL * cs + 14, short[i], "xch-tick", "middle", "font-size:10px"))
    best = [max(range(NL), key=lambda i: M[i][j]) for j in range(NL)]
    for i in range(NL):
        for j in range(NL):
            a = (M[i][j] - lo) / (hi - lo)
            b.append(f'<rect x="{lx + j * cs}" y="{ty + i * cs}" width="{cs - 1}" height="{cs - 1}" style="fill:var(--accent);fill-opacity:{.06 + .9 * a:.2f}">'
                     f'<title>made and read at {short[i]}, predict {short[j]}: {rnd(M[i][j], 2)}</title></rect>')
    if colmark:
        for j, i in enumerate(best):
            b.append(f'<rect x="{lx + j * cs + 2}" y="{ty + i * cs + 2}" width="{cs - 5}" height="{cs - 5}" rx="3" style="fill:none;stroke:var(--fg);stroke-width:2"/>')
    b.append(T(lx, ty - 8, "predict a read of layer m →", "xch-end"))
    b.append(T(lx + NL * cs / 2, ty + NL * cs + 34, "ringed: the clustering that predicts that column best", "xch-end", "middle"))
    return rep.svg(W, Ht, label, 400, b)


# ---------------------------------------------------------------- read-first schematics
def dictionary_svg():
    """Computational mechanics on the left, what it becomes here on the right."""
    W, x2 = 440, 128
    rows = [("hidden microstate", ["the image " + i_("Z") + f", uniform over {N}"]),
            ("past", ["a read " + i_(f"X{sub('ℓ')}") + " ~ " + i_(f"P{sub('ℓ')}{sup('t')}(Z, ·)") + " of layer ℓ"]),
            ("future", ["a read " + i_(f"X{sub('m')}") + ", independent of " + i_(f"X{sub('ℓ')}"), "given " + i_("Z")]),
            ("causal state", ["group the " + i_(f"X{sub('ℓ')}") + " with equal laws of " + i_(f"X{sub('m')}") + ":", "equal rows of " + i_("Q")]),
            ("prescience of B", [i_(f"I(B(X{sub('ℓ')}); X{sub('m')})") + " = " + i_("I(X;Y)") + " − ‖(1 − Π" + sub("B") + ") Q‖²"]),
            ("noise", ["t steps of each layer’s walk; at t = 0 every", "clustering into " + str(K) + " keeps exactly " + ft("t0.kept") + " of " + ft("t0.total")])]
    b, y = [], 2
    for a, cs in rows:
        b.append(L(0, y, W, y, "stroke:var(--line);stroke-width:1"))
        b.append(T(0, y + 19, a, "xch-label"))
        for j, c in enumerate(cs):
            b.append(T(x2, y + 19 + j * 17, c, "xch-end", "start", "font-size:13px;fill:var(--fg)"))
        y += 12 + 17 * len(cs) + 4
    return rep.svg(W, y + 4,
                   "Dictionary. Hidden microstate: the image Z, uniform. Past: a read X_l of layer l, t steps of its walk from Z. Future: a "
                   "read X_m, independent given Z. Causal state: group the X_l with equal laws of X_m (rows of Q). Prescience of a clustering "
                   "B: I(B(X_l); X_m) = I(X;Y) minus the k-means loss on the rows of Q. Noise: without it every clustering keeps the same.",
                   480, b)


def square_svg():
    """The commuting square: step then cluster (top, right) against cluster then step (left, bottom)."""
    W, Ht = 400, 222
    xl, xr, yt, yb = 70, 310, 40, 160
    b = []
    for x, y, s, col in ((xl, yt, i_(f"X{sub('ℓ')}"), "var(--fg)"), (xr, yt, i_(f"X{sub('m')}"), "var(--fg)"),
                         (xl, yb, i_(f"B(X{sub('ℓ')})"), XCOL), (xr, yb, i_(f"C(X{sub('m')})"), YCOL)):
        b.append(T(x, y + 5, s, "xch-label", "middle", f"fill:{col}"))
    b.append(arrow(xl + 30, yt, xr - 30, yt, YCOL, 2))
    b.append(T((xl + xr) / 2, yt - 10, "step (through " + i_("Z") + ")", "xch-end", "middle"))
    b.append(arrow(xr, yt + 14, xr, yb - 18, YCOL, 2))
    b.append(T(xr + 8, (yt + yb) / 2 + 4, "cluster", "xch-end", "start"))
    b.append(arrow(xl, yt + 14, xl, yb - 18, XCOL, 2))
    b.append(T(xl - 8, (yt + yb) / 2 + 4, "cluster", "xch-end", "end"))
    b.append(arrow(xl + 50, yb, xr - 44, yb, XCOL, 2))
    b.append(T((xl + xr) / 2, yb - 10, "coarse rule?", "xch-end", "middle"))
    b.append(T(xr, yb + 32, "step, then cluster: " + i_(f"I(X{sub('ℓ')}; C(X{sub('m')}))"), "xch-end", "end", f"fill:{YCOL};font-weight:600"))
    b.append(T(xr, yb + 50, "cluster, then step: " + i_(f"I(B(X{sub('ℓ')}); C(X{sub('m')}))"), "xch-end", "end", f"fill:{XCOL};font-weight:600"))
    return rep.svg(W, Ht, "Commuting square. Top and right: step from X_l to X_m, then cluster with C. Left and bottom: cluster X_l with B, "
                   "then predict C(X_m) from the cluster alone. The closure error is the information lost on the second path; it is zero "
                   "exactly when C(X_m) depends on X_l only through B(X_l).", 400, b)


def closure_scatter():
    """Every clustering at every step l -> l+1, C = B: x = step then cluster, y = cluster then step. On the diagonal = closed."""
    c = NET["clo"]
    pts = []
    for nm in ("own", "pair", "logits", "class", "stem", "random"):
        for l in range(NL - 1):
            h, t = c[nm]["half"][l][l + 1], c[nm]["two"][l][l + 1]
            if h is None:
                continue
            pts.append({"x": h, "y": t, "colour": PC[nm], "r": 3.4, "hollow": nm == "random",
                        "title": f"{PN[nm]}, {SL[l]} → {SL[l + 1]}: {rnd(h, 2)} and {rnd(t, 2)}"})
    hi = 8
    xax = rep.ax_lin(0, hi, list(range(0, hi + 1, 2)), "step, then cluster: I(X" + sub("ℓ") + "; C(X" + sub("ℓ+1") + "))")

    def under(X, Y):
        return [L(X(0), Y(0), X(hi), Y(hi), f"stroke:{COL['null']};stroke-width:1.2;stroke-dasharray:4 3"),
                T(X(3.4), Y(4.0), "diagonal: closed", "xch-end", "end", "fill:var(--ink-2)")]
    notes = [(.3, hi - .5 - .62 * j, PN[nm], "start", f"fill:{PC[nm] if nm != 'random' else 'var(--ink-2)'};font-weight:600")
             for j, nm in enumerate(("own", "pair", "logits", "class", "stem", "random"))]
    yax = {"lo": 0, "hi": hi, "ticks": list(range(0, hi + 1, 2)), "label": "cluster, then step: I(B(X" + sub("ℓ") + "); C(X" + sub("ℓ+1") + "))",
           "sub": "C = B: the same groups of images, read at ℓ+1"}
    return rep.scatter(pts, xax, yax, under=under, notes=notes, W=440, Ht=300,
                       label="Closure at every step l to l+1 with C = B, for every clustering: x is the information about C(X_l+1) when told "
                             "the read X_l, y when told only its cluster B(X_l). The dashed diagonal is zero closure error.")


def closure_cb_plot():
    """Closure error with C = B at each step, one line per clustering."""
    c = NET["clo"]
    series = []
    for nm in ("own", "pair", "logits", "class", "stem", "random"):
        pts = [(l + 1, c[nm]["half"][l][l + 1] - c[nm]["two"][l][l + 1]) for l in range(NL - 1) if c[nm]["half"][l][l + 1] is not None]
        series.append({"pts": pts, "colour": PC[nm], "label": PN[nm], "dash": PDASH.get(nm), "width": 2.4 if nm == "own" else 1.6})
    yax = {"lo": 0, "hi": .6, "ticks": [0, .2, .4, .6], "label": "closure error, C = B",
           "sub": "I(X" + sub("ℓ") + "; B(X" + sub("ℓ+1") + ")) − I(B(X" + sub("ℓ") + "); B(X" + sub("ℓ+1") + "))"}
    return rep.lineplot(series, rep.ax_layer(label="from layer ℓ"), yax, W=460, Ht=280, right=168, leaders=True,
                        label="Closure error with C = B at each step l to l+1, for every clustering.")


def shannon_tau():
    """Kendall's tau between the chi-squared and the Shannon ranking of the clusterings, per layer."""
    def tau(a, b):
        c = d = 0
        for i in range(len(a)):
            for j in range(i + 1, len(a)):
                s = (a[i] - a[j]) * (b[i] - b[j])
                c, d = c + (s > 0), d + (s < 0)
        return (c - d) / (c + d)
    out = {}
    for key in ("lazy:1", "lazy:4", "plain:1"):
        v = []
        for l, r in enumerate(inst(key)):
            ks = [k for k in r["shannon"] if not (l == 0 and k == "stem")]
            v.append(tau([r["chi2"][k] for k in ks], [r["shannon"][k] for k in ks]))
        out[key] = v
    v = []
    for l in range(NL - 1):
        ks = [k for k in ("own", "pair", "logits", "class", "stem", "random") if NET["clo"][k]["half"][l][l + 1] is not None]
        e = [NET["clo"][k]["half"][l][l + 1] - NET["clo"][k]["two"][l][l + 1] for k in ks]
        es = [NET["clo"][k]["half_s"][l][l + 1] - NET["clo"][k]["two_s"][l][l + 1] for k in ks]
        v.append(tau(e, es))
    out["clo"] = v
    return out


def shannon_plot(tz):
    series = [{"pts": layer_pts(tz["lazy:1"]), "colour": PC["own"], "label": "score (a), t = 1", "width": 2.2},
              {"pts": layer_pts(tz["lazy:4"]), "colour": PC["pair"], "label": "score (a), t = 4", "width": 1.6},
              {"pts": layer_pts(tz["plain:1"]), "colour": PC["class"], "label": "(a), plain walk", "width": 1.6, "dash": "5 3"},
              {"pts": layer_pts(tz["clo"]), "colour": YCOL, "label": "closure error", "width": 2.2, "dots": True}]
    yax = {"lo": -.2, "hi": 1, "ticks": [0, .5, 1], "label": "Kendall τ, χ² ranking vs Shannon ranking",
           "sub": "over the clusterings at one layer; 1 = same order"}
    return rep.lineplot(series, rep.ax_layer(), yax, W=440, Ht=250, right=120, leaders=True,
                        label="Kendall tau between the chi-squared and the Shannon ranking of the clusterings at each layer: the same-layer "
                              "score at t = 1 and 4 and on the plain walk, and the closure error at the step from that layer.")


def card_fig():
    talk, one, onefut, half, two, err, nul = toy_rows()
    rows = [(m, MAPN[m]) for m in MAPS]
    cols = [{"title": "talk's score", "lo": 0, "hi": 3, "ticks": [0, 3], "get": lambda m: talk[m], "fmt": lambda v: rnd(v, 2)},
            {"title": "closure error", "lo": 0, "hi": 1, "ticks": [0, 1], "get": lambda m: err[m], "fmt": lambda v: rnd(v, 2)}]
    return rep.rowplot(rows, cols, W=326, lw=112, rh=20, maxw=420,
                       label="Toy: the talk's score is the same for all five maps; the closure error is large only for the split and the "
                             "scrambled map. " + "; ".join(f"{MAPN[m]}: {rnd(talk[m], 2)}, {rnd(err[m], 2)}" for m in MAPS))


# ---------------------------------------------------------------- facts (every number in the prose and tables)
SHORT = ["stem"] + [f"b{i}" for i in range(1, 10)] + ["pool", "logits"]
EARLY, LATE = range(0, 9), range(9, NL)          # stem..b8, b9..logits
pct = lambda v, p=1: f"{100 * v:.{p}f}%"


def rng_(key, vals, places=2, source="", fmt=None):
    lo, hi = min(vals), max(vals)
    f = fmt or (lambda v: rnd(v, places))
    fx(f"{key}.lo", lo, places, source, f(lo))
    fx(f"{key}.hi", hi, places, source, f(hi))
    return f"{ft(key + '.lo')}–{ft(key + '.hi')}", F.tok(key + ".lo") + "–" + F.tok(key + ".hi")


V = {}


def facts():
    # t = 0: every clustering into k groups keeps exactly k - 1
    z = inst("lazy:0")
    assert all(abs(v - (K - 1)) < 1e-9 for r in z for v in r["chi2"].values()) and all(abs(r["total"] - (N - 1)) < 1e-9 for r in z)
    fx("t0.kept", K - 1, 0, "inst lazy:0, every clustering, every layer")
    fx("t0.total", N - 1, 0, "inst lazy:0 total")
    fx("k", K, 0, "net.k")
    fx("n", N, 0, "net.n")
    # toy
    talk, one, onefut, half, two, err, nul = toy_rows()
    assert max(talk.values()) - min(talk.values()) < .01, talk
    fx("toy.talk", talk["kept"], 2, "toy rows lazy t=1, blobs same")
    for m in MAPS:
        k_ = m.replace(" ", "_")
        fx(f"toy.err.{k_}", err[m], 2, f"toy {m}: blobs_seen half_r - two")
        fx(f"toy.one.{k_}", one[m], 2, f"toy {m}: blobs one")
    assert min(err["split"], err["scrambled"]) > 10 * max(err["kept"], err["merged"], err["shuffled within"])
    V["toy_ok"] = rng_("toy.err.closed", [err[m] for m in ("kept", "merged", "shuffled within")], 2, "toy closure error, kept/merged/shuffled")
    fx("toy.n", TZ["n_per_blob"] * 4, 0, "toy n_per_blob x 4")
    # identity checks
    ids = [c for c in NET["checks"] if c["what"] == "identity"]
    fx("id.n", len(ids), 0, "checks: identity rows (loss = residual = mean row distance)")
    c0 = [c for c in ids if c["l"] == 0 and c["m"] == 1 and c["part"] == "own"][0]
    fx("id.loss", c0["loss"], 0, "checks: stem->b1 own loss")
    fx("id.comm", c0["comm"], 2, "checks: stem->b1 own commutator")
    fx("id.ratio", max(c["comm"] / c["loss"] for c in ids), 3, "checks: max commutator / loss", pct(max(c["comm"] / c["loss"] for c in ids)))
    on = NET["one"]["noisy"]
    gp = [NET["step"][l]["fut"] - on["pair"]["chi2"][l][l + 1] for l in range(NL - 1)]
    go = [NET["step"][l]["fut"] - on["own"]["chi2"][l][l + 1] for l in range(NL - 1)]
    fx("gap.pair", max(gp), 2, "max over steps: fut - pair, one-sided noisy")
    fx("gap.own", max(go), 2, "max over steps: fut - own, one-sided noisy")
    fx("gap.own.at", SHORT[go.index(max(go))], 0, "step where fut - own is largest", SHORT[go.index(max(go))] + " → " + SHORT[go.index(max(go)) + 1])
    # scale
    li = 5
    for t in (1, 32):
        fx(f"scale.b5.t{t}", frac(inst(f"lazy:{t}")[li], "own"), 3, f"inst lazy:{t} b5 own / total", pct(frac(inst(f"lazy:{t}")[li], "own")))
    fx("null.frac", (K - 1) / (N - 1), 4, "(k - 1)/(n - 1)", pct((K - 1) / (N - 1), 2))
    good = sum(1 for key, rows in NET["inst"].items() if not key.endswith(":0") for r in rows
               if r["chi2"]["own"] > r["chi2"]["class"] > r["chi2"]["random"])
    tot = sum(1 for key, rows in NET["inst"].items() if not key.endswith(":0") for r in rows)
    assert good == tot
    fx("rank.n", tot, 0, "layer x walk-scale settings with own > class > random")
    mt = NET["matched"]["9"]
    V["m9e"] = rng_("m9.own.early", [mt[l]["chi2"]["own"] / mt[l]["total"] for l in EARLY], 2, "matched I=9, own frac, stem..b8", lambda v: pct(v, 0))
    V["m9l"] = rng_("m9.own.late", [mt[l]["chi2"]["own"] / mt[l]["total"] for l in LATE], 2, "matched I=9, own frac, b9..logits", lambda v: pct(v, 0))
    # closure
    c = NET["clo"]["own"]
    V["cbe"] = rng_("clo.cb.early", [c["half"][l][l + 1] - c["two"][l][l + 1] for l in range(0, 9)], 2, "clo own C=B step error, stem..b8")
    V["cbl"] = rng_("clo.cb.late", [c["half"][l][l + 1] - c["two"][l][l + 1] for l in (9, 10)], 2, "clo own C=B step error, b9->pool, pool->logits")
    V["cbr"] = rng_("clo.cb.random", [NET["clo"]["random"]["half"][l][l + 1] - NET["clo"]["random"]["two"][l][l + 1] for l in range(NL - 1)], 2,
                    "clo random C=B step error")
    rng_("clo.cb.class", [NET["clo"]["class"]["half"][l][l + 1] - NET["clo"]["class"]["two"][l][l + 1] for l in range(NL - 1)], 2,
         "clo class C=B step error")
    co = NET["clo_own"]
    V["coe"] = rng_("clo.own.early", [co["half"][l][l + 1] - co["two"][l][l + 1] for l in range(0, 9)], 2, "clo_own step error, stem..b8")
    V["col"] = rng_("clo.own.late", [co["half"][l][l + 1] - co["two"][l][l + 1] for l in (9, 10)], 2, "clo_own step error, last two steps")
    for s in range(1, 5):
        fx(f"span.b5.{s}", co["half"][5][5 + s] - co["two"][5][5 + s], 2, f"clo_own b5 -> {SHORT[5 + s]}")
    # matrices
    o, e = on["own"]["chi2"], NET["one"]["exact"]["own"]["chi2"]
    win = [max(range(NL), key=lambda i: o[i][j]) for j in range(NL)]
    assert all(max(range(NL), key=lambda i: e[i][j]) == j for j in range(NL))
    late_cols = [SHORT[j] for j in range(NL) if win[j] >= 9 and j < 9]
    fx("mat.cols", len(late_cols), 0, "noisy one-sided own: columns before b9 won by pool/logits rows", f"{late_cols[0]}–{late_cols[-1]}")
    fx("mat.b6.logits", o[NL - 1][6], 2, "noisy one-sided: logits' own CM row, b6 column")
    fx("mat.b6.own", o[6][6], 2, "noisy one-sided: b6's own CM, b6 column")
    # Shannon
    tz = shannon_tau()
    V["tau"] = tz
    fx("tau.a.min", min(min(tz[k]) for k in ("lazy:1", "lazy:4", "plain:1")), 2, "min Kendall tau, same-layer score")
    fx("tau.clo.min", min(tz["clo"]), 2, "min Kendall tau, closure error at a step")
    fx("tau.clo.at", SHORT[tz["clo"].index(min(tz["clo"]))], 0, "layer of the min", SHORT[tz["clo"].index(min(tz["clo"]))])


# ---------------------------------------------------------------- panels
def tok(k):
    return F.tok(k)


def answer():
    return ("<strong>The talk’s same-layer score cannot see the layer-to-layer map; scores predicting a later layer can. "
            "Walk scale sets levels, not rankings.</strong>")


def wide(html_, minw=640):
    """A wide figure scrolls sideways on a narrow screen instead of shrinking its text."""
    return f'<div style="overflow-x:auto"><div style="min-width:{minw}px">{html_}</div></div>'


def summary():
    return (f'<div class="rp-row rp-n1" id="{PRE}-summary">\n'
            + rep.schematic(wide(construction()), "The construction: who is told what, and in which order").replace(
                "\n</figure>", f'\n<p class="x-scope">ResNet-20 on CIFAR-10, {ft("n")} probe images, k = {ft("k")} clusters. '
                'χ² information throughout; the walk scale t is stated beside every number.</p>\n</figure>')
            + "\n</div>")


def heat_plot():
    cells = []
    for m in ("kept", "scrambled"):
        for k_, cap in (("q", f"{i_('Q')}"), ("mean", "Π<sub>B</sub>Q")):
            cap = "Q" if k_ == "q" else "Π<sub>B</sub>Q: rows → cluster mean"
            cells.append(f'<div style="margin:0"><img src="{TZ["pics"][f"{m}/{k_}"]}" alt="{H.escape(MAPN[m])}: '
                         f'{"Q" if k_ == "q" else "rows replaced by their cluster mean"}" width="300" height="300" loading="lazy" '
                         f'style="width:100%;height:auto;display:block;border:1px solid var(--line)">'
                         f'<span style="font:12px/1.3 var(--sans);color:var(--ink-2)">{MAPN[m]}: {cap}</span></div>')
    return '<div style="display:grid;grid-template-columns:1fr 1fr;gap:10px 12px;max-width:360px">' + "".join(cells) + "</div>"


def panels():
    out = []
    out.append(rep.panel(
        f"{PRE}-read", None, "The dictionary, and the order of clustering and stepping", tag="Read first",
        figures=[rep.schematic(dictionary_svg(), "Computational mechanics → this page"),
                 rep.schematic(square_svg(), "Score (b): two paths to C(X<sub>m</sub>)")], small=True))
    out.append(rep.panel(
        f"{PRE}-toy", None, "Toy: the talk’s score is identical for all five maps", tag="Toy · ground truth known",
        figures=[rep.plot(wide(toy_clouds() + "\n" + toy_plot(), 700),
                          f"{ft('toy.n')} points, four blobs, 10-NN lazy walk, t = 1 · tick: mean of 20 random groupings",
                          "Five maps from layer ℓ to layer m, and the three scores")],
        verdict_=rep.verdict("held", f"Talk’s score: {tok('toy.talk')} for every map. Closure error: {tok('toy.err.split')} split, "
                                     f"{tok('toy.err.scrambled')} scrambled, ≤ {tok('toy.err.closed.hi')} otherwise."),
        more=(f"<p>“Clusters seen at m”: the groups visible at layer m (three after the merge, five after the split). "
              f"Shuffling images within a blob destroys the microstate but keeps the blobs, so its closure error is "
              f"{tok('toy.err.shuffled_within')}: a coarse rule exists. Told B(X<sub>ℓ</sub>), predicting X<sub>m</sub>: kept "
              f"{tok('toy.one.kept')}, merged {tok('toy.one.merged')}, scrambled {tok('toy.one.scrambled')}.</p>")))
    out.append(rep.panel(
        f"{PRE}-identity", None, "Loss is k-means on rows of Q; Coherent Modes nearly minimise it",
        tag="Testing the dictionary",
        figures=[rep.plot(heat_plot(), "rows and columns ordered by the four blobs", "Toy: Q = P<sub>ℓ</sub>P<sub>m</sub> and its cluster means"),
                 rep.plot(step_opt_plot(), "one line per clustering · one point per step", "ResNet-20: told B(X<sub>ℓ</sub>), predict X<sub>ℓ+1</sub>")],
        verdict_=rep.verdict("held", f"Identity holds at all {tok('id.n')} checked pairs; Coherent Modes of ℓ, ℓ+1 come within "
                                     f"{tok('gap.pair')} of optimal."),
        more=(f"<p>With uniform marginals, I(X;Y) − I(B(X);Y) = ‖(1 − Π<sub>B</sub>)Q‖² = the mean χ² distance from each row of Q "
              f"to its cluster’s mean row; the best clustering is k-means on the rows of Q (“k-means on the futures”: spectral start, "
              f"then Lloyd). One layer’s own Coherent Modes fall short by up to {tok('gap.own')} (at {tok('gap.own.at')}). "
              f"The commutator bound ‖(1 − Π<sub>B</sub>)QΠ<sub>C</sub>‖² ≤ loss holds but is far from tight: stem → block 1, "
              f"{tok('id.comm')} against {tok('id.loss')} (ratio at most {tok('id.ratio')}).</p>")))
    out.append(rep.panel(
        f"{PRE}-scale", None, "Score (a): walk scale sets the level, not the ranking", tag="Score (a) · same layer",
        figures=[rep.plot(net_scale_plot(5), "one line per clustering", "Block 5, against walk steps t"),
                 rep.plot(net_matched_plot(9), "t chosen per layer", "Every layer at a matched scale")],
        verdict_=rep.verdict("held", f"Block 5’s Coherent Modes keep {tok('scale.b5.t1')} at t = 1, {tok('scale.b5.t32')} at t = 32; "
                                     f"the ranking never changes."),
        more=(f"<p>At t = 1 most of I(X;Y) is the walk’s half-mass on staying put, so every clustering keeps little. Random groups "
              f"keep exactly (k − 1)/(n − 1) = {tok('null.frac')} of I(X;Y) on average, at every scale. Matched so that "
              f"I(X;Y) = 9 at every layer, Coherent Modes keep {V['m9e'][1]} at stem–block 8 and {V['m9l'][1]} at block 9–logits; "
              f"the jump at block 9 is there at every matched level (3, 9, 27, 81). Coherent Modes &gt; grouped by class &gt; random "
              f"groups in all {tok('rank.n')} layer × scale settings.</p>")))
    out.append(rep.panel(
        f"{PRE}-closure", None, "Score (b), each layer’s own modes: error grows with span",
        tag="Score (b) · across layers",
        figures=[rep.plot(closure_step_plot(), "B, C = the two layers’ Coherent Modes", "Both terms, step ℓ → ℓ+1"),
                 rep.plot(closure_span_plot(), "one line per starting layer ℓ", "Error against span m − ℓ")],
        verdict_=rep.verdict("held", f"Step error {V['coe'][1]} up to block 8, {V['col'][1]} after; from block 5 it rises "
                                     f"{tok('span.b5.1')} → {tok('span.b5.4')} over four layers."),
        more=(f"<p>From block 5, span 1 to 4: {tok('span.b5.1')}, {tok('span.b5.2')}, {tok('span.b5.3')}, {tok('span.b5.4')}. "
              f"Span 0 (m = ℓ, two reads of one layer) is the lumpability defect of the walk between the clusters.</p>")))
    out.append(rep.panel(
        f"{PRE}-closure-cb", None, "Score (b), same groups at both layers: every clustering nearly closes",
        tag="Score (b) · C = B",
        figures=[rep.plot(closure_scatter(), "one dot = one clustering at one step", "Both terms, every step"),
                 rep.plot(closure_cb_plot(), "one line per clustering", "Closure error, step ℓ → ℓ+1")],
        verdict_=rep.verdict("held", f"Coherent Modes {V['cbe'][1]}, later {V['cbl'][1]}; grouped by class up to "
                                     f"{tok('clo.cb.class.hi')}; random groups lowest."),
        more=(f"<p>Random groups have the smallest error ({V['cbr'][1]}) because both terms are small; the error alone would rank "
              f"them best, so both terms are drawn.</p>")))
    out.append(rep.panel(
        f"{PRE}-matrix", None, "Told a noisy read, late layers’ clusterings predict middle layers",
        tag="One-sided · every pair of layers",
        figures=[rep.plot(matrix_svg([[v / max(r[j] for r in NET["one"]["noisy"]["own"]["chi2"]) for j, v in enumerate(row)]
                                      for row in NET["one"]["noisy"]["own"]["chi2"]],
                                     "Told B(X" + sub("ℓ") + "), a noisy read’s cluster", "I(B(X" + sub("ℓ") + "); X" + sub("m") + ") / column maximum",
                                     "Matrix: told the Coherent Mode of a noisy read of layer l, predict a read of layer m; shaded by "
                                     "value over the column maximum; the best row of each column ringed."),
                          "row = layer ℓ, its own Coherent Modes", "Noisy past"),
                 rep.plot(matrix_svg([[v / max(r[j] for r in NET["one"]["exact"]["own"]["chi2"]) for j, v in enumerate(row)]
                                      for row in NET["one"]["exact"]["own"]["chi2"]],
                                     "Told B(Z), the image’s own cluster", "I(B(Z); X" + sub("m") + ") / column maximum",
                                     "Matrix: told the Coherent Mode of the image itself at layer l, predict a read of layer m; shaded by "
                                     "value over the column maximum; the best row of each column ringed."),
                          "row = layer ℓ, its own Coherent Modes", "Exact past")],
        verdict_=rep.verdict("held", f"Noisy past: pooled or logits clusterings win columns {tok('mat.cols')}. Exact past: each layer’s own wins."),
        more=(f"<p>Column block 6: logits’ Coherent Modes {tok('mat.b6.logits')}, block 6’s own {tok('mat.b6.own')}. A noisy read of a "
              f"late layer gives away its cluster more reliably, which this score rewards. The cluster-patching page found the same: "
              f"the partition nearest the output wins (<a href=\"#experiments/cg-patching\">cg-patching</a>). Measurement noise has "
              f"no arrow: I(X<sub>ℓ</sub>; X<sub>m</sub>) is symmetric; direction comes only from who is told the cluster.</p>")))
    out.append('<aside class="x-interp" aria-label="Interpretation"><b>Our reading</b> Score (a) cannot be the definition: it ignores '
               "the map. Score (b) asks the right question, if both terms, the scale and the span are stated.</aside>")
    out.append(rep.panel(
        f"{PRE}-shannon", None, "Shannon information reorders only near-tied closure errors", tag="Check · χ² against Shannon",
        figures=[rep.plot(shannon_plot(V["tau"]), "one line per score", "Do the two informations rank alike?")],
        more=(f"<p>Same-layer rankings agree (τ ≥ {tok('tau.a.min')}). Closure errors with C = B are nearly tied across the "
              f"non-random clusterings and reorder (τ = {tok('tau.clo.min')} at {tok('tau.clo.at')}).</p>"), small=True))
    return out


# ---------------------------------------------------------------- foot
def cell(key, v, places=2, src="", text=None):
    return fx(key, v, places, src, text)


def numbers():
    r1 = inst("lazy:1")
    rows = [["I(X;Y)"] + [cell(f"tab.a1.total.{SHORT[l]}", r["total"], 1, "inst lazy:1 total") for l, r in enumerate(r1)]]
    for nm in ("own", "pair", "logits", "class", "stem", "random", "fut"):
        rows.append([PN[nm]] + [cell(f"tab.a1.{nm}.{SHORT[l]}", r["chi2"][nm], 2, f"inst lazy:1 chi2 {nm}") if r["chi2"].get(nm) is not None else "–"
                                for l, r in enumerate(r1)])
    rows.append(["random, mean of 20"] + [cell(f"tab.a1.null.{SHORT[l]}", r["null"], 2, "inst lazy:1 null") for l, r in enumerate(r1)])
    t1 = rep.table(["(a) at t = 1, χ²"] + SHORT, rows)
    mt = NET["matched"]["9"]
    rows = [["t"] + [cell(f"tab.m9.t.{SHORT[l]}", r["t"], 1, "matched 9 t") for l, r in enumerate(mt)]]
    for nm in ("own", "class", "random"):
        rows.append([PN[nm]] + [cell(f"tab.m9.{nm}.{SHORT[l]}", r["chi2"][nm] / r["total"], 3, f"matched 9 {nm}/total",
                                     pct(r["chi2"][nm] / r["total"])) for l, r in enumerate(mt)])
    t2 = rep.table(["(a), I(X;Y) = 9"] + SHORT, rows)
    c, co, st = NET["clo"]["own"], NET["clo_own"], NET["step"]
    steps = [f"{SHORT[l]}→{SHORT[l + 1]}" for l in range(NL - 1)]
    rows = [["C = B: step, then cluster"] + [cell(f"tab.cb.half.{l}", c["half"][l][l + 1], 2, "clo own half") for l in range(NL - 1)],
            ["C = B: cluster, then step"] + [cell(f"tab.cb.two.{l}", c["two"][l][l + 1], 2, "clo own two") for l in range(NL - 1)],
            ["C = CM(ℓ+1): step, then cluster"] + [cell(f"tab.co.half.{l}", co["half"][l][l + 1], 2, "clo_own half") for l in range(NL - 1)],
            ["C = CM(ℓ+1): cluster, then step"] + [cell(f"tab.co.two.{l}", co["two"][l][l + 1], 2, "clo_own two") for l in range(NL - 1)],
            ["one-sided, k-means on futures"] + [cell(f"tab.st.fut.{l}", st[l]["fut"], 2, "step fut") for l in range(NL - 1)],
            ["one-sided, upper bound"] + [cell(f"tab.st.bound.{l}", st[l]["bound"], 2, "step bound") for l in range(NL - 1)]]
    t3 = rep.table(["(b), B = Coherent Modes of ℓ, t = 1"] + steps, rows)
    talk, one, onefut, half, two, err, nul = toy_rows()
    rows = [[MAPN[m], cell(f"tab.toy.total.{m}", toy_row(m)["total"]["chi2"], 2, "toy total"), cell(f"tab.toy.talk.{m}", talk[m], 2, "toy talk"),
             cell(f"tab.toy.one.{m}", one[m], 2, "toy one"), cell(f"tab.toy.fut.{m}", onefut[m], 2, "toy fut"),
             cell(f"tab.toy.half.{m}", half[m], 2, "toy half"), cell(f"tab.toy.two.{m}", two[m], 2, "toy two")] for m in MAPS]
    t4 = rep.table(["toy, t = 1", "I(X<sub>ℓ</sub>;X<sub>m</sub>)", "talk’s score", "I(B;X<sub>m</sub>)", "futures k-means",
                    "step, then cluster", "cluster, then step"], rows)
    return t4 + t1 + t2 + t3


def definitions():
    return f"""<dl class="rp-dl">
<dt>Walk P<sub>ℓ</sub></dt><dd>Layer ℓ’s lazy 15-nearest-neighbour walk on the {tok('n')} probe images (CIFAR-10 test set, ResNet-20), Sinkhorn-balanced as stored: symmetric, doubly stochastic, half its mass on staying put. t = number of steps; the plain walk is 2P − I.</dd>
<dt>χ² information</dt><dd>I(A;B) = Σ J(a,b)²/(p(a)q(b)) − 1 for a joint J with marginals p, q. Shannon information (nats) is computed beside it.</dd>
<dt>Q and Π<sub>B</sub></dt><dd>Q = n × the joint law of (told, predicted); score (a) Q = P<sub>ℓ</sub><sup>t</sup>, score (b) Q = P<sub>ℓ</sub><sup>t</sup>P<sub>m</sub><sup>t</sup>. Π<sub>B</sub> replaces each row by its cluster’s mean row.</dd>
<dt>Score (a), instantaneous</dt><dd>I(X;Y) − I(B(X);Y): told the image’s cluster B(Z), predict a read of the same layer. The talk’s score.</dd>
<dt>Score (b), closure</dt><dd>I(X<sub>ℓ</sub>; C(X<sub>m</sub>)) − I(B(X<sub>ℓ</sub>); C(X<sub>m</sub>)) = ‖(1 − Π<sub>B</sub>)QΠ<sub>C</sub>‖². Zero exactly when C(X<sub>m</sub>) depends on X<sub>ℓ</sub> only through B(X<sub>ℓ</sub>).</dd>
<dt>Coherent Modes</dt><dd>k-means (k = {tok('k')}, best of 8 starts by inertia) on the 9 leading nontrivial eigenvectors of one layer’s walk, scaled by their eigenvalues; “of ℓ, ℓ+1”: the same on (P<sub>ℓ</sub> + P<sub>ℓ+1</sub>)/2. The stem’s and the logits’ are also used at every layer, as diagnostics.</dd>
<dt>Grouped by class, random groups</dt><dd>The 10 CIFAR-10 classes (200 images each); balanced random partitions into 10 groups of 200 (one fixed draw plotted, the mean of 20 as the null).</dd>
<dt>k-means on the futures, upper bound</dt><dd>The minimiser of the loss: spectral start, then Lloyd on the rows of Q. Upper bound: Σ of the k − 1 largest nontrivial squared singular values of Q.</dd>
<dt>Matched scale</dt><dd>t chosen per layer (fractional, through the eigenvalues) so that I(X;Y) is the same at every layer.</dd>
<dt>Toy</dt><dd>Four touching 2-D Gaussian blobs, {tok('toy.n')} points, 10-NN lazy walk at each “layer”; the map from ℓ to m is a rotation (kept), blob 2 moved onto blob 1 (merged), blob 4 cut in half and the halves moved apart (split), a permutation within each blob (shuffled within), or a random permutation (scrambled).</dd>
</dl>"""


def links():
    code = " · ".join(f'<a href="{GH}{p}">{p.split("/")[-1]}</a>' for p in ["info_defs.py", "site/xsite/gen_rep_info-defs.py"])
    return (f'Code: {code}. Data: <a href="{GH}site/assets/x/{SRCN}">{SRCN}</a>. Related: '
            '<a href="#experiments/cg-patching">cluster patching</a> (the partition nearest the output wins).')


PHI = ("No Φ on this page: every clustering is made from single layers’ walks P<sub>ℓ</sub> (ResNet-20, "
       "CIFAR-10, n = 2000 probe images), or from the class labels, or at random.")


def card():
    c = {"answer": re.sub(r"<[^>]+>", "", answer()),
         "numbers": [f"toy: the talk’s score is {tok('toy.talk')} for all five maps; closure error {tok('toy.err.split')} (split), "
                     f"{tok('toy.err.scrambled')} (scrambled), at most {tok('toy.err.closed.hi')} otherwise",
                     f"block 5’s Coherent Modes keep {tok('scale.b5.t1')} of I(X;Y) at t = 1 and {tok('scale.b5.t32')} at t = 32; "
                     f"random groups always {tok('null.frac')}",
                     f"closure error per step, Coherent Modes: {V['cbe'][1]} with C = B, {V['coe'][1]} with the next layer’s own modes"],
         "figure": card_fig()}
    return {"card": c, "pins": {str(SRC.relative_to(ROOT)): hashlib.sha256(SRC.read_bytes()).hexdigest()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    facts()
    page = rep.report(ENTRY, TITLE, answer(), [rep.CLUSTER, rep.COMPARE], summary(), panels(), numbers(), definitions(), links(),
                      PRE, phi=PHI)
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
