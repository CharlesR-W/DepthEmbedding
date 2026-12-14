"""Report `training-choices`: which training choices change the embedding?

Replaces three long pages that used the same statistic: `x1-data` (training data), `ae-objective` (autoencoder against classifier)
and `pre-pipelines` (pretrained ViT-B checkpoints).  All three stay on disk as the audited source.  Every number is copied from
their `*.facts.json` or read from their payloads (`site/assets/x/<old>.json`) and registered with its path; nothing is typed here
and no embedding is recomputed.

    uv run python site/xsite/gen_rep_training-choices.py            # writes the fragment, the facts and the payload
    uv run python site/xsite/gen_rep_training-choices.py --check    # exit 1 if any of the three is out of date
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
from rep import COL, L, T, arrow, f1, rnd, sub  # noqa: E402

ROOT = rep.ROOT
ENTRY, PRE = "training-choices", "rt"
TITLE = "Which training choices change the embedding?"
PAGE = ROOT / f"site/content/experiments/{ENTRY}.html"
OUT_FACTS = ROOT / f"site/assets/x/{ENTRY}.facts.json"
OUT_CARD = ROOT / f"site/assets/x/{ENTRY}.json"
GH = "https://github.com/CharlesR-W/DepthEmbedding/blob/talk-tab/"
SRC = {ns: ROOT / f"site/assets/x/{old}.json" for ns, old in [("x1", "x1-data"), ("ae", "ae-objective"), ("pre", "pre-pipelines")]}

F = rep.Facts(ENTRY)
F.source("x1", "x1-data")
F.source("ae", "ae-objective")
F.source("pre", "pre-pipelines")
J1, JA, JP = (json.loads(SRC[ns].read_text()) for ns in ("x1", "ae", "pre"))


def V(ns, key):
    """Copy an audited fact; return its unrounded value."""
    return F.cp(ns, key)


def tx(ns, key):
    """Copy an audited fact; return its text (for SVG labels)."""
    F.cp(ns, key)
    return F.t(f"{ns}.{key}")


def tk(ns, key):
    """Copy an audited fact; return its page token."""
    F.cp(ns, key)
    return F.tok(f"{ns}.{key}")


def new(key, value, source, places=2):
    """Register a value read from an old payload; return its page token."""
    F.new(key, value, rnd(value, places), source)
    return F.tok(key)


def same(key, ns, old):
    """A payload value that is also an audited fact: assert they are one number, shown the same way."""
    assert abs(F.v(key) - V(ns, old)) < 1e-9 and F.t(key) == F.t(f"{ns}.{old}"), (key, F.v(key), old, F.raw(ns, old))


# ---------------------------------------------------------------- names, colours
PHA, PHB, CL = "Φ" + sub("A,ℓ"), "Φ" + sub("B,ℓ"), "C" + sub("ℓ")
STAT = f"{CL}, cosine similarity after one rotation Q"
AEC = "var(--x-set-anim)"
# ResNet-20 networks compared with CIFAR-10 ResNet-20s (x1-data): payload `set` -> label, colour, dash
SETS = {"c10": ("second seed", COL["seed"], None), "in32": ("ImageNet 32 × 32", "var(--x-set-in32)", None),
        "c100": ("CIFAR-100", "var(--x-set-c100)", None), "svhn": ("SVHN", "var(--c-set-7)", None),
        "rand": ("shuffled labels", COL["null"], "5 3"), "init": ("untrained", COL["null"], "2 3"),
        "anim": ("CIFAR-10, 6 animal classes", "var(--mute)", None), "veh": ("CIFAR-10, 4 vehicle classes", "var(--mute)", None),
        "c100c": ("CIFAR-100, 20 superclasses", "var(--mute)", None)}
MAIN = ["c10", "in32", "c100", "svhn", "rand", "init"]
LADROW = {"c10": "C10 run pairs", "in32": "C10 × I32", "c100": "C10 × C100", "svhn": "C10 × SVHN", "rand": "C10 × Shuffle",
          "init": "C10 × Untrained", "anim": "C10 × Animals", "veh": "C10 × Vehicles", "c100c": "C10 × C100 coarse"}
X1FACT = {"c10": "c10_c10", "in32": "c10_in32", "c100": "c10_c100", "svhn": "c10_svhn", "rand": "c10_rand", "init": "c10_init"}
ST = {s["set"]: s for s in J1["story_trend"]["series"] + J1["story_trend"]["extra"]}
NPAIR = {k: len(ST[k]["pairs"]) for k in ST}
# autoencoder experiment (ae-objective): pair -> label in the old payload's `story_ref`
AEL = {"ae_clf": "classifier", "ae_init": "untrained", "ae_ae": "another autoencoder", "clf_init": "classifier vs untrained",
       "clf_clf": "two classifiers"}
AENAME = {"ae_clf": "autoencoder × classifier", "ae_init": "autoencoder × untrained", "ae_ae": "two autoencoders",
          "clf_init": "classifier × untrained", "clf_clf": "two classifiers"}
SR = {s["label"]: s for s in JA["story_ref"]["series"] + JA["story_ref"]["extra"]}
# pretrained ViT-B/16 checkpoints against DeiT (pre-pipelines)
VITS = ["dino", "clip", "augreg", "mae", "init"]
VNAME = {"augreg": "AugReg", "dino": "DINO", "clip": "CLIP", "mae": "MAE", "init": "untrained"}
VSUB = {"augreg": "labels, other recipe", "dino": "self-distillation", "clip": "image–text pairs", "mae": "masked autoencoder",
        "init": "random weights"}
# hues that no ResNet-20 row uses, so that a colour means one thing on the page; MAE is an autoencoder and untrained is untrained,
# so those two keep the page's colours for those meanings
VCOL = {"augreg": "var(--c-set-5)", "dino": "var(--c-set-3)", "clip": "var(--c-set-4)", "mae": AEC, "init": COL["null"]}
VCTRL = ("augreg", "dino", "clip")  # checkpoints whose within-class control was saved
PM = {p["short"]: p for p in JP["maps"]["panels"]}
SS = {s["short"]: s for s in JP["story_sets"]["series"]}


def data_facts():
    """Per-layer values and the two permutation controls, read from the old payloads."""
    for k, s in ST.items():
        for i, y in enumerate(s["y"]):
            new(f"c.{k}.l{i + 1}", y, f"x1-data.json:story_trend, series “{s['label']}”, y[{i}]: mean over {NPAIR[k]} network pairs")
        F.new(f"n.{k}", NPAIR[k], str(NPAIR[k]), f"x1-data.json:story_trend, series “{s['label']}”: number of network pairs")
    for k, old in X1FACT.items():
        same(f"c.{k}.l1", "x1", f"pair.{old}.stem")
        same(f"c.{k}.l10", "x1", f"pair.{old}.b9")
    for p in J1["ladder"]["panels"]:
        lay = {"stem": 1, "b9": 10}[p["title"]]
        ser = {s["name"]: s["values"] for s in p["series"]}
        for k, row in LADROW.items():
            i = p["rows"].index(row)
            assert abs(ser["Observed"][i] - F.v(f"c.{k}.l{lay}")) < 1e-9, (k, lay)
            src = f"x1-data.json:ladder, panel “{p['title']}”, row “{row}”, series “%s”: mean over {NPAIR[k]} network pairs, one permutation draw, Q refitted"
            new(f"w.{k}.l{lay}", ser["Within-class shuffle"][i], src % "Within-class shuffle")
            new(f"p.{k}.l{lay}", ser["Unrestricted permutation"][i], src % "Unrestricted permutation")
    for k, lab in AEL.items():
        s = SR[lab]
        for i, y in enumerate(s["y"]):
            new(f"a.{k}.l{i + 1}", y, f"ae-objective.json:story_ref, series “{lab}”, y[{i}]: mean over {s['pairs'] if isinstance(s['pairs'], int) else len(s['pairs'])} network pairs")
        n = s["pairs"] if isinstance(s["pairs"], int) else len(s["pairs"])
        F.new(f"n.{k}", n, str(n), f"ae-objective.json:story_ref, series “{lab}”: number of network pairs")
        same(f"a.{k}.l10", "ae", f"pair.{k}.l10")
    for k in VITS:
        for i, y in enumerate(PM[VNAME[k]]["agree"]):
            new(f"v.{k}.l{i + 1}", y, f"pre-pipelines.json:maps.panels[{VNAME[k]}].agree[{i}]: DeiT × {VNAME[k]}, CIFAR-10 probe upsampled, one pair, one split")
        same(f"v.{k}.l13", "pre", f"c10up.{k}.l13")
        assert abs(SS[VNAME[k]]["y"][0] - V("pre", f"c10up.{k}.l13")) < 1e-9 and abs(SS[VNAME[k]]["y"][1] - V("pre", f"inval.{k}.l13")) < 1e-9
    lo, hi = min(F.v(f"c.{k}.l10") for k in ("c100", "in32")), max(F.v(f"c.{k}.l10") for k in ("c100", "in32"))
    assert (lo, hi) == (F.v("c.c100.l10"), F.v("c.in32.l10"))
    F.new("pairs.min", min(NPAIR[k] for k in MAIN), str(min(NPAIR[k] for k in MAIN)), "smallest number of network pairs among the plotted training sets (x1-data.json:story_trend)")
    F.new("pairs.max", max(NPAIR[k] for k in MAIN), str(max(NPAIR[k] for k in MAIN)), "largest number of network pairs among the plotted training sets (x1-data.json:story_trend)")
    F.new("vit.layers", len(PM["DINO"]["agree"]), str(len(PM["DINO"]["agree"])), "pre-pipelines.json:maps.layers, length (12 blocks and the final norm)")


def cv(k, lay=10):
    return F.v(f"c.{k}.l{lay}")


def two(v):
    return rnd(v, 2)


# ---------------------------------------------------------------- small drawing helpers
def box(x, y, w, h, colour="var(--line)", fill="var(--surface)", sw=1.2):
    return f'<rect x="{f1(x)}" y="{f1(y)}" width="{f1(w)}" height="{f1(h)}" rx="6" style="fill:{fill};stroke:{colour};stroke-width:{sw}"/>'


def swatch(x, y, colour, dash=None, w=18):
    d = f";stroke-dasharray:{dash}" if dash else ""
    return L(x, y, x + w, y, f"stroke:{colour};stroke-width:2.4;stroke-linecap:round{d}")


INK = "fill:var(--ink-2)"
FG = "fill:var(--fg)"


# ---------------------------------------------------------------- summary

def fig_sum_sch():
    W, b = 410, []
    n = tx("x1", "sample.probe")
    b.append(box(4, 84, 96, 46))
    for i in range(8):
        b.append(f'<rect x="{14 + (i % 4) * 20}" y="{93 + (i // 4) * 16}" width="14" height="11" rx="2" style="fill:var(--c-class-{i});opacity:.85"/>')
    b.append(T(52, 147, f"{n} images", "xch-end", "middle", FG + ";font-weight:650"))
    b.append(T(52, 162, "CIFAR-10 test set", "xch-end", "middle"))
    b.append(arrow(102, 96, 138, 54))
    b.append(arrow(102, 118, 138, 166))
    b.append(box(140, 22, 178, 58, COL["default"], sw=1.8))
    b.append(T(150, 42, "A · reference network", "xch-label"))
    b.append(T(150, 59, "ResNet-20 classifier", "xch-end", "start", INK))
    b.append(T(150, 73, "trained on CIFAR-10", "xch-end", "start", INK))
    b.append(box(140, 130, 178, 84, "var(--fg)", sw=1.8))
    b.append(T(150, 150, "B · trained differently", "xch-label"))
    for j, t in enumerate(["other data · another loss ·", "shuffled labels · not at all", "(same architecture)"]):
        b.append(T(150, 167 + j * 14, t, "xch-end", "start", INK))
    b.append(arrow(320, 51, 346, 51))
    b.append(arrow(320, 172, 346, 172))
    b.append(rep.formula(352, 56, PHA, size=17))
    b.append(rep.formula(352, 177, PHB, size=17))
    b.append(L(370, 66, 370, 104, "stroke:var(--ink-2);stroke-width:1.4"))
    b.append(L(370, 158, 370, 122, "stroke:var(--ink-2);stroke-width:1.4"))
    b.append(T(370, 117, "compare", "xch-end", "middle", FG + ";font-weight:650"))
    b.append(rep.formula(W / 2, 248, f"{CL} = cos({PHA} , {PHB} Q)", "middle", 16))
    s = rep.svg(W, 258, f"Schematic. The same {n} CIFAR-10 test images go into network A, the reference ResNet-20 classifier trained on CIFAR-10, "
                "and into network B, the same architecture trained differently: on other data, with another loss, with shuffled labels, "
                "or not at all. Each gives an embedding at every layer. C is the cosine similarity of the two embeddings after one "
                "rotation Q, on held-out images.", 520, b)
    return s + rep.note("Φ: the embedding of the probe images at layer ℓ · Q: one rotation for all layers",
                        "C is scored on held-out images; 1 = the same embedding up to Q")



def sum_rows():
    rows = [("c10", "second seed"), ("in32", "ImageNet 32 × 32"), ("c100", "CIFAR-100"), ("svhn", "SVHN"), ("ae", "autoencoder"),
            ("rand", "shuffled labels"), ("init", "untrained"), ("null", "permutation null")]
    val = {k: cv(k) for k in MAIN}
    val["ae"] = F.v("a.ae_clf.l10")
    val["null"] = V("x1", "null.perm.b9")
    assert two(val["null"]) == F.t("x1.null.perm.b9")
    wit = {k: F.v(f"w.{k}.l10") for k in MAIN}  # one refitted within-class permutation; not saved for autoencoder × classifier
    col = {k: SETS[k][1] for k in MAIN}
    col.update(ae=AEC, null=COL["null"])
    subs = {"c10": f"reference · {F.t('n.c10')} pairs", "in32": f"data · {F.t('n.in32')} pairs", "c100": f"data · {F.t('n.c100')} pairs",
            "svhn": f"data · {F.t('n.svhn')} pairs", "ae": f"loss · {F.t('n.ae_clf')} pairs · control not saved",
            "rand": f"labels · {F.t('n.rand')} pairs", "init": f"no training · {F.t('n.init')} pairs", "null": "B’s images permuted freely"}
    return rows, val, col, subs, wit



def fig_summary():
    rows, val, col, subs, wit = sum_rows()
    cols = [{"title": "C at layer 10, the last residual block", "sub": "cosine similarity with A after one rotation Q",
             "lo": 0, "hi": 1.13, "ticks": [0, .25, .5, .75, 1], "get": lambda k: val[k], "fmt": two,
             "null": lambda k: wit.get(k), "null_label": "after within-class permutation", "null_values": True}]
    label = ("Dot plot, ranked: cosine similarity C at layer 10 between CIFAR-10 ResNet-20s and a network trained differently, with "
             "the value after one refitted within-class permutation of the images where it was saved. "
             + "; ".join(f"{lab} {two(val[k])}" + (f" ({two(wit[k])} after the permutation)" if k in wit else "") for k, lab in rows)
             + ". Each value is a mean over pairs of networks. The control was not saved for the autoencoder.")
    return rep.rowplot(rows, cols, label=label, W=510, lw=206, rh=38, row_sub=subs, row_colour=lambda k: col[k], breaks=(1, 4, 5, 7))



def fig_card():
    rows, val, col, _, wit = sum_rows()
    rows = [r for r in rows if r[0] not in ("rand", "null")]
    cols = [{"title": "last-layer C with reference", "lo": 0, "hi": 1.2, "ticks": [0, .5, 1], "get": lambda k: val[k], "fmt": two,
             "null": lambda k: wit.get(k), "null_label": "permuted within class"}]
    label = ("Cosine similarity C at layer 10 with CIFAR-10 ResNet-20s: "
             + "; ".join(f"{lab} {two(val[k])}" + (f" ({two(wit[k])} after a within-class permutation)" if k in wit else "") for k, lab in rows) + ".")
    return rep.rowplot(rows, cols, label=label, W=320, lw=124, rh=21, row_colour=lambda k: col[k], maxw=420)


# ---------------------------------------------------------------- read first
def fig_read_sch():
    """Seven points, their rotated copy, and the two overlaid after Q: what the statistic removes and what it keeps."""
    W, b = 400, []
    pts = [(-1, -1.2), (-1, -.4), (-1, .4), (-1, 1.2), (-.2, 1.2), (.6, 1.2), (-.2, .1)]
    jit = [(.10, -.06), (-.08, .09), (.05, .12), (-.11, -.04), (.09, .07), (-.04, -.12), (.12, .02)]
    th = math.radians(118)
    rot = lambda p, t: (p[0] * math.cos(t) - p[1] * math.sin(t), p[0] * math.sin(t) + p[1] * math.cos(t))
    noisy = [(p[0] + 1.6 * j[0], p[1] + 1.6 * j[1]) for p, j in zip(pts, jit)]
    cx, cy, sc = [62, 200, 338], 78, 27
    P = lambda i, p: (cx[i] + sc * p[0] + 4, cy - sc * p[1])
    for i, t in enumerate([PHA, PHB, f"{PHA} and {PHB} Q"]):
        b.append(box(cx[i] - 58, 14, 116, 122))
        b.append(T(cx[i], 30, t, "xch-label", "middle", "font-style:italic"))
    for k, p in enumerate(pts):
        x, y = P(0, p)
        b.append(rep._dot(x, y + 6, COL["default"], 4))
        x, y = P(1, rot(noisy[k], th))
        b.append(rep._dot(x - 6, y + 6, "var(--fg)", 4, hollow=True))
        xa, ya = P(2, p)
        xb, yb = P(2, noisy[k])
        b.append(L(xa, ya + 6, xb, yb + 6, "stroke:var(--mute);stroke-width:1.2"))
        b.append(rep._dot(xa, ya + 6, COL["default"], 4))
        b.append(rep._dot(xb, yb + 6, "var(--fg)", 4, hollow=True))
    b.append(arrow(262, 78, 276, 78))
    b.append(T(269, 70, "Q", "xch-label", "middle", "font-style:italic"))
    b.append(rep.formula(W / 2, 166, f"{CL} = ⟨{PHA} , {PHB} Q⟩ / ( ‖{PHA}‖ ‖{PHB} Q‖ )", "middle", 15))
    s = rep.svg(W, 186, "Schematic. Seven points in embedding A; the same seven points in embedding B, rotated and slightly moved; "
                "after the rotation Q the two sets nearly coincide. C is the Frobenius inner product of embedding A and the rotated "
                "embedding B at layer l, divided by the product of their norms.", 520, b)
    return s + rep.note(f"one dot = one image; the same image has the same position in the list for A and B",
                        f"Q: one orthogonal K × K matrix for all layers, fitted on {tx('x1', 'sample.half')} probe images; "
                        f"C_ℓ is computed on the other {tx('x1', 'sample.half')} · K = {tx('x1', 'sample.modes')}")



def fig_scale():
    W, x0, x1, y = 440, 14, 426, 78
    X = lambda v: x0 + v * (x1 - x0)
    b = [T(0, 12, f"{CL} at layer 10, against CIFAR-10 ResNet-20s", "xch-label"),
         f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" style="stroke:var(--mute);stroke-width:1.6"/>']
    for v, s_, anc in ((0, "0", "middle"), (.25, "", "middle"), (.5, "0.5", "middle"), (.75, "", "middle"), (1, "1 · equal up to Q", "end")):
        b.append(f'<line x1="{f1(X(v))}" y1="{y}" x2="{f1(X(v))}" y2="{y + 5}" style="stroke:var(--mute);stroke-width:1.2"/>')
        b.append(T(X(v) + (4 if anc == "end" else 3), y + 19, s_, "xch-tick", anc))
    nul = V("x1", "null.perm.b9")
    b.append(f'<line x1="{f1(X(nul))}" y1="{y - 11}" x2="{f1(X(nul))}" y2="{y + 6}" style="stroke:var(--fg);stroke-width:1.6;stroke-dasharray:3 2"/>')
    for k, lab, anc, col in [("init", "untrained network", "start", "var(--ink-2)"), ("c10", "second seed", "end", "var(--fg)")]:
        v = cv(k)
        b.append(f'<line x1="{f1(X(v))}" y1="{y - 6}" x2="{f1(X(v))}" y2="{y - 26}" style="stroke:{col};stroke-width:1.2"/>')
        b.append(rep._dot(X(v), y, col, 4.2))
        b.append(T(X(v) + (-5 if anc == "start" else 5), y - 32, f"{lab}: {F.t(f'c.{k}.l10')}", "xch-end", anc, f"fill:{col};font-weight:650"))
    b.append(T(x0 - 6, y + 40, f"dashed tick: permutation null, {tx('x1', 'null.perm.b9')}", "xch-end", "start", FG + ";font-weight:650"))
    b.append(T(x0 - 6, y + 55, "(B’s images permuted, Q refitted; one draw per pair)", "xch-end", "start", INK))
    b.append(T(x0 - 6, y + 72, f"dots: means over {F.t('n.init')} and {F.t('n.c10')} network pairs", "xch-end", "start", INK))
    return rep.svg(W, y + 80, f"Number line from 0 to 1 for the cosine similarity C at layer 10 against CIFAR-10 ResNet-20s. Permutation null "
                   f"{F.t('x1.null.perm.b9')}; an untrained network {F.t('c.init.l10')}; a second seed {F.t('c.c10.l10')}.", 620, b)


# ---------------------------------------------------------------- 1 · training data
def fig_data_sch():
    W, b = 400, []
    b.append(box(4, 6, W - 8, 40, COL["default"], sw=1.8))
    b.append(T(14, 23, "A · reference", "xch-label"))
    b.append(T(14, 38, "ResNet-20 trained on CIFAR-10 (10 classes)", "xch-end", "start", INK))
    b.append(T(4, 66, "B · the same architecture, trained on", "xch-label"))
    b.append(T(W - 6, 66, "top-1, own test set", "xch-end", "end"))
    rows = [("c10", "CIFAR-10, another seed", tx("x1", "acc1.c10_s1")), ("in32", "ImageNet at 32 × 32 px, 1,000 classes", tx("x1", "acc1.in32_s0")),
            ("c100", "CIFAR-100, 100 classes", tx("x1", "acc1.c100_s0")), ("svhn", "SVHN, 10 digit classes", tx("x1", "acc1.svhn_s0")),
            ("rand", "CIFAR-10 with shuffled labels", tx("x1", "acc1.rand_s0")), ("init", "nothing (random initialisation)", "–")]
    for i, (k, lab, acc) in enumerate(rows):
        y = 88 + i * 23
        b.append(swatch(8, y - 4, SETS[k][1], SETS[k][2]))
        b.append(T(34, y, lab, "xch-end", "start", FG))
        b.append(T(W - 6, y, acc, "xch-end", "end", INK + ";font-variant-numeric:tabular-nums"))
    s = rep.svg(W, 88 + 5 * 23 + 10, "Schematic: network A is the reference ResNet-20 trained on CIFAR-10. Network B has the same architecture "
                "and is trained on CIFAR-10 with another seed, ImageNet at 32 by 32 pixels, CIFAR-100, SVHN, CIFAR-10 with shuffled labels, "
                "or is left untrained. Top-1 accuracy on each network's own test set is listed.", 520, b)
    return s + rep.note(f"probe: the same {tx('x1', 'sample.probe')} CIFAR-10 test images for every network; "
                        f"layers 1–10 = stem and residual blocks 1–9")


def fig_data():
    series = []
    for k in MAIN:
        lab, colr, dash = SETS[k]
        series.append({"pts": [(i, cv(k, i)) for i in range(1, 11)], "colour": colr, "dash": dash, "width": 2.4 if k == "c10" else 2,
                       "label": f"{lab} {F.t(f'c.{k}.l10')}", "title": f"{lab}, mean over {NPAIR[k]} pairs"})
    yax = {"lo": -.12, "hi": 1, "ticks": [0, .25, .5, .75, 1], "label": STAT,
           "sub": f"held-out images · each line a mean over {F.t('pairs.min')}–{F.t('pairs.max')} pairs of networks"}
    label = ("Line chart: cosine similarity C with CIFAR-10 ResNet-20s at layers 1 to 10, one line per training set of network B. "
             + "; ".join(f"{SETS[k][0]}: {F.t(f'c.{k}.l1')} at layer 1, {F.t(f'c.{k}.l7')} at layer 7, {F.t(f'c.{k}.l10')} at layer 10" for k in MAIN)
             + f". Permutation null {F.t('x1.null.perm.b9')}.")
    return rep.lineplot(series, rep.ax_layer(n=10, tail=()), yax, label=label, W=490, Ht=318, right=150,
                        hrefs=[(V("x1", "null.perm.b9"), f"permutation null {F.t('x1.null.perm.b9')}", {"dy": 14})])


# ---------------------------------------------------------------- 2 · within-class permutation
def fig_class_sch():
    W, b = 400, []
    cls = [0, 0, 1, 1, 2, 2]
    ys = [48 + i * 22 for i in range(6)]
    for g, (xa, title, perm) in enumerate([(26, "observed: image i ↔ image i", [0, 1, 2, 3, 4, 5]),
                                           (226, "within-class permutation of B", [1, 0, 3, 2, 5, 4])]):
        xb = xa + 110
        b.append(T(xa - 18, 14, title, "xch-label"))
        b.append(T(xa, 34, "A", "xch-end", "middle", FG + ";font-style:italic"))
        b.append(T(xb, 34, "B", "xch-end", "middle", FG + ";font-style:italic"))
        for i in range(6):
            b.append(L(xa + 7, ys[i], xb - 7, ys[perm[i]], "stroke:var(--mute);stroke-width:1.3"))
        for i in range(6):
            b.append(f'<circle cx="{xa}" cy="{ys[i]}" r="6" style="fill:var(--c-class-{cls[i] * 3 + 1})"/>')
            b.append(f'<circle cx="{xb}" cy="{ys[i]}" r="6" style="fill:var(--c-class-{cls[i] * 3 + 1})"/>')
    b.append(arrow(168, 103, 200, 103))
    b.append(T(W / 2, 196, "then refit Q and recompute " + CL, "xch-end", "middle", FG + ";font-weight:650"))
    s = rep.svg(W, 204, "Schematic. Left: each image in embedding A is paired with the same image in embedding B. Right: B's images are "
                "permuted within each class, so every image is paired with another image of its class. Q is refitted and C recomputed.", 520, b)
    return s + rep.note("colour = class of the image (CIFAR-10 label)",
                        "if C stays: matching an image to another image of its class scores the same",
                        "if C falls to the permutation null: the score needs each image matched to itself")


CLASS_ROWS = [("ae_ae", "two autoencoders", "layer 10", "ae"), ("clf_clf", "two classifiers", "layer 10", "ae"),
              ("c10", "two classifiers", "layer 10", "x1"), ("c10.l1", "two classifiers", "layer 1", "x1")]


def class_vals():
    obs = {"ae_ae": V("ae", "pair.ae_ae.l10"), "clf_clf": V("ae", "pair.clf_clf.l10"), "c10": cv("c10"), "c10.l1": cv("c10", 1)}
    wit = {"ae_ae": V("ae", "within.ae_ae.l10"), "clf_clf": V("ae", "within.clf_clf.l10"), "c10": F.v("w.c10.l10"), "c10.l1": F.v("w.c10.l1")}
    for k in MAIN[1:]:
        obs[k], wit[k] = cv(k), F.v(f"w.{k}.l10")
    return obs, wit


def fig_class():
    obs, wit = class_vals()
    rows = [(k, lab) for k, lab, _, _ in CLASS_ROWS] + [(k, SETS[k][0]) for k in MAIN[1:]]
    subs = {"ae_ae": f"layer 10 · {F.t('n.ae_ae')} pair", "clf_clf": f"layer 10 · {F.t('n.clf_clf')} pair",
            "c10": f"layer 10 · {F.t('n.c10')} other pairs", "c10.l1": f"layer 1 · those {F.t('n.c10')} pairs"}
    subs.update({k: f"× classifier · layer 10 · {F.t(f'n.{k}')} pairs" for k in MAIN[1:]})
    col = {"ae_ae": AEC, "clf_clf": COL["seed"], "c10": COL["seed"], "c10.l1": COL["seed"]}
    col.update({k: SETS[k][1] for k in MAIN[1:]})
    cols = [{"title": ["C at the stated layer, before and after", "one within-class permutation of B’s images"], "lo": -.1, "hi": 1.14, "ticks": [0, .25, .5, .75, 1], "fmt": two,
             "series": [{"label": "observed", "get": lambda k: obs[k]},
                        {"label": "permuted within class, Q refitted", "colour": COL["null"], "get": lambda k: wit[k]}]}]
    label = ("Dot plot: cosine similarity C, observed and after one refitted within-class permutation. "
             + "; ".join(f"{lab}{', ' + subs[k].rsplit(' · ', 1)[0].replace(' · ', ', ') if k in subs and not subs[k].startswith('×') else ''}: {two(obs[k])} and {two(wit[k])}" for k, lab in rows) + ".")
    return rep.rowplot(rows, cols, label=label, W=490, lw=178, rh=31, row_sub=subs, row_colour=lambda k: col[k], breaks=(4,))


# ---------------------------------------------------------------- 3 · the interactive
def maps_spec():
    """The old page's interactive, with its saved rotations and per-layer values, under standard names."""
    m = J1["maps"]
    title = {"x1-c10-s0-trunk": ("CIFAR-10 · reference A", "CIFAR-10"), "x1-c10-s1-trunk": ("second seed", "second seed"),
             "x1-c100-s0-trunk": ("CIFAR-100", "CIFAR-100"), "x1-in32-s0-trunk": ("ImageNet 32 × 32", "ImageNet 32 × 32"),
             "x1-svhn-s0-trunk": ("SVHN", "SVHN"), "x1-init-s0-trunk": ("untrained", "untrained")}
    panels = [{"op": p["op"], "title": title[p["op"]][0], "short": title[p["op"]][1], "set": p["set"], "R": p["R"], "agree": p["agree"],
               **({"sub": "one pair of networks"} if p["agree"] else {})} for p in m["panels"]]
    return {"type": "xmaps", "root": m["root"], "k": m["k"], "start": m["start"], "picks": m["picks"], "phoneDefault": m["phoneDefault"],
            "panels": panels, "chipScores": True,
            "layerNotes": ["stem"] + [f"residual block {i}" for i in range(1, 10)],
            "agreeLabel": "C at this layer", "refLabel": "reference: the others are rotated onto this embedding",
            "how": "<b>One dot = one probe image</b> · colour = class · position = two of the K = 16 coordinates of Φ<sub>ℓ</sub>",
            "view": "One rotation Q per network, the same at all ten layers. Every panel is drawn in the reference’s two leading directions at the layer shown, at one scale.",
            "chooseHint": "Compare the reference with:", "pickHint": "Or pick an image:",
            "stripLabel": f"{m['k']} nearest images in this network’s Φ at this layer (all 16 coordinates)",
            "outline": f"Outlined: also among the reference’s {m['k']} nearest."}


def maps_panel():
    cap = (f"The embeddings Φ<sub>ℓ</sub> of the same {tk('x1', 'sample.probe')} CIFAR-10 test images in six ResNet-20s, each rotated onto the "
           f"reference by its Q. C<sub>ℓ</sub> is computed on all {tk('x1', 'sample.modes')} coordinates and is for this one pair of networks "
           f"(seed 0 of each), so it differs a little from the means over pairs in the plots: "
           f"untrained {tk('x1', 'ref.init_s0.b9')} here, {F.tok('c.init.l10')} as the mean over {F.tok('n.init')} pairs.")
    return (f'<div class="rp-panel" id="{PRE}-maps">\n<span class="rp-tag">Compare · look at the embeddings</span>\n'
            "<h3>The same images in each network’s embedding, layer by layer</h3>\n"
            f'<figure class="x-maps x-wide" style="--x-set-svhn:var(--c-set-7)" data-maps="assets/x/{ENTRY}.json#maps">\n<figcaption>{cap}</figcaption>\n</figure>\n</div>')


# ---------------------------------------------------------------- 4 · objective
def fig_obj_sch():
    W, b = 400, []
    nodes = {"clf": (86, 40, "classifier", "cross-entropy, 10 classes"), "ae": (314, 40, "autoencoder (AE)", "reconstructs its input"),
             "init": (200, 168, "untrained", "random initialisation")}
    edges = [("ae_clf", "clf", "ae", AEC, None, 2.6), ("ae_init", "ae", "init", COL["null"], "5 3", 2), ("clf_init", "clf", "init", COL["null"], "2 3", 1.8)]
    for k, a, c, colr, dash, w in edges:
        (xa, ya, _, _), (xc, yc, _, _) = nodes[a], nodes[c]
        d = f";stroke-dasharray:{dash}" if dash else ""
        ya2, yc2 = (ya, yc) if ya == yc else (ya + 26, yc - 22)
        xa2, xc2 = (xa + 78, xc - 78) if ya == yc else (xa, xc)
        b.append(L(xa2, ya2, xc2, yc2, f"stroke:{colr};stroke-width:{w}{d}"))
        mx, my = (xa2 + xc2) / 2, (ya2 + yc2) / 2
        dx = 0 if ya == yc else (16 if xa > xc else -16)
        b.append(T(mx + dx, my + (-7 if ya == yc else 4), F.t(f"a.{k}.l10"), "xch-label", "middle" if ya == yc else ("start" if dx > 0 else "end"),
                   f"fill:{colr if colr != COL['null'] else 'var(--fg)'}"))
    for k, (x, y, name, what) in nodes.items():
        b.append(box(x - 80, y - 22, 160, 44, AEC if k == "ae" else "var(--fg)" if k == "clf" else "var(--mute)", sw=1.6))
        b.append(T(x, y - 4, name, "xch-label", "middle"))
        b.append(T(x, y + 12, what, "xch-end", "middle", INK))
    s = rep.svg(W, 196, "Schematic: three kinds of ResNet-20 trunk trained on CIFAR-10 images: a classifier, an autoencoder with a 10-number code, "
                f"and an untrained network. Cosine similarity C at layer 10: autoencoder and classifier {F.t('a.ae_clf.l10')}, autoencoder and untrained "
                f"{F.t('a.ae_init.l10')}, classifier and untrained {F.t('a.clf_init.l10')}.", 520, b)
    return s + rep.note(f"numbers on the edges: C at layer 10, means over {F.t('n.ae_clf')} pairs of this panel’s networks "
                        f"(classifier × untrained is {F.t('a.clf_init.l10')} for these {F.t('n.clf_init')} pairs and {F.t('c.init.l10')} for the "
                        f"{F.t('n.init')} pairs of the data panel)",
                        "the three share the ResNet-20 trunk (layers 1–10); the autoencoder adds a 10-number code and a decoder, and is trained on the same images with squared error, without labels")


def fig_obj():
    spec = [("clf_clf", "two classifiers", COL["seed"], None, 1.4), ("ae_ae", "two autoencoders", AEC, None, 1.4),
            ("ae_init", "AE × untrained", COL["null"], "5 3", 2), ("ae_clf", "AE × classifier", AEC, None, 2.8),
            ("clf_init", "classifier × untrained", COL["null"], "2 3", 2)]
    series = [{"pts": [(i, F.v(f"a.{k}.l{i}")) for i in range(1, 11)], "colour": c, "dash": d, "width": w,
               "label": f"{lab} {F.t(f'a.{k}.l10')}", "title": f"{AENAME[k]}, mean over {F.v(f'n.{k}')} pair(s)"} for k, lab, c, d, w in spec]
    yax = {"lo": 0, "hi": 1, "ticks": [0, .25, .5, .75, 1], "label": STAT,
           "sub": f"held-out images · thick: mean over {F.t('n.ae_clf')} pairs of networks · thin: {F.t('n.ae_ae')} pair"}
    label = ("Line chart: cosine similarity C at layers 1 to 10 for pairs among classifiers, autoencoders and untrained networks. "
             + "; ".join(f"{AENAME[k]}: {F.t(f'a.{k}.l1')} at layer 1, {F.t(f'a.{k}.l10')} at layer 10" for k, *_ in spec) + ".")
    return rep.lineplot(series, rep.ax_layer(n=10, tail=()), yax, label=label, W=510, Ht=324, right=192, gap=17)


# ---------------------------------------------------------------- 5 · pretrained checkpoints

def fig_vit():
    series = [{"pts": [(i, F.v(f"v.{k}.l{i}")) for i in range(1, 14)], "colour": VCOL[k], "dash": "2 3" if k == "init" else None,
               "width": 2, "label": f"{VNAME[k]} {F.t(f'v.{k}.l13')}", "title": f"DeiT × {VNAME[k]}, one pair"} for k in VITS]
    yax = {"lo": 0, "hi": 1, "ticks": [0, .25, .5, .75, 1], "label": f"{CL} with DeiT (reference: trained with labels)",
           "sub": "CIFAR-10 test images, upsampled · one pair per line · no second-seed reference"}
    xax = rep.ax_lin(1, 13, [1, 3, 5, 7, 9, 11, 13], "layer ℓ: ViT blocks 1–12, then 13 = after the final norm")
    label = ("Line chart: cosine similarity C with DeiT at 13 layers of ViT-B/16, on upsampled CIFAR-10 test images. "
             + "; ".join(f"{VNAME[k]}: {F.t(f'v.{k}.l1')} at layer 1, {F.t(f'v.{k}.l13')} at layer 13" for k in VITS) + ".")
    return rep.lineplot(series, xax, yax, label=label, W=440, Ht=300, right=102)



def fig_vit_sets():
    c10 = {k: V("pre", f"c10up.{k}.l13") for k in VITS}
    inv = {k: V("pre", f"inval.{k}.l13") for k in VITS}
    w10 = {k: V("pre", f"c10up.within.{k}.l13") for k in VCTRL}
    win = {k: V("pre", f"inval.within.{k}.l13") for k in VCTRL}
    subs = {k: VSUB[k] + ("" if k in VCTRL else " · control not saved") for k in VITS}
    cols = [{"title": ["probe images:", "CIFAR-10, upsampled"], "lo": 0, "hi": 1.22, "ticks": [0, .5, 1], "get": lambda k: c10[k],
             "null": lambda k: w10.get(k), "null_label": "within-class", "fmt": two},
            {"title": ["", "ImageNet validation"], "lo": 0, "hi": 1.22, "ticks": [0, .5, 1], "get": lambda k: inv[k], "null": lambda k: win.get(k),
             "null_label": "tick = dot", "fmt": two}]
    label = ("Dot plot: cosine similarity C with DeiT at layer 13 on two probe sets. "
             + "; ".join(f"{VNAME[k]}: {two(c10[k])} on upsampled CIFAR-10 images, {two(inv[k])} on ImageNet validation images" for k in VITS)
             + ". After one refitted within-class permutation: "
             + "; ".join(f"{VNAME[k]} {two(w10[k])} and {two(win[k])}" for k in ("dino", "clip", "augreg"))
             + "; on ImageNet validation these coincide with the observed values. The control was not saved for MAE or the untrained network.")
    return rep.rowplot([(k, VNAME[k]) for k in VITS], cols, label=label, W=540, lw=222, rh=34, row_sub=subs, row_colour=lambda k: VCOL[k],
                       gapx=28)


# ---------------------------------------------------------------- page
def summary():
    return (f'<div class="rp-row" id="{PRE}-summary">\n'
            + rep.schematic(fig_sum_sch(), "What is compared")
            + "\n" + rep.plot(fig_summary(), "dot = C, a mean over pairs of networks (one A, one B) · dashed tick = C after one refitted "
                                      "within-class permutation of B’s images", "What came back")
            + "\n</div>\n"
            + f'<p class="x-scope">ResNet-20, {tk("x1", "sample.probe")} CIFAR-10 test images, K = {tk("x1", "sample.modes")}, default settings. '
              "Each plot states whether a value is one pair of networks or a mean over pairs.</p>")


def panels():
    out = []
    out.append(rep.panel(
        f"{PRE}-stat", None, "Every plot shows the cosine similarity of two embeddings after one rotation", tag="Read first",
        figures=[rep.schematic(fig_read_sch(), f"Cosine similarity C<sub>ℓ</sub> after one rotation Q"), rep.plot(fig_scale(), "", "Its scale")],
        small=True))
    out.append(rep.panel(
        f"{PRE}-data", None, "Other training data: lower from layer 1, falling further after layer 7", tag="Compare · training data",
        figures=[rep.schematic(fig_data_sch(), "What is varied"),
                 rep.plot(fig_data(), "one line = one training set of B · value at layer 10 beside each name")],
        verdict_=rep.verdict("mixed", f"Layer 10: ImageNet <b>{F.tok('c.in32.l10')}</b>, CIFAR-100 <b>{F.tok('c.c100.l10')}</b>, SVHN "
                                      f"<b>{F.tok('c.svhn.l10')}</b>; second seed {F.tok('c.c10.l10')}, untrained {F.tok('c.init.l10')}."),
        more=f"<p>At layer 1 the same comparisons give {F.tok('c.in32.l1')} (ImageNet), {F.tok('c.c100.l1')} (CIFAR-100) and {F.tok('c.svhn.l1')} "
             f"(SVHN) against {F.tok('c.c10.l1')} for a second seed; at layer 7, {F.tok('c.in32.l7')}, {F.tok('c.c100.l7')} and {F.tok('c.svhn.l7')}. "
             f"Lines are means over network pairs ({F.tok('n.c10')} pairs among three CIFAR-10 networks; {F.tok('n.in32')} pairs for each other "
             f"training set, {F.tok('n.rand')} for shuffled labels). The shuffled-label network was also trained without augmentation, so its line "
             f"is not a clean test of labels alone. Three further training sets (CIFAR-10 restricted to its animal or vehicle classes, CIFAR-100 "
             f"with 20 superclass labels) are in All numbers. Top-1 accuracy of the ImageNet 32 × 32 network is {tk('x1', 'acc1.in32_s0')}.</p>"))
    out.append(rep.panel(
        f"{PRE}-class", None, "Within-class permutation keeps most classifier similarity at layer 10, little autoencoder similarity",
        tag="Compare · within-class permutation control",
        figures=[rep.schematic(fig_class_sch(), "The control"),
                 rep.plot(fig_class(), "coloured dot = observed C · grey dot = C after one refitted within-class permutation · pair = pair of networks")],
        verdict_=rep.verdict("mixed", "Layer 10: most classifier similarity survives swapping each image for another of its class. "
                                      "Layer 1 and autoencoders: almost none."),
        more=f"<p>Each grey dot is one permutation draw per network pair with Q refitted (not a distribution: the settings report uses 39 draws "
             f"for its threshold). The classifier rows average {F.tok('n.c10')} pairs of CIFAR-10 ResNet-20s; for the single pair of the "
             f"interactive below the values are {tk('x1', 'zoo.raw.b9')} → {tk('x1', 'zoo.within.b9')} at layer 10 and "
             f"{tk('x1', 'zoo.raw.stem')} → {tk('x1', 'zoo.within.stem')} at layer 1. The one-pair classifier row "
             f"({tk('ae', 'pair.clf_clf.l10')} → {tk('ae', 'within.clf_clf.l10')}) uses the two classifiers trained with the same code as the "
             f"autoencoders, so it is the matched comparison for the autoencoder row ({tk('ae', 'pair.ae_ae.l10')} → "
             f"{tk('ae', 'within.ae_ae.l10')}); the three-pair rows use the CIFAR-10 ResNet-20s of the data panel. For the autoencoders the control was saved at layer 10 only. The unrestricted permutation null is "
             f"{tk('x1', 'null.perm.b9')}.</p>"))
    out.append(maps_panel())
    out.append(rep.panel(
        f"{PRE}-objective", None, "An autoencoder’s embedding is nearer an untrained network’s than a classifier’s",
        tag="Compare · training loss",
        figures=[rep.schematic(fig_obj_sch(), "What is varied"),
                 rep.plot(fig_obj(), "one line = one pair of network types · AE = autoencoder")],
        verdict_=rep.verdict("against", f"Layer 10: AE × classifier <b>{F.tok('a.ae_clf.l10')}</b>, AE × untrained <b>{F.tok('a.ae_init.l10')}</b>; "
                                        f"layer 1: {F.tok('a.ae_clf.l1')}, {F.tok('a.ae_init.l1')}. Two classifiers: {F.tok('a.clf_clf.l10')}."),
        more=f"<p>The gap is present at layer 1: autoencoder × classifier is {F.tok('a.ae_clf.l1')} there, the level of classifier × untrained "
             f"({F.tok('a.clf_init.l1')}), while two classifiers give {F.tok('a.clf_clf.l1')}. The autoencoders reconstruct test images at "
             f"{tk('ae', 'psnr.ae10_s0')} dB PSNR, against {tk('ae', 'psnr.pca10')} dB for rank-10 PCA and {tk('ae', 'psnr.mean_image')} dB for the "
             f"mean image. With a 64-number code the layer-10 values are {tk('ae', 'pair.ae64_clf.l10')} against classifiers and "
             f"{tk('ae', 'pair.ae64_init.l10')} against untrained networks. Classifiers here are two ResNet-20s trained with the same code as the "
             f"autoencoders (top-1 {tk('ae', 'acc.c10x_s0')} and {tk('ae', 'acc.c10x_s1')}), not the reference of the other panels.</p>"))
    out.append(rep.panel(
        f"{PRE}-pretrained", None, "Pretrained ViT-B checkpoints: the ranking against DeiT depends on the probe images",
        tag="Compare · pretrained checkpoints (data, loss and recipe differ together)",
        figures=[rep.plot(fig_vit(), "one line = one ViT-B/16 checkpoint compared with DeiT", "Per layer, one probe set"),
                 rep.plot(fig_vit_sets(), "dot = C at layer 13 with DeiT, one pair of checkpoints · dashed tick = C after one refitted within-class permutation; "
                                          "on ImageNet validation the ticks coincide with the dots",
                          "Last layer, two probe sets")],
        verdict_=rep.verdict("mixed", f"DINO <b>{tk('pre', 'c10up.dino.l13')}</b> (CIFAR-10), <b>{tk('pre', 'inval.dino.l13')}</b> (ImageNet); "
                                      f"MAE <b>{tk('pre', 'c10up.mae.l13')}</b>, <b>{tk('pre', 'inval.mae.l13')}</b>. On ImageNet, within-class "
                                      "permutation leaves C unchanged to two decimals."),
        more=f"<p>These are public ViT-B/16 checkpoints, each compared with DeiT, the reference (supervised, ImageNet labels): AugReg (supervised, another recipe), "
             f"DINO (self-distillation, no labels), CLIP (image–text pairs, other data), MAE (masked-patch reconstruction) and a randomly "
             f"initialised ViT-B/16. They differ in data, loss, augmentation and schedule at once, and there is one checkpoint of each, so "
             f"there is no second-seed reference. Per-layer curves were saved for the CIFAR-10 probe only. Over other fit/score splits the "
             f"layer-13 value ranges {tk('pre', 'splits.dino.l13')} for DINO and {tk('pre', 'splits.mae.l13')} for MAE on CIFAR-10 images, and "
             f"{tk('pre', 'inval.splits.clip.l13')} for CLIP and {tk('pre', 'inval.splits.mae.l13')} for MAE on ImageNet images.</p>"
             f"<p>On the ImageNet probe ({tk('pre', 'probe.inval.classes')} classes, {tk('pre', 'probe.inval.per_class')} images each) one "
             f"within-class permutation leaves the layer-13 value where it was (AugReg {tk('pre', 'inval.augreg.l13')} → "
             f"{tk('pre', 'inval.within.augreg.l13')}; DeiT with itself {tk('pre', 'inval.within.deit.l13')}); on CIFAR-10 images DINO goes "
             f"{tk('pre', 'c10up.dino.l13')} → {tk('pre', 'c10up.within.dino.l13')}. The control was not saved for MAE or the untrained network. "
             f"The activations are read at the class token, which MAE’s loss does not train directly; MAE × untrained is "
             f"{tk('pre', 'mae_init.l13')} at layer 13.</p>"))
    return out


def numbers():
    lay = [f"ℓ = {i}" for i in range(1, 11)]
    t1 = rep.table(["network B (A: CIFAR-10 ResNet-20)", "pairs"] + lay,
                   [[SETS[k][0], F.tok(f"n.{k}")] + [F.tok(f"c.{k}.l{i}") for i in range(1, 11)] for k in MAIN + ["anim", "veh", "c100c"]])
    t2 = rep.table(["network B", "C, ℓ = 1", "within-class", "permutation", "C, ℓ = 10", "within-class", "permutation"],
                   [[SETS[k][0]] + [F.tok(f"{p}.{k}.l{i}") for i in (1, 10) for p in ("c", "w", "p")] for k in MAIN + ["anim", "veh", "c100c"]])
    t3 = rep.table(["pair", "pairs"] + lay,
                   [[AENAME[k], F.tok(f"n.{k}")] + [F.tok(f"a.{k}.l{i}") for i in range(1, 11)] for k in ("ae_clf", "ae_init", "clf_init", "ae_ae", "clf_clf")])
    t4 = rep.table(["checkpoint, against DeiT"] + [f"ℓ = {i}" for i in range(1, 14)],
                   [[VNAME[k]] + [F.tok(f"v.{k}.l{i}") for i in range(1, 14)] for k in VITS])
    wk = lambda p, k: tk("pre", f"{p}.within.{k}.l13") if k in ("augreg", "dino", "clip") else "not saved"
    t5 = rep.table(["checkpoint, against DeiT", "C, CIFAR-10 upsampled", "within-class", "C, ImageNet validation", "within-class"],
                   [[VNAME[k], tk("pre", f"c10up.{k}.l13"), wk("c10up", k), tk("pre", f"inval.{k}.l13"), wk("inval", k)] for k in VITS])
    return "\n".join([
        f"<h4>ResNet-20, training data: C<sub>ℓ</sub> per layer, means over network pairs</h4>", t1,
        f"<h4>The same pairs at layers 1 and 10, with one refitted within-class permutation and one unrestricted permutation</h4>", t2,
        f"<h4>Classifier, autoencoder, untrained: C<sub>ℓ</sub> per layer</h4>", t3,
        f"<p>Layer 10 after one within-class permutation: two autoencoders {tk('ae', 'within.ae_ae.l10')}, two classifiers {tk('ae', 'within.clf_clf.l10')}. "
        f"Same initialisation seed for autoencoder and classifier: {tk('ae', 'joint_trunk_cos.ae10_clf_same.b9')}; different seeds: "
        f"{tk('ae', 'joint_trunk_cos.ae10_clf_diff.b9')}.</p>",
        f"<h4>ViT-B/16 checkpoints against DeiT: C<sub>ℓ</sub> per layer, CIFAR-10 probe upsampled, one pair, one split</h4>", t4,
        f"<h4>ViT-B/16 at layer 13, two probe sets</h4>", t5,
        f"<p>Between the other checkpoints at layer 13 (CIFAR-10 probe): AugReg × DINO {tk('pre', 'pair.augreg_dino.l13')}, AugReg × CLIP "
        f"{tk('pre', 'pair.augreg_clip.l13')}, DINO × CLIP {tk('pre', 'pair.dino_clip.l13')}. DINOv2 and DINOv3 against DeiT: "
        f"{tk('pre', 'c10up.dinov2.l13')} and {tk('pre', 'c10up.dinov3.l13')}. Unrestricted permutation null across these pairs: "
        f"{tk('pre', 'perm.range')}. ResNet-50 checkpoints against the torchvision supervised one, last layer: other supervised recipes "
        f"{tk('pre', 'r50.labels.l18')}, self-supervised {tk('pre', 'r50.nolabels.l18')}, untrained {tk('pre', 'r50.init.l18')}.</p>",
    ])


def definitions():
    return f"""<dl class="rp-dl">
<dt>Embedding Φ</dt><dd>For one network and N = {tk('x1', 'sample.probe')} probe images: at each layer a cosine 15-NN graph on the activations, Sinkhorn-normalised; the layers are coupled into one supra-Laplacian, and $\\Phi_\\ell \\in \\mathbb R^{{N\\times K}}$ holds the layer-ℓ block of its K = {tk('x1', 'sample.modes')} lowest non-constant eigenvectors. Default settings throughout (see the settings report).</dd>
<dt>Cosine similarity after one rotation</dt><dd>$C_\\ell = \\langle \\Phi_{{A,\\ell}}, \\Phi_{{B,\\ell}} Q\\rangle_F \\,/\\, (\\lVert\\Phi_{{A,\\ell}}\\rVert_F \\, \\lVert\\Phi_{{B,\\ell}} Q\\rVert_F)$ on {tk('x1', 'sample.half')} probe images, with $Q \\in O(K)$ the orthogonal Procrustes solution fitted on the other {tk('x1', 'sample.half')} images with all layers stacked. One Q serves every layer. The statistic is symmetric in A and B.</dd>
<dt>Relation to s in the settings report</dt><dd>s is the same formula applied once to all layers stacked into one matrix, $s = \\sum_\\ell w_\\ell C_\\ell$ with $w_\\ell = \\lVert\\Phi_{{A,\\ell}}\\rVert \\, \\lVert\\Phi_{{B,\\ell}}\\rVert \\,/\\, (\\lVert\\Phi_A\\rVert \\, \\lVert\\Phi_B\\rVert)$: a norm-weighted combination of the $C_\\ell$, not their plain mean. There it covers 12 layers (with pooled features and logits); here the {tk('x1', 'layers')} trunk layers.</dd>
<dt>Permutation controls</dt><dd>B’s images are permuted, freely (permutation null) or within each class (within-class permutation), Q is refitted and $C_\\ell$ recomputed. Each is one draw per network pair, so it is a single value and not a null distribution. Classes are the probe images’ own labels.</dd>
<dt>Layers</dt><dd>ResNet-20: ℓ = 1 is the stem and ℓ = 2–10 are residual blocks 1–9. ViT-B/16: ℓ = 1–12 are the class token after each block and ℓ = {F.tok('vit.layers')} is the class token after the final normalisation.</dd>
<dt>Networks and pairs</dt><dd>Training data: {tk('x1', 'sample.networks')} ResNet-20s in nine conditions; “second seed” is the mean over the three pairs among three CIFAR-10 networks, every other row the mean over the pairs of one CIFAR-10 network with one network of the condition. Autoencoder: two autoencoders (10-number code), two classifiers and two untrained networks, all trained or initialised with the same code. Pretrained: one public checkpoint each, compared with DeiT.</dd>
<dt>Probes</dt><dd>ResNet-20: {tk('x1', 'sample.probe')} CIFAR-10 test images. ViT-B/16: the same number of CIFAR-10 test images upsampled to the model’s input size, and {tk('pre', 'inval.n')} ImageNet validation images from {tk('pre', 'probe.inval.classes')} classes.</dd>
</dl>"""


def links():
    code = " · ".join(f'<a href="{GH}{p}">{p.split("/")[-1]}</a>' for p in
                      ["xp/stage_compare.py", "site/xsite/gen_x1.py", "site/xsite/gen_ae.py", "site/xsite/gen_pre.py",
                       "site/xsite/gen_rep_training-choices.py"])
    return (f'Code: {code}. Specifications: <a href="{GH}xp/SPEC.md">xp</a> · <a href="{GH}pre/SPEC.md">pre</a>. Archived long pages: '
            '<a href="#experiments/x-x1-data">training data</a> · <a href="#experiments/x-ae-objective">autoencoder against classifier</a> · '
            '<a href="#experiments/x-pre-pipelines">pretrained checkpoints</a>.')



def answer():
    return (f"<strong>Data and loss both do. Last-layer C: second seed {F.tok('c.c10.l10')} ({F.tok('w.c10.l10')} after permuting images "
            f"within class), other natural images {F.tok('c.c100.l10')}–{F.tok('c.in32.l10')}, digits {F.tok('c.svhn.l10')}, "
            f"autoencoder {F.tok('a.ae_clf.l10')}.</strong>")


def card():
    c = {"answer": re.sub(r"<[^>]+>", "", answer()),
         "numbers": [
             f"{F.tok('c.c10.l10')} cosine similarity after one rotation at the last layer for a second seed; {F.tok('c.in32.l10')} for ImageNet 32 × 32, "
             f"{F.tok('c.c100.l10')} for CIFAR-100, {F.tok('c.svhn.l10')} for SVHN",
             f"{F.tok('a.ae_clf.l10')} autoencoder against classifier; {F.tok('a.ae_init.l10')} autoencoder against an untrained network",
             f"{F.tok('c.c10.l10')} → {F.tok('w.c10.l10')} for two classifiers after one within-class permutation; "
             f"{F.tok('ae.pair.ae_ae.l10')} → {F.tok('ae.within.ae_ae.l10')} for two autoencoders",
             f"DINO against DeiT: {F.tok('pre.c10up.dino.l13')} on CIFAR-10 images, {F.tok('pre.inval.dino.l13')} on ImageNet images",
         ],
         "figure": fig_card()}
    pins = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [F.src[ns][0] for ns in ("x1", "ae", "pre")] + [SRC[ns] for ns in ("x1", "ae", "pre")]}
    return {"card": c, "maps": maps_spec(), "pins": pins}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    data_facts()
    page = rep.report(ENTRY, TITLE, answer(), [rep.COMPARE], summary(), panels(), numbers(), definitions(), links(), PRE)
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
