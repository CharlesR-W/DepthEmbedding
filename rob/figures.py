"""Figures, card and generated blocks for the public page site/content/experiments/robustness.html.

Reads only saved outputs: site/assets/x/robustness.facts.json (printed numbers, as {{fact:...}} tokens)
and site/assets/x/robustness.measurements.json (plotted positions). No number on the page is typed by hand.

    python3 rob/figures.py            # rewrite the generated blocks, card, standalone SVGs and thumbnail
    python3 rob/figures.py --merge    # the same, and merge the supplementary facts into robustness.facts.json
    python3 rob/figures.py --check    # write nothing; fail if a token is missing, a claim the prose relies on
                                      # no longer holds, or any generated output differs from a fresh run

Generated blocks sit between <!-- gen:NAME --> and <!-- /gen:NAME --> in the fragment; prose outside them is
hand-written and uses tokens only. Inline SVGs use the site's CSS variables, so they follow the theme;
the standalone copies in site/assets/fig/ use the light palette. Stdlib only, plus rsvg-convert and
ImageMagick (magick) for the thumbnail.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from html import escape
from pathlib import Path

try:
    from rob import smooth_figures as SM
except ImportError:
    import smooth_figures as SM

ROOT = Path(__file__).resolve().parents[1]
FACTS = ROOT / "site/assets/x/robustness.facts.json"
MEAS = ROOT / "site/assets/x/robustness.measurements.json"
PAGE = ROOT / "site/content/experiments/robustness.html"
CARD = ROOT / "site/assets/x/robustness.json"
FIG = ROOT / "site/assets/fig"
SUPP = ROOT / "rob/figure_facts.json"   # supplementary facts (prefix "fig."), to be merged into FACTS
ENTRY = "robustness"
TITLE = "How much does the map depend on its settings?"

ARMS = ["knn10", "knn15", "knn30", "ea100", "vmf5", "vmf20", "angular"]
LABEL = {
    "knn10": "kNN, 10",
    "knn15": "kNN, 15 (shipped)",
    "knn30": "kNN, 30",
    "ea100": "entropic, P 100",
    "vmf5": "cos kernel, κ 5",
    "vmf20": "cos kernel, κ 20",
    "angular": "angular kernel",
}
# Affinity encoding: winner in the accent colour, the shipped graph in the text colour, the rest muted.
COLOUR = {a: "var(--mute)" for a in ARMS} | {"vmf5": "var(--accent)", "knn15": "var(--fg)"}
# Networks keep the site-wide training-set colours (xstory.css).
NETS = ["c10_s1", "r56s0", "v16s0", "c100_s0", "svhn_s0", "rand_s0", "init_s0"]
NET_LABEL = {
    "c10_s0": "reference ResNet-20",
    "c10_s1": "second seed",
    "r56s0": "ResNet-56",
    "v16s0": "VGG-16",
    "c100_s0": "CIFAR-100",
    "svhn_s0": "SVHN",
    "rand_s0": "shuffled labels",
    "init_s0": "untrained",
}
NET_COLOUR = {
    "c10_s0": "var(--fg)",
    "c10_s1": "var(--fg)",
    "r56s0": "var(--x-set-anim)",
    "v16s0": "var(--x-set-veh)",
    "c100_s0": "var(--x-set-c100)",
    "svhn_s0": "var(--x-set-svhn)",
    "rand_s0": "var(--mute)",
    "init_s0": "var(--mute)",
}
LADDER = [("rotation", "one rotation for all layers (the score above)"), ("scale", "+ one scale per layer"),
          ("site_rotation", "one rotation per layer"), ("site_linear", "one linear map per layer")]
LADDER_KEYS = ["fractional_overlap", "dtw_overlap"] + [f"{r}_{m}" for r, _ in LADDER for m in ("cosine", "displacement")]
SITES = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "pool", "scores"]
KS = [4, 8, 16, 32, 64, 128, 256]
# Light palette for the standalone SVGs and the thumbnail (site.css / experiments.css light values).
LIGHT = {
    "--fg": "#16161a", "--mute": "#6b6b70", "--accent": "#c2410c", "--line": "#e4e3de", "--line-2": "#efeee9",
    "--ink-2": "#3f3e3b", "--surface": "#ffffff", "--bg": "#ffffff", "--x-set-c100": "#2a78d6",
    "--x-set-svhn": "#eb6834", "--x-set-anim": "#6250d6", "--x-set-veh": "#e87ba4", "--x-set-in32": "#1baf7a",
    "--x-set-c100c": "#c98500", "--sans": "Inter, system-ui, sans-serif",
}


# ---------------------------------------------------------------- data access

F: dict = {}
M: dict = {}
USED: set[str] = set()


def load():
    F.update(json.loads(FACTS.read_text()))
    M.update(json.loads(MEAS.read_text()))
    for k, v in supplementary().items():
        if k in F and F[k]["value"] != v["value"]:
            raise SystemExit(f"supplementary fact {k} disagrees with {FACTS.name}")
        F.setdefault(k, v)
    F.update(SM.facts())   # follow-up and solver facts: refreshed from their own files on every run


def _fact(value, source, digits=3):
    text = f"{value:,}" if isinstance(value, int) else f"{value:.{digits}f}"
    return {"value": value, "text": text, "tier": "P", "source": "robustness.measurements.json / " + source}


def supplementary():
    """Facts the report does not emit, computed from robustness.measurements.json only."""
    out = {}
    for a in ARMS:
        q = M["pairs"][f"dev.{a}.c10_s1.default"]["qdg"]["c10-s0"]
        for null in ("within_class", "free"):
            r = q[null]["mean_ari"]
            src = f"pairs['dev.{a}.c10_s1.default'].qdg['c10-s0'].{null}.mean_ari"
            out[f"fig.qdg.{a}.{null}.threshold95"] = _fact(r["threshold95"], src + ".threshold95")
            out[f"fig.qdg.{a}.{null}.calibrated"] = _fact(r["calibrated"], src + ".calibrated")
    raw = M["raw"]["c10-s1"]
    out["fig.qdg.raw.mean_ari"] = _fact(raw["qdg"]["reference"]["mean_ari"], "raw['c10-s1'].qdg.reference.mean_ari")
    out["fig.qdg.raw.images"] = _fact(int(raw["n_score"]), "raw['c10-s1'].n_score")
    nets = sorted({k.split(".")[2] for k in M["pairs"] if k.startswith("dev.knn15.") and k.endswith(".default")})
    out["fig.nets.paired"] = _fact(len(nets), "count of pairs['dev.knn15.<net>.default'] (" + ", ".join(nets) + ")")
    # Flexibility ladder for the reference against VGG-16 (the seed pair's rungs are report facts pair.knn15.default.*).
    v = M["pairs"]["dev.knn15.v16s0.default"]["observed"]
    for key in LADDER_KEYS:
        out[f"fig.ladder.v16s0.{key}"] = _fact(v[key], f"pairs['dev.knn15.v16s0.default'].observed.{key}")
    # K-free heat comparison at tau = 1 with its free null; digits chosen so observed and threshold stay distinct.
    for a in ARMS:
        h = M["pairs"][f"dev.{a}.c10_s1.default"]["heat_null"]
        t = h["times"]["1.0"]
        src = f"pairs['dev.{a}.c10_s1.default'].heat_null.times['1.0']"
        gap = max(1e-12, 1 - t["free"]["threshold95"])
        d = max(3, math.ceil(-math.log10(gap)) + 1)
        out[f"fig.heat.{a}.cosine"] = _fact(t["cosine"], src + ".cosine", d)
        out[f"fig.heat.{a}.threshold95"] = _fact(t["free"]["threshold95"], src + ".free.threshold95", d)
        out[f"fig.heat.{a}.null_mean"] = _fact(t["free"]["null_mean"], src + ".free.null_mean", d)
        out[f"fig.heat.{a}.calibrated"] = _fact(t["free"]["calibrated"], src + ".free.calibrated")
    h = M["pairs"]["dev.knn15.c10_s1.default"]["heat_null"]
    out["fig.heat.sources"] = _fact(int(h["source_images"]), "pairs['dev.knn15.c10_s1.default'].heat_null.source_images")
    out["fig.heat.heldout"] = _fact(int(h["heldout"]), "pairs['dev.knn15.c10_s1.default'].heat_null.heldout")
    # Is chance-adjusted overlap monotone in K?  Count curves that never rise.
    for kind, group in (("split", ["c10_s0"] + NETS), ("pair", NETS)):
        curves = [M["curves"][f"dev.knn15.{n}.default.{kind}"]["by_k"] for n in group]
        down = sum(all(c[str(b)]["excess"] <= c[str(a)]["excess"] for a, b in zip(KS, KS[1:])) for c in curves)
        src = f"curves['dev.knn15.<net>.default.{kind}'].by_k[K].excess over K in {KS}"
        out[f"fig.k.{kind}.excess_nonincreasing"] = _fact(down, src + " / count never rising")
        out[f"fig.k.{kind}.n"] = _fact(len(group), src + " / network count")
    # Split-half reproducibility separately for each seed (the development score averages the two).
    comp = M["selection"]["components"]
    for a in ARMS:
        for i in (0, 1):
            out[f"fig.split.seed{i}.{a}"] = _fact(comp[a]["split_by_seed"][i], f"selection.components.{a}.split_by_seed[{i}]")
    ranks = [sorted(ARMS, key=lambda a: -comp[a]["split_by_seed"][i]) for i in (0, 1)]
    out["fig.split.same_rank"] = _fact(sum(r0 == r1 for r0, r1 in zip(*ranks)),
                                       "selection.components.<arm>.split_by_seed: arms with the same rank for both seeds")
    return out


def T(key: str) -> str:
    """A fact token; fails loudly when the key does not exist."""
    if key not in F:
        raise KeyError(f"fact {key!r} missing from {FACTS.name}")
    USED.add(key)
    return "{{fact:x.%s.%s}}" % (ENTRY, key)


def V(key: str) -> float:
    if key not in F:
        raise KeyError(f"fact {key!r} missing from {FACTS.name}")
    return F[key]["value"]


def dev_order():
    return sorted(ARMS, key=lambda a: -V(f"affinity.dev.{a}.score"))


# ---------------------------------------------------------------- svg helpers

def f1(x):
    return f"{x:.1f}".rstrip("0").rstrip(".")


def svg(w, h, label, maxw, body, cls=""):
    return (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{escape(label)}" class="{cls}" '
        f'style="width:100%;max-width:{maxw}px;height:auto;display:block;font-family:var(--sans)">\n'
        + body
        + "\n</svg>"
    )


def text(x, y, s, cls="xch-tick", anchor="start", style="", extra=""):
    st = f' style="{style}"' if style else ""
    return f'<text x="{f1(x)}" y="{f1(y)}" class="{cls}" text-anchor="{anchor}"{st}{extra}>{s}</text>'


def line(x1, y1, x2, y2, cls="xch-grid", style=""):
    st = f' style="{style}"' if style else ""
    return f'<line x1="{f1(x1)}" y1="{f1(y1)}" x2="{f1(x2)}" y2="{f1(y2)}" class="{cls}"{st}/>'


def path(points, style, cls="xch-line"):
    d = "M" + "L".join(f"{f1(x)},{f1(y)}" for x, y in points)
    return f'<path d="{d}" class="{cls}" style="{style}"/>'


# ---------------------------------------------------------------- figure 1: weightings (formula, not data)

def fig_kernels():
    W, H = 440, 214
    x0, x1, y0, y1 = 40, 300, 22, 168
    X = lambda c: x0 + (c - 0) / 1 * (x1 - x0)  # cosine 0..1
    Y = lambda w: y1 - w * (y1 - y0)
    b = [text(x1, 10, "sketch of the formulas, not data", "xch-end", "end")]
    for w in (0, 0.5, 1):
        b.append(line(x0, Y(w), x1, Y(w)))
        b.append(text(x0 - 6, Y(w) + 4, f"{w:g}", anchor="end"))
    for c in (0, 0.5, 1):
        b.append(text(X(c), y1 + 15, f"{c:g}", anchor="middle"))
    b.append(text((x0 + x1) / 2, y1 + 32, "cosine similarity of two images at one layer", "xch-axis", "middle"))
    b.append(text(x0 - 30, y0 - 8, "weight", "xch-axis"))
    cs = [i / 100 for i in range(101)]
    curves = [
        ("vmf5", lambda c: math.exp(5 * (c - 1)), "cos kernel, κ 5", 2.4, ""),
        ("vmf20", lambda c: math.exp(20 * (c - 1)), "κ 20", 1.6, ""),
        ("angular", lambda c: 1 - math.acos(c) / math.pi, "angular", 1.6, "stroke-dasharray:5 3"),
    ]
    for arm, fn, lab, sw, dash in curves:
        pts = [(X(c), Y(fn(c))) for c in cs]
        b.append(path(pts, f"stroke:{COLOUR[arm]};stroke-width:{sw};{dash}"))
    # end labels at the right, spaced
    b.append(text(x1 + 6, Y(1) + 4, "all three: 1 for", "xch-end"))
    b.append(text(x1 + 6, Y(1) + 17, "an identical image", "xch-end"))
    b.append(text(X(0.62), Y(math.exp(5 * (0.62 - 1))) - 8, "cos kernel, κ 5", "xch-label", "end", f"fill:{COLOUR['vmf5']}"))
    b.append(text(X(0.86) + 4, Y(math.exp(20 * (0.86 - 1))) + 3, "κ 20", "xch-label", "start", f"fill:{COLOUR['vmf20']}"))
    b.append(text(X(0.30), Y(1 - math.acos(0.30) / math.pi) - 7, "angular", "xch-label", "middle", f"fill:{COLOUR['angular']}"))
    # kNN as a cutoff: a step at an illustrative position
    cut = 0.78
    b.append(path([(X(0), Y(0.02)), (X(cut), Y(0.02)), (X(cut), Y(0.86)), (X(1), Y(0.86))],
                  "stroke:var(--fg);stroke-width:1.6;stroke-dasharray:1.5 3"))
    b.append(text(X(cut) - 4, Y(0.86) - 6, "kNN: in or out", "xch-label", "end", "fill:var(--fg)"))
    b.append(text(x1 + 6, Y(0.42), "kNN: weight for an", "xch-end"))
    b.append(text(x1 + 6, Y(0.42) + 13, "image’s 10, 15 or 30", "xch-end"))
    b.append(text(x1 + 6, Y(0.42) + 26, "nearest; the cutoff", "xch-end"))
    b.append(text(x1 + 6, Y(0.42) + 39, "differs per image", "xch-end"))
    label = ("Sketch of the weight each rule gives a pair of images against their cosine similarity: the κ 5 kernel "
             "falls gently, κ 20 steeply, the angular kernel almost linearly, and kNN is a step whose position differs per image.")
    return svg(W, H, label, 520, "\n".join(b))


def fig_scores():
    """Schematic of the two scores (no data)."""
    W, H = 420, 150
    b = []
    bw, mx, mw, fx, fw = 104, 132, 58, 216, 200   # input boxes, map boxes, verdict box

    def box(x, y, w, h, s, strong=False):
        st = "fill:var(--surface);stroke:var(--fg);stroke-width:1.3" if strong else "fill:var(--surface);stroke:var(--mute);stroke-width:1"
        return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" style="{st}"/>'
                + text(x + w / 2, y + h / 2 + 4, s, "xch-tick", "middle", "fill:var(--fg)"))

    def arrow(x1, y1, x2, y2):
        return (line(x1, y1, x2, y2, "", "stroke:var(--mute);stroke-width:1")
                + f'<path d="M{f1(x2)},{f1(y2)}l-5,-3v6z" style="fill:var(--mute)"/>')

    def row(y, a, bb, ma, mb, verdict):
        b.append(box(4, y, bw, 22, a)); b.append(box(4, y + 28, bw, 22, bb))
        b.append(arrow(4 + bw, y + 11, mx, y + 11)); b.append(arrow(4 + bw, y + 39, mx, y + 39))
        b.append(box(mx, y, mw, 22, ma)); b.append(box(mx, y + 28, mw, 22, mb))
        b.append(arrow(mx + mw, y + 11, fx, y + 22)); b.append(arrow(mx + mw, y + 39, fx, y + 28))
        b.append(box(fx, y + 14, fw, 22, verdict, True))

    b.append(text(4, 12, "Split-half reproducibility: one network", "xch-label"))
    row(22, "half A of images", "half B of images", "map A", "map B", "do their first K modes overlap?")
    b.append(text(fx, 72, "on held-out images neither half saw", "xch-end"))
    y = 92
    b.append(text(4, y, "Seed similarity: two networks, the same images", "xch-label"))
    row(y + 10, "seed 1 network", "seed 2 network", "map 1", "map 2", "one rotation, then same positions?")
    H = y + 62
    label = ("Schematic. Split-half: one network's images are cut into two halves, a map is built from each, and the two maps' "
             "first K modes are compared on held-out images. Seed similarity: two networks trained from different seeds see the "
             "same images; their maps are aligned by one rotation and compared image by image.")
    return svg(W, H, label, 520, "\n".join(b))


# ---------------------------------------------------------------- figure 2: the central comparison

def fig_main():
    order = dev_order()
    W = 400
    lx, px0, px1 = 4, 118, 318
    c_dev, c_fresh = 356, 396
    lo, hi = 0.6, 1.0
    X = lambda v: px0 + (v - lo) / (hi - lo) * (px1 - px0)
    row = 19
    b = []
    y = 12
    # key
    b.append(f'<circle cx="{px0 + 4}" cy="{y - 4}" r="4.2" style="fill:var(--fg)"/>')
    b.append(text(px0 + 12, y, "development: chosen here", "xch-end"))
    b.append(f'<circle cx="{px0 + 4}" cy="{y + 11}" r="5.4" style="fill:none;stroke:var(--fg);stroke-width:1.7"/>')
    b.append(text(px0 + 12, y + 15, "fresh images, never used to choose", "xch-end"))
    y += 30
    panels = [
        ("split", "Same network, two disjoint halves of the data",
         "raw overlap of 16 modes (chance " + T("k.split.c10_s0.k16.chance") + ", not 0)", "dev", "fresh"),
        ("seed_calibrated", "Two training seeds, after one rotation",
         "seed similarity, 0 = no better than shuffled images", "dev", "fresh"),
    ]
    for comp, title, sub, _, _ in panels:
        b.append(text(lx, y, title, "xch-label"))
        b.append(text(lx, y + 14, sub, "xch-end"))
        b.append(text(c_dev, y + 14, "dev", "xch-end", "end"))
        b.append(text(c_fresh, y + 14, "fresh", "xch-end", "end"))
        top = y + 24
        bot = top + row * len(order)
        for t in (0.6, 0.7, 0.8, 0.9, 1.0):
            b.append(line(X(t), top - 2, X(t), bot))
        for i, a in enumerate(order):
            cy = top + row * i + row / 2
            col = COLOUR[a]
            weight = "font-weight:700;" if a in ("vmf5", "knn15") else ""
            b.append(text(lx, cy + 4, LABEL[a], "xch-tick", style=f"fill:{col if a != 'knn15' else 'var(--fg)'};{weight}"))
            dv = V(f"affinity.dev.{a}.{comp}")
            b.append(text(c_dev, cy + 4, T(f"affinity.dev.{a}.{comp}"), "xch-tick xch-val", "end",
                          f"fill:{col};font-weight:{700 if a in ('vmf5', 'knn15') else 400}"))
            if f"affinity.fresh.{a}.{comp}" in F:
                fv = V(f"affinity.fresh.{a}.{comp}")
                b.append(line(X(dv), cy, X(fv), cy, "", f"stroke:{col};stroke-width:1.4"))
                b.append(f'<circle cx="{f1(X(fv))}" cy="{f1(cy)}" r="5.4" style="fill:none;stroke:{col};stroke-width:1.7"/>')
                b.append(text(c_fresh, cy + 4, T(f"affinity.fresh.{a}.{comp}"), "xch-tick xch-val", "end",
                              f"fill:{col};font-weight:700"))
            b.append(f'<circle cx="{f1(X(dv))}" cy="{f1(cy)}" r="4.2" class="xch-dot" style="fill:{col}"/>')
        y = bot + 4
        for t in (0.6, 0.7, 0.8, 0.9, 1.0):
            b.append(text(X(t), y + 10, f"{t:g}", anchor="middle"))
        y += 34
    H = y - 14
    label = ("Dot chart, one row per neighbour weighting, sorted by development score. Top panel, split-half "
             "reproducibility as the raw overlap of 16 modes, whose chance level is small but above zero: the weightings "
             "spread widely, the κ 5 cosine kernel highest and the κ 20 kernel lowest. "
             "Bottom panel, similarity of two training seeds on the same scale: all seven sit close together near the top. "
             "Rings for the κ 5 kernel and the shipped 15-neighbour graph mark the fresh-image confirmation; κ 5 stays ahead in both panels.")
    return svg(W, H, label, 560, "\n".join(b))


# ---------------------------------------------------------------- figure 3: how many modes reproduce

def curve(kind, net):
    c = M["curves"][f"dev.knn15.{net}.default.{kind}"]["by_k"]
    return {int(k): v for k, v in c.items()}


def fig_k():
    W = 400
    pw, ph = 160, 118
    gx = [44, 226]
    lo_x, hi_x = math.log2(4), math.log2(256)
    b = []
    rows = [("overlap", "raw overlap", True), ("excess", "chance-adjusted", False)]
    cols = [("split", "Two halves, same network"), ("pair", "Reference vs other network")]
    y = 14
    for j, (_, title) in enumerate(cols):
        b.append(text(gx[j], y, title, "xch-label"))
    y += 12
    for i, (metric, ylab, chance) in enumerate(rows):
        top = y + 8
        bot = top + ph
        Y = lambda v, top=top, bot=bot: bot - v * (bot - top)
        for j, (kind, _) in enumerate(cols):
            x0 = gx[j]
            X = lambda k, x0=x0: x0 + (math.log2(k) - lo_x) / (hi_x - lo_x) * pw
            for t in (0, 0.5, 1):
                b.append(line(x0, Y(t), x0 + pw, Y(t), "xch-grid"))
                if j == 0:
                    b.append(text(x0 - 5, Y(t) + 4, f"{t:g}", anchor="end"))
            if metric == "excess":
                b.append(line(x0, Y(0.5), x0 + pw, Y(0.5), "xch-rule"))
            nets = ["c10_s0"] + NETS if kind == "split" else NETS
            nets = [n for n in nets if f"dev.knn15.{n}.default.{kind}" in M["curves"]]
            ref = "c10_s0" if kind == "split" else "c10_s1"
            for n in sorted(nets, key=lambda n: n == ref):
                cv = curve(kind, n)
                pts = [(X(k), Y(cv[k][metric])) for k in KS if k in cv]
                if n == ref:
                    b.append(path(pts, "stroke:var(--fg);stroke-width:2.2"))
                    for px, py in pts:
                        b.append(f'<circle cx="{f1(px)}" cy="{f1(py)}" r="2.6" style="fill:var(--fg)"/>')
                else:
                    dash = "stroke-dasharray:3 2;" if n in ("rand_s0", "init_s0") else ""
                    b.append(path(pts, f"stroke:{NET_COLOUR[n]};stroke-width:1.1;opacity:.75;{dash}"))
            if chance:
                cv = curve(kind, ref)
                pts = [(X(k), Y(cv[k]["chance"])) for k in KS]
                b.append(path(pts, "stroke:var(--mute);stroke-width:1.4;stroke-dasharray:6 3"))
            if i == 1:
                for k in KS:
                    b.append(text(X(k), bot + 13, str(k), anchor="middle"))
        b.append(text(gx[0], top - 3, ylab, "xch-end"))
        y = bot + (8 if i == 0 else 30)
    b.append(text(gx[0] + pw, y - 4, "K, number of modes compared (log scale)", "xch-axis", "middle"))
    H = y + 4
    label = ("Four small line charts against K, the number of modes compared, from 4 to 256. Top row, raw overlap; "
             "bottom row, chance-adjusted overlap. Left column, two halves of the data for each network; right, the "
             "reference network against another network. Dashed line: chance. Raw split-half overlap falls with K and then "
             "rises toward chance at the highest K. Chance-adjusted split-half overlap falls with K for every trained "
             "network, crossing one half between 16 and 64 modes; the untrained network's rises from 4 to 8 modes first. "
             "Between networks the curves are flatter and several rise briefly at small K.")
    return svg(W, H, label, 560, "\n".join(b))


def k_key():
    """HTML key for fig_k: the networks' colours, reusing the site's swatch classes."""
    items = [("c10_s0", "reference ResNet-20 (left) / second seed (right)", "var(--fg)", "")]
    for n in NETS[1:]:
        items.append((n, NET_LABEL[n], NET_COLOUR[n], "dashed" if n in ("rand_s0", "init_s0") else ""))
    out = ['<div class="xm-key">']
    for _, lab, col, dash in items:
        out.append(f'<span class="xm-chip"><i style="background:{col}"></i>{escape(lab)}{" (dashed)" if dash else ""}</span>')
    out.append('<span class="xm-chip"><i style="background:none;border-top:2px dashed var(--mute);border-radius:0;height:0"></i>chance</span>')
    out.append("</div>")
    return "".join(out)


# ---------------------------------------------------------------- figure 4: QDG readout per layer

def qdg_sites(arm):
    q = M["pairs"][f"dev.{arm}.c10_s1.default"]["qdg"]["c10-s0"]
    return q["per_site_ari"]


def fig_qdg():
    W = 400
    x0, x1, top, bot = 40, 374, 18, 176
    X = lambda i: x0 + i / (len(SITES) - 1) * (x1 - x0)
    Y = lambda v: bot - v * (bot - top)
    b = []
    for t in (0, 0.25, 0.5, 0.75, 1):
        b.append(line(x0, Y(t), x1, Y(t)))
        b.append(text(x0 - 5, Y(t) + 4, f"{t:g}", anchor="end"))
    for i, s in enumerate(SITES):
        b.append(text(X(i), bot + 14, s, anchor="middle"))
    b.append(text((x0 + x1) / 2, bot + 30, "layer of the reference network", "xch-axis", "middle"))
    b.append(text(4, 10, "agreement with QDG clusters (ARI; 0 = chance)", "xch-end"))
    raw = M["raw"]["c10-s1"]["qdg"]["reference"]["per_site_ari"]
    b.append(path([(X(i), Y(v)) for i, v in enumerate(raw)], "stroke:var(--mute);stroke-width:2;stroke-dasharray:1.5 3"))
    for a in sorted(ARMS, key=lambda a: a in ("vmf5", "knn15")):
        pts = [(X(i), Y(v)) for i, v in enumerate(qdg_sites(a))]
        sw = 2.2 if a in ("vmf5", "knn15") else 1.1
        dash = "stroke-dasharray:5 3;" if a == "angular" else ""
        b.append(path(pts, f"stroke:{COLOUR[a]};stroke-width:{sw};{dash}"))
    H = bot + 38
    label = ("Line chart over the twelve layers: agreement between our map's twelve clusters at each layer and the clusters "
             "found by the QDG recipe on raw activations. All weightings agree weakly before layer 10 and more at layer 10, "
             "pooled and scores. The angular kernel is lowest at layers 1 to 4 and the κ 20 kernel lowest from layer 5 on. "
             "Dotted: k-means on raw activations, which agrees with QDG only at layer 10 and the scores.")
    return svg(W, H, label, 560, "\n".join(b))


def qdg_key():
    out = ['<div class="xm-key">']
    for a, lab in [("vmf5", LABEL["vmf5"]), ("knn15", LABEL["knn15"]), ("angular", "angular kernel (dashed)"),
                   ("knn10", "other kNN, entropic, κ 20 (thin)")]:
        out.append(f'<span class="xm-chip"><i style="background:{COLOUR[a]}"></i>{escape(lab)}</span>')
    out.append('<span class="xm-chip"><i style="background:none;border-top:2px dotted var(--mute);border-radius:0;height:0"></i>'
               'k-means on raw activations</span>')
    out.append("</div>")
    return "".join(out)


# ---------------------------------------------------------------- tables (tokens only)

def table(head, rows, caption=None):
    h = "".join(f"<th>{c}</th>" for c in head)
    body = "".join("<tr>" + "".join((f"<th>{c}</th>" if j == 0 else f"<td>{c}</td>") for j, c in enumerate(r)) + "</tr>"
                   for r in rows)
    cap = f"<caption>{caption}</caption>" if caption else ""
    return f'<div style="overflow-x:auto"><table class="x-mini">{cap}<thead><tr>{h}</tr></thead><tbody>{body}</tbody></table></div>'


def tab_containment():
    rows = []
    for a in dev_order():
        p = f"containment.dev.{a}.split_seed0"
        rows.append([LABEL[a], T(f"{p}.k8.a_in_b.joint"), T(f"{p}.k16.a_in_b.joint"), T(f"{p}.k16.a_in_wide_b.joint"),
                     T(f"{p}.k32.a_in_b.joint"),
                     T(f"{p}.k16.a_in_b.site_min") + "–" + T(f"{p}.k16.a_in_b.site_max")])
    return table(["all layers stacked", "K 8", "K 16", "K 16 in wider", "K 32", "K 16, one layer at a time"], rows)


def tab_qdg():
    rows = []
    for a in dev_order():
        p = f"qdg.dev.{a}.default.c10_s0"
        rows.append([LABEL[a], T(f"{p}.mean_ari"), T(f"{p}.max_ari"), T(f"{p}.mean_matched_jaccard")])
    return table(["", "mean over layers", "best layer", "matched cluster IoU, mean"], rows)


def tab_seedpair():
    rows = []
    for a in dev_order():
        p = f"pair.{a}.default"
        rows.append([LABEL[a], T(f"{p}.rotation_cosine"), T(f"{p}.rotation_displacement"),
                     T(f"affinity.dev.{a}.seed_within.calibrated")])
    return table(["", "positions", "moves between layers", "against within-class shuffles"], rows)


def tab_controls():
    rows = []
    for v, lab in [("default", "as built"), ("sites", "layer order shuffled"), ("links", "image links shuffled")]:
        p = f"pair.knn15.{v}"
        rows.append([lab, T(f"{p}.fractional_overlap"), T(f"{p}.rotation_cosine"), T(f"{p}.rotation_displacement")])
    return table(["kNN 15, two seeds", "mode overlap", "positions", "moves between layers"], rows)


def tab_raw():
    names = [("knn_overlap", "15-neighbour overlap"), ("knn_jaccard", "15-neighbour Jaccard"), ("cka", "linear CKA"),
             ("rsa", "RSA"), ("svcca_heldout", "SVCCA, held-out images"), ("procrustes", "Procrustes"),
             ("spherical_ari", "spherical k-means ARI")]
    rows = [[lab, T(f"raw.seed.{k}"), T(f"raw.seed.free.{k}.threshold95"), T(f"raw.seed.within.{k}.calibrated")]
            for k, lab in names]
    return table(["activations, two seeds", "observed", "95% of free shuffles", "calibrated, within-class"], rows)


def tab_jaccard():
    a = "knn15"
    seeds, ref = "two seeds", "reference seed only, same images"
    rows = [
        ["mode overlap (not a Jaccard)", "the two seeds’ first " + T("pair.knn15.default.design.k") + " modes, $\\operatorname{tr}(P_AP_B)/\\bar r$", seeds,
         T(f"pair.{a}.default.fractional_overlap")],
        ["neighbour-set IoU in the map", "each image’s fifteen nearest images in one map against the other, intersection over union",
         seeds, T(f"pair.{a}.default.fractional_jaccard")],
        ["co-membership Jaccard", "image pairs put in the same one of 12 clusters by both maps, over pairs put together by either",
         seeds, T(f"pair.{a}.default.fractional_co_jaccard")],
        ["matched-cluster IoU", "our 12 clusters against the QDG recipe’s 12, matched one to one, mean IoU", ref,
         T(f"qdg.dev.{a}.default.c10_s0.mean_matched_jaccard")],
        ["neighbour-set IoU in raw activations", "as the second row, on activations instead of the map", seeds,
         T("raw.seed.knn_jaccard")],
    ]
    return table(["name", "what is compared (kNN 15)", "between", "value"], rows)


def tab_chi2():
    rows = [[LABEL[a], T(f"pair.{a}.default.chi2.retained"), T(f"pair.{a}.default.chi2.null.threshold95"),
             T(f"pair.{a}.default.chi2.bound"), T(f"pair.{a}.default.chi2.frac_bound")]
            for a in dev_order()]
    return table(["", "χ² kept by the 12 clusters", "95% of random partitions, same sizes", "upper bound",
                  "kept ÷ bound"], rows)


def tab_gaps():
    rows = [
        [str(k), T(f"k.pair.c10_s1.k{k}.gap_a"), T(f"k.pair.c10_s1.k{k}.gap_b")]
        for k in KS
    ]
    return table(["K", "reference seed", "second seed"], rows)


def tab_ladder():
    rows = []
    for r, lab in LADDER:
        rows.append([lab, T(f"pair.knn15.default.{r}_cosine"), T(f"pair.knn15.default.{r}_displacement"),
                     T(f"fig.ladder.v16s0.{r}_cosine"), T(f"fig.ladder.v16s0.{r}_displacement")])
    return table(["fitted on one set of images, scored on another", "second seed: positions", "moves",
                  "VGG-16: positions", "moves"], rows)


def tab_heat():
    rows = [[LABEL[a], T(f"fig.heat.{a}.cosine"), T(f"fig.heat.{a}.null_mean"), T(f"fig.heat.{a}.threshold95"),
             T(f"fig.heat.{a}.calibrated")] for a in dev_order()]
    return table(["two seeds, heat at τ = 1", "observed cosine", "shuffled images, mean", "95% of shuffles",
                  "rescaled"], rows)


COUPLING_TAGS = [("t0_015625", "1/64"), ("t0_0625", "1/16"), ("t0_25", "1/4"), ("t1", "1 (shipped)"), ("t4", "4"),
                 ("t16", "16"), ("t64", "64"), ("tseparate", "no tie (each layer alone)"), ("taverage", "layers averaged")]


def tab_coupling():
    rows = []
    for tag, lab in COUPLING_TAGS:
        p = f"coupling.seed.{tag}"
        if f"{p}.overlap" not in F:
            continue
        rows.append([lab, T(f"{p}.overlap"), T(f"{p}.cosine") if f"{p}.cosine" in F else "–"])
    return table(["tie between layers, relative to shipped", "mode overlap", "positions"], rows)


# ---------------------------------------------------------------- checks the prose relies on

def check_claims():
    """Assertions behind sentences in the fragment; a failure means the prose must change, not the data."""
    o = dev_order()
    assert o[0] == "vmf5" == F["selection.winner"]["text"], o
    assert F["selection.comparator"]["text"] == "knn15"
    split = {a: V(f"affinity.dev.{a}.split") for a in ARMS}
    seed = {a: V(f"affinity.dev.{a}.seed_calibrated") for a in ARMS}
    assert max(split, key=split.get) == "vmf5" and min(split, key=split.get) == "vmf20", split
    assert min(seed, key=seed.get) == "angular" and max(seed, key=seed.get) == "vmf5", seed
    # spread of split-half reproducibility at least 5x that of seed similarity
    assert (max(split.values()) - min(split.values())) > 5 * (max(seed.values()) - min(seed.values()))
    # fresh: κ 5 ahead on both components, more on split
    assert V("fresh.delta.split") > 0 and V("fresh.delta.seed_calibrated") > 0
    assert V("fresh.delta.split") > 5 * V("fresh.delta.seed_calibrated")
    assert V("fresh.overlap_ids") == 0
    # broader weighting tends to reproduce better, with ea100 the exception named in the text
    assert split["knn10"] < split["knn15"] < split["knn30"] and split["vmf20"] < split["vmf5"]
    assert split["ea100"] < split["knn30"]
    # angular is second on development
    assert o[1] == "angular", o
    # K curve: raw split overlap turns back up at the top while excess keeps falling
    c = curve("split", "c10_s0")
    assert c[256]["overlap"] > c[64]["overlap"] and c[256]["excess"] < c[64]["excess"]
    assert c[256]["chance"] > 0.5
    assert V("k.split.c10_s0.largest_reproduced") == V("k.split.largest_reproduced.max")
    # pair curves: second seed is the closest network at K 16, untrained the furthest
    p16 = {n: curve("pair", n)[16]["excess"] for n in NETS}
    assert max(p16, key=p16.get) == "c10_s1" and min(p16, key=p16.get) == "init_s0", p16
    # containment: wide >= equal rank for every arm at K 16
    for a in ARMS:
        p = f"containment.dev.{a}.split_seed0.k16"
        assert V(f"{p}.a_in_wide_b.joint") >= V(f"{p}.a_in_b.joint")
    # QDG: all weightings agree more late than early; κ 20 lowest mean
    q = {a: V(f"qdg.dev.{a}.default.c10_s0.mean_ari") for a in ARMS}
    assert min(q, key=q.get) == "vmf20" and max(q, key=q.get) == "vmf5", q
    w = {a: V(f"fig.qdg.{a}.within_class.calibrated") for a in ARMS}
    assert w["vmf5"] < w["knn15"] and w["angular"] < w["knn15"] and max(w, key=w.get) in ("knn10", "knn15", "knn30", "ea100"), w
    for a in ARMS:
        s = qdg_sites(a)
        assert max(s[9:]) > max(s[:9]), a
    # controls: both shuffles fall far below the intact graph
    for v in ("sites", "links"):
        assert V(f"pair.knn15.{v}.fractional_overlap") < V("pair.knn15.default.fractional_overlap") - 0.3
    assert V("pair.knn15.links.fractional_overlap") < V("pair.knn15.sites.fractional_overlap")
    # coupling: shipped tie gives the highest seed overlap of the ladder rungs that are not within 0.02 of it
    ov = {t: V(f"coupling.seed.{t}.overlap") for t, _ in COUPLING_TAGS if f"coupling.seed.{t}.overlap" in F}
    assert ov["t1"] >= max(ov.values()) - 0.02, ov
    assert ov["tseparate"] < ov["t1"] - 0.1 and ov["taverage"] < ov["t1"] - 0.1
    # only the separate-layer setting lacks a position score
    assert "coupling.seed.tseparate.cosine" not in F and "coupling.seed.taverage.cosine" in F
    # containment: stacked share ranges from κ 20 (lowest) to angular (highest); per-layer values sit below the stacked one
    c16 = {a: V(f"containment.dev.{a}.split_seed0.k16.a_in_b.joint") for a in ARMS}
    assert min(c16, key=c16.get) == "vmf20" and max(c16, key=c16.get) == "angular", c16
    assert all(V(f"containment.dev.{a}.split_seed0.k16.a_in_b.site_max") <= c16[a] + 0.005 for a in ARMS)
    # QDG: lowest arm per layer is angular at layers 1-4 and κ 20 from layer 5 on (figure alt text)
    low = [min(ARMS, key=lambda a: qdg_sites(a)[i]) for i in range(len(SITES))]
    assert low == ["angular"] * 4 + ["vmf20"] * 8, low
    # K: no raw split curve is monotone; chance-adjusted split curves fall for all but the untrained network
    assert V("k.split.monotone") == 0
    assert V("fig.k.split.excess_nonincreasing") == V("fig.k.split.n") - 1
    ci = curve("split", "init_s0")
    assert ci[8]["excess"] > ci[4]["excess"] and all(ci[b]["excess"] <= ci[a]["excess"] for a, b in zip(KS[1:], KS[2:]))
    # per-seed split order: the top two swap, the other five keep their places
    r = [sorted(ARMS, key=lambda a: -V(f"fig.split.seed{i}.{a}")) for i in (0, 1)]
    assert set(r[0][:2]) == set(r[1][:2]) == {"vmf5", "angular"} and r[0][0] != r[1][0] and r[0][2:] == r[1][2:], r
    # flexibility ladder: each rung at least as high as the shared rotation for the seed pair and VGG-16
    for pre in ("pair.knn15.default.", "fig.ladder.v16s0."):
        base = V(pre + "rotation_cosine")
        assert all(V(pre + f"{x}_cosine") >= base - 0.002 for x, _ in LADDER), pre
    assert V("fig.ladder.v16s0.site_linear_displacement") < V("fig.ladder.v16s0.site_linear_cosine") - 0.15
    # heat at tau = 1: every arm above its shuffles; dense kernels' shuffles already near 1, kNN graphs' far below
    for a in ARMS:
        assert V(f"fig.heat.{a}.cosine") > V(f"fig.heat.{a}.threshold95")
    assert min(V(f"fig.heat.{a}.null_mean") for a in ("vmf5", "angular")) > 0.99
    assert max(V(f"fig.heat.{a}.null_mean") for a in ("knn10", "knn15")) < 0.5
    # clusters and geometry disagree: κ 20's clusters match best across seeds, its modes reproduce worst
    ari = {a: V(f"pair.{a}.default.fractional_ari") for a in ARMS}
    assert max(ari, key=ari.get) == "vmf20" and ari["vmf20"] > ari["vmf5"] + 0.1, ari
    # selection null: no permutation reached the observed maximum
    assert V("selection.null.p") == 1 / (V("pair.knn15.default.design.draws") + 1)
    # fresh deltas are kappa-5 minus kNN-15
    assert abs(V("fresh.delta.split") - (V("affinity.fresh.vmf5.split") - V("affinity.fresh.knn15.split"))) < 2e-3
    assert V("delta.vmf5.fractional_overlap.min") < 0
    SM.check_claims(V, F)


# ---------------------------------------------------------------- page assembly

BLOCKS = {
    "kernels": fig_kernels,
    "scores": fig_scores,
    "main": fig_main,
    "kcurve": lambda: fig_k() + "\n" + k_key(),
    "qdg": lambda: fig_qdg() + "\n" + qdg_key(),
    "tab-containment": tab_containment,
    "tab-qdg": tab_qdg,
    "tab-seedpair": tab_seedpair,
    "tab-controls": tab_controls,
    "tab-raw": tab_raw,
    "tab-jaccard": tab_jaccard,
    "tab-chi2": tab_chi2,
    "tab-coupling": tab_coupling,
    "tab-ladder": tab_ladder,
    "tab-gaps": tab_gaps,
    "tab-heat": tab_heat,
}
BLOCKS.update(SM.blocks(T, V, F))


STANDALONE = [("kernels", fig_kernels), ("scores", fig_scores), ("main", fig_main), ("kcurve", fig_k), ("qdg", fig_qdg)]


def fill_page(html: str) -> str:
    for name, fn in BLOCKS.items():
        pat = re.compile(rf"(<!-- gen:{re.escape(name)} -->)(.*?)(<!-- /gen:{re.escape(name)} -->)", re.S)
        if not pat.search(html):
            raise SystemExit(f"marker gen:{name} missing in {PAGE}")
        html = pat.sub(lambda m: m.group(1) + "\n" + fn() + "\n" + m.group(3), html)
    return html


def page_tokens(html: str):
    for k in re.findall(r"\{\{fact:x\.%s\.([^}]+)\}\}" % ENTRY, html):
        T(k)
    bad = re.findall(r"\{\{fact:x\.(?!%s\.)[^}]+\}\}" % ENTRY, html)
    if bad:
        raise SystemExit(f"foreign fact tokens: {bad[:5]}")


def substitute(s: str) -> str:
    return re.sub(r"\{\{fact:x\.%s\.([^}]+)\}\}" % ENTRY, lambda m: escape(F[m.group(1)]["text"]), s)


def light(s: str) -> str:
    """Standalone SVG: substitute facts and the light palette for the CSS variables and classes."""
    s = substitute(s)
    for k, v in LIGHT.items():
        s = s.replace(f"var({k})", v)
    css = (
        ".xch-grid{stroke:#e4e3de;stroke-width:1}.xch-tick{font-size:12px;fill:#6b6b70}"
        ".xch-end{font-size:11.5px;fill:#6b6b70}.xch-axis{font-size:12px;fill:#3f3e3b}"
        ".xch-line{fill:none;stroke-linejoin:round}.xch-label{font-size:12.5px;font-weight:600;fill:#16161a}"
        ".xch-val{font-weight:700}.xch-rule{stroke:#6b6b70;stroke-width:1;stroke-dasharray:2 3}"
        ".xch-dot{stroke:#fff;stroke-width:1.5}"
    )
    s = s.replace('role="img"', 'xmlns="http://www.w3.org/2000/svg" role="img"', 1)
    s = re.sub(r"(<svg[^>]*>)", lambda m: m.group(1) + f'<style>{css}</style><rect width="100%" height="100%" fill="#fff"/>', s, count=1)
    s = re.sub(r'style="width:100%;max-width:\d+px;height:auto;display:block;font-family:([^"]*)"',
               r'font-family="\1"', s, count=1)
    return s


def thumb():
    """800x400 thumbnail: the main chart's two panels, light palette, centred on white."""
    src = light(fig_main())
    m = re.search(r'viewBox="0 0 (\d+) (\d+(?:\.\d+)?)"', src)
    w, h = float(m.group(1)), float(m.group(2))
    sc = min(760 / w, 380 / h)
    inner = re.sub(r"^<svg[^>]*>", "", src.strip()).rsplit("</svg>", 1)[0]
    wrapped = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="400" viewBox="0 0 800 400" font-family="{LIGHT["--sans"]}">'
        f'<rect width="800" height="400" fill="#fff"/>'
        f'<g transform="translate({(800 - w * sc) / 2:.1f},{(400 - h * sc) / 2:.1f}) scale({sc:.4f})">{inner}</g></svg>'
    )
    out = FIG / "x_robustness_thumb.webp"
    if not (shutil.which("rsvg-convert") and shutil.which("magick")):
        print("rsvg-convert/magick missing: thumbnail not written", file=sys.stderr)
        return None
    with tempfile.TemporaryDirectory() as d:
        sv, png = Path(d) / "t.svg", Path(d) / "t.png"
        sv.write_text(wrapped)
        subprocess.run(["rsvg-convert", "-w", "1600", "-h", "800", "-o", str(png), str(sv)], check=True)
        subprocess.run(["magick", str(png), "-resize", "800x400", "-quality", "90", str(out)], check=True)
    return out


def card():
    """At-a-glance card in the site's format (build_x.read_entry): {"card": {answer, numbers: [3-5 strings], thumb}}."""
    return {"card": {
        "answer": ("How neighbours are weighted changes split-half reproducibility far more than seed similarity. "
                   "A broad cosine kernel scored above the shipped 15-neighbour graph on fresh images; "
                   "the site's maps still use the shipped graph."),
        "numbers": [
            T("affinity.fresh.vmf5.split") + " split-half overlap, κ 5 kernel, fresh images",
            T("affinity.fresh.knn15.split") + " split-half overlap, shipped kNN 15, fresh images",
            T("affinity.fresh.vmf5.seed_calibrated") + " vs " + T("affinity.fresh.knn15.seed_calibrated")
            + " seed similarity, κ 5 vs kNN 15",
            T("k.split.largest_reproduced.min") + "–" + T("k.split.largest_reproduced.max")
            + " modes: dimension of the reproducible subspace",
        ],
        "thumb": "assets/fig/x_robustness_thumb.webp",
    }}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify tokens and claims only; write nothing")
    ap.add_argument("--merge", action="store_true", help="also merge the supplementary facts into " + FACTS.name)
    args = ap.parse_args()
    load()
    check_claims()
    current = PAGE.read_text()
    html = fill_page(current)
    page_tokens(html)
    c = card()
    for n in c["card"]["numbers"] + [c["card"]["answer"]]:
        page_tokens(n)
    if args.check:
        stale = [n for n, ok in [(PAGE.name, html == current),
                                 (CARD.name, CARD.exists() and json.loads(CARD.read_text()) == c),
                                 (SUPP.name, SUPP.exists() and json.loads(SUPP.read_text()) == supplementary())] if not ok]
        stale += [f"x_robustness_{n}.svg" for n, fn in STANDALONE
                  if not (FIG / f"x_robustness_{n}.svg").exists() or (FIG / f"x_robustness_{n}.svg").read_text() != light(fn()) + "\n"]
        facts = json.loads(FACTS.read_text())
        unmerged = [k for k, v in (supplementary() | SM.facts()).items() if facts.get(k, {}) != v]
        if unmerged:
            stale.append(f"{FACTS.name} lacks {len(unmerged)} supplementary facts (run with --merge)")
        if stale:
            raise SystemExit("stale generated output: " + "; ".join(stale) + " — rerun python3 rob/figures.py --merge")
        print(f"ok: {len(USED)} fact keys used, claims hold, generated sections current")
        return
    PAGE.write_text(html)
    supp = supplementary()
    SUPP.write_text(json.dumps(supp, ensure_ascii=False, indent=1) + "\n")
    if args.merge:
        facts = json.loads(FACTS.read_text())
        facts.update(supp)
        facts.update(SM.facts())
        FACTS.write_text(json.dumps(facts, ensure_ascii=False, indent=2) + "\n")
    CARD.write_text(json.dumps(c, ensure_ascii=False, indent=1) + "\n")
    for name, fn in STANDALONE:
        (FIG / f"x_robustness_{name}.svg").write_text(light(fn()) + "\n")
    t = thumb()
    print(f"wrote {PAGE.relative_to(ROOT)}, {CARD.relative_to(ROOT)}, site/assets/fig/x_robustness_*.svg"
          + (f", {t.relative_to(ROOT)}" if t else "") + f"; {len(USED)} fact keys")


if __name__ == "__main__":
    main()
