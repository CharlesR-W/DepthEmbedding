"""Figures, facts and card for site/content/experiments/round-2026-12-10.html (the 10 December round summary).

Reads only saved outputs and pins each by SHA-256:

    site/assets/x/robustness.facts.json         printed numbers of the robustness entry (rob/figures.py)
    site/assets/x/robustness.measurements.json  plotted curves (K and coupling)
    rob/audit_site.md                            which shipped measurements depend on the chosen eigenvectors
    ../CoherentModes/pages/audit-2026-12.html    sister project's audit (read only; section titles and verdict)

Every number on the page is a {{fact:x.round-2026-12-10.<key>}} token. A copied fact keeps the robustness fact's
unrounded value, its text and its source chain; a derived fact (a range, a sum) is rounded once from unrounded
values, halves away from zero. Inline SVGs use the site's CSS variables, so they follow the theme.

    uv run python site/xsite/gen_round.py           # rewrite the generated blocks, facts and card
    uv run python site/xsite/gen_round.py --check   # write nothing; fail if any output differs from a fresh run
"""

from __future__ import annotations

import argparse
import hashlib
import html as H
import json
import math
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round_schem as RS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ENTRY = "round-2026-12-10"
TITLE = "What held up in the 10 December robustness round?"
PAGE = ROOT / f"site/content/experiments/{ENTRY}.html"
OUT_FACTS = ROOT / f"site/assets/x/{ENTRY}.facts.json"
OUT_CARD = ROOT / f"site/assets/x/{ENTRY}.json"
SRC_FACTS = ROOT / "site/assets/x/robustness.facts.json"
SRC_MEAS = ROOT / "site/assets/x/robustness.measurements.json"
SRC_AUDIT = ROOT / "rob/audit_site.md"
SRC_CM = Path.home() / "Programming/CoherentModes/pages/audit-2026-12.html"

RF: dict = {}       # robustness facts
RM: dict = {}       # robustness measurements
OUT: dict = {}      # this entry's facts
PINS: dict = {}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load():
    global RF, RM
    RF = json.loads(SRC_FACTS.read_text())
    RM = json.loads(SRC_MEAS.read_text())
    for p in (SRC_FACTS, SRC_MEAS, SRC_AUDIT, SRC_CM):
        PINS[str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p.relative_to(Path.home() / "Programming"))] = sha(p)


def rnd(x: float, places: int) -> str:
    q = Decimal(1).scaleb(-places)
    return str(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))


def cp(new: str, src: str) -> float:
    """Copy a robustness fact under a new key; return its unrounded value."""
    f = RF[src]
    OUT[new] = {"value": f["value"], "text": f["text"], "tier": f.get("tier", "P"),
                "source": f"robustness.facts.json:{src} ← {f['source']}"}
    return f["value"]


def derive(new: str, value, text: str, source: str, tier="P"):
    OUT[new] = {"value": value, "text": text, "tier": tier, "source": source}
    return value


def tok(key: str) -> str:
    assert key in OUT, key
    return "{{fact:x.%s.%s}}" % (ENTRY, key)


def V(key: str) -> float:
    return RF[key]["value"]


# ---------------------------------------------------------------- svg helpers

def f1(x):
    return f"{x:.1f}".rstrip("0").rstrip(".")


def svg(w, h, label, maxw, body):
    return (f'<svg viewBox="0 0 {w} {f1(h)}" role="img" aria-label="{H.escape(label)}" '
            f'style="width:100%;max-width:{maxw}px;height:auto;display:block;font-family:var(--sans)">\n'
            + "\n".join(body) + "\n</svg>")


def SB(s):
    """SVG subscript."""
    return f'<tspan dy="3" style="font-size:.72em">{s}</tspan><tspan dy="-3"></tspan>'


def text(x, y, s, cls="xch-tick", anchor="start", style=""):
    st = f' style="{style}"' if style else ""
    return f'<text x="{f1(x)}" y="{f1(y)}" class="{cls}" text-anchor="{anchor}"{st}>{s}</text>'


def line(x1, y1, x2, y2, cls="xch-grid", style=""):
    st = f' style="{style}"' if style else ""
    return f'<line x1="{f1(x1)}" y1="{f1(y1)}" x2="{f1(x2)}" y2="{f1(y2)}" class="{cls}"{st}/>'


def dot(x, y, colour, r=4.2, ring=False, title=None):
    t = f"<title>{H.escape(title)}</title>" if title else ""
    if ring:
        return (f'<g><circle cx="{f1(x)}" cy="{f1(y)}" r="{r + 3}" style="fill:none;stroke:{colour};stroke-width:1.6"/>'
                f'<circle cx="{f1(x)}" cy="{f1(y)}" r="{r}" style="fill:{colour}">{t}</circle></g>')
    return f'<circle cx="{f1(x)}" cy="{f1(y)}" r="{r}" style="fill:{colour}">{t}</circle>'


def path(points, style):
    return f'<path d="M{"L".join(f"{f1(x)},{f1(y)}" for x, y in points)}" style="fill:none;{style}"/>'


# ---------------------------------------------------------------- weightings

ARMS = ["knn15", "knn30", "knn10", "ea100", "sea150", "sea50", "sea15", "vmf5", "angular", "linear", "vmf20"]
LABEL = {"knn10": "10-NN", "knn15": "15-NN (default)", "knn30": "30-NN", "ea100": "entropic, perp. 100",
         "sea15": "SNEkhorn, perp. 15", "sea50": "SNEkhorn, perp. 50", "sea150": "SNEkhorn, perp. 150",
         "vmf5": "vMF, κ = 5", "vmf20": "vMF, κ = 20", "angular": "1 − arccos/π", "linear": "1 + cos"}
# The robustness entry's family colours (rob/smooth_figures.py FAMILY), so the two pages read alike.
FAMILY = {"knn10": "var(--fg)", "knn15": "var(--fg)", "knn30": "var(--fg)",
          "ea100": "var(--x-set-in32)", "sea15": "var(--x-set-in32)", "sea50": "var(--x-set-in32)",
          "sea150": "var(--x-set-in32)", "vmf5": "var(--accent)", "vmf20": "var(--accent)",
          "angular": "var(--x-set-c100)", "linear": "var(--x-set-c100)"}
FAMILY_KEY = [("var(--fg)", "k-NN graphs"), ("var(--x-set-in32)", "entropic and SNEkhorn"),
              ("var(--accent)", "vMF, e^(κ cos)"), ("var(--x-set-c100)", "1 − arccos/π and 1 + cos")]
SAME_MAP = ["knn15", "knn30", "knn10", "ea100", "sea150", "sea50", "sea15"]


def arm_label(a):
    s = LABEL[a]
    if s.startswith("e^{"):
        k = s[3:-1]
        return f'e<tspan dy="-5" style="font-size:9px">{k}</tspan><tspan dy="5"></tspan>'
    return H.escape(s)


def family_key_html():
    sw = "".join(f'<span><i style="display:inline-block;width:10px;height:10px;border-radius:50%;background:{c}"></i>{H.escape(t)}</span>'
                 for c, t in FAMILY_KEY)
    return f'<div class="x-key">{sw}<span><i style="display:inline-block;width:14px;height:14px;border-radius:50%;border:1.6px solid var(--fg);box-sizing:border-box"></i>default (cosine 15-NN)</span></div>'


def dotplot(rows, cols, label, *, row_label, colour, shipped=None, group_break=None, group_names=None, W=400, lw=104):
    """Rows × columns of dots. cols: list of dicts {title, sub, lo, hi, ticks, get(row)->value, refs:[(v, text)], band:(lo,hi,text)}."""
    n = len(cols)
    gap = 16
    cw = (W - lw - 16 - gap * (n - 1)) / n
    rh = 17
    top = 46
    b = []
    x0s = [lw + i * (cw + gap) for i in range(n)]
    for i, c in enumerate(cols):
        x0 = x0s[i]
        lines = c["title"] if isinstance(c["title"], list) else [c["title"]]
        for j, t in enumerate(lines):
            b.append(text(x0, 11 + j * 13, t if "<tspan" in t else H.escape(t), "xch-label"))
        if c.get("sub"):
            b.append(text(x0, 13 + len(lines) * 13 + (3 if any("<tspan" in t for t in lines) else 0), H.escape(c["sub"]), "xch-end"))
    nr = len(rows) + (1 if group_break else 0)
    bottom = top + nr * rh
    ship = set(shipped) if isinstance(shipped, tuple) else {shipped}
    for k, r in enumerate(rows):
        if r not in ship:
            continue
        kk = k + (1 if group_break and k >= group_break else 0)
        y = top + kk * rh + rh / 2
        b.append(f'<rect x="0" y="{f1(y - rh / 2)}" width="{W}" height="{rh}" style="fill:var(--fg);opacity:.06"/>')
    for i, c in enumerate(cols):
        x0 = x0s[i]
        X = (lambda v, x0=x0, c=c: x0 + (v - c["lo"]) / (c["hi"] - c["lo"]) * cw)
        if c.get("band"):
            lo, hi, _ = c["band"]
            b.append(f'<rect x="{f1(X(lo))}" y="{top - 4}" width="{f1(X(hi) - X(lo))}" height="{f1(bottom - top + 4)}" '
                     f'style="fill:var(--mute);opacity:.16"/>')
        for j, t in enumerate(c["ticks"]):
            b.append(line(X(t), top - 4, X(t), bottom, "xch-grid"))
            anc = "start" if j == 0 and i > 0 else "end" if j == len(c["ticks"]) - 1 and i < n - 1 else "middle"
            b.append(text(X(t) + (-3 if anc == "start" else 3 if anc == "end" else 0), bottom + 12, f"{t:g}", anchor=anc))
        for v, t in c.get("refs", []):
            b.append(line(X(v), top - 4, X(v), bottom, style="stroke:var(--mute);stroke-width:1.3;stroke-dasharray:4 3"))
        if c.get("band") and c["band"][2]:
            b.append(text(X(c["band"][1]) + 2, bottom + 25, H.escape(c["band"][2]), "xch-end"))
        for v, t in c.get("refs", []):
            if t:
                b.append(text(X(v), bottom + 25, H.escape(t), "xch-end", "end" if X(v) > W - 60 else "middle"))
    for k, r in enumerate(rows):
        kk = k + (1 if group_break and k >= group_break else 0)
        y = top + kk * rh + rh / 2
        b.append(f'<text x="{lw - 8}" y="{f1(y + 4)}" class="xch-end" text-anchor="end" style="fill:{colour(r)};font-weight:{600 if r in ship else 450}">{row_label(r)}</text>')
        for i, c in enumerate(cols):
            v = c["get"](r)
            if v is None:
                continue
            x = x0s[i] + (v - c["lo"]) / (c["hi"] - c["lo"]) * cw
            b.append(dot(x, y, colour(r), 4.0, ring=(r in ship), title=f"{c['title'] if isinstance(c['title'], str) else ' '.join(c['title'])}: {c.get('fmt', lambda v: rnd(v, 3))(v)}"))
    if group_break:
        y = top + group_break * rh + rh / 2
        b.append(line(4, y, W - 4, y, style="stroke:var(--mute);stroke-width:1;stroke-dasharray:2 3"))
        if group_names:
            b.append(text(4, y - 3 - rh / 2 + 1, "", "xch-end"))
    H_ = bottom + (32 if any(c.get("refs") or c.get("band") for c in cols) else 18)
    return svg(W, H_, label, 600, b)


def fig_same_map():
    for a in ARMS:
        for m in ("map_knn15", "pca_unit_independent", "recall15", "split16", "seed_calibrated",
                  "split_ari_calibrated", "seed_ari_calibrated", "chi2_frac", "effective_neighbors"):
            cp(f"aff.{a}.{m}", f"smooth.fresh.{a}.{m}")
    cp("aff.pca.recall15", "smooth.fresh.literal.pca_unit_recall15")
    cp("aff.pca.split16", "smooth.fresh.literal.pca_unit_split_overlap")
    others = [V(f"smooth.fresh.{a}.map_knn15") for a in SAME_MAP if a != "knn15"]
    src = "min/max over kNN 10, kNN 30, entropic P 100, SNEkhorn P 15/50/150 of smooth.fresh.<arm>.map_knn15"
    derive("same.min", min(others), rnd(min(others), 2), src)
    derive("same.max", max(others), rnd(max(others), 2), src)
    sm = [V(f"smooth.fresh.{a}.map_knn15") for a in ("vmf5", "vmf20", "angular", "linear")]
    src = "min/max over vMF 5, vMF 20, angular, 1 + cos of smooth.fresh.<arm>.map_knn15"
    derive("smooth.min", min(sm), rnd(min(sm), 2), src)
    derive("smooth.max", max(sm), rnd(max(sm), 2), src)
    sp = [V(f"smooth.fresh.{a}.split16") for a in ("sea15", "sea50", "sea150")]
    src = "min/max over SNEkhorn perplexity 15, 50, 150 of smooth.fresh.<arm>.split16"
    derive("sne.split.min", min(sp), rnd(min(sp), 2), src)
    derive("sne.split.max", max(sp), rnd(max(sp), 2), src)
    g = lambda m: (lambda a: V(f"smooth.fresh.{a}.{m}"))
    cols = [
        dict(title=["Overlap", "with 15-NN"], sub="1 = same", lo=0, hi=1, ticks=[0, .5, 1], get=g("map_knn15")),
        dict(title=["Overlap", "with PCA"], sub="1 = PCA’s", lo=0, hi=1, ticks=[0, .5, 1], get=g("pca_unit_independent")),
        dict(title=["15-NN recall"], sub="share kept", lo=0, hi=.4, ticks=[0, .2, .4], get=g("recall15"),
             refs=[(V("smooth.fresh.literal.pca_unit_recall15"), "PCA")], fmt=lambda v: rnd(v, 3)),
    ]
    label = ("Dot plot, one row per affinity, eleven rows, on fresh images with two ResNet-20 seeds. "
             "Column 1: subspace overlap of the map's 16 modes with the default 15-NN map. The top seven rows (10-, 15-, 30-NN, entropic, "
             "three SNEkhorn) all sit at about 0.8 or above; the four smooth kernels (vMF, 1 - arccos/pi, 1 + cos) sit far lower. Column 2: overlap of each "
             "layer's modes with that layer's principal components; the smooth kernels other than vMF kappa 20 sit further right. "
             "Column 3, 15-NN recall: share of each image's 15 nearest activation neighbours that stay among its 15 nearest in the map; the top "
             "seven keep more than the smooth kernels; a dashed line marks PCA's own 16 components.")
    return dotplot(ARMS, cols, label, row_label=arm_label, colour=lambda a: FAMILY[a], shipped="knn15", group_break=7, lw=140)


def fig_scores():
    v = min(V(f"smooth.fresh.{a}.seed_calibrated") for a in ARMS)
    derive("seedcal.min", v, rnd(v, 2), "min over the eleven arms of smooth.fresh.<arm>.seed_calibrated")
    g = lambda m: (lambda a: V(f"smooth.fresh.{a}.{m}"))
    cols = [
        dict(title=["Map", "split-half"], sub="overlap", lo=.6, hi=1, ticks=[.6, .8, 1], get=g("split16"),
             refs=[(V("smooth.fresh.literal.pca_unit_split_overlap"), "PCA")]),
        dict(title=["Map", "2 seeds"], sub="cos, calib.", lo=.8, hi=1, ticks=[.8, 1], get=g("seed_calibrated")),
        dict(title=["Clusters", "split-half"], sub="ARI, calib.", lo=0, hi=1, ticks=[0, .5, 1], get=g("split_ari_calibrated")),
        dict(title=["Clusters", "2 seeds"], sub="ARI, calib.", lo=0, hi=1, ticks=[0, .5, 1], get=g("seed_ari_calibrated")),
    ]
    label = ("Dot plot with the same eleven rows. Columns: split-half reproducibility of the map, seed agreement after one "
             "rotation (calibrated), cluster agreement between halves and between seeds (adjusted Rand index above within-class "
             "shuffles, rescaled). vMF kappa 5, 1 - arccos/pi and 1 + cos lead on split-half; seed agreement is high "
             "for every row; cluster agreement between seeds scatters, and the three SNEkhorn rows differ from one another "
             "by as much as the families do.")
    return dotplot(ARMS, cols, label, row_label=arm_label, colour=lambda a: FAMILY[a], shipped="knn15", group_break=7, lw=140)


# ---------------------------------------------------------------- seeds vs controls, alignment ladder

def fig_controls():
    rows = ["default", "sites", "links"]
    names = {"default": "as built", "sites": "layer order permuted", "links": "coupling edges randomised"}
    for r in rows:
        for m in ("rotation_cosine", "rotation_displacement", "fractional_overlap"):
            cp(f"ctl.{r}.{m}", f"pair.knn15.{r}.{m}")
    cp("ctl.within.pos", "pair.knn15.default.within_class.rotation_cosine.threshold95")
    cp("ctl.within.move", "pair.knn15.default.within_class.rotation_displacement.threshold95")
    cp("ctl.free.pos", "pair.knn15.default.free.rotation_cosine.threshold95")
    cp("ctl.draws", "pair.knn15.default.design.draws")
    cp("ctl.ntest", "pair.knn15.default.design.n_test")
    g = lambda m: (lambda r: V(f"pair.knn15.{r}.{m}"))
    cols = [
        dict(title=["Positions", f"Φ{SB('A')} vs Φ{SB('B')} Q"], sub="cosine", lo=0, hi=1, ticks=[0, .5, 1], get=g("rotation_cosine"),
             band=(0, V("pair.knn15.default.within_class.rotation_cosine.threshold95"), "")),
        dict(title=["Displacements", "Φ(ℓ+1) − Φ(ℓ)"], sub="cosine", lo=0, hi=1, ticks=[0, .5, 1], get=g("rotation_displacement"),
             band=(0, V("pair.knn15.default.within_class.rotation_displacement.threshold95"), "")),
    ]
    label = ("Two seeds of ResNet-20, default 15-NN map, compared after one rotation Q. Columns: cosine of positions and of "
             "displacements between consecutive layers. Rows: the map as built, the map rebuilt with layers in permuted order, "
             "and with each image coupled to a random image at the next layer. Grey band: 95% of scores under the "
             "within-class permutation null. As built, both scores are far outside the band; "
             "both controls fall to or below it.")
    return dotplot(rows, cols, label, row_label=lambda r: H.escape(names[r]),
                   colour=lambda r: "var(--fg)" if r == "default" else "var(--mute)", shipped="default", lw=180)


LADDER = [("rotation", "1 · one rotation Q"), ("scale", "2 · + scale per layer"), ("site_rotation", "3 · rotation per layer"),
          ("site_linear", "4 · linear map per layer")]


def fig_ladder():
    for r, _ in LADDER:
        cp(f"lad.seed.{r}", f"pair.knn15.default.{r}_cosine")
        cp(f"lad.vgg.{r}", f"fig.ladder.v16s0.{r}_cosine")
    cols = [dict(title=["Positions agree"], sub="cosine on held-out images", lo=.7, hi=1, ticks=[.7, .8, .9, 1],
                 get=lambda r: None)]
    # two series on one column: draw by hand on top of dotplot's frame
    W, lw = 400, 150
    cw = W - lw - 40
    rh = 22
    top = 52
    b = [text(lw, 11, f"cos(Φ{SB('A')}, fitted Φ{SB('B')})", "xch-label"), text(lw, 29, "held-out images", "xch-end")]
    X = lambda v: lw + (v - .7) / .3 * cw
    bottom = top + len(LADDER) * rh
    for t in (.7, .8, .9, 1):
        b.append(line(X(t), top - 4, X(t), bottom, "xch-grid"))
        b.append(text(X(t), bottom + 12, f"{t:g}", anchor="middle"))
    series = [("seed", "pair.knn15.default.{}_cosine", "var(--fg)", "second seed"),
              ("vgg", "fig.ladder.v16s0.{}_cosine", "var(--x-set-veh)", "VGG-16")]
    b.append(f'<rect x="0" y="{top}" width="{W}" height="{rh}" style="fill:var(--fg);opacity:.06"/>')
    for k, (r, name) in enumerate(LADDER):
        y = top + k * rh + rh / 2
        b.append(text(lw - 8, y + 4, H.escape(name), "xch-end", "end", "fill:var(--fg)" + (";font-weight:600" if k == 0 else "")))
        for _, key, col, _ in series:
            b.append(dot(X(V(key.format(r))), y, col, 4.2, ring=(k == 0)))
    for _, key, col, name in series:
        x = X(V(key.format(LADDER[0][0])))
        b.append(text(x, top - 6, H.escape(name), "xch-end", "end" if x > W - 60 else "middle", f"fill:{col};font-weight:600"))
    label = ("Alignment ladder for the default map. Rows from one shared rotation (default) to a separate linear map per layer. "
             f"Black dots: two ResNet-20 seeds, {rnd(V('pair.knn15.default.rotation_cosine'), 3)} rising to "
             f"{rnd(V('pair.knn15.default.site_linear_cosine'), 3)}. Pink dots: ResNet-20 against VGG-16, "
             f"{rnd(V('fig.ladder.v16s0.rotation_cosine'), 3)} rising to {rnd(V('fig.ladder.v16s0.site_linear_cosine'), 3)}.")
    return svg(W, bottom + 20, label, 600, b)


# ---------------------------------------------------------------- coupling

TIES = [("t0_015625", 1 / 64, "1/64"), ("t0_0625", 1 / 16, "1/16"), ("t0_25", 1 / 4, "1/4"), ("t1", 1, "1"),
        ("t4", 4, "4"), ("t16", 16, "16"), ("t64", 64, "64")]


def fig_coupling():
    for k, _, _ in TIES:
        cp(f"tie.{k}.overlap", f"coupling.seed.{k}.overlap")
        cp(f"tie.{k}.cosine", f"coupling.seed.{k}.cosine")
    cp("tie.separate.overlap", "coupling.seed.tseparate.overlap")
    cp("tie.average.overlap", "coupling.seed.taverage.overlap")
    W, x0, x1 = 400, 40, 280
    top, bot = 22, 172
    X = lambda t: x0 + (math.log2(t) + 6) / 12 * (x1 - x0)
    Y = lambda v: bot - (v - .4) / .6 * (bot - top)
    b = [text(x0, 12, "Subspace overlap, seed 1 vs seed 2", "xch-label")]
    for v in (.4, .6, .8, 1):
        b.append(line(x0, Y(v), W - 8, Y(v), "xch-grid"))
        if v > .4:
            b.append(text(x0 - 5, Y(v) + 4, f"{v:g}", anchor="end"))
    for _, t, s in TIES:
        b.append(text(X(t), bot + 14, s, anchor="middle", style="font-weight:600" if t == 1 else ""))
    b.append(text((x0 + x1) / 2, bot + 30, "coupling t / t* (log scale; t* = default)", "xch-axis", "middle"))
    pts = [(X(t), Y(V(f"coupling.seed.{k}.overlap"))) for k, t, _ in TIES]
    b.append(path(pts, "stroke:var(--fg);stroke-width:2"))
    for (k, t, _), (px, py) in zip(TIES, pts):
        b.append(dot(px, py, "var(--fg)", 3.6, ring=(t == 1), title=f"t = {t:g} t*: {RF[f'coupling.seed.{k}.overlap']['text']}"))
    xs = x1 + 40
    b.append(line(x1 + 22, top, x1 + 22, bot, style="stroke:var(--line);stroke-width:1"))
    for k, (key, name) in enumerate((("coupling.seed.tseparate.overlap", "t = 0"), ("coupling.seed.taverage.overlap", "averaged"))):
        x = x1 + 42 + 50 * k
        b.append(dot(x, Y(V(key)), "var(--mute)", 3.6, title=f"{name}: {RF[key]['text']}"))
        b.append(text(x, Y(V(key)) - 9, name, "xch-end", "middle"))
    b.append(text(x1 + 67, bot + 14, "end points", "xch-end", "middle"))
    o = lambda k: rnd(V(f"coupling.seed.{k}.overlap"), 3)
    label = ("Line chart: subspace overlap between the two ResNet-20 seeds against the coupling t between each image and "
             f"itself at the next layer, from 1/64 to 64 times the default t*. Overlap rises from {o('t0_015625')} at 1/64 to "
             f"{o('t1')} at the default and {o('t4')} at 4 times, then falls to {o('t64')} at 64 times. Grey dots at right: "
             f"t = 0, {o('tseparate')}, and walks averaged over layers, {o('taverage')}.")
    return svg(W, bot + 36, label, 600, b)


# ---------------------------------------------------------------- K curves

NETS = ["c10_s1", "r56s0", "v16s0", "c100_s0", "svhn_s0", "rand_s0", "init_s0"]
NET_LABEL = {"c10_s1": "second seed", "r56s0": "ResNet-56", "v16s0": "VGG-16", "c100_s0": "CIFAR-100",
             "svhn_s0": "SVHN", "rand_s0": "shuffled labels", "init_s0": "untrained"}
NET_COLOUR = {"c10_s1": "var(--fg)", "r56s0": "var(--x-set-anim)", "v16s0": "var(--x-set-veh)",
              "c100_s0": "var(--x-set-c100)", "svhn_s0": "var(--x-set-svhn)", "rand_s0": "var(--mute)", "init_s0": "var(--mute)"}
KS = [4, 8, 16, 32, 64, 128, 256]


def fig_k():
    cp("k.monotone", "k.pair.monotone")
    cp("k.n", "k.pair.n")
    nm = OUT["k.n"]["value"] - OUT["k.monotone"]["value"]
    derive("k.nonmono", nm, str(nm), "k.n − k.monotone (robustness k.pair.n − k.pair.monotone)")
    W, x0, x1 = 400, 40, 290
    top, bot = 22, 200
    X = lambda k: x0 + (math.log2(k) - 2) / 6 * (x1 - x0)
    Y = lambda v: bot - v * (bot - top)
    b = [text(x0, 12, "Subspace overlap, ResNet-20 vs each network", "xch-label")]
    for v in (0, .5, 1):
        b.append(line(x0, Y(v), x1, Y(v), "xch-grid"))
        b.append(text(x0 - 5, Y(v) + 4, f"{v:g}", anchor="end"))
    for k in KS:
        b.append(text(X(k), bot + 14, str(k), anchor="middle", style="font-weight:600" if k == 16 else ""))
    b.append(text((x0 + x1) / 2, bot + 30, "K, number of modes compared (log scale)", "xch-axis", "middle"))
    ends = []
    for n in NETS:
        c = {int(k): v for k, v in RM["curves"][f"dev.knn15.{n}.default.pair"]["by_k"].items()}
        pts = [(X(k), Y(c[k]["overlap"])) for k in KS if k in c]
        dash = "stroke-dasharray:3 2;" if n in ("rand_s0", "init_s0") else ""
        b.append(path(pts, f"stroke:{NET_COLOUR[n]};stroke-width:{2.2 if n == 'c10_s1' else 1.4};{dash}"))
        ends.append([pts[-1][1], n])
    ch = {int(k): v for k, v in RM["curves"]["dev.knn15.c10_s1.default.pair"]["by_k"].items()}
    b.append(path([(X(k), Y(ch[k]["chance"])) for k in KS], "stroke:var(--mute);stroke-width:1.2;stroke-dasharray:6 3"))
    b.append(text(X(4) + 2, Y(ch[4]["chance"]) - 5, "chance", "xch-end"))
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 12)
    for y, n in ends:
        b.append(text(x1 + 6, y + 4, H.escape(NET_LABEL[n]), "xch-end", "start", f"fill:{NET_COLOUR[n]};font-weight:600"))
    label = ("Line chart: subspace overlap between the reference ResNet-20 and each of seven other networks, against the number of "
             "modes compared, 4 to 256 on a log scale, with chance dashed. Only the second seed's curve falls at every step; the "
             "other six rise somewhere along K. The trained networks stay well above chance at K = 256.")
    return svg(W, bot + 36, label, 600, b)


# ---------------------------------------------------------------- Michaud et al. baseline

def fig_michaud():
    for a in ("knn15", "vmf5"):
        cp(f"qdg.{a}.ari", f"qdg.dev.{a}.default.c10_s0.mean_ari")
        cp(f"qdg.{a}.jac", f"qdg.dev.{a}.default.c10_s0.mean_matched_jaccard")
        cp(f"qdg.{a}.thr", f"fig.qdg.{a}.within_class.threshold95")
        cp(f"qdg.{a}.cal", f"fig.qdg.{a}.within_class.calibrated")
    cp("qdg.images", "qdg.dev.knn15.default.c10_s0.images")
    rows = ["knn15", "vmf5"]
    W, lw = 400, 130
    cw = W - lw - 30
    rh = 26
    top = 34
    X = lambda v: lw + v / .5 * cw
    bottom = top + len(rows) * rh
    b = [text(lw, 11, "Agreement with Michaud et al.’s clusters", "xch-label"),
         text(lw, 25, "ARI, mean over layers", "xch-end")]
    for t in (0, .1, .2, .3, .4, .5):
        b.append(line(X(t), top - 4, X(t), bottom, "xch-grid"))
        b.append(text(X(t), bottom + 12, f"{t:g}", anchor="middle"))
    b.append(f'<rect x="0" y="{top}" width="{W}" height="{rh}" style="fill:var(--fg);opacity:.06"/>')
    for k, a in enumerate(rows):
        y = top + k * rh + rh / 2
        thr = V(f"fig.qdg.{a}.within_class.threshold95")
        b.append(f'<rect x="{f1(X(0))}" y="{f1(y - 7)}" width="{f1(X(thr) - X(0))}" height="14" style="fill:var(--mute);opacity:.2"/>')
        b.append(text(lw - 8, y + 4, arm_label(a), "xch-end", "end", f"fill:{FAMILY[a]};font-weight:{600 if a == 'knn15' else 450}"))
        b.append(dot(X(V(f"qdg.dev.{a}.default.c10_s0.mean_ari")), y, FAMILY[a], 4.2, ring=(a == "knn15")))
    b.append(text(X(0) + 2, bottom + 26, "grey: within-class null, 95%", "xch-end"))
    q = lambda a, k: rnd(V(f"qdg.dev.{a}.default.c10_s0.{k}" if k == "mean_ari" else f"fig.qdg.{a}.within_class.{k}"), 3)
    label = (f"Two rows. Default 15-NN: mean ARI {q('knn15', 'mean_ari')} against Michaud et al.'s clusters, with "
             f"within-class shuffles reaching {q('knn15', 'threshold95')}. vMF kappa 5: {q('vmf5', 'mean_ari')}, with "
             f"within-class shuffles reaching {q('vmf5', 'threshold95')}.")
    return svg(W, bottom + 32, label, 600, b)


# ---------------------------------------------------------------- SNEkhorn fits

def fig_sne():
    meth = [("torchdr64", "TorchDR, float64", "var(--x-set-c100)"), ("dual64", "direct dual solve", "var(--x-set-in32)"),
            ("ea_dual64", "direct, entropic start", "var(--x-set-c100c)")]
    tot = {}
    for m, _, _ in meth:
        parts = [f"sne.{a}.{m}" for a in ("sea15", "sea50", "sea150")]
        tot[m] = derive(f"sne.{m}", int(sum(V(p) for p in parts)), f"{int(sum(V(p) for p in parts)):,}",
                        "sum of " + ", ".join(f"robustness.facts.json:{p}" for p in parts))
    cp("sne.valid", "sne.valid")
    cp("sne.expected", "sne.expected")
    for m in ("torchdr64", "authors64", "dual64"):
        cp(f"sne.pilot.{m}.passed", f"sne.pilot.{m}.passed")
        cp(f"sne.pilot.{m}.tried", f"sne.pilot.{m}.tried")
    W, x0, x1 = 400, 4, 396
    n = V("sne.expected")
    b = [text(x0, 12, "Which solver produced each validated fit", "xch-label")]
    x = x0
    y = 22
    for m, name, col in meth:
        w = tot[m] / n * (x1 - x0)
        b.append(f'<rect x="{f1(x)}" y="{y}" width="{f1(max(w, 1.5))}" height="20" style="fill:{col}"><title>{name}: {tot[m]}</title></rect>')
        x += w
    # labels below, left to right
    lx = [x0, x0 + 120, x1]
    anchors = ["start", "middle", "end"]
    x = x0
    for i, (m, name, col) in enumerate(meth):
        w = tot[m] / n * (x1 - x0)
        cx = {0: x0, 1: x + w / 2, 2: x1}[i]
        b.append(text(cx, y + 36, f"{H.escape(name)}: {tok('sne.' + m)}", "xch-end", anchors[i], f"fill:{col};font-weight:600"))
        x += w
    label = (f"Stacked bar over {n} SNEkhorn fits at three perplexities, every one passing the checks: {tot['torchdr64']} "
             f"from TorchDR in float64, {tot['dual64']} from a direct dual solve, {tot['ea_dual64']} from a direct solve "
             "started at the entropic solution.")
    return svg(W, y + 44, label, 600, b)


# ---------------------------------------------------------------- audit grid (rob/audit_site.md)

def audit_facts():
    t = SRC_AUDIT.read_text()
    m = re.search(r"changes from \*\*([\d.]+)% to ([\d.]+)%\*\*", t)
    derive("audit.x3.before", float(m.group(1)), m.group(1) + "%", "rob/audit_site.md, Adversarial examples row", "S")
    derive("audit.x3.after", float(m.group(2)), m.group(2) + "%", "rob/audit_site.md, Adversarial examples row", "S")
    m = re.search(r"\*\*(\d+) of (\d+)\*\* rows", t)
    derive("audit.seba.changed", int(m.group(1)), m.group(1), "rob/audit_site.md, Sets row", "S")
    derive("audit.seba.rows", int(m.group(2)), m.group(2), "rob/audit_site.md, Sets row", "S")
    m = re.search(r"distance \*\*([\d.]+)\*\* here and \*\*(\d+)\*\*", t)
    derive("audit.spd.gram", float(m.group(1)), m.group(1), "rob/audit_site.md, Talk slides row", "S")
    derive("audit.spd.proj", int(m.group(2)), m.group(2), "rob/audit_site.md, Talk slides row", "S")
    m = re.search(r"same vector error scores \*\*([\d.]+) or ([\d.]+)\*\*", t)
    derive("audit.inv.a", float(m.group(1)), m.group(1), "rob/audit_site.md, Inversion row", "S")
    derive("audit.inv.b", float(m.group(2)), m.group(2), "rob/audit_site.md, Inversion row", "S")
    for needle in ("Training data, autoencoders and pretrained networks", "X1 archive", "Adversarial examples",
                   "Interpolated activations", "Inversion.", "Inversion decoders", "Sets across depth and training",
                   "Talk slides, language models and training monitor", "Viewer, method and primer",
                   "Shipped per-mode metadata"):
        assert needle in t, needle


AUDIT_ROWS = [
    # (page, link, status, what fails / what survives)
    ("Training data · autoencoder · pretrained networks", "#experiments/x-x1-data", "ok",
     "Headline agreements survive. Only the drawn axes’ orientation is a convention."),
    ("Adversarial examples", "#experiments/x-x3-adversarial", "ok",
     "Headline survives. Single-coordinate diagnostics in its data do not: top-two-image share of coordinate 16 goes "
     "{x3b} → {x3a} under one rotation."),
    ("Interpolated activations", "#experiments/x-x4-paths", "ok", "Survives: all distances use every coordinate."),
    ("Can the map be run backwards?", "#experiments/x-inv-back", "part",
     "Per-coordinate scores in the notes fail (one synthetic error scores {inva} or {invb} by axis choice); "
     "the patched output probability survives."),
    ("Inversion decoders", "#experiments/x-inv-back", "part",
     "Neighbour averages, kernel ridge and the linear trend survive; the length predictor and the MLP have no guarantee."),
    ("Groups of images (both pages)", "#experiments/x-sets-depth", "fail",
     "Cluster assignments from the sparse-basis method can change with the basis: {sc} of {sr} rows change in a toy "
     "(size on the real partitions not measured). k-means on the map’s coordinates does not."),
    ("Method page and shipped per-mode data", "#method", "fail",
     "The “mode 1” depth profile and every per-mode readout depend on the chosen eigenvectors; aggregate depth shares survive."),
    ("Viewer and Primer", "#primer", "part",
     "Aligned comparisons survive. With rotation off, or with the animation’s cubic interpolation, they do not."),
    ("Talk: “spectral projector distance”", "#talk", "warn",
     "Basis-free, but not a distance between projectors: {g} where the true projector distance is {p}."),
]
STATUS = {"ok": ("✓", "survives", "var(--x-set-in32)"), "part": ("~", "partly", "var(--x-set-c100c)"),
          "fail": ("✗", "depends on basis", "var(--accent)"), "warn": ("≠", "misnamed", "var(--x-set-c100)")}


def audit_grid():
    audit_facts()
    sub = dict(x3b=tok("audit.x3.before"), x3a=tok("audit.x3.after"), sc=tok("audit.seba.changed"),
               sr=tok("audit.seba.rows"), g=tok("audit.spd.gram"), p=tok("audit.spd.proj"),
               inva=tok("audit.inv.a"), invb=tok("audit.inv.b"))
    rows = []
    for page, link, st, what in AUDIT_ROWS:
        sym, word, col = STATUS[st]
        rows.append(f'<tr><td class="r10-st" style="color:{col}"><b aria-hidden="true">{sym}</b> {word}</td>'
                    f'<th scope="row"><a href="{link}">{H.escape(page)}</a></th><td>{H.escape(what).format(**sub) if "{" in what else H.escape(what)}</td></tr>')
    return ('<table class="r10-grid"><thead><tr><th>headline</th><th>page</th><th>detail</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table>")


# ---------------------------------------------------------------- CoherentModes audit (read only)

def cm_panel():
    t = SRC_CM.read_text()
    verdict = re.search(r"<h1[^>]*>(.*?)</h1>", t, re.S)
    verdict = re.sub(r"<[^>]+>", "", verdict.group(1)).strip() if verdict else None
    assert verdict and "measurements are careful" in verdict, "CoherentModes audit title changed"
    verdict = H.unescape(verdict).split(":", 1)[1].strip()
    heads = re.findall(r'<h3 id="r(\d)"[^>]*>(.*?)</h3>', t, re.S)
    if not heads:
        heads = re.findall(r'id="r(\d)"[^>]*>\s*<h\d[^>]*>(.*?)</h\d>', t, re.S)
    res = [(n, H.unescape(re.sub(r"<[^>]+>", "", h)).strip()) for n, h in heads]
    assert len(res) == 5, f"expected R1–R5, found {len(res)}"
    m = re.match(r"R1\..*keep ([\d.]+)–([\d.]+)% .*bound of ([\d.]+)%", res[0][1])
    for k, v in zip(("lo", "hi", "bound"), m.groups()):
        derive(f"cm.r1.{k}", float(v), v + "%", "CoherentModes/pages/audit-2026-12.html, heading R1", "S")
    short = [f"Four different 10-group summaries keep {tok('cm.r1.lo')}–{tok('cm.r1.hi')} of the information, bound {tok('cm.r1.bound')}",
             "Different networks pass through layers in a shared order",
             "On planted benchmarks: finds a weak repeated group; fails in three named cases",
             "Late-layer groups follow class, repeat across seeds, settle early in training",
             "Mode 1’s link to pixel statistics weakens with depth"]
    items = "".join(f"<li>{t}</li>" for t in short)
    steps = [("probe", "2,000 test images"), ("neighbours", "union cosine 15-NN graph"), ("walk", "Sinkhorn-balanced, lazy"),
             ("operator", "one per question"), ("modes", "store 32, report 2–16"), ("groups", "k-means, every image assigned")]
    pipe = "".join(f'<li><b>{H.escape(a)}</b><span>{H.escape(b)}</span></li>' for a, b in steps)
    return (f'<p class="r10-verdict">“{H.escape(verdict[0].upper() + verdict[1:])}.”</p>'
            f'<div class="r10-cm"><div><div class="x-figtitle">Five results worth building on</div><ol class="r10-res">{items}</ol></div>'
            f'<div><div class="x-figtitle">Proposed mainline</div><ol class="r10-pipe">{pipe}</ol></div></div>')


# ---------------------------------------------------------------- centroid patching (cg/results/pooled.json)

CG_POOLED = ROOT / "cg/results/pooled.json"
CG_SHA = "c254545ab9487ce3a040a19cdebd1a90428c69c0e2db8b1d268faddd3677ffe7"   # the pin in site/xsite/gen_cg.py
CG_FACTS = ROOT / "site/assets/x/cg-patching.facts.json"
CG_SITES = ("stem", *(f"b{i}" for i in range(1, 10)))                       # layer 1 = stem, layer k + 1 = b_k
CG_T = "32"
CG_LINES = [  # (method, label, colour, dash, width); panel A greys out the two not in CG_EMPH
    ("logit", "k-means on outputs", "var(--x-set-anim)", "4 3", 1.6),
    ("td_full_src", "all layers, assigned at ℓ", "var(--x-set-svhn)", "5 3", 1.6),
    ("sc_act", "Michaud et al. (adapted)", "var(--x-set-in32)", None, 1.6),
    ("persite", "layer ℓ’s own clusters", "var(--x-set-c100)", None, 1.8),
    ("td_pairs", "through-depth clusters", "var(--fg)", None, 2.6),
]


CG_EMPH = ("td_pairs", "persite", "logit")


def cg_cell(P, site, m, key):
    r = P[site][CG_T].get(m)
    return None if r is None else r["raw"].get(key)


def cg_cp(new, src):
    F = json.loads(CG_FACTS.read_text())
    f = F[src]
    OUT[new] = {"value": f["value"], "text": f["text"], "tier": f.get("tier", "P"),
                "source": f"cg-patching.facts.json:{src} ← {f['source']}"}


def cg_fact(new, P, site, m, key, digits, *, field="mean", pct=False):
    v = cg_cell(P, site, m, key)[field]
    t = (rnd(v * 100, digits) + "%") if pct else rnd(v, digits)
    derive(new, v, t.replace("-", "−"), f"cg/results/pooled.json:pooled[{site}][{CG_T}][{m}].raw.{key}.{field}")


LABEL_A = ("Line chart, layer 1 to 10, two ResNet-20 seeds by two image splits, about 32 clusters: y, the natural log of "
           "the output KL divergence when each image's activation is replaced by its cluster's mean, over that when it is "
           "moved as far toward a random set of the same size; below zero the cluster mean changes the output less. All "
           "clusterings sit near or above zero at layers 1 to 3 and fall well below it from layer 5, with k-means on the "
           "outputs lowest. Grey band: range of the through-depth clusters over replicates.")


def fig_cg():
    raw = CG_POOLED.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == CG_SHA, "cg/results/pooled.json changed; update CG_SHA deliberately"
    PINS["cg/results/pooled.json"] = CG_SHA
    PINS["site/assets/x/cg-patching.facts.json"] = sha(CG_FACTS)
    P = json.loads(raw)["pooled"]
    for k in ("disp.lo", "disp.hi", "rep.n"):
        cg_cp(f"cg.{k}", k)
    for m, _, _, _, _ in CG_LINES:
        cg_fact(f"cg.l9.{m}", P, "b8", m, "vs_rand", 2)
    for m in ("td_pairs", "persite", "rand"):
        cg_fact(f"cg.kept.l9.{m}", P, "b8", m, "kept_a1", 0, pct=True)
    W, x0, x1 = 440, 40, 214
    X = lambda l: x0 + (l - 1) / 9 * (x1 - x0)
    b = []
    # panel A: against random sets
    ta, ba = 52, 222
    lo, hi = -5.6, 2.2
    Y = lambda v: ta + (hi - v) / (hi - lo) * (ba - ta)
    b.append(text(x0, 13, f"y = ln(D{SB('C')} / D{SB('R')}) at each layer", "xch-label"))
    b.append(text(x0, 31, "below 0: the cluster mean changes the output less", "xch-end"))
    b.append(f'<rect x="{f1(X(4.5))}" y="{ta}" width="{f1(X(10) + 6 - X(4.5))}" height="{f1(ba - ta)}" style="fill:var(--x-set-in32);opacity:.08"/>')
    for i, s_ in enumerate(("every activation", "clustering below 0,", f"in all {tok('cg.rep.n')} replicates")):
        b.append(text(X(4.5) + 4, ta + 13 + 12 * i, s_, "xch-end", style="fill:var(--x-set-in32)"))
    for v in (-4, -2, 0):
        b.append(line(x0, Y(v), x1 + 6, Y(v), "xch-grid"))
        b.append(text(x0 - 5, Y(v) + 4, f"{v:g}".replace("-", "−"), anchor="end"))
    b.append(line(x0, Y(0), x1 + 6, Y(0), style="stroke:var(--mute);stroke-width:1.4;stroke-dasharray:6 3"))
    b.append(text(x1 + 10, Y(0) + 4, "random sets = 0", "xch-end", "start"))
    b.append(text(8, Y(-5.2), "smaller ↓", "xch-end", "start"))
    # replicate band for through-depth
    td = [(l, cg_cell(P, s, "td_pairs", "vs_rand")) for l, s in enumerate(CG_SITES, 1)]
    td = [(l, r) for l, r in td if r]
    band = [(X(l), Y(r["min"])) for l, r in td] + [(X(l), Y(r["max"])) for l, r in reversed(td)]
    b.append(f'<path d="M{"L".join(f"{f1(x)},{f1(y)}" for x, y in band)}Z" style="fill:var(--fg);opacity:.12"/>')
    # muted series first (underneath), then the three emphasised ones; legend at the right with layer-9 values
    order = [c for c in CG_LINES if c[0] not in CG_EMPH] + [c for c in CG_LINES if c[0] in CG_EMPH][::-1]
    for m, name, col, dash, w in order:
        pts = [(l, cg_cell(P, s, m, "vs_rand")) for l, s in enumerate(CG_SITES, 1)]
        pts = [(X(l), Y(r["mean"])) for l, r in pts if r]
        emph = m in CG_EMPH
        st = (f"stroke:{col};stroke-width:{w}" if emph else "stroke:var(--mute);stroke-width:1.1;opacity:.6") + (
            f";stroke-dasharray:{dash}" if dash else "")
        b.append(path(pts, st))
        if m == "td_pairs":
            for (l, r), (px, py) in zip(td, pts):
                b.append(dot(px, py, col, 2.6, ring=True, title=f"through-depth, layer {l}: {rnd(r['mean'], 2)}".replace("-", "−")))
    lx, ly = x1 + 14, Y(0) + 26
    b.append(text(lx, ly, "y at layer 9", "xch-end", "start", "font-weight:700"))
    rows = [c for c in CG_LINES if c[0] in CG_EMPH][::-1] + [c for c in CG_LINES if c[0] not in CG_EMPH][::-1]
    for i, (m, name, col, dash, w) in enumerate(rows):
        yy = ly + 18 + i * 17 + (6 if m not in CG_EMPH else 0)
        emph = m in CG_EMPH
        sc = col if emph else "var(--mute)"
        st = f"stroke:{sc};stroke-width:{max(w, 1.6) if emph else 1.2}" + (f";stroke-dasharray:{dash}" if dash else "")
        b.append(line(lx, yy - 4, lx + 16, yy - 4, "", st))
        b.append(text(lx + 21, yy, f"{tok('cg.l9.' + m)}", "xch-end", "start",
                      f"fill:{sc};font-weight:{700 if emph else 400}"))
        b.append(text(lx + 61, yy, H.escape(name.replace("assigned at ℓ", "at ℓ")), "xch-end", "start",
                      f"fill:{sc};font-weight:{600 if emph else 400}"))
    for l in range(1, 11):
        b.append(text(X(l), ba + 14, str(l), anchor="middle"))
    b.append(text((x0 + x1) / 2, ba + 30, "layer ℓ (1 = stem, 10 = last block)", "xch-axis", "middle"))
    A = svg(W, ba + 36, LABEL_A, 600, b)
    b = []
    # panel B: against through-depth
    tb, bb = ba + 70, ba + 70 + 110
    lo2, hi2 = -1.4, 0.6
    Y2 = lambda v: tb + (hi2 - v) / (hi2 - lo2) * (bb - tb)
    b.append(text(x0, ba + 42, "Same y, relative to the through-depth clusters", "xch-label"))
    b.append(text(x0, ba + 56, "below 0: smaller output change than through-depth", "xch-end"))
    for v in (-1, 0, .5):
        b.append(line(x0, Y2(v), x1 + 6, Y2(v), "xch-grid"))
        b.append(text(x0 - 5, Y2(v) + 4, f"{v:g}".replace("-", "−"), anchor="end"))
    b.append(line(X(2), Y2(0), x1 + 6, Y2(0), style="stroke:var(--fg);stroke-width:2.6"))
    for l in range(2, 11):
        b.append(dot(X(l), Y2(0), "var(--fg)", 2.6, ring=True))
    ends = []
    for m, name, col, dash, w in CG_LINES:
        if m in ("td_pairs", "logit"):
            continue
        pts = [(l, cg_cell(P, s, m, "vs_ref")) for l, s in enumerate(CG_SITES, 1) if l >= 2]
        pts = [(X(l), Y2(r["mean"])) for l, r in pts if r]
        st = f"stroke:{col};stroke-width:{w}" + (f";stroke-dasharray:{dash}" if dash else "")
        b.append(path(pts, st))
    for l in range(1, 11):
        b.append(text(X(l), bb + 14, str(l), anchor="middle"))
    b.append(text((x0 + x1) / 2, bb + 30, "layer (1 = stem, 10 = last block)", "xch-axis", "middle"))
    b.append(text(x1 + 10, Y2(0) + 4, "through-depth", "xch-end", "start", "fill:var(--fg);font-weight:700"))
    b.append(text(x1 + 10, Y2(0) + 18, "= 0", "xch-end", "start"))
    for i, (m, name, col, dash, w) in enumerate(c for c in CG_LINES if c[0] not in ("td_pairs", "logit")):
        yy = Y2(0) + 40 + i * 16
        st = f"stroke:{col};stroke-width:{w}" + (f";stroke-dasharray:{dash}" if dash else "")
        b.append(line(x1 + 10, yy - 4, x1 + 26, yy - 4, "", st))
        b.append(text(x1 + 31, yy, H.escape(name), "xch-end", "start", f"fill:{col};font-weight:600"))
    label = ("Line chart, layers 2 to 10: the same log KL ratio measured relative to the through-depth clusters instead "
             "of random sets; below zero is a smaller output change than through-depth. The means for the layer's own clusters "
             "and for the all-layer clusters assigned at the layer are mostly slightly below zero, furthest at layer 9; the "
             "adapted Michaud clustering crosses zero.")
    off = ba + 30
    B = svg(W, bb + 36 - off, label, 600, [f'<g transform="translate(0,{-off})">'] + b + ["</g>"])
    return A, B

CARRY_ROWS = [  # (fact name in cg-patching.facts.json, row label, colour); through-depth rows are ringed
    ("a2", "through-depth (pairwise)", "var(--fg)"),
    ("a1", "through-depth (path)", "var(--fg)"),
    ("pca", "PCA of the path", "var(--x-set-svhn)"),
    ("walk", "averaged walk", "var(--x-set-svhn)"),
    ("l9", "layer 9, carried", "var(--x-set-c100)"),
    ("l10", "layer 10, carried", "var(--x-set-c100)"),
    ("logit", "k-means on outputs", "var(--mute)"),
]


def fig_carry():
    for k in ("32", "10"):
        for n, _, _ in CARRY_ROWS:
            for f in ("mean", "worst"):
                cg_cp(f"cg.carry.k{k}.{n}.{f}", f"carry.k{k}.{n}.{f}")
        for n in ("a1", "a2"):
            cg_cp(f"cg.carry.k{k}.{n}.worse", f"carry.k{k}.{n}.worse")
    cg_cp("cg.carry.rep.n", "carry.rep.n")
    # the caption says both through-depth partitions are worse on both summaries in every replicate, at 32 and 10
    assert all(OUT[f"cg.carry.k{k}.{n}.worse"]["value"] == OUT["cg.carry.rep.n"]["value"] for k in ("32", "10") for n in ("a1", "a2"))
    v = lambda n, f: OUT[f"cg.carry.k32.{n}.{f}"]["value"]
    lab = {n: l for n, l, _ in CARRY_ROWS}
    col = {n: c for n, _, c in CARRY_ROWS}
    cols = [
        dict(title="Mean over layers", sub="z, layers 2–10", lo=-1.0, hi=0.3, ticks=[-1, -.5, 0],
             get=lambda n: v(n, "mean"), refs=[(0, "")], fmt=lambda x: rnd(x, 2)),
        dict(title="Worst layer", sub="z, max over layers", lo=-0.5, hi=2.5, ticks=[0, 1, 2],
             get=lambda n: v(n, "worst"), refs=[(0, "layer’s own = 0")], fmt=lambda x: rnd(x, 2)),
    ]
    rows = [n for n, _, _ in CARRY_ROWS]
    mn = lambda x: rnd(x, 2).replace("-", "−")
    desc = "; ".join(f"{lab[n]} {mn(v(n, 'mean'))} and {mn(v(n, 'worst'))}" for n in rows)
    label = ("Dot plot, one row per partition used unchanged at every layer from 2 to 10, target 32 clusters, mean of 4 "
             "replicates. z is ln of the output KL divergence over that of the layer's own clusters at equal distance; below 0 "
             f"the carried partition changes the output less. Mean and worst-layer z: {desc}.")
    return dotplot(rows, cols, label, row_label=lambda n: H.escape(lab[n]), colour=lambda n: col[n],
                   shipped=("a2", "a1"), group_break=4, lw=172)



# ---------------------------------------------------------------- page assembly

def map_cards():
    t = tok
    return [
        dict(step=0, status="none", q="Another probe set: ImageNet, upscaled", a="Not run this round"),
        dict(step=1, status="held", href="#experiments/r10-same", q="k-NN with 10 or 30 neighbours; SNEkhorn",
             a="Same subspace as 15-NN", n=f"overlap {t('same.min')}–{t('same.max')}"),
        dict(step=1, status="mixed", href="#experiments/r10-same", q="vMF and 1 − arccos/π kernels",
             a="A different subspace, nearer PCA", n=f"overlap {t('smooth.min')}–{t('smooth.max')}"),
        dict(step=1, status="mixed", href="#experiments/r10-scores", q="SNEkhorn as the default?",
             a="No affinity wins every measure",
             n=f"split-half: SNEkhorn {t('sne.split.min')}–{t('sne.split.max')}, 15-NN {t('aff.knn15.split16')}"),
        dict(step=2, status="mixed", href="#experiments/r10-basis", q="Measure eigenspaces, not eigenvectors",
             a="Overlap is basis-free; some site readouts are not"),
        dict(step=2, status="mixed", href="#experiments/r10-k", q="Much larger K; monotone in K?",
             a=f"Not monotone: {t('k.nonmono')} of {t('k.n')} pairs"),
        dict(step=3, status="held", href="#experiments/r10-coupling", q="Other coupling strengths t",
             a="Default t* sits near the peak",
             n=f"overlap {t('tie.t1.overlap')} at t*, {t('tie.separate.overlap')} at t = 0"),
        dict(step=4, status="mixed", href="#experiments/r10-michaud", q="Michaud et al.’s spectral clustering",
             a="Weak agreement, above the null", n=f"ARI {t('qdg.knn15.ari')}; null {t('qdg.knn15.thr')}"),
        dict(step=4, status="held", href="#experiments/r10-cg", q="Replace a cluster’s points by its centroid",
             a="Output changes less than for random sets, from layer 5", n=f"y = {t('cg.l9.td_pairs')} at layer 9"),
        dict(step=4, status="mixed", href="#experiments/r10-carry", q="One partition at every layer?",
             a="Layer 10’s clusters beat the through-depth ones",
             n=f"mean z {t('cg.carry.k32.l10.mean')} vs {t('cg.carry.k32.a2.mean')}"),
        dict(step=5, status="held", href="#experiments/r10-ladder", q="No Procrustes; minimal rescaling",
             a="Overlap needs no alignment; one rotation is enough for seeds",
             n=f"{t('ctl.default.fractional_overlap')} unaligned; {t('lad.seed.rotation')} after Q"),
        dict(step=5, status="held", href="#experiments/r10-controls", q="Calibrated nulls (Gröger et al.)",
             a="Seeds far above the within-class null",
             n=f"{t('ctl.default.rotation_displacement')} vs null {t('ctl.within.move')}"),
    ]


def blocks():
    d = {
        "same-key": family_key_html(),
        "same-map": fig_same_map(),
        "scores": fig_scores(),
        "controls": fig_controls(),
        "ladder": fig_ladder(),
        "coupling": fig_coupling(),
        "k": fig_k(),
        "michaud": fig_michaud(),
        "sne": fig_sne(),
        "audit": audit_grid(),
        "cm": cm_panel(),
        "cg": (cg := fig_cg())[0],
        "cg-b": cg[1],
        "carry": fig_carry(),
    }
    d.update({
        "map": RS.qmap(map_cards()),
        "s-overlap": RS.sch_overlap(),
        "s-basis": RS.sch_basis(),
        "s-aff": RS.sch_affinity(),
        "s-split": RS.sch_split(),
        "s-k": RS.sch_k(),
        "s-coup": RS.sch_coupling(),
        "s-ari": RS.sch_ari(),
        "s-cent": RS.sch_centroid(),
        "s-carry": RS.sch_carry(),
        "s-ladder": RS.sch_ladder(tok("ctl.default.fractional_overlap")),
        "s-null": RS.sch_null(),
    })
    return d


def fill(page: str, blocks: dict) -> str:
    for name, body in blocks.items():
        pat = re.compile(rf"(<!-- gen:{re.escape(name)} -->)(.*?)(<!-- /gen:{re.escape(name)} -->)", re.S)
        assert pat.search(page), f"missing gen block {name}"
        page = pat.sub(lambda m: m.group(1) + "\n" + body + "\n" + m.group(3), page)
    return page


def card():
    return {"card": {
        "answer": "k-NN, entropic and SNEkhorn affinities give the same subspace; vMF and 1 − arccos/π kernels give a different "
                  "one, and no affinity wins every measure. Two seeds agree far above the within-class null; per-mode "
                  "readouts depend on the chosen eigenvectors.",
        "numbers": [f"{tok('same.min')}–{tok('same.max')} subspace overlap of k-NN, entropic and SNEkhorn maps with the default 15-NN map",
                    f"{tok('ctl.default.rotation_displacement')} cosine of two seeds’ displacements between layers; within-class null reaches {tok('ctl.within.move')}",
                    f"{tok('k.monotone')} of {tok('k.n')} network pairs: overlap monotone in K",
                    f"{tok('sne.valid')} of {tok('sne.expected')} SNEkhorn fits validated"],
        "thumb": f"assets/fig/x_{ENTRY}_thumb.webp",
    }, "pins": PINS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    load()
    bl = blocks()
    page = fill(PAGE.read_text(), bl)
    used = set(re.findall(r"\{\{fact:x\.%s\.([^}]+)\}\}" % re.escape(ENTRY), page + json.dumps(card())))
    missing = used - set(OUT)
    assert not missing, f"tokens without facts: {sorted(missing)}"
    facts = json.dumps(dict(sorted(OUT.items())), indent=1, ensure_ascii=False) + "\n"
    cardj = json.dumps(card(), indent=1, ensure_ascii=False) + "\n"
    outs = [(PAGE, page), (OUT_FACTS, facts), (OUT_CARD, cardj)]
    if a.check:
        bad = [str(p) for p, s in outs if not p.exists() or p.read_text() != s]
        if bad:
            sys.exit("out of date: " + ", ".join(bad))
        print("up to date")
        return
    for p, s in outs:
        p.write_text(s)
    print(f"wrote {len(OUT)} facts, {len(bl)} blocks; tokens used {len(used)}")


if __name__ == "__main__":
    main()
