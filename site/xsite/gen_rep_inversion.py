"""Report `inversion`: can embedding coordinates be mapped back to activations?

Replaces the long page `inv-back` (it stays on disk as the audited source and the archive).  Every number is copied from
`site/assets/x/inv-back.facts.json`, read from the saved payload `site/assets/x/inv-back.json`, or read from the data embedded
in two archived notebooks (`invert/pages/invert.html`, `invert/pages_ddm/ddm.html`); nothing is typed here.  The two notebooks
are git-ignored, so the values taken from them are kept in the card payload under `archive` with the files' SHA-256: when the
notebooks are present they are re-read, when they are absent the kept values are used.

    uv run python site/xsite/gen_rep_inversion.py            # writes the fragment, the facts and the card
    uv run python site/xsite/gen_rep_inversion.py --check    # exit 1 if any of the three is out of date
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
from rep import COL, L, T, f1  # noqa: E402

ROOT = rep.ROOT
ENTRY, PRE = "inversion", "ri"
TITLE = "Can embedding coordinates be mapped back to activations?"
PAGE = ROOT / f"site/content/experiments/{ENTRY}.html"
OUT_FACTS = ROOT / f"site/assets/x/{ENTRY}.facts.json"
OUT_CARD = ROOT / f"site/assets/x/{ENTRY}.json"
SRC_PAY = ROOT / "site/assets/x/inv-back.json"
GH = "https://github.com/CharlesR-W/DepthEmbedding/blob/talk-tab/"

# colours, one meaning each: orange (accent) = the 1-NN copy; olive = the 15-NN mean; blue = decoders fitted to the coordinates;
# --fg diamonds = references that see the target; grey dashed = mean ablation.  Open circles = own-layer coordinates.
NN1 = COL["default"]
MEAN = "var(--c-class-4)"
FIT = "var(--c-class-0)"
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
    return f'<tspan dy="3" style="font-size:.72em">{s}</tspan><tspan dy="-3">​</tspan>'


def sup(s):
    return f'<tspan dy="-5" style="font-size:.72em">{s}</tspan><tspan dy="5">​</tspan>'


def layer_of(site):
    """stem = layer 1, residual block k = layer k + 1."""
    return 1 if site == "stem" else int(site[1:]) + 1


WLAYERS = [layer_of(s) for s in WSITES]                   # 1, 5, 7, 10
LAYERS = list(range(1, 11))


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
wt = lambda rid, layer, field: F.t(way(rid, layer, field))        # text, for SVG
wk = lambda rid, layer, field: F.tok(way(rid, layer, field))      # token, for page HTML
ot = lambda k: F.t("range." + k)                             # ranges registered in derived(): text
ok_ = lambda k: F.tok("range." + k)                          # … token
on = lambda k: f'<span class="{PRE}-nb">{ok_(k)}</span>'


# ---------------------------------------------------------------- values from the two archived notebooks
# Both pages are git-ignored build outputs that carry their data as JSON in <script id="nb-data">.  `dec` is the decode run
# (every decoder at every site); `ddm` holds, in its block `fin`, the plain joint embedding (`joint|16`) and each layer's own
# embedding (`site|16`) on the 8,000-image probe: the control of this report.  (The rest of that page is the shelved
# double-diffusion-maps variant and is not read.)
ARCH = {"dec": "invert/pages/invert.html", "ddm": "invert/pages_ddm/ddm.html"}
SITES12 = ["stem"] + [f"b{i}" for i in range(1, 10)] + ["pool", "logits"]
P2, P8 = "P2__pr300__L12", "P8__pr400__L12"
FITS = ["krr", "linear", "gh", "lp", "lpz", "mlp"]            # decoders fitted on the probe images' coordinates
DECS = FITS + ["nn", "pca"]
DNAME = {"krr": "kernel ridge", "linear": "linear map", "gh": "geometric harmonics", "lp": "Laplacian pyramid",
         "lpz": "Laplacian pyramid, zero-diagonal stop", "mlp": "trained MLP", "nn": "15-NN mean",
         "pca": "rank-17 PCA of the true activation (uses the target)"}
EMB = {"joint": "joint|16", "own": "site|16"}


def _nb(path):
    m = re.search(r'<script[^>]*id="nb-data"[^>]*>(.*?)</script>', path.read_text(encoding="utf-8"), re.S)
    return json.loads(m.group(1))


def read_archive():
    """{file: {sha256, values: {key path: [mean per site]}}}: from the notebooks if they are here, else from the card payload."""
    paths = {k: ROOT / p for k, p in ARCH.items()}
    if not all(p.exists() for p in paths.values()):
        kept = json.loads(OUT_CARD.read_text()).get("archive") if OUT_CARD.exists() else None
        if not kept:
            sys.exit(f"{', '.join(ARCH.values())}: archived notebooks absent and no kept values in {OUT_CARD.name}")
        return kept
    means = lambda xs: [None if x is None else x[0] for x in xs]
    d = _nb(paths["dec"])
    assert d["meta"]["sites"] == SITES12
    v = {}
    for dec_ in DECS:
        for fld in ("cos_raw", "agree", "agree_on"):
            v[f"dec.{P2}.16.{dec_}.{fld}"] = means(d["dec"][P2]["16"][dec_][fld])
    for K in ("64", "256"):
        for dec_ in ("krr", "pca"):
            v[f"dec.{P2}.{K}.{dec_}.cos_raw"] = means(d["dec"][P2][K][dec_]["cos_raw"])
    for tag in (P2, P8):
        v[f"dec.{tag}.0.mean.agree"] = means(d["dec"][tag]["0"]["mean"]["agree"])
    v[f"dec.{P8}.16.nn.agree"] = means(d["dec"][P8]["16"]["nn"]["agree"])
    fin = _nb(paths["ddm"])["fin"]
    w = {}
    for emb in EMB.values():
        assert all(s in fin[emb] for s in SITES12)
        for dec_ in ("nn1", "nn15", "krr"):
            for fld in ("agree", "cos"):
                w[f"fin.{emb}.{dec_}.{fld}"] = [fin[emb][s][dec_][fld][0] for s in SITES12]
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    return {ARCH["dec"]: {"sha256": sha(paths["dec"]), "values": v}, ARCH["ddm"]: {"sha256": sha(paths["ddm"]), "values": w}}


AV = read_archive()
li = lambda layer: 10 if layer == "pooled" else int(layer) - 1          # layer → index in SITES12
ln = lambda layer: "pooled" if layer == "pooled" else f"l{layer}"


def araw(src, key, layer):
    return AV[ARCH[src]]["values"][key][li(layer)]


def afact(name, src, key, layer, pct):
    """Register one archived value as a fact; return the key."""
    v = araw(src, key, layer)
    a = AV[ARCH[src]]
    F.new(name, v, f"{v * 100:.0f}%" if pct else f"{v:.2f}",
          f"{ARCH[src]} (archived notebook, not tracked by git; sha256 {a['sha256'][:12]}): nb-data.{key}, site "
          f"{SITES12[li(layer)]}, mean over the held-out images; value kept in site/assets/x/{ENTRY}.json:archive")
    return name


DFLD = {"cos": "cos_raw", "agree": "agree", "on": "agree_on"}


def dec(d, fld, layer, K="16"):
    """Decode run, 2,000-image probe: decoder d, field cos | agree | on (agreement at the true norm). Returns the fact key."""
    return afact(f"dec{K}.{d}.{fld}.{ln(layer)}", "dec", f"dec.{P2}.{K}.{d}.{DFLD[fld]}", layer, fld != "cos")


def decv(d, fld, layer, K="16"):
    return araw("dec", f"dec.{P2}.{K}.{d}.{DFLD[fld]}", layer)


def ctl(emb, d, fld, layer):
    """Control run, 8,000-image probe: emb joint | own, decoder nn1 | nn15 | krr, field agree | cos. Returns the fact key."""
    return afact(f"ctl.{emb}.{d}.{fld}.{ln(layer)}", "ddm", f"fin.{EMB[emb]}.{d}.{fld}", layer, fld == "agree")


def ctlv(emb, d, fld, layer):
    return araw("ddm", f"fin.{EMB[emb]}.{d}.{fld}", layer)


def ctlmean(layer):
    """Mean ablation on the control run's probe."""
    return afact(f"ctl.mean.agree.{ln(layer)}", "dec", f"dec.{P8}.0.mean.agree", layer, True)


dt = lambda *a, **k: F.t(dec(*a, **k))
dk = lambda *a, **k: F.tok(dec(*a, **k))
ctt = lambda *a: F.t(ctl(*a))
ctk = lambda *a: F.tok(ctl(*a))
PLOTTED = LAYERS + ["pooled"]                                 # the control's x axis


def derived():
    """Numbers computed here from the saved outputs, and checks that payload, facts and archive agree."""
    near = lambda a, b, tol=1e-9: abs(a - b) < tol
    assert near(SER["f"]["y"][4] / 100, V("kept.f.l5")) and SER["f"]["display"][4] == tx("kept.f.l5")
    assert near(SER["a"]["y"][4] / 100, V("kept.a.l5")) and SER["a"]["display"][4] == tx("kept.a.l5")
    assert near(cell("b", 5, "agree") / 100, V("kept.b.l5")) and near(cell("a", 5, "cos"), V("cos.a.l5"))
    assert near(cell("f", 5, "cos"), V("cos.f.l5")) and near(cell("pca", 5, "agree") / 100, V("proj.l5.off"))
    assert near(min(SER["f"]["y"][:5]) / 100, V("kept.f.early.min")) and near(max(SER["f"]["y"][:5]) / 100, V("kept.f.early.max"))
    assert all(ROW[r]["cells"][1]["display"]["cos"] == tx("cos.a.l5") for r in ("a", "b", "d", "h", "c", "e"))
    assert tx("nbrs.k") == "15" and tx("proj.k") == "17" and tx("emb.k") == "16"     # the names typed in DNAME and "K + 1"

    # the decode run in the archive is the run the payload was exported from: same values where both have them
    for l in WLAYERS:
        assert near(decv("nn", "cos", l), cell("a", l, "cos"), 2e-5) and near(decv("nn", "agree", l) * 100, cell("a", l, "agree"), 2e-5)
        assert near(decv("pca", "cos", l), cell("pca", l, "cos"), 2e-5) and near(decv("pca", "agree", l) * 100, cell("pca", l, "agree"), 2e-5)
        assert near(decv("pca", "on", l) * 100, cell("pca_on", l, "agree"), 2e-5)
        assert dt("pca", "cos", l) == wt("pca", l, "cos") and dt("nn", "cos", l) == wt("a", l, "cos")
    assert all(near(a * 100, g, 2e-5) for a, g in zip(AV[ARCH["dec"]]["values"][f"dec.{P2}.0.mean.agree"], SER["g"]["y"]))
    # `fin` of the second notebook is the control the audited facts describe, and its joint arm is the 8,000-image decode run
    for emb, lo, hi in (("joint", "p8.near.early.min", "p8.near.early.max"), ("own", "site.near.early.min", "site.near.early.max")):
        vs = [ctlv(emb, "nn1", "agree", l) for l in LAYERS[:5]]
        assert near(min(vs), V(lo)) and near(max(vs), V(hi))
        ts = [ctt(emb, "nn1", "agree", l) for l in LAYERS[:5]]
        assert ts[vs.index(min(vs))] == tx(lo) and ts[vs.index(max(vs))] == tx(hi)
    assert all(near(ctlv("joint", "nn15", "agree", l), araw("dec", f"dec.{P8}.16.nn.agree", l), 2e-5) for l in PLOTTED)
    # layer 5 reads the same on both probes for the joint 1-NN copy, and the own-layer maximum over layers 1–5 is at layer 5
    assert ctt("joint", "nn1", "agree", 5) == tx("kept.f.l5") and ctt("own", "nn1", "agree", 5) == tx("site.near.early.max")

    # kernel ridge has the highest cosine among the decoders that start from the coordinates, at every layer 1–10
    from_y = FITS + ["nn"]
    for l in LAYERS:
        assert max(from_y, key=lambda d: decv(d, "cos", l)) == "krr"
        assert decv("krr", "cos", l) < decv("pca", "cos", l)
        assert ctlv("own", "krr", "cos", l) > ctlv("joint", "krr", "cos", l)
    for l in WLAYERS:
        assert cell("f", l, "cos") < decv("krr", "cos", l)
    F.new("dec.n", len(from_y) + 1, str(len(from_y) + 1),
          f"decoders from the coordinates compared at layer 5: the 1-NN copy, the 15-NN mean and {len(FITS)} fitted ones "
          f"({ARCH['dec']}: nb-data.dec.{P2}.16)")
    F.new("fit.n", len(FITS), str(len(FITS)), f"{ARCH['dec']}: nb-data.dec.{P2}.16; fitted decoders: {', '.join(FITS)}")
    gaps = [decv("pca", "cos", l) - decv("krr", "cos", l) for l in LAYERS]
    for nm, pick in (("min", min), ("max", max)):
        l = LAYERS[gaps.index(pick(gaps))]
        F.new(f"gap.{nm}", pick(gaps), f"{pick(gaps):.2f}",
              f"{ARCH['dec']}: nb-data.dec.{P2}.16: pca.cos_raw − krr.cos_raw, {nm}imum over layers 1–10 (layer {l})")
    rng("range.gap", "gap.min", "gap.max", own=True)
    # the fitted decoders at layer 5: ranges of both scores
    for fld in ("cos", "agree"):
        vs = [decv(d, fld, 5) for d in FITS]
        rng(f"range.fit.{fld}", dec(FITS[vs.index(min(vs))], fld, 5), dec(FITS[vs.index(max(vs))], fld, 5), own=True)
    # cosine over layers 1–10 (archive) and over the four exported layers (1-NN copy)
    for d in ("krr", "nn", "pca"):
        vs = [decv(d, "cos", l) for l in LAYERS]
        rng(f"range.cos.{d}", dec(d, "cos", LAYERS[vs.index(min(vs))]), dec(d, "cos", LAYERS[vs.index(max(vs))]), own=True)
    cs = [cell("f", l, "cos") for l in WLAYERS]
    rng("range.cos.f", way("f", WLAYERS[cs.index(min(cs))], "cos"), way("f", WLAYERS[cs.index(max(cs))], "cos"), own=True)
    # mean ablation: range over the 11 patchable sites, on each probe
    g = SER["g"]["y"]
    lo, hi = g.index(min(g)), g.index(max(g))
    F.new("chance.min", g[lo] / 100, SER["g"]["display"][lo], "inv-back.json:agree.series[g].y; mean ablation, minimum over 11 sites")
    F.new("chance.max", g[hi] / 100, SER["g"]["display"][hi], "inv-back.json:agree.series[g].y; mean ablation, maximum over 11 sites")
    rng("range.chance", "chance.min", "chance.max", own=True)
    ms = [araw("dec", f"dec.{P8}.0.mean.agree", l) for l in PLOTTED]
    rng("range.chance8", ctlmean(PLOTTED[ms.index(min(ms))]), ctlmean(PLOTTED[ms.index(max(ms))]), own=True)
    # the control: points of top-1 agreement the joint coordinates add over the own-layer ones, layers 1–5
    ds = [(ctlv("joint", "nn1", "agree", l) - ctlv("own", "nn1", "agree", l)) * 100 for l in LAYERS[:5]]
    for nm, pick in (("min", min), ("max", max)):
        F.new(f"ctl.gap.{nm}", pick(ds), f"{pick(ds):.0f}",
              f"{ARCH['ddm']}: nb-data.fin: joint|16 − site|16, nn1.agree, in points; {nm}imum over layers 1–5")
    rng("range.ctl.gap", "ctl.gap.min", "ctl.gap.max", own=True)
    F.new("sites.n", len(SITES), str(len(SITES)), "inv-back.json:agree.x; sites with top-1 agreement saved (layers 1–10, pooled)")


# ---------------------------------------------------------------- small SVG and HTML helpers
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


def dia(x, y, colour=REF, r=5, title=None):
    """A filled diamond: a reference that sees the target."""
    t = f"<title>{H.escape(title)}</title>" if title else ""
    return (f'<path d="M{f1(x)},{f1(y - r)} L{f1(x + r)},{f1(y)} L{f1(x)},{f1(y + r)} L{f1(x - r)},{f1(y)} Z" '
            f'style="fill:{colour};stroke:var(--bg);stroke-width:1">{t}</path>')


def swatch(kind, colour):
    inner = {"dot": f'<circle cx="7" cy="7" r="4.2" style="fill:{colour}"/>',
             "open": f'<circle cx="7" cy="7" r="3.6" style="fill:var(--bg);stroke:{colour};stroke-width:1.6"/>',
             "dia": f'<path d="M7,1.5 L12.5,7 L7,12.5 L1.5,7 Z" style="fill:{colour}"/>',
             "arrow": f'<path d="M7,13 L7,4" style="stroke:{colour};stroke-width:1.6;fill:none"/><path d="M7,1 L10.4,6 L3.6,6 Z" style="fill:{colour}"/>',
             "dash": f'<path d="M0,7 L14,7" style="stroke:{colour};stroke-width:1.5;stroke-dasharray:4 2.5;fill:none"/>'}[kind]
    return f'<svg viewBox="0 0 14 14" width="14" height="14" class="{PRE}-sw" aria-hidden="true">{inner}</svg>'


def legend(items):
    """One line that gives every mark of a plot its one meaning. items: (kind, colour, html)."""
    return (f'\n<p class="rp-note {PRE}-legend">'
            + "".join(f"<span>{swatch(k, c)}{h}</span>" for k, c, h in items) + "</p>")


def spread(ys, gap):
    """Label baselines moved apart to at least `gap`, order kept, centre of the group kept."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b_ in zip(order, order[1:]):
        out[b_] = max(out[b_], out[a] + gap)
    shift = (sum(out) - sum(ys)) / len(ys)
    return [y - shift for y in out]


# ---------------------------------------------------------------- summary: the pipeline as one sentence, then four cards
def flow():
    nodes = [
        ("held-out image", "<i>x</i><sub>ℓ</sub>", "a test image the embedding was not built from; its activation at layer ℓ is kept for scoring"),
        ("joint coordinates", f"<i>y</i><sub>ℓ</sub> ∈ ℝ<sup>{tk('emb.k')}</sup>",
         "its position in the embedding at layer ℓ, computed from its activations at all 12 layers, logits included"),
        ("decoder", "<i>x̂</i><sub>ℓ</sub> = <i>D</i>(<i>y</i><sub>ℓ</sub>)",
         f"an estimate of <i>x</i><sub>ℓ</sub>, built from the {tk('probe.n')} probe images the embedding was built from"),
        ("patch and run", "<i>f</i><sub>&gt;ℓ</sub>(<i>x̂</i><sub>ℓ</sub>)",
         "<i>x̂</i><sub>ℓ</sub> replaces <i>x</i><sub>ℓ</sub>; the layers after ℓ are run"),
        ("scored against the true run", "<i>f</i>(<i>x</i>), <i>x</i><sub>ℓ</sub>",
         "top-1 agreement: same top-1 class as the true run; cosine similarity of <i>x̂</i><sub>ℓ</sub> and <i>x</i><sub>ℓ</sub>"),
    ]
    items = "".join(f'<div class="ri-node"><span class="ri-h">{h}</span><span class="ri-m">{m}</span><span class="ri-s">{s}</span></div>'
                    for h, m, s in nodes)
    return ('<div class="ri-flow" role="img" aria-label="Schematic of the experiment: a held-out image is placed in the joint '
            'embedding, a decoder maps its coordinates at layer l back to an activation, the activation is patched in '
            'and the rest of the network run, and the result is scored against the true run by top-1 agreement and cosine similarity.">'
            '<div class="ri-flowhead"><b>What was done</b><span class="ri-kind">schematic</span></div>' + items + "</div>")


def summary():
    pca5 = wk("pca", 5, "cos")
    cards = [
        rep.card("mixed", "1-NN copy, layer 5", tk("kept.f.l5"),
                 "top-1 agreement: the nearest probe image in <i>y</i><sub>ℓ</sub> has the same top-1 class", f"{PRE}-decoders",
                 f"cosine similarity {tk('cos.f.l5')}; rank-{tk('proj.k')} PCA of the true activation: {pca5}"),
        rep.card("mixed", f"{tk('nbrs.k')}-NN mean, layer 5", f"{tk('kept.a.l5')} → {tk('kept.b.l5')}",
                 "top-1 agreement before and after rescaling its norm to the probe’s median", f"{PRE}-decoders",
                 f"cosine similarity {tk('cos.a.l5')} both times; rank-{tk('proj.k')} PCA: {pca5}"),
        rep.card("against", "own-layer coordinates, layers 1–5", rk("own"),
                 f"1-NN top-1 agreement; joint coordinates, same probe: {rn('joint8')}",
                 f"{PRE}-layers", f"mean ablation: {ok_('chance8')}"),
        rep.card("against", "highest cosine similarity, layer 5", dk("krr", "cos", 5),
                 f"kernel ridge, the highest of {F.tok('dec.n')} decoders; rank-{tk('proj.k')} PCA of the true activation: {pca5}",
                 f"{PRE}-cosine", f"its top-1 agreement: {dk('krr', 'agree', 5)}"),
    ]
    cap = (f"ResNet-20 trained on CIFAR-10, seed 0. Joint embedding of {tk('probe.n')} probe images over 12 layers (stem, 9 residual "
           f"blocks, pooled features, logits), K = {tk('emb.k')}. Neighbourhoods are soft here: a Gaussian affinity kernel whose "
           f"width gives each image about {tk('kern.pr.p2')} effective neighbours (participation ratio {tk('kern.pr.p2')}), not the "
           f"default 15-NN graph. Scores are means over {tk('held.n')} held-out test images. The own-layer control used "
           f"{tk('p8.n')} probe images and participation ratio {tk('kern.pr.p8')}.")
    return (f'<figure class="rp-summary" id="{PRE}-summary" style="--n:{len(cards)}">' + flow()
            + '<div class="rp-sumgrid ri-cards">' + "".join(cards) + "</div>"
            + f'<figcaption class="x-scope">{cap}</figcaption></figure>')


# ---------------------------------------------------------------- read first: the scores, and a key to the symbols
def fig_score_sch():
    W, b = 400, []
    bar = lambda x, y, w, s: (f'<rect x="{x}" y="{y - 11}" width="{w}" height="22" rx="4" style="fill:var(--mute);opacity:.22"/>'
                              + T(x + w / 2, y + 4, s, "xch-end", "middle", "fill:var(--fg)"))
    ya, yb = 40, 112
    cmp_ = "fill:var(--fg);font-weight:650"
    # the true run
    b.append(T(4, ya + 4, "image", "xch-end", "start", "fill:var(--fg)"))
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
        b.append(L(x, ya + 14, x, yb - 18, "stroke:var(--fg);stroke-width:1.4;stroke-dasharray:3 3"))
    b.append(T(158, 73, "cosine similarity,", "xch-end", "end", cmp_))
    b.append(T(158, 87, "norm ratio", "xch-end", "end", cmp_))
    b.append(T(344, 80, "top-1 agreement", "xch-end", "end", cmp_))
    b.append(L(8, 142, W - 8, 142, "stroke:var(--line);stroke-width:1"))
    rows = [("top-1 agreement", f"P[ argmax f{sub('&gt;ℓ')}(x̂{sub('ℓ')}) = argmax f(x) ]"),
            ("cosine similarity", f"cos( x̂{sub('ℓ')} − μ{sub('ℓ')},  x{sub('ℓ')} − μ{sub('ℓ')} )"),
            ("norm ratio", f"‖x̂{sub('ℓ')} − μ{sub('ℓ')}‖ / ‖x{sub('ℓ')} − μ{sub('ℓ')}‖")]
    for j, (nm, fm) in enumerate(rows):
        b.append(T(8, 166 + j * 25, nm, "xch-label"))
        b.append(rep.formula(138, 167 + j * 25, fm, "start", 14))
    return rep.svg(W, 228, "Schematic: the true run sends an image through layers 1 to l, giving the activation x, and on to the output "
                   "f(x). The patched run decodes the embedding coordinates y to an activation x-hat, puts it in at layer l and runs "
                   "the same remaining layers. Top-1 agreement is the fraction of held-out images for which the two outputs have "
                   "the same argmax; cosine similarity and norm ratio compare x-hat with x after subtracting the probe mean "
                   "activation mu.", 520, b)


def fig_key():
    """The symbols and terms the page uses, defined once."""
    x, xh, mu = "<i>x</i><sub>ℓ</sub>", "<i>x̂</i><sub>ℓ</sub>", "<i>μ</i><sub>ℓ</sub>"
    rows = [
        ("probe images", f"the {tk('probe.n')} images the embedding and every decoder are built from"),
        ("held-out images", f"{tk('held.n')} test images outside the probe; every score is a mean over them"),
        ("12 layers", "layer 1 = stem, layers 2–10 = residual blocks 1–9, then the pooled features and the logits"),
        (f"{x}, {mu}", "an image’s activation at layer ℓ; the mean of the probe images’ activations there"),
        ("<i>y</i><sub>ℓ</sub>", f"joint coordinates: the layer-ℓ block ({tk('emb.k')} numbers) of the image’s position in the "
                                 "embedding of all 12 layers; placing a held-out image uses its activations at every layer"),
        ("<i>y</i><sub>ℓ</sub><sup>own</sup>", "own-layer coordinates: the same from an embedding of layer ℓ alone"),
        ("patch, <i>f</i><sub>&gt;ℓ</sub>", f"replace {x} by the decoded {xh} and run the layers after ℓ"),
        ("P[ · ]", "fraction of the held-out images"),
        ("mean ablation", f"{xh} = {mu} for every image: {wk('g', 5, 'agree')} top-1 agreement at layer 5"),
        (f"rank-{tk('proj.k')} PCA of <i>x</i>", f"reference that sees the target: the true activation projected on the top "
                                                 f"{tk('proj.k')} principal directions of the probe activations (rank K + 1, as run)"),
    ]
    return (f'<figure class="rp-plot {PRE}-keyfig"><figcaption><b>Symbols and terms</b></figcaption>\n<dl class="{PRE}-key">'
            + "".join(f"<dt>{a}</dt><dd>{b_}</dd>" for a, b_ in rows) + "</dl>\n</figure>")


# ---------------------------------------------------------------- panel 1: the decoders at layer 5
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
    b.append(T(68 - 7, oy + 15, "μ", "xch-end", "end", "fill:var(--fg);font-style:italic"))
    forms = [(68, f"x̂ = x{sup('(nn)')}", ["the nearest probe", "image’s activation"]),
             (200, "x̂ = μ + m", [f"m: mean of the {tx('nbrs.k')}", "nearest, centred"]),
             (332, "x̂ = μ + r · m / ‖m‖", ["r: probe median", "of ‖x − μ‖"])]
    for cx, fm, lines in forms:
        b.append(rep.formula(cx, 146, fm, "middle", 14))
        for j, ln_ in enumerate(lines):
            b.append(T(cx, 164 + j * 14, ln_, "xch-end", "middle", "fill:var(--ink-2);font-size:12px"))
    b.append(L(8, 190, W - 8, 190, "stroke:var(--line);stroke-width:1"))
    b.append(rep.formula(W / 2, 212, f"‖m‖ / ‖x − μ‖ = {wt('a', 5, 'ratio')} at layer 5   "
                                      f"({tx('len.a.early.min')}–{tx('len.a.early.max')} over layers 1–5)", "middle", 14))
    s = rep.svg(W, 224, f"Schematic of three decoders. Grey arrows: the centred activations of the nearest probe images. 1-NN copy: "
                f"the nearest probe image's activation is used as it is. {tx('nbrs.k')}-NN mean: the mean m of the "
                f"{tx('nbrs.k')} nearest is shorter than each of them, because their directions differ; measured, its norm is "
                f"{wt('a', 5, 'ratio')} of the true activation's at layer 5. Rescaled: the same direction, stretched to the probe's "
                "median norm.", 520, b)
    return s + rep.note("neighbours: the nearest probe images in the coordinates y_ℓ (Euclidean); the mean of differing directions is "
                        "short, drawn at the measured ratio",
                        f"fitted decoders ({F.t('fit.n')}, not drawn): maps from y_ℓ to x_ℓ fitted on the probe images: kernel ridge, "
                        "linear map, geometric harmonics, two Laplacian pyramids, a trained MLP")


def fig_scatter(small=False):
    """Top-1 agreement against cosine similarity, one point per decoder at layer 5. small=True: the overview card's figure."""
    W, Ht, left, right, top = (320, 188, 30, 10, 24) if small else (520, 348, 36, 16, 44)
    xax = rep.ax_lin(0, .7, [0, .2, .4, .6] if small else [0, .1, .2, .3, .4, .5, .6, .7],
                     "cosine similarity with the true activation" + ("" if small else ",  cos(x̂ − μ, x − μ)"))
    yax = {"lo": 0, "hi": 100, "ticks": [0, 25, 50, 75, 100],
           "label": "top-1 agreement (%)" + (", layer 5" if small else "")}
    if not small:
        yax["sub"] = f"layer 5 · joint coordinates · {tx('probe.n')} probe images · mean over {tx('held.n')} held-out images"
    b, X, Y, bot = rep._frame(xax, yax, W, Ht, left, right, top)
    x0, x1 = left, W - right
    rep._refs(b, [(cell("g", 5, "agree"), "mean ablation" + ("" if small else f": {wt('g', 5, 'agree')}"),
                   {"side": "left", "dy": -5})], X, Y, x0, x1)
    fx, fy = X(cell("f", 5, "cos")), Y(cell("f", 5, "agree"))
    ax_, ay = X(cell("a", 5, "cos")), Y(cell("a", 5, "agree"))
    bx, by = X(cell("b", 5, "cos")), Y(cell("b", 5, "agree"))
    kx, ky, ky1 = X(decv("krr", "cos", 5)), Y(decv("krr", "agree", 5) * 100), Y(decv("krr", "on", 5) * 100)
    px, py0, py1 = X(cell("pca", 5, "cos")), Y(cell("pca", 5, "agree")), Y(cell("pca_on", 5, "agree"))
    pca_t = f"rank-{tx('proj.k')} PCA of the true activation"
    b.append(rep.arrow(ax_, ay - 7, bx, by + 8, MEAN, 1.6, 7))
    if not small:
        b.append(rep.arrow(kx, ky - 7, kx, ky1 + 8, FIT, 1.6, 7))
        b.append(rep.arrow(px, py0 - 8, px, py1 + 9, REF, 1.4, 7))
        for d in FITS[1:]:
            b.append(rep._dot(X(decv(d, "cos", 5)), Y(decv(d, "agree", 5) * 100), FIT, 3,
                              title=f"{DNAME[d]}: {dt(d, 'agree', 5)}, cosine {dt(d, 'cos', 5)}"))
        b.append(rep._dot(kx, ky1, FIT, 4, title=f"kernel ridge at the true norm: {dt('krr', 'on', 5)}"))
        b.append(dia(px, py1, title=f"{pca_t}, at the true norm: {wt('pca_on', 5, 'agree')}"))
    b.append(rep._dot(kx, ky, FIT, 4, title=f"kernel ridge: {dt('krr', 'agree', 5)}, cosine {dt('krr', 'cos', 5)}"))
    b.append(dia(px, py0, title=f"{pca_t}: {wt('pca', 5, 'agree')}, cosine {wt('pca', 5, 'cos')}"))
    b.append(rep._dot(ax_, ay, MEAN, 4, title=f"15-NN mean: {tx('kept.a.l5')}, cosine {tx('cos.a.l5')}"))
    b.append(rep._dot(bx, by, MEAN, 4, title=f"15-NN mean, rescaled to the probe's median norm: {tx('kept.b.l5')}"))
    b.append(rep._dot(fx, fy, NN1, 4, title=f"1-NN copy: {tx('kept.f.l5')}, cosine {tx('cos.f.l5')}"))
    if small:
        b.append(T(fx - 4, fy - 9, "1-NN copy", "xch-end", "start", f"fill:{NN1};font-weight:650"))
        b.append(T(ax_ - 8, ay - 12, f"{tx('nbrs.k')}-NN mean", "xch-end", "end", f"fill:{MEAN};font-weight:650"))
        b.append(T(bx + 9, by + 4, "rescaled", "xch-end", "start", f"fill:{MEAN};font-weight:650"))
        b.append(T(kx + 4, ky - 17, "kernel ridge", "xch-end", "start", f"fill:{FIT};font-weight:650"))
        b.append(T(px + 9, py0 - 2, f"rank-{tx('proj.k')} PCA", "xch-end", "start", "fill:var(--fg);font-weight:650"))
    else:
        b.append(two(fx - 5, fy - 24, "1-NN copy", f"{tx('kept.f.l5')} · cos {tx('cos.f.l5')}", NN1))
        b.append(two(ax_ - 10, ay - 4, f"{tx('nbrs.k')}-NN mean", f"{tx('kept.a.l5')} · cos {tx('cos.a.l5')}", MEAN, "end"))
        b.append(two(bx - 10, by + 2, "rescaled to the probe’s", f"median norm: {tx('kept.b.l5')}", MEAN, "end"))
        b.append(two(kx + 10, ky1 - 2, "kernel ridge", f"at the true norm: {dt('krr', 'on', 5)}", FIT))
        b.append(T(px + 10, py1 + 4, f"at the true norm: {wt('pca_on', 5, 'agree')}", "xch-end", "start", "fill:var(--ink-2)"))
        ym = Y(decv("mlp", "agree", 5) * 100)
        b.append(two(px + 10, ym - 6, f"{F.t('fit.n')} fitted decoders", f"{ot('fit.agree')} · cos {ot('fit.cos')}", FIT))
        b.append(two(px + 10, py0 - 8, f"rank-{tx('proj.k')} PCA of x", f"{wt('pca', 5, 'agree')} · cos {wt('pca', 5, 'cos')}", "var(--fg)"))
    lab = (f"Scatter at layer 5: top-1 agreement against cosine similarity with the true activation, one point per decoder. "
           f"1-NN copy: {tx('kept.f.l5')} agreement at cosine {tx('cos.f.l5')}. {tx('nbrs.k')}-NN mean: {tx('kept.a.l5')} at cosine "
           f"{tx('cos.a.l5')}; rescaled to the probe's median norm: {tx('kept.b.l5')} at the same cosine. Kernel ridge: "
           f"{dt('krr', 'agree', 5)} at cosine {dt('krr', 'cos', 5)}. Reference, rank-{tx('proj.k')} PCA of the true activation: "
           f"{wt('pca', 5, 'agree')} at cosine {wt('pca', 5, 'cos')}. Mean ablation: {wt('g', 5, 'agree')}.")
    if not small:
        lab += (f" The {F.t('fit.n')} fitted decoders lie at cosine {ot('fit.cos')} and {ot('fit.agree')}; at the true norm kernel "
                f"ridge gives {dt('krr', 'on', 5)} and the PCA reference {wt('pca_on', 5, 'agree')}.")
    return rep.svg(W, Ht, lab, 400 if small else 640, [x for x in b if x])


def scatter_legend():
    return legend([
        ("dot", NN1, "1-NN copy"), ("dot", MEAN, f"{tk('nbrs.k')}-NN mean"),
        ("dot", FIT, f"fitted to the coordinates ({F.tok('fit.n')}; kernel ridge has the highest cosine similarity, "
                     f"{dk('krr', 'cos', 5)})"),
        ("dia", REF, f"reference that sees the target: rank-{tk('proj.k')} PCA of the true activation"),
        ("arrow", "var(--ink-2)", "same direction, norm rescaled to the value named at the head"),
        ("dash", COL["null"], "mean ablation"),
    ]) + rep.note(f"The PCA reference has the highest cosine similarity ({wt('pca', 5, 'cos')}) and {wt('pca', 5, 'agree')} top-1 "
                  f"agreement: its norm is {wt('pca', 5, 'ratio')} of the true norm; at the true norm it gives "
                  f"{wt('pca_on', 5, 'agree')}.")


# ---------------------------------------------------------------- panel 2: joint against own-layer coordinates, by layer
def fig_layers_sch():
    W, b = 330, []
    bx = lambda i: 8 + i * 21 + (6 if i >= 10 else 0)
    k = 4                                               # the box drawn as "layer ℓ"

    def stack(y, joint):
        if joint:
            b.append(L(bx(0) + 8, y + 8, bx(11) + 8, y + 8, "stroke:var(--fg);stroke-width:2"))
        for i in range(12):
            on_ = joint or i == k
            st = ("fill:var(--fg);stroke:var(--fg);stroke-width:1.5" if i == k else
                  "fill:var(--mute);stroke:var(--fg);stroke-width:1.5") if on_ else \
                "fill:var(--surface);stroke:var(--mute);stroke-width:1;stroke-dasharray:2 2"
            b.append(f'<rect x="{bx(i)}" y="{y}" width="16" height="16" rx="3" style="{st}"/>')
        for i, s in ((0, "1"), (k, "ℓ"), (9, "10"), (11, "logits")):
            b.append(T(bx(i) + 8, y + 31, s, "xch-end", "middle", "fill:var(--fg);font-size:12.5px"))
        b.append(rep.arrow(bx(11) + 20, y + 8, bx(11) + 34, y + 8))

    b.append(T(10, 14, "joint coordinates", "xch-label"))
    stack(24, True)
    b.append(rep.formula(bx(11) + 39, 37, f"y{sub('ℓ')}", "start", 15))
    b.append(T(10, 74, "every layer enters y, the logits included", "xch-end", "start", "fill:var(--ink-2);font-size:12px"))
    b.append(T(10, 108, "own-layer coordinates", "xch-label"))
    stack(118, False)
    b.append(rep.formula(bx(11) + 39, 131, f"y{sub('ℓ')}{sup('own')}", "start", 15))
    b.append(T(10, 168, "only layer ℓ’s graph: no other layer enters", "xch-end", "start", "fill:var(--ink-2);font-size:12px"))
    s = rep.svg(W, 176, "Schematic: in the joint embedding the coordinates of an image at layer l are computed from its activations at "
                "all twelve layers: layers 1 to 10, the pooled features and the logits. In the control each layer is embedded on its "
                "own, so the coordinates at layer l use that layer's activations only.", 440, b)
    return s + rep.note("1-NN copy patches in a probe image’s own activation, so the output is that image’s prediction: "
                        "top-1 agreement = P[ nearest probe image in y_ℓ has the same top-1 class ].")


YAGREE = "1-NN copy: top-1 agreement (%)"


def fig_layers():
    """The control run by layer: joint coordinates (filled) against each layer's own (open)."""
    W, Ht, left, right, top = 480, 322, 34, 22, 44
    xax = rep.ax_layer(tail=("pooled",))
    yax = {"lo": 0, "hi": 100, "ticks": [0, 25, 50, 75, 100], "label": YAGREE,
           "sub": f"control run · {tx('p8.n')} probe images · participation ratio {tx('kern.pr.p8')} · K = {tx('emb.k')}"}
    b, X, Y, bot = rep._frame(xax, yax, W, Ht, left, right, top)
    xp = lambda l: 11 if l == "pooled" else l
    b.append(f'<rect x="{f1(X(1) - 10)}" y="{top}" width="{f1(X(5) - X(1) + 20)}" height="{f1(bot - top)}" style="fill:var(--fg);opacity:.06"/>')
    b.append(T(X(1) - 6, top + 13, "layers 1–5", "xch-end", "start", "fill:var(--ink-2)"))
    b.append(path([(X(xp(l)), Y(araw("dec", f"dec.{P8}.0.mean.agree", l) * 100)) for l in PLOTTED], COL["null"], 1.3, "5 3"))
    b.append(T(W - right, Y(araw("dec", f"dec.{P8}.0.mean.agree", "pooled") * 100) - 7, f"mean ablation: {ot('chance8')}",
               "xch-end", "end", "fill:var(--ink-2)"))
    pts = {e: [(X(xp(l)), Y(ctlv(e, "nn1", "agree", l) * 100)) for l in PLOTTED] for e in EMB}
    b.append(path(pts["own"], NN1, 1.8, "5 4"))
    b.append(path(pts["joint"], NN1, 2.4))
    for e in ("own", "joint"):
        for l, (x, y) in zip(PLOTTED, pts[e]):
            b.append(rep._dot(x, y, NN1, 3.4, hollow=e == "own",
                              title=f"{'own-layer' if e == 'own' else 'joint'} coordinates, layer {l}: {ctt(e, 'nn1', 'agree', l)}"))
    val = lambda e, l, dx, dy, anchor="start": T(pts[e][l - 1][0] + dx, pts[e][l - 1][1] + dy, ctt(e, "nn1", "agree", l),
                                                 "xch-end", anchor, f"fill:{NN1};font-weight:650")
    b.append(val("joint", 1, 7, 15))
    b.append(val("joint", 5, 0, -10, "middle"))
    b.append(val("own", 1, 7, 15))
    b.append(val("own", 5, 6, 15))
    b.append(T(X(1) - 4, Y(ctlv("joint", "nn1", "agree", 4) * 100) - 14, "joint coordinates", "xch-label", "start", f"fill:{NN1}"))
    b.append(T(X(2) + 14, Y(ctlv("own", "nn1", "agree", 2) * 100) + 30, "own-layer coordinates", "xch-label", "start", f"fill:{NN1}"))
    return rep.svg(W, Ht, f"Line chart of the control run: top-1 agreement of the 1-NN copy by layer, on a probe of {tx('p8.n')} "
                   f"images. Joint coordinates: " + ", ".join(ctt("joint", "nn1", "agree", l) for l in PLOTTED)
                   + ". Own-layer coordinates: " + ", ".join(ctt("own", "nn1", "agree", l) for l in PLOTTED)
                   + f" (layers 1 to 10, then the pooled features). Mean ablation stays at {ot('chance8')}.", 620, [x for x in b if x])


# ---------------------------------------------------------------- panel 3: cosine similarity by layer
def fig_cos_sch():
    W, b = 400, []
    ox, oy = 46, 150
    dec_ = "var(--ink-2)"
    b.append(rep.arrow(ox, oy, ox + 62, oy - 118, "var(--fg)", 2.2, 8))
    b.append(rep.arrow(ox, oy, ox + 122, oy - 44, dec_, 2.2, 8))
    a0, a1, r = math.atan2(118, 62), math.atan2(44, 122), 44
    b.append(f'<path d="M{f1(ox + r * math.cos(a0))},{f1(oy - r * math.sin(a0))} A{r},{r} 0 0 1 {f1(ox + r * math.cos(a1))},{f1(oy - r * math.sin(a1))}" '
             'style="fill:none;stroke:var(--ink-2);stroke-width:1.3"/>')
    b.append(T(ox + 44, oy - 40, "θ", "xch-label", "start", "font-style:italic"))
    b.append(rep.C(ox, oy, 3.2, "var(--fg)"))
    b.append(T(ox - 6, oy + 15, f"μ{sub('ℓ')}", "xch-end", "end", "fill:var(--fg);font-style:italic"))
    b.append(rep.formula(ox + 68, oy - 122, f"x{sub('ℓ')}  true activation", "start", 14))
    b.append(rep.formula(ox + 128, oy - 42, f"x̂{sub('ℓ')}  decoded", "start", 14))
    b.append(L(8, 172, W - 8, 172, "stroke:var(--line);stroke-width:1"))
    b.append(rep.formula(W / 2, 195, f"cos θ = ⟨x̂{sub('ℓ')} − μ{sub('ℓ')}, x{sub('ℓ')} − μ{sub('ℓ')}⟩ / "
                                      f"( ‖x̂{sub('ℓ')} − μ{sub('ℓ')}‖ ‖x{sub('ℓ')} − μ{sub('ℓ')}‖ )", "middle", 13.5))
    s = rep.svg(W, 208, "Schematic: the true activation x and the decoded activation x-hat drawn as vectors from the probe mean mu, "
                "with the angle theta between them. Cosine similarity is the cosine of that angle; rescaling the decoded vector "
                "does not change it.", 520, b)
    return s + rep.note("cos θ = 1: same direction; rescaling x̂ − μ leaves θ unchanged",
                        f"reference: rank-{tx('proj.k')} PCA of x = the true activation projected on the top {tx('proj.k')} principal "
                        f"directions of the probe activations (rank K + 1, as run); it sees the target, the decoders do not")


def fig_cos():
    W, Ht, left, right, top = 520, 312, 34, 150, 44
    xax = rep.ax_layer(tail=())
    yax = {"lo": 0, "hi": 1, "ticks": [0, .25, .5, .75, 1], "label": "cosine similarity with the true activation",
           "sub": f"cos(x̂ − μ, x − μ) · joint coordinates · {tx('probe.n')} probe images · mean over {tx('held.n')} held-out images"}
    b, X, Y, bot = rep._frame(xax, yax, W, Ht, left, right, top)
    x1 = W - right
    rep._refs(b, [(1, "x̂ = x: 1", {"side": "left", "dy": 13})], X, Y, left, x1)
    ser = [("pca", REF, f"rank-{tx('proj.k')} PCA of x"), ("krr", FIT, "kernel ridge"), ("nn", MEAN, f"{tx('nbrs.k')}-NN mean")]
    ends = []
    for d, col, nm in ser:
        pts = [(X(l), Y(decv(d, "cos", l))) for l in LAYERS]
        b.append(path(pts, col, 1.5 if d == "pca" else 2.2))
        for l, (x, y) in zip(LAYERS, pts):
            t = f"{nm}, layer {l}: {dt(d, 'cos', l)}"
            b.append(dia(x, y, col, 4.4, t) if d == "pca" else rep._dot(x, y, col, 3.2, title=t))
        ends.append((pts[-1][1], f"{dt(d, 'cos', 10)}  {nm}", "var(--fg)" if d == "pca" else col))
    for l in WLAYERS:
        b.append(rep._dot(X(l), Y(cell("f", l, "cos")), NN1, 4, title=f"1-NN copy, layer {l}: {wt('f', l, 'cos')}"))
    ends.append((Y(cell("f", 10, "cos")), f"{wt('f', 10, 'cos')}  1-NN copy", NN1))
    for y, (_, text_, col) in zip(spread([e[0] for e in ends], 15), ends):
        b.append(T(x1 + 10, y + 4, text_, "xch-end", "start", f"fill:{col};font-weight:650"))
    # the values at layer 5, the layer of the panel above
    b.append(L(X(5), top + 32, X(5), bot, "stroke:var(--mute);stroke-width:1;stroke-dasharray:2 3"))
    b.append(T(X(5) + 5, top + 28, "layer 5:", "xch-end", "start", "fill:var(--ink-2)"))
    xx = X(5) + 5 + rep._tw("layer 5:", 11.5) + 8
    for text_, col in ((wt("pca", 5, "cos"), "var(--fg)"), (dt("krr", "cos", 5), FIT), (dt("nn", "cos", 5), MEAN), (wt("f", 5, "cos"), NN1)):
        b.append(T(xx, top + 28, text_, "xch-end", "start", f"fill:{col};font-weight:650"))
        xx += rep._tw(text_, 11.5, True) + 9
    return rep.svg(W, Ht, "Line chart of cosine similarity with the true activation at layers 1 to 10. "
                   + " ".join(f"{nm}: " + ", ".join(dt(d, "cos", l) for l in LAYERS) + "." for d, _, nm in ser)
                   + " 1-NN copy at layers " + ", ".join(map(str, WLAYERS)) + ": " + ", ".join(wt("f", l, "cos") for l in WLAYERS)
                   + ". An identical activation would give 1.", 640, [x for x in b if x])


# ---------------------------------------------------------------- panels
def panels():
    read = rep.panel(
        f"{PRE}-read", None, "Two scores: is the predicted class kept, and is the activation recovered?",
        [rep.schematic(fig_score_sch(), "How a decoded activation is scored"), fig_key()],
        small=True, tag="Read first")
    dec_ = rep.panel(
        f"{PRE}-decoders", None, "A decoder can keep the top-1 class while missing the activation",
        [rep.schematic(fig_dec_sch(), "Decoders from the coordinates"),
         rep.plot(fig_scatter() + scatter_legend(), "one point = one decoder at layer 5", "Both scores together")],
        rep.verdict("mixed", f"1-NN copy: <b>{tk('kept.f.l5')}</b> at cosine {tk('cos.f.l5')}. Kernel ridge, the highest "
                             f"cosine: <b>{dk('krr', 'cos', 5)}</b> at {dk('krr', 'agree', 5)}. Rank-{tk('proj.k')} PCA: "
                             f"<b>{wk('pca', 5, 'cos')}</b> at {wk('pca', 5, 'agree')}."),
        f"<p>Rescaling the {tk('nbrs.k')}-NN mean keeps its cosine similarity at {tk('cos.a.l5')} and moves top-1 agreement from "
        f"{tk('kept.a.l5')} to {tk('kept.b.l5')} (probe’s median norm), {wk('d', 5, 'agree')} (the neighbours’ mean norm), "
        f"{tk('kept.h.l5')} (a norm regressed on the coordinates) or {tk('kept.c.l5')} (the true norm, which uses the target). "
        f"Rescaling to the true norm restored the top-1 class for {tk('c.gain.l5')} of the {tk('held.n')} images and lost it "
        f"for {tk('c.loss.l5')}.</p>"
        f"<p>The {F.tok('fit.n')} fitted decoders (kernel ridge, a linear map, geometric harmonics, two Laplacian pyramids, a trained "
        f"MLP) have cosine similarity {on('fit.cos')} and top-1 agreement {on('fit.agree')} at layer 5. With the norm set to the "
        f"true norm, kernel ridge gives {dk('krr', 'on', 5)} and the MLP {dk('mlp', 'on', 5)}; the rank-{tk('proj.k')} PCA reference "
        f"gives {wk('pca_on', 5, 'agree')}. Their values are read from the archived notebook "
        f"<code>{ARCH['dec']}</code>, which is not tracked by git (see All numbers).</p>"
        f"<p>The plain {tk('nbrs.k')}-NN mean fails only where its norm matters: {rk('mean')} at layers 1–5, "
        f"{F.tok(ag('a', 5))} at layer 6, {tk('kept.a.l10')} at layer 10. On average {rk('share')} "
        f"of an image’s {tk('nbrs.k')} neighbours share its top-1 class at layers 1–5.</p>",
        tag="Layer 5 · every decoder")
    lay = rep.panel(
        f"{PRE}-layers", rep.COUPLE,
        f"Each layer’s own embedding gives {rn('own')} where the joint one gives {rn('joint8')}",
        [rep.schematic(fig_layers_sch(), "Joint or own-layer coordinates"),
         rep.plot(fig_layers(), "one dot = one layer · filled: joint coordinates · open: own-layer coordinates", "Control run")],
        rep.verdict("against", f"Layers 1–5: joint coordinates give {on('ctl.gap')} points more top-1 agreement; kernel ridge "
                               f"cosine at layer 5: {ctk('joint', 'krr', 'cos', 5)} joint, {ctk('own', 'krr', 'cos', 5)} own-layer."),
        f"<p>The joint coordinates of an image at layer ℓ are computed from its activations at all 12 layers, the logits included, "
        f"so the 1-NN copy’s top-1 agreement is the fraction of held-out images whose nearest probe image in "
        f"<i>y</i><sub>ℓ</sub> has the same predicted class. The control removes every other layer from the coordinates at once: "
        f"it does not show how much of the gap is due to the logits alone.</p>"
        f"<p>The control is a separate run with {tk('p8.n')} probe images and participation ratio {tk('kern.pr.p8')}; the other "
        f"panels use {tk('probe.n')} and {tk('kern.pr.p2')}, where the joint 1-NN copy gives {rk('joint2')} at layers 1–5. The joint "
        f"curves of the two probes differ by at most {tk('p8.vs.p2.max')} points at any layer. By-layer values are read from the "
        f"block <code>fin</code> of the archived notebook <code>{ARCH['ddm']}</code>, which is not tracked by git; that block holds "
        f"the plain joint embedding and each layer’s own embedding.</p>"
        f"<p>Own-layer coordinates give the higher cosine similarity at every layer 1–10 for kernel ridge "
        f"({ctk('own', 'krr', 'cos', 10)} against {ctk('joint', 'krr', 'cos', 10)} at layer 10). With them the {tk('nbrs.k')}-NN mean "
        f"gives {rk('ownmean')} top-1 agreement at layers 1–5. The network’s accuracy on the held-out images is "
        f"{tk('net.acc.held')}.</p>")
    cos = rep.panel(
        f"{PRE}-cosine", None,
        f"The highest-cosine decoder, kernel ridge, stays {on('gap')} below the rank-{tk('proj.k')} PCA reference",
        [rep.schematic(fig_cos_sch(), "What cosine similarity compares"),
         rep.plot(fig_cos() + rep.note(f"1-NN copy: exported to this site at layers {', '.join(map(str, WLAYERS[:-1]))} and "
                                       f"{WLAYERS[-1]} only, so its points are not joined."),
                  "one mark = one decoder at one layer · diamond: reference that sees the target", "Cosine similarity by layer")],
        rep.verdict("against", f"Layer 5: <b>{dk('krr', 'cos', 5)}</b> against {wk('pca', 5, 'cos')}; layer 10: "
                               f"<b>{dk('krr', 'cos', 10)}</b> against {dk('pca', 'cos', 10)}. The reference sees the true activation."),
        f"<p>Kernel ridge has the highest cosine similarity of the decoders that start from the coordinates at every layer 1–10 "
        f"({on('cos.krr')}); the rank-{tk('proj.k')} PCA reference has {on('cos.pca')}, the {tk('nbrs.k')}-NN mean {on('cos.nn')} and "
        f"the 1-NN copy {on('cos.f')} at the four layers exported. The run saved cosine similarity and norm ratio for the "
        f"neighbour decoders at all {F.tok('sites.n')} patchable layers; only layers {', '.join(map(str, WLAYERS))} were exported to "
        f"this repository.</p>"
        f"<p>With more coordinates at layer 5: K = 64 gives {dk('krr', 'cos', 5, K='64')} against {dk('pca', 'cos', 5, K='64')} for "
        f"the rank K + 1 PCA; K = 256 gives {dk('krr', 'cos', 5, K='256')} against {dk('pca', 'cos', 5, K='256')}. On the "
        f"{tk('p8.n')}-image probe kernel ridge gives {ctk('joint', 'krr', 'cos', 5)} at layer 5 with K = {tk('emb.k')}.</p>",
        tag="Reconstruction · layers 1–10")
    return [read, dec_, lay, cos]


# ---------------------------------------------------------------- drop-downs
NAMES = [("f", "1-NN copy"), ("a", "15-NN mean"), ("b", "… rescaled to the probe’s median norm"),
         ("d", "… rescaled to the neighbours’ mean norm"), ("h", "… rescaled to a norm regressed on the coordinates"),
         ("c", "… rescaled to the true norm (uses the target)"),
         ("e", "mean of unit-norm neighbours, at the true norm (uses the target)"),
         ("pca", "rank-17 PCA of the true activation (uses the target)"), ("pca_on", "… at the true norm"),
         ("g", "mean ablation, x̂ = μ")]


def numbers():
    nm = dict(NAMES)
    lcols = lambda ls: [f"layer {l}" if l != "pooled" else l for l in ls]
    src = (f"<p>Sources. The 1-NN copy, the {tk('nbrs.k')}-NN mean and their rescalings are copied from the audited facts and payload "
           f"of the archived long page. The fitted decoders, cosine similarity at layers 1–10 and the control by layer are read from "
           f"the data embedded in two archived notebooks, <code>{ARCH['dec']}</code> and <code>{ARCH['ddm']}</code>. Those two files "
           f"are not tracked by git: the values used are kept in <code>site/assets/x/{ENTRY}.json</code> under "
           f"<code>archive</code>, with each file’s SHA-256, and the generator checks them against the audited numbers wherever "
           f"both exist.</p>")
    t1 = (f"<h4>Top-1 agreement by layer: joint coordinates, {tk('probe.n')}-image probe, participation ratio {tk('kern.pr.p2')}, "
          f"K = {tk('emb.k')}, {tk('held.n')} held-out images</h4>"
          + rep.table(["decoder"] + [("layer " + s) if s.isdigit() else s for s in SITES],
                      [[nm[r]] + [F.tok(ag(r, i)) for i in range(len(SITES))] for r in ("f", "a", "d", "c", "g")]))
    t2 = "".join(
        f"<h4>{title} at the four layers exported for the neighbour decoders</h4>"
        + rep.table(["decoder"] + [f"layer {l}" for l in WLAYERS],
                    [[n] + [wk(r, l, fld) if cell(r, l, fld) is not None else "–" for l in WLAYERS] for r, n in NAMES])
        for title, fld in (("Top-1 agreement", "agree"), ("Cosine similarity with the true activation", "cos"),
                           ("Norm ratio ‖x̂ − μ‖ / ‖x − μ‖", "ratio")))
    t3 = (f"<h4>Layer 5, decode run (archived notebook): same probe, K = {tk('emb.k')}</h4>"
          + rep.table(["decoder", "cosine similarity", "top-1 agreement", "top-1 agreement at the true norm"],
                      [[DNAME[d], dk(d, "cos", 5), dk(d, "agree", 5), dk(d, "on", 5)] for d in DECS])
          + "<h4>Cosine similarity with the true activation by layer, decode run (archived notebook)</h4>"
          + rep.table(["decoder"] + lcols(LAYERS), [[DNAME[d]] + [dk(d, "cos", l) for l in LAYERS] for d in ["pca"] + FITS + ["nn"]]))
    crow = lambda name, f_: [name] + [f_(l) for l in PLOTTED]
    t4 = (f"<h4>Control run by layer (archived notebook): {tk('p8.n')} probe images, participation ratio {tk('kern.pr.p8')}, "
          f"K = {tk('emb.k')}</h4>"
          + rep.table(["1-NN copy, top-1 agreement"] + lcols(PLOTTED),
                      [crow("joint coordinates", lambda l: ctk("joint", "nn1", "agree", l)),
                       crow("own-layer coordinates", lambda l: ctk("own", "nn1", "agree", l)),
                       crow("mean ablation", lambda l: F.tok(ctlmean(l)))])
          + rep.table(["cosine similarity"] + lcols(PLOTTED),
                      [crow(f"{d_}, {e_} coordinates", lambda l, d=d, e=e: ctk(e, d, "cos", l))
                       for d, d_ in (("krr", "kernel ridge"), ("nn1", "1-NN copy")) for e, e_ in (("joint", "joint"), ("own", "own-layer"))])
          + "<h4>1-NN copy, top-1 agreement over layers 1–5: the three series</h4>"
          + rep.table(["coordinates", "probe images", "participation ratio", "minimum", "maximum"],
                      [["own-layer", tk("p8.n"), tk("kern.pr.p8"), tk("site.near.early.min"), tk("site.near.early.max")],
                       ["joint", tk("p8.n"), tk("kern.pr.p8"), tk("p8.near.early.min"), tk("p8.near.early.max")],
                       ["joint, the other panels", tk("probe.n"), tk("kern.pr.p2"), tk("kept.f.early.min"), tk("kept.f.early.max")]]))
    return src + t1 + t2 + t3 + t4


def definitions():
    return f"""<dl class="rp-dl">
<dt>Joint embedding and joint coordinates</dt><dd>The activations of {tk('probe.n')} probe images at L = 12 layers (layers 1–10: the stem and residual blocks 1–9; then the pooled features and the logits) give one graph Laplacian per layer; the layers are joined by the supra-Laplacian and its first K = {tk('emb.k')} non-constant eigenvectors are the embedding. A held-out image is given coordinates $y_\\ell \\in \\mathbb R^K$ at every layer by the out-of-sample extension (Nyström) of that joint operator: the eigenvector equation is solved for the new image with the probe held fixed (one tridiagonal $L \\times L$ solve per eigenvector). This needs the image’s activations at all 12 layers, the logits included.</dd>
<dt>Own-layer coordinates</dt><dd>The same kernel, K and decoders, with each layer embedded from its own graph alone. Run on {tk('p8.n')} probe images with participation ratio {tk('kern.pr.p8')}.</dd>
<dt>Affinity kernel used here</dt><dd>Not the default 15-NN graph. A Gaussian kernel in cosine distance with a bandwidth per image chosen so that the image’s conditional distribution over the others has participation ratio $1/\\sum_j p_{{j|i}}^2 = {tk('kern.pr.p2')}$, an effective number of neighbours ({tk('kern.pr.p8')} on the {tk('p8.n')}-image probe); the kernel is averaged with its transpose and scaled so that every row and column sums to one (Sinkhorn normalisation).</dd>
<dt>Neighbour decoders</dt><dd>With $\\mu_\\ell$ the mean probe activation at layer $\\ell$ and the neighbours taken in $y_\\ell$ (Euclidean): the <i>1-NN copy</i> is the nearest probe image’s activation; the <i>{tk('nbrs.k')}-NN mean</i> is $\\hat x_\\ell = \\mu_\\ell + m$ with $m$ the mean of the {tk('nbrs.k')} nearest probe images’ centred activations; <i>rescaled</i> is $\\hat x_\\ell = \\mu_\\ell + r\\, m / \\lVert m \\rVert$ with $r$ the probe’s median centred norm (other choices of $r$ are in All numbers).</dd>
<dt>Fitted decoders</dt><dd>Maps from $y_\\ell$ to $x_\\ell$ fitted on the probe images: kernel ridge regression, a linear map, geometric harmonics, a Laplacian pyramid with two stopping rules, and a trained MLP. Each is scored at its own norm and with its norm set to the true activation’s (“at the true norm”, which uses the target).</dd>
<dt>Top-1 agreement</dt><dd>$P[\\arg\\max f_{{>\\ell}}(\\hat x_\\ell) = \\arg\\max f(x)]$, the fraction of the {tk('held.n')} held-out images for which it holds: the decoded activation replaces the activation at layer $\\ell$ and the remaining layers $f_{{>\\ell}}$ are run. For the 1-NN copy this is the fraction whose nearest probe image has the same top-1 class.</dd>
<dt>Cosine similarity and norm ratio</dt><dd>$\\cos(\\hat x_\\ell - \\mu_\\ell,\\, x_\\ell - \\mu_\\ell)$ and $\\lVert \\hat x_\\ell - \\mu_\\ell \\rVert / \\lVert x_\\ell - \\mu_\\ell \\rVert$, averaged over the held-out images.</dd>
<dt>References</dt><dd><i>Mean ablation</i>: $\\hat x_\\ell = \\mu_\\ell$ for every image, so the patched output is the same for every image and the cosine is undefined. <i>Rank-{tk('proj.k')} PCA of the true activation</i>: the projection of the true unit-norm centred activation on the top {tk('proj.k')} principal directions of the probe’s (rank K + 1, as run; the code gives no reason for the + 1); it sees the target and shows what {tk('proj.k')} linear numbers can carry. Its norm ratio equals its cosine similarity.</dd>
</dl>"""


def not_run():
    return rep.details("Not run", "<p>Two controls that would separate the readings above; neither has been run.</p><ul>"
                       "<li>A 1-NN copy with the neighbour found in the raw activations at layer ℓ instead of in the coordinates: "
                       "how much top-1 agreement any nearest-neighbour rule gives at that layer.</li>"
                       "<li>A joint embedding without the logits (or without all later layers): whether the logits alone account "
                       "for the gap between own-layer and joint coordinates.</li></ul>", f"{PRE}-notrun")


def links():
    code = " · ".join(f'<a href="{GH}{p}">{p.split("/")[-1]}</a>' for p in
                      ["invert/stage_length.py", "invert/stage_decode.py", "invert/dm.py", "site/xsite/gen_rep_inversion.py"])
    return (f'Code: {code}. Specification: <a href="{GH}invert/SPEC.md">SPEC.md</a>. Archived long page, with every table and the '
            'variants not shown here: <a href="#experiments/x-inv-back">Can the map be run backwards?</a>')


def answer():
    return (f"<strong>The predicted class often survives a poor reconstruction: at layer 5, {tk('kept.f.l5')} top-1 agreement, "
            f"cosine similarity at most {dk('krr', 'cos', 5)} (rank-{tk('proj.k')} PCA: {wk('pca', 5, 'cos')}). Own-layer "
            f"coordinates: {ctk('own', 'nn1', 'agree', 5)}.</strong>")


def card():
    c = {"answer": re.sub(r"<[^>]+>", "", answer()),
         "numbers": [
             f"{tk('kept.f.l5')} top-1 agreement at layer 5 for the 1-NN copy, at cosine similarity {tk('cos.f.l5')}",
             f"{ctk('own', 'nn1', 'agree', 5)} with the layer’s own coordinates at layer 5; layers 1–5: {rk('own')} against "
             f"{rk('joint8')} for joint coordinates on the same probe",
             f"{dk('krr', 'cos', 5)} highest cosine similarity at layer 5 (kernel ridge, {dk('krr', 'agree', 5)} top-1 agreement); "
             f"rank-{tk('proj.k')} PCA of the true activation: {wk('pca', 5, 'cos')}",
             f"{dk('krr', 'cos', 10)} against {dk('pca', 'cos', 10)} at layer 10",
             f"{ok_('chance')} for mean ablation",
         ],
         "figure": fig_scatter(small=True)}
    pins = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (F.src["inv"][0], SRC_PAY)}
    return {"card": c, "pins": pins, "archive": AV}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    derived()
    page = rep.report(ENTRY, TITLE, answer(), [rep.COUPLE], summary(), panels(), numbers(), definitions(), links(), PRE)
    foot = '<p class="x-links">'
    assert page.count(foot) == 1
    page = page.replace(foot, not_run() + "\n" + foot)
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
