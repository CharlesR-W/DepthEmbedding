"""Report `clusters`: are the clusters units the network treats alike?

Replaces the long pages `sets-depth`, `sets-training`, `cg-patching` and the cluster cards of `round-2026-12-10` (all stay on
disk as the audited sources).  Every number is copied from an old entry's facts file or computed here from a saved payload
(`cg/results/pooled.json`, the k-means payloads under `site/assets/talk/sets/`, `robustness.measurements.json`) and registered
as a fact; nothing is typed here.  Standard library only.

    uv run python site/xsite/gen_rep_clusters.py            # writes the fragment, the facts and the card
    uv run python site/xsite/gen_rep_clusters.py --check    # exit 1 if any of the three is out of date
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rep  # noqa: E402
import round_schem as RS  # noqa: E402
from rep import COL, L, T, f1, rnd  # noqa: E402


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
ENTRY, PRE = "clusters", "rc"
TITLE = "Are the clusters units the network treats alike?"
PAGE = ROOT / f"site/content/experiments/{ENTRY}.html"
OUT_FACTS = ROOT / f"site/assets/x/{ENTRY}.facts.json"
OUT_CARD = ROOT / f"site/assets/x/{ENTRY}.json"
GH = "https://github.com/CharlesR-W/DepthEmbedding/blob/talk-tab/"
SETS = ROOT / "site/assets/talk/sets"
SRC = {"pooled": ROOT / "cg/results/pooled.json", "carry": ROOT / "cg/results/carry.json", "chi2": SETS / "chi2.json", "km": SETS / "supra_sets_kmeans_k12.json",
       "tr10": SETS / "train_sets_b9_lin_kmeans_k12.json", "tr6": SETS / "train_sets_b5_lin_kmeans_k12.json",
       "meas": ROOT / "site/assets/x/robustness.measurements.json"}
J = {k: json.loads(p.read_text()) for k, p in SRC.items()}
SRC["kmw"] = SETS / J["km"]["weights"]["file"]
REL = {k: str(p.relative_to(ROOT)) for k, p in SRC.items()}

F = rep.Facts(ENTRY)
F.source("cg", "cg-patching")
F.source("tr", "sets-training")
F.source("rob", "robustness")

# colours: one thing, one colour, on every plot of this page
C_JOINT, C_OWN, C_MICH, C_OUT, C_RAND = COL["default"], "var(--x-set-c100)", "var(--x-set-anim)", "var(--x-set-veh)", COL["null"]
C_L10 = "var(--x-set-in32)"                       # layer 10's clusters used at every layer
HALO = ";paint-order:stroke;stroke:var(--bg);stroke-width:3.5px;stroke-linejoin:round"      # a number that has to sit on a line
KLJ = "KL" + sub("joint")
# One letter for the statistic on the whole page: r with its baseline as subscript, r_B = mean ln(KL / KL_B) at matched displacement.
RS_ = lambda b: "r" + sub(b)                                       # in SVG text
RH = lambda b: f"r<sub>{b}</sub>"                                  # in HTML
MICH = "Michaud et al. (adapted)"
SPEC = (ROOT / "cg/SPEC.md").read_text()
_m = re.search(r'<a href="(https://arxiv\.org/abs/[\d.]+)">(Michaud et al\. \(\d{4}\))</a>', (ROOT / "site/content/experiments/robustness.html").read_text())
MICH_CITE = f'<a href="{_m.group(1)}">{_m.group(2)}</a>'            # the citation as the audited robustness page gives it


def note(*lines):
    """Lines under a schematic; HTML (the kit's `rep.note` escapes, and subscripts only Latin letters)."""
    return '\n<p class="rp-note">' + "<br>".join(lines) + "</p>"


def span(ls):
    """Layers as text: consecutive runs joined by an en dash."""
    runs, ls = [], sorted(ls)
    for l in ls:
        if runs and l == runs[-1][1] + 1:
            runs[-1][1] = l
        else:
            runs.append([l, l])
    return ", ".join(str(a) if a == b else f"{a}–{b}" if b > a + 1 else f"{a}, {b}" for a, b in runs)


def fmt(v, places):
    s = rnd(v, places)
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "−")


def num(key, value, text, source):
    """Register a number derived here (once); return its value."""
    if key not in F.out:
        F.new(key, value, text, source)
    return value


def cp(ns, key):
    F.cp(ns, key)
    return f"{ns}.{key}"


tx = lambda ns, key: F.t(cp(ns, key))          # text of a copied fact, for SVG labels
tk = lambda ns, key: F.tok(cp(ns, key))        # page token of a copied fact
K = F.tok
t_ = F.t


# ---------------------------------------------------------------- centroid replacement, per layer (cg/results/pooled.json)
PO = J["pooled"]["pooled"]
SITE = {1: "stem", **{l: f"b{l - 1}" for l in range(2, 11)}}
LAYERS = list(range(2, 11))                       # the joint arm needs at least two layers, so it starts at layer 2
ARM = {"joint": "td_pairs", "own": "persite", "mich": "sc_act", "logit": "logit", "full": "td_full_src", "rand": "rand"}
ARM_NAME = {"joint": "joint embedding, Φ refitted on layers 1 … ℓ", "own": "layer ℓ’s own clusters", "mich": MICH, "logit": "k-means on logits",
            "full": "joint embedding of all layers incl. logits, images assigned from layer ℓ", "rand": "random (joint embedding’s labels, shuffled)"}
LL = f"{LAYERS[0]}–{LAYERS[-1]}"                    # "2–10"
STAT = {"vsjoint": "vs_ref", "vsrand": "vs_rand", "top1": "kept_a1"}


def qkey(kind, arm, l, field="mean"):
    return f"{kind}.{arm}.l{l}" + ("" if field == "mean" else "." + field.replace("n_", ""))


def q(kind, arm, l, field="mean"):
    """One cell of pooled.json at the target of 32 clusters, registered as a fact. None where the arm was not run."""
    c = PO[SITE[l]]["32"].get(ARM[arm])
    if c is None or STAT[kind] not in c["raw"]:
        return None
    if kind == "vsjoint":
        assert c["ref"] == "td_pairs", (l, arm, c["ref"])
    v = c["raw"][STAT[kind]][field]
    return num(qkey(kind, arm, l, field), v, str(v) if field.startswith("n_") else fmt(v, 2),
               f"{REL['pooled']}:pooled[{SITE[l]}][32][{ARM[arm]}].raw.{STAT[kind]}.{field}")


def qt(kind, arm, l, field="mean"):
    q(kind, arm, l, field)
    return t_(qkey(kind, arm, l, field))


def qk(kind, arm, l, field="mean"):
    q(kind, arm, l, field)
    return K(qkey(kind, arm, l, field))


def curve(kind, arm):
    return [(l, q(kind, arm, l)) for l in LAYERS if q(kind, arm, l) is not None]


def patch_facts():
    reps = F.cp("cg", "rep.n")
    own = {l: q("vsjoint", "own", l) for l in LAYERS}
    num("own.below.layers", sum(v < 0 for v in own.values()), str(sum(v < 0 for v in own.values())),
        "layers 2–10 at which pooled[b*][32][persite].raw.vs_ref.mean < 0")
    num("layers.n", len(LAYERS), str(len(LAYERS)), "layers 2–10, where the joint arm (td_pairs) was run")
    sig = [l for l in LAYERS if q("vsjoint", "own", l, "n_below") == reps]
    num("own.sig.layers", len(sig), str(len(sig)), "layers 2–10 at which all replicates have a 95% bootstrap interval below 0 (persite vs_ref n_below)")
    F.new("own.sig.list", sig, ", ".join(map(str, sig)), "those layers")
    lmin = min(own, key=own.get)
    assert lmin == 9, "the largest gap is no longer at layer 9: rewrite the labels"
    assert all(v < 0 for v in own.values()), "the pooled mean is no longer below 0 at every layer: rewrite the summary caption"
    zero = [l for l in LAYERS if q("vsjoint", "own", l, "max") >= 0]
    F.new("own.zero.list", zero, span(zero), "layers 2–10 at which the highest replicate of persite vs_ref is ≥ 0 (the replicate range reaches 0)")
    F.new("own.sig.span", sig, span(sig), "= own.sig.list")
    rest = [v for l, v in own.items() if l != lmin]
    num("own.rest.min", min(rest), fmt(min(rest), 2), "min over the layers other than 9 of persite vs_ref.mean")
    num("own.rest.max", max(rest), fmt(max(rest), 2), "max over the layers other than 9 of persite vs_ref.mean")
    num("layers.first", LAYERS[0], str(LAYERS[0]), "first layer at which the joint arm (td_pairs) was run")
    num("layers.last", LAYERS[-1], str(LAYERS[-1]), "last layer at which centroid replacement was run")
    m = re.search(r"n_init=(\d+)\); held-out images by a\s+(\d+)-NN vote", SPEC)
    m2 = re.search(r"one centred source site and n_init=(\d+), where upstream uses\s+uncentred concatenated activations and n_init=(\d+)", SPEC)
    assert m and m2 and m.group(1) == m2.group(1) and int(m.group(2)) == int(F.cp("cg", "k.vote"))
    num("mich.starts", int(m.group(1)), m.group(1), "cg/SPEC.md: sc_act, n_init")
    num("mich.upstream.starts", int(m2.group(2)), m2.group(2), "cg/SPEC.md: upstream n_init")
    # from which layer on is the joint arm below random in every replicate?
    ok = [l for l in LAYERS if q("vsrand", "joint", l, "n_below") == reps]
    first = min(l for l in LAYERS if all(m in ok for m in LAYERS if m >= l))
    num("rand.first", first, str(first), "smallest ℓ such that at every layer ≥ ℓ all replicates of td_pairs have a 95% interval below random (vs_rand n_below)")
    early = [l for l in LAYERS if l < first]
    F.new("rand.early.list", early, f"{early[0]}–{early[-1]}", "layers 2–10 before that")
    num("rand.early.max", max(q("vsrand", "joint", l) for l in early), fmt(max(q("vsrand", "joint", l) for l in early), 2),
        "max of td_pairs vs_rand.mean over those layers")
    num("rand.early.min", min(q("vsrand", "joint", l) for l in early), fmt(min(q("vsrand", "joint", l) for l in early), 2),
        "min of td_pairs vs_rand.mean over those layers")
    late = [q("vsrand", "joint", l) for l in LAYERS if l >= first]
    num("rand.late.max", max(late), fmt(max(late), 2), "max of td_pairs vs_rand.mean over the layers from rand.first on")
    num("rand.late.min", min(late), fmt(min(late), 2), "min of td_pairs vs_rand.mean over the layers from rand.first on")
    assert abs(math.exp(-q("vsrand", "joint", 9)) - float(F.cp("cg", "td.l9.times"))) < 1e-6
    assert late == sorted(late, reverse=True), "r_random of the joint arm no longer falls with depth: rewrite the verdict (range ↔ layers)"
    for key, v in (("rand.times.first", late[0]), ("rand.times.last", late[-1])):
        x = math.exp(-v)
        num(key, x, f"{x:.2g}" if x < 10 else f"{x:.0f}", "exp(−r_random) of td_pairs at layer rand.first / at the last layer: ratio of geometric-mean KLs, random ÷ joint")
    for arm in ("logit", "full"):                      # the wording says the output-informed controls do better at layer 9
        assert q("vsjoint", arm, 9) < own[9] < 0, arm


def fig_direct(mode):
    """r_joint = mean ln(KL / KL_joint) at matched displacement, by layer. mode: 'lead' (summary) or 'card' (overview)."""
    card_ = mode == "card"
    own, mich = curve("vsjoint", "own"), curve("vsjoint", "mich")
    tip = lambda arm: f"{ARM_NAME[arm]}: mean ln(KL / KL_joint)"
    ser = [{"pts": own, "colour": C_OWN, "width": 2.6, "label": "layer’s own" if card_ else "layer ℓ’s own clusters", "dots": True, "title": tip("own")}]
    if not card_:
        ser.insert(0, {"pts": mich, "colour": C_MICH, "width": 1.7, "label": MICH, "dots": True, "title": tip("mich")})

    def under(X, Y):
        return [L(X(l), Y(q("vsjoint", "own", l, "min")), X(l), Y(q("vsjoint", "own", l, "max")),
                  f"stroke:{C_OWN};stroke-width:6;opacity:.28;stroke-linecap:round") for l in LAYERS]

    lo9 = q("vsjoint", "own", 9, "min")
    ink = f"fill:{C_OWN};font-weight:650"
    label = (f"Line chart by layer, {LAYERS[0]} to {LAYERS[-1]}: r joint, the mean log ratio of the KL divergence after centroid replacement "
             "with another clustering to that with the clusters of the joint embedding refitted on layers 1 to l, at matched "
             "displacement. Below 0 means the other clustering changes the output less. Each layer's own clusters: "
             + ", ".join(f"{qt('vsjoint', 'own', l)} at layer {l}" for l in LAYERS) + ".")
    if card_:
        yax = {"lo": -1.2, "hi": .3, "ticks": [-1, -.5, 0], "label": f"ln(KL / {KLJ}), matched displacement"}
        return rep.lineplot(ser, rep.ax_layer(tail=(), blocks="residual blocks"), yax, label=label, under=under, W=320, Ht=190,
                            left=30, right=96, maxw=400, hrefs=[(0, "0 = joint embedding", {"colour": C_JOINT, "dy": -7})],
                            notes=[(9, lo9 - .16, qt("vsjoint", "own", 9), "middle", ink)])
    label += f" {MICH} spectral clustering: " + ", ".join(qt("vsjoint", "mich", l) for l in LAYERS) + "."
    yax = {"lo": -1.2, "hi": .42, "ticks": [-1, -.5, 0], "label": f"{RS_('joint')} = mean ln(KL / {KLJ}) at matched displacement",
           "sub": "below 0: changes the output less than the joint embedding’s clusters"}
    return rep.lineplot(ser, rep.ax_layer(tail=()), yax, label=label, under=under, W=520, Ht=300, left=34, right=160, leaders=True,
                        hrefs=[(0, "0 = joint embedding (Φ refitted on layers 1 … ℓ)", {"colour": C_JOINT, "dy": -14})],
                        notes=[(9, lo9 - .12, qt("vsjoint", "own", 9), "middle", ink)])


OUT_NOTE = ("dashed: output-informed", "(clustered on the logits)")
out_note = lambda x, y, dy: [(x, y - i * dy, t, "start", f"fill:{C_OUT};font-weight:600") for i, t in enumerate(OUT_NOTE)]


def fig_rand():
    ser = [{"pts": curve("vsrand", "logit"), "colour": C_OUT, "width": 1.6, "dash": "5 3", "label": "k-means on logits", "title": "k-means on logits (output-informed)"},
           {"pts": curve("vsrand", "own"), "colour": C_OWN, "width": 2.1, "label": "layer ℓ’s own", "dots": True, "title": "layer ℓ’s own clusters"},
           {"pts": curve("vsrand", "joint"), "colour": C_JOINT, "width": 2.6, "label": "joint embedding", "dots": True, "title": "joint embedding"}]
    yax = {"lo": -6, "hi": 1.4, "ticks": [-6, -4, -2, 0], "label": f"{RS_('random')} = mean ln(KL / KL{sub('random')}) at matched displacement",
           "sub": "below 0: changes the output less than random clusters"}
    label = (f"Line chart by layer, {LAYERS[0]} to {LAYERS[-1]}: r random, the mean log ratio of the KL divergence after centroid replacement "
             "to that with random clusters (the joint embedding's labels, shuffled), at matched displacement. Clusters of the joint embedding: "
             + ", ".join(f"{qt('vsrand', 'joint', l)} at layer {l}" for l in LAYERS) + ". Layer's own clusters: "
             + ", ".join(qt("vsrand", "own", l) for l in LAYERS) + ". k-means on logits, output-informed: "
             + ", ".join(qt("vsrand", "logit", l) for l in LAYERS) + ".")
    return rep.lineplot(ser, rep.ax_layer(tail=()), yax, label=label, W=446, Ht=320, left=30, right=118, leaders=True,
                        hrefs=[(0, "0 = random clusters", {"dy": -6, "side": "right"})],
                        notes=[(9.12, q("vsrand", "joint", 9) + .42, qt("vsrand", "joint", 9), "start", f"fill:{C_JOINT};font-weight:650"),
                               *out_note(1.15, -4.7, .44)])


def fig_top1():
    ser = [{"pts": curve("top1", "rand"), "colour": C_RAND, "width": 1.6, "dash": "5 3", "label": "random clusters", "title": "random clusters"},
           {"pts": curve("top1", "own"), "colour": C_OWN, "width": 2.1, "label": "layer ℓ’s own", "dots": True, "title": "layer ℓ’s own clusters"},
           {"pts": curve("top1", "joint"), "colour": C_JOINT, "width": 2.6, "label": "joint embedding", "dots": True, "title": "joint embedding"}]
    yax = {"lo": 0, "hi": 1, "ticks": [0, .5, 1], "label": "top-1 agreement after full replacement",
           "sub": "share of held-out images whose predicted class is unchanged"}
    label = (f"Line chart by layer, {LAYERS[0]} to {LAYERS[-1]}: share of held-out images whose top-1 class is unchanged after the activation "
             "is replaced by its cluster's mean, alpha = 1. Clusters of the joint embedding: "
             + ", ".join(f"{qt('top1', 'joint', l)} at layer {l}" for l in LAYERS) + ". Layer's own clusters: "
             + ", ".join(qt("top1", "own", l) for l in LAYERS) + ". Random clusters, the joint embedding's labels shuffled: "
             + ", ".join(qt("top1", "rand", l) for l in LAYERS) + ".")
    return rep.lineplot(ser, rep.ax_layer(tail=()), yax, label=label, W=446, Ht=320, left=30, right=118, leaders=True,
                        notes=[(8.9, q("top1", "own", 9) + .05, qt("top1", "own", 9), "end", f"fill:{C_OWN};font-weight:650"),
                               (9.1, q("top1", "joint", 9) - .1, qt("top1", "joint", 9), "start", f"fill:{C_JOINT};font-weight:650")])


# ---------------------------------------------------------------- schematics
def alphas():
    """The α values as cg/stage_cg.py ran them (copied fact), as numbers."""
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(F.cp("cg", "alphas")))]


def fig_swap():
    old = lambda a, b: f"y = ln( D{RS.sub(a)} / D{RS.sub(b)} ),   D = KL(p ‖ p̃)"
    s = reworded(RS.sch_centroid(), [
        (f"μ{RS.sub('C')}: its cluster’s mean", f"μ{RS.sub('A')}: its cluster’s mean"),
        (f"μ{RS.sub('R')}: random set, same size,", f"μ{RS.sub('B')}: its cluster’s mean in"),
        ("same distance moved", "the baseline clustering B"),
        ("p before, p̃ after", "p before, p′ after"),
        (old("C", "R"), f"{RS_('B')} = mean ln( KL{sub('A')} / KL{sub('B')} )"),
    ], drop_note=True, aria="Schematic: at layer l an image's activation x is moved toward the mean of its cluster in clustering A or, in a "
                            "separate run, toward the mean of its cluster in a baseline clustering B by the same displacement; the remaining "
                            "layers run and the class probabilities change from p to p prime. r B is the mean log ratio of the two KL "
                            "divergences KL(p, p prime); the baseline B is named in each chart's title.")
    return s + note(f"x → x + α(μ − x), α = {tx('cg', 'alphas')}; μ = mean of the image’s cluster at layer ℓ",
                    "KL<sub>A</sub> = KL(p ‖ p′) when x moves toward μ<sub>A</sub>; B = the baseline named in each chart’s title; "
                    "r<sub>B</sub> &lt; 0: A changes the output less",
                    f"about {tx('cg', 'k.target')} clusters per layer, fitted on {tx('cg', 'img.fit')} images; scored on {tx('cg', 'img.eval')} others")


def fig_matched():
    """What the plotted ratio averages: two α-curves of ln KL against displacement, compared on a shared grid of displacements."""
    W, b = 400, []
    x0, x1, yb, yt = 50, 372, 150, 22
    X = lambda d: x0 + d * (x1 - x0)
    A = [(.24, 104), (.48, 80), (.72, 58), (.96, 40)]          # the reference clustering (joint embedding)
    B = [(.18, 138), (.36, 122), (.54, 103), (.72, 82)]        # another clustering
    al = alphas()
    assert len(al) == len(A) == len(B), "one point per α"
    yat = lambda P, d: next(ya + (yb_ - ya) * (d - da) / (db - da) for (da, ya), (db, yb_) in zip(P, P[1:]) if da <= d <= db)
    b.append(L(x0, yb, x1 + 8, yb)), b.append(L(x0, yb, x0, yt - 6))
    b.append(T(x0 + 7, yt, "ln KL(p ‖ p′)", "xch-end", "start", "fill:var(--ink-2)"))
    b.append(T(x1 + 8, yb + 32, "displacement δ = α‖μ − x‖ / σ" + sub("ℓ"), "xch-end", "end", "fill:var(--ink-2)"))
    lo, hi = max(A[0][0], B[0][0]), min(A[-1][0], B[-1][0])
    b.append(f'<rect x="{f1(X(lo))}" y="{yt}" width="{f1(X(hi) - X(lo))}" height="{yb - yt}" style="fill:var(--fg);opacity:.06"/>')
    n = F.cp("cg", "grid.n")
    for i in range(n):
        d = lo + (hi - lo) * i / (n - 1)
        b.append(L(X(d), yat(A, d), X(d), yat(B, d), "stroke:var(--fg);stroke-width:1.2;stroke-dasharray:2 2"))
        b.append(L(X(d), yb, X(d), yb + 4, "stroke:var(--fg);stroke-width:1.2"))
    for P, col in ((A, C_JOINT), (B, C_OWN)):
        b.append(f'<path d="M{"L".join(f"{f1(X(d))},{y}" for d, y in P)}" style="fill:none;stroke:{col};stroke-width:2.2"/>')
        b.extend(rep.C(X(d), y, 3.6, col) for d, y in P)
    b.append(T(X(A[-1][0]) - 4, A[-1][1] - 9, "joint embedding", "xch-end", "end", f"fill:{C_JOINT};font-weight:650"))
    b.append(T(X(B[-1][0]) + 9, B[-1][1] + 14, "another clustering", "xch-end", "start", f"fill:{C_OWN};font-weight:650"))
    b.append(T(X(A[0][0]) - 5, A[0][1] - 8, f"α = {al[0]:g}", "xch-end", "end")), b.append(T(X(A[-1][0]) + 7, A[-1][1] + 4, f"{al[-1]:g}", "xch-end"))
    b.append(T(X(lo) - 2, yb + 17, f"{n} displacements both curves reach", "xch-end", "start", "fill:var(--fg)"))
    b.append(rep.formula(W / 2, yb + 60, f"{RS_('joint')} = mean over δ and images of  ln( KL(δ) / {KLJ}(δ) )", "middle", 14))
    s = rep.svg(W, yb + 70, "Schematic: log KL divergence against displacement for two clusterings, each a curve through the "
                f"{len(al)} values of alpha. The curves are compared at {n} displacements that both reach; the plotted value is the mean "
                "of the log KL ratio over those displacements and over images.", 520, b)
    return s + note("matched displacement: the two clusterings are compared at equal distance moved, δ",
                    "σ<sub>ℓ</sub>: root-mean-square distance of layer ℓ’s activations from their mean; ln KL is interpolated linearly in δ",
                    f"then the mean over {tx('cg', 'rep.n')} replicates = {tx('cg', 'rep.seeds')} seeds × {tx('cg', 'rep.splits')} "
                    "fit/score splits (both seeds use the same images)")


def fig_arms():
    """Which layers each clustering reads; ℓ is the layer whose activation is replaced."""
    W, bx0, bs, st, ell, rh, y0 = 474, 280, 12, 15.4, 9, 33, 52
    rows = [("joint embedding", "k-means on Φ refitted on layers 1 … ℓ", C_JOINT, range(1, ell + 1), None),
            ("layer ℓ’s own clusters", "k-means on its own graph’s eigenvectors", C_OWN, [ell], None),
            (MICH, "spectral clustering of activations", C_MICH, [ell], None),
            ("k-means on logits", "output-informed: it reads the output", C_OUT, [NL], "5 3"),
            ("random", "the joint embedding’s labels, shuffled", C_RAND, [], "5 3")]
    bx = lambda i: bx0 + (i - 1) * st
    b = [T(bx0, 12, "layers the clustering reads", "xch-label")]
    for i, s_ in ((1, "1"), (ell, "ℓ"), (NL, "logits")):
        b.append(T(bx(i) + bs / 2, 32, s_, "xch-end", "middle", "fill:var(--fg);font-weight:650" if i == ell else ""))
    b.append(f'<rect x="{f1(bx(ell) - 2.5)}" y="38" width="{bs + 5}" height="{rh * len(rows)}" rx="4" style="fill:var(--fg);opacity:.07"/>')
    for r, (name, what, col, reads, dash) in enumerate(rows):
        y = y0 + r * rh
        d = f";stroke-dasharray:{dash}" if dash else ""
        b.append(L(8, y + 2, 30, y + 2, f"stroke:{col};stroke-width:2.4{d}"))
        b.append(T(38, y + 4, name, "xch-label", "start", f"fill:{col if col != C_RAND else 'var(--ink-2)'}"))
        b.append(T(38, y + 18, what, "xch-end"))
        for i in range(1, NL + 1):
            on = i in reads
            b.append(f'<rect x="{f1(bx(i))}" y="{y - 4}" width="{bs}" height="{bs}" rx="2.5" style="fill:{col if on else "none"};'
                     f'stroke:{col if on else "var(--mute)"};stroke-width:1;opacity:{1 if on else .45}"/>')
    return rep.svg(W, y0 + rh * len(rows) - 6, f"Schematic: which of the {NL} layers each clustering reads when the activation at layer l is "
                   "replaced. Joint embedding: k-means on the embedding refitted on layers 1 to l. Layer l's own clusters: k-means on its "
                   "own graph's eigenvectors. Michaud et al., adapted: spectral clustering of layer l's activations. k-means on the "
                   "logits: output-informed. Random: the joint embedding's labels, shuffled.", 560, b
                   ) + note("ℓ = the layer whose activation is replaced. Φ is refitted for each ℓ, so the joint embedding cannot read layers after ℓ.",
                            "Layer 1 is left out: one layer’s joint embedding is that layer alone.")


# ---------------------------------------------------------------- the 12 clusters through depth (k-means payload)
def depth_data():
    kk = J["km"]
    raw = gzip.decompress(SRC["kmw"].read_bytes())
    k, nl, n = kk["weights"]["shape"]
    assert len(raw) == k * nl * n and kk["weights"]["dtype"] == "uint8"
    lab = []
    for l in range(nl):
        row = []
        for i in range(n):
            hit = [c for c in range(k) if raw[c * nl * n + l * n + i]]
            assert len(hit) == 1, "the k-means weights are not a hard partition"
            row.append(hit[0])
        lab.append(row)
    for c in range(k):
        assert [lab[l].count(c) for l in range(nl)] == kk["sets"][c]["size_by_slice"], c
    return lab, k, nl, n


LAB, NK, NL, NI = depth_data()


def depth_facts():
    src = f"{REL['kmw']} (hard k-means labels of the (image, layer) pairs)"
    stay = []
    for l in range(NL - 1):
        a, j = Counter(LAB[l]), Counter(zip(LAB[l], LAB[l + 1]))
        v = sum(m * (m - 1) for m in j.values()) / sum(m * (m - 1) for m in a.values())
        stay.append(num(f"stay.l{l + 1}", v, fmt(100 * v, 0) + "%",
                        f"{src}: of the image pairs sharing a cluster at layer {l + 1}, the share sharing one at layer {l + 2}"))
    cut = min(range(NL - 1), key=lambda l: stay[l]) + 1
    num("cut.layer", cut, str(cut), "the layer ℓ at which stay.lℓ is smallest")
    rest = [v for l, v in enumerate(stay) if l + 1 != cut]
    num("stay.rest.min", min(rest), fmt(100 * min(rest), 0) + "%", "min of stay.lℓ over the other layers")
    num("stay.rest.max", max(rest), fmt(100 * max(rest), 0) + "%", "max of stay.lℓ over the other layers")
    early, late = set(LAB[0]), set(LAB[-1])
    assert not early & late and early | late == set(range(NK))
    num("early.n", len(early), str(len(early)), f"{src}: clusters present at layer 1")
    num("late.n", len(late), str(len(late)), f"{src}: clusters present at layer {NL}")
    in_early = [sum(c in early for c in row) / NI for row in LAB]
    mid = cut + 1
    assert NL == 2 * cut, "the cut is no longer at the middle of the chain: rewrite panel 1"
    num("early.last", cut, str(cut), "= cut.layer")
    num("late.first", mid + 1, str(mid + 1), "= cut.layer + 2")
    num("mid.layer", mid, str(mid), "= cut.layer + 1, the one layer in between")
    pct = lambda v: (fmt(100 * v, 0) if v < .995 or v == 1 else fmt(100 * v, 1)) + "%"       # never print 100% for less than all
    e_keep, l_keep = min(in_early[:cut]), min(1 - v for v in in_early[mid:])
    assert e_keep > .9 and l_keep > .9, "the clusters no longer split by depth: rewrite panel 1"
    num("early.keep", e_keep, pct(e_keep), f"{src}: smallest share, over layers 1 to {cut}, of a layer's images in the clusters present at layer 1")
    num("late.keep", l_keep, pct(l_keep), f"{src}: smallest share, over layers {mid + 1} to {NL}, of a layer's images in the clusters present at layer {NL}")
    num("mid.early", in_early[mid - 1], pct(in_early[mid - 1]), f"{src}: share of layer {mid}’s images in the clusters present at layer 1")
    num("nl", NL, str(NL), f"{REL['km']}:weights.shape[1]")
    num("nk", NK, str(NK), f"{REL['km']}:weights.shape[0]")
    num("ni", NI, f"{NI:,}", f"{REL['km']}:weights.shape[2]")
    num("pairs.n", NI * NL, f"{NI * NL:,}", "= ni × nl, the (image, layer) pairs")
    sl = J["km"]["slices"]
    assert sl[-2:] == ["pool", "logits"] and len(sl) == NL
    num("nl.conv", NL - 2, str(NL - 2), f"{REL['km']}:slices before 'pool' and 'logits' (stem and the residual blocks)")
    num("layers.pool", NL - 1, str(NL - 1), f"{REL['km']}:slices, position of 'pool'")


STAY_CUT = lambda: f"stay.l{F.v('cut.layer')}"


def cname(c):
    return J["km"]["sets"][c]["label"].split(": ", 1)[1]


def fig_flow():
    """Membership through depth: one column per layer, images stacked by cluster and coloured by class; bands = images moving."""
    W, Ht, left, right, top, bw, gap = 640, 410, 118, 112, 66, 11, 4
    yax = {"lo": 0, "hi": 1, "ticks": []}
    b, X, _, bot = rep._frame(rep.ax_layer(), yax, W, Ht, left, right, top, ytitle=False)
    b.append(T(0, 12, "share of same-cluster image pairs still in one cluster at the next layer", "xch-label"))
    x = 0                                             # the class legend, directly above the bars
    b.append(T(x, 53.5, "image class", "xch-end", "start", "fill:var(--fg)"))
    x += rep._tw("image class", 11.5) + 10
    for j, cls in enumerate(J["km"]["classes"]):
        b.append(f'<rect x="{f1(x)}" y="45" width="9" height="9" rx="2" style="fill:var(--c-class-{j})"/>')
        b.append(T(x + 12, 53.5, cls, "xch-end"))
        x += 12 + rep._tw(cls, 11.5) + 9
    assert x < W + 6, "the class legend is wider than the chart"
    cnt = [Counter(row) for row in LAB]
    s = (bot - top - (NK - 1) * gap) / NI
    pos = []
    for l in range(NL):
        occ = [c for c in range(NK) if cnt[l][c]]
        y = top + (bot - top - NI * s - (len(occ) - 1) * gap) / 2
        p = {}
        for c in occ:
            p[c] = (y, cnt[l][c] * s)
            y += cnt[l][c] * s + gap
        pos.append(p)
    cut = F.v("cut.layer")
    for l in range(NL - 1):
        xm = (X(l + 1) + X(l + 2)) / 2
        st = "fill:var(--fg);font-weight:700" if l + 1 == cut else "fill:var(--ink-2)"
        b.append(T(xm, 31, t_(f"stay.l{l + 1}"), "xch-end", "middle", st + ";font-size:11px"))
        fl = Counter(zip(LAB[l], LAB[l + 1]))
        xo, xi = X(l + 1) + bw / 2, X(l + 2) - bw / 2
        oo, ii = {c: y for c, (y, _) in pos[l].items()}, {c: y for c, (y, _) in pos[l + 1].items()}
        yo, yi = {}, {}
        for a in range(NK):
            for c in range(NK):
                if fl.get((a, c)):
                    yo[a, c] = oo[a]
                    oo[a] += fl[a, c] * s
        for c in range(NK):
            for a in range(NK):
                if fl.get((a, c)):
                    yi[a, c] = ii[c]
                    ii[c] += fl[a, c] * s
        for (a, c), m in sorted(fl.items()):
            h = m * s
            if h < .45:
                continue
            p0, p1 = yo[a, c], yi[a, c]
            b.append(f'<path d="M{f1(xo)},{f1(p0)}C{f1(xm)},{f1(p0)} {f1(xm)},{f1(p1)} {f1(xi)},{f1(p1)}V{f1(p1 + h)}'
                     f'C{f1(xm)},{f1(p1 + h)} {f1(xm)},{f1(p0 + h)} {f1(xo)},{f1(p0 + h)}Z" style="fill:var(--mute);opacity:.3"/>')
    for l in range(NL):
        for c, (y, h) in pos[l].items():
            sh = J["km"]["sets"][c]["class_by_slice"][l]
            yy = y
            for j, v in enumerate(sh):
                hh = h * v / sum(sh)
                if hh > .05:
                    b.append(f'<rect x="{f1(X(l + 1) - bw / 2)}" y="{f1(yy)}" width="{bw}" height="{f1(hh)}" style="fill:var(--c-class-{j})"/>')
                yy += hh
            b.append(f'<rect x="{f1(X(l + 1) - bw / 2)}" y="{f1(y)}" width="{bw}" height="{f1(h)}" style="fill:transparent">'
                     f"<title>layer {l + 1}, cluster “{cname(c)}”: {cnt[l][c]} images</title></rect>")
    for l, x, anchor in ((0, X(1) - bw / 2 - 6, "end"), (NL - 1, X(NL) + bw / 2 + 6, "start")):
        items = [[y + h / 2, c] for c, (y, h) in pos[l].items()]
        rep._spread(items, 12.5, top + 4, bot - 2)
        for y, c in items:
            b.append(T(x, y + 4, cname(c), "xch-end", anchor, "fill:var(--fg)"))
    b.append(T(X(1) - bw / 2 - 6, bot + 31, "clusters at layer 1", "xch-end", "end", "fill:var(--ink-2);font-style:italic"))
    b.append(T(X(NL) + bw / 2 + 6, bot + 31, "clusters at logits", "xch-end", "start", "fill:var(--ink-2);font-style:italic"))
    label = (f"Flow diagram over the {NL} layers. At each layer the {NI:,} probe images are stacked by cluster and coloured by class; grey "
             f"bands join the same images in consecutive layers. {t_('early.n')} clusters hold at least {t_('early.keep')} of the images of "
             f"each of layers 1 to {t_('early.last')} and {t_('late.n')} other clusters at least {t_('late.keep')} of each of layers "
             f"{t_('late.first')} to {NL}; layer {t_('mid.layer')} is divided. Share of same-cluster image pairs still in one cluster at the next layer: "
             + ", ".join(t_(f"stay.l{l + 1}") for l in range(NL - 1)) + ". Cluster names in the payload, early: "
             + "; ".join(cname(c) for c in pos[0]) + "; late: " + "; ".join(cname(c) for c in pos[NL - 1]) + ".")
    return rep.svg(W, Ht, label, 780, [x_ for x_ in b if x_])


CHI_ROWS = [("kmeans", "k-means on Φ"), ("class", "image class"), ("layer", "layer index"), ("random", "random partition")]
CHI_MORE = [("fiedler", "recursive Fiedler bisection"), ("seba", "SEBA, weight above 0.5"), ("seba_cm", "SEBA, largest positive weight"),
            ("seba_all", "SEBA, every pair assigned")]


def chi(part):
    """frac_bound of one partition of the supra walk at 12 blocks (the partition's own block count for class and layer)."""
    recs = [r for r in J["chi2"]["curves"] if r["operator"] == "supra_tstar" and r["partition"] == part]
    assert len(recs) == 1, part
    r = recs[0]
    i = r["k"].index(NK) if NK in r["k"] else 0
    assert len(r["k"]) == 1 or r["k"][i] == NK
    num(f"chi.{part}.blocks", r["n_blocks"][i], str(r["n_blocks"][i]), f"{REL['chi2']}:curves[supra_tstar, {part}].n_blocks at k = {r['k'][i]}")
    return num(f"chi.{part}", r["frac_bound"][i], fmt(r["frac_bound"][i], 2 if r["frac_bound"][i] >= .005 else 4),
               f"{REL['chi2']}:curves[supra_tstar, {part}].frac_bound at k = {r['k'][i]}")


def fig_chi():
    for p, _ in CHI_ROWS + CHI_MORE:
        chi(p)
    op = J["chi2"]["operators"]["supra_tstar"]
    num("chi.modes", op["n_modes"], str(op["n_modes"]), f"{REL['chi2']}:operators.supra_tstar.n_modes")
    m = re.search(r"random: .*?mean of (\d+) draws", J["chi2"]["notes"]["partitions"])
    num("chi.draws", int(m.group(1)), m.group(1), f"{REL['chi2']}:notes.partitions")
    cols = [{"title": ["χ² mutual information kept,", "as a share of its upper bound"], "lo": 0, "hi": 1, "ticks": [0, .5, 1], "get": chi,
             "fmt": lambda v: fmt(v, 2 if v >= .005 else 4)}]
    label = ("Dot plot: chi-squared mutual information between a pair's block and the pair reached by one step of the joint walk, as a "
             "share of an upper bound on what any partition with that many blocks can keep. " +
             "; ".join(f"{lab}, {t_(f'chi.{p}.blocks')} blocks: {t_(f'chi.{p}')}" for p, lab in CHI_ROWS) + ".")
    return rep.rowplot(CHI_ROWS, cols, label=label, W=370, lw=150, rh=38,
                       row_sub={p: f"{t_(f'chi.{p}.blocks')} blocks" for p, _ in CHI_ROWS},
                       row_colour=lambda p: C_JOINT if p == "kmeans" else COL["seed"] if p != "random" else "var(--ink-2)")


# ---------------------------------------------------------------- one partition for all layers (cg-patching facts ← carry.json)
FIX = [("l10", "layer 10’s clusters, used at every layer"), ("logit", "k-means on logits"),
       ("a1", "joint embedding, one label per image (one fixed partition)"),
       ("a2", "joint embedding, relabelled per layer (one k-means over (image, layer) pairs; not one partition)")]
FIX_MORE = [("l9", "layer 9’s clusters"), ("pca", "k-means on per-layer PCA coordinates, concatenated"),
            ("walk", "k-means on the walk averaged over layers, no coupling"), ("a2nl", "joint, relabelled per layer, without the logits"),
            ("a1nl", "joint, one label per image, without the logits"), ("pcanl", "PCA coordinates, without the logits"),
            ("walknl", "averaged walk, without the logits")]


def fig_fixed_sch():
    s = reworded(RS.sch_carry(), [
        ("one partition, carried", "one partition, held fixed"),
        (f"z = ln( D{RS.sub('carried')} / D{RS.sub('own')} )  at equal distance moved",
         f"{RS_('own')} = mean ln( KL{sub('fixed')} / KL{sub('own')} ), matched displacement"),
    ], drop_note=True, aria="Schematic: a grid of images by layers coloured by cluster. Left: one partition held fixed across layers. "
                            "Right: k-means fitted separately at each layer, the baseline. r own is the mean log ratio of the KL "
                            "divergence after centroid replacement with the fixed partition to that with the layer's own clusters, at "
                            "matched displacement.")
    return s + note("KL after centroid replacement at one layer; the centroid is the cluster’s mean at that layer",
                    f"r<sub>own</sub> at each of layers {LL} ({tx('cg', 'carry.rep.n')} replicates); below 0: the fixed partition changes the output less")


W32 = J["carry"]["by_k"]["32"]["rules"]["W"]
FIXP = {"l10": "b_b9", "logit": "e_logit", "a2": "a2_pairs", "a1": "a1_traj"}


def z(key, l):
    """r_own of one fixed partition at one layer, pooled over the replicates."""
    v = W32[FIXP[key]]["per_layer"][SITE[l]]["regret"]
    return num(f"fixed.{key}.l{l}", v, fmt(v, 2), f"{REL['carry']}:by_k[32].rules.W[{FIXP[key]}].per_layer[{SITE[l]}].regret")


def fixed_facts():
    bar = float(F.cp("cg", "carry.bar"))
    for key in FIXP:                                  # the per-layer values are the ones the copied summaries were made from
        zs = [z(key, l) for l in LAYERS]
        assert abs(sum(zs) / len(zs) - float(F.cp("cg", f"carry.k32.{key}.mean"))) < 1e-9, key
        assert abs(max(zs) - float(F.cp("cg", f"carry.k32.{key}.worst"))) < 1e-9, key
    other = [z("l10", l) for l in LAYERS if l != 10]
    assert z("l10", 10) == 0 and SITE[10] == "b9", "layer 10's clusters are the layer's own at layer 10"
    num("fixed.l10.worst_other", max(other), fmt(max(other), 2), f"max of {REL['carry']}:by_k[32].rules.W[b_b9].per_layer[*].regret over layers 2–9")
    a1 = {l: z("a1", l) for l in LAYERS}
    lw = max(a1, key=a1.get)
    num("fixed.a1.worst_layer", lw, str(lw), "the layer at which fixed.a1.lℓ is largest")
    # the wording: the one fixed joint partition fails the limit set before the run, the relabelled family is inside it
    assert max(a1.values()) > bar > max(z("a2", l) for l in LAYERS), "rewrite the fixed-partition verdict"
    assert float(F.cp("cg", "carry.k32.l10.mean")) < float(F.cp("cg", "carry.k32.a1.mean")) < 0, "rewrite the fixed-partition title"
    return bar


def fig_fixed():
    bar = fixed_facts()
    line = lambda key: [(l, z(key, l)) for l in LAYERS]
    ser = [{"pts": line("logit"), "colour": C_OUT, "width": 1.6, "dash": "5 3", "label": "k-means on logits", "title": "k-means on logits (output-informed)"},
           {"pts": line("l10"), "colour": C_L10, "width": 2.2, "label": "layer 10’s clusters", "dots": True, "title": "layer 10’s clusters"},
           {"pts": line("a2"), "colour": C_JOINT, "width": 1.3, "label": "joint, relabelled per layer", "title": "joint embedding, relabelled per layer (not one partition)"},
           {"pts": line("a1"), "colour": C_JOINT, "width": 2.7, "label": "joint, one label per image", "dots": True, "title": "joint embedding, one label per image"}]
    yax = {"lo": -2.1, "hi": 1.8, "ticks": [-2, -1, 0, 1], "label": f"{RS_('own')} = mean ln(KL / KL{sub('own')}) at matched displacement",
           "sub": "below 0: changes the output less than that layer’s own clusters"}
    names = {"l10": "layer 10's clusters", "logit": "k-means on logits, output-informed", "a2": "joint embedding relabelled per layer, not one partition",
             "a1": "joint embedding, one label per image"}
    label = (f"Line chart by layer, {LAYERS[0]} to {LAYERS[-1]}: r own, the log KL ratio of a partition held fixed across layers to each "
             "layer's own clusters, at matched displacement. "
             + " ".join(f"{names[k_]}: " + ", ".join(t_(f"fixed.{k_}.l{l}") for l in LAYERS)
                        + f"; mean {tx('cg', f'carry.k32.{k_}.mean')}, worst layer {tx('cg', f'carry.k32.{k_}.worst')}." for k_ in FIXP))
    lw = F.v("fixed.a1.worst_layer")
    marks = [{"x": l, "y": v, "colour": C_JOINT, "hollow": True, "r": 3, "title": f"joint, relabelled per layer {rnd(v, 3)}"} for l, v in line("a2")]
    marks.append({"x": lw, "y": z("a1", lw), "colour": C_JOINT, "label": t_(f"fixed.a1.l{lw}"), "dx": -9, "dy": 4, "anchor": "end", "ink": C_JOINT})
    return rep.lineplot(ser, rep.ax_layer(tail=()), yax, label=label, W=512, Ht=340, left=30, right=184, leaders=True, marks=marks,
                        hrefs=[(0, "0 = each layer’s own clusters", {"colour": C_OWN, "dy": -6}),
                               (bar, f"limit set before the run for the worst layer: {tx('cg', 'carry.bar')}", {"dy": -6})],
                        notes=[*out_note(1.15, -1.62, .23),
                               (1.15, 1.52, "hollow dots: relabelled per layer,", "start", f"fill:{C_JOINT}"),
                               (1.15, 1.29, "not one partition", "start", f"fill:{C_JOINT}")])


# ---------------------------------------------------------------- during training (k-means payloads of the checkpoint chain)
class LogTick(float):
    """A tick at log10(value) that prints the value."""

    def __format__(self, spec):
        return f"{10 ** float(self):g}"


def train(layer):
    t = J[f"tr{layer}"]
    steps, n = t["steps"], t["n"]
    assert t["site"] == f"b{layer - 1}" and len(t["sets"]) == NK
    pur, occ = [], []
    for i in range(len(steps)):
        tot, m = 0, 0
        for s in t["sets"]:
            sz = s["size_by_slice"][i]
            if sz:
                assert abs(s["purity_by_slice"][i] - max(s["class_by_slice"][i])) < 2e-3
                tot, m = tot + sz * s["purity_by_slice"][i], m + 1
        assert sum(s["size_by_slice"][i] for s in t["sets"]) == n
        pur.append(tot / n), occ.append(m)
    cls = sorted((sum(s["size_by_slice"][0] * s["class_by_slice"][0][j] for s in t["sets"] if s["size_by_slice"][0]) / n
                  for j in range(len(t["classes"]))), reverse=True)
    cap = [min(1.0, sum(cls[:m])) for m in occ]
    mon = t["monitor"]
    return {"steps": steps, "purity": pur, "occ": occ, "cap": cap, "mid": mon["mid_steps"], "D": mon["proj_dist"],
            "shuffled": mon["proj_dist_shuffled"], "lr": mon["lr"], "class_max": cls[0]}


TR = {10: train(10), 6: train(6)}


def train_facts():
    d1, d2 = F.cp("tr", "lr.drop1"), F.cp("tr", "lr.drop2")
    t10 = TR[10]
    i1, i2 = t10["steps"].index(d1), max(i for i, st in enumerate(t10["steps"]) if st <= d2)      # drop 2 falls between two checkpoints
    assert t10["lr"][i1 + 1] < t10["lr"][i1] and t10["lr"][i2 + 1] < t10["lr"][i2], "the learning-rate drops are not where sets-training says"
    num("ckpt.n", len(t10["steps"]), str(len(t10["steps"])), f"{REL['tr10']}:steps")
    num("d.shuffled", t10["shuffled"], fmt(t10["shuffled"], 2), f"{REL['tr10']}:monitor.proj_dist_shuffled")
    for lay in (10, 6):
        t, src = TR[lay], REL[f"tr{lay}"]
        for name, sel in (("p1", lambda m: m < d1), ("p2", lambda m: d1 < m < d2), ("p3", lambda m: m > d2)):
            v = statistics.median(d for m, d in zip(t["mid"], t["D"]) if sel(m))
            num(f"d.l{lay}.{name}", v, fmt(v, 3 if v < .1 else 2), f"{src}:monitor.proj_dist; median over the checkpoint intervals of learning-rate phase {name[1]}")
        num(f"d.l{lay}.first", t["D"][0], fmt(t["D"][0], 2), f"{src}:monitor.proj_dist[0]")
        ps = f"{src}:sets[*].size_by_slice × purity_by_slice, summed over clusters, / n"
        imax = max(range(len(t["steps"])), key=lambda i: t["purity"][i])
        for name, i in (("first", 0), ("before", i1 - 1), ("at", i1), ("max", imax), ("final", len(t["steps"]) - 1)):
            num(f"pur.l{lay}.{name}", t["purity"][i], fmt(t["purity"][i], 2), f"{ps}; checkpoint at step {t['steps'][i]}")
            num(f"occ.l{lay}.{name}", t["occ"][i], str(t["occ"][i]), f"{src}:sets[*].size_by_slice > 0; clusters present at step {t['steps'][i]}")
            num(f"cap.l{lay}.{name}", t["cap"][i], fmt(t["cap"][i], 2), f"{src}: sum of the largest class shares, one per cluster present at step {t['steps'][i]}")
            num(f"step.l{lay}.{name}", t["steps"][i], f"{t['steps'][i]:,}", f"{src}:steps")
    num("lr.at_drop1", t10["lr"][i1], f"{t10['lr'][i1]:g}", f"{REL['tr10']}:monitor.lr at the checkpoint of step {d1}")
    num("class.max", t10["class_max"], fmt(t10["class_max"], 2), f"{REL['tr10']}: largest class share among the probe images")
    assert len(t10["steps"]) == 2 * i1 + 1, "the first drop is no longer at the middle of the checkpoint chain: rewrite the training panel"
    div = [round(t10["lr"][i] / t10["lr"][i + 1], 6) for i in (i1, i2)]
    assert div[0] == div[1] == round(div[0]), div
    num("lr.div", div[0], f"{div[0]:g}", f"{REL['tr10']}:monitor.lr, ratio across each learning-rate drop")
    assert t10["steps"][-1] == TR[6]["steps"][-1] == int(str(F.cp("tr", "steps.total")).replace(",", "")) and t10["steps"][0] == 0
    assert J["tr10"]["n"] == NI


def d_dims():
    """How many eigenvectors D compares, as the payload's own definition states it."""
    m = re.search(r"first (\d+) nontrivial eigenvectors", J["tr10"]["monitor"]["definition"])
    return num("d.dims", int(m.group(1)), m.group(1), f"{REL['tr10']}:monitor.definition")


def fig_train_sch():
    W, b = 300, []
    x0, x1, y, n = 14, 286, 38, 17
    xs = [x0 + (x1 - x0) * i / (n - 1) for i in range(n)]
    b.append(T(x0, 14, f"{t_('ckpt.n')} checkpoints of one run, {tx('tr', 'ckpt.gap')} steps apart", "xch-end", "start", "fill:var(--ink-2)"))
    b.append(L(x0, y, x1, y))
    for i, x in enumerate(xs):
        b.append(rep.C(x, y, 5 if i in (8, 9) else 3.2, C_JOINT if i in (8, 9) else "var(--mute)"))
    b.append(T(x0, y + 19, "step 0", "xch-end")), b.append(T(x1, y + 19, tx("tr", "steps.total"), "xch-end", "end"))
    for x, nm, bx in ((xs[8], "A", 122), (xs[9], "B", 196)):
        b.append(rep.arrow(x, y + 8, bx, y + 28, C_JOINT, 1.3, 6))
        b.append(f'<rect x="{bx - 13}" y="{y + 32}" width="26" height="36" rx="3" style="fill:{C_JOINT};opacity:.22;stroke:{C_JOINT}"/>')
        b.append(T(bx, y + 55, nm, "xch-label", "middle"))
    b.append(T(W / 2, y + 86, f"A, B: {NI:,} images × {d_dims()} eigenvectors of", "xch-end", "middle"))
    b.append(T(W / 2, y + 100, "layer ℓ’s own graph at two consecutive checkpoints", "xch-end", "middle"))
    fro = lambda m: f"‖{m}‖{sub('F')}{sup('2')}"
    yf = y + 128
    b.append(rep.formula(66, yf + 13, "D =", "end", 14))
    b.append(rep.formula(172, yf, fro("AAᵀ − BBᵀ"), "middle", 14))
    b.append(L(84, yf + 8, 260, yf + 8, "stroke:var(--fg);stroke-width:1"))
    b.append(rep.formula(172, yf + 26, f"{fro('AAᵀ')} + {fro('BBᵀ')}", "middle", 14))
    b.append(L(8, yf + 44, W - 8, yf + 44, "stroke:var(--line);stroke-width:1"))
    b.append(rep.formula(W / 2, yf + 68, f"purity = Σ{sub('c')} max{sub('j')} n{sub('cj')} / N", "middle", 14))
    s = rep.svg(W, yf + 78, f"Schematic: {t_('ckpt.n')} checkpoints of one training run on a line; two consecutive checkpoints give matrices A "
                f"and B, {NI:,} images by {d_dims()} eigenvectors of one layer's graph. D is the squared Frobenius norm of A A-transpose "
                "minus B B-transpose over the sum of the two squared norms. Purity is the sum over clusters of the largest class count, "
                "over N.", 400, b)
    return s + rep.note(f"D = 0: same subspace; {t_('d.shuffled')} when one checkpoint’s images are shuffled",
                        f"n_cj: images of class j in cluster c at one checkpoint; clusters: k-means, k = {NK}, on the joint embedding of the checkpoints",
                        "for orthonormal columns D = 1 − o, with o the subspace overlap of the settings report")


def _drops(X, Y, y0, y1, text=None):
    """The two learning-rate drops as dotted verticals; `text` = (x, y) in data units of the one label."""
    out = [L(X(F.cp("tr", key)), Y(y0), X(F.cp("tr", key)), Y(y1), "stroke:var(--mute);stroke-width:1.2;stroke-dasharray:2 3")
           for key in ("lr.drop1", "lr.drop2")]
    return out


END = TR[10]["steps"][-1]                           # the last checkpoint's step
XSTEP = lambda: rep.ax_lin(0, END, [END * i // 4 for i in range(5)], "training step", "{:,.0f}")
DROPS = lambda: f"dotted: learning rate ÷ {K('lr.div')}"


def fig_train_d():
    lg = math.log10
    ser = [{"pts": [(m, lg(d)) for m, d in zip(TR[6]["mid"], TR[6]["D"])], "colour": COL["seed"], "width": 1.3, "label": "layer 6"},
           {"pts": [(m, lg(d)) for m, d in zip(TR[10]["mid"], TR[10]["D"])], "colour": C_JOINT, "width": 2.4, "label": "layer 10"}]
    yax = {"lo": -2.2, "hi": .3, "ticks": [LogTick(-2), LogTick(-1), LogTick(0)], "label": "D between consecutive checkpoints (log scale)",
           "sub": "numbers: layer 10’s median between the dotted lines"}
    d1, d2 = F.v("tr.lr.drop1"), F.v("tr.lr.drop2")
    ink = f"fill:{C_JOINT};font-weight:650"
    phases = (("p1", 0, d1), ("p2", d1, d2), ("p3", d2, END))
    notes = [((a + b_) / 2, lg(.5), t_(f"d.l10.{p}"), "middle", ink) for p, a, b_ in phases]
    notes.append((3000, lg(1.3), f"images shuffled: {t_('d.shuffled')}", "start", "fill:var(--ink-2)"))

    def under(X, Y):
        out = _drops(X, Y, -2.2, 0)
        out += [L(X(a) + 3, Y(lg(F.v(f"d.l10.{p}"))), X(b_) - 3, Y(lg(F.v(f"d.l10.{p}"))), f"stroke:{C_JOINT};stroke-width:7;opacity:.25;stroke-linecap:round")
                for p, a, b_ in phases]
        return out

    label = ("Line chart on a log scale: D between consecutive checkpoints against training step. Layer 10: "
             f"{t_('d.l10.first')} over the first interval; median {t_('d.l10.p1')} before the first learning-rate drop at step "
             f"{tx('tr', 'lr.drop1')}, {t_('d.l10.p2')} between the drops, {t_('d.l10.p3')} after the second at step {tx('tr', 'lr.drop2')}. "
             f"Layer 6: {t_('d.l6.p1')}, {t_('d.l6.p2')}, {t_('d.l6.p3')}. With one checkpoint's images shuffled D is {t_('d.shuffled')}.")
    return rep.lineplot(ser, XSTEP(), yax, label=label, W=354, Ht=292, left=34, right=62, maxw=520, notes=notes,
                        hrefs=[(lg(F.v("d.shuffled")), "")], under=under)


def fig_train_pur():
    t10, t6 = TR[10], TR[6]
    ser = [{"pts": list(zip(t10["steps"], t10["cap"])), "colour": C_RAND, "width": 1.4, "dash": "5 3", "label": "ceiling"},
           {"pts": list(zip(t6["steps"], t6["purity"])), "colour": COL["seed"], "width": 1.3, "label": "layer 6"},
           {"pts": list(zip(t10["steps"], t10["purity"])), "colour": C_JOINT, "width": 2.4, "label": "layer 10"}]
    yax = {"lo": 0, "hi": 1, "ticks": [0, .5, 1], "label": f"purity of the {NK} clusters with respect to class",
           "sub": "ceiling: highest purity possible for layer 10"}
    marks = [{"x": F.v("step.l10.max"), "y": F.v("pur.l10.max"), "colour": C_JOINT, "label": t_("pur.l10.max"), "dx": 3, "dy": 31, "anchor": "start",
              "ink": C_JOINT},
             {"x": F.v("step.l10.before"), "y": F.v("pur.l10.before"), "colour": C_JOINT, "label": t_("pur.l10.before"), "dx": -7, "dy": 16,
              "anchor": "end", "ink": C_JOINT}]
    label = (f"Line chart: purity of the {NK} k-means clusters with respect to class against training step. Layer 10: "
             f"{t_('pur.l10.first')} at step 0, {t_('pur.l10.before')} at step {t_('step.l10.before')}, {t_('pur.l10.at')} at step "
             f"{t_('step.l10.at')}, highest {t_('pur.l10.max')} at step {t_('step.l10.max')}, {t_('pur.l10.final')} at the end. The number of "
             f"clusters present at a checkpoint is {t_('occ.l10.first')}, {t_('occ.l10.before')}, {t_('occ.l10.at')}, {t_('occ.l10.max')} and "
             f"{t_('occ.l10.final')} at those steps, which caps purity at {t_('cap.l10.first')}, {t_('cap.l10.before')}, {t_('cap.l10.at')}, "
             f"{t_('cap.l10.max')} and {t_('cap.l10.final')}. Layer 6: {t_('pur.l6.first')} at step 0, {t_('pur.l6.final')} at the end.")
    return rep.lineplot(ser, XSTEP(), yax, label=label, W=354, Ht=292, left=30, right=62, maxw=520, marks=marks,
                        under=lambda X, Y: _drops(X, Y, 0, 1))


# ---------------------------------------------------------------- against Michaud et al.'s clusters (robustness)
QD = "qdg.dev.knn15.default.c10_s0."


def ari_layers():
    v = J["meas"]["pairs"]["dev.knn15.c10_s1.default"]["qdg"]["c10-s0"]["per_site_ari"]
    assert len(v) == NL and abs(sum(v) / NL - F.cp("rob", QD + "mean_ari")) < 1e-9
    for l, a in enumerate(v):
        num(f"ari.l{l + 1}", a, fmt(a, 3), f"{REL['meas']}:pairs['dev.knn15.c10_s1.default'].qdg['c10-s0'].per_site_ari[{l}]")
    return v


def ari_facts():
    v = ari_layers()
    top = sorted(sorted(range(1, NL + 1), key=lambda l: -v[l - 1])[:3])
    assert top == list(range(top[0], top[0] + 3)) and min(v[l - 1] for l in top) > 1.5 * max(a for l, a in enumerate(v, 1) if l not in top), \
        "the three highest layers no longer stand apart: rewrite the agreement verdict"
    F.new("ari.top.list", top, span(top), "the three layers with the highest per-layer ARI")
    m = re.search(r'\("full", np\.arange\((\d+)\)\)', (ROOT / "rob/qdg.py").read_text())
    num("ari.fit.mich", int(m.group(1)), f"{int(m.group(1)):,}", "rob/qdg.py:prepare, images the spectral clustering is fitted on (bank 'full')")
    assert int(m.group(1)) == NI


def fig_ari_sch():
    s = reworded(RS.sch_ari(), [("our clusters", "joint embedding"), ("k-means on Φ", f"one k-means on Φ, k = {NK}"),
                                ("1 − arccos/π, spectral, k-means", f"spectral, per layer, k = {NK}")], drop_note=True,
                 aria="Schematic: the same images partitioned twice, by one k-means on the joint embedding Phi over all (image, layer) "
                      "pairs and by Michaud et al.'s spectral clustering of each layer's activations with affinity 1 minus arccos over pi. "
                      "Agreement is the adjusted Rand index: 0 at chance, 1 for identical partitions.")
    return s + note(f"joint embedding: {NK} clusters over all (image, layer) pairs; Michaud et al.: {NK} clusters at each layer, affinity 1 − arccos(cos)/π",
                    f"agreement at each layer on {tx('rob', QD + 'images')} evaluation images of seed 0",
                    "null: images permuted within their class, then the mean ARI over layers recomputed")


def fig_ari():
    v = ari_layers()
    mean, null = F.cp("rob", QD + "mean_ari"), F.cp("rob", "fig.qdg.knn15.within_class.threshold95")
    ser = [{"pts": [(l + 1, a) for l, a in enumerate(v)], "colour": C_JOINT, "width": 2.4, "dots": True, "title": "ARI"}]
    yax = {"lo": 0, "hi": .5, "ticks": [0, .25, .5], "label": "adjusted Rand index with Michaud et al.’s clusters",
           "sub": "0 = chance agreement · 1 = identical partitions (axis ends at 0.5)"}
    label = (f"Line chart over the {NL} layers: adjusted Rand index between the clusters of the joint embedding and Michaud et al.'s "
             "spectral clusters, per layer: " + ", ".join(t_(f"ari.l{l + 1}") for l in range(NL)) + f". Mean over layers "
             f"{tx('rob', QD + 'mean_ari')}; 95th percentile of the within-class permutation null for the mean, "
             f"{tx('rob', 'fig.qdg.knn15.within_class.threshold95')}.")
    return rep.lineplot(ser, rep.ax_layer(), yax, label=label, W=470, Ht=300, left=34, right=16,
                        hrefs=[(mean, f"mean over the {NL} layers: {tx('rob', QD + 'mean_ari')}", {"colour": C_JOINT, "dy": -6}),
                               (null, f"within-class permutation null, 95th percentile of the mean: {tx('rob', 'fig.qdg.knn15.within_class.threshold95')}",
                                {"dy": 14})])


# ---------------------------------------------------------------- the page
REPS = lambda: (f"{tk('cg', 'rep.n')} replicates ({tk('cg', 'rep.seeds')} seeds × {tk('cg', 'rep.splits')} fit/score splits)")
NL12 = lambda: f"{K('nl')} layers = {K('nl.conv')} + pooled + logits"


def lead_mark():
    return (f"one dot = mean over {tk('cg', 'grid.n')} matched displacements, {tk('cg', 'img.eval')} held-out images and {REPS()} · "
            "bar = range over replicates · matched displacement: both clusterings moved the same distance toward their cluster means")


def summary():
    lead = (f'<div class="{PRE}-lead"><p class="{PRE}-lead-h"><b>Centroid replacement, against the joint embedding’s clusters</b>'
            f'<span class="rp-mark">{lead_mark()}</span></p>\n{fig_direct("lead")}\n</div>')
    arms = (f'<div class="{PRE}-lead {PRE}-arms"><p class="{PRE}-lead-h"><b>The clusterings compared at layer ℓ</b>'
            f'<span class="{PRE}-kind">schematic</span></p>\n{fig_arms()}\n</div>')
    cols = [
        (rep.CLUSTER, [
            rep.card("against", "against each layer’s own clusters", qk("vsjoint", "own", 9),
                     f"{RH('joint')} of layer 9’s own clusters, the largest gap: the layer’s own change the output less",
                     None, f"other layers: {K('own.rest.min')} to {K('own.rest.max')}"),
            rep.card("held", "against random clusters", f"{qk('vsrand', 'joint', LAYERS[0])} → {qk('vsrand', 'joint', LAYERS[-1])}",
                     f"{RH('random')} of the joint embedding’s clusters, layer {K('layers.first')} → layer {K('layers.last')}",
                     f"{PRE}-rand", f"below 0 in all {tk('cg', 'rep.n')} replicates from layer {K('rand.first')}"),
            rep.card("against", "one partition for all layers", f"{tk('cg', 'carry.k32.a1.mean')} vs {tk('cg', 'carry.k32.l10.mean')}",
                     f"mean {RH('own')}: joint embedding, one label per image, vs layer 10’s clusters",
                     f"{PRE}-fixed", f"joint’s worst layer {tk('cg', 'carry.k32.a1.worst')}, above the limit of {tk('cg', 'carry.bar')}"),
        ]),
        (rep.COMPARE, [
            rep.card("mixed", "agreement with Michaud et al.’s clusters", tk("rob", QD + "mean_ari"),
                     f"adjusted Rand index, mean over {K('nl')} layers; within-class null {tk('rob', 'fig.qdg.knn15.within_class.threshold95')}",
                     f"{PRE}-michaud"),
        ]),
    ]
    out = [lead, arms]
    row = []
    for step, cards in cols:
        head = f'<div class="rp-sumhead">{rep.picto(step, 26)}<span>{rep.STEPS[step]}</span></div>'
        row.append(f'<div class="rp-sumcol">{head}<div class="{PRE}-cards {PRE}-c{len(cards)}">' + "".join(cards) + "</div></div>")
    out.append(f'<div class="{PRE}-cardrow">' + "".join(row) + "</div>")
    cap = (f"<b>Counts.</b> ResNet-20 on CIFAR-10, {tk('cg', 'rep.seeds')} seeds; {NL12()}. Replacement test (layers {K('layers.first')}–{K('layers.last')}): "
           f"about {tk('cg', 'k.target')} clusters per layer ({tk('cg', 'k.lo')}–{tk('cg', 'k.hi')}), fitted on {tk('cg', 'img.fit')} test "
           f"images and scored on {tk('cg', 'img.eval')} others. Membership, training and agreement panels: {K('nk')} clusters over all "
           f"(image, layer) pairs of {K('ni')} probe images ((image, checkpoint) pairs for training; {tk('rob', QD + 'images')} images for "
           f"agreement). The two counts come from "
           f"separate runs ({tk('cg', 'k.target')} is one of the targets {tk('cg', 'k.t8')}–{tk('cg', 'k.t128')} of the replacement run); "
           f"the sources give no other reason. "
           f"<b>Lead plot.</b> {RH('joint')} = mean ln(KL / KL<sub>joint</sub>), KL = KL(p ‖ p′) between the class probabilities before and "
           f"after an activation is moved toward its cluster’s mean. The pooled mean is below 0 at all {K('own.below.layers')} layers; the "
           f"replicate range reaches 0 at layers {K('own.zero.list')}; all {tk('cg', 'rep.n')} replicates’ bootstrap 95% intervals lie "
           f"below 0 at layers {K('own.sig.span')}. The replicates share images across seeds, so they are not independent. "
           f"Spectral clustering after {MICH_CITE}, adapted (Definitions).")
    return (f'<figure class="rp-summary" id="{PRE}-summary" style="--n:2"><div class="rp-sumgrid {PRE}-sum2">' + "".join(out) + "</div>"
            f'<figcaption class="x-scope">{cap}</figcaption></figure>')


def panels():
    out = []
    row = lambda html, cls: html.replace('class="rp-row rp-n2"', f'class="rp-row rp-n2 {PRE}-{cls}"', 1)      # this page's column widths
    out.append(rep.panel(
        f"{PRE}-test", None, "The test: replace an activation by its cluster’s mean", tag="Read first", small=True,
        figures=[rep.schematic(fig_swap(), "Centroid replacement"), rep.schematic(fig_matched(), "What the plotted ratio averages")]))
    out.append(row(rep.panel(
        f"{PRE}-rand", rep.CLUSTER, f"Both change the output far less than random clusters, from layer {K('rand.first')}",
        figures=[rep.plot(fig_rand(), f"about {tk('cg', 'k.target')} clusters per layer · random = the joint embedding’s labels, shuffled · "
                                      + lead_mark().split(" · ")[0],
                          "Centroid replacement, against random clusters"),
                 rep.plot(fig_top1(), f"α = 1: the activation is replaced by its cluster’s mean outright · one dot = mean over "
                                      f"{tk('cg', 'img.eval')} held-out images and {tk('cg', 'rep.n')} replicates",
                          "Full replacement: is the prediction kept?")],
        verdict_=rep.verdict("held", f"Against random: <b>{K('rand.late.max')} to {K('rand.late.min')}</b> from layer {K('rand.first')} (geometric-mean KL "
                                     f"{K('rand.times.first')}× to {K('rand.times.last')}× smaller); {K('rand.early.min')} to {K('rand.early.max')} "
                                     f"at layers {K('rand.early.list')}."),
        more=f"<p>Values are the joint embedding’s. “Below random” at a layer means all {tk('cg', 'rep.n')} replicates have a bootstrap 95% "
             f"interval over images ({tk('cg', 'boot.n')} resamples) below 0. The factors are exp(−{RH('random')}), ratios of geometric-mean "
             f"KLs ({tk('cg', 'td.l9.times')}× at layer 9, the layer of the largest gap in the lead plot). Random clusters are the joint embedding’s labels shuffled, so they have its cluster sizes and not those "
             f"of the layer’s own clusters or of the logit clusters. The two plots answer different questions: the first compares "
             f"clusterings at equal displacement, the second replaces the activation outright (α = 1), where tighter clusters also move it "
             f"less. Top-1 agreement at layer 9: joint embedding {qk('top1', 'joint', 9)}, layer’s own clusters {qk('top1', 'own', 9)}, "
             f"random {qk('top1', 'rand', 9)}.</p>"), "even"))
    out.append(rep.panel(
        f"{PRE}-fixed", rep.CLUSTER, "Held fixed across layers, layer 10’s clusters beat the joint embedding’s",
        figures=[rep.schematic(fig_fixed_sch()),
                 rep.plot(fig_fixed(), f"about {tk('cg', 'k.target')} clusters · one dot = one partition at one layer, mean of "
                                       f"{tk('cg', 'carry.rep.n')} replicates · layer 10’s clusters are that layer’s own, so 0 there",
                          "Centroid replacement, against each layer’s own clusters")],
        verdict_=rep.verdict("against", f"Layer 10’s clusters: mean <b>{tk('cg', 'carry.k32.l10.mean')}</b>. Joint embedding, one label per "
                                        f"image: {tk('cg', 'carry.k32.a1.mean')}; worst layer {tk('cg', 'carry.k32.a1.worst')}, above the "
                                        f"{tk('cg', 'carry.bar')} limit."),
        more=f"<p>The limit was fixed before the run: a partition is reasonable at every layer if its largest {RH('own')} is at most "
             f"{tk('cg', 'carry.bar')}. The joint embedding’s one fixed partition (k-means on each image’s whole path, one label per image) "
             f"exceeds it at layer {K('fixed.a1.worst_layer')}. Layer 10’s clusters are 0 at layer 10 by construction; over the other "
             f"layers their largest value is {K('fixed.l10.worst_other')}. They were lowest on both summaries among the single layers’ "
             f"clusterings in {tk('cg', 'carry.k32.best.l10')} of {tk('cg', 'carry.rep.n')} replicates, and the one-label partition was worse "
             f"than them on both in {tk('cg', 'carry.k32.a1.worse')}. Relabelled per layer (one k-means over all (image, layer) pairs, "
             f"read at each layer) the joint embedding gives mean {tk('cg', 'carry.k32.a2.mean')} and worst layer "
             f"{tk('cg', 'carry.k32.a2.worst')}, inside the limit, but its labels change with the layer: it is not one partition. "
             f"Partitions without the logits, PCA and the averaged walk are in “All numbers”.</p>"))
    out.append(row(rep.panel(
        f"{PRE}-what", rep.CLUSTER, f"The {K('nk')} clusters split by depth: {K('early.n')} early, {K('late.n')} late",
        figures=[rep.plot(fig_flow(), f"{K('nk')} clusters, one k-means over all (image, layer) pairs · one column = the {K('ni')} probe images "
                                      "at one layer, stacked by cluster · grey band = the same images at the next layer · names at the two "
                                      "ends = each cluster’s largest classes · pooled = average-pooled features before the classifier, "
                                      "logits = its output", "Membership through depth"),
                 rep.plot(fig_chi(), f"one row = one way to partition the {K('pairs.n')} (image, layer) pairs · X = a pair, Y = one step of "
                                     "the joint walk from X · value = I<sub>χ²</sub>(block of X; Y) ÷ upper bound for that many blocks",
                          "Does a pair’s cluster predict the joint walk’s next step?")],
        verdict_=rep.verdict("mixed", f"{K('early.n')} clusters hold ≥ {K('early.keep')} of layers 1–{K('early.last')}, {K('late.n')} others "
                                      f"≥ {K('late.keep')} of {K('late.first')}–{K('nl')}; <b>{K(STAY_CUT())}</b> of same-cluster pairs "
                                      f"survive {K('early.last')}→{K('mid.layer')}."),
        more=f"<p>Layers {K('layers.pool')} and {K('nl')} are the pooled features and the logits. Elsewhere {K('stay.rest.min')}–"
             f"{K('stay.rest.max')} of same-cluster pairs stay together from one layer to the next. Layer "
             f"{K('mid.layer')} is divided: {K('mid.early')} of its images are in the early clusters. The cut falls at the middle of "
             f"the chain of {K('nl')} layers, where the first non-constant eigenvector of the path that couples the layers changes sign, so a "
             f"cut there is expected from the coupling alone; no run here separates the two. Cluster names are the payload’s: where the "
             f"cluster lives in depth, then its largest classes. In the dot plot, k-means on Φ keeps {K('chi.kmeans')} of the upper bound "
             f"for {K('chi.kmeans.blocks')} blocks, the class labels {K('chi.class')}, the layer index {K('chi.layer')}, a random partition "
             f"{K('chi.random')} (mean of {K('chi.draws')} draws). The bound is spectral and need not be attained by any partition; the kept "
             f"information is computed from the {K('chi.modes')} retained modes of the joint walk, a lower bound.</p>"), "wide"))
    out.append(rep.panel(
        f"{PRE}-training", None, "During training, eigenvectors change less after each learning-rate drop",
        tag=f"Steps {rep.EMBED + 1} and {rep.CLUSTER + 1} · {rep.STEPS[rep.EMBED]}, {rep.STEPS[rep.CLUSTER]}",
        figures=[rep.schematic(fig_train_sch(), "What is measured"),
                 rep.plot(fig_train_d(), f"one layer’s own eigenvectors, no clusters · one point = two consecutive checkpoints · {DROPS()}",
                          "Change of the eigenvectors"),
                 rep.plot(fig_train_pur(), f"{K('nk')} clusters over all (image, checkpoint) pairs · one point = one checkpoint · ceiling: "
                                           f"with m clusters present at a checkpoint, purity cannot exceed the sum of the m largest class "
                                           f"shares · {DROPS()}", "Class purity of the clusters")],
        verdict_=rep.verdict("mixed", f"Layer 10: D <b>{K('d.l10.p1')} → {K('d.l10.p2')} → {K('d.l10.p3')}</b>. Purity peaks at "
                                      f"{K('pur.l10.max')}; early on, few clusters are present."),
        more=f"<p>The clusters are k-means (k = {K('nk')}) on the joint embedding of {K('ckpt.n')} checkpoints of one layer, coupled along "
             f"training time as layers are coupled along depth; a cluster is a set of (image, checkpoint) pairs, so only some of the "
             f"{K('nk')} are present at a given checkpoint. That number goes from {K('occ.l10.first')} at step 0 and "
             f"{K('occ.l10.before')} at step {K('step.l10.before')} to {K('occ.l10.max')} at step {K('step.l10.max')}, which caps purity at "
             f"{K('cap.l10.first')}, {K('cap.l10.before')} and {K('cap.l10.max')}; measured purity is {K('pur.l10.first')}, "
             f"{K('pur.l10.before')} and {K('pur.l10.max')}. Purity is already "
             f"{K('pur.l10.at')} at the checkpoint of step {K('step.l10.at')}, saved at learning rate {K('lr.at_drop1')}; that step is also "
             f"the middle of the checkpoint chain, so the rise cannot be attributed to the learning-rate drop. D uses each checkpoint’s "
             f"own first {K('d.dims')} non-constant eigenvectors and no coupling. Layer 6: D {K('d.l6.p1')} → {K('d.l6.p2')} → {K('d.l6.p3')}; purity {K('pur.l6.first')} "
             f"at step 0 and {K('pur.l6.final')} at the end.</p>"))
    ari_facts()
    out.append(rep.panel(
        f"{PRE}-michaud", rep.COMPARE, "Agreement with Michaud et al.’s clusters is above chance, far from identical",
        figures=[rep.schematic(fig_ari_sch()),
                 rep.plot(fig_ari(), f"one dot = one layer ({NL12()}) · {K('nk')} clusters each · {tk('rob', QD + 'images')} images")],
        verdict_=rep.verdict("mixed", f"ARI <b>{tk('rob', QD + 'mean_ari')}</b>, within-class null {tk('rob', 'fig.qdg.knn15.within_class.threshold95')}; "
                                      f"{tk('rob', QD + 'min_ari')}–{tk('rob', QD + 'max_ari')} across layers, highest at layers {K('ari.top.list')}."),
        more=f"<p>Here Michaud et al.’s recipe is run per layer on {K('ari.fit.mich')} images: affinity 1 − arccos(cos)/π on one layer’s "
             f"activations, spectral embedding, k-means. The joint embedding’s {K('nk')} clusters are one k-means over all (image, layer) "
             f"pairs, read at each layer. Matched cluster by cluster, the mean Jaccard index is "
             f"{tk('rob', QD + 'mean_matched_jaccard')}. In centroid replacement (lead plot) the adapted recipe gives "
             f"{qk('vsjoint', 'mich', 9)} at layer 9 against {qk('vsjoint', 'own', 9)} for the layer’s own clusters, both relative to the "
             f"joint embedding.</p>"))
    return out


def numbers():
    lay = [f"layer {l}" for l in LAYERS]
    dag = {"logit": " (output-informed)", "full": " (not a clean control: see Definitions)"}
    rows = lambda kind, arms: [[ARM_NAME[a] + dag.get(a, "")] + [qk(kind, a, l) if q(kind, a, l) is not None else "–" for l in LAYERS]
                               for a in arms]
    t1 = (f"<h4>{RH('joint')} = mean ln(KL / KL<sub>joint</sub>) at matched displacement, by layer</h4>"
          + rep.table(["clustering"] + lay, rows("vsjoint", ["own", "mich", "logit", "full"])
                      + [["layer ℓ’s own clusters, lowest replicate"] + [qk("vsjoint", "own", l, "min") for l in LAYERS],
                         ["layer ℓ’s own clusters, highest replicate"] + [qk("vsjoint", "own", l, "max") for l in LAYERS],
                         ["layer ℓ’s own clusters, replicates with 95% interval below 0"] + [qk("vsjoint", "own", l, "n_below") for l in LAYERS]]))
    t2 = (f"<h4>{RH('random')} = mean ln(KL / KL<sub>random</sub>) at matched displacement, by layer</h4>"
          + rep.table(["clustering"] + lay, rows("vsrand", ["joint", "own", "mich", "logit", "full"])
                      + [["joint embedding, replicates with 95% interval below 0"] + [qk("vsrand", "joint", l, "n_below") for l in LAYERS]]))
    t3 = ("<h4>Top-1 agreement after full replacement (α = 1), by layer</h4>"
          + rep.table(["clustering"] + lay, rows("top1", ["joint", "own", "mich", "logit", "full", "rand"])))
    fx = [(k_, lab + (dag["logit"] if k_ == "logit" else "")) for k_, lab in FIX] + FIX_MORE
    t4 = (f"<h4>One partition for all layers: {RH('own')} = mean ln(KL / KL<sub>own</sub>) at matched displacement</h4>"
          + rep.table(["partition", f"mean over layers {LL}", "worst layer", "mean over layers 5–10"],
                      [[lab, tk("cg", f"carry.k32.{k_}.mean"), tk("cg", f"carry.k32.{k_}.worst"), tk("cg", f"carry.k32.{k_}.late")] for k_, lab in fx]))
    t5 = (f"<h4>χ² mutual information kept as a share of its upper bound, joint walk over the {K('nl')} layers</h4>"
          + rep.table(["partition", "blocks", "share"], [[lab, K(f"chi.{p}.blocks"), K(f"chi.{p}")] for p, lab in CHI_ROWS + CHI_MORE]))
    t6 = ("<h4>Same-cluster image pairs still in one cluster at the next layer</h4>"
          + rep.table(["from layer"] + [str(l + 1) for l in range(NL - 1)], [["share"] + [K(f"stay.l{l + 1}") for l in range(NL - 1)]]))
    pts = ["first", "before", "at", "max", "final"]
    t7 = "<h4>During training</h4>" + rep.table(
        ["layer", "D, first interval", "D, median before the first drop", "between the drops", "after the second"],
        [[f"layer {l}", K(f"d.l{l}.first"), K(f"d.l{l}.p1"), K(f"d.l{l}.p2"), K(f"d.l{l}.p3")] for l in (10, 6)]) + "".join(
        rep.table([f"layer {l}, step"] + [K(f"step.l{l}.{p}") for p in pts],
                  [["purity"] + [K(f"pur.l{l}.{p}") for p in pts], ["clusters present"] + [K(f"occ.l{l}.{p}") for p in pts],
                   ["ceiling on purity"] + [K(f"cap.l{l}.{p}") for p in pts]]) for l in (10, 6))
    t8 = ("<h4>Adjusted Rand index with Michaud et al.’s clusters, by layer</h4>"
          + rep.table(["layer"] + [str(l + 1) for l in range(NL)], [["ARI"] + [K(f"ari.l{l + 1}") for l in range(NL)]])
          + rep.table(["mean over layers", "within-class null, 95th percentile", "unrestricted null, 95th percentile"],
                      [[tk("rob", QD + "mean_ari"), tk("rob", "fig.qdg.knn15.within_class.threshold95"),
                        tk("rob", "fig.qdg.knn15.free.threshold95")]]))
    return t1 + t2 + t3 + t4 + t5 + t6 + t7 + t8


def definitions():
    al = ", ".join(f"{a:g}" for a in alphas())
    return f"""<dl class="rp-dl">
<dt>Clusters of the joint embedding</dt><dd>k-means on the rows of Φ, the first eigenvectors of the supra-Laplacian that couples the layers’ graphs along depth. A row is one (image, layer) pair, so a cluster is a set of such pairs. For centroid replacement at layer $\\ell$ the embedding is refitted on layers $1 \\dots \\ell$ only, so the clustering has not read anything after that layer.</dd>
<dt>Centroid replacement</dt><dd>At layer $\\ell$ the activation $x$ of a held-out image is replaced by $x + \\alpha\\,(\\mu - x)$, $\\alpha \\in \\{{{al}\\}}$, where $\\mu$ is the mean activation at layer $\\ell$ of the fit images in its cluster; the remaining layers run unchanged. The change of the output is $\\mathrm{{KL}}(p \\,\\Vert\\, p')$ in nats between the class probabilities before and after. Clusters are fitted on {tk('cg', 'img.fit')} images and scored on {tk('cg', 'img.eval')} others.</dd>
<dt>$r_B$: log KL ratio at matched displacement</dt><dd>Displacement is $\\delta = \\alpha \\lVert \\mu - x \\rVert / \\sigma_\\ell$, with $\\sigma_\\ell$ the root-mean-square distance of the fit activations from their mean. For a clustering $A$ and a baseline $B$, $\\ln \\mathrm{{KL}}$ of each image is interpolated linearly in $\\delta$ between its values of $\\alpha$ and the two curves are compared at {tk('cg', 'grid.n')} displacements spanning the range both reach. $r_B$ is the mean of $\\ln(\\mathrm{{KL}}_A / \\mathrm{{KL}}_B)$ over those displacements and the held-out images, then over the replicates; $e^{{-r_B}}$ is a ratio of geometric-mean KLs. The baseline is the joint embedding’s clusters ($r_{{\\mathrm{{joint}}}}$), random clusters ($r_{{\\mathrm{{random}}}}$) or each layer’s own clusters ($r_{{\\mathrm{{own}}}}$), as each chart’s title says.</dd>
<dt>Replicates</dt><dd>{tk('cg', 'rep.n')}: {tk('cg', 'rep.seeds')} training seeds × {tk('cg', 'rep.splits')} fit/score splits of the images. The two seeds use the same images, so the replicates are not independent. A replicate’s bootstrap 95% interval resamples images ({tk('cg', 'boot.n')} resamples).</dd>
<dt>Each layer’s own clusters</dt><dd>k-means on the eigenvectors of that layer’s own graph, with no coupling to other layers (not k-means on raw activations).</dd>
<dt>Random clusters</dt><dd>The joint embedding’s cluster labels, shuffled over the images: a random partition with the joint embedding’s cluster sizes. Other clusterings have other sizes, so against them the random baseline is not size-matched.</dd>
<dt>{MICH}</dt><dd>Spectral clustering after {MICH_CITE}, adapted: the centred activations of one layer, affinity $1 - \\arccos(\\cos)/\\pi$, spectral clustering with {K('mich.starts')} starts; held-out images are assigned by a vote of their {tk('cg', 'k.vote')} nearest neighbours. Upstream uses uncentred concatenated activations and {K('mich.upstream.starts')} starts. The agreement panel uses the recipe run per layer for the robustness report.</dd>
<dt>Output-informed</dt><dd>A clustering that has read the logits, the quantity being scored. k-means on the logits is the reference of this kind. A second one, in “All numbers” only, is the joint embedding of all {K('nl')} layers with each held-out image assigned from its activation at layer $\\ell$ alone; it differs from the joint embedding refitted on layers $1 \\dots \\ell$ in what it reads, in how images are assigned and in its number of clusters, so its difference does not isolate the effect of reading the output.</dd>
<dt>Top-1 agreement</dt><dd>The share of held-out images whose predicted class is unchanged after full replacement ($\\alpha = 1$).</dd>
<dt>Partition held fixed across layers</dt><dd>One partition of the images used at every layer, with the centroid recomputed at each layer. $r_{{\\mathrm{{own}}}}$ is measured at each of layers {LL}; reported are its mean over layers and its largest value (the worst layer). The joint embedding’s fixed partition is k-means on each image’s whole path through the {K('nl')} layers. The limit of {tk('cg', 'carry.bar')} on the worst layer was set before the run.</dd>
<dt>χ² mutual information kept</dt><dd>$X$ is uniform over the {K('ni')} × {K('nl')} (image, layer) pairs and $Y$ is one step from $X$ of the joint walk, the heat kernel $e^{{-\\mathcal L}}$ of the supra-Laplacian. For a partition into blocks $B$, the χ² mutual information $I_{{\\chi^2}}(B(X); Y)$, computed from the {K('chi.modes')} retained modes (a lower bound), is divided by the sum of the largest squared singular values, one fewer than the number of blocks: an upper bound for any partition with that many blocks, not necessarily attained. The random row is the mean of {K('chi.draws')} draws.</dd>
<dt>D between checkpoints</dt><dd>$D = \\lVert AA^\\top - BB^\\top \\rVert_F^2 \\,/\\, (\\lVert AA^\\top \\rVert_F^2 + \\lVert BB^\\top \\rVert_F^2)$, with $A$, $B$ the first {K('d.dims')} non-constant eigenvectors of one layer’s graph at two consecutive checkpoints ({K('ni')} × {K('d.dims')}, each scaled to unit Frobenius norm). For orthonormal columns $D = 1 - o$, with $o$ the subspace overlap of the settings report.</dd>
<dt>Purity</dt><dd>$\\sum_c \\max_j n_{{cj}} / N$, with $n_{{cj}}$ the number of images of class $j$ in cluster $c$ at one checkpoint. With $m$ clusters present it is at most the sum of the $m$ largest class shares (the ceiling in the plot).</dd>
<dt>Adjusted Rand index</dt><dd>Agreement of two partitions of the same images, corrected for chance: 0 in expectation for independent partitions, 1 for identical ones. Computed at each layer between the joint embedding’s clusters ({K('nk')} over all (image, layer) pairs) and the spectral clusters of that layer’s activations ({K('nk')} per layer), on {tk('rob', QD + 'images')} evaluation images, and averaged over the {K('nl')} layers. The null permutes images within their class.</dd>
</dl>"""


def links():
    code = " · ".join(f'<a href="{GH}{p}">{p.split("/")[-1]}</a>' for p in
                      ["cg/stage_cg.py", "cg/analyze_cg.py", "cg/stage_carry.py", "sets_export.py", "sets_chi2.py", "rob/qdg.py", "site/xsite/gen_rep_clusters.py"])
    return (f'Code: {code}. Specifications: <a href="{GH}cg/SPEC.md">SPEC.md</a> · <a href="{GH}cg/SPEC_carry.md">SPEC_carry.md</a>. '
            'Archived long pages: <a href="#experiments/x-cg-patching">centroid replacement, every arm</a> · '
            '<a href="#experiments/x-sets-depth">clusters through depth</a> · <a href="#experiments/x-sets-training">clusters during training</a> · '
            '<a href="#experiments/x-round-2026-12-10">the 10 December round</a>.')


def answer():
    return (f"<strong>The joint embedding’s clusters change the output far less than random clusters from layer {K('rand.first')} on, but no "
            "less than each layer’s own clusters.</strong>")


def card():
    c = {"answer": re.sub(r"<[^>]+>", "", answer()),
         "numbers": [
             f"{qk('vsjoint', 'own', 9)} log KL ratio of layer 9’s own clusters to the joint embedding’s, at matched displacement (the largest gap): the layer’s own change the output less",
             f"{qk('vsrand', 'joint', LAYERS[0])} → {qk('vsrand', 'joint', LAYERS[-1])} log KL ratio of the joint embedding’s clusters to random clusters, layer {K('layers.first')} → layer {K('layers.last')}",
             f"{tk('cg', 'carry.k32.a1.mean')} against {tk('cg', 'carry.k32.l10.mean')}: the joint embedding’s one fixed partition against layer 10’s clusters, relative to each layer’s own",
             f"{tk('rob', QD + 'mean_ari')} adjusted Rand index with Michaud et al.’s clusters; within-class null "
             f"{tk('rob', 'fig.qdg.knn15.within_class.threshold95')}",
         ],
         "figure": fig_direct("card")}
    pins = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [*SRC.values(), ROOT / "cg/SPEC.md", *(F.src[ns][0] for ns in ("cg", "tr", "rob"))]}
    return {"card": c, "pins": dict(sorted(pins.items()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    patch_facts(), depth_facts(), train_facts()
    assert hasattr(rep, 'EMBED')
    page = rep.report(ENTRY, TITLE, answer(), [rep.CLUSTER, rep.COMPARE], summary(), panels(), numbers(), definitions(), links(), PRE)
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
