"""Schematics and the question map for site/content/experiments/round-2026-12-10.html.

Static SVG only, drawn with the site's colour tokens and the Talk tab's pictogram classes (fr-*), so they follow the
theme. Nothing here is a measurement: every number shown in a schematic is passed in as a fact token by gen_round.py.
"""

from __future__ import annotations

import html as H
import math

KC = [3, 1, 0]                       # the pictograms' three classes (talk_v2_frame.js)
CLS = lambda c: f"var(--c-class-{KC[c]})"


def f1(x):
    return f"{x:.1f}".rstrip("0").rstrip(".")


def svg(w, h, label, maxw, body, cls=""):
    c = f' class="{cls}"' if cls else ""
    return (f'<svg viewBox="0 0 {w} {f1(h)}" role="img" aria-label="{H.escape(label)}"{c} '
            f'style="width:100%;max-width:{maxw}px;height:auto;display:block;font-family:var(--sans)">\n'
            + "\n".join(body) + "\n</svg>")


def T(x, y, s, cls="xch-end", anchor="start", style=""):
    st = f' style="{style}"' if style else ""
    return f'<text x="{f1(x)}" y="{f1(y)}" class="{cls}" text-anchor="{anchor}"{st}>{s}</text>'


def L(x1, y1, x2, y2, style="stroke:var(--mute);stroke-width:1.4"):
    return f'<line x1="{f1(x1)}" y1="{f1(y1)}" x2="{f1(x2)}" y2="{f1(y2)}" style="{style}"/>'


def C(x, y, r, fill, style=""):
    return f'<circle cx="{f1(x)}" cy="{f1(y)}" r="{f1(r)}" style="fill:{fill};{style}"/>'


def arrow(x1, y1, x2, y2, col="var(--ink-2)", w=1.6, head=7):
    a = math.atan2(y2 - y1, x2 - x1)
    p = lambda d, t: f"{f1(x2 + d * math.cos(a + math.pi + t))},{f1(y2 + d * math.sin(a + math.pi + t))}"
    return (L(x1, y1, x2 - (head * .7) * math.cos(a), y2 - (head * .7) * math.sin(a), f"stroke:{col};stroke-width:{w}")
            + f'<path d="M{f1(x2)},{f1(y2)} L{p(head, .45)} L{p(head, -.45)} Z" style="fill:{col}"/>')


def formula(x, y, s, anchor="start", size=13):
    """The one formula a schematic ends in: serif italic, full ink."""
    return (f'<text x="{f1(x)}" y="{f1(y)}" text-anchor="{anchor}" '
            f'style="font:italic {size}px var(--serif);fill:var(--fg)">{s}</text>')


def note(lines):
    """Explanatory lines under a schematic, as HTML so they wrap at any width."""
    import re as _re
    fix = lambda t: _re.sub(r"([A-Za-zΔΦμ])_([A-Za-zℓ0-9]+)", r"\1<sub>\2</sub>", H.escape(t))
    return '\n<p class="r10-note">' + "<br>".join(fix(t) for t in lines) + "</p>"


def sub(s):
    return f'<tspan dy="3" style="font-size:.72em">{s}</tspan><tspan dy="-3"></tspan>'


def sup(s):
    return f'<tspan dy="-5" style="font-size:.72em">{s}</tspan><tspan dy="5"></tspan>'


# ---------------------------------------------------------------- pictograms (port of talk_v2_frame.js DRAW)

def _dot(x, y, c, r=6.2):
    return f'<circle cx="{f1(x)}" cy="{f1(y)}" r="{r}" fill="{CLS(c)}" class="fr-d"/>'


def _head(x, y, ang, Ln=9):
    a, w = ang + math.pi, .5
    p = lambda d, t: f"{f1(x + d * math.cos(a + t))},{f1(y + d * math.sin(a + t))}"
    return f'<path d="M{f1(x)},{f1(y)} L{p(Ln, w)} L{p(Ln, -w)} Z" class="fr-ah"/>'


def _pic_body(step):
    b = []
    if step == 0:     # probe images: a 3 x 3 grid of small tiles, coloured by class
        for i in range(3):
            for j in range(3):
                c = (i + j) % 3
                b.append(f'<rect x="{12 + 27 * j}" y="{12 + 27 * i}" width="22" height="22" rx="4" '
                         f'style="fill:{CLS(c)};opacity:.85"/>')
    elif step == 1:
        P = [[22, 30, 0], [36, 19, 0], [37, 38, 0], [68, 20, 1], [81, 33, 1], [64, 40, 1], [34, 70, 2], [50, 82, 2], [58, 64, 2]]
        E = [[0, 1], [1, 2], [0, 2], [3, 4], [4, 5], [3, 5], [6, 7], [7, 8], [6, 8], [2, 5], [2, 8], [5, 8], [1, 3]]
        b += [f'<line x1="{P[a][0]}" y1="{P[a][1]}" x2="{P[c][0]}" y2="{P[c][1]}" class="fr-e"/>' for a, c in E]
        b += [_dot(x, y, c) for x, y, c in P]
    elif step == 2:
        b.append('<path d="M14,10 V88 H92" class="fr-ax"/>' + _head(14, 8, -math.pi / 2) + _head(94, 88, 0))
        for cx, cy, c in [[34, 24, 0], [78, 66, 1], [40, 66, 2]]:
            for dx, dy in [[-5, -4], [6, -3], [0, 6], [-6, 5]]:
                b.append(_dot(cx + dx, cy + dy, c, 5.4))
    elif step == 3:
        X, Y, sk, hw = [16, 50, 84], [[26, 50, 74], [30, 48, 72], [24, 52, 76]], 7, 8
        for x in X:
            b.append(f'<path d="M{x - hw},{12 + sk} L{x + hw},{12 - sk} V{88 - sk} L{x - hw},{88 + sk} Z" class="fr-sheet"/>')
        for k in (1, 2):
            for i in range(3):
                b.append(f'<line x1="{X[k - 1]}" y1="{Y[k - 1][i]}" x2="{X[k]}" y2="{Y[k][i]}" class="fr-tie"/>')
        for k in range(3):
            for i in range(3):
                b.append(_dot(X[k], Y[k][i], i, 5.4))
    elif step == 4:
        SETS = [((31, 30, 21, 17, -20), 0, [[20, 31], [30, 20], [41, 27], [33, 40]]),
                ((74, 34, 17, 20, 15), 1, [[70, 21], [82, 30], [68, 43], [77, 46]]),
                ((44, 75, 25, 15, 8), 2, [[27, 72], [41, 82], [51, 68], [62, 79]])]
        for (cx, cy, rx, ry, a), _, _ in SETS:
            b.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" transform="rotate({a} {cx} {cy})" class="fr-set"/>')
        for _, c, P in SETS:
            b += [_dot(x, y, c, 5.4) for x, y in P]
    elif step == 5:   # compare: two small point clouds, one rotated onto the other
        for (ox, oy, rot) in ((30, 34, 0), (70, 66, 50)):
            for k, (dx, dy) in enumerate([[-10, -6], [9, -8], [2, 11]]):
                a = math.radians(rot)
                x, y = ox + dx * math.cos(a) - dy * math.sin(a), oy + dx * math.sin(a) + dy * math.cos(a)
                b.append(_dot(x, y, k, 5.4))
        b.append('<path d="M64,20 A30,30 0 0 1 84,44" style="fill:none;stroke:var(--ink-2);stroke-width:3"/>' + _head(85, 47, 1.35))
        b.append('<text x="88" y="22" style="font:italic 15px var(--serif);fill:var(--ink-2)">Q</text>')
    return b


def picto(step, size=44):
    body = [f'<rect x="-4" y="-4" width="108" height="108" rx="16" class="fr-tile"/>'] + _pic_body(step)
    return (f'<svg viewBox="-6 -6 112 112" width="{size}" height="{size}" class="fr-pic lit" aria-hidden="true">'
            + "".join(body) + "</svg>")


# ---------------------------------------------------------------- the question map

STEP_NAMES = ["Probe images", "Graph", "Embed", "Couple", "Cluster", "Compare"]
STEP_SUB = ["N = 2,000 test images", "affinity K, Sinkhorn", "K eigenvectors per layer", "coupling t between layers",
            "k-means on Φ", "two networks, Φ_A vs Φ_B"]
STATUS = {"held": "default holds", "mixed": "mixed or against", "none": "not run"}


def qmap(cards):
    """cards: list of dicts {step, q, a, n, status, href}. Returns HTML: six step columns, cards under each."""
    cols = []
    for s, name in enumerate(STEP_NAMES):
        mine = [c for c in cards if c["step"] == s]
        items = []
        for c in mine:
            tag = "a" if c.get("href") else "div"
            href = f' href="{c["href"]}"' if c.get("href") else ""
            num = f'<span class="r10-qn">{c["n"]}</span>' if c.get("n") else ""
            items.append(f'<{tag} class="r10-q {c["status"]}"{href}><span class="r10-qq">{c["q"]}</span>'
                         f'<span class="r10-qa">{c["a"]}</span>{num}</{tag}>')
        cols.append(f'<li class="r10-step"><div class="r10-sh">{picto(s)}<div><b>{s} · {name}</b>'
                    f'<span>{H.escape(STEP_SUB[s]).replace("Φ_A", "Φ<sub>A</sub>").replace("Φ_B", "Φ<sub>B</sub>")}</span></div></div><div class="r10-qs">{"".join(items)}</div></li>')
    key = "".join(f'<span class="r10-k {k}"><i></i>{v}</span>' for k, v in STATUS.items())
    return f'<ol class="r10-map" aria-label="The method, step by step, with each question pinned to the step it changes">{"".join(cols)}</ol><div class="r10-mapkey">{key}<span>click a card to jump to its figure</span></div>'


# ---------------------------------------------------------------- schematics

def _plane(cx, cy, w, h, skew, fill="var(--fg)", op=.06):
    return (f'<path d="M{f1(cx - w / 2 + skew)},{f1(cy - h / 2)} L{f1(cx + w / 2 + skew)},{f1(cy - h / 2)} '
            f'L{f1(cx + w / 2 - skew)},{f1(cy + h / 2)} L{f1(cx - w / 2 - skew)},{f1(cy + h / 2)} Z" '
            f'style="fill:{fill};opacity:{op};stroke:var(--mute);stroke-width:1"/>')


def sch_overlap():
    """Subspace overlap: projectors, and what 0 and 1 mean. Used once, as the page's yardstick."""
    b, n = [], []
    W = 400
    # three panels: same subspace, partial, orthogonal (K = 1 lines in the plane, for drawing)
    panels = [(0, "1", "same subspace"), (40, "cos²θ", "tilted by θ"), (90, "0", "orthogonal")]
    for i, (ang, val, name) in enumerate(panels):
        cx, cy, r = 66 + i * 134, 62, 40
        b.append(C(cx, cy, 2, "var(--mute)"))
        a0 = math.radians(-20)
        b.append(L(cx - r * math.cos(a0), cy - r * math.sin(a0), cx + r * math.cos(a0), cy + r * math.sin(a0),
                   "stroke:var(--x-set-c100);stroke-width:3;stroke-linecap:round"))
        a1 = math.radians(-20 - ang)
        b.append(L(cx - r * math.cos(a1), cy - r * math.sin(a1), cx + r * math.cos(a1), cy + r * math.sin(a1),
                   "stroke:var(--accent);stroke-width:3;stroke-linecap:round;stroke-dasharray:" + ("6 5" if ang == 0 else "none")))
        if 0 < ang < 90:
            b.append(f'<path d="M{f1(cx + 24 * math.cos(a0))},{f1(cy + 24 * math.sin(a0))} A24,24 0 0 0 '
                     f'{f1(cx + 24 * math.cos(a1))},{f1(cy + 24 * math.sin(a1))}" style="fill:none;stroke:var(--ink-2);stroke-width:1.2"/>')
            b.append(T(cx + 30, cy - 10, "θ", "xch-end", style="font-style:italic;fill:var(--ink-2)"))
        b.append(T(cx, cy + 58, H.escape(name), "xch-end", "middle"))
        b.append(T(cx, cy + 76, f"overlap = {val}", "xch-label", "middle"))
    b.append(T(8, 14, "map A’s modes", "xch-end", style="fill:var(--x-set-c100);font-weight:600"))
    b.append(T(W - 8, 14, "map B’s modes", "xch-end", "end", style="fill:var(--accent);font-weight:600"))
    b.append(formula(W / 2, 178, f"overlap = tr(P{sub('A')} P{sub('B')}) / K", "middle", 15))
    n.append('P = orthogonal projector onto the first K eigenvectors at a layer; averaged over layers')
    n.append('needs no basis and no alignment: rotating the eigenvectors inside the subspace leaves P unchanged')
    return svg(W, 195, "Schematic. Two maps' modes drawn as lines through the origin. Same line: overlap 1. Tilted by "
               "angle theta: cos squared theta. Orthogonal: 0. Formula: overlap equals trace of P_A P_B over K, P the "
               "projector onto the first K eigenvectors at a layer, averaged over layers; no basis or alignment needed.",
               520, b) + note(n)


def sch_basis():
    """Basis vs eigenspace: two bases spanning the same plane."""
    b = []
    W = 400
    cx, cy = 130, 92
    b.append(_plane(cx, cy, 190, 92, 34, "var(--x-set-c100)", .1))
    b.append(T(cx - 112, cy - 40, "eigenspace (K = 2)", "xch-end", style="fill:var(--x-set-c100);font-weight:600"))
    for ang, col, nm in ((0, "var(--fg)", "φ"), (35, "var(--accent)", "ψ")):
        for k in (0, 1):
            a = math.radians(ang + 90 * k)
            ex, ey = 58 * math.cos(a), -0.44 * 58 * math.sin(a)
            b.append(arrow(cx, cy, cx + ex, cy + ey, col, 2.2, 8))
            b.append(T(cx + ex * 1.18, cy + ey * 1.18 + 4, f"{nm}{sub(str(k + 1))}", "xch-end", "middle",
                       f"fill:{col};font-style:italic;font-size:13px"))
    b.append(T(cx, 168, "two bases, one subspace:", "xch-end", "middle"))
    b.append(T(cx, 182, "ψ = φ R, R any rotation", "xch-end", "middle", "font-style:italic"))
    x = 268
    b.append(T(x, 40, "does not depend on R", "xch-label"))
    for i, s in enumerate(("subspace overlap", "distances in Φ", "k-means clusters on Φ")):
        b.append(T(x, 58 + 15 * i, "✓ " + s, "xch-end", style="fill:var(--x-set-in32)"))
    b.append(T(x, 120, "depends on R", "xch-label"))
    for i, s in enumerate(("“mode 1” profiles", "per-coordinate scores", "sparse-basis sets")):
        b.append(T(x, 138 + 15 * i, "✗ " + s, "xch-end", style="fill:var(--accent)"))
    b.append(formula(W / 2, 212, f"P = Φ Φ{sup('T')} = Ψ Ψ{sup('T')}", "middle", 15))
    return svg(W, 220, "Schematic: a plane spanned by two eigenvectors phi 1 and phi 2, and by a rotated pair psi 1 and "
               "psi 2. Quantities that depend only on the plane (subspace overlap, distances, k-means clusters) do not "
               "depend on the rotation; per-mode profiles, per-coordinate scores and sparse-basis sets do. "
               "Formula: P equals Phi Phi transpose equals Psi Psi transpose.", 520, b)


def sch_affinity():
    """What changes in step 1: three affinity kernels round one image."""
    b, n = [], []
    W = 400
    rng = [(0.0, 18), (0.7, 24), (1.5, 21), (2.3, 26), (3.1, 19), (3.8, 30), (4.6, 34), (5.4, 24),
           (0.35, 44), (1.1, 52), (2.0, 48), (2.75, 56), (3.5, 46), (4.25, 58), (5.0, 50), (5.8, 54)]
    names = [("k-NN graph", f"K{sub('ij')} ∈ {{0, 1}}", "var(--fg)"),
             ("entropic / SNEkhorn", f"K{sub('ij')} = e{sup('−d²/ε')}, ε by perplexity", "var(--x-set-in32)"),
             ("vMF, 1 − arccos/π", f"K{sub('ij')} = e{sup('κ cos')}, every pair", "var(--accent)")]
    for p, (nm, form, col) in enumerate(names):
        cx, cy = 66 + p * 134, 80
        for i, (a, r) in enumerate(rng):
            x, y = cx + r * math.cos(a), cy + r * .9 * math.sin(a)
            if p == 0:
                w, op = (2.2, .9) if i < 8 else (0, 0)
            elif p == 1:
                w, op = 2.2, max(.08, math.exp(-((r - 16) / 16) ** 2))
            else:
                w, op = 2.2, .25 + .35 * (1 - r / 60)
            if op:
                b.append(L(cx, cy, x, y, f"stroke:{col};stroke-width:{w};opacity:{f1(op)}"))
            b.append(C(x, y, 3.6, "var(--mute)"))
        b.append(C(cx, cy, 5.2, "var(--fg)"))
        b.append(T(cx, 18, nm, "xch-label", "middle", f"fill:{col}"))
        b.append(T(cx, 152, form, "xch-end", "middle", "font-style:italic"))
    b.append(T(66, 166, "10, 15 (default), 30", "xch-end", "middle"))
    b.append(T(200, 166, "perplexity 15, 50, 150", "xch-end", "middle"))
    b.append(T(334, 166, "κ = 5, 20; or 1 + cos", "xch-end", "middle"))
    b.append(L(8, 180, W - 8, 180, "stroke:var(--line);stroke-width:1"))
    b.append(formula(W / 2, 220, f"overlap(A, 15-NN) = tr(P{sub('A')} P{sub('15-NN')}) / 16", "middle", 14))
    n.append('same eigen-solve and coupling after this step; then compare the first 16 modes')
    return svg(W, 196, "Schematic: one image (black) and its neighbours under three affinities. k-NN: hard edges to the "
               "k nearest (10, 15 default, 30). Entropic and SNEkhorn: Gaussian weights whose width is set by perplexity "
               "(15, 50, 150). vMF and 1 minus arccos over pi: every pair weighted. Formula: overlap of map A with the "
               "15-NN map, trace of P_A P_15NN over 16.", 520, b) + note(n)


def sch_split():
    """Split-half reproducibility, the measure behind the 'SNEkhorn as default?' plot."""
    b, n = [], []
    W = 400
    import random
    R = random.Random(3)
    pts = [(R.uniform(14, 106), R.uniform(30, 104), R.randrange(3)) for _ in range(36)]
    b.append(T(60, 18, "2,000 probe images", "xch-label", "middle"))
    for i, (x, y, c) in enumerate(pts):
        b.append(C(x, y, 3.6, CLS(c), "opacity:" + (".95" if i % 2 == 0 else ".95")))
    b.append(L(60, 26, 60, 110, "stroke:var(--ink-2);stroke-width:1.2;stroke-dasharray:4 3"))
    b.append(T(37, 124, "half 1", "xch-end", "middle"))
    b.append(T(83, 124, "half 2", "xch-end", "middle"))
    for k, y in enumerate((44, 92)):
        b.append(arrow(118, 67 + (k * 2 - 1) * 8, 170, y, "var(--ink-2)", 1.4, 6))
        b.append(f'<rect x="174" y="{y - 15}" width="92" height="30" rx="6" style="fill:var(--surface);stroke:var(--line)"/>')
        b.append(T(220, y + 4, f"map from half {k + 1}", "xch-end", "middle", "fill:var(--fg)"))
        b.append(arrow(268, y, 300, 68 + (k * 2 - 1) * 8, "var(--ink-2)", 1.4, 6))
    b.append(f'<rect x="302" y="46" width="92" height="52" rx="6" style="fill:var(--surface);stroke:var(--x-set-c100)"/>')
    b.append(T(348, 62, "both evaluated", "xch-end", "middle", "fill:var(--fg)"))
    b.append(T(348, 76, "on held-out", "xch-end", "middle", "fill:var(--fg)"))
    b.append(T(348, 90, "images", "xch-end", "middle", "fill:var(--fg)"))
    b.append(formula(W / 2, 160, f"split-half = tr(P{sub('half 1')} P{sub('half 2')}) / 16", "middle", 14))
    n.append('how much the subspace depends on which images were sampled; 1 = not at all')
    return svg(W, 178, "Schematic: the 2,000 probe images are cut into two halves; a map is built from each half; both "
               "are evaluated on the same held-out images and their 16-mode subspaces compared. Formula: split-half "
               "equals trace of P_half1 P_half2 over 16.", 520, b) + note(n)


def sch_k():
    """Nested subspaces: overlap as a function of K, with chance."""
    b = []
    W = 400
    x0, x1, y = 20, 380, 58
    n = 80
    for i in range(n):
        x = x0 + (x1 - x0) * i / n
        h = 34 * math.exp(-i / 12) + 3
        b.append(f'<rect x="{f1(x)}" y="{f1(y - h)}" width="{f1((x1 - x0) / n - 1)}" height="{f1(h)}" style="fill:var(--mute);opacity:.55"/>')
    b.append(T(x0, 14, "eigenvalues of one layer’s operator, largest first (schematic)", "xch-end"))
    for k, K in enumerate((4, 16, 64)):
        xe = x0 + (x1 - x0) * min(K, n) / n if K < 64 else x1
        xe = x0 + (x1 - x0) * {4: 4, 16: 16, 64: 64}[K] / n
        yy = y + 12 + 14 * k
        b.append(L(x0, yy, xe, yy, "stroke:var(--x-set-c100);stroke-width:3"))
        b.append(T(xe + 4, yy + 4, f"K = {K}" + (" …256" if K == 64 else ""), "xch-end", style="fill:var(--x-set-c100)"))
    b.append(formula(W / 2, 148, f"overlap(K) = tr(P{sub('A,K')} P{sub('B,K')}) / K", "middle", 14))
    b.append(formula(W / 2, 172, f"chance(K) = K / (N − 1)", "middle", 13))
    b.append(T(W / 2, 124, "compare the first K modes of two networks, for K = 4 … 256", "xch-end", "middle"))
    b.append(T(W / 2, 192, "question: does overlap(K) only ever fall as K grows?", "xch-end", "middle"))
    return svg(W, 198, "Schematic: one layer's eigenvalues, largest first, with nested brackets for the first 4, 16 and "
               "64 or more modes. Overlap of the first K modes of two networks, for K from 4 to 256; chance is about K "
               "over N minus 1. Question: is overlap non-increasing in K?", 520, b)


def sch_coupling():
    """Layer stacks with weak and strong inter-layer edges; the supra-Laplacian."""
    b, n = [], []
    W = 400
    for p, (t, lab, w, op) in enumerate(((0, "small t: layers nearly separate", 1.0, .35),
                                          (1, "large t: layers pulled together", 3.6, .95))):
        ox = 14 + p * 196
        X = [ox + 18 + 48 * k for k in range(4)]
        Ys = [[34, 62, 92], [40, 64, 88], [30, 60, 96], [38, 66, 90]] if p == 0 else [[36, 62, 90], [37, 63, 90], [36, 62, 91], [37, 63, 90]]
        for x in X:
            b.append(f'<path d="M{x - 9},{24 + 6} L{x + 9},{24 - 6} V{110 - 6} L{x - 9},{110 + 6} Z" class="fr-sheet" '
                     'style="fill:color-mix(in srgb, var(--fg) 7%, transparent);stroke:var(--mute);stroke-width:1.4"/>')
        for k in range(1, 4):
            for i in range(3):
                b.append(L(X[k - 1], Ys[k - 1][i], X[k], Ys[k][i], f"stroke:var(--fg);stroke-width:{w};opacity:{op};stroke-linecap:round"))
        for k in range(4):
            for i in range(3):
                b.append(C(X[k], Ys[k][i], 5, CLS(i), "stroke:var(--bg);stroke-width:1.2"))
        b.append(T(ox + 90, 136, lab, "xch-end", "middle"))
    b.append(T(32, 14, "layer 1", "xch-end", "middle"))
    b.append(T(176, 14, "layer L", "xch-end", "middle"))
    b.append(T(104, 14, "→ depth", "xch-end", "middle"))
    b.append(formula(W / 2, 168, f"𝓛{sub('t')} = diag{sub('ℓ')}(L{sub('ℓ')}) + t (Δ{sub('path')} ⊗ I{sub('N')})", "middle", 15))
    n.append('L_ℓ: one layer’s graph Laplacian; Δ_path joins each image to itself in the next layer')
    n.append('t swept from t*/64 to 64 t* (t* = default); end points: t = 0, and all layers averaged')
    return svg(W, 186, "Schematic: two stacks of four layers with three images each. Left, small coupling t: thin edges "
               "between each image and itself in the next layer, layers nearly separate. Right, large t: thick edges, "
               "positions pulled together. Formula: supra-Laplacian equals block diagonal of the layer Laplacians plus t "
               "times the path Laplacian Kronecker identity. t swept from t* over 64 to 64 t*.", 520, b) + note(n)


def sch_ari():
    """Two partitions of the same images; ARI."""
    b, n = [], []
    W = 400
    import random
    R = random.Random(7)
    pts = [(R.uniform(16, 164), R.uniform(30, 112)) for _ in range(30)]

    def part_a(x, y):
        return 0 if x < 70 else (1 if y < 70 else 2)

    def part_b(x, y):
        return 0 if x + .4 * (y - 70) < 80 else (1 if y < 64 else 2)
    for p, (fn, nm, how) in enumerate(((part_a, "our clusters", "k-means on Φ"),
                                       (part_b, "Michaud et al.", "1 − arccos/π, spectral, k-means"))):
        ox = p * 210
        for x, y in pts:
            b.append(C(ox + x, y, 4, CLS(fn(x, y)), "stroke:var(--bg);stroke-width:1"))
        b.append(T(ox + 90, 16, nm, "xch-label", "middle"))
        b.append(T(ox + 90, 128, how, "xch-end", "middle"))
    b.append(T(200, 74, "vs", "xch-label", "middle"))
    b.append(formula(W / 2, 158, "ARI: 0 = chance agreement, 1 = identical partitions", "middle", 13))
    n.append('null: the same score after shuffling images within their class (grey band in the plot)')
    return svg(W, 176, "Schematic: the same 30 images partitioned twice, once by our k-means on Phi and once by Michaud "
               "et al.'s spectral clustering with affinity 1 minus arccos over pi. Agreement is the adjusted Rand index, "
               "0 at chance and 1 when identical; null band from within-class shuffles.", 520, b) + note(n)


def sch_centroid():
    """Centroid patching: swap x_l(i) for its cluster mean, compare with a random set's mean at equal distance."""
    b, n = [], []
    W = 400
    b.append(f'<rect x="6" y="40" width="58" height="56" rx="8" style="fill:var(--surface);stroke:var(--line)"/>')
    b.append(T(35, 64, "layers", "xch-end", "middle", "fill:var(--fg)"))
    b.append(T(35, 78, "1 … ℓ", "xch-end", "middle", "fill:var(--fg)"))
    b.append(arrow(66, 68, 88, 68))
    # activation space at layer l
    cx, cy = 150, 68
    b.append(f'<ellipse cx="{cx - 18}" cy="{cy - 8}" rx="34" ry="24" style="fill:var(--x-set-in32);opacity:.12;stroke:var(--x-set-in32)"/>')
    import random
    R = random.Random(2)
    for _ in range(9):
        b.append(C(cx - 18 + R.uniform(-24, 24), cy - 8 + R.uniform(-14, 14), 2.8, "var(--x-set-in32)"))
    for _ in range(8):
        b.append(C(cx + R.uniform(-50, 50), cy + R.uniform(-14, 36), 2.6, "var(--mute)", "opacity:.7"))
    xi = (cx + 6, cy + 2)
    mc = (cx - 18, cy - 8)
    mr = (cx + 26, cy + 30)
    b.append(C(*xi, 4.4, "var(--fg)"))
    b.append(T(xi[0] + 8, xi[1] - 4, "x(i)", "xch-end", style="font-style:italic;fill:var(--fg)"))
    b.append(arrow(xi[0] - 3, xi[1] - 2, mc[0] + 5, mc[1] + 2, "var(--x-set-in32)", 2, 7))
    b.append(f'<path d="M{mc[0]-5},{mc[1]} h10 M{mc[0]},{mc[1]-5} v10" style="stroke:var(--x-set-in32);stroke-width:2.4"/>')
    b.append(T(mc[0] - 8, mc[1] - 28, f"μ{sub('C')}: its cluster’s mean", "xch-end", "middle", "fill:var(--x-set-in32);font-weight:600"))
    b.append(arrow(xi[0] + 2, xi[1] + 4, mr[0] - 3, mr[1] - 5, "var(--ink-2)", 1.6, 7))
    b.append(f'<path d="M{mr[0]-5},{mr[1]} h10 M{mr[0]},{mr[1]-5} v10" style="stroke:var(--ink-2);stroke-width:2.2"/>')
    b.append(T(mr[0] - 10, mr[1] + 20, f"μ{sub('R')}: random set, same size,", "xch-end", "end"))
    b.append(T(mr[0] - 10, mr[1] + 33, "same distance moved", "xch-end", "end"))
    b.append(T(cx, 12, "activations at layer ℓ", "xch-label", "middle"))
    b.append(arrow(212, 68, 234, 68))
    b.append(f'<rect x="236" y="40" width="64" height="56" rx="8" style="fill:var(--surface);stroke:var(--line)"/>')
    b.append(T(268, 64, "layers", "xch-end", "middle", "fill:var(--fg)"))
    b.append(T(268, 78, "ℓ+1 … L", "xch-end", "middle", "fill:var(--fg)"))
    b.append(arrow(302, 68, 322, 68))
    # output bars
    for k, (vals, col, nm) in enumerate((([.7, .2, .1], "var(--fg)", "p"), ([.55, .3, .15], "var(--x-set-in32)", "p̃"))):
        for j, v in enumerate(vals):
            b.append(f'<rect x="{326 + j * 22 + k * 8}" y="{f1(96 - v * 60)}" width="7" height="{f1(v * 60)}" style="fill:{col};opacity:.85"/>')
    b.append(T(356, 112, "output", "xch-end", "middle"))
    b.append(T(356, 125, "p before, p̃ after", "xch-end", "middle", "font-style:italic"))
    b.append(formula(W / 2, 162, f"y = ln( D{sub('C')} / D{sub('R')} ),   D = KL(p ‖ p̃)", "middle", 15))
    n.append('y < 0: moving to the cluster mean changes the output less than moving as far toward a random set')
    return svg(W, 180, "Schematic: an image's activation x(i) at layer l is replaced either by its cluster's mean mu_C or "
               "by the mean mu_R of a random set of the same size, at the same distance moved; the rest of the network "
               "runs and the class probabilities change from p to p-tilde. Formula: y equals ln of D_C over D_R, D the "
               "KL divergence of p from p-tilde; y below 0 means the cluster swap changes the output less.", 520, b) + note(n)


def sch_carry():
    """One partition carried to all layers vs one fitted per layer."""
    b, n = [], []
    W = 400
    import random
    R = random.Random(5)
    nimg, nl = 9, 5
    base = [i % 3 for i in range(nimg)]
    for p, (nm, sub_) in enumerate((("one partition, carried", "e.g. layer 10’s clusters"),
                                     ("fitted per layer", "each layer’s own (reference)"))):
        ox = 14 + p * 200
        for l in range(nl):
            col = base if p == 0 else [(c + (1 if R.random() < .12 * l else 0)) % 3 for c in base]
            for i in range(nimg):
                b.append(f'<rect x="{ox + l * 30}" y="{28 + i * 10}" width="26" height="8" rx="2" style="fill:{CLS(col[i])};opacity:.85"/>')
            b.append(T(ox + l * 30 + 13, 130, str([2, 4, 6, 8, 10][l]), "xch-tick", "middle"))
        b.append(T(ox + 73, 16, nm, "xch-label", "middle"))
        b.append(T(ox + 73, 146, sub_, "xch-end", "middle"))
    b.append(T(8, 72, "images", "xch-end", "middle", "writing-mode:vertical-rl"))
    b.append(T(W / 2, 130, "layer", "xch-end", "middle"))
    b.append(formula(W / 2, 176, f"z = ln( D{sub('carried')} / D{sub('own')} )  at equal distance moved", "middle", 14))
    n.append('D: output KL after the centroid swap; z < 0: the carried partition beats the layer’s own (a second ratio, not the previous section’s y)')
    return svg(W, 194, "Schematic: a grid of images by layers coloured by cluster. Left: one partition carried unchanged "
               "to every layer. Right: k-means fitted separately at each layer, the reference. Formula: z equals ln of "
               "D carried over D own at equal distance moved; z below 0 means the carried partition does better.", 520, b) + note(n)


def sch_ladder(t_overlap):
    """Alignment rungs, from none to a linear map per layer."""
    b, n = [], []
    W = 400
    rungs = [("none", "subspace overlap", "0 parameters", t_overlap),
             ("one rotation Q", f"Φ{sub('B')} ≈ Φ{sub('A')} Q  (Procrustes)", "K(K−1)/2", None),
             ("+ scale per layer", f"Φ{sub('B,ℓ')} ≈ s{sub('ℓ')} Φ{sub('A,ℓ')} Q", "+ L", None),
             ("rotation per layer", f"Φ{sub('B,ℓ')} ≈ Φ{sub('A,ℓ')} Q{sub('ℓ')}", "L · K(K−1)/2", None),
             ("linear map per layer", f"Φ{sub('B,ℓ')} ≈ Φ{sub('A,ℓ')} M{sub('ℓ')}", "L · K²", None)]
    for i, (nm, form, par, val) in enumerate(rungs):
        y = 22 + i * 30
        b.append(f'<rect x="6" y="{y - 12}" width="{W - 12}" height="24" rx="5" '
                 f'style="fill:{"var(--surface)" if i else "color-mix(in srgb, var(--x-set-in32) 10%, transparent)"};stroke:var(--line)"/>')
        b.append(T(14, y + 4, f"{i} · {nm}", "xch-label"))
        b.append(T(176, y + 4, form, "xch-end", style="font-style:italic;fill:var(--ink-2)"))
        if val:
            b.append(T(W - 14, y + 4, val, "xch-label", "end", "fill:var(--x-set-in32)"))
    b.append(T(W - 14, 167, "each rung down fits more parameters", "xch-end", "end"))
    b.append(formula(W / 2, 184, f"score = cos(Φ{sub('A')}, fitted Φ{sub('B')})  on held-out images", "middle", 14))
    n.append('rung 0 compares subspaces only; rungs 1–4 compare positions after the fit')
    return svg(W, 200, "Schematic: alignment rungs from 0, none (subspace overlap), through one rotation Q (orthogonal "
               "Procrustes), plus a scale per layer, a rotation per layer, to a linear map per layer. Score: cosine "
               "between Phi_A and the fitted Phi_B on held-out images.", 520, b) + note(n)


def sch_null():
    """Within-class permutation null and calibration (after Gröger et al.)."""
    b, n = [], []
    W = 400
    cls_ = [0, 0, 0, 1, 1, 1, 2, 2, 2]
    perm_w = [2, 0, 1, 4, 5, 3, 7, 8, 6]
    perm_f = [5, 8, 0, 2, 7, 1, 3, 6, 4]
    cols = [("seed A", list(range(9))), ("seed B", list(range(9))), ("within-class", perm_w), ("free", perm_f)]
    for k, (nm, perm) in enumerate(cols):
        x = 30 + k * 62 + (14 if k >= 2 else 0)
        b.append(T(x + 13, 14, nm, "xch-end", "middle", "fill:var(--fg);font-weight:600" if k < 2 else ""))
        for i, j in enumerate(perm):
            b.append(f'<rect x="{x}" y="{22 + i * 11}" width="26" height="9" rx="2" style="fill:{CLS(cls_[j])};opacity:.85"/>')
            b.append(T(x + 13, 29.5 + i * 11, str(j + 1), "xch-tick", "middle", "font-size:8px;fill:var(--bg)"))
    b.append(L(169, 18, 169, 122, "stroke:var(--line);stroke-width:1"))
    b.append(T(232, 134, "shuffle seed B’s image labels,", "xch-end", "middle"))
    b.append(T(232, 147, "recompute the score, many times", "xch-end", "middle"))
    b.append(T(73, 134, "observed pairing", "xch-end", "middle"))
    x = 270
    b.append(T(x, 34, "s₉₅ = 95th", "xch-end", style="fill:var(--fg)"))
    b.append(T(x, 48, "percentile of", "xch-end", style="fill:var(--fg)"))
    b.append(T(x, 62, "the null scores", "xch-end", style="fill:var(--fg)"))
    b.append(T(x, 84, "within-class keeps", "xch-end"))
    b.append(T(x, 98, "class structure:", "xch-end"))
    b.append(T(x, 112, "“beyond class?”", "xch-end"))
    b.append(formula(W / 2, 176, f"calibrated = max(0, (s − s{sub('95')}) / (1 − s{sub('95')}))", "middle", 15))
    n.append('0: no better than the null; 1: perfect. After Gröger et al. (arXiv:2602.14486)')
    return svg(W, 194, "Schematic: images 1 to 9 in three classes for seed A and seed B. The within-class null permutes "
               "seed B's images only among images of the same class; the free null permutes them all. s_95 is the 95th "
               "percentile of null scores. Formula: calibrated equals max of 0 and s minus s_95 over 1 minus s_95.",
               520, b) + note(n)
