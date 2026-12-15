"""Mock-ups: figures for 'do the clusters coarse-grain the step from one layer to the next?'
Real numbers from site/assets/talk/sets/transition.json (sets_transition.py).
Writes cx/mock/transition.html.
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).parent.parent
D = json.loads((ROOT / 'site/assets/talk/sets/transition.json').read_text())
T = D['transitions']
W = 1320

X = '<tspan class="sx">X</tspan>'
Y = '<tspan class="sy">Y</tspan>'
BX = '<tspan class="sx">B(X)</tspan>'
CY = '<tspan class="sy">C(Y)</tspan>'


def I(a, b):
    return f'<tspan class="s">I(</tspan>{a}<tspan class="s">; </tspan>{b}<tspan class="s">)</tspan>'


def t(x, y, s, cls='', anchor='start', extra=''):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}" {extra}>{s}</text>'


def arrow(x1, y1, x2, y2, cls='ar'):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}" marker-end="url(#ah)"/>'


def box(x, y, w, h, cls):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" class="{cls}"/>'


def svg(h, body, w=W):
    return (f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" class="ahp"/></marker></defs>{body}</svg>')


# ---------- the game ----------
def game():
    rnd = random.Random(4)
    out = []
    blobs_l = [(110, 95, 0), (250, 80, 1), (190, 180, 2)]
    blobs_r = [(120, 170, 0), (245, 150, 1), (185, 70, 2)]
    for bx, name, blobs, c in ((40, 'layer ℓ', blobs_l, 'x'), (500, 'layer ℓ+1', blobs_r, 'y')):
        out.append(box(bx, 44, 360, 236, 'pan'))
        out.append(t(bx + 12, 34, name, f'h s{c}'))
        for cx, cy, k in blobs:
            out.append(f'<ellipse cx="{bx + cx}" cy="{44 + cy}" rx="78" ry="52" class="hull h{k}"/>')
            for _ in range(22):
                out.append(f'<circle cx="{bx + cx + rnd.gauss(0, 30):.1f}" cy="{44 + cy + rnd.gauss(0, 20):.1f}" r="3.2" class="pt"/>')
    hx, hy = 40 + 235, 44 + 92
    gx, gy = 500 + 232, 44 + 158
    out.append(f'<path d="M{hx} {hy} C {hx + 150} {hy - 60}, {gx - 150} {gy + 60}, {gx} {gy}" class="same"/>')
    out.append(t((hx + gx) / 2, (hy + gy) / 2 - 10, 'the same image, one layer on', 'sm', 'middle'))
    for px, py in ((hx, hy), (gx, gy)):
        out.append(f'<circle cx="{px}" cy="{py}" r="7" class="hid"/>')
    out.append(arrow(hx + 6, hy + 5, hx + 28, hy + 22, 'ar thin'))
    out.append(f'<circle cx="{hx + 33}" cy="{hy + 26}" r="7" class="dx"/>')
    out.append(t(hx + 46, hy + 32, X, 'sym'))
    out.append(arrow(gx + 6, gy - 5, gx + 30, gy - 22, 'ar thin'))
    out.append(f'<circle cx="{gx + 35}" cy="{gy - 26}" r="7" class="dy"/>')
    out.append(t(gx + 48, gy - 20, Y, 'sym'))
    out.append(t(hx - 14, hy - 12, 'hidden image', 'sm', 'end'))
    tx = 910
    lines = [
        ('1', 'Hide an image, drawn at random.'),
        ('2', f'{X}: one walk step away from it at layer ℓ.'),
        ('3', f'{Y}: one walk step away from it at layer ℓ+1.'),
        ('', f'{BX}: the cluster {X} is in, at layer ℓ.'),
        ('', f'{CY}: the cluster {Y} is in, at layer ℓ+1.'),
    ]
    for i, (n, s) in enumerate(lines):
        yy = 78 + i * 34 + (14 if i > 2 else 0)
        if n:
            out.append(t(tx, yy, n + '.', 'num'))
        out.append(t(tx + 26, yy, s, 'body'))
    out.append(t(tx, 252, f'{I(BX, CY)}: told only the cluster of {X},', 'body'))
    out.append(t(tx, 276, f'how well can you guess the cluster of {Y}?', 'body'))
    return svg(292, ''.join(out))


# ---------- A: the square ----------
def square(x0, y0, r, part, w=380, small=False):
    a, b = r['name'].split('→')
    p = r['parts'][part]
    bw, bh = (132 if small else 150), 50
    xl, xr, yt, yb = x0, x0 + w - bw, y0, y0 + 130
    o = [box(xl, yt, bw, bh, 'nx'), box(xr, yt, bw, bh, 'ny'), box(xl, yb, bw, bh, 'nx c'), box(xr, yb, bw, bh, 'ny c')]
    o += [t(xl + bw / 2, yt + 22, f'point at {a}', 'nl', 'middle'), t(xl + bw / 2, yt + 41, X, 'sym', 'middle'),
          t(xr + bw / 2, yt + 22, f'point at {b}', 'nl', 'middle'), t(xr + bw / 2, yt + 41, Y, 'sym', 'middle'),
          t(xl + bw / 2, yb + 22, f'its cluster at {a}', 'nl', 'middle'), t(xl + bw / 2, yb + 41, BX, 'sym', 'middle'),
          t(xr + bw / 2, yb + 22, f'its cluster at {b}', 'nl', 'middle'), t(xr + bw / 2, yb + 41, CY, 'sym', 'middle')]
    o += [arrow(xl + bw + 6, yt + bh / 2, xr - 8, yt + bh / 2), arrow(xl + bw + 6, yb + bh / 2, xr - 8, yb + bh / 2, 'ar acc'),
          arrow(xl + bw / 2, yt + bh + 5, xl + bw / 2, yb - 7, 'ar thin'), arrow(xr + bw / 2, yt + bh + 5, xr + bw / 2, yb - 7, 'ar thin')]
    mx = (xl + bw + xr) / 2
    o += [t(mx, yt + bh / 2 - 9, f'{r["total"]:.0f}', 'val', 'middle'), t(mx, yb + bh / 2 - 9, f'{p["coarse"]:.2f}', 'val acc', 'middle')]
    if not small:
        o += [t(xl + bw / 2 + 10, (yt + bh + yb) / 2 + 5, 'keep only', 'sm'), t(xl + bw / 2 + 10, (yt + bh + yb) / 2 + 22, 'the cluster', 'sm')]
        o.append(t(x0 + w / 2, yb + bh + 30, f'most any {r["k_matched"]} clusters can carry: {r["bound_matched"]:.2f}', 'sm', 'middle'))
    return ''.join(o)


def optA():
    o = [t(40, 30, 'χ² information carried from one layer to the next: by the points (top) and by SLaTE’s clusters (bottom)', 'h')]
    for i, li in enumerate((0, 5, 10)):
        o.append(square(40 + i * 440, 60, T[li], 'slate'))
    return svg(290, ''.join(o))


# ---------- B: one line along depth ----------
SER = [('bound', 'most any clustering of that size can carry', 'l-bound'), ('cm_pair_matched', 'Coherent Modes of the two layers', 'l-cm'),
       ('slate', 'SLaTE clusters', 'l-sl'), ('random', 'random groups', 'l-rn')]


def val(r, key, f='coarse'):
    return r['bound_matched'] if key == 'bound' else r['parts'][key][f]


def chart(x, y, w, h, series, ymax, xl=True, lab=True, ticks=(0, 1, 2, 3, 4, 5)):
    n = len(T)
    px = lambda i: x + (i + .5) * w / n
    py = lambda v: y + h - v / ymax * h
    o = [f'<line x1="{x}" y1="{y + h}" x2="{x + w}" y2="{y + h}" class="ax"/>', f'<line x1="{x}" y1="{y}" x2="{x}" y2="{y + h}" class="ax"/>']
    for v in ticks:
        if v <= ymax:
            o += [t(x - 8, py(v) + 5, str(v), 'tk', 'end'), f'<line x1="{x}" y1="{py(v)}" x2="{x + w}" y2="{py(v)}" class="grid"/>']
    if xl:
        for i, nm in enumerate(D['slices']):
            o.append(t(x + i * w / n, y + h + 20, nm, 'tk', 'middle'))
    labs = []
    for key, name, cls, *rest in series:
        f = rest[0] if rest else 'coarse'
        pts = ' '.join(f'{px(i):.1f},{py(val(r, key, f)):.1f}' for i, r in enumerate(T))
        o.append(f'<polyline points="{pts}" class="ln {cls}"/>')
        if cls != 'l-bound':
            o += [f'<circle cx="{px(i):.1f}" cy="{py(val(r, key, f)):.1f}" r="3.6" class="mk {cls}"/>' for i, r in enumerate(T)]
        if lab:
            labs.append([py(val(T[-1], key, f)) + 5, name, cls])
    labs.sort()
    for i in range(1, len(labs)):
        labs[i][0] = max(labs[i][0], labs[i - 1][0] + 18)
    o += [t(x + w + 14, yy, name, f'll {cls}') for yy, name, cls in labs]
    return ''.join(o), px, py


def optB():
    o = [t(40, 30, 'Told the cluster at one layer, how well can you guess the cluster at the next?', 'h')]
    o.append(square(40, 96, T[10], 'slate', w=360, small=True))
    o.append(t(40, 330, 'plotted: the number on the lower arrow', 'sm'))
    c, px, py = chart(470, 60, 560, 290, SER, 5)
    o.append(c)
    for i, r in enumerate(T):
        o.append(t(px(i), 60 + 290 + 40, str(r['k_matched']), 'tk', 'middle'))
    o.append(t(470 - 10, 60 + 290 + 40, 'clusters present', 'tk', 'end'))
    o.append(f'<text transform="translate(424 205) rotate(-90)" text-anchor="middle" class="yl">{I(BX, CY)}</text>')
    return svg(410, ''.join(o))


# ---------- C: bars ----------
def optC():
    o = [t(40, 30, 'Told the cluster at layer ℓ. Asked for the point at layer ℓ+1 (whole bar), or only its cluster (filled part).', 'h')]
    x0, sc = 330, 150
    rows = [('cm_pair_matched', 'Coherent Modes of the two layers'), ('slate', 'SLaTE clusters'), ('random', 'random groups')]
    y = 66
    for li in (0, 5, 10):
        r = T[li]
        o.append(t(40, y + 4, f'{r["name"]}', 'h2'))
        y += 14
        bx = x0 + r['bound_matched'] * sc
        for key, name in rows:
            p = r['parts'][key]
            o += [t(x0 - 12, y + 16, name, 'body', 'end'),
                  f'<rect x="{x0}" y="{y}" width="{p["half"] * sc:.1f}" height="22" class="b-half"/>',
                  f'<rect x="{x0}" y="{y}" width="{p["coarse"] * sc:.1f}" height="22" class="b-coarse"/>',
                  t(x0 + max(p['half'], r['bound_matched'] if abs(p['half'] - r['bound_matched']) < .25 else 0) * sc + 10, y + 16, f'{p["coarse"]:.2f} of {p["half"]:.2f}', 'tk')]
            y += 28
        o.append(f'<line x1="{bx:.1f}" y1="{y - 88}" x2="{bx:.1f}" y2="{y - 2}" class="ln l-bound"/>')
        y += 22
    o += [f'<rect x="1010" y="70" width="26" height="16" class="b-coarse"/>', t(1044, 84, f'{I(BX, CY)}  cluster → cluster', 'body'),
          f'<rect x="1010" y="100" width="26" height="16" class="b-half"/>', t(1044, 114, f'{I(BX, Y)}  cluster → point', 'body'),
          '<line x1="1023" y1="128" x2="1023" y2="150" class="ln l-bound"/>', t(1044, 144, 'most any clustering of that size', 'body'),
          t(1044, 164, 'can carry', 'body')]
    return svg(y + 6, ''.join(o))


# ---------- D: two routes ----------
def optD():
    o = [t(40, 30, 'Does it matter whether you cluster before the step or after it?', 'h')]
    # routes
    def route(yy, name, mid, cls):
        s = [t(40, yy - 26, name, 'h2'), box(40, yy - 14, 64, 40, 'nx'), t(72, yy + 13, X, 'sym', 'middle'),
             arrow(110, yy + 6, 150, yy + 6, 'ar ' + cls), box(156, yy - 14, 84, 40, 'nx c' if mid == BX else 'ny'), t(198, yy + 13, mid, 'sym', 'middle'),
             arrow(246, yy + 6, 286, yy + 6, 'ar ' + cls), box(292, yy - 14, 84, 40, 'ny c'), t(334, yy + 13, CY, 'sym', 'middle')]
        return ''.join(s)
    o.append(route(110, 'step, then cluster', Y, ''))
    o.append(t(40, 156, f'{I(X, CY)}: told the point at layer ℓ', 'sm'))
    o.append(route(240, 'cluster, then step', BX, 'acc'))
    o.append(t(40, 286, f'{I(BX, CY)}: told only its cluster at layer ℓ', 'sm'))
    o.append(t(40, 330, 'Lines together: the clusters carry the step on their own.', 'sm'))
    names = [('cm_pair_matched', 'Coherent Modes of the two layers'), ('slate', 'SLaTE clusters'), ('random', 'random groups')]
    for j, (key, name) in enumerate(names):
        x = 470 + j * 285
        ser = [(key, '', 'l-pt', 'half_r'), (key, '', 'l-sl' if key == 'slate' else 'l-cm' if key != 'random' else 'l-rn', 'coarse')]
        c, px, py = chart(x, 84, 240, 230, ser, 5, xl=False, lab=False)
        hi = ' '.join(f'{px(i):.1f},{py(r["parts"][key]["half_r"]):.1f}' for i, r in enumerate(T))
        lo = ' '.join(f'{px(i):.1f},{py(r["parts"][key]["coarse"]):.1f}' for i, r in reversed(list(enumerate(T))))
        o += [f'<polygon points="{hi} {lo}" class="gap"/>', c, t(x, 66, name, 'h2'), t(x, 84 + 230 + 20, 'stem', 'tk'), t(x + 240, 84 + 230 + 20, 'logits', 'tk', 'end'),
              t(x + 120, 84 + 230 + 20, 'layer →', 'tk', 'middle')]
    o += [t(470, 372, 'grey line: step, then cluster', 'sm'), t(720, 372, 'coloured line: cluster, then step', 'sm'), t(990, 372, 'shaded: lost by clustering first', 'sm')]
    return svg(390, ''.join(o))


CSS = """
:root{--bg:#fbfaf7;--ink:#1d1d1f;--ink2:#6b6b70;--line:#d9d6cf;--x:#2563c9;--y:#c2600f;--acc:#7a3fd1;--cm:#0f8a7a;--rn:#a9a7a0}
body{background:var(--bg);color:var(--ink);font:16px/1.45 Inter,system-ui,sans-serif;margin:28px 36px;width:1340px}
h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:34px 0 6px;border-top:1px solid var(--line);padding-top:16px} p{margin:2px 0 8px;color:var(--ink2);max-width:1100px}
svg{display:block} text{fill:var(--ink);font-size:15px}
.h{font-size:18px;font-weight:650}.h2{font-size:15.5px;font-weight:650}.sm,.tk{font-size:13.5px;fill:var(--ink2)}.body{font-size:15.5px}.num{font-weight:700;fill:var(--ink2)}
.sym,.yl{font-size:17px}.s,.sx,.sy{font-family:Georgia,'Times New Roman',serif;font-style:italic;font-weight:600}.sx{fill:var(--x)}.sy{fill:var(--y)}
.pan{fill:#fff;stroke:var(--line)}.pt{fill:#b9b6ae}.hull{opacity:.16}.h0{fill:#7a3fd1}.h1{fill:#0f8a7a}.h2e{fill:#c2600f}.hull.h2{fill:#c2a20f}
.hid{fill:none;stroke:var(--ink);stroke-width:2.2}.dx{fill:var(--x)}.dy{fill:var(--y)}.same{fill:none;stroke:var(--ink2);stroke-dasharray:5 5;stroke-width:1.4}
.ar{stroke:var(--ink);stroke-width:2}.ar.thin{stroke-width:1.4;stroke:var(--ink2)}.ar.acc{stroke:var(--acc);stroke-width:2.6}.ahp{fill:context-stroke}
.nx{fill:#e9f0fc;stroke:var(--x)}.ny{fill:#fcefe3;stroke:var(--y)}.c{stroke-dasharray:5 4;fill-opacity:.55}.nl{font-size:13.5px;fill:var(--ink2)}
.val{font-size:19px;font-weight:700}.val.acc{fill:var(--acc)}
.ax{stroke:var(--ink);stroke-width:1.2}.grid{stroke:var(--line);stroke-width:.7}.ln{fill:none;stroke-width:2.6}
.l-bound{stroke:var(--ink2);stroke-dasharray:2 5;stroke-width:2}.l-cm{stroke:var(--cm)}.l-sl{stroke:var(--acc)}.l-rn{stroke:var(--rn)}.l-pt{stroke:var(--ink2);stroke-width:1.8}
.mk{stroke:none}.mk.l-cm{fill:var(--cm)}.mk.l-sl{fill:var(--acc)}.mk.l-rn{fill:var(--rn)}.mk.l-pt{fill:var(--ink2)}
.ll{font-size:14px;stroke:none}.ll.l-bound{fill:var(--ink2)}.ll.l-cm{fill:var(--cm)}.ll.l-sl{fill:var(--acc)}.ll.l-rn{fill:var(--ink2)}
.b-half{fill:#d9d2ee}.b-coarse{fill:var(--acc)}.gap{fill:var(--acc);opacity:.13}
"""

HTML = f"""<!doctype html><meta charset="utf-8"><title>Mock-ups: do the clusters carry the step between layers?</title><style>{CSS}</style>
<h1>Mock-ups: do the clusters carry the step from one layer to the next?</h1>
<p>Real numbers (ResNet-20, 2,000 images, each layer’s walk as stored). SLaTE’s 12 clusters are spread over depth, so 6 to 9 are present at any one layer; the Coherent Modes clusters here are recomputed for each pair of adjacent layers with that same number.</p>
<h2>The game (shared by every option)</h2>{game()}
<h2>A · The square, one per transition</h2>{optA()}
<h2>B · One line along depth, the square as its legend</h2>{optB()}
<h2>C · Split bars</h2>{optC()}
<h2>D · Two routes: cluster before the step, or after</h2>{optD()}
"""
(ROOT / 'cx/mock/transition.html').write_text(HTML)
print('wrote cx/mock/transition.html')
