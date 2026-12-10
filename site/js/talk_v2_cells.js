// Talk tab: the two activation-cell slides (round 6). Schematic drawings, not data.
//   cells-measure (t-plateaus): an LLM across the top, two of its blocks marked (move here · layer ℓ, read off · layer ℓ′).
//     Below, left to right: [activation space at ℓ] two real activations h₁, h₂, the straight segment between them and a
//     point moving along it (α from 0 to 1); one solid cell wall crosses the segment; dashed fragments of other possible
//     walls carry a "?" (how the cells are organised is open). [activation space at ℓ′] the image of the moving point
//     stays at f(h₁) (all land here), then jumps to f(h₂) when the wall is crossed. [curve] change at ℓ′ against α:
//     plateau, jump, plateau, drawn to the reported shape. One slow pass, a long hold, repeat (cycle()).
//   mesoscale (t-cells): one layer only (no depth, no time). An LLM across the top with one block marked (layer ℓ); below,
//     the cells at ℓ (boxed, dots coloured by class, mesoscale groups outlined in the accent) and, beside them, a dendrogram
//     whose leaves are those cells, its vertical axis scale (finer at the leaves, coarser at the root), cut at three heights.
import { s, el, rng, tx, cls, transformer, cycle } from "./talk_v2_common.js";

const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const sig = z => 1 / (1 + Math.exp(-z));
const P = (pts, close) => pts.length ? "M" + pts.map(p => p[0].toFixed(1) + "," + p[1].toFixed(1)).join("L") + (close ? "Z" : "") : "";
const dot = (g, x, y, r, fill, cl) => { const e = s("circle", { cx: x, cy: y, r, fill, ...(cl ? { class: cl } : {}) }); g.append(e); return e; };
const T = (g, x, y, str, cl, anchor, extra = {}) => { const e = tx(x, y, cl, str, anchor); for (const k in extra) e.setAttribute(k, extra[k]); g.append(e); return e; };
const box = (g, x, y, w, h, label) => { g.append(s("rect", { x, y, width: w, height: h, rx: 12, class: "v2c-box" })); if (label) T(g, x + 16, y + 32, label, "v2c-plab"); };
const lead = (g, x, y1, y2) => g.append(s("path", { d: `M${x},${y1}V${y2}`, class: "v2c-lead" }));

// play/pause (top right of the figure). Runs by itself while on screen (one slow pass, a long hold, repeat); the
// button pauses on the current frame and resumes from the start of a pass.
function player(body, frame, opts) {
  const b = el("button", "v2c-play", "❚❚"); b.type = "button"; b.title = "Pause";
  body.classList.add("v2c-body"); body.append(b);
  let run = cycle(body, frame, opts);
  b.addEventListener("click", () => {
    if (run) { run.stop(); run = null; b.textContent = "▶"; b.title = "Play"; }
    else { run = cycle(body, frame, opts); b.textContent = "❚❚"; b.title = "Pause"; }
  });
}

// ======================================================================= cells-measure (t-plateaus)
function cellsMeasure(body) {
  const W = 1440, H = 572;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "v2c-svg", role: "img",
    "aria-label": "Schematic, not data. A language model with two blocks marked: layer l, where an activation is moved, and a later layer l-prime, where the result is read off. Left box, activation space at layer l: two activations h1 and h2 joined by a straight segment; a point moves from h1 to h2; one solid cell wall crosses the segment; dashed fragments of other possible walls are marked with question marks. Middle box, activation space at layer l-prime: the moving point's image stays at f(h1), then jumps to f(h2) when the wall is crossed. Right box: change at layer l-prime against alpha: a plateau, a jump, a plateau." });
  const N = transformer(svg, { x: 90, y: 44, w: 900, blocks: 9, tokens: 3, gap: 14, kind: "lm", on: [1, 6], words: ["the", "cat", "sat"] });
  const PY = 150, PH = 400, PW = 420, A = { x: N.block(1) - PW / 2 }, B = { x: N.block(6) - PW / 2 }, C = { x: 1030, w: 390 };
  for (const [x, t] of [[N.block(1), "move here · layer ℓ"], [N.block(6), "read off · layer ℓ′"]]) { lead(svg, x, N.bottom + 8, PY - 4); T(svg, x + 14, 116, t, "v2c-lab v2c-acc"); }
  box(svg, A.x, PY, PW, PH, "activation space at ℓ");
  box(svg, B.x, PY, PW, PH, "activation space at ℓ′");
  box(svg, C.x, PY, C.w, PH);

  // ---- layer ℓ (panel coordinates: gA is translated to the box corner)
  const gA = s("g", { transform: `translate(${A.x},${PY})` }), gB = s("g", { transform: `translate(${B.x},${PY})` });
  const h1 = [92, 292], h2 = [334, 196], AW = 0.46, at = a => [lerp(h1[0], h2[0], a), lerp(h1[1], h2[1], a)], Wp = at(AW);
  // dashed fragments of other possible walls (none crosses the segment), each family with a "?"
  gA.append(s("path", { d: "M222,104 C262,96 300,84 342,92 M342,92 C360,96 378,108 392,126 M40,206 C64,178 98,166 138,156 M266,300 C300,318 336,338 392,346 M58,352 C92,336 120,334 156,348", class: "v2c-maybe" }));
  for (const [x, y] of [[372, 82], [86, 152], [406, 318]]) T(gA, x, y, "?", "v2c-q", "middle");
  // the one wall the segment crosses (solid), drawn through the crossing point
  gA.append(s("path", { d: `M${Wp[0] - 46},74 C${Wp[0] - 14},${Wp[1] - 80} ${Wp[0] + 10},${Wp[1] + 40} ${Wp[0] + 2},${PH - 26}`, class: "v2c-wall" }));
  T(gA, Wp[0] + 16, PH - 22, "cell wall", "v2c-lab");
  gA.append(s("path", { d: P([h1, h2]), class: "v2c-seg" }));
  // nearby activations on the segment (they land together at ℓ′)
  const SAMP = [0.12, 0.24, 0.35, 0.62, 0.76, 0.88];
  // ---- layer ℓ′
  const f1 = [118, 300], f2 = [300, 172];
  const imgAt = a => {               // drawn to the reported shape: nearly flat, a sharp jump at the wall, nearly flat
    const g = sig((a - AW) / 0.016), d1 = [f1[0] + 7 * a, f1[1] - 3 * a], d2 = [f2[0] - 7 * (1 - a), f2[1] + 4 * (1 - a)];
    return [lerp(d1[0], d2[0], g), lerp(d1[1], d2[1], g)];
  };
  for (const a of SAMP) { const p = at(a); dot(gA, p[0], p[1], 4, "var(--ink-2)"); const q = imgAt(a); dot(gB, q[0], q[1], 4, "var(--ink-2)"); }
  gB.append(s("path", { d: P([f1, f2]), class: "v2c-jumpline" }));
  dot(gA, h1[0], h1[1], 9, "var(--fg)", "v2c-h"); dot(gA, h2[0], h2[1], 9, "var(--fg)", "v2c-h");
  T(gA, h1[0] - 20, h1[1] + 10, "h₁", "v2c-labb", "end"); T(gA, h2[0] + 4, h2[1] - 24, "h₂", "v2c-labb", "middle");
  dot(gB, f1[0], f1[1], 9, "var(--fg)", "v2c-h"); dot(gB, f2[0], f2[1], 9, "var(--fg)", "v2c-h");
  T(gB, f1[0], f1[1] + 44, "f(h₁)", "v2c-labb", "middle"); T(gB, f1[0], f1[1] + 76, "all land here", "v2c-sub", "middle");
  T(gB, f2[0] + 4, f2[1] - 26, "f(h₂)", "v2c-labb", "middle");
  svg.append(gA, gB);

  // ---- the curve (boxed): change at ℓ′ against α
  const X0 = C.x + 58, X1 = C.x + C.w - 30, YB = PY + PH - 80, YT = PY + 96;
  const chg = a => Math.hypot(imgAt(a)[0] - f1[0], imgAt(a)[1] - f1[1]), cmax = chg(1);
  const X = a => lerp(X0, X1, a), Y = a => YB - chg(a) / cmax * (YB - YT);
  svg.append(s("path", { d: `M${X0},${YT - 40}V${YB}H${X1 + 10}`, class: "v2c-axis" }));
  T(svg, X0 + 10, PY + 42, "change at ℓ′", "v2c-lab");
  T(svg, X0, YB + 34, "h₁", "v2c-sub", "middle"); T(svg, X1, YB + 34, "h₂", "v2c-sub", "middle"); T(svg, (X0 + X1) / 2, YB + 40, "α", "v2c-labb", "middle");
  const full = []; for (let i = 0; i <= 400; i++) full.push([X(i / 400), Y(i / 400)]);
  svg.append(s("path", { d: P(full), class: "v2c-curve" }));
  T(svg, (X0 + X(AW)) / 2, YB - 16, "plateau", "v2c-sub", "middle"); T(svg, X(AW) - 12, (YB + YT) / 2 + 8, "jump", "v2c-sub", "end"); T(svg, (X(AW) + X1) / 2 + 6, YT - 16, "plateau", "v2c-sub", "middle");
  const traced = s("path", { class: "v2c-traced" }), mk = s("circle", { r: 8, class: "v2c-mv" }); svg.append(traced, mk);

  // ---- moving parts
  const trail = s("path", { class: "v2c-trail" }), mv = s("circle", { r: 9, class: "v2c-mv" }), al = T(gA, 0, 0, "α", "v2c-acc v2c-alpha", "middle"); gA.append(trail, mv, al);
  const ring = s("circle", { r: 17, class: "v2c-ring" }), im = s("circle", { r: 8.5, class: "v2c-mv" }); gB.append(ring, im);
  const link = s("path", { class: "v2c-link" }); svg.append(link);
  // time → α: slower near the wall so the jump at ℓ′ can be followed (speed dips to 30% around α = AW)
  const TA = [0]; for (let i = 1; i <= 1000; i++) { const a = i / 1000; TA.push(TA[i - 1] + 1 / (1 - 0.7 * Math.exp(-(((a - AW) / 0.05) ** 2)))); }
  const alpha = u => { const t = u * TA[1000]; let lo = 0, hi = 1000; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (TA[m] < t) lo = m; else hi = m; } return hi / 1000; };
  const frame = u => {
    const a = alpha(u), p = at(a), q = imgAt(a);
    trail.setAttribute("d", P([h1, p])); mv.setAttribute("cx", p[0]); mv.setAttribute("cy", p[1]);
    al.setAttribute("x", p[0] + 4); al.setAttribute("y", p[1] + 38); al.setAttribute("opacity", a > 0.03 && a < 0.94 ? 1 : 0);
    im.setAttribute("cx", q[0]); im.setAttribute("cy", q[1]); ring.setAttribute("cx", q[0]); ring.setAttribute("cy", q[1]);
    const ax = A.x + p[0], ay = PY + p[1], bx = B.x + q[0], by = PY + q[1], mx = (ax + bx) / 2, top = Math.min(ay, by) - 90;
    link.setAttribute("d", `M${ax},${ay}C${mx},${top} ${mx},${top} ${bx},${by}`);
    traced.setAttribute("d", P(full.slice(0, Math.round(a * 400) + 1))); mk.setAttribute("cx", X(a)); mk.setAttribute("cy", Y(a));
  };
  body.replaceChildren(svg);
  player(body, frame, { dur: 8, hold: 6, lead: 1.2 });
}

// ======================================================================= mesoscale (t-cells)
// The nested groups at layer ℓ: 4 coarse groups (classes), each 2–4 mesoscale groups, each 2–3 cells, each 3–4 inputs.
const COARSE = [{ k: "cats", c: 3 }, { k: "cars", c: 1 }, { k: "birds", c: 2 }, { k: "ships", c: 8 }];
function hull(pts) {
  const p = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1]), cr = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], up = [];
  for (const q of p) { while (lo.length > 1 && cr(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (const q of p.reverse()) { while (up.length > 1 && cr(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}
const padHull = (pts, r) => hull(pts.flatMap(q => Array.from({ length: 16 }, (_, i) => [q[0] + r * Math.cos(i * Math.PI / 8), q[1] + r * Math.sin(i * Math.PI / 8)])));
// closed smooth path through a polygon (midpoint quadratic splines)
const blob = poly => { const n = poly.length, m = i => [(poly[i % n][0] + poly[(i + 1) % n][0]) / 2, (poly[i % n][1] + poly[(i + 1) % n][1]) / 2];
  let d = `M${m(0)[0].toFixed(1)},${m(0)[1].toFixed(1)}`; for (let i = 1; i <= n; i++) { const c = poly[i % n], e = m(i); d += `Q${c[0].toFixed(1)},${c[1].toFixed(1)} ${e[0].toFixed(1)},${e[1].toFixed(1)}`; } return d + "Z"; };
function makeGroups() {
  const R = rng(31), NM = [3, 3, 2, 3], cen = [[105, 92], [318, 92], [105, 282], [318, 282]], cells = [], meso = [], dots = [];
  COARSE.forEach((G, k) => {
    const nm = NM[k], rm = nm === 2 ? 34 : 42, a0 = R() * 6.28;
    for (let j = 0; j < nm; j++) {
      const am = a0 + j * 2 * Math.PI / nm + (R() - 0.5) * 0.3, M = [cen[k][0] + rm * Math.cos(am), cen[k][1] + rm * Math.sin(am)], mi = meso.length;
      meso.push({ k, M, cells: [] });
      const nc = R() < 0.3 ? 2 : 3, rc = nc === 2 ? 11 : 14, b0 = R() * 6.28;
      for (let i = 0; i < nc; i++) {
        const ac = b0 + i * 2 * Math.PI / nc + (R() - 0.5) * 0.3, Cc = [M[0] + rc * Math.cos(ac), M[1] + rc * Math.sin(ac)], ci = cells.length;
        cells.push({ k, m: mi, C: Cc, dots: [] }); meso[mi].cells.push(ci);
        const nd = 3 + (R() < 0.4 ? 1 : 0), d0 = R() * 6.28;
        for (let q = 0; q < nd; q++) { const ad = d0 + q * 2 * Math.PI / nd, rd = 4.2 + R() * 1.4;
          cells[ci].dots.push(dots.length); dots.push({ k, m: mi, c: ci, p: [Cc[0] + rd * Math.cos(ad), Cc[1] + rd * Math.sin(ad)] }); }
      }
    }
  });
  cells.forEach(c => c.hull = padHull(c.dots.map(i => dots[i].p), 6.6));
  meso.forEach(m => m.hull = padHull(m.cells.flatMap(i => cells[i].hull), 5));
  const coarse = COARSE.map((G, k) => ({ ...G, C: cen[k], hull: padHull(meso.filter(m => m.k === k).flatMap(m => m.hull), 7) }));
  return { cells, meso, dots, coarse };
}
// One layer, no time and no depth: the cells at layer ℓ (left, boxed) and a dendrogram of the same cells (right). The
// tree's vertical axis is scale (finer at the leaves, coarser at the root), cut at three heights; the mesoscale cut is the
// accent. One mesoscale group is picked out in both drawings and joined by a dashed line. Static on purpose.
function mesoscale(body) {
  const W = 1440, H = 640;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "v2c-svg", role: "img",
    "aria-label": "Schematic, not data. A language model with one block marked, layer l. Left box, activation space at layer l: the inputs (dots coloured by class) sit in cells, the smallest units; the cells form mesoscale groups (outlined), which form coarser groups. Right: a dendrogram of the same cells, leaves at the bottom; its vertical axis is scale, from finer at the leaves to coarser at the root, cut at three heights: cells, mesoscale, coarse. One mesoscale group is picked out in both." });
  const G = makeGroups();
  const BX = 30, BW = 620, PY = 150, PH = 440;
  const N = transformer(svg, { x: BX + 70, y: 52, w: BW - 110, blocks: 7, tokens: 3, gap: 14, kind: "lm", on: [3], words: ["the", "cat", "sat"] });
  lead(svg, N.block(3), N.bottom + 8, PY - 4); T(svg, N.block(3) + 14, 118, "layer ℓ", "v2c-lab v2c-acc");
  box(svg, BX, PY, BW, PH, "activation space at ℓ");

  // ---- the cells, fitted into the box
  const all = G.cells.flatMap(c => c.hull), xs0 = all.map(q => q[0]), ys0 = all.map(q => q[1]);
  const bx = [Math.min(...xs0), Math.max(...xs0)], by = [Math.min(...ys0), Math.max(...ys0)];
  const inner = { x: BX + 40, y: PY + 62, w: BW - 80, h: PH - 92 }, sc = Math.min(inner.w / (bx[1] - bx[0]), inner.h / (by[1] - by[0]));
  const ox = inner.x + (inner.w - sc * (bx[1] - bx[0])) / 2 - sc * bx[0], oy = inner.y + (inner.h - sc * (by[1] - by[0])) / 2 - sc * by[0];
  const g1 = s("g", { transform: `translate(${ox.toFixed(1)},${oy.toFixed(1)}) scale(${sc.toFixed(4)})` }); svg.append(g1);
  const toS = q => [ox + sc * q[0], oy + sc * q[1]];
  const hm = G.meso.map((m, i) => i).filter(i => G.meso[i].k === 3).sort((a, b) => G.meso[b].M[0] + 0.3 * G.meso[b].M[1] - G.meso[a].M[0] - 0.3 * G.meso[a].M[1])[0];
  G.meso.forEach((m, i) => g1.append(s("path", { d: blob(m.hull), class: "v2c-meso-o" + (i === hm ? " on" : "") })));
  G.cells.forEach(c => g1.append(s("path", { d: blob(c.hull), class: "v2c-cell" })));
  G.dots.forEach(d => dot(g1, d.p[0], d.p[1], 3.3, cls(COARSE[d.k].c)));
  T(svg, BX + 16, PY + PH + 34, "colour = class", "v2c-sub");

  // ---- the dendrogram: leaves = cells along the bottom; merges within a band of heights per scale
  const TX0 = 760, TX1 = 1190, LY = PY + PH - 34;
  const band = { cell: [LY - 118, LY - 58], meso: [LY - 262, LY - 196], coarse: [LY - 380, LY - 326], root: LY - 420 };
  const cut = { cells: LY - 30, mesoscale: LY - 156, coarse: LY - 296 };
  const Rt = rng(5), gT = s("g", {}); svg.append(gT);
  let dn = "", dh = "";
  // merge a row of nodes into one, at increasing heights inside [lo, hi] (heights run upward: smaller y)
  const merge = (nodes, [hi, lo], on) => {
    const hs = Array.from({ length: nodes.length - 1 }, () => lerp(lo, hi, 0.15 + 0.7 * Rt())).sort((a, b) => b - a);
    let cur = nodes[0];
    nodes.slice(1).forEach((nd, i) => {
      const y = Math.min(hs[i], cur.y - 8, nd.y - 8), seg = `M${cur.x.toFixed(1)},${cur.y.toFixed(1)}V${y.toFixed(1)}H${nd.x.toFixed(1)}V${nd.y.toFixed(1)}`;
      if (on) dh += seg; else dn += seg;
      cur = { x: (cur.x + nd.x) / 2, y };
    });
    return cur;
  };
  const kOrder = [0, 2, 1, 3], leaves = [];
  kOrder.forEach(k => G.meso.forEach((m, i) => { if (m.k === k) m.cells.forEach(ci => leaves.push(ci)); }));
  const lx = new Map(leaves.map((ci, j) => [ci, lerp(TX0, TX1, j / (leaves.length - 1))]));
  const coarseNodes = kOrder.map(k => merge(G.meso.map((m, i) => i).filter(i => G.meso[i].k === k)
    .map(i => merge(G.meso[i].cells.map(ci => ({ x: lx.get(ci), y: LY })), band.cell, i === hm)), band.meso, false));
  const top = merge(coarseNodes, [band.coarse[0], band.coarse[1]], false);
  dn += `M${top.x.toFixed(1)},${top.y.toFixed(1)}V${band.root}`;
  gT.append(s("path", { d: dn, class: "v2c-tree" }), s("path", { d: dh, class: "v2c-tree on" }));
  leaves.forEach(ci => dot(gT, lx.get(ci), LY + 2, 4.6, cls(COARSE[G.cells[ci].k].c)));
  // the three cuts
  [["cells", "v2c-lab"], ["mesoscale", "v2c-lab v2c-acc v2c-big"], ["coarse", "v2c-lab"]].forEach(([t, c]) => {
    const y = cut[t];
    gT.append(s("path", { d: `M${TX0 - 22},${y}H${TX1 + 22}`, class: "v2c-cut" + (t === "mesoscale" ? " on" : "") }));
    T(gT, TX1 + 34, y + 9, t, c);
  });
  // scale axis
  const AX = 1404;
  svg.append(s("path", { d: `M${AX},${LY - 4}V${band.root + 14}`, class: "v2c-axis", "marker-end": "url(#v2c-arr)" }));
  const defs = s("defs", {}), mk = s("marker", { id: "v2c-arr", viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 9, markerHeight: 9, orient: "auto-start-reverse" });
  mk.append(s("path", { d: "M0,0L10,5L0,10Z", class: "v2c-arrh" })); defs.append(mk); svg.prepend(defs);
  svg.lastChild.setAttribute("marker-start", "url(#v2c-arr)");
  T(svg, AX, band.root - 2, "coarser", "v2c-sub", "middle"); T(svg, AX, LY + 30, "finer", "v2c-sub", "middle");

  // ---- the picked-out mesoscale group, joined between the two drawings
  const hx = G.meso[hm].cells.map(ci => lx.get(ci)), bY = LY + 22;
  gT.append(s("path", { d: `M${Math.min(...hx) - 8},${bY - 8}V${bY}H${Math.max(...hx) + 8}V${bY - 8}`, class: "v2c-brk" }));
  const hp = padHull(G.meso[hm].hull, 0).map(toS), e = hp.reduce((a, q) => q[0] + 0.4 * q[1] > a[0] + 0.4 * a[1] ? q : a);
  const sx = (Math.min(...hx) + Math.max(...hx)) / 2;
  svg.append(s("path", { d: `M${e[0] + 6},${e[1] + 4}C${BX + BW + 60},${PY + PH + 30} ${sx - 40},${PY + PH + 48} ${sx},${bY + 2}`, class: "v2c-link" }));

  body.replaceChildren(svg);
}

export const V2CELLS = { "cells-measure": cellsMeasure, mesoscale };
