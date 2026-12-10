// Talk tab: the two activation-cell slides (round 6). Schematic drawings, not data.
//   cells-measure (t-plateaus): an LLM across the top, two of its blocks marked (move here · layer ℓ, read off · layer ℓ′).
//     Below, left to right: [activation space at ℓ] two real activations h₁, h₂, the straight segment between them and a
//     point moving along it (α from 0 to 1); one solid cell wall crosses the segment; dashed fragments of other possible
//     walls carry a "?" (how the cells are organised is open). [activation space at ℓ′] the image of the moving point
//     stays at f(h₁) (all land here), then jumps to f(h₂) when the wall is crossed. [curve] change at ℓ′ against α:
//     plateau, jump, plateau, drawn to the reported shape. One slow pass, a long hold, repeat (cycle()).
//   mesoscale (t-cells): round 7, back to the hierarchical picture through depth (simplified; Charles says so aloud):
//     four layer sheets under a small network; cells → one point per cell → classes (mesoscale) → animals / vehicles.
import { s, el, rng, tx, cls, net, transformer, cycle } from "./talk_v2_common.js";

const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const sig = z => 1 / (1 + Math.exp(-z));
const P = (pts, close) => pts.length ? "M" + pts.map(p => p[0].toFixed(1) + "," + p[1].toFixed(1)).join("L") + (close ? "Z" : "") : "";
const dot = (g, x, y, r, fill, cl) => { const e = s("circle", { cx: x, cy: y, r, fill, ...(cl ? { class: cl } : {}) }); g.append(e); return e; };
const T = (g, x, y, str, cl, anchor, extra = {}) => { const e = tx(x, y, cl, str, anchor); for (const k in extra) e.setAttribute(k, extra[k]); g.append(e); return e; };
const box = (g, x, y, w, h, label) => { g.append(s("rect", { x, y, width: w, height: h, rx: 12, class: "v2c-box" })); if (label) T(g, x + 16, y + 32, label, "v2c-plab"); };
const lead = (g, x, y1, y2) => g.append(s("path", { d: `M${x},${y1}V${y2}`, class: "v2c-lead" }));

// one Play/Pause button per slide (class pf-play; talk.js places it). Runs by itself while on screen (one slow pass,
// a long hold, repeat); the button pauses on the current frame and resumes from the start of a pass.
function player(body, frame, opts) {
  const b = el("button", "pf-btn pf-play", "Pause"); b.type = "button";
  body.classList.add("v2c-body"); body.append(b);
  let run = cycle(body, frame, opts);
  b.addEventListener("click", () => {
    if (run) { run.stop(); run = null; b.textContent = "Play"; }
    else { run = cycle(body, frame, opts); b.textContent = "Pause"; }
  });
}

// ======================================================================= cells-measure (t-plateaus)
function cellsMeasure(body) {
  const W = 1440, H = 572;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "v2c-svg", role: "img",
    "aria-label": "Schematic, not data. A language model with two blocks marked: layer l, where an activation is moved, and a later layer l-prime, where the result is read off. Left box, activation space at layer l: two activations h1 and h2 joined by a straight segment; a point moves from h1 to h2; one solid cell wall crosses the segment; dashed fragments of other possible walls are marked with question marks. Middle box, activation space at layer l-prime: the moving point's image stays at f(h1), then jumps to f(h2) when the wall is crossed. Right box: change at layer l-prime against alpha: a plateau, a jump, a plateau." });
  // round 8: the name sits to the left of the glyph ("transformer / LLM", right-aligned); the glyph starts further
  // right and is a little narrower, so blocks 1 and 6 still fall inside the two activation-space boxes below.
  const N = transformer(svg, { x: 290, y: 44, w: 710, blocks: 9, tokens: 3, gap: 14, kind: "lm", on: [1, 6], words: ["the", "cat", "sat"] });
  T(svg, 226, 39, "transformer", "v2c-net", "end"); T(svg, 226, 73, "LLM", "v2c-net", "end");
  const PY = 150, PH = 400, PW = 420, A = { x: 30 }, B = { x: 530 }, C = { x: 1030, w: 390 };
  for (const [x, t] of [[N.block(1), "move here · layer ℓ"], [N.block(6), "read off · layer ℓ′"]]) { lead(svg, x, N.bottom + 8, PY - 4); T(svg, x + 14, 116, t, "v2c-lab v2c-acc"); }
  box(svg, A.x, PY, PW, PH, "activation space at ℓ");
  box(svg, B.x, PY, PW, PH, "activation space at ℓ′");
  box(svg, C.x, PY, C.w, PH);

  // ---- layer ℓ (panel coordinates: gA is translated to the box corner)
  const gA = s("g", { transform: `translate(${A.x},${PY})` }), gB = s("g", { transform: `translate(${B.x},${PY})` });
  const h1 = [92, 292], h2 = [334, 196], AW = 0.46, at = a => [lerp(h1[0], h2[0], a), lerp(h1[1], h2[1], a)], Wp = at(AW);
  // hypothesised cells: dashed closed walls, some meeting the one measured wall, none crossing the segment; "?" inside
  const CELLS = [
    [[168, 109], [112, 90], [54, 118], [46, 178], [96, 206], [189, 189]],                 // above h₁, against the wall
    [[206, 326], [150, 314], [108, 338], [122, 382], [205, 384]],                          // below h₁, against the wall
    [[179, 148], [232, 126], [264, 160], [244, 202], [193, 211]],                          // right of the wall, above
    [[232, 126], [272, 82], [340, 76], [378, 118], [354, 166], [264, 160]],                // next to it
    [[206, 319], [262, 282], [322, 268], [354, 302], [334, 340], [264, 344], [207, 348]], // right of the wall, below
    [[322, 268], [378, 234], [404, 272], [398, 334], [354, 302]],                         // next to it
  ];
  CELLS.forEach(c => gA.append(s("path", { d: P(c, true), class: "v2c-maybe" })));
  for (const k of [0, 1, 3, 4]) { const c = CELLS[k], x = c.reduce((a, q) => a + q[0], 0) / c.length, y = c.reduce((a, q) => a + q[1], 0) / c.length; T(gA, x, y + 11, "?", "v2c-q", "middle"); }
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
  T(gA, h1[0] - 20, h1[1] + 10, "h₁", "v2c-labb", "end"); T(gA, h2[0] + 18, h2[1] + 34, "h₂", "v2c-labb", "start");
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
// Round 7 (Charles: back to the hierarchical picture, "simplified", said aloud): four layer sheets left to right, each
// directly under its layer of a small network. Sheet 1: inputs (dots, colour = class) sitting in cells. Sheet 2: each
// cell has collapsed to one point. Sheet 3, mesoscale: each class has collapsed to one point (cats, deer, cars, ships).
// Sheet 4, coarse: animals, vehicles. One pass sends the points sheet to sheet; at the end the cat cells on sheet 1 and
// the cats point on sheet 3 are picked out in the accent: one mesoscale group. Class 5 (dog) is orange in the palette,
// which collides with the accent, so the animals are cats and deer.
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
const MKIND = [{ k: "cats", c: 3, top: 0 }, { k: "deer", c: 4, top: 0 }, { k: "cars", c: 1, top: 1 }, { k: "ships", c: 8, top: 1 }];
const TOPS = ["animals", "vehicles"];
function makeHier(U) {
  const R = rng(41), cen = [[140, 150], [345, 140], [150, 355], [350, 350]], cells = [], dots = [];
  const sink = [[245, 150], [250, 360]], mid = cen.map((c, k) => { const S0 = sink[MKIND[k].top]; return [c[0] + 0.25 * (S0[0] - c[0]), c[1] + 0.25 * (S0[1] - c[1])]; });
  MKIND.forEach((G, k) => {
    let made = 0, tries = 0;
    while (made < 5 && tries++ < 4000) {
      const a = R() * 6.283, r = 30 + 85 * Math.sqrt(R()), C = [cen[k][0] + r * Math.cos(a), cen[k][1] + r * Math.sin(a)];
      if (C[0] < 40 || C[0] > U - 40 || C[1] < 40 || C[1] > U - 40 || cells.some(c => Math.hypot(c.C[0] - C[0], c.C[1] - C[1]) < 58)) continue;
      const ci = cells.length, cell = { k, C, dots: [] }; cells.push(cell); made++;
      const nd = 4 + (R() < 0.35 ? 1 : 0), d0 = R() * 6.283;
      for (let q = 0; q < nd; q++) { const ad = d0 + q * 6.283 / nd + (R() - .5) * .5, rd = 8 + R() * 6;
        cell.dots.push(dots.length); dots.push({ k, c: ci, p: [C[0] + rd * Math.cos(ad), C[1] + rd * Math.sin(ad)] }); }
    }
  });
  cells.forEach(c => c.hull = padHull(c.dots.map(i => dots[i].p), 9));
  // where each input is on the four sheets
  const jit = () => (R() - .5);
  cells.forEach(c => { c.p1 = [c.C[0] + 0.12 * (cen[c.k][0] - c.C[0]), c.C[1] + 0.12 * (cen[c.k][1] - c.C[1])]; c.p2 = [mid[c.k][0] + 9 * jit(), mid[c.k][1] + 9 * jit()]; });
  const off = [[-8, -3], [8, 3], [-8, 3], [8, -3]];
  dots.forEach(d => { const c = cells[d.c], S0 = sink[MKIND[d.k].top];
    d.B = [d.p, [c.p1[0] + 3 * jit(), c.p1[1] + 3 * jit()], [c.p2[0] + 3 * jit(), c.p2[1] + 3 * jit()], [S0[0] + off[d.k][0] + 7 * jit(), S0[1] + off[d.k][1] + 7 * jit()]]; });
  return { cells, dots, mid, sink };
}
function mesoscale(body) {
  const W = 1520, H = 724, U = 500, ax = 0.6, ay = -0.17, by = 1.0, F0 = 168, E = [40, 432, 824, 1216];
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "v2c-svg v2c-meso", role: "img",
    "aria-label": "Schematic, not data, and simplified. A network with four of its layers marked; under each, a sheet of activation space at that layer. First sheet: inputs, coloured by class, sitting in small cells. Second sheet: each cell has collapsed to one point. Third sheet, mesoscale: each class has collapsed to one point: cats, deer, cars, ships. Fourth sheet, coarse: two points, animals and vehicles. The cat cells on the first sheet and the cats point on the third sheet are picked out." });
  const G = makeHier(U), scr = (k, p) => [E[k] + ax * p[0], F0 + ay * p[0] + by * p[1]];
  const cx = k => E[k] + ax * U / 2, topY = F0 + ay * U / 2, botY = F0 + ay * U / 2 + by * U;
  // the network, its four marked layers directly above the sheets
  const N = net(svg, { x: cx(0), y: 38, w: cx(3) - cx(0), h: 42, layers: 7, nodes: [3, 4, 4, 4, 4, 4, 2], r: 5.5 });
  const nodes = [...N.g.querySelectorAll("circle")];
  for (let k = 0; k < 4; k++) svg.append(s("path", { d: `M${cx(k)},${N.bottom + 12}V${topY - 8}`, class: "v2c-lead2" }));
  // sheets
  const sheets = [];
  for (let k = 0; k < 4; k++) {
    const g = s("g", { transform: `matrix(${ax},${ay},0,${by},${E[k]},${F0})` });
    g.append(s("rect", { x: 0, y: 0, width: U, height: U, rx: 10, class: "v2c-sheet", "vector-effect": "non-scaling-stroke" }));
    svg.append(g); sheets.push(g);
  }
  G.cells.forEach(c => { c.el = s("path", { d: blob(c.hull), class: "v2c-cell", "vector-effect": "non-scaling-stroke" }); sheets[0].append(c.el); });
  // trajectories, then dots, then movers
  const gT = s("g", { class: "v2c-traj" }), gD = s("g", {}), gM = s("g", {});
  svg.append(gT, gD, gM);
  G.dots.forEach(d => {
    d.S = d.B.map((q, k) => scr(k, q));
    d.seg = [0, 1, 2].map(k => { const e = s("line", { x1: d.S[k][0], y1: d.S[k][1], x2: d.S[k][0], y2: d.S[k][1], stroke: cls(MKIND[d.k].c) }); gT.append(e); return e; });
    d.dot = d.S.map((q, k) => dot(gD, q[0], q[1], k ? 5.2 : 4.6, cls(MKIND[d.k].c)));
    d.mv = dot(gM, 0, 0, 5, cls(MKIND[d.k].c), "v2c-mvd");
  });
  // the picked-out mesoscale group: the cats point on sheet 3, ringed
  const catS = G.dots.filter(d => d.k === 0).map(d => d.S[2]), rc = [catS.reduce((a, q) => a + q[0], 0) / catS.length, catS.reduce((a, q) => a + q[1], 0) / catS.length];
  const ring = s("circle", { cx: rc[0], cy: rc[1], r: Math.max(...catS.map(q => Math.hypot(q[0] - rc[0], q[1] - rc[1]))) + 13, class: "v2c-ring" }); svg.append(ring);
  // labels: classes at sheet 3, top groups at sheet 4, one word under each sheet
  const lab3 = G.mid.map((m, k) => { const q = scr(2, m), right = k % 2 === 1, up = k !== 2;
    return T(svg, q[0] + (right ? 22 : -22), q[1] + (up ? -20 : 40), MKIND[k].k, "v2c-cl v2c-halo", right ? "start" : "end", { style: `fill:${cls(MKIND[k].c)}` }); });
  const lab4 = G.sink.map((m, j) => { const q = scr(3, m); return T(svg, q[0], q[1] + (j ? 52 : -30), TOPS[j], "v2c-cl v2c-halo", "middle"); });
  ["cells", "one point per cell", "mesoscale", "coarse"].forEach((w, k) => T(svg, cx(k), botY + 46, w, k === 2 ? "v2c-lab v2c-acc v2c-big" : "v2c-lab", "middle"));
  T(svg, W - 8, H - 6, "colour = class", "v2c-sub", "end");

  const sm = v => { v = clamp(v, 0, 1); return v * v * (3 - 2 * v); };
  const ST = [[0.02, 0.26], [0.33, 0.57], [0.64, 0.86]];        // travel windows sheet k → k+1
  const frame = u => {
    const f = ST.map(([a, b]) => sm((u - a) / (b - a))), hi = sm((u - 0.88) / 0.1);
    G.dots.forEach(d => {
      let moving = null;
      d.seg.forEach((e, k) => {
        const p = d.S[k], q = d.S[k + 1], v = f[k];
        e.setAttribute("x2", lerp(p[0], q[0], v)); e.setAttribute("y2", lerp(p[1], q[1], v));
        e.setAttribute("stroke-opacity", (d.k === 0 && k < 2 ? lerp(0.2, 0.6, hi) : 0.2) * (v > 0 ? 1 : 0));
        if (v > 0 && v < 1) moving = [lerp(p[0], q[0], v), lerp(p[1], q[1], v)];
      });
      d.dot.forEach((e, k) => e.setAttribute("opacity", k === 0 || f[k - 1] >= 1 ? 1 : 0));
      if (moving) { d.mv.setAttribute("cx", moving[0]); d.mv.setAttribute("cy", moving[1]); d.mv.setAttribute("opacity", 1); } else d.mv.setAttribute("opacity", 0);
    });
    lab3.forEach(e => e.setAttribute("opacity", sm((u - 0.5) / 0.08))); lab4.forEach(e => e.setAttribute("opacity", sm((u - 0.8) / 0.08)));
    G.cells.forEach(c => c.el.classList.toggle("on", c.k === 0 && hi > 0.5));
    ring.setAttribute("opacity", hi);
    const reached = [0, ...f.map((v, k) => v >= 1 ? k + 1 : -1).filter(k => k > 0)].map(k => 2 * k);
    nodes.forEach(e => e.classList.toggle("on", reached.includes(+e.dataset.k)));
  };
  body.replaceChildren(svg);
  player(body, frame, { dur: 11, hold: 7, lead: 1.2 });
}

export const V2CELLS = { "cells-measure": cellsMeasure, mesoscale };
