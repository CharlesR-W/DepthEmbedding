// Talk tab, rounds 6-7: the three image-results slides (t-lineup, t-data, t-objective), one shared grid (see drawHead):
//   strip row   : one strip of real CIFAR-10 test images (probe10.png), each with a rim in its class colour (the dots'
//                 colour), centred over the panels and the same on all three slides; right of it, t-lineup: its only
//                 label and a fan into every network; t-data / t-objective: an arrow into the one shared network
//                 (ResNet-20 / ViT-B), drawn once. Network glyphs in the ink colour, drawn large; each lights its
//                 active layer in the accent orange in step with the player (lightGlyphs: on t-lineup each network
//                 at the layer the depth matching (the view's per-net "map", the same pairing the chart uses) pairs
//                 with the reference's; the stem / pool and logits sites light the stream's input / output end)
//   picture row : what differs per column: the network (t-lineup), two training images the size of the probe tiles
//                 (t-data), the training recipe as input -> target (t-objective)
//   name row    : the column's name under its picture, underlined in its chart colour, one quiet line under it
//   embeddings  : the player of site/js/primer.js (unchanged; its own titles hidden), one panel height on all slides
//   chart       : each network's distance from the reference at each layer, cursor following the player's depth
//                 (the player's opt-in "pf-depth" event, data-emit-depth), x axis aligned with the player's slider;
//                 a selector in the gutter picks the measure (an option is offered only if its array is in the JSON)
// Figures: res-lineup, res-data, res-objective (each a tfig placed after its slide's player).
// Numbers: assets/talk/results_curves.json, written by site/primer/talk_results_curves/ (curves2.py: data, objective;
// lineup_curves.py + add_r20s1.py: lineup). Per line object, arrays over layers l (A, B = the two networks' embedding
// rows at layer l, 2,000 images x K, each divided by its Frobenius norm):
//   proj  : D_l = |A A^T - B B^T|_F^2 / (|A A^T|_F^2 + |B B^T|_F^2), the spectral projector distance; no rotation;
//           0 = same, about 1 = unrelated (images shuffled)
//   resid : R_l = |A - B Q|_F^2 / |A|_F^2, one orthogonal Q for all layers
//   cka, cos (optional): the raw-activation comparisons, as distances (0 = same), same length as proj (cka is offered)
// Thumbnails: assets/talk/train_thumbs.png (+ .json): rows of 32 px images (training sets); every source image is 32 px,
// so large tiles are drawn with image-rendering: pixelated. The probe strip: assets/talk/probe10.png, one image of each
// of the ten CIFAR-10 classes (site/primer/talk_probe10.py), so its rims show every class.

import { s, tx, cls } from "./talk_fig_common.js";
import { resnet, transformer } from "./talk_v2_common.js";

const SPRITE = "assets/talk/train_thumbs.png";
const GUT = 150;                                    // left gutter of the slide's rows (row labels); see the css
const C = { a: "#3fb3e8", b: "#b07cf0", c: "#e34948", seed: "var(--ink-2)", base: "var(--mute)", ref: "var(--fg)" };
const MEASURES = [                                  // [key in the JSON, selector text]
  ["proj", "spectral projector distance"], ["resid", "residual"], ["cka", "CKA, raw activations"],
];                                                  // (the JSON also holds "cos"; it is not offered)
const R20 = [[3, 1], [3, 2], [3, 4]];

// per slide: the player's view, the reference, each panel's drawing and name, each chart line
const CFG = {
  lineup: {
    view: "depth-modes", ref: "r20s0", fan: true, dist: ["distance from", "ResNet-20"],
    panels: {
      r20s0: { name: "ResNet-20", col: C.ref, stages: R20 },
      r32s0: { name: "ResNet-32", col: C.a, stages: [[5, 1], [5, 2], [5, 4]] },
      r56s0: { name: "ResNet-56", col: C.b, stages: [[9, 1], [9, 2], [9, 4]] },
      // 13 convolutions + 1 linear layer in series: one rectangle per two layers, like a residual block's two
      v16s0: { name: "VGG-16", col: C.c, stages: [[1, 1], [1, 2], [2, 4], [3, 8]], skip: false },
    },
    lines: {
      r20s1: { name: "ResNet-20, other seed", short: "other seed", col: C.seed, quiet: true },
      r32s0: { name: "ResNet-32", col: C.a }, r56s0: { name: "ResNet-56", col: C.b }, v16s0: { name: "VGG-16", col: C.c },
      shuffled: { name: "images shuffled", col: C.base, dash: true },
    },
  },
  data: {
    view: "x1-data", ref: "c10-s0", dist: ["distance from", "the CIFAR-10 net"],
    panels: {
      "c10-s0": { name: "CIFAR-10", col: C.ref, train: "c10", pick: [1, 6] },
      "c10-s1": { name: "CIFAR-10", sub: "other seed", col: C.seed, train: "c10", pick: [2, 4] },
      "in32-s0": { name: "ImageNet", col: C.a, train: "in32", pick: [1, 4] },
      "c100-s0": { name: "CIFAR-100", col: C.b, train: "c100", pick: [3, 2] },
      "svhn-s0": { name: "SVHN digits", col: C.c, train: "svhn", pick: [5, 0] },
      "init-s0": { name: "untrained", col: C.base, train: null },
    },
    lines: {
      "c10-s1": { name: "CIFAR-10, other seed", short: "other seed", col: C.seed, quiet: true },
      "in32-s0": { name: "ImageNet", col: C.a }, "c100-s0": { name: "CIFAR-100", col: C.b },
      "svhn-s0": { name: "SVHN digits", short: "SVHN", col: C.c }, "init-s0": { name: "untrained", col: C.base, quiet: true },
      shuffled: { name: "images shuffled", col: C.base, dash: true },
    },
  },
  objective: {
    view: "vitb-modes", ref: "vitb-sup-deit", dist: ["distance from", "DeiT"],
    panels: {
      "vitb-sup-deit": { name: "DeiT", how: "supervised", what: "predict the label", col: C.ref, obj: "labels" },
      "vitb-dino": { name: "DINO", how: "self-distillation", what: "match its own output on another crop", col: C.a, obj: "crops" },
      "vitb-mae": { name: "MAE", how: "masked autoencoder", what: "reconstruct hidden patches", col: C.c, obj: "patches" },
      "vitb-init": { name: "untrained", what: "random weights", col: C.base, obj: null },
    },
    lines: {
      "vitb-dino": { name: "DINO", col: C.a },
      "vitb-mae": { name: "MAE", col: C.c },
      "vitb-init": { name: "untrained", col: C.base, quiet: true },
      shuffled: { name: "images shuffled", col: C.base, dash: true },
    },
  },
};

let curvesP = null, thumbsP = null;
const curves = () => curvesP ??= fetch("assets/talk/results_curves.json").then(r => r.json());
const thumbs = () => thumbsP ??= fetch("assets/talk/train_thumbs.json").then(r => r.json()).catch(() => null);

// one 32 px tile (row r, column c) of the sprite at (x, y), drawn z wide; crop = [sx, sy, side] in tile pixels;
// rim: a class colour drawn as a rim around the tile (probe images), else a thin grey frame
function tile(T, r, c, x, y, z, { crop = [0, 0, 32], rim = null } = {}) {
  const t = T?.tile ?? 32, cols = T?.cols ?? 8, rows = Object.keys(T?.rows ?? { a: 0, b: 0, c: 0, d: 0, e: 0 }).length;
  const [sx, sy, sd] = crop, g = s("g", { class: "rs-tile" + (z / sd >= 1.6 ? " rs-px" : "") });
  g.append(s("svg", { x, y, width: z, height: z, viewBox: `${c * t + sx} ${r * t + sy} ${sd} ${sd}`, preserveAspectRatio: "none" },
    s("image", { href: SPRITE, x: 0, y: 0, width: t * cols, height: t * rows, preserveAspectRatio: "none" })));
  g.append(rim ? s("rect", { x: x - 1.5, y: y - 1.5, width: z + 3, height: z + 3, rx: 2, class: "rs-rim", style: `stroke: ${rim}` })
    : s("rect", { x, y, width: z, height: z, class: "rs-tframe" }));
  return g;
}
// the probe strip: one CIFAR-10 test image of each of the ten classes (probe10.png, class order), rim = class colour,
// tiles of side z from x, top y; returns its right end
const PROBE10 = "assets/talk/probe10.png";
function strip(svg, T, x, y, z, gap) {
  for (let i = 0; i < 10; i++) {
    const xi = x + i * (z + gap), g = s("g", { class: "rs-tile" + (z >= 51 ? " rs-px" : "") });
    g.append(s("svg", { x: xi, y, width: z, height: z, viewBox: `${i * 32} 0 32 32`, preserveAspectRatio: "none" }, s("image", { href: PROBE10, x: 0, y: 0, width: 320, height: 32, preserveAspectRatio: "none" })));
    g.append(s("rect", { x: xi - 1.5, y: y - 1.5, width: z + 3, height: z + 3, rx: 2, class: "rs-rim", style: `stroke: ${cls(i)}` }));
    svg.append(g);
  }
  return x + 10 * (z + gap) - gap;
}
const arrow = (x1, y1, x2, y2, cls = "rs-arrow") => s("line", { x1, y1, x2, y2, class: cls, "marker-end": "url(#rs-ah)" });
const defs = () => s("defs", {}, s("marker", { id: "rs-ah", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto" }, s("path", { d: "M0,1 L10,5 L0,9 z", class: "rs-ahead" })));

// ------------------------------------------------------------------------------------------- the head over the panels
// One grid for all three slides (head-local y; the head is the same height everywhere, so the panels, slider and chart
// land at the same place on every slide):
//   strip row : the probe strip, ZT-px tiles, centred over the panels (identical on the three slides). To its right:
//               t-lineup: its label (the only slide that names it), and the fan from it into every network below;
//               t-data / t-objective: an arrow into the one network they share, drawn once.
//   picture row : what differs, one per column: t-lineup the network, t-data two training images (same ZT
//               tiles as the strip), t-objective the training recipe (input -> target, same tiles).
//   name row  : the column's name, centred under its picture, underlined in its chart colour; one quiet line under it.
const ZT = 64, ZG = 8;                               // tile side and gap, probe strip and training pictures alike
const Y_STRIP = 6, Y_PIC = 104, Y_NAME = Y_PIC + ZT + 30, Y_SUB = Y_NAME + 23, HEAD_H = Y_SUB + 16;
function drawHead(head, kind, cfg, ids, T, layout, view) {
  const player = head.closest(".pf-player"), panels = [...player.querySelectorAll(".pf-panels .pf-panel")];
  const W = head.clientWidth; if (!W || !panels.length) return null;
  const r0 = head.getBoundingClientRect(), k = r0.width / W || 1;
  const colsX = panels.map(p => { const r = p.getBoundingClientRect(); return { x0: (r.left - r0.left) / k, x1: (r.right - r0.left) / k }; });
  const svg = s("svg", { class: "rs-head-svg", width: W, height: HEAD_H, viewBox: `0 0 ${W} ${HEAD_H}`, "aria-hidden": "true" });
  svg.append(defs());
  const sw = 10 * ZT + 9 * ZG, sx = (colsX[0].x0 + colsX.at(-1).x1) / 2 - sw / 2, se = strip(svg, T, sx, Y_STRIP, ZT, ZG);
  const G = { sx, se, sw, sy: Y_STRIP, sm: Y_STRIP + ZT / 2, pc: Y_PIC + ZT / 2 };
  const glyphs = kind === "lineup" ? headLineup(svg, cfg, ids, T, colsX, G, view)
    : kind === "data" ? headData(svg, cfg, ids, T, colsX, G) : headObjective(svg, cfg, ids, T, colsX, G);
  names(svg, cfg, ids, colsX);
  head.dataset.ready = "1";
  head.replaceChildren(svg);
  return glyphs;
}

// ------------------------------------------------------------------------------------------- the active layer
// A glyph record: { parts: [element groups, one per lit unit], at: depth -> index into parts }. Units: the glyph's
// rectangles (a residual block, two VGG convolutions, a transformer block), plus the stream's input end ("in", the
// stem) and output end ("out", pool and logits / the ViT's final output) drawn as short orange stubs when lit.
function glyphParts(svg, N, kind, tokens = 3) {
  const rects = [...N.g.querySelectorAll("rect.v2-net-b")], per = kind === "tf" ? 1 + tokens : 1, parts = [];
  rects.forEach((r, i) => (parts[Math.floor(i / per)] ??= []).push(r));
  const ys = kind === "tf" ? Array.from({ length: tokens }, (_, j) => N.stream(j)) : [N.y];
  const stub = (x1, x2) => ys.map(y => { const l = s("line", { x1, x2, y1: y, y2: y, class: "rs-stub" }); svg.append(l); return l; });
  return { parts, in: stub(N.left - 12, N.left - 2), out: kind === "tf" ? stub(N.right + 2, N.right + 7) : stub(N.right + 2, N.right + 12) };
}
// own site index (rounded) -> the unit to light: ResNet sites [stem, b1..bn, (pool, logits)];
// VGG-16 sites [c1, c2, c4, c6, c7, c9, c10, c12, c13, pool, logits] on 7 rectangles of two layers each (the last
// holds c13 and the linear layer, so pool and logits light it); ViT sites [b1..b12, out]
const VGG_RECT = [0, 0, 1, 2, 3, 4, 4, 5, 6, 6, 6];
function unitOf(kind, nb, si) {
  if (kind === "vgg") return VGG_RECT[Math.max(0, Math.min(VGG_RECT.length - 1, si))];
  if (kind === "tf") return si < nb ? si : "out";
  return si <= 0 ? "in" : si <= nb ? si - 1 : "out";
}
function lightGlyphs(st) {
  for (const G of st.glyphs ?? []) {
    const m = G.map, a = Math.max(0, Math.min(st.data.sites.length - 1, st.depth));
    let own = a;
    if (m) { const i = Math.min(m.length - 2, Math.floor(a)), t = a - i; own = m[i] + (m[i + 1] - m[i]) * t; }
    const u = unitOf(G.kind, G.nb, Math.round(own));
    if (u === G.lit) continue;
    G.lit = u;
    G.P.parts.forEach((els, k) => els.forEach(e => e.classList.toggle("on", k === u)));
    G.P.in.forEach(e => e.classList.toggle("on", u === "in")); G.P.out.forEach(e => e.classList.toggle("on", u === "out"));
  }
}

// each column's name centred in its column, underlined in its chart colour (the reference in the foreground colour);
// P.sub / P.what: one quiet line under it
function names(svg, cfg, ids, colsX) {
  ids.forEach((id, j) => {
    const P = cfg.panels[id] ?? { name: id, col: C.base }, cx = (colsX[j].x0 + colsX[j].x1) / 2;
    const t = tx(cx, Y_NAME, "rs-name", P.name, "middle"); svg.append(t);
    const sub = P.sub ?? P.what; if (sub) svg.append(tx(cx, Y_SUB, "rs-name-sub", sub, "middle"));
    requestAnimationFrame(() => {
      let w = 0; try { w = t.getComputedTextLength(); } catch { w = P.name.length * 10; }
      svg.append(s("line", { x1: cx - w / 2, x2: cx + w / 2, y1: Y_NAME + 7, y2: Y_NAME + 7, class: "rs-uline", style: `stroke: ${P.col}` }));
    });
  });
}
const big = N => { N.g.classList.add("rs-big"); return N; };      // a network glyph drawn a little heavier

// t-lineup: the strip fans into the input end of every network; the networks drawn at one pitch (relative depth shows)
function headLineup(svg, cfg, ids, T, colsX, G, view) {
  svg.append(tx(G.se + 18, G.sm + 6, "rs-strip-lab", "probe images (2,000 CIFAR-10)"));
  const cw = Math.min(...colsX.map(c => c.x1 - c.x0)), gy = Y_PIC + ZT - 2, h = 52;
  const most = Math.max(...ids.map(id => (cfg.panels[id]?.stages ?? R20).reduce((a, [b]) => a + b, 0)));
  // the deepest network may reach past its column into the gap (its neighbours are much shorter)
  const pitch = Math.min(17, (cw + 36) / most), ins = [], glyphs = [];
  ids.forEach((id, j) => {
    const P = cfg.panels[id] ?? { stages: R20 }, nb = P.stages.reduce((a, [b]) => a + b, 0), cx = (colsX[j].x0 + colsX[j].x1) / 2;
    const ly = P.skip === false ? gy - h / 2 + 2 : gy;            // a plain chain is centred on its line: same bottom
    const N = big(resnet(svg, { x: cx - nb * pitch / 2, y: ly, w: nb * pitch, pitch, stages: P.stages, skip: P.skip !== false, h, mini: false }));
    ins.push([N.left - (P.skip === false ? 20 : 26), ly]);
    const map = view?.nets?.find(n => n.id === id)?.map;
    glyphs.push({ kind: P.skip === false ? "vgg" : "res", nb, map, P: glyphParts(svg, N, "res") });
  });
  // the fan, routed at right angles with round corners: down from the strip to a bus, along it, down to each input
  const r = 8, fx = G.sx + G.sw / 2, fy = G.sy + ZT + 6, by = fy + 14, bx0 = Math.min(...ins.map(i => i[0])), bx1 = Math.max(...ins.map(i => i[0]));
  svg.append(s("path", { d: `M${fx},${fy} V${by}`, class: "rs-fan" }), s("path", { d: `M${bx0 + r},${by} H${bx1 - r}`, class: "rs-fan" }));
  ins.forEach(([x, gy], j) => {
    const turn = j === 0 ? `M${x + r},${by} Q${x},${by} ${x},${by + r}` : j === ins.length - 1 ? `M${x - r},${by} Q${x},${by} ${x},${by + r}` : `M${x},${by}`;
    svg.append(s("path", { d: `${turn} V${gy - r} Q${x},${gy} ${x + r},${gy} H${x + 14}`, class: "rs-fan", "marker-end": "url(#rs-ah)" }));
  });
  return glyphs;
}

// the one network t-data / t-objective share, right of the strip: arrow in, glyph, its name above its left end
function shared(svg, G, draw, name) {
  const vx = G.se + 46; svg.append(arrow(G.se + 10, G.sm, vx - 16, G.sm));
  const N = big(draw(vx)); svg.append(tx(vx - 4, N.top - 10, "rs-net-name", name));
  return N;
}

// t-data: one ResNet-20 (drawn once); per column two training images, the same size as the probe tiles
function headData(svg, cfg, ids, T, colsX, G) {
  const N = shared(svg, G, x => resnet(svg, { x, y: G.sm + 21, w: 9 * 20, pitch: 20, stages: R20, h: 40, mini: false }), "ResNet-20");
  ids.forEach((id, j) => {
    const P = cfg.panels[id] ?? {}, cx = (colsX[j].x0 + colsX[j].x1) / 2, x0 = Math.round(cx - ZT - ZG / 2);
    if (P.train) { const r = T?.rows?.[P.train] ?? 0; (P.pick ?? [0, 1]).forEach((c, q) => svg.append(tile(T, r, c, x0 + q * (ZT + ZG), Y_PIC, ZT))); }
    else none(svg, cx, ZT * 2 + ZG);
  });
  return [{ kind: "res", nb: 9, map: null, P: glyphParts(svg, N, "res") }];
}
const none = (svg, cx, w) => svg.append(s("rect", { x: cx - w / 2, y: Y_PIC, width: w, height: ZT, rx: 3, class: "rs-empty" }), tx(cx, Y_PIC + ZT / 2 + 6, "rs-empty-lab", "none", "middle"));

// t-objective: one ViT-B (drawn once, its class token marked); per column the training recipe as a pictogram
function headObjective(svg, cfg, ids, T, colsX, G) {
  const V = shared(svg, G, x => transformer(svg, { x, y: G.sm, w: 180, blocks: 12, tokens: 3, gap: 16, kind: "vit", mini: false }), "ViT-B");
  const cy = V.stream(0);
  svg.append(arrow(V.right + 13, cy, V.right + 33, cy, "rs-arrow rs-arrow-cls"), tx(V.right + 39, cy + 5, "rs-cls-lab", "class token"));
  ids.forEach((id, j) => {
    const P = cfg.panels[id] ?? {}, cx = (colsX[j].x0 + colsX[j].x1) / 2;
    if (P.obj) pictogram(svg, T, P.obj, cx, G.pc); else none(svg, cx, ZT * 2 + ZG);
  });
  return [{ kind: "tf", nb: 12, map: null, P: glyphParts(svg, V, "tf", 3) }];
}

// a training recipe without the network: input -> arrow -> target, centred on (cx, y); tiles the probe-tile size
function pictogram(svg, T, obj, cx, y) {
  const pr = T?.rows?.probe ?? 4, z = ZT, img = Math.max(0, T?.classes?.probe?.indexOf("horse") ?? 6), a = 44;
  if (obj === "labels") {
    const L = cx - (z + a + 84) / 2;
    svg.append(tile(T, pr, img, L, y - z / 2, z), arrow(L + z + 8, y, L + z + a, y), tx(L + z + a + 8, y + 6, "rs-picto-word", "“horse”"));
  } else if (obj === "crops") {
    // two crops of one image; the outputs on the two crops are made to match
    const zz = z, b = 34, wtot = 2 * zz + 2 * b + 2 * 10 + 26, L = cx - wtot / 2, R = L + wtot - zz;
    svg.append(tile(T, pr, img, L, y - zz / 2, zz, { crop: [0, 0, 22] }), tile(T, pr, img, R, y - zz / 2, zz, { crop: [10, 10, 22] }));
    const d1 = L + zz + b + 6, d2 = R - b - 6;
    svg.append(arrow(L + zz + 6, y, d1 - 7, y), arrow(R - 6, y, d2 + 7, y));
    svg.append(s("circle", { cx: d1, cy: y, r: 5, class: "rs-out" }), s("circle", { cx: d2, cy: y, r: 5, class: "rs-out" }), tx((d1 + d2) / 2, y + 6, "rs-picto-word", "=", "middle"));
  } else if (obj === "patches") {
    const L = cx - (2 * z + a + 16) / 2, g = s("g"); g.append(tile(T, pr, img, L, y - z / 2, z));
    const hide = [0, 1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 15];                      // 12 of 16 patches hidden (75 %)
    for (const h of hide) g.append(s("rect", { x: L + (h % 4) * z / 4, y: y - z / 2 + Math.floor(h / 4) * z / 4, width: z / 4, height: z / 4, class: "rs-mask" }));
    svg.append(g, arrow(L + z + 8, y, L + z + a + 8, y), tile(T, pr, img, L + z + a + 16, y - z / 2, z));
  }
}

// ------------------------------------------------------------------------------------------- the chart
const has = (st, m) => st.data.lines.some(l => st.cfg.lines[l.id] && !st.cfg.lines[l.id].dash && Array.isArray(l[m]));
function drawChart(st) {
  const { body, svg, cfg, data, player } = st, W = body.clientWidth; if (!W) return;
  const H = 176, top = 14, bot = 136, La = data.sites.length, metric = st.metric;
  const lines = data.lines.filter(l => cfg.lines[l.id] && Array.isArray(l[metric]));
  const vals = lines.flatMap(l => l[metric]), vmax = Math.max(...vals);
  const ymax = metric === "proj" || vmax <= 1.02 ? 1 : Math.ceil(vmax * 2) / 2;
  const Y = v => bot - (bot - top) * Math.min(v, ymax * 1.04) / ymax;
  const ticks = player?.querySelector(".pf-ticks"), r0 = body.getBoundingClientRect();
  let x0 = GUT + 8, x1 = W - 170;
  if (ticks && ticks.clientWidth) { const r = ticks.getBoundingClientRect(); x0 = r.left - r0.left; x1 = r.right - r0.left; }
  const X = a => x0 + (x1 - x0) * a / (La - 1);
  st.geo = { X, Y, bot };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("width", W); svg.setAttribute("height", H);
  svg.replaceChildren(s("rect", { x: GUT, y: 0.5, width: W - GUT - 0.5, height: H - 1, rx: 8, class: "rs-box" }));
  // row label in the gutter (the measure itself is named by the selector under it)
  svg.append(tx(0, top + 12, "rs-stage", cfg.dist[0]), tx(0, top + 34, "rs-stage", cfg.dist[1]), tx(0, H - 8, "rs-stage-sub", "0 = same"));
  const step = ymax <= 2 ? 0.5 : 1;
  for (let v = 0; v <= ymax + 1e-9; v += step)
    svg.append(s("line", { x1: x0, x2: x1, y1: Y(v), y2: Y(v), class: v ? "rs-grid" : "rs-zero" }), tx(x0 - 10, Y(v) + 6, "rs-tick", String(+v.toFixed(1)), "end"));
  svg.append(tx(x0, bot + 28, "rs-end", "input"), tx(x1, bot + 28, "rs-end", "output", "end"), tx((x0 + x1) / 2, bot + 28, "rs-end", "layer", "middle"));
  for (let a = 0; a < La; a++) svg.append(s("line", { x1: X(a), x2: X(a), y1: bot, y2: bot + 6, class: "rs-grid" }));
  // lines (quiet ones first), labelled at the right end, labels spread so they do not overlap
  const q = l => cfg.lines[l.id].quiet || cfg.lines[l.id].dash ? 1 : 0;
  for (const l of [...lines].sort((p, r) => q(r) - q(p))) {
    const c = cfg.lines[l.id];
    svg.append(s("path", { d: l[metric].map((v, a) => `${a ? "L" : "M"}${X(a).toFixed(1)},${Y(v).toFixed(1)}`).join(""),
      class: "rs-line" + (c.dash ? " rs-dash" : "") + (c.quiet ? " rs-quiet" : ""), style: `stroke: ${c.col}` }));
  }
  // dashed reference lines are labelled at their left end, the others at the right end
  for (const l of lines.filter(l => cfg.lines[l.id].dash)) { const t = tx(x0 + 8, Math.max(...l[metric].slice(0, Math.ceil(La / 3)).map(Y)) + 19, "rs-lab rs-lab-q", cfg.lines[l.id].name); t.style.fill = cfg.lines[l.id].col; svg.append(t); }
  const ends = lines.filter(l => !cfg.lines[l.id].dash).map(l => ({ l, ay: Y(l[metric][La - 1]), y: Y(l[metric][La - 1]) })).sort((p, r) => p.y - r.y);
  for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 20);
  const over = ends.length ? ends.at(-1).y - (H - 14) : 0;
  if (over > 0) { for (const e of ends) e.y -= over; for (let i = ends.length - 2; i >= 0; i--) ends[i].y = Math.min(ends[i].y, ends[i + 1].y - 20); }
  for (const e of ends) {
    const c = cfg.lines[e.l.id];
    if (Math.abs(e.y - e.ay) > 4) svg.append(s("line", { x1: x1 + 2, x2: x1 + 8, y1: e.ay, y2: e.y, class: "rs-leader", style: `stroke: ${c.col}` }));
    const t = tx(x1 + 12, e.y + 6, "rs-lab" + (c.quiet || c.dash ? " rs-lab-q" : ""), c.short ?? c.name); t.style.fill = c.col; svg.append(t);
  }
  svg.append(s("g", { class: "rs-cur" }));
  st.lines = lines; cursor(st);
}
function cursor(st) {
  const g = st.svg.querySelector(".rs-cur"); if (!g || !st.geo) return;
  const La = st.data.sites.length, a = Math.max(0, Math.min(La - 1, st.depth)), i = Math.min(La - 2, Math.floor(a)), t = a - i, x = st.geo.X(a);
  g.replaceChildren(s("line", { x1: x, x2: x, y1: 8, y2: st.geo.bot, class: "rs-cline" }),
    ...st.lines.filter(l => !st.cfg.lines[l.id].dash).map(l => { const v = l[st.metric]; return s("circle", { cx: x, cy: st.geo.Y(v[i] + (v[i + 1] - v[i]) * t), r: 5.5, class: "rs-dot", style: `fill: ${st.cfg.lines[l.id].col}` }); }));
}

// the measure selector: a button naming the current measure (it is the chart's y-axis title) and a short menu
function selector(st) {
  const opts = MEASURES.filter(([m]) => has(st, m)), wrap = document.createElement("div"); wrap.className = "rs-sel";
  const btn = document.createElement("button"), menu = document.createElement("ul");
  btn.type = "button"; btn.className = "rs-sel-btn"; btn.setAttribute("aria-haspopup", "listbox"); btn.setAttribute("aria-expanded", "false");
  menu.className = "rs-sel-menu"; menu.setAttribute("role", "listbox"); menu.hidden = true;
  const label = () => { btn.replaceChildren(document.createTextNode(MEASURES.find(([m]) => m === st.metric)[1])); if (opts.length > 1) btn.append(Object.assign(document.createElement("span"), { className: "rs-caret", textContent: " ▾" })); };
  const open = on => { menu.hidden = !on; btn.setAttribute("aria-expanded", String(on)); };
  for (const [m, lab] of opts) {
    const li = document.createElement("li"); li.setAttribute("role", "option"); li.textContent = lab; li.tabIndex = 0;
    const pick = () => { st.metric = m; menu.querySelectorAll("li").forEach(x => x.setAttribute("aria-selected", String(x === li))); label(); open(false); drawChart(st); btn.focus(); };
    li.setAttribute("aria-selected", String(m === st.metric));
    li.addEventListener("click", e => { e.stopPropagation(); pick(); });
    li.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); e.stopPropagation(); pick(); } else if (e.key === "Escape") { e.stopPropagation(); open(false); btn.focus(); } });
    menu.append(li);
  }
  btn.disabled = opts.length < 2;
  btn.addEventListener("click", e => { e.stopPropagation(); open(menu.hidden); });
  document.addEventListener("click", e => { if (!wrap.contains(e.target)) open(false); });
  label(); wrap.append(btn, menu);
  return wrap;
}

// ------------------------------------------------------------------------------------------- mount
function make(kind) {
  return async (body, figure) => {
    const cfg = CFG[kind], sec = figure.closest("section"), player = sec?.querySelector('.pfig[data-fig="player"]');
    const [all, T, view] = await Promise.all([curves(), thumbs(), fetch(`assets/primer/views/${cfg.view}.json`).then(r => r.json())]);
    const only = player?.dataset.nets ? player.dataset.nets.split(",").map(x => x.trim()) : null;
    const ids = view.nets.map(n => n.id).filter(id => !only || only.includes(id));
    const data = all[kind];
    // chart
    const box = document.createElement("div"); box.className = "rs-chart";
    const svg = s("svg", { class: "rs-svg", role: "img", "aria-label": `Line chart: distance of each network's embedding from the reference at each of ${data.sites.length} layers.` });
    const st = { body: box, svg, cfg, data, player, depth: data.sites.length - 1, metric: "proj", geo: null, lines: [] };
    box.append(svg, selector(st)); body.replaceChildren(box);
    sec?.querySelectorAll("[data-needs]").forEach(e => { e.hidden = !has(st, e.dataset.needs); });   // how-text on optional measures
    new ResizeObserver(() => drawChart(st)).observe(box);
    if (!player) { drawChart(st); return; }
    player.classList.add("rs-player");
    player.addEventListener("pf-depth", e => { st.depth = e.detail.depth; cursor(st); lightGlyphs(st); });
    // the head: inserted into the player once its panels exist; redrawn when they move
    let head = null;
    const place = () => {
      const pp = player.querySelector(".pf-player"), grid = pp?.querySelector(".pf-panels");
      if (!grid || !grid.children.length) return;
      if (!head || !head.isConnected) { head = document.createElement("div"); head.className = "rs-head"; pp.insertBefore(head, grid); }
      const gl = drawHead(head, kind, cfg, ids, T, figure.dataset.layout ?? "", view); if (gl) st.glyphs = gl;
      const rng = player.querySelector(".pf-range"); if (rng && rng.value !== "") st.depth = +rng.value;
      drawChart(st); lightGlyphs(st);
    };
    new MutationObserver(() => { if (!head?.isConnected) place(); }).observe(player.querySelector(".pfig-body") ?? player, { childList: true, subtree: false });
    new ResizeObserver(place).observe(player);
    place();
  };
}

export const V2RESULTS = { "res-lineup": make("lineup"), "res-data": make("data"), "res-objective": make("objective") };
