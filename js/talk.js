// Talk tab: a deck inside the page. Keys and counter, presenting mode, speaker notes, the backup index, and the
// four drawn figures (thread, cells, bridge, pipeline). The primer's figures (figure.pfig) are mounted by primer.js.
// Keys: right/left or PageDown/PageUp step slides; P presents (full screen, no page chrome, no notes; then space and
// up/down step too); N shows or hides the notes; B goes to the backup index and back; Home / End.

import { CHARTS } from "./talk_charts.js";
import { TOY } from "./talk_fig_toy.js";
import { IDEA } from "./talk_fig_idea.js";
import { METHOD, drawOverview } from "./talk_fig_method.js";
import { CONCEPT } from "./talk_fig_concept.js";
import { CLOSE } from "./talk_fig_close.js";
import { PROB } from "./talk_fig_prob.js";
import { PLAT } from "./talk_fig_plat.js";
import { LINEUP } from "./talk_fig_lineup.js";
import { MODES } from "./talk_fig_modes.js";
import { AGENDA } from "./talk_fig_agenda.js";
import { MOTIV } from "./talk_fig_motiv.js";
import { LOCAL } from "./talk_fig_local.js";
import { SUPRA } from "./talk_fig_supra.js";
import { AIM } from "./talk_fig_aim.js";
import { V2CELLS } from "./talk_v2_cells.js";
import { V2IDEAS } from "./talk_v2_ideas.js";
import { V2FRAME, orientStrip, progressLine, SECTIONS, secIndex } from "./talk_v2_frame.js";
import { logo, LOGO_VARIANTS } from "./talk_logo.js";
import { V2STEPS } from "./talk_v2_steps.js";
import { V2RESULTS } from "./talk_v2_results.js";
import { V2CLOSE } from "./talk_v2_close.js";
import { V2COARSE } from "./talk_v2_coarse.js";
import { V2LM } from "./talk_v2_lm.js";
import { V2SETS } from "./talk_v2_sets.js";
import { V2CLUSTER } from "./talk_v2_cluster.js";

const NS = "http://www.w3.org/2000/svg";
const s = (tag, attrs = {}, ...kids) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...kids); return e;
};
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const rng = seed => () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const text = (x, y, cls, str, anchor) => s("text", { x, y, class: cls, ...(anchor ? { "text-anchor": anchor } : {}) }, str);

// ------------------------------------------------------------------ figure: the thread (two strands, one question)
// Three columns read top to bottom in time: two strands from the dated record, and what they became once they met.
// Easy to edit: each item is [date, title, optional sub-line]; the spine is the line under all three.
const THREAD = {
  lanes: [
    { k: "a", title: "How to coarse-grain a computation", items: [
      ["Mar", "Spectral theory of computation", "MATS report"],
      ["4 Jun", "Tangent kernel + PCCA+", "a first coarse-graining of a network"],
      ["3 Jul", "Same function, different circuit", "two adders, as a toy"],
    ] },
    { k: "b", title: "Why networks make discrete pieces", items: [
      ["28 Jun", "Power laws, discrete codes"],
      ["27 Jul", "Critical periods; an agenda"],
      ["20 Aug", "Cells, flat regions"],
      ["24 Sep", "Activation plateaus", "with Brianna Grado-White and Adrià Garriga-Alonso"],
    ] },
    { k: "m", title: "Since November: which pieces belong together?", items: [
      ["5 Nov", "Coherent structures, diffusion maps", "grouping at a chosen scale; comparing implementations"],
      ["7 Nov", "Coherent modes"],
      ["18 Nov", "Spectral clustering as approximate optimal coarse-graining"],
      ["21 Nov", "Depth embedding", "this talk"],
      ["1 Dec", "Language models", "a first comparison"],
      ["2 Dec", "Neurons as optimisers"],
    ] },
  ],
  spine: "The common thread: all of these are problems in spectral clustering.",
};
function thread(body) {
  const grid = el("div", "tt-thread");
  THREAD.lanes.forEach((ln, i) => {
    const col = el("div", `tt-lane tf-${ln.k}`);
    col.append(el("h3", null, ln.title));
    const ol = el("ol");
    for (const [when, title, sub] of ln.items) {
      const li = el("li"); li.append(el("span", "tt-when", when), el("b", null, title));
      if (sub) li.append(el("span", "tt-sub", sub));
      ol.append(li);
    }
    col.append(ol); grid.append(col);
    if (i === 1) grid.append(el("div", "tt-join", "&rarr;"));
  });
  body.replaceChildren(grid, el("p", "tt-spine", THREAD.spine));
}

// ------------------------------------------------------------------ figure: cells that merge as the scale coarsens
// Schematic: a plane cut into 240 cells (nearest of 240 points), merged step by step (Ward linkage).
function cells(body) {
  const W = 1040, H = 400, R = rng(11), seeds = [];
  for (let g = 0; g < 4; g++) {
    const gx = W * (0.16 + 0.227 * g + 0.04 * (R() - .5)), gy = H * (0.5 + 0.22 * (g % 2 ? 1 : -1) * (0.6 + 0.4 * R()));
    for (let u = 0; u < 4; u++) {
      const a = R() * 6.283, r = 60 + 50 * R(), ux = gx + r * Math.cos(a) * 1.25, uy = gy + r * Math.sin(a) * 0.9;
      for (let i = 0; i < 15; i++) { const b = R() * 6.283, q = 46 * Math.sqrt(R()); seeds.push({ x: ux + q * Math.cos(b) * 1.3, y: uy + q * Math.sin(b), g, u, v: R() }); }
    }
  }
  const N = seeds.length, owner = new Uint16Array(W * H);
  for (let y = 0, p = 0; y < H; y++) for (let x = 0; x < W; x++, p++) {
    let best = 0, bd = Infinity;
    for (let i = 0; i < N; i++) { const dx = seeds[i].x - x, dy = seeds[i].y - y, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = i; } }
    owner[p] = best;
  }
  // Ward linkage on the points: merges[j] = [kept, absorbed]
  const cl = seeds.map((q, i) => ({ id: i, x: q.x, y: q.y, n: 1 })), merges = [];
  while (cl.length > 1) {
    let bi = 0, bj = 1, bc = Infinity;
    for (let i = 0; i < cl.length; i++) for (let j = i + 1; j < cl.length; j++) {
      const a = cl[i], b = cl[j], c = a.n * b.n / (a.n + b.n) * ((a.x - b.x) ** 2 + (a.y - b.y) ** 2);
      if (c < bc) { bc = c; bi = i; bj = j; }
    }
    const a = cl[bi], b = cl[bj], n = a.n + b.n;
    merges.push([a.id, b.id]); a.x = (a.x * a.n + b.x * b.n) / n; a.y = (a.y * a.n + b.y * b.n) / n; a.n = n; cl.splice(bj, 1);
  }
  const wrap = el("div", "tc-wrap"), cv = el("canvas"), ctl = el("div", "tc-ctl");
  cv.width = W; cv.height = H; cv.setAttribute("role", "img"); cv.setAttribute("aria-label", "A plane cut into cells; the slider merges neighbouring cells into larger groups");
  const range = el("input"); range.type = "range"; range.min = 0; range.max = 100; range.value = 0; range.setAttribute("aria-label", "Scale, from fine to coarse");
  const out = el("output");
  ctl.append(el("span", null, "fine"), range, el("span", null, "coarse"), out, el("span", "tc-tag", "schematic"));
  wrap.append(cv, ctl); body.replaceChildren(wrap);
  const ctx = cv.getContext("2d"), img = ctx.createImageData(W, H), hue = [214, 24, 158, 284];
  const hsl = (h, sat, l) => { const f = n => { const k = (n + h / 30) % 12, a = sat * Math.min(l, 1 - l); return 255 * (l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1))); }; return [f(0), f(8), f(4)]; };
  const hex = v => { const m = /^#?([0-9a-f]{6})$/i.exec(v.trim()); const n = m ? parseInt(m[1], 16) : 0x111111; return [n >> 16 & 255, n >> 8 & 255, n & 255]; };
  const draw = () => {
    const k = Math.max(2, Math.round(N * Math.pow(2 / N, range.value / 100)));
    const par = Int32Array.from({ length: N }, (_, i) => i), root = i => { while (par[i] !== i) i = par[i] = par[par[i]]; return i; };
    for (let j = 0; j < N - k; j++) par[root(merges[j][1])] = root(merges[j][0]);
    const dark = document.documentElement.dataset.theme !== "light", bg = hex(getComputedStyle(document.documentElement).getPropertyValue("--bg"));
    const sum = new Float64Array(N * 4), grp = new Int32Array(N);
    seeds.forEach((q, i) => { const r = grp[i] = root(i), c = hsl(hue[q.g] + 14 * (q.u - 1.5), dark ? .5 : .62, (dark ? .4 : .6) + .16 * (q.v - .5)); sum[r * 4] += c[0]; sum[r * 4 + 1] += c[1]; sum[r * 4 + 2] += c[2]; sum[r * 4 + 3]++; });
    const d = img.data;
    for (let y = 0, p = 0; y < H; y++) for (let x = 0; x < W; x++, p++) {
      const o = owner[p], g = grp[o], oR = x + 2 < W ? owner[p + 2] : o, oD = y + 2 < H ? owner[p + 2 * W] : o, q = p * 4, n = sum[g * 4 + 3];
      let r = sum[g * 4] / n, gg = sum[g * 4 + 1] / n, b = sum[g * 4 + 2] / n;
      if (grp[oR] !== g || grp[oD] !== g) { r = bg[0]; gg = bg[1]; b = bg[2]; }
      else if ((x + 1 < W && owner[p + 1] !== o) || (y + 1 < H && owner[p + W] !== o)) { r += (bg[0] - r) * .3; gg += (bg[1] - gg) * .3; b += (bg[2] - b) * .3; }
      d[q] = r; d[q + 1] = gg; d[q + 2] = b; d[q + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    out.textContent = k === N ? `${N} cells` : `${k} groups of cells`;
  };
  range.addEventListener("input", draw); addEventListener("themechange", () => requestAnimationFrame(draw)); draw();
}

// ------------------------------------------------------------------ figure: from a plateau to the neighbour graph
function bridge(body) {
  const svg = s("svg", { viewBox: "0 0 1200 446", role: "img", "aria-label": "Left: output change against perturbation size around one activation, flat then rising. Right: probe inputs joined to their nearest neighbours, in three groups. Between them, the assumed link." });
  svg.append(s("defs", {}, s("marker", { id: "tb-ah", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 9, markerHeight: 9, orient: "auto-start-reverse" }, s("path", { d: "M0,0 L10,5 L0,10 z", fill: "currentColor" }))));
  // left: the plateau
  svg.append(s("rect", { x: 10, y: 10, width: 480, height: 340, rx: 10, class: "tb-panel" }),
    text(34, 46, "tf-h tf-b", "A plateau"), text(34, 68, "tf-s", "one real activation, moved a little"),
    s("line", { x1: 80, x2: 460, y1: 276, y2: 276, class: "tf-axis" }), s("line", { x1: 80, x2: 80, y1: 96, y2: 276, class: "tf-axis" }),
    s("path", { d: "M80,274 H250 C320,274 330,130 400,118 L456,112", class: "tb-curve" }),
    s("circle", { cx: 80, cy: 274, r: 7, class: "tf-dot tf-b" }),
    text(270, 304, "tf-s", "how far it is moved", "middle"),
    s("text", { x: 56, y: 186, class: "tf-s", "text-anchor": "middle", transform: "rotate(-90 56 186)" }, "change in output"),
    text(165, 258, "tf-t", "output unchanged", "middle"), text(410, 100, "tf-t", "then it moves", "middle"));
  // right: the graph
  svg.append(s("rect", { x: 710, y: 10, width: 480, height: 340, rx: 10, class: "tb-panel" }),
    text(734, 46, "tf-h tf-a", "The neighbour graph"), text(734, 68, "tf-s", "many inputs: k-nearest-neighbour graph at this layer"));
  const R = rng(5), groups = [[810, 180, 0], [950, 232, 2], [1092, 150, 4]], pts = [];
  groups.forEach(([cx, cy, c], g) => {
    svg.append(s("ellipse", { cx, cy, rx: 70, ry: 62, class: "tb-cell", fill: `var(--c-set-${c})`, stroke: `var(--c-set-${c})` }));
    for (let i = 0; i < 13; i++) { const a = R() * 6.283, r = 52 * Math.sqrt(R()); pts.push({ x: cx + r * Math.cos(a) * 1.05, y: cy + r * Math.sin(a) * .9, g, c }); }
  });
  // two marked pairs at the same distance: one inside a group, one across two groups
  const P = [{ x: 782, y: 196, g: 0, c: 0 }, { x: 836, y: 172, g: 0, c: 0 }, { x: 868, y: 212, g: 0, c: 0 }, { x: 922, y: 236, g: 1, c: 2 }];
  pts.push(...P);
  const edges = new Set();
  pts.forEach((p, i) => { pts.map((q, j) => [Math.hypot(p.x - q.x, p.y - q.y), j]).filter(([, j]) => j !== i).sort((a, b) => a[0] - b[0]).slice(0, 3).forEach(([, j]) => edges.add(i < j ? `${i}-${j}` : `${j}-${i}`)); });
  for (const e of edges) { const [i, j] = e.split("-").map(Number); svg.append(s("line", { x1: pts[i].x, y1: pts[i].y, x2: pts[j].x, y2: pts[j].y, class: "tb-edge" })); }
  svg.append(s("line", { x1: P[0].x, y1: P[0].y, x2: P[1].x, y2: P[1].y, stroke: "var(--fg)", "stroke-width": 3.5 }), s("line", { x1: P[2].x, y1: P[2].y, x2: P[3].x, y2: P[3].y, stroke: "var(--fg)", "stroke-width": 3.5, "stroke-dasharray": "6 4" }));
  for (const p of pts) svg.append(s("circle", { cx: p.x, cy: p.y, r: 5, fill: `var(--c-set-${p.c})`, stroke: "var(--bg)", "stroke-width": 1.2 }));
  svg.append(s("line", { x1: 734, x2: 762, y1: 327, y2: 327, stroke: "var(--fg)", "stroke-width": 3.5 }), text(770, 332, "tf-s", "a pair in one group"),
    s("line", { x1: 926, x2: 954, y1: 327, y2: 327, stroke: "var(--fg)", "stroke-width": 3.5, "stroke-dasharray": "6 4" }), text(962, 332, "tf-s", "same distance, across two groups"));
  // the assumed link
  svg.append(s("path", { d: "M506,165 H694", class: "tb-arrow", "marker-end": "url(#tb-ah)", "marker-start": "url(#tb-ah)", style: "color: var(--fg)" }),
    text(600, 142, "tf-h", "the link", "middle"), text(600, 196, "tf-t", "inputs in one cell are", "middle"), text(600, 218, "tf-t", "neighbours, and are", "middle"), text(600, 240, "tf-t", "treated alike downstream", "middle"));
  svg.querySelector("text.tf-h:not(.tf-a):not(.tf-b)").setAttribute("fill", "var(--accent)");
  // the test
  svg.append(s("rect", { x: 10, y: 370, width: 1180, height: 66, rx: 10, class: "tb-test" }),
    s("text", { x: 34, y: 410, class: "tf-t" }, s("tspan", { "font-weight": 700 }, "Test: "), "at one layer, among pairs of inputs the same distance apart, a pair in one group should get more similar outputs than a pair in two."));
  body.replaceChildren(svg);
}

// ------------------------------------------------------------------ figure: the steps and what kind of step each is
function pipeline(body) {
  const steps = [
    ["choice", "A stated choice", "Neighbours at each layer", "Each image keeps its k nearest, by cosine distance.", "manifold learning"],
    ["choice", "A stated choice", "Equal weight per image", "Rescale the graph so no image dominates.", "matrix scaling (Sinkhorn)"],
    ["choice", "A stated choice", "Couple the layers", "Join each image to itself one layer on, with weight t.", "coherent sets in fluid flow"],
    ["eig", "An eigenproblem", "Smoothest functions", "The lowest eigenvectors of that one operator are the coordinates.", "spectral graph theory"],
    ["bound", "Motivated by a bound", "Cut at a chosen scale", "k eigenvectors can reveal k weakly connected groups.", "Cheeger inequalities"],
    ["fit", "A fit, afterwards", "Compare two networks", "Match layers, then one orthogonal matrix per network.", "dynamic time warping, Procrustes"],
  ];
  const flow = el("div", "tp-flow");
  for (const [k, kind, name, what, from] of steps) { const d = el("div", `tp-step tp-${k}`); d.append(el("span", "tp-kind", kind), el("b", null, name), el("i", null, from)); d.title = what; flow.append(d); }
  const key = el("div", "tp-key", `<span class="tp-choice">what "similar" means</span><span class="tp-eig">eigenproblem</span><span class="tp-bound">cut motivated by a bound</span><span class="tp-fit">comparison, fitted afterwards</span>`);
  body.replaceChildren(flow, key);
}

// ================================================================== concept figures for the main deck
// One visual vocabulary: the same three (or four) thumbnails everywhere (a dog or a cat on a white or black tile);
// neighbour edges in one colour (--nb); ties between copies of an image in thin grey; labels set directly.
const FUR = "#b77a3e", FUR2 = "#80501f", EYE = "#1a1a1a";
// a silhouette in a 100×100 box; halo = the same outline drawn fat in the highlight colour, underneath
function animal(kind, halo) {
  const g = s("g", halo ? { class: "tt-halo" } : {}), F = halo ? {} : { fill: FUR };
  const tail = d => g.append(s("path", { d, fill: "none", stroke: halo ? "var(--nb)" : FUR, "stroke-width": halo ? 17 : 7, "stroke-linecap": "round" }));
  const add = (tag, a) => g.append(s(tag, { ...a, ...F }));
  if (kind === "dog") {                                         // standing, side view, facing right
    tail("M21,52 Q7,40 13,23");
    add("ellipse", { cx: 46, cy: 56, rx: 27, ry: 13 });
    add("path", { d: "M58,46 L71,27 L86,33 L74,62 Z" });
    add("circle", { cx: 79, cy: 32, r: 11 });
    add("rect", { x: 80, y: 30, width: 15, height: 11, rx: 5 });
    for (const x of [23, 33, 58, 67]) add("rect", { x, y: 58, width: 8.5, height: 30, rx: 3.5 });
    if (!halo) g.append(s("ellipse", { cx: 73, cy: 39, rx: 5.5, ry: 11, transform: "rotate(16 73 39)", fill: FUR2 }),
      s("circle", { cx: 83, cy: 29, r: 2.1, fill: EYE }), s("circle", { cx: 95, cy: 33, r: 2.8, fill: EYE }));
  } else {                                                      // sitting, facing out
    tail("M64,87 Q90,86 85,62");
    add("ellipse", { cx: 50, cy: 67, rx: 21, ry: 23 });
    add("circle", { cx: 50, cy: 37, r: 16 });
    add("path", { d: "M36,32 L37,11 L50,24 Z" }); add("path", { d: "M64,32 L63,11 L50,24 Z" });
    if (!halo) g.append(s("ellipse", { cx: 44, cy: 36, rx: 2.4, ry: 3.4, fill: EYE }), s("ellipse", { cx: 56, cy: 36, rx: 2.4, ry: 3.4, fill: EYE }),
      s("path", { d: "M47.5,42 L52.5,42 L50,45 Z", fill: EYE }));
  }
  if (halo) g.querySelectorAll(":scope > :not(path[fill=none])").forEach(e => { e.setAttribute("fill", "var(--nb)"); e.setAttribute("stroke", "var(--nb)"); e.setAttribute("stroke-width", 10); e.setAttribute("stroke-linejoin", "round"); });
  return g;
}
// one thumbnail: kind "dog" | "cat", bg "white" | "black", hl "bg" (ring the tile) | "animal" (ring the animal)
function thumb(x, y, size, kind, bg, hl) {
  const g = s("g", { transform: `translate(${x} ${y}) scale(${size / 100})` });
  g.append(s("rect", { width: 100, height: 100, rx: 10, fill: bg === "white" ? "#ffffff" : "#141414", class: hl === "bg" ? "tt-tile tt-hl" : "tt-tile", "vector-effect": "non-scaling-stroke" }));
  const a = s("g", { transform: "translate(7 6) scale(.86)" });
  if (hl === "animal") a.append(animal(kind, true));
  a.append(animal(kind, false)); g.append(a);
  return g;
}
const IMG = { wd: ["dog", "white"], bd: ["dog", "black"], wc: ["cat", "white"], bc: ["cat", "black"] };
const th = (key, x, y, size, hl) => thumb(x, y, size, ...IMG[key], hl);
// one quiet word in a corner, so a drawn example is not mistaken for a measurement
const tag = (svg, x, y, str = "schematic") => svg.append(text(x - 4, y, "td-note", str, "end"));

// ------------------------------------------------------------------ a network, drawn the same way everywhere
// Layers are rounded columns of units; wires join neighbouring layers. xs: each layer's centre; y: the centre line;
// n units per layer, du apart; ink: the units' colour; hl: indices of layers to mark (a layer we read from).
function net(svg, { xs, y, n = 4, du = 18, r = 6.5, ink = "var(--fg)", hl = [] }) {
  const g = s("g", { class: "tn-net" }), ys = Array.from({ length: n }, (_, i) => y + (i - (n - 1) / 2) * du), pad = r + 7;
  for (let c = 0; c + 1 < xs.length; c++) for (const a of ys) for (const b of ys) g.append(s("line", { x1: xs[c], y1: a, x2: xs[c + 1], y2: b, class: "tn-wire" }));
  xs.forEach((x, c) => {
    g.append(s("rect", { x: x - pad, y: ys[0] - pad, width: 2 * pad, height: ys[n - 1] - ys[0] + 2 * pad, rx: pad, class: hl.includes(c) ? "tn-layer tn-hl" : "tn-layer" }));
    ys.forEach(yy => g.append(s("circle", { cx: x, cy: yy, r, class: "tn-unit", style: `stroke: ${ink}` })));
  });
  svg.append(g);
  return { top: ys[0] - pad, bottom: ys[n - 1] + pad, pad };
}
// the forward pass: an arrow along the network; label at the arrow's end ("end"), or centred "above" / "below" it
function fwd(svg, x1, x2, y, id, label = "forward pass", where = "end") {
  svg.append(s("path", { d: `M${x1},${y} H${x2}`, class: "tn-fwd", "marker-end": `url(#${id})` }));
  if (!label) return;
  if (where === "end") svg.append(text(x2 + 12, y + 6, "tn-fwdt", label));
  else svg.append(text((x1 + x2) / 2, where === "below" ? y + 26 : y - 10, "tn-fwdt", label, "middle"));
}
const marker = (svg, id) => svg.append(s("defs", {}, s("marker", { id, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, s("path", { d: "M0,0 L10,5 L0,10 z", fill: "context-stroke" }))));
const lines = (x, y, cls, strs, anchor, dy = 28) => strs.map((t, i) => text(x, y + i * dy, cls, t, anchor));

// ------------------------------------------------------------------ slide 2: the two problems
function problems(body) {
  const W = 1200, H = 476, R = rng(7);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Left: many inputs funnel into a few groups. Right: two networks of different width and depth, with an equals sign and a question mark between them." });
  svg.append(s("line", { x1: 600, x2: 600, y1: 8, y2: 382, class: "td-rule" }));
  // left: many inputs, a few groups
  svg.append(text(10, 30, "td-h", "1 · Coarse-graining"), text(10, 70, "td-q", "Which distinctions does the computation use?"));
  const gy = [170, 250, 330], gc = [0, 2, 1], dots = [];
  for (let i = 0; i < 27; i++) dots.push({ x: 40 + 170 * R(), y: 120 + 260 * (i + R()) / 27 });
  dots.forEach(d => { const g = Math.min(2, Math.floor((d.y - 120) / 87)); d.g = g; svg.append(s("path", { d: `M${d.x},${d.y} C${(d.x + 430) / 2},${d.y} ${(d.x + 430) / 2 + 40},${gy[g]} 432,${gy[g]}`, class: "td-funnel", stroke: `var(--c-set-${gc[g]})` })); });
  dots.forEach(d => svg.append(s("circle", { cx: d.x, cy: d.y, r: 6.5, class: "td-input" })));
  gy.forEach((y, g) => svg.append(s("circle", { cx: 460, cy: y, r: 30, fill: `var(--c-set-${gc[g]})` })));
  svg.append(text(125, 418, "td-s", "many inputs", "middle"), text(460, 418, "td-s", "a few groups", "middle"));
  // right: two networks, the same underneath?
  svg.append(text(650, 30, "td-h", "2 · Quotienting"), text(650, 70, "td-q", "What is the same underneath?"));
  const net = (xs, n, y0, y1, hue) => {
    const ys = Array.from({ length: n }, (_, i) => y0 + (y1 - y0) * i / (n - 1));
    for (let c = 0; c + 1 < xs.length; c++) for (const a of ys) for (const b of ys) svg.append(s("line", { x1: xs[c], y1: a, x2: xs[c + 1], y2: b, class: "td-wire" }));
    xs.forEach((x, c) => ys.forEach((y, i) => svg.append(s("circle", { cx: x, cy: y, r: 10, class: "td-unit", style: `stroke: var(--c-set-${hue[(i + c * 2) % hue.length]})` }))));
  };
  net([680, 740, 800, 860], 4, 175, 325, [0, 1, 2, 3]);
  net([1000, 1075, 1150], 6, 150, 350, [3, 0, 2, 1, 6, 4]);
  svg.append(text(925, 272, "td-eq", "=?", "middle"));
  svg.append(text(770, 380, "td-t", "network A", "middle"), text(1075, 392, "td-t", "network B", "middle"),
    text(1075, 418, "td-s", "other seed, basis, width, depth", "middle"));
  // the line under both
  svg.append(s("line", { x1: 0, x2: W, y1: 440, y2: 440, class: "td-rule" }));
  svg.append(s("text", { x: W / 2, y: 474, class: "td-big", "text-anchor": "middle" }, "One object addresses both: ", s("tspan", { class: "td-nbt" }, "which inputs the network processes alike.")));
  body.replaceChildren(svg);
}

// ------------------------------------------------------------------ slide 4: early and late snapshots (the key slide)
// One network on top, read at an early and a late layer; below, what each reading says about three pictures.
function idea(body) {
  const W = 1200, T = 124, H = T + 372, xs = [380, 470, 560, 650, 740, 830], ny = 72;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "A network read at an early and a late layer. Early, the dog on a white background is nearest the cat on a white background. Late, it is nearest the dog on a black background." });
  marker(svg, "ti-ah");
  svg.append(th("wd", 250, ny - 32, 64), s("line", { x1: 322, x2: xs[0] - 14, y1: ny, y2: ny, class: "tn-in" }));
  const N = net(svg, { xs, y: ny, hl: [1, 4] });
  fwd(svg, 250, xs[5] + 24, 14, "ti-ah");
  // taps: from the early and late layer down to their panels
  const tap = (x, tx) => svg.append(s("path", { d: `M${x},${N.bottom + 2} C${x},${N.bottom + 34} ${tx},${N.bottom + 10} ${tx},${T + 40}`, class: "tn-tap", "marker-end": "url(#ti-ah)" }));
  tap(xs[1], 300); tap(xs[4], 880);
  const g = s("g", { transform: `translate(0 ${T})` });
  const panel = (x0, name, near, far, hl, shared) => {
    g.append(s("rect", { x: x0, y: 46, width: 540, height: 322, rx: 14, class: "td-panel" }), text(x0 + 22, 30, "td-h", name));
    const A = [x0 + 40, 96], B = [x0 + 178, 206], C = [x0 + 392, 110], sz = 112, c = p => [p[0] + sz / 2, p[1] + sz / 2];
    g.append(s("line", { x1: c(A)[0], y1: c(A)[1], x2: c(B)[0], y2: c(B)[1], class: "td-nbedge", "stroke-width": 8 }));
    g.append(th("wd", ...A, sz, hl), th(near, ...B, sz, hl), th(far, ...C, sz));
    g.append(...lines(x0 + 164, 252, "td-t td-nbt", ["nearest", "neighbour"], "end"));
    g.append(s("text", { x: x0 + 516, y: 350, class: "td-t", "text-anchor": "end" }, "shared: ", s("tspan", { class: "td-nbt td-bold" }, shared)));
  };
  panel(0, "Early layer", "wc", "bd", "bg", "background");
  panel(660, "Late layer", "bd", "wc", "animal", "the animal");
  svg.append(g);
  tag(svg, W, 22);
  body.replaceChildren(svg);
}

// ------------------------------------------------------------------ slide 5: two networks, A and B, early and late
function twoNets(body) {
  const W = 1200, H = 412, sz = 80, gap = 10, cx = [262, 590];
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Two different networks, A and B, each shown the same three pictures. Early, A pairs the white-background dog with the cat and B pairs the two dogs. Late, both pair the two dogs." });
  marker(svg, "t2-ah");
  const order = ["bd", "wd", "wc"], rowY = [70, 252], colMid = c => cx[c] + 1.5 * sz + gap;
  svg.append(text(colMid(0), 30, "td-h", "Early layer", "middle"), text(colMid(1), 30, "td-h", "Late layer", "middle"));
  const cell = (x, y, pair) => {
    const px = x + pair * (sz + gap) - 9;
    svg.append(s("rect", { x: px, y: y - 9, width: 2 * sz + gap + 18, height: sz + 18, rx: 16, class: "td-pair" }));
    order.forEach((k, i) => svg.append(th(k, x + i * (sz + gap), y, sz)));
  };
  const nets = [
    { name: "Network A", pairs: [1, 0], xs: [34, 92, 150, 208], n: 4, ink: "var(--fg)" },
    { name: "Network B", pairs: [0, 0], xs: [28, 64, 100, 136, 172, 208], n: 3, ink: "var(--mute)" },
  ];
  nets.forEach(({ name, pairs, xs, n, ink }, r) => {
    const y = rowY[r];
    svg.append(text(10, y + 2, "td-t td-bold", name));
    net(svg, { xs, y: y + 50, n, du: 16, r: 6, ink });
    fwd(svg, 16, 222, y + 106, "t2-ah", r === 0 ? "forward pass" : null, "below");
    pairs.forEach((p, c) => cell(cx[c], y, p));
  });
  const midY = (rowY[0] + sz + rowY[1]) / 2 + 12;
  svg.append(text(colMid(0) - 14, midY + 6, "td-eq td-no", "≠", "end"), text(colMid(0) + 4, midY, "td-t td-no", "differ"));
  svg.append(text(colMid(1) - 14, midY + 6, "td-eq td-yes", "=", "end"), text(colMid(1) + 4, midY, "td-t td-yes", "agree"));
  svg.append(text(cx[0], 402, "td-s", "Outlined: the close pair."));
  // what is compared, and what drops out
  const x = 905;
  svg.append(s("line", { x1: x - 28, x2: x - 28, y1: 50, y2: 380, class: "td-rule" }));
  svg.append(text(x, 86, "td-h td-yes", "Compared"), ...lines(x, 120, "td-t", ["which images are", "neighbours"]));
  svg.append(text(x, 206, "td-h td-mute", "Never compared"), text(x, 240, "td-t", "neurons or weights"));
  svg.append(...lines(x, 284, "td-s", ["so rotations, permutations", "and width drop out;", "depth is matched (step 4)"], null, 26));
  tag(svg, W, 24);
  body.replaceChildren(svg);
}

// ------------------------------------------------------------------ slides 7 and 8: the layered graph
// The network on top; under each of its layers, that layer's column of the graph. Rows are four images (fixed).
// Coloured edges: neighbours at that layer (from the activations). Grey ties: the same image at the next layer
// (supplied, weight t). mode "fn" colours the nodes by one smooth function and relabels the edges by what they cost.
function layered(body, mode) {
  const W = 1200, H = 492, rows = ["wd", "bd", "wc", "bc"], ry = [168, 250, 332, 414], cxs = [330, 510, 690], r = 16, wy = 70, id = `tg-ah-${mode}`;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": mode === "fn"
    ? "A network of three layers above the graph; each node coloured by one function: dogs positive, cats negative, the difference growing with depth."
    : "A network of three layers above a graph: four images in rows, one column per layer. Coloured edges join neighbours within a layer; thin grey ties join each image to itself at the next layer." });
  marker(svg, id);
  // each graph column is one layer of the network above it
  cxs.forEach(x => svg.append(s("rect", { x: x - 40, y: wy - 46, width: 80, height: ry[3] + 72 - (wy - 46), rx: 24, class: "tn-band" })));
  svg.append(th("wd", 154, wy - 28, 56), s("line", { x1: 214, x2: cxs[0] - 14, y1: wy, y2: wy, class: "tn-in" }));
  net(svg, { xs: cxs, y: wy, n: 4, du: 16, r: 6 });
  fwd(svg, 154, cxs[2] + 34, 12, id);
  cxs.forEach((x, c) => svg.append(text(x, ry[3] + 64, "td-s", `layer ${c + 1}`, "middle")));
  const NB = [[[0, 2, -1], [1, 3, 1]], [[0, 1], [2, 3], [0, 2, -1]], [[0, 1], [2, 3]]];
  const amp = [0.28, 0.62, 1], f = (i, c) => (i < 2 ? 1 : -1) * amp[c];
  const fill = v => `color-mix(in oklab, var(${v > 0 ? "--c-pos" : "--c-neg"}) ${Math.round(Math.abs(v) * 100)}%, var(--c-mid))`;
  rows.forEach((k, i) => { svg.append(th(k, 150, ry[i] - 32, 64), s("line", { x1: 226, x2: cxs[0] - r - 6, y1: ry[i], y2: ry[i], class: "td-guide" })); });
  for (let c = 0; c + 1 < cxs.length; c++) ry.forEach(y => svg.append(s("line", { x1: cxs[c] + r, x2: cxs[c + 1] - r, y1: y, y2: y, class: "td-tie" })));
  NB.forEach((es, c) => es.forEach(([i, j, side]) => {
    const x = cxs[c], y1 = ry[i], y2 = ry[j];
    svg.append(s("path", { d: side ? `M${x},${y1} Q${x + side * 62},${(y1 + y2) / 2} ${x},${y2}` : `M${x},${y1} V${y2}`, class: "td-nbedge" }));
  }));
  rows.forEach((k, i) => cxs.forEach((x, c) => svg.append(s("circle", { cx: x, cy: ry[i], r, class: mode === "fn" ? "td-node td-fn" : "td-node", ...(mode === "fn" ? { style: `fill: ${fill(f(i, c))}` } : {}) }))));
  // direct labels: one tie (row 0, layers 2→3) and one neighbour edge (layer 3, rows 3–4)
  const tx = (cxs[1] + cxs[2]) / 2, L = 790, y0 = ry[0];
  svg.append(s("text", { x: tx, y: y0 - 12, class: "td-tvar", "text-anchor": "middle" }, "t"));
  svg.append(s("path", { d: `M${tx + 22},${y0 - 4} Q${tx + 40},${y0 - 56} ${L - 14},${y0 - 56}`, class: "td-lead" }), s("circle", { cx: tx + 22, cy: y0 - 4, r: 3.5, class: "td-leaddot" }));
  const ny = (ry[2] + ry[3]) / 2;
  svg.append(s("path", { d: `M${cxs[2] + 6},${ny} H${L - 14}`, class: "td-lead" }), s("circle", { cx: cxs[2] + 6, cy: ny, r: 3.5, class: "td-leaddot" }));
  if (mode === "fn") {
    svg.append(text(L, y0 - 49, "td-t td-bold", "costly if an image changes value"), text(L, y0 - 21, "td-s", "between layers, weighted by t"));
    svg.append(text(L, ny + 7, "td-t td-bold td-nbt", "costly if neighbours differ"), text(L, ny + 35, "td-s", "within a layer"));
    const kx = L, ky = y0 + 60, kw = 300, gid = "tg-div";
    svg.append(s("defs", {}, s("linearGradient", { id: gid }, s("stop", { offset: "0", style: "stop-color: var(--c-neg)" }), s("stop", { offset: ".5", style: "stop-color: var(--c-mid)" }), s("stop", { offset: "1", style: "stop-color: var(--c-pos)" }))));
    svg.append(text(kx, ky, "td-s", "node colour: one function's value"), s("rect", { x: kx, y: ky + 14, width: kw, height: 18, rx: 4, fill: `url(#${gid})` }),
      text(kx, ky + 56, "td-s", "−"), text(kx + kw / 2, ky + 56, "td-s", "0", "middle"), text(kx + kw, ky + 56, "td-s", "+", "end"),
      text(kx, ky + 90, "td-s", "here: dogs +, cats −"));
  } else {
    svg.append(text(L, y0 - 49, "td-t td-bold", "the same image, next layer"), text(L, y0 - 21, "td-s", "supplied by us, with weight t"));
    svg.append(text(L, ny + 7, "td-t td-bold td-nbt", "neighbours at this layer"), text(L, ny + 35, "td-s", "measured from the activations"));
    svg.append(...lines(L, y0 + 70, "td-s", ["early: neighbours share a background", "late: neighbours share an animal"], null, 28));
  }
  tag(svg, W, H - 6, "4 of 2,000 images, 3 layers shown");
  body.replaceChildren(svg);
}
const graph = body => layered(body, "graph"), modesGraph = body => layered(body, "fn");

// ------------------------------------------------------------------ slide 9: comparing two networks
function compare(body) {
  const W = 1200, H = 392;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Three steps. Match the layers of network A (6) and network B (9) in order. Align B's embedding to A's with one orthogonal matrix. What is left is the gaps between corresponding images." });
  marker(svg, "tc-ah");
  svg.append(text(10, 30, "td-h", "1 · Match depths"), text(430, 30, "td-h", "2 · Fit one orthogonal matrix"), text(830, 30, "td-h", "3 · Score what is left"));
  svg.append(s("line", { x1: 400, x2: 400, y1: 10, y2: 382, class: "td-rule" }), s("line", { x1: 800, x2: 800, y1: 10, y2: 382, class: "td-rule" }));
  // 1: two networks of different depth, and a monotone matching of their layers
  const ax = i => 60 + 300 * i / 5, bx = k => 60 + 300 * k / 8, yA = 130, yB = 262, half = 14 + 12.5;
  for (let k = 0; k < 9; k++) svg.append(s("line", { x1: bx(k), y1: yB - half, x2: ax(Math.round(k * 5 / 8)), y2: yA + half, class: "td-match" }));
  net(svg, { xs: [0, 1, 2, 3, 4, 5].map(ax), y: yA, n: 3, du: 14, r: 5.5 });
  net(svg, { xs: [0, 1, 2, 3, 4, 5, 6, 7, 8].map(bx), y: yB, n: 3, du: 14, r: 5.5, ink: "var(--mute)" });
  fwd(svg, 44, 372, yA - half - 16, "tc-ah", null); fwd(svg, 44, 372, yB + half + 16, "tc-ah", null);
  svg.append(text(44, yA - half - 32, "td-t", "network A · 6 layers"), text(44, yB + half + 50, "td-t", "network B · 9 layers"));
  svg.append(text(10, 380, "td-s", "order kept (dynamic time warping)"));
  // 2 and 3: six images; A filled, B as rings
  const P = [[-70, -40], [-20, -78], [55, -60], [78, 10], [20, 70], [-60, 45]], cols = [0, 1, 2, 3, 6, 7];
  const jit = [[12, 8], [-10, 12], [9, -13], [-14, -6], [13, 10], [-8, -14]];
  const rot = (p, a) => [p[0] * Math.cos(a) - p[1] * Math.sin(a), p[0] * Math.sin(a) + p[1] * Math.cos(a)];
  const cloud = (cx, cy, Bp, gaps) => {
    if (gaps) P.forEach((p, i) => svg.append(s("line", { x1: cx + p[0], y1: cy + p[1], x2: cx + Bp[i][0], y2: cy + Bp[i][1], class: "td-gap" })));
    P.forEach((p, i) => svg.append(s("circle", { cx: cx + p[0], cy: cy + p[1], r: 10, fill: `var(--c-set-${cols[i]})` })));
    Bp.forEach((p, i) => svg.append(s("circle", { cx: cx + p[0], cy: cy + p[1], r: 10, class: "td-ring", stroke: `var(--c-set-${cols[i]})` })));
  };
  const before = P.map((p, i) => rot([p[0] + jit[i][0], p[1] + jit[i][1]], 2.2)), after = P.map((p, i) => [p[0] + jit[i][0], p[1] + jit[i][1]]);
  cloud(600, 190, before, false);
  svg.append(s("path", { d: "M705,120 A120,120 0 0,1 712,262", class: "td-arrow", "marker-end": "url(#tc-ah)" }));
  svg.append(...lines(430, 322, "td-s", ["one orthogonal matrix Q,", "the same at every matched depth"], null, 26));
  cloud(1000, 190, after, true);
  svg.append(s("path", { d: `M${1000 + 78 + 10},${190 + 2} Q1130,${150} 1140,110`, class: "td-lead" }), text(1140, 100, "td-t td-bold", "the gaps", "middle"));
  svg.append(...lines(830, 322, "td-s", ["filled: network A · ring: network B", "one colour per image"], null, 26));
  body.replaceChildren(svg);
}

// ------------------------------------------------------------------ the next question: swap the background
// The two pictures go through one network; one readout at a late layer (the embedding), one at the output.
function limits(body) {
  const W = 1200, H = 300, xs = [418, 482, 546, 610, 674], ny = 140;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "A dog on a white background, and the same dog with only the background swapped to black, go through a network. Two readouts: do its neighbours change at a late layer, and does the network's output change?" });
  marker(svg, "tl-ah");
  svg.append(text(172, 62, "td-t", "swap only the background", "middle"));
  svg.append(th("wd", 10, ny - 56, 112), th("bd", 222, ny - 56, 112));
  svg.append(s("path", { d: `M128,${ny} H212`, class: "td-arrow", "marker-end": "url(#tl-ah)" }));
  svg.append(text(172, 228, "td-s", "same dog, same pose", "middle"));
  svg.append(s("line", { x1: 340, x2: xs[0] - 16, y1: ny, y2: ny, class: "tn-in" }));
  const N = net(svg, { xs, y: ny, n: 4, du: 20, r: 7, hl: [3] });
  fwd(svg, 400, 694, N.bottom + 32, "tl-ah", "forward pass", "below");
  const box = (y, q, sub) => svg.append(s("rect", { x: 790, y, width: 400, height: 104, rx: 14, class: "td-panel" }),
    text(818, y + 44, "td-t td-bold", q), text(818, y + 78, "td-s", sub));
  box(10, "Do its neighbours change?", "in the k-NN graph, at a late layer");
  box(178, "Does the output change?", "the distinction still in use");
  svg.append(s("path", { d: `M${xs[3]},${N.top - 2} C${xs[3]},40 700,62 782,62`, class: "tn-tap", "marker-end": "url(#tl-ah)" }));
  svg.append(s("path", { d: `M${xs[4] + 16},${ny} C740,${ny} 730,230 782,230`, class: "td-arrow", "marker-end": "url(#tl-ah)" }));
  tag(svg, W, H - 4);
  body.replaceChildren(svg);
}

// ------------------------------------------------------------------ the aim: a dial from fine to coarse
// One jittered grid of 48 cells, grouped four ways; the pick is the coarsest grouping that still predicts.
function goal(body) {
  const W = 1200, H = 354, C = 8, Rw = 6, cw = 30, ch = 27, R = rng(17), mx = [20, 330, 640, 950], my = 64;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "The same 48 cells grouped four ways, from fine to coarse: 48 cells, 12 groups, 4 groups, 2 groups. The 4-group description is marked as the coarsest that still predicts; 2 groups is too coarse." });
  marker(svg, "tg-ah");
  const V = [];
  for (let j = 0; j <= Rw; j++) { V.push([]); for (let i = 0; i <= C; i++) { const inner = i > 0 && i < C && j > 0 && j < Rw; V[j].push([i * cw + (inner ? (R() - .5) * 16 : 0), j * ch + (inner ? (R() - .5) * 14 : 0)]); } }
  const shade = Array.from({ length: C * Rw }, () => R()), pal = [0, 1, 2, 3, 6, 7, 4, 5];
  const levels = [[1, 1, "48 cells"], [2, 2, "12 groups"], [4, 3, "4 groups"], [4, 6, "2 groups"]];
  levels.forEach(([bx, by, lab], L) => {
    const g = s("g", { transform: `translate(${mx[L]} ${my})`, ...(L === 3 ? { opacity: .38 } : {}) });
    for (let j = 0; j < Rw; j++) for (let i = 0; i < C; i++) {
      const k = L === 0 ? (i + 3 * j) % 8 : (Math.floor(i / bx) + Math.floor(j / by) * (C / bx)) % 8;
      const q = [V[j][i], V[j][i + 1], V[j + 1][i + 1], V[j + 1][i]];
      g.append(s("path", { d: `M${q.map(p => p.join(",")).join(" L")} Z`, class: "td-cell", style: `fill: var(--c-set-${pal[k]}); fill-opacity: ${(.42 + .3 * shade[j * C + i]).toFixed(2)}` }));
    }
    svg.append(g, text(mx[L] + C * cw / 2, my + Rw * ch + 36, "td-t", lab, "middle"));
  });
  svg.append(s("rect", { x: mx[2] - 16, y: my - 16, width: C * cw + 32, height: Rw * ch + 66, rx: 16, class: "tg-pick" }),
    text(mx[2] + C * cw / 2, my - 30, "td-t td-bold td-acc", "coarsest that still predicts", "middle"),
    text(mx[3] + C * cw / 2, my - 30, "td-s", "too coarse", "middle"));
  svg.append(s("path", { d: `M20,290 H1186`, class: "td-arrow", "marker-end": "url(#tg-ah)" }),
    text(20, 322, "td-s", "fine: many eigenvectors kept"), text(1190, 322, "td-s", "coarse: few eigenvectors kept", "end"));
  tag(svg, W, H - 4);
  body.replaceChildren(svg);
}

// ------------------------------------------------------------------ slide 3: plateaus, as a sketch in three panels
// The idea (flat, then a wall), the dream (cells as the network's own states), the relation to this talk.
function plateauIdea(body) {
  const W = 1200, H = 410, R = rng(3), px = [0, 410, 820], pw = 380;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Three sketches. The idea: moving one activation, the output is flat and then changes fast. The dream: activation space cut into cells, the network's own states. The relation: a plateau perturbs one input; this talk asks which different inputs are treated alike." });
  const head = (i, h, q) => svg.append(s("rect", { x: px[i], y: 0, width: pw, height: H - 50, rx: 14, class: "td-panel" }), text(px[i] + 22, 38, "td-h", h), text(px[i] + 22, 72, "td-t td-bold", q));
  // 1: the idea
  head(0, "1 · The idea", "Move one activation a little");
  const ox = 70, oy = 280, ex = 350, ey = 110;
  svg.append(s("line", { x1: ox, x2: ex, y1: oy, y2: oy, class: "td-ruler" }), s("line", { x1: ox, x2: ox, y1: oy, y2: ey, class: "td-ruler" }),
    s("path", { d: `M${ox},${oy - 3} H${ox + 150} C${ox + 200},${oy - 3} ${ox + 205},${ey + 30} ${ox + 245},${ey + 14} L${ex - 6},${ey + 6}`, class: "td-curve" }),
    text(ox + 75, oy - 18, "td-s", "flat", "middle"), text(ox + 188, ey + 62, "td-s", "a wall", "end"),
    text((ox + ex) / 2, oy + 30, "td-s", "how far it is moved", "middle"),
    s("text", { x: ox - 16, y: (oy + ey) / 2, class: "td-s", "text-anchor": "middle", transform: `rotate(-90 ${ox - 16} ${(oy + ey) / 2})` }, "change in output"));
  svg.append(text(px[0] + 22, 340, "td-s", "so: flat cells with sharp walls"));
  // 2: the dream: a jittered grid of cells, coloured in three coarse groups
  head(1, "2 · The dream", "Cells as the network's states");
  const gx = 5, gy = 4, x0 = px[1] + 30, y0 = 96, cw = 64, ch = 52, V = [];
  for (let j = 0; j <= gy; j++) { V.push([]); for (let i = 0; i <= gx; i++) { const edge = i === 0 || j === 0 || i === gx || j === gy; V[j].push([x0 + i * cw + (edge && (i === 0 || i === gx) ? 0 : (R() - .5) * 40), y0 + j * ch + (edge && (j === 0 || j === gy) ? 0 : (R() - .5) * 30)]); } }
  const grp = [[0, 0, 1, 1, 1], [0, 0, 0, 1, 1], [2, 0, 2, 2, 1], [2, 2, 2, 2, 1]], hue = [0, 2, 1];
  for (let j = 0; j < gy; j++) for (let i = 0; i < gx; i++) {
    const q = [V[j][i], V[j][i + 1], V[j + 1][i + 1], V[j + 1][i]];
    svg.append(s("path", { d: `M${q.map(p => p.join(",")).join(" L")} Z`, class: "td-cell", fill: `var(--c-set-${hue[grp[j][i]]})` }));
  }
  svg.append(text(px[1] + 22, 340, "td-s", "read off the model"));
  // 3: the relation
  head(2, "3 · The relation", "One input, or many?");
  const cell = (cx, cy) => svg.append(s("path", { d: `M${cx - 80},${cy - 38} L${cx + 70},${cy - 46} L${cx + 88},${cy + 34} L${cx - 70},${cy + 44} Z`, class: "td-cell", fill: "var(--c-set-0)" }));
  const c1 = [px[2] + 110, 150], c2 = [px[2] + 110, 266];
  cell(...c1); cell(...c2);
  svg.append(s("circle", { cx: c1[0], cy: c1[1], r: 30, class: "td-perturb" }), s("circle", { cx: c1[0], cy: c1[1], r: 7, class: "td-input td-solid" }));
  svg.append(text(px[2] + 214, c1[1] - 4, "td-t", "a plateau:"), text(px[2] + 214, c1[1] + 22, "td-s", "one input, nudged"));
  svg.append(s("line", { x1: c2[0] - 36, y1: c2[1], x2: c2[0] + 36, y2: c2[1], class: "td-nbedge" }), th("wd", c2[0] - 66, c2[1] - 24, 48), th("bd", c2[0] + 18, c2[1] - 24, 48));
  svg.append(text(px[2] + 214, c2[1] - 4, "td-t", "this talk:"), text(px[2] + 214, c2[1] + 22, "td-s", "different inputs,"), text(px[2] + 214, c2[1] + 46, "td-s", "treated alike"));
  svg.append(text(px[2] + 22, 340, "td-s", "Same groups?"));
  tag(svg, W, H - 14);
  body.replaceChildren(svg);
}

const DRAWN = { thread, cells, bridge, pipeline, problems, idea, "two-nets": twoNets, graph, "modes-graph": modesGraph, compare, limits, goal, "plateau-idea": plateauIdea, ...CHARTS, ...IDEA, ...METHOD, ...CONCEPT, ...CLOSE, ...PROB, ...PLAT, ...MODES, ...TOY, ...LINEUP, ...AGENDA, ...MOTIV, ...LOCAL, ...SUPRA, ...AIM, ...V2CELLS, ...V2IDEAS, ...V2FRAME, ...V2STEPS, ...V2RESULTS, ...V2CLOSE, ...V2COARSE, ...V2LM, ...V2SETS, ...V2CLUSTER };

// ------------------------------------------------------------------ the deck
export async function mount(root) {
  const slides = [...root.querySelectorAll(".tslide")];
  const main = slides.filter(x => x.dataset.part !== "backup"), backup = slides.filter(x => x.dataset.part === "backup" && !x.classList.contains("t-backup-index"));
  const index = root.querySelector(".t-backup-index");
  const on = () => document.body.dataset.tab === "talk";

  // drawn figures: when they come near the screen
  const io = new IntersectionObserver(es => { for (const e of es) if (e.isIntersecting) { io.unobserve(e.target); try { DRAWN[e.target.dataset.tfig]?.(e.target.querySelector(".tfig-body"), e.target); } catch (err) { console.error("talk figure:", err); } } }, { rootMargin: "900px 0px" });
  root.querySelectorAll("figure.tfig[data-tfig]").forEach(f => io.observe(f));
  import("./primer.js").then(m => m.mount(root)).catch(e => console.error("talk: primer figures:", e));
  // data-scores="a|b|c|d": the text beside each panel's name, in place of the player's own residual
  root.querySelectorAll("figure.pfig[data-scores]").forEach(f => {
    const want = f.dataset.scores.split("|"), body = f.querySelector(".pfig-body");
    const put = () => body.querySelectorAll(".pf-psubs").forEach((x, i) => { const r = x.firstElementChild, v = want[i] ?? ""; if (r && r.textContent !== v) { r.textContent = v; r.classList.add("t-score"); } });
    new MutationObserver(put).observe(body, { childList: true, subtree: true }); put();
  });
  // a button that restarts every player on its slide from the first layer, in step (the projections slide: three players)
  root.querySelectorAll("[data-playall]").forEach(b => b.addEventListener("click", () => {
    const ps = [...b.closest(".tslide").querySelectorAll(".pf-player")];
    ps.forEach(p => { const r = p.querySelector(".pf-range"); if (r) { r.value = 0; r.dispatchEvent(new Event("input")); } });
    ps.forEach(p => p.querySelector(".pf-play")?.click());
  }));
  // method slides: a strip of the four steps under the title, this slide's step lit
  root.querySelectorAll("section.tslide[data-mstep]").forEach(sl => {
    try {
      const strip = orientStrip(sl.dataset.mstep); if (!strip) return;
      strip.classList.add("t-orient"); (sl.querySelector("h2") ?? sl.firstElementChild).after(strip);
    } catch (err) { console.error("talk orientation strip:", err); }
  });

  // backup index, grouped by the kicker's second part ("Backup · theory")
  const nav = root.querySelector(".t-index");
  if (nav) {
    const groups = new Map();
    backup.forEach((b, i) => {
      const group = (b.querySelector(".t-kicker")?.textContent.split("·")[1] || "").trim();
      const a = el("a", null, `<span>${i + 1}</span>`); a.href = `#talk/${b.id}`; a.append(b.dataset.title || b.querySelector("h2")?.textContent || b.id);
      if (!groups.has(group)) groups.set(group, []); groups.get(group).push(a);
    });
    for (const [group, links] of groups) { const d = el("div", "t-igroup"); if (group) d.append(el("h3", null, group)); d.append(...links); nav.append(d); }
  }

  // round 6: the logo (large on the title slide, [data-logo]; small in the bottom-left corner of every other slide),
  // and a quiet line of the sections at the bottom edge of content slides (off with class "t-noprog" on .talk).
  // the logo is interchangeable: L cycles through the options on the sheet and the choice is remembered in this browser
  // (localStorage "talk-logo-2"); ?logo=g sets it by URL; otherwise the title slide's data-logo is the default.
  const LOGO_CYCLE = ["i", "b", "d", "e", "f", "g", "h"].filter(v => LOGO_VARIANTS.includes(v));
  const savedLogo = () => { try { const v = localStorage.getItem("talk-logo-2"); return LOGO_VARIANTS.includes(v) ? v : null; } catch { return null; } };
  let LOGO = new URLSearchParams(location.search).get("logo") || savedLogo() || root.querySelector("[data-logo]")?.dataset.logo || "a";
  // mock-up pages preview a layout option by URL: ?talkopt=t-noprog,t-secword,t-preview-cols adds those classes to .talk
  for (const c of (new URLSearchParams(location.search).get("talkopt") || "").split(",")) if (/^t-[\w-]+$/.test(c)) root.classList.add(c);
  root.querySelectorAll("[data-logo]").forEach(h => { h.innerHTML = logo(LOGO, { word: true }); });
  const mark = el("div", "t-mark", logo(LOGO)), prog = el("div", "t-prog"), secName = el("span", "t-secname");
  root.append(mark, prog);
  const setLogo = (v, save = true) => {
    if (!LOGO_VARIANTS.includes(v)) return;
    LOGO = v; if (save) { try { localStorage.setItem("talk-logo-2", v); } catch {} }
    root.querySelectorAll("[data-logo]").forEach(h => { h.innerHTML = logo(v, { word: true }); });
    mark.innerHTML = logo(v);
  };
  addEventListener("storage", e => { if (e.key === "talk-logo-2" && e.newValue) setLogo(e.newValue, false); });   // the presenting frame and this page stay in step
  // each main slide belongs to the section of the divider before it (dividers carry data-at on their path figure)
  const secOf = new Map(); let at = 0;
  for (const x of slides) {
    if (x.dataset.part === "backup") continue;
    const d = x.classList.contains("t-divider") && x.querySelector("[data-at]"); if (d) at = secIndex(d.dataset.at);
    secOf.set(x, at);
  }
  const kind = x => x.classList.contains("t-title") ? "title" : x.classList.contains("t-divider") ? "divider" : x.dataset.part === "backup" ? "backup" : "content";
  let progAt = -1;
  const orient = sl => {
    root.dataset.slide = kind(sl);
    const a = secOf.get(sl) ?? 0;
    if (a !== progAt) { progAt = a; prog.replaceChildren(...(a ? [progressLine(a)] : [])); secName.textContent = a ? SECTIONS[a - 1] : ""; }
  };

  // counter and buttons
  const hud = el("div", "t-hud"), bar = el("div", "t-bar"), where = el("span"), clock = el("span");
  const btn = (label, title, fn) => { const b = el("button", null, label); b.type = "button"; b.title = title; b.addEventListener("click", fn); return b; };
  document.body.classList.add("t-nonotes");
  hud.append(clock, secName, where, el("span", "t-keys", "← →"), btn("Present", "Present: full screen (P)", () => present()), btn("Backups", "Backup slides, and back (B)", () => toBackup()));
  document.body.append(hud, bar);

  let cur = 0, lastMain = 0, t0 = 0, tick = 0;
  // With the notes hidden a slide is one screen: if it is taller, its figure is narrowed until it fits.
  const frame = () => new Promise(r => requestAnimationFrame(r)), busy = new WeakSet();
  async function fit(sl) {
    const fig = sl?.querySelector("figure.pfig, figure.tfig"); if (!fig || busy.has(sl)) return;
    const b = document.body, key = `${innerWidth}x${innerHeight} ${b.classList.contains("t-present")} ${b.classList.contains("t-nonotes")}`;
    if (fig.dataset.fit !== key) { fig.style.zoom = ""; fig.style.maxWidth = ""; fig.dataset.fit = key; delete fig.dataset.w0; }
    if (!(b.classList.contains("t-present") || b.classList.contains("t-nonotes")) || innerWidth < 900) return;
    busy.add(sl);
    try {
      for (let k = 0; k < 4; k++) {                              // the figure is scaled as a whole (zoom), so its height falls in proportion
        await frame(); await frame();
        const over = sl.offsetHeight - (parseFloat(getComputedStyle(sl).minHeight) || innerHeight), r = fig.getBoundingClientRect(), zc = parseFloat(fig.style.zoom) || 1;
        if (over <= 1 || !r.height) break;
        if (!fig.dataset.w0) { fig.dataset.w0 = Math.round(r.width); fig.style.maxWidth = `${fig.dataset.w0}px`; }
        const z = Math.max(0.5, zc * (r.height - over - 8) / r.height);
        if (z > zc - 0.004) break;
        fig.style.zoom = z.toFixed(3);
      }
    } finally { busy.delete(sl); }
  }
  const fitNear = () => { for (const d of [0, 1, -1]) fit(slides[cur + d]); };
  let rz = 0; addEventListener("resize", () => { fitStage(); clearTimeout(rz); rz = setTimeout(() => { fitNear(); toStageIfResized(); }, 300); });

  // ---------- the play slot: one uniform Play / Pause button at the bottom left, standing in for the slide's own
  // (button.pf-play; legacy v2c-play, fr-pplay; a [data-playall] button wins). The figure keeps its button, its click
  // handler and its text; the slot hides it (class t-psrc), clicks it and copies its state, so re-renders are harmless.
  const PLAYSEL = "[data-playall], button.pf-play, button.v2c-play, button.fr-pplay";
  const slot = el("button", "t-play"); slot.type = "button"; slot.hidden = true; slot.title = "Play / pause (space)";
  slot.innerHTML = `<svg viewBox="0 0 20 20" aria-hidden="true"><path class="t-play-i" d="M5,3 L17,10 L5,17 Z"/><path class="t-pause-i" d="M4,3 H8 V17 H4 Z M12,3 H16 V17 H12 Z"/></svg><span>Play</span>`;
  // round 8: the scrub slot beside it stands in for the slide's own slider (input[type=range][data-scrub], hidden with
  // class t-ssrc): it mirrors that input's min / max / step / value every frame and writes user moves back, with
  // input and change events, so the figure's own listener does the work.
  const scrub = el("input", "t-scrub"); scrub.type = "range"; scrub.hidden = true; scrub.setAttribute("aria-label", "scrub the animation");
  const footL = el("div", "t-footl"); footL.append(slot, scrub);
  // round 8: the slide's citations (a direct child p.t-cites) shown in the footer at the bottom right
  const cites = el("div", "t-footcites");
  root.append(footL, cites);
  let src = null, slotRaf = 0, ssrc = null, scrubRaf = 0, scrubbing = false;
  const pickSrc = sl => {
    const all = [...(sl?.querySelectorAll(PLAYSEL) ?? [])];
    return all.find(b => b.classList.contains("t-psrc")) || all.find(b => b.matches("[data-playall]") && b.checkVisibility?.()) || all.find(b => b.checkVisibility?.() ?? b.offsetParent);
  };
  const pickScrub = sl => {
    const all = [...(sl?.querySelectorAll("input[type=range][data-scrub]") ?? [])];
    return all.find(r => r.classList.contains("t-ssrc")) || all.find(r => r.checkVisibility?.() ?? r.offsetParent) || null;
  };
  const mirror = () => {
    scrubRaf = 0;
    if (!ssrc?.isConnected) { syncSlot(); return; }
    for (const a of ["min", "max", "step"]) { const v = ssrc.getAttribute(a) ?? ""; if ((scrub.getAttribute(a) ?? "") !== v) v ? scrub.setAttribute(a, v) : scrub.removeAttribute(a); }
    if (!scrubbing && scrub.value !== ssrc.value) scrub.value = ssrc.value;
    scrubRaf = requestAnimationFrame(mirror);
  };
  const toSrc = type => { if (!ssrc) return; ssrc.value = scrub.value; ssrc.dispatchEvent(new Event(type, { bubbles: true })); };
  scrub.addEventListener("input", () => { scrubbing = true; toSrc("input"); });
  scrub.addEventListener("change", () => { toSrc("change"); scrubbing = false; scrub.blur(); });
  scrub.addEventListener("pointerup", () => { scrubbing = false; });
  const syncSlot = () => {
    slotRaf = 0;
    const sl = slides[cur];
    if (!ssrc?.isConnected || !sl?.contains(ssrc)) {
      ssrc = pickScrub(sl); ssrc?.classList.add("t-ssrc"); scrub.hidden = !ssrc;
      cancelAnimationFrame(scrubRaf); scrubRaf = 0; if (ssrc) mirror();
    }
    if (!src?.isConnected || !sl?.contains(src)) { src = pickSrc(sl) || null; src?.classList.add("t-psrc"); }
    slot.hidden = !src;
    if (!src) return;
    const playing = /pause|❚/i.test(src.textContent || "") || src.getAttribute("aria-pressed") === "true";
    slot.classList.toggle("on", playing); slot.lastChild.textContent = playing ? "Pause" : "Play";
  };
  const slotSoon = () => { if (!slotRaf) slotRaf = requestAnimationFrame(syncSlot); };
  const slotObs = new MutationObserver(slotSoon);
  const showCites = () => {
    const c = slides[cur]?.querySelector(":scope > .t-cites");
    cites.innerHTML = c ? c.innerHTML : ""; cites.hidden = !c; cites.style.fontSize = "";
    // one line: if it is too long for its room, a size or two smaller (down to 12 px), then the ellipsis
    for (let f = 14.5; c && f > 12 && cites.scrollWidth > cites.clientWidth + 1; f -= 0.5) cites.style.fontSize = `${f - 0.5}px`;
  };
  const watchSlot = () => {
    slotObs.disconnect(); src = null; ssrc = null; scrub.hidden = true; cancelAnimationFrame(scrubRaf); scrubRaf = 0;
    if (slides[cur]) slotObs.observe(slides[cur], { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ["aria-pressed", "class", "style", "hidden"] });
    syncSlot(); setTimeout(syncSlot, 400); showCites();
  };
  const togglePlay = () => { syncSlot(); if (!src) return false; src.click(); requestAnimationFrame(syncSlot); return true; };
  slot.addEventListener("click", () => { togglePlay(); slot.blur(); });

  // ---------- presenting at any screen size
  // The deck is designed at 1920 x 1080 CSS px. On any other viewport, presenting mode shows the deck in an iframe that
  // is exactly 1920 x 1080 (so vw, vh, clamp() and every figure's own measuring see the design size), scaled uniformly
  // to fit the screen and letterboxed. At a true 1920 x 1080 viewport the deck presents in place, exactly as before.
  const DW = 1920, DH = 1080, isDesign = (w, h) => Math.abs(w - DW) < 2 && Math.abs(h - DH) < 2;
  const FRAMED = new URLSearchParams(location.search).has("tframe") && window.parent !== window;
  let stage = null, presenting = false;
  function fitStage() {
    const f = stage?.firstChild; if (!f) return;
    const k = Math.min(innerWidth / DW, innerHeight / DH);
    f.style.transform = `translate(${Math.round((innerWidth - DW * k) / 2)}px, ${Math.round((innerHeight - DH * k) / 2)}px) scale(${k})`;
  }
  function toStage(id) {
    document.body.classList.remove("t-present");
    const f = el("iframe"), u = new URL(location.href);
    u.searchParams.set("tframe", "1"); u.hash = id ? `talk/${id}` : "talk";
    f.src = u.href; f.title = "SLaTE talk (presenting)";
    stage = el("div", "t-stage"); stage.append(f); document.body.append(stage); document.body.classList.add("t-staged");
    fitStage();
    f.addEventListener("load", () => { f.focus(); f.contentWindow?.focus(); });
    stage.addEventListener("pointerdown", e => { if (e.target === stage) setTimeout(() => { f.focus(); f.contentWindow?.focus(); }); });
  }
  function fromStage() {
    if (!stage) return null;
    let id = null; try { id = /^#talk\/([\w-]+)/.exec(stage.firstChild.contentWindow.location.hash)?.[1] ?? null; } catch { }
    stage.remove(); stage = null; document.body.classList.remove("t-staged");
    return id;
  }
  function toStageIfResized() {             // presenting in place, but the screen is not 1920 x 1080 after all
    if (FRAMED || !presenting || stage || isDesign(innerWidth, innerHeight)) return;
    toStage(slides[cur]?.id);
  }
  addEventListener("message", e => { if (stage && e.source === stage.firstChild.contentWindow && e.data?.talk === "exit") present(false); });
  const find = () => { let i = 0; const y = innerHeight * 0.45; slides.forEach((x, j) => { if (x.getBoundingClientRect().top <= y) i = j; }); return i; };
  const show = () => {
    const sl = slides[cur], mi = main.indexOf(sl); orient(sl);
    if (mi >= 0) { lastMain = cur; where.innerHTML = `<b>${mi + 1}</b> / ${main.length}`; bar.style.width = `${100 * (mi + 1) / main.length}%`; }
    else { const bi = backup.indexOf(sl); where.innerHTML = bi < 0 ? "Backup" : `Backup <b>${bi + 1}</b> / ${backup.length}`; }
    fitNear(); setTimeout(fitNear, 700); setTimeout(fitNear, 2000);
    watchSlot();
  };
  const settle = () => {
    if (!on()) return;
    const i = find(); if (i === cur && where.textContent) return;
    cur = i; show();
    if (slides[cur].id && location.hash !== `#talk/${slides[cur].id}`) history.replaceState(null, "", cur ? `#talk/${slides[cur].id}` : "#talk");
  };
  let raf = 0; addEventListener("scroll", () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; settle(); }); }, { passive: true });
  addEventListener("hashchange", () => setTimeout(settle, 80));
  const go = i => { i = Math.max(0, Math.min(slides.length - 1, i)); slides[i].scrollIntoView({ block: "start", behavior: "instant" }); cur = i; show(); if (slides[i].id) history.replaceState(null, "", i ? `#talk/${slides[i].id}` : "#talk"); };
  function toBackup() { if (slides[cur].dataset.part === "backup") go(lastMain); else if (index) go(slides.indexOf(index)); }
  function notes() { document.body.classList.toggle("t-nonotes"); requestAnimationFrame(() => go(cur)); }
  const startClock = () => {
    if (!t0) t0 = Date.now();
    clearInterval(tick); tick = setInterval(() => { const m = Math.floor((Date.now() - t0) / 60000), sec = Math.floor((Date.now() - t0) / 1000) % 60; clock.textContent = `${m}:${String(sec).padStart(2, "0")}`; }, 1000);
  };
  const stopClock = () => { clearInterval(tick); clock.textContent = ""; t0 = 0; };
  function present(want = !presenting) {
    if (FRAMED) { if (!want) parent.postMessage({ talk: "exit" }, location.origin); return; }   // the page around the frame decides
    const keep = cur; presenting = want;
    if (want) {
      document.documentElement.requestFullscreen?.().catch(() => {});
      // in place only when the screen already is the design size (the full-screen size is the screen's size)
      if (isDesign(innerWidth, innerHeight) || (!document.fullscreenElement && isDesign(screen.width, screen.height))) {
        document.body.classList.add("t-present"); startClock();
        requestAnimationFrame(() => go(keep)); setTimeout(() => go(keep), 250);
      } else toStage(slides[keep]?.id);
    } else {
      if (document.fullscreenElement) document.exitFullscreen?.().catch(() => {});
      const id = fromStage(), back = id ? slides.findIndex(x => x.id === id) : -1, to = back >= 0 ? back : keep;
      document.body.classList.remove("t-present"); stopClock();
      requestAnimationFrame(() => go(to)); setTimeout(() => go(to), 250);
    }
  }
  if (!FRAMED) document.addEventListener("fullscreenchange", () => { if (!document.fullscreenElement && presenting) present(false); });
  addEventListener("keydown", e => {
    if (!on() || e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key;
    if (stage) {                                     // presenting through the frame, but the key came to this page: pass it on
      e.preventDefault();
      if (k === "p" || k === "P" || k === "Escape") { present(false); return; }
      const f = stage.firstChild, w = f.contentWindow; f.focus(); w?.focus();
      w?.dispatchEvent(new w.KeyboardEvent("keydown", { key: k, code: e.code, shiftKey: e.shiftKey, bubbles: true, cancelable: true }));
      return;
    }
    const t = e.target, tag = t?.tagName, deck = document.body.classList.contains("t-present");
    // presenting: space plays / pauses the slide's animation (the play slot), or steps on where there is none
    if (deck && k === " " && !(tag === "INPUT" && !/^(range|checkbox|radio|button)$/i.test(t.type)) && tag !== "TEXTAREA" && tag !== "SELECT" && !t?.isContentEditable) {
      e.preventDefault(); if (!togglePlay()) go(find() + 1); return;
    }
    if (deck && k === "Escape") { e.preventDefault(); present(false); return; }
    // presenting: a slider or checkbox the mouse last touched must not swallow the clicker's keys; text fields keep them
    const field = tag === "INPUT" ? !(deck && /^(range|checkbox|radio|button)$/i.test(t.type)) : tag === "SELECT" || tag === "TEXTAREA" || t?.isContentEditable;
    if (field) return;
    if (tag === "INPUT") t.blur();
    if ((tag === "BUTTON" || tag === "A" || tag === "SUMMARY") && (e.key === " " || e.key === "Enter")) return;
    const step = k === "ArrowRight" || k === "PageDown" || (deck && k === "ArrowDown") ? 1 : k === "ArrowLeft" || k === "PageUp" || (deck && k === "ArrowUp") ? -1 : 0;
    if (step) { e.preventDefault(); go(find() + step); }
    else if (k === "p" || k === "P") { e.preventDefault(); present(); }
    else if (k === "b" || k === "B") toBackup();
    else if (k === "l" || k === "L") { const i = LOGO_CYCLE.indexOf(LOGO); setLogo(LOGO_CYCLE[(i + (e.shiftKey ? LOGO_CYCLE.length - 1 : 1)) % LOGO_CYCLE.length]); }
    else if (k === "Home") { e.preventDefault(); go(0); }
    else if (k === "End") { e.preventDefault(); go(slides.indexOf(main[main.length - 1])); }
    else if (k === "Escape" && deck) present(false);
  });
  // leaving the tab ends presenting, so the other tabs keep their page chrome
  new MutationObserver(() => { if (!on() && presenting) present(false); }).observe(document.body, { attributes: true, attributeFilter: ["data-tab"] });
  if (FRAMED) {                                    // inside the presenting frame: present from the start, at the slide asked for
    document.documentElement.classList.add("t-framed"); document.body.classList.add("t-present"); presenting = true; startClock();
    const want = () => { const id = /^#talk\/([\w-]+)/.exec(location.hash)?.[1]; return id ? slides.findIndex(x => x.id === id) : 0; };
    const first = Math.max(0, want());
    go(first); requestAnimationFrame(() => go(first));
    for (const ms of [300, 900]) setTimeout(() => { if (cur === first) go(first); }, ms);
  }
  settle(); show();
}
