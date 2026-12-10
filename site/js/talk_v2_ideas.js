// Talk tab: the two ideas (t-idea, t-two-nets) and the comparison problem between them (t-hard).
//   idea-paths : one network; two dogs and a cat enter at well-separated places. Grey capsules are the lumps at each
//                layer. From the third layer on the two dogs sit in the same lump and stay there (orange capsules);
//                the cat shares their lump at one layer and leaves. Play reveals the layers one by one.
//   cmp-hard   : the same inputs (left) through two networks drawn one above the other (A: a residual network, B: a
//                shallower, wider plain one). A's point clouds are called out above it, B's below it, each tied to
//                its layer; one dot = one input, the cat ringed. A slow pass carries coloured dots through both
//                networks and lights each cloud as they reach it. Right: Do they implement the same “algorithm”?
//                with an arrow to each network. data-opt="static" on the figure: no pass, final state only.
//   cmp-overlay: (t-compare) toy networks 1 and 2 (assets/primer/toys.json), one row each: network -> its PCA
//                picture -> its own SLaTE embedding. One player glides all four panels through depth together.
//   idea-nets  : lumping diagrams for three networks: four groups of inputs (coloured strands) held together, then
//                split. A and B split the same groups in the same order (B flipped, fewer layers): same algorithm.
//                C splits them in a different order (orange middle lumps, numbered split points) and still ends in
//                the same four outputs: different algorithm.
// Colours: dog = cls(1), cat = cls(8); orange only for what the slide points at.
import { s, el, tx, cls, marker, net, resnet, cycle, rng } from "./talk_v2_common.js";

const DOG = 1, CAT = 8;
let uid = 0;

// ------------------------------------------------------------------ small drawn pictures (40 x 40 local units)
const PIC = {
  // a large spotted dog standing, facing right, on grass
  dal: () => {
    const g = s("g"), o = { stroke: "#2b2b2b", "stroke-width": 0.7 }, W = "#f6f6f2", K = "#232323";
    g.append(s("rect", { x: 0, y: 0, width: 40, height: 40, fill: "#cfe0ea" }), s("rect", { x: 0, y: 30, width: 40, height: 10, fill: "#93bd6c" }));
    g.append(s("path", { d: "M9.5 19 Q4 15 5.2 8.5", stroke: "#2b2b2b", "stroke-width": 3.2, fill: "none", "stroke-linecap": "round" }),
      s("path", { d: "M9.5 19 Q4 15 5.2 8.5", stroke: W, "stroke-width": 1.8, fill: "none", "stroke-linecap": "round" }));
    for (const lx of [11.2, 14.8, 22.2, 25.6]) g.append(s("rect", { x: lx, y: 22, width: 2.7, height: 10.5, rx: 1.2, fill: W, ...o }));
    g.append(s("path", { d: "M25 18 L28.5 9.5 L32.5 11.5 L29 22 Z", fill: W, ...o }));
    g.append(s("ellipse", { cx: 19, cy: 20.5, rx: 10.5, ry: 5.4, fill: W, ...o }));
    g.append(s("ellipse", { cx: 31, cy: 10.5, rx: 4.4, ry: 3.8, fill: W, ...o }), s("ellipse", { cx: 35.3, cy: 12.2, rx: 3.1, ry: 2.1, fill: W, ...o }));
    g.append(s("ellipse", { cx: 29, cy: 12, rx: 1.7, ry: 3.4, fill: K, transform: "rotate(14 29 12)" }));
    g.append(s("circle", { cx: 37.9, cy: 11.7, r: 1, fill: K }), s("circle", { cx: 32, cy: 9.6, r: 0.75, fill: K }));
    for (const [x, y, r] of [[13.5, 18.5, 1.4], [17.5, 22.6, 1.2], [21.5, 17.6, 1.3], [25, 21.2, 1.1], [11.5, 22, 0.9], [19.8, 20, 0.8], [16, 28.5, 0.8], [23.4, 26.8, 0.9], [27.6, 15.5, 0.8]])
      g.append(s("circle", { cx: x, cy: y, r, fill: K }));
    return g;
  },
  // a small brown long-bodied dog with short legs, facing left, indoors, red collar
  dach: () => {
    const g = s("g"), B = "#9a5426", D = "#5c2b0f", K = "#1c1410";
    g.append(s("rect", { x: 0, y: 0, width: 40, height: 40, fill: "#ecdcc0" }), s("rect", { x: 0, y: 31, width: 40, height: 9, fill: "#b48a5e" }));
    g.append(s("path", { d: "M31.5 23 Q35.5 20.5 36.5 15.5", stroke: B, "stroke-width": 1.9, fill: "none", "stroke-linecap": "round" }));
    for (const lx of [11, 14.4, 25.6, 29]) g.append(s("rect", { x: lx, y: 25.5, width: 2.8, height: 6, rx: 1.1, fill: D }));
    g.append(s("rect", { x: 9, y: 20, width: 24.5, height: 8.2, rx: 4.1, fill: B }));
    g.append(s("ellipse", { cx: 9.3, cy: 18.2, rx: 4.2, ry: 3.7, fill: B }), s("ellipse", { cx: 4.4, cy: 20, rx: 3.8, ry: 1.9, fill: B }));
    g.append(s("line", { x1: 12.4, y1: 15.6, x2: 13.4, y2: 21.6, stroke: "#c8352f", "stroke-width": 1.6 }));
    g.append(s("ellipse", { cx: 10.8, cy: 20.4, rx: 1.9, ry: 3.8, fill: D, transform: "rotate(-8 10.8 20.4)" }));
    g.append(s("circle", { cx: 1.1, cy: 19.6, r: 0.95, fill: K }), s("circle", { cx: 8, cy: 17, r: 0.75, fill: K }));
    return g;
  },
  // a grey cat sitting, facing the viewer
  cat: () => {
    const g = s("g"), C = "#50535c", L = "#c9ccd3";
    g.append(s("rect", { x: 0, y: 0, width: 40, height: 40, fill: "#d5dde2" }), s("rect", { x: 0, y: 33, width: 40, height: 7, fill: "#a7b2b9" }));
    g.append(s("path", { d: "M26 34 Q35.5 34 33.5 24.5", stroke: C, "stroke-width": 2.6, fill: "none", "stroke-linecap": "round" }));
    g.append(s("ellipse", { cx: 20, cy: 26.5, rx: 8.4, ry: 7.6, fill: C }));
    g.append(s("ellipse", { cx: 20, cy: 28, rx: 3.6, ry: 5, fill: "#6a6e78" }));
    g.append(s("ellipse", { cx: 16.6, cy: 33.6, rx: 2.4, ry: 1.3, fill: L }), s("ellipse", { cx: 23.4, cy: 33.6, rx: 2.4, ry: 1.3, fill: L }));
    g.append(s("circle", { cx: 20, cy: 14.5, r: 6.3, fill: C }));
    g.append(s("polygon", { points: "14.3,12.4 15.2,4.8 19.3,9.4", fill: C }), s("polygon", { points: "25.7,12.4 24.8,4.8 20.7,9.4", fill: C }));
    g.append(s("polygon", { points: "15.6,10.6 16,6.8 18,9.2", fill: "#c78e96" }), s("polygon", { points: "24.4,10.6 24,6.8 22,9.2", fill: "#c78e96" }));
    g.append(s("ellipse", { cx: 17.6, cy: 14.2, rx: 1, ry: 1.4, fill: "#e2cf55" }), s("ellipse", { cx: 22.4, cy: 14.2, rx: 1, ry: 1.4, fill: "#e2cf55" }));
    g.append(s("polygon", { points: "19.1,16.8 20.9,16.8 20,17.9", fill: "#d99aa3" }));
    for (const [a, b] of [[[13, 17], [18.6, 17.6]], [[13.2, 19.2], [18.6, 18.2]], [[27, 17], [21.4, 17.6]], [[26.8, 19.2], [21.4, 18.2]]])
      g.append(s("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: L, "stroke-width": 0.4 }));
    return g;
  },
  // a bird on a branch, a ship at sea (only in the stack of inputs on t-hard)
  bird: () => {
    const g = s("g");
    g.append(s("rect", { x: 0, y: 0, width: 40, height: 40, fill: "#bcd6e6" }));
    g.append(s("path", { d: "M2 31 L38 27", stroke: "#6b4a2b", "stroke-width": 2.4, "stroke-linecap": "round" }));
    g.append(s("ellipse", { cx: 19, cy: 22, rx: 8, ry: 5.5, fill: "#c0573a" }), s("circle", { cx: 27, cy: 16.5, r: 4, fill: "#c0573a" }));
    g.append(s("polygon", { points: "30.5,16 35,17 30.5,18.2", fill: "#e2b040" }), s("circle", { cx: 28.2, cy: 15.5, r: 0.8, fill: "#111" }));
    g.append(s("path", { d: "M11 21 L4 19 L8 24 Z", fill: "#8f3c27" }));
    return g;
  },
  ship: () => {
    const g = s("g");
    g.append(s("rect", { x: 0, y: 0, width: 40, height: 40, fill: "#c9dbe9" }), s("rect", { x: 0, y: 26, width: 40, height: 14, fill: "#3f6f95" }));
    g.append(s("path", { d: "M5 24 L35 24 L31 30 L9 30 Z", fill: "#e9e7e1" }), s("rect", { x: 14, y: 17, width: 12, height: 7, fill: "#e9e7e1" }), s("rect", { x: 18, y: 11, width: 3, height: 6, fill: "#c8352f" }));
    return g;
  },
};
// a picture tile of side `size` with its top-left corner at (x, y); `on` gives it an orange frame
function pic(svg, id, x, y, size, on = false) {
  const k = `v2i-clip-${uid++}`, sc = size / 40;
  svg.append(s("defs", {}, s("clipPath", { id: k }, s("rect", { x: 0, y: 0, width: 40, height: 40, rx: 4 }))));
  const g = s("g", { transform: `translate(${x},${y}) scale(${sc})`, class: "v2i-pic", "data-in": id });
  const inner = s("g", { "clip-path": `url(#${k})` }); inner.append(PIC[id]()); g.append(inner);
  g.append(s("rect", { x: 0, y: 0, width: 40, height: 40, rx: 4, class: "v2i-tile" + (on ? " on" : ""), "stroke-width": (on ? 2.6 : 1) / sc }));
  svg.append(g);
  return g;
}

// ------------------------------------------------------------------ shared bits
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const ease = u => u <= 0 ? 0 : u >= 1 ? 1 : u * u * (3 - 2 * u);
// smooth path through points (Catmull-Rom as cubic Béziers)
function smooth(P) {
  let d = `M${P[0][0].toFixed(1)},${P[0][1].toFixed(1)}`;
  for (let i = 0; i < P.length - 1; i++) {
    const p0 = P[Math.max(0, i - 1)], p1 = P[i], p2 = P[i + 1], p3 = P[Math.min(P.length - 1, i + 2)];
    const c1 = [p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6], c2 = [p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6];
    d += ` C${c1[0].toFixed(1)},${c1[1].toFixed(1)} ${c2[0].toFixed(1)},${c2[1].toFixed(1)} ${p2[0].toFixed(1)},${p2[1].toFixed(1)}`;
  }
  return d;
}
// light one column of a net() glyph (k < 0: none)
function lighter(N) {
  const ns = [...N.g.querySelectorAll(".v2-net-n")];
  return k => ns.forEach(n => n.classList.toggle("on", k >= 0 && Math.abs(+n.getAttribute("cx") - N.layer(k)) < 0.5));
}
// ------------------------------------------------------------------ idea 1: processed together
// Positions u in [-1, 1] (up is negative) at each of 8 layers. The three inputs enter far apart (the cat between
// the dogs); the dogs reach the same lump at layer 3 and stay; the cat visits that lump at layer 5 only.
const P1 = {
  dal:  [-0.78, -0.58, -0.40, -0.34, -0.30, -0.34, -0.40, -0.46],
  dach: [0.50, 0.12, -0.25, -0.20, -0.16, -0.20, -0.26, -0.32],
  cat:  [-0.12, 0.42, 0.42, 0.14, -0.09, 0.24, 0.44, 0.52],
};
const MEET = 4;                                   // the one layer at which the cat shares the dogs' lump
// other inputs: bundles round the three paths, and one more group that keeps to itself
const BUNDLES = [
  { c: P1.dal, n: 4, sp: 0.045 }, { c: P1.dach, n: 4, sp: 0.045 }, { c: P1.cat, n: 4, sp: 0.045 },
  { c: [0.88, 0.86, 0.84, 0.82, 0.80, 0.80, 0.82, 0.85], n: 5, sp: 0.045 },
];
function crowdPaths(seed) {
  const R = rng(seed), out = [];
  for (const b of BUNDLES) for (let i = 0; i < b.n; i++) {
    const o = (i / (b.n - 1) - 0.5) * 2 * b.sp; let w = 0;
    out.push(b.c.map((v, k) => { w = 0.5 * w + (R() - 0.5) * b.sp * 0.6; return clamp(v + o * (0.8 + 0.2 * Math.sin(k + i)) + w, -0.97, 0.97); }));
  }
  return out;
}
// the lumps at one layer: sort the values, split where the gap is large
function lumpsAt(vals, gap) {
  const v = vals.map((u, i) => [u, i]).sort((a, b) => a[0] - b[0]), out = [[v[0]]];
  for (let i = 1; i < v.length; i++) { if (v[i][0] - v[i - 1][0] > gap) out.push([]); out[out.length - 1].push(v[i]); }
  return out.map(g => ({ lo: g[0][0], hi: g[g.length - 1][0], ids: g.map(x => x[1]) }));
}
function ideaPaths(body) {
  const W = 960, H = 404, L = 8, X0 = 250, X1 = 760;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "v2i v2i-paths", role: "img", "aria-label": "Two dogs and a cat enter one network at separate places; the dogs end up in the same lump at every later layer, the cat at one layer only" });
  const N = net(svg, { x: X0, y: 36, w: X1 - X0, h: 38, layers: L, nodes: [3, 5, 6, 6, 5, 5, 4, 2], r: 3, labels: { input: "input", output: "output" } });
  const light = lighter(N), lx = N.layer;
  const PT = 82, PB = 350, py = u => (PT + PB) / 2 + u * (PB - PT) / 2;
  const guides = s("g", { class: "v2i-guides" });
  for (let k = 0; k < L; k++) guides.append(s("line", { x1: lx(k), y1: 54, x2: lx(k), y2: PB + 14 }));
  svg.append(guides);
  // everything revealed layer by layer sits under one clip
  const cid = `v2i-reveal-${uid++}`, clipR = s("rect", { x: 0, y: 0, width: W, height: H });
  svg.append(s("defs", {}, s("clipPath", { id: cid }, clipR)));
  const live = s("g", { "clip-path": `url(#${cid})` }); svg.append(live);
  const crowd = crowdPaths(5), all = [...crowd, P1.dal, P1.dach, P1.cat], iDal = crowd.length, iDach = iDal + 1;
  for (let k = 0; k < L; k++) for (const l of lumpsAt(all.map(p => p[k]), 0.12)) {
    const on = l.ids.includes(iDal) && l.ids.includes(iDach), y0 = py(l.lo) - 11, y1 = py(l.hi) + 11;
    live.append(s("rect", { x: lx(k) - 12, y: y0, width: 24, height: y1 - y0, rx: 12, class: "v2i-lump" + (on ? " on" : "") }));
  }
  crowd.forEach(p => {
    live.append(s("path", { d: smooth(p.map((u, k) => [lx(k), py(u)])), class: "v2i-crowd" }));
    p.forEach((u, k) => live.append(s("circle", { cx: lx(k), cy: py(u), r: 2.4, class: "v2i-cdot" })));
  });
  const PP = Object.fromEntries(Object.entries(P1).map(([id, u]) => [id, u.map((v, k) => [lx(k), py(v)])]));
  for (const [id, c] of [["cat", CAT], ["dal", DOG], ["dach", DOG]]) {
    live.append(s("path", { d: smooth(PP[id]), class: "v2i-path", stroke: cls(c) }));
    PP[id].forEach(([x, y]) => live.append(s("circle", { cx: x, cy: y, r: 4.6, fill: cls(c), class: "v2i-dot" })));
  }
  // pictures at the left, each at the height where its input enters
  const TS = 54, TX = 120;
  for (const [id, c] of [["dal", DOG], ["cat", CAT], ["dach", DOG]]) {
    const [x0, y0] = PP[id][0], ty = y0 - TS / 2;
    svg.append(s("path", { d: `M${TX + TS + 4},${y0} H${x0 - 8}`, class: "v2i-lead", stroke: cls(c) }));
    pic(svg, id, TX, ty, TS);
  }
  // the cat in the dogs' lump at one layer
  const ann = s("g", { class: "v2i-fade" }), [mx, my] = PP.cat[MEET];
  ann.append(s("circle", { cx: mx, cy: my, r: 10, class: "v2i-ring" }));
  ann.append(s("line", { x1: mx, y1: my + 11, x2: mx, y2: PB + 22, class: "v2i-ring" }));
  ann.append(tx(mx, PB + 44, "v2i-lab-m", "same lump at one layer", "middle"));
  svg.append(ann);
  // the verdicts at the right
  const RX = X1 + 30, right = s("g", { class: "v2i-fade" }), yd = (PP.dal[L - 1][1] + PP.dach[L - 1][1]) / 2;
  right.append(tx(RX, yd - 2, "v2i-lab v2i-acc", "similar"), tx(RX, yd + 20, "v2i-lab-m", "processed together"));
  right.append(tx(RX, PP.cat[L - 1][1] + 6, "v2i-lab", "not similar"));
  svg.append(right);
  body.replaceChildren(svg);
  // one slow pass revealing the layers left to right, then a long rest on the whole picture
  cycle(svg, u => {
    const v = u * (L - 1);
    clipR.setAttribute("width", lx(0) - 30 + (lx(L - 1) - lx(0) + 46) * u);
    light(u > 0 && u < 1 ? Math.round(v) : -1);
    ann.style.opacity = v >= MEET - 0.02 ? 1 : 0;
    right.style.opacity = u >= 0.995 ? 1 : 0;
  }, { dur: 8, hold: 7, lead: 1 });
}

// ------------------------------------------------------------------ t-hard: one point per input, a cloud at every layer
// cartoon clouds: a state = one spec per class [cx, cy, sx, sy, angle] (unit coordinates, y up); each point keeps
// its own normal draw, so the same input can be followed from panel to panel
const gauss = R => { const u = Math.max(1e-9, R()), v = R(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
const makeZ = (n, seed) => { const R = rng(seed); return [0, 1, 2, 3].map(() => Array.from({ length: n }, () => [clamp(gauss(R), -2.4, 2.4), clamp(gauss(R), -2.4, 2.4)])); };
const pts = (state, Z) => Z.map((zc, c) => zc.map(([a, b]) => {
  const [cx, cy, sx, sy, t] = state[c], u = a * sx, v = b * sy;
  return [cx + u * Math.cos(t) - v * Math.sin(t), cy + u * Math.sin(t) + v * Math.cos(t)];
}));
const SA = [   // network A, at four of its ten layers
  [[-0.06, 0.04, 0.42, 0.34, 0.3], [0.05, 0.06, 0.42, 0.34, 0.3], [-0.03, -0.05, 0.42, 0.34, 0.3], [0.06, -0.03, 0.42, 0.34, 0.3]],
  [[-0.38, 0.14, 0.2, 0.12, 0.45], [-0.14, 0.04, 0.2, 0.12, 0.45], [0.14, -0.08, 0.2, 0.12, 0.45], [0.38, -0.2, 0.2, 0.12, 0.45]],
  [[-0.52, 0.22, 0.13, 0.1, 0.7], [-0.3, 0.46, 0.13, 0.1, 0.7], [0.32, -0.4, 0.13, 0.1, -0.4], [0.55, -0.16, 0.13, 0.1, -0.4]],
  [[-0.62, 0.22, 0.085, 0.08, 0], [-0.18, 0.62, 0.085, 0.08, 0], [0.26, -0.6, 0.085, 0.08, 0], [0.64, -0.12, 0.085, 0.08, 0]],
];
const SB = [   // network B, at three of its six layers, in its own coordinates
  [[-0.08, 0.02, 0.62, 0.16, -0.18], [0.07, 0.03, 0.62, 0.16, -0.18], [-0.02, -0.03, 0.62, 0.16, -0.18], [0.04, -0.02, 0.62, 0.16, -0.18]],
  [[0.36, -0.3, 0.24, 0.09, 1.1], [0.5, 0.18, 0.24, 0.09, 1.45], [-0.46, 0.18, 0.24, 0.09, -0.35], [-0.3, -0.28, 0.24, 0.09, 0.25]],
  [[0.12, -0.56, 0.05, 0.15, 0.2], [0.66, 0.34, 0.05, 0.15, 0.45], [-0.62, 0.08, 0.05, 0.15, -0.1], [-0.12, 0.5, 0.05, 0.15, 0.05]],
];
const HARD_CLS = [CAT, DOG, 2, 3];               // cloud c is drawn in cls(HARD_CLS[c]); cloud 0 holds the cat
function cmpHard(body) {
  const still = body.closest("[data-opt]")?.dataset.opt === "static";
  const W = 960, H = 446, X0 = 214, X1 = 704, BW = 92, YA = 168, YB = 286;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "v2i v2i-hard", role: "img", "aria-label": "The same inputs through two networks of different shape; above a ResNet and below an MLP, the inputs' point clouds at a few layers; the two sets of clouds do not line up. Do they implement the same algorithm?" });
  const ar = `v2i-ar-${uid++}`; marker(svg, ar, "var(--mute)");
  // network A: a residual network, 10 blocks;  network B: a plain network, 6 wider layers
  const NA = resnet(svg, { x: X0, y: YA, w: X1 - X0, stages: [[4, 1], [3, 2], [3, 4]], h: 24 });
  const NB = net(svg, { x: X0 + 16, y: YB, w: X1 - X0 - 32, h: 46, layers: 6, nodes: [3, 5, 6, 6, 4, 2], r: 3.2 });
  const xA = NA.block, xB = NB.layer;
  svg.append(tx(X0, YA + 30, "v2i-name", "ResNet"), tx(X0, NB.top - 16, "v2i-name", "MLP"));
  // the inputs: a fanned stack, the cat in front
  const TS = 50, SX = 18, ids = ["ship", "bird", "dal", "cat"], off = TS * 0.16, SY = (YA + YB) / 2 - (TS + 3 * off) / 2 - 8;
  ids.forEach((id, i) => pic(svg, id, SX + i * off, SY + i * off, TS, id === "cat"));
  const sx1 = SX + 3 * off + TS, sy1 = SY + 3 * off + TS, scx = (SX + sx1) / 2, sym = (SY + sy1) / 2;
  svg.append(tx(scx, sy1 + 24, "v2i-lab-m", "same inputs", "middle"));
  svg.append(s("path", { d: `M${sx1 + 6},${sym - 10} C${X0 - 70},${sym - 10} ${X0 - 70},${YA} ${X0 - 16},${YA}`, class: "v2i-arrow", "marker-end": `url(#${ar})` }));
  svg.append(s("path", { d: `M${sx1 + 6},${sym + 10} C${X0 - 70},${sym + 10} ${X0 - 70},${YB} ${X0 - 12},${YB}`, class: "v2i-arrow", "marker-end": `url(#${ar})` }));
  // the clouds: A's above A, B's below B, each tied to its layer by a hairline
  const ZA = makeZ(36, 11), ZB = makeZ(36, 29);
  const rows = [
    { at: xA, cols: [0, 3, 6, 9], states: SA, Z: ZA, top: 6, tie: k => [6 + BW + 3, YA - 9 - Math.max(5, 24 * Math.sqrt([1, 1, 1, 1, 2, 2, 2, 4, 4, 4][k] / 4))] },
    { at: xB, cols: [0, 2, 5], states: SB, Z: ZB, top: H - BW - 6, tie: k => [NB.bottom + 8, H - BW - 9] },
  ];
  // the traced input: the cat that sits lowest-left in A's first cloud
  const P0 = pts(SA[0], ZA)[0];
  let TR = 0; P0.forEach((p, i) => { if (p[0] + 1.2 * p[1] < P0[TR][0] + 1.2 * P0[TR][1]) TR = i; });
  const clouds = [];
  for (const R of rows) R.cols.forEach((k, j) => {
    const cx = R.at(k), x = cx - BW / 2, y = R.top, [t0, t1] = R.tie(k);
    svg.append(s("line", { x1: cx, y1: t0, x2: cx, y2: t1, class: "v2i-drop" }));
    svg.append(s("rect", { x, y, width: BW, height: BW, class: "v2-plot" }));
    const map = ([u, v]) => [cx + u * BW / 2 * 0.88, y + BW / 2 - v * BW / 2 * 0.88], P = pts(R.states[j], R.Z), k2 = `v2i-pc-${uid++}`;
    svg.append(s("defs", {}, s("clipPath", { id: k2 }, s("rect", { x: x + 1, y: y + 1, width: BW - 2, height: BW - 2, rx: 5 }))));
    const g = s("g", { "clip-path": `url(#${k2})`, class: "v2i-cloud" });
    P.forEach((pc, c) => pc.forEach((p, i) => { if (c || i !== TR) { const [X, Y] = map(p); g.append(s("circle", { cx: X.toFixed(1), cy: Y.toFixed(1), r: 2.4, fill: cls(HARD_CLS[c]), class: "v2i-hdot" })); } }));
    const [rx, ry] = map(P[0][TR]);
    g.append(s("circle", { cx: rx, cy: ry, r: 3.6, fill: cls(CAT), class: "v2i-tdot" }), s("circle", { cx: rx, cy: ry, r: 8, class: "v2i-tring" }));
    svg.append(g);
    clouds.push({ g, f: (cx - X0) / (X1 - X0) });
  });
  // the question, with an arrow to each network
  const QX = 790, ym = (YA + YB) / 2;
  svg.append(tx(QX, ym - 6, "v2i-q", "Do they implement"), tx(QX, ym + 20, "v2i-q", "the same \u201calgorithm\u201d?"));
  svg.append(s("path", { d: `M${QX + 40},${ym - 28} C${QX + 40},${YA - 6} ${QX - 10},${YA - 18} ${X1 + 22},${YA - 14}`, class: "v2i-arrow", "marker-end": `url(#${ar})` }));
  svg.append(s("path", { d: `M${QX + 40},${ym + 34} C${QX + 40},${YB} ${QX - 10},${YB} ${X1 - 2},${YB}`, class: "v2i-arrow", "marker-end": `url(#${ar})` }));
  // the pass: 16 inputs (4 per class) ride through both networks, mixed at the input, sorted by class at the output
  // (in a different order in each network); a cloud lights as they reach its layer
  const pass = s("g", { class: "v2i-pass" }), R = rng(3), riders = [];
  const ORD = [[0, 1, 2, 3], [2, 0, 3, 1]];
  [[X0, X1, YA - 1, 11], [X0 + 16, X1 - 16, YB, 20]].forEach(([a, b, y, half], q) => {
    for (let c = 0; c < 4; c++) for (let j = 0; j < 4; j++) {
      const dot = s("circle", { r: 3.2, fill: cls(HARD_CLS[c]), class: "v2i-rider" }); pass.append(dot);
      riders.push({ dot, a, b, y, mix: (R() * 2 - 1) * half * 0.8, sorted: (ORD[q].indexOf(c) / 1.5 - 1) * half * 0.85 + (j - 1.5) * 1.4, dx: (R() - 0.5) * 16 });
    }
  });
  svg.append(pass);
  const lightA = (() => { const bs = [...NA.g.querySelectorAll(".v2-net-b")]; return k => bs.forEach((r, i) => r.classList.toggle("on", i === k)); })();
  const lightB = lighter(NB);
  body.replaceChildren(svg);
  const frame = u => {
    clouds.forEach(C => { C.g.style.opacity = 0.14 + 0.86 * ease((u - C.f + 0.03) / 0.07); });
    const live = u > 0.002 && u < 0.998, sm = ease((u - 0.1) / 0.8);
    pass.style.opacity = live ? Math.min(1, u / 0.03, (1 - u) / 0.05) : 0;
    riders.forEach(r => { r.dot.setAttribute("cx", (r.a + (r.b - r.a) * u + r.dx * (1 - u)).toFixed(1)); r.dot.setAttribute("cy", (r.y + r.mix + (r.sorted - r.mix) * sm).toFixed(1)); });
    lightA(live ? Math.round(u * 10 - 0.5) : -1);
    lightB(live ? Math.round(u * 5) : -1);
  };
  if (still) frame(1); else cycle(svg, frame, { dur: 8, hold: 6, lead: 1.2 });
}

// ------------------------------------------------------------------ idea 2: lumping diagrams for three networks
// A plan: [depth where the phase starts, groups of strands]. The strands are four groups of inputs.
const PLAN_A = [[0, [[0, 1, 2, 3]]], [0.36, [[0, 1], [2, 3]]], [0.68, [[0], [1], [2], [3]]]];
const PLAN_B = [[0, PLAN_A[0][1]], [0.46, PLAN_A[1][1]], [0.78, PLAN_A[2][1]]];
const PLAN_C = [[0, [[0, 1, 2, 3]]], [0.30, [[0, 2], [1, 3]]], [0.62, [[0], [1], [2], [3]]]];
const STRAND = [3, 0, 6, 2];                     // strand c is drawn in cls(STRAND[c])
function ideaNets(body) {
  const W = 960, H = 418, X0 = 214, X1 = 694, RH = 128, T = 34;   // T: half the width of a split
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "v2i v2i-nets", role: "img", "aria-label": "Three networks as lumping diagrams: A and B split four groups in the same order, C in a different order, all end in the same four outputs" });
  const rows = [
    { name: "network A", top: 34, plan: PLAN_A, order: [[0, 1, 2, 3]], L: 9, glyph: (y) => resnet(svg, { x: 6, y: y + 8, w: 140, stages: [[3, 1], [3, 2], [3, 4]], h: 22, pitch: 140 / 9 }) },
    { name: "network B", top: 34 + RH, plan: PLAN_B, order: [[3, 2, 1, 0]], L: 5, glyph: (y) => net(svg, { x: 10, y, w: 110, h: 44, layers: 5, nodes: [3, 5, 6, 4, 2], r: 2.6 }) },
    { name: "network C", top: 34 + 2 * RH, plan: PLAN_C, order: [[0, 1, 2, 3], [0, 2, 1, 3], [0, 1, 2, 3]], L: 6, diff: true, glyph: (y) => resnet(svg, { x: 6, y, w: 140, stages: [[2, 1], [2, 2], [2, 4]], h: 22, skip: false, pitch: 140 / 9 }) },
  ];
  const xd = u => X0 + (X1 - X0) * u;
  svg.append(tx(X0, 12, "v2i-lab-m", "input"), tx(X1 + 8, 12, "v2i-lab-m", "output", "end"));
  const mids = [];
  rows.forEach((R, ri) => {
    const yc = R.top + 52; mids.push(yc);
    // the figurine
    svg.append(tx(0, R.top + 30, "v2i-name", R.name));
    R.glyph(R.top + 72);
    // strand heights in each phase: groups stacked in this network's own order
    const ord = pi => R.order[Math.min(pi, R.order.length - 1)];
    const phases = R.plan.map(([, groups], pi) => {
      const o = ord(pi), gs = groups.map(g => [...g].sort((a, b) => o.indexOf(a) - o.indexOf(b))).sort((a, b) => o.indexOf(a[0]) - o.indexOf(b[0]));
      const gin = 9, gout = gs.length === 4 ? 20 : 26, tot = gs.reduce((a, g) => a + (g.length - 1) * gin, 0) + (gs.length - 1) * gout;
      const Y = {}; let y = yc - tot / 2;
      gs.forEach(g => { g.forEach((c, ci) => { Y[c] = y; if (ci < g.length - 1) y += gin; }); y += gout; });
      return { Y, gs };
    });
    const span = pi => [xd(R.plan[pi][0]) + (pi ? T : 0), pi + 1 < R.plan.length ? xd(R.plan[pi + 1][0]) - T : X1];
    // depth ticks: this network's layers;  the diagram's own box
    const by = R.top + 100;
    svg.append(s("rect", { x: X0 - 14, y: R.top - 14, width: X1 - X0 + 28, height: by - R.top + 23, class: "v2-plot" }));
    svg.append(s("line", { x1: X0, y1: by, x2: X1, y2: by, class: "v2i-base" }));
    for (let k = 0; k < R.L; k++) svg.append(s("line", { x1: xd(k / (R.L - 1)), y1: by - 4, x2: xd(k / (R.L - 1)), y2: by + 4, class: "v2i-tick2" }));
    // lumps
    R.plan.forEach((_, pi) => {
      const [xa, xb] = span(pi), on = R.diff && pi === 1;
      for (const g of phases[pi].gs) {
        const ys = g.map(c => phases[pi].Y[c]), y0 = Math.min(...ys) - 8, y1 = Math.max(...ys) + 8;
        svg.append(s("rect", { x: xa, y: y0, width: xb - xa, height: y1 - y0, rx: (y1 - y0) / 2, class: "v2i-lump" + (on ? " on" : "") }));
      }
    });
    // strands
    for (const c of [0, 1, 2, 3]) {
      const P = [];
      R.plan.forEach((_, pi) => { const [xa, xb] = span(pi), y = phases[pi].Y[c]; P.push([xa, y], [xb, y]); });
      let d = `M${P[0][0]},${P[0][1]}`;
      for (let i = 1; i < P.length; i++) { const [xa, ya] = P[i - 1], [xb, yb] = P[i]; d += ya === yb ? ` L${xb},${yb}` : ` C${(xa + xb) / 2},${ya} ${(xa + xb) / 2},${yb} ${xb},${yb}`; }
      svg.append(s("path", { d, class: "v2i-strand", stroke: cls(STRAND[c]) }));
    }
    // the split points, numbered
    for (let pi = 1; pi < R.plan.length; pi++) {
      const x = xd(R.plan[pi][0]) - T, gs = phases[pi - 1].gs;
      for (const g of gs) if (g.length > 1) {
        const y = g.reduce((a, c) => a + phases[pi - 1].Y[c], 0) / g.length;
        svg.append(s("circle", { cx: x, cy: y, r: 4.2, class: "v2i-split" + (R.diff ? " on" : "") }));
      }
      const top = Math.min(...Object.values(phases[pi - 1].Y)) - 22;
      svg.append(s("circle", { cx: x, cy: top - 5, r: 10, class: "v2i-num" + (R.diff ? " on" : "") }), tx(x, top, "v2i-numt" + (R.diff ? " v2i-acc" : ""), String(pi), "middle"));
    }
  });
  // the two relations at the right
  const RX = X1 + 54, yAB = (mids[0] + mids[1]) / 2, yBC = (mids[1] + mids[2]) / 2;
  svg.append(s("path", { d: `M${RX - 20},${mids[0]} h10 V${mids[1] - 6} h-10`, class: "v2i-brace" }));
  svg.append(tx(RX, yAB + 12, "v2i-rel", "="), tx(RX + 40, yAB - 2, "v2i-lab", "same \u201calgorithm\u201d"), tx(RX + 40, yAB + 20, "v2i-lab-m", "different coordinates"));
  svg.append(s("path", { d: `M${RX - 20},${mids[1] + 6} h10 V${mids[2]} h-10`, class: "v2i-brace on" }));
  svg.append(tx(RX, yBC + 12, "v2i-rel v2i-acc", "≠"), tx(RX + 40, yBC - 2, "v2i-lab v2i-acc", "different \u201calgorithm\u201d"), tx(RX + 40, yBC + 20, "v2i-lab-m", "same outputs"));
  body.replaceChildren(svg);
}

// ------------------------------------------------------------------ t-compare: each network's PCA, then its own SLaTE embedding
// Data: assets/primer/toys.json `net2` (site/primer/make_toys.py net2()): at the 4 shared depths, both networks' PCA
// pictures (network 2's turned onto network 1's per layer) and both networks' coupled embeddings (network 2's turned
// onto network 1's by one rotation for all layers). For display only, each depth's PCA pair is turned by one more
// rotation onto the depth before, so the PCA panels move smoothly (PCA fixes its axes only up to a turn or flip);
// positions between the 4 depths are interpolated.
let toys;
const loadToys = () => (toys ??= fetch("assets/primer/toys.json").then(r => { if (!r.ok) throw new Error(`toys.json: HTTP ${r.status}`); return r.json(); }));
// the turn (or turn and flip) of Y that best matches T (2-D orthogonal Procrustes), applied to each of `sets`
function turnOnto(T, Y, sets) {
  const best = flip => { let a = 0, b = 0; Y.forEach(([y0, y1], i) => { const z1 = flip ? -y1 : y1, [t0, t1] = T[i]; a += t0 * y0 + t1 * z1; b += t1 * y0 - t0 * z1; }); return { flip, th: Math.atan2(b, a), sc: Math.hypot(a, b) }; };
  const r0 = best(false), r1 = best(true), { flip, th } = r1.sc > r0.sc ? r1 : r0, c = Math.cos(th), sn = Math.sin(th);
  return sets.map(P => P.map(([y0, y1]) => { const z1 = flip ? -y1 : y1; return [y0 * c - z1 * sn, y0 * sn + z1 * c]; }));
}
async function cmpOverlay(body) {
  const D = await loadToys(), T = D.net2, G = D.net.groups, K = T.L, n = G.length;
  // PCA pairs, each depth turned onto the one before (the same turn for both networks keeps them matched)
  const pca = [[T.pca1[0], T.pca2[0]]];
  for (let k = 1; k < K; k++) pca.push(turnOnto(pca[k - 1][0], T.pca1[k], [T.pca1[k], T.pca2[k]]));
  const PANEL = [[k => pca[k][0], k => T.slate1[k]], [k => pca[k][1], k => T.slate2[k]]];
  const W = 1200, H = 532, P = 222, gapR = 28, top0 = 40, PX = [508, 862], NX0 = 70, NW = 300;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "v2i v2i-ov", role: "img", "aria-label": "Two toy networks, one row each: the network, its PCA picture, and its own SLaTE embedding. The two PCA pictures differ; the two SLaTE embeddings agree. One player moves all four through depth." });
  const ar = `v2i-ar-${uid++}`; marker(svg, ar, "var(--ink-2)");
  svg.append(tx(PX[0] + P / 2, top0 - 14, "v2i-colh", "PCA", "middle"), tx(PX[1] + P / 2, top0 - 14, "v2i-colh", "SLaTE", "middle"));
  const nets = [], panels = [];
  [{ lab: "network 1", L: 10, nodes: [2, 4, 5, 6, 6, 5, 5, 4, 4, 3] }, { lab: "network 2", L: 4, nodes: [2, 6, 7, 3] }].forEach((R, q) => {
    const y = top0 + q * (P + gapR), ym = y + P / 2;
    svg.append(tx(NX0, ym - 44, "v2i-name2", R.lab));
    const N = net(svg, { x: NX0, y: ym + 6, w: NW, h: 44, layers: R.L, nodes: R.nodes, r: 3.4 });
    nets.push({ N, L: R.L, ns: [...N.g.querySelectorAll(".v2-net-n")] });
    svg.append(s("path", { d: `M${NX0 + NW + 22},${ym + 6}H${PX[0] - 18}`, class: "v2i-arrow2", "marker-end": `url(#${ar})` }));
    svg.append(s("path", { d: `M${PX[0] + P + 18},${ym}H${PX[1] - 18}`, class: "v2i-arrow2", "marker-end": `url(#${ar})` }));
    PANEL[q].forEach((get, c) => {
      const x = PX[c], amp = Math.max(...Array.from({ length: K }, (_, k) => Math.max(...get(k).flat().map(Math.abs)))) * 1.04;
      svg.append(s("rect", { x, y, width: P, height: P, class: "v2-plot" }));
      const cid = `v2i-ovc-${uid++}`, sc = (P / 2 - 12) / amp;
      svg.append(s("defs", {}, s("clipPath", { id: cid }, s("rect", { x: x + 1, y: y + 1, width: P - 2, height: P - 2, rx: 5 }))));
      const g = s("g", { "clip-path": `url(#${cid})` });
      const dots = G.map(c2 => { const d = s("circle", { r: 2.7, fill: cls(c2), class: "v2i-odot" }); g.append(d); return d; });
      svg.append(g);
      panels.push({ get, dots, cx: x + P / 2, cy: y + P / 2, sc });
    });
  });
  const smooth3 = f => f * f * (3 - 2 * f);
  function set(t) {                                   // t in [0, K-1]: depth, continuous
    t = Math.max(0, Math.min(K - 1, t));
    const k = Math.min(K - 2, Math.floor(t)), f = smooth3(Math.max(0, Math.min(1, t - k)));
    for (const Pn of panels) {
      const A = Pn.get(k), B = Pn.get(k + 1);
      for (let i = 0; i < n; i++) {
        const u = A[i][0] + (B[i][0] - A[i][0]) * f, v = A[i][1] + (B[i][1] - A[i][1]) * f;
        Pn.dots[i].setAttribute("cx", (Pn.cx + u * Pn.sc).toFixed(1)); Pn.dots[i].setAttribute("cy", (Pn.cy - v * Pn.sc).toFixed(1));
      }
    }
    // light each network's column nearest the current depth
    const tt = k + f;
    for (const R of nets) { const col = tt / (K - 1) * (R.L - 1), j = Math.round(col), on = Math.abs(col - j) < 0.3 ? j : -1;
      R.ns.forEach(c => c.classList.toggle("on", on >= 0 && Math.abs(+c.getAttribute("cx") - R.N.layer(on)) < 0.5)); }
  }
  body.replaceChildren(svg);
  // the player: Play glides from the first depth to the last (each layer-to-layer step eased) and rests there
  const bar = el("div", "v2i-ctl v2i-ctl-ov"), play = el("button", "pf-btn pf-play", "Play"), range = el("input", "pf-range");
  const lab = el("span", "v2i-deplab", "");
  play.type = "button"; Object.assign(range, { type: "range", min: 0, max: K - 1, step: 0.01, value: 0 }); range.setAttribute("aria-label", "depth");
  bar.append(play, range, lab); body.append(bar);
  let raf = 0;
  const show = t => { range.value = t; set(t); lab.textContent = `depth ${Math.round(t) + 1} of ${K}`; };
  const stop = () => { cancelAnimationFrame(raf); raf = 0; play.textContent = "Play"; };
  range.addEventListener("input", () => { stop(); show(+range.value); });
  play.addEventListener("click", () => {
    if (raf) return stop();
    const t0v = +range.value >= K - 1.001 ? 0 : +range.value, SEC = 2.2, start = performance.now();
    play.textContent = "Pause";
    const tick = now => { const t = Math.min(K - 1, t0v + Math.max(0, now - start) / 1000 / SEC); show(t); if (t < K - 1) raf = requestAnimationFrame(tick); else stop(); };
    raf = requestAnimationFrame(tick);
  });
  show(0);
}

export const V2IDEAS = { "idea-paths": ideaPaths, "cmp-hard": cmpHard, "idea-nets": ideaNets, "cmp-overlay": cmpOverlay };
