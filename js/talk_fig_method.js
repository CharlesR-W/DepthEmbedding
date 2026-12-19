// Talk tab: redesigned method figures. Each entry draws into <figure class="tfig" data-tfig="KEY"><div class="tfig-body"></div></figure>; talk.js calls fn(body, figure).
// method-overview: the whole method in one picture (also drawn small, as the method slides' corner map). compare-fit: depth matching, Procrustes, the image split.

import { stream, cls, CLASS_NOTE } from "./talk_fig_common.js";

const NS = "http://www.w3.org/2000/svg";
const s = (tag, attrs = {}, ...kids) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...kids); return e;
};
const rng = seed => () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };

// text with light maths markup: _[sub] and ^[sup], nestable, e.g. "h_[i]^[ℓ] ∈ ℝ^[d_[ℓ]]"
function rich(parent, str) {
  let i = 0;
  while (i < str.length) {
    const c = str[i];
    if ((c === "_" || c === "^") && str[i + 1] === "[") {
      let depth = 0, j = i + 1;
      for (; j < str.length; j++) { if (str[j] === "[") depth++; else if (str[j] === "]" && --depth === 0) break; }
      const t = s("tspan", { "baseline-shift": c === "_" ? "-22%" : "38%", "font-size": "76%" });
      rich(t, str.slice(i + 2, j)); parent.append(t);
      // reset the baseline for what follows
      i = j + 1;
    } else {
      let j = i; while (j < str.length && !((str[j] === "_" || str[j] === "^") && str[j + 1] === "[")) j++;
      parent.append(s("tspan", {}, str.slice(i, j))); i = j;
    }
  }
  return parent;
}
const tx = (x, y, cls, str, anchor = "middle") => rich(s("text", { x, y, class: cls, "text-anchor": anchor }), str);
const marker = (svg, id) => svg.append(s("defs", {}, s("marker", { id, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" }, s("path", { d: "M0,0 L10,5 L0,10 z", fill: "context-stroke" }))));
const arrow = (svg, d, id, cls = "tm-arrow") => svg.append(s("path", { d, class: cls, "marker-end": `url(#${id})` }));

// ------------------------------------------------------------------ the method in one picture (slide t-method) and its corner mini-map
// Columns: three layers of one network (the residual stream on top). Rows: the stages, numbered.
//   0 activations: one point cloud per layer        1 graph: nearest-neighbour graph per layer
//   2 spectral: each layer's own eigenvector coordinates (unrelated from layer to layer)
//   3 supra: the layer graphs joined, image to itself; one coordinate system, a trajectory per image
// drawOverview({ mini: false }) is the slide figure; drawOverview({ mini: true, stage: "graph" }) is the corner copy:
// no words, everything grey except the named stage's row.
export const OVERVIEW_STAGES = ["act", "graph", "spectral", "supra"];
const OV_TEXT = [
  ["Activations", ["one point per image at each layer", `(${CLASS_NOTE})`]],
  ["Similarity graph", ["each image joined to its nearest", "neighbours, at every layer"]],
  ["Spectral embedding", ["eigenvectors of one layer's graph", "Laplacian: coordinates for that layer"]],
  ["Supra-Laplacian", ["layer graphs joined, each image to itself", "at the next layer: one trajectory per image"]],
];
const OV_CLS = [0, 3, 6, 8], OV_N = 24, OV_STAR = 5, OV_TIES = [0, 2, 3, 5];   // ties drawn for one image per class
const OV_PTS = (() => {
  const R = rng(29), C = [[-0.62, -0.5], [0.62, -0.5], [-0.62, 0.52], [0.62, 0.52]];
  const base = [], jit = [];
  for (let i = 0; i < OV_N; i++) { base.push([1.7 * R() - 0.85, 1.7 * R() - 0.85]); jit.push([0.5 * (R() - 0.5), 0.42 * (R() - 0.5)]); }
  const at = a => base.map((b, i) => { const c = C[i % 4]; return [(1 - a) * b[0] + a * (c[0] + jit[i][0]), (1 - a) * b[1] + a * (c[1] + jit[i][1])]; });
  const rot = (P, t, flip = 1) => P.map(([x, y]) => [flip * (Math.cos(t) * x - Math.sin(t) * y), Math.sin(t) * x + Math.cos(t) * y]);
  const sep = [0.12, 0.55, 1];
  return {
    act: sep.map((a, l) => rot(at(a), [0.5, -0.7, 0.25][l]).map(([x, y]) => [x * [1, 0.8, 1.05][l], y * [0.8, 1, 0.9][l]])),
    spec: sep.map((a, l) => rot(at(Math.min(1, a + 0.2)), [2.4, 0.9, -2.0][l], [-1, 1, -1][l])),
    supra: sep.map(a => at(Math.min(1, a + 0.2))),
  };
})();

export function drawOverview({ mini = false, stage = null } = {}) {
  const W = 1510, RH = mini ? 96 : 126, GAP = mini ? 12 : 14, TOP = 108, PW = 290;
  const H = TOP + 4 * RH + 3 * GAP + 8, on = r => !mini || OVERVIEW_STAGES[r] === stage;
  const svg = s("svg", mini
    ? { viewBox: `405 4 1110 555`, class: "tov-svg tov-mini", "aria-hidden": "true" }
    : { viewBox: `0 0 ${W} ${H}`, class: "tov-svg", role: "img", "aria-label": "The method in four rows under a network drawn as a residual stream, read at layer 1, layer 2 and layer L. Row 0: the images' activations at each layer, a point cloud coloured by class. Row 1: each cloud becomes a nearest-neighbour graph. Row 2: the eigenvectors of each layer's graph Laplacian give that layer its own coordinates, oriented differently at every layer. Row 3: the layer graphs are joined, each image to itself at the next layer; the eigenvectors of the joined graph put every layer in one coordinate system, so each image traces a trajectory through depth." });
  const net = stream(svg, { x: 420, y: 64, w: 1000, blocks: 7, read: mini ? [] : [1, 4, 7], dim: mini, id: mini ? "tov-arm" : "tov-ar" });
  const X = [1, 4, 7].map(k => net.site(k)), rowY = r => TOP + r * (RH + GAP);
  const grey = "var(--mute-2)";
  // taps from the read sites down to the first row, and the layer names
  X.forEach((x, l) => {
    svg.append(s("path", { d: `M${x},${net.y + 8} V${TOP - 2}`, class: mini ? "tov-tap tov-off" : "tov-tap" }));
    if (mini) svg.append(s("circle", { cx: x, cy: net.y, r: 9, fill: grey }));
    else svg.append(tx(x + 12, net.y + 34, "tov-lay", ["layer 1", "layer 2", "layer L"][l], "start"));
  });
  if (!mini) svg.append(tx(406, net.y + 7, "tov-lay", "network", "end"));
  // the stage labels, joined by a line (top to bottom = the order of the method)
  const nx = mini ? 432 : 24;
  svg.append(s("line", { x1: nx, x2: nx, y1: rowY(0) + 30, y2: rowY(3) + 30, class: "tov-spine" }));
  OV_TEXT.forEach(([name, sub], r) => {
    const y = rowY(r) + 30, hot = mini && on(r);
    svg.append(s("circle", { cx: nx, cy: y, r: mini ? 20 : 19, class: hot ? "tov-num tov-hot" : "tov-num" }), tx(nx, y + (mini ? 10 : 7), hot ? "tov-numt tov-hot" : "tov-numt", String(r)));
    if (!mini) svg.append(tx(nx + 34, y + 9, "tov-name", name, "start"), ...sub.map((t, k) => tx(nx + 34, y + 42 + 26 * k, "tov-sub", t, "start")));
  });
  // one panel per row and layer
  // row 3 draws each layer as a sheet seen at an angle (a multilayer graph), so the ties between layers stay visible
  const SK = 34, SU = 58, map = (l, r, [u, v]) => r < 3 ? [X[l] + u * (PW / 2 - 18), rowY(r) + RH / 2 + v * (RH / 2 - 12)] : [X[l] + u * SU - v * SK, rowY(r) + RH / 2 + v * (RH / 2 - 12)];
  const P = (r, l) => (r < 2 ? OV_PTS.act : r === 2 ? OV_PTS.spec : OV_PTS.supra)[l].map(p => map(l, r, p));
  for (let r = 0; r < 4; r++) {
    const lit = on(r), g = s("g", { class: lit ? "tov-row" : "tov-row tov-off" });
    const pc = mini && lit ? "tov-panel tov-lit" : "tov-panel";
    if (r < 3) X.forEach(x => g.append(s("rect", { x: x - PW / 2, y: rowY(r), width: PW, height: RH, rx: 8, class: pc })));
    else X.forEach(x => { const t = rowY(r), b = t + RH, a = SU + 14, k = SK + 6; g.append(s("path", { d: `M${x - a + k},${t} L${x + a + k},${t} L${x + a - k},${b} L${x - a - k},${b} Z`, class: pc })); });
    g.append(tx((X[1] + X[2]) / 2, rowY(r) + (r < 3 ? RH / 2 + 10 : RH + 2), "tov-dots", "…"));
    // edges: nearest neighbours within a layer (row 1), the same image across layers (row 3)
    if (r === 1 || r === 3) X.forEach((_, l) => {
      const pts = P(r, l), E = new Set();
      pts.forEach((p, i) => pts.map((q, j) => [Math.hypot(p[0] - q[0], p[1] - q[1]), j]).filter(d => d[1] !== i).sort((a, b) => a[0] - b[0]).slice(0, 3).forEach(([, j]) => E.add(i < j ? `${i},${j}` : `${j},${i}`)));
      E.forEach(e => { const [i, j] = e.split(",").map(Number), star = lit && r === 1 && (i === OV_STAR || j === OV_STAR); g.append(s("line", { x1: pts[i][0], y1: pts[i][1], x2: pts[j][0], y2: pts[j][1], class: star ? "tov-edge tov-acc" : "tov-edge" })); });
    });
    if (r === 3) for (let l = 0; l < 2; l++) {
      const a = P(r, l), b = P(r, l + 1);
      a.forEach((p, i) => OV_TIES.includes(i) && g.append(s("line", { x1: p[0], y1: p[1], x2: b[i][0], y2: b[i][1], class: (lit && i === OV_STAR ? "tov-link tov-acc" : "tov-link") + (l ? " tov-gap" : ""), ...(lit && i !== OV_STAR ? { style: `stroke: ${cls(OV_CLS[i % 4])}` } : {}) })));
    }
    X.forEach((_, l) => P(r, l).forEach(([x, y], i) => {
      g.append(s("circle", { cx: x, cy: y, r: mini ? 7 : 6, class: "tov-pt", fill: lit ? cls(OV_CLS[i % 4]) : grey }));
      if (i === OV_STAR && lit) g.append(s("circle", { cx: x, cy: y, r: 11, class: "tov-ring" }));
    }));
    svg.append(g);
  }
  return svg;
}
function overview(body) { body.replaceChildren(drawOverview()); }

// ------------------------------------------------------------------ figure 2: matching depths, fitting Q, the image split
async function compareFit(body) {
  const W = 1540, H = 400;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", class: "tm-svg",
    "aria-label": "Three panels. (a) Dynamic time warping matches each of ResNet-20's 12 sites to a ResNet-56 site along a monotone path. (b) The two embeddings of the same images, before and after applying one orthogonal matrix Q. (c) The 2,000 images: 1,000 fit Q and 1,000 score the cosine similarity; the residual uses all 2,000." });
  marker(svg, "tf-ar");
  const meta = await fetch("assets/primer/views/depth-modes.json").then(r => r.json());
  const ref = meta.nets.find(n => n.id === meta.ref), tgt = meta.nets.find(n => n.id === "r56s0");

  // (a) depth matching
  svg.append(tx(0, 26, "tm-pt-h", "(a) Match depths (dynamic time warping)", "start"));
  const ax = 118, ay = 52, aw = 330, ah = 250;
  const n1 = ref.nsites, n2 = tgt.nsites;
  const X = v => ax + v / (n1 - 1) * aw, Y = v => ay + ah - v / (n2 - 1) * ah;
  svg.append(s("rect", { x: ax, y: ay, width: aw, height: ah, class: "tm-plotbg" }));
  svg.append(s("line", { x1: X(0), y1: Y(0), x2: X(n1 - 1), y2: Y(n2 - 1), class: "tm-diagref" }));
  const sites2 = ["stem", ...Array.from({ length: n2 - 3 }, (_, k) => `b${k + 1}`), "pool", "logits"];
  [0, 5, 10, 15, 20, 25, 29].forEach(v => svg.append(s("line", { x1: ax - 5, x2: ax, y1: Y(v), y2: Y(v), class: "tm-axis" }), tx(ax - 9, Y(v) + (v === 0 ? 2 : 7), "tm-s", v === 29 ? "logits" : sites2[v], "end")));
  [0, 3, 6, 9, 11].forEach(v => svg.append(s("line", { x1: X(v), x2: X(v), y1: ay + ah, y2: ay + ah + 5, class: "tm-axis" }), tx(v === 0 ? X(v) + 2 : X(v), ay + ah + 28, "tm-s", meta.sites[v], v === 0 ? "start" : "middle")));
  svg.append(tx(ax + aw / 2, ay + ah + 56, "tm-s", `ResNet-20 site ℓ (${n1} sites)`));
  const yl = tx(0, 0, "tm-s", `ResNet-56 site m (${n2} sites)`); yl.setAttribute("transform", `translate(${ax - 86} ${ay + ah / 2}) rotate(-90)`); svg.append(yl);
  const d = tgt.map.map((m, l) => `${l ? "L" : "M"}${X(l).toFixed(1)},${Y(m).toFixed(1)}`).join(" ");
  svg.append(s("path", { d, class: "tm-dtw" }));
  tgt.map.forEach((m, l) => svg.append(s("circle", { cx: X(l), cy: Y(m), r: 6, class: "tm-dtwpt" })));

  // (b) orthogonal Procrustes
  const bx = 560;
  svg.append(tx(bx, 26, "tm-pt-h", "(b) Fit one orthogonal matrix Q ∈ O(K) per network", "start"));
  const shape = [[-1.0, -0.55], [-0.6, -0.9], [-0.15, -0.35], [0.35, -0.75], [0.95, -0.15], [0.55, 0.4], [0.05, 0.85], [-0.55, 0.55]];
  const th = 2.2, rot = ([x, y]) => [Math.cos(th) * x - Math.sin(th) * y, -(Math.sin(th) * x + Math.cos(th) * y)]; // a rotation and a reflection
  const R = rng(3), Bpts = shape.map(p => rot(p)), Bfit = shape.map(([x, y]) => [x + 0.16 * (R() - 0.5), y + 0.16 * (R() - 0.5)]);
  const panel = (cx, cy, P, Q, label, sub) => {
    const k = 72, at = ([x, y]) => [cx + k * x, cy + k * y];
    svg.append(s("rect", { x: cx - 108, y: cy - 100, width: 216, height: 200, class: "tm-plotbg" }));
    P.forEach((p, i) => { const [x1, y1] = at(p), [x2, y2] = at(Q[i]); svg.append(s("line", { x1, y1, x2, y2, class: "tm-corr" })); });
    P.forEach(p => { const [x, y] = at(p); svg.append(s("circle", { cx: x, cy: y, r: 9, class: "tm-A" })); });
    Q.forEach(p => { const [x, y] = at(p); svg.append(s("rect", { x: x - 5, y: y - 5, width: 10, height: 10, class: "tm-B" })); });
    svg.append(tx(cx, cy + 126, "tm-t", label), tx(cx, cy + 152, "tm-s", sub));
  };
  panel(bx + 120, 150, shape, Bpts, "before", "Φ^[A]_[ℓ] (●) and Φ^[B]_[m] (■)");
  panel(bx + 450, 150, shape, Bfit, "after", "Φ^[A]_[ℓ] (●) and Φ^[B]_[m] Q (■)");
  arrow(svg, `M${bx + 236},150 H${bx + 334}`, "tf-ar", "tm-arrow");
  svg.append(tx(bx + 285, 136, "tm-op", "× Q"));
  svg.append(tx(bx + 285, 350, "tm-s", "Q = argmin ‖Φ^[A] − Φ^[B]Q‖_[F]  (orthogonal Procrustes)"));

  // (c) the image split
  const cx0 = 1170, cw = 366;
  svg.append(tx(cx0, 26, "tm-pt-h", "(c) Score", "start"));
  svg.append(tx(cx0, 76, "tm-t", "cosine similarity C_[ℓ] (K = 16)", "start"));
  svg.append(s("rect", { x: cx0, y: 90, width: cw / 2 - 2, height: 46, class: "tm-fitbar" }), s("rect", { x: cx0 + cw / 2 + 2, y: 90, width: cw / 2 - 2, height: 46, class: "tm-scorebar" }));
  svg.append(tx(cx0 + cw / 4, 120, "tm-bart", "1,000: fit Q"), tx(cx0 + 3 * cw / 4, 120, "tm-bart", "1,000: score C_[ℓ]"));
  svg.append(tx(cx0, 162, "tm-s", "Q fitted by least squares over all layers", "start"));
  svg.append(tx(cx0, 216, "tm-t", "residual R (K = 8)", "start"));
  svg.append(s("rect", { x: cx0, y: 230, width: cw, height: 46, class: "tm-fitbar" }));
  svg.append(tx(cx0 + cw / 2, 260, "tm-bart", "all 2,000: fit Q, compute R"));
  svg.append(tx(cx0, 316, "tm-s", "all N = 2,000 images build each", "start"), tx(cx0, 344, "tm-s", "network's embedding Φ", "start"));

  body.replaceChildren(svg);
}

export const METHOD = { "method-overview": overview, "compare-fit": compareFit };
