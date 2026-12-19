// Talk tab, round 6b: SEBA sets (slides t-seba, t-seba-build, t-seba-supra, t-seba-train, t-cm).
// One visual motif runs through all of them: a SET is a BAND along depth (or, through training, running DOWN the page),
// its thickness at a layer = the set's soft size there (sum of membership weights), filled by the class make-up of that
// weight (colour = class), with the set's most typical probe images beside it.
//   seba-intro  (t-seba)        cartoon, step 4 "Clustering": the joint embedding (one point per input per layer, Φ(x, ℓ))
//                               → k-means → clusters (dashed outlines; one orange; "= the optimal coarse-graining") →
//                               that cluster along depth: a band, thickness = its number of points at each layer, colour =
//                               class, born and dies, with typical images.
//   seba-build  (t-seba-build)  the two constructions: through depth (layers left to right, ties to the next layer) and
//                               through training (one layer, checkpoints running down, ties to the next checkpoint) → the
//                               same 𝓛 and k-means → clusters on inputs × layers / inputs × checkpoints. Inset: Coherent
//                               Modes (a bracket of layers → their walks averaged → clusters of inputs, constant over it).
//   seba-supra  (t-seba-supra)  data (round 8): one band per k-means cluster (k = 12) of the through-depth supra-Laplacian,
//                               each with a ring and four framed typical images beside it (early clusters left, late
//                               right), the scatter (rings in the cluster palette, not class colours) under a depth
//                               cursor, and the χ² chart under the scatter.
//   seba-train  (t-seba-train)  data: block 5 | block 9 with a divider, checkpoints running down, one Play / slider for
//                               both scatters; no χ².
//   cm-sets     (t-cm)          data: Coherent Modes, three brackets (stem – b5, b6 – logits, all layers): network +
//                               bracket tagged L̄, k = 10 clusters of inputs as tiles; a χ² chart under each column.
// Data: assets/talk/sets/ (format: its README.md). A missing file gives a quiet "result pending" state, never invented sets.
import { s, el, rng, tx, cls, SIGN, resnet } from "./talk_v2_common.js";

const SETS = "assets/talk/sets/";
const getJSON = u => fetch(u).then(r => r.ok ? r.json() : null).catch(() => null);
let spriteP = null;
const sprite = () => spriteP ??= getJSON(SETS + "sprite.json");

function defs(svg) {
  const m = (id, c) => s("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto" }, s("path", { d: "M0,1 L10,5 L0,9 z", class: c }));
  svg.append(s("defs", {}, m("st-ah", "st-ahead"), m("st-ahacc", "st-ahead-acc")));
}
const arrow = (x1, y1, x2, y2, c = "st-arrow") => s("line", { x1, y1, x2, y2, class: c, "marker-end": "url(#st-ah)" });
const box = (x, y, w, h) => s("rect", { x, y, width: w, height: h, rx: 8, class: "v2-plot" });
const quiet = (x, y, w, h, word = "result pending") => s("g", { class: "st-quiet" },
  s("rect", { x, y, width: w, height: h, rx: 8 }), tx(x + w / 2, y + h / 2 + 7, "st-quiet-t", word, "middle"));
const svgRoot = (W, H, label) => { const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "st-svg", role: "img", "aria-label": label }); defs(svg); return svg; };
const classIdx = (c, classes) => typeof c === "number" ? c : Math.max(0, (classes ?? []).indexOf(c));

// one probe image at (x, y), z wide, with a class-colour rim (tile i of sets/sprite.png)
function thumb(i, x, y, z, SP) {
  const t = SP.tile ?? 32, cols = SP.cols ?? 50, rows = SP.rows ?? 40, c = SP.labels?.[i] ?? 0;
  return s("g", { class: "st-thumb" },
    s("svg", { x, y, width: z, height: z, viewBox: `${(i % cols) * t} ${Math.floor(i / cols) * t} ${t} ${t}`, preserveAspectRatio: "none" },
      s("image", { href: SETS + "sprite.png", x: 0, y: 0, width: t * cols, height: t * rows, preserveAspectRatio: "none" })),
    s("rect", { x: x - 1.5, y: y - 1.5, width: z + 3, height: z + 3, rx: 2, class: "st-rim", stroke: cls(c) }));
}

// ---- the motif: one band. L slices at X(l); centre line cy(l); thickness th(l); classAt(l) = 10 fractions (sum 1).
//   Smooth between slices (cubic with horizontal tangents). Drawn into `parent` in its own coordinates, so a caller can
//   put it in a group with transform "matrix(0 1 1 0 0 0)" to make it run down the page.
function band(parent, L, X, cy, th, classAt) {
  const cut = Array.from({ length: L }, (_, l) => { const T = th(l), row = classAt(l) ?? Array(10).fill(0.1); let acc = -T / 2; return [acc, ...row.map(f => (acc += (f || 0) * T))]; });
  const curve = (fy, rev) => {
    const idx = [...Array(L).keys()]; if (rev) idx.reverse();
    let d = ""; idx.forEach((l, j) => {
      const x = X(l), y = cy(l) + fy(l);
      if (!j) d += `${rev ? "L" : "M"}${x},${y}`;
      else { const lp = idx[j - 1], xm = (X(lp) + x) / 2; d += ` C${xm},${cy(lp) + fy(lp)} ${xm},${y} ${x},${y}`; }
    });
    return d;
  };
  const g = s("g", { class: "st-band" });
  for (let c = 0; c < 10; c++) {
    let any = false; for (let l = 0; l < L; l++) if ((classAt(l)?.[c] ?? 0) * th(l) > 0.15) { any = true; break; }
    if (any) g.append(s("path", { d: curve(l => cut[l][c], false) + " " + curve(l => cut[l][c + 1], true) + " Z", fill: cls(c), class: "st-strat" }));
  }
  g.append(s("path", { d: curve(l => cut[l][0], false) + " " + curve(l => cut[l][10], true) + " Z", class: "st-edge" }));
  parent.append(g);
  return g;
}

// ================================================================== t-seba: clustering the joint embedding (cartoon)
// A cartoon world of 8 inputs × 8 layers = 64 points of the joint embedding, cut by k-means into 5 clusters (every point
// in exactly one). Cluster 0 (orange: horses and a deer) is born at layer 3 and dies after layer 7.
const NI = 8, NL = 8, ICLS = [0, 0, 7, 7, 4, 7, 1, 1];          // airplanes, horses + a deer, cars
const KC = (i, l) => {                                            // cluster of input i at layer l (0-based)
  if (i >= 6) return 3;                                           // cars: one cluster at every layer
  if (l <= 1 || (i === 2 && l === 2)) return 1;                   // early: everything else mixed
  if (i <= 1) return 2;                                           // airplanes from layer 3 on
  if (l === 7 || (i === 5 && l === 6)) return 4;                  // late
  return 0;                                                       // the cluster followed along depth
};
const KCEN = [[0.4, 0.36], [-0.52, -0.08], [-0.22, 0.56], [-0.02, -0.55], [0.58, -0.22]];
const KPTS = (() => {
  const r = rng(5), g = () => { let u = 0; for (let k = 0; k < 4; k++) u += r(); return (u - 2) * 0.62; }, out = [];
  for (let l = 0; l < NL; l++) for (let i = 0; i < NI; i++) { const k = KC(i, l), sp = k === 4 ? 0.24 : 0.4;
    let x, y, n = 0;                                              // resample until nearest its own centre (a k-means cell)
    do { x = KCEN[k][0] + g() * sp; y = KCEN[k][1] + g() * sp; n++; }
    while (n < 60 && (Math.abs(x) > 0.82 || Math.abs(y) > 0.82 || KCEN.some((c, j) => j !== k && Math.hypot(x - c[0], y - c[1]) < 1.15 * Math.hypot(x - KCEN[k][0], y - KCEN[k][1]))));
    out.push({ i, l, k, x, y }); }
  return out;
})();

function sebaIntro(body) {
  const W = 1500, H = 500, svg = svgRoot(W, H, "Cartoon, not data. Every input at every layer is one point of the joint embedding, with coordinates Phi(x, layer). k-means cuts all the points into k clusters, every point in exactly one; by the coarse-graining theorem these are the optimal coarse-graining. One cluster, followed along depth, is a band whose thickness at a layer is the number of its points at that layer (colour = class): it is born at layer 3 and dies after layer 7. Beside it, typical images of the cluster.");
  const Z = 300, TOP = 84, B1 = 40, B2 = 500, mid = TOP + Z / 2;
  const P = (x0, p) => [x0 + Z / 2 + p.x * Z * 0.52, TOP + Z / 2 - p.y * Z * 0.52];
  const dots = x0 => KPTS.forEach(p => { const [x, y] = P(x0, p); svg.append(s("circle", { cx: x, cy: y, r: 5, fill: cls(ICLS[p.i]), class: "st-in" })); });
  // ---- the joint embedding
  svg.append(tx(B1 + Z / 2, TOP - 26, "st-h", "joint embedding", "middle"), box(B1, TOP, Z, Z));
  dots(B1);
  svg.append(tx(B1 + Z / 2, TOP + Z + 38, "st-m", "Φ(x, ℓ) ∈ ℝ^{K}", "middle"), tx(B1 + Z / 2, TOP + Z + 68, "st-s", "one point = one input at one layer", "middle"));
  // ---- k-means
  svg.append(arrow(B1 + Z + 20, mid, B2 - 20, mid), tx((B1 + Z + B2) / 2, mid - 16, "st-t", "k-means", "middle"));
  // ---- the clusters
  svg.append(tx(B2 + Z / 2, TOP - 26, "st-h", "clusters", "middle"), box(B2, TOP, Z, Z));
  [1, 2, 3, 4, 0].forEach(k => svg.append(s("path", { d: blob(KPTS.filter(p => p.k === k).map(p => P(B2, p)), 11), class: "st-block" + (k === 0 ? " on" : "") })));
  dots(B2);
  svg.append(tx(B2 + Z / 2, TOP + Z + 38, "st-m", "C_{1}, …, C_{k}", "middle"), tx(B2 + Z / 2, TOP + Z + 68, "st-s", "= the optimal coarse-graining", "middle"));
  // ---- one cluster along depth
  const X4 = 960, P4 = 44, bX = l => X4 + l * P4, by = mid, sc = 30;
  const memb = l => KPTS.filter(p => p.l === l && p.k === 0), cnt = l => memb(l).length;
  const classAt = l => { const v = Array(10).fill(0), m = memb(l); m.forEach(p => v[ICLS[p.i]] += 1 / m.length); return v; };
  svg.append(arrow(B2 + Z + 20, mid, X4 - 30, mid), tx((B2 + Z + X4 - 10) / 2, mid - 16, "st-s", "count per layer", "middle"));
  svg.append(tx(X4 + (NL - 1) * P4 / 2, TOP - 26, "st-h", "one cluster along depth", "middle"));
  band(svg, NL, bX, () => by, l => cnt(l) * sc, classAt);
  const alive = [...Array(NL).keys()].filter(l => cnt(l) > 0), lb = alive[0], ld = alive.at(-1);
  const mk = (l, word, first) => { const x = bX(l) + (first ? -P4 * 0.5 : P4 * 0.5); svg.append(s("circle", { cx: x, cy: by, r: 4.5, class: "st-mark" }), tx(x, by - 92, "st-acc st-word", word, "middle"), s("line", { x1: x, y1: by - 84, x2: x, y2: by - 8, class: "st-markline" })); };
  mk(lb, "born", true); mk(ld, "dies", false);
  const ay = TOP + Z - 20;
  svg.append(s("line", { x1: bX(0), y1: ay, x2: bX(NL - 1), y2: ay, class: "st-axis" }));
  for (let l = 0; l < NL; l++) svg.append(s("line", { x1: bX(l), y1: ay - 4, x2: bX(l), y2: ay + 4, class: "st-axis" }));
  svg.append(tx(X4 + (NL - 1) * P4 / 2, ay + 26, "st-s", "layer →", "middle"));
  svg.append(tx(X4 + (NL - 1) * P4 / 2, TOP + Z + 38, "st-m", "thickness = # points at ℓ", "middle"), tx(X4 + (NL - 1) * P4 / 2, TOP + Z + 68, "st-s", "colour = class", "middle"));
  // typical images: filled from the probe sprite once it loads (horses and a deer, as in the cartoon cluster)
  const tz = 50, tx0 = X4 + (NL - 1) * P4 + 46;
  svg.append(tx(tx0, by - 44, "st-s st-sm", "typical images"));
  sprite().then(SP => { if (!SP) return; const pick = [7, 7, 4].map((c, j) => SP.labels.indexOf(c, j * 40)).filter(i => i >= 0); pick.forEach((im, j) => svg.append(thumb(im, tx0 + (j % 2) * (tz + 8), by - 28 + Math.floor(j / 2) * (tz + 8), tz, SP))); });
  body.replaceChildren(svg);
}
// a padded, rounded outline around a set of points (the clusters of t-seba)
const hull = pts => {
  const P = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1]), cr = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], up = [];
  for (const p of P) { while (lo.length > 1 && cr(lo.at(-2), lo.at(-1), p) <= 0) lo.pop(); lo.push(p); }
  for (const p of P.slice().reverse()) { while (up.length > 1 && cr(up.at(-2), up.at(-1), p) <= 0) up.pop(); up.push(p); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
};
const blob = (P, pad) => {
  if (P.length < 3) return "";
  const H = hull(P), c = [H.reduce((a, p) => a + p[0], 0) / H.length, H.reduce((a, p) => a + p[1], 0) / H.length];
  const Q = H.map(p => { const dx = p[0] - c[0], dy = p[1] - c[1], n = Math.hypot(dx, dy) || 1; return [p[0] + dx / n * pad, p[1] + dy / n * pad]; });
  const m = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  let d = `M${m(Q.at(-1), Q[0]).join(",")}`;
  Q.forEach((p, i) => { d += ` Q${p.join(",")} ${m(p, Q[(i + 1) % Q.length]).join(",")}`; });
  return d + " Z";
};

// ================================================================== t-seba-build: two constructions, one 𝓛, k-means (+ Coherent Modes)
function sebaBuild(body) {
  const W = 1500, H = 640, svg = svgRoot(W, H, "Two constructions, one method. Through depth: one trained ResNet-20, its layers as sheets from left to right, each input tied to itself at the next layer; the supra-Laplacian; k-means; clusters of (input, layer) pairs, which can be born and die along depth. Through training: one fixed layer of the same network, its training checkpoints as sheets running down the page, each input tied to itself at the next checkpoint; the same supra-Laplacian and the same k-means; clusters of (input, checkpoint) pairs. Inset, Coherent Modes: a chosen bracket of layers, their random walks averaged into one, clusters of inputs that are the same across the bracket.");
  const r = rng(7), NIn = 8, IC = [0, 0, 1, 1, 6, 6, 7, 7], grp = { 0: 0.12, 1: 0.37, 6: 0.63, 7: 0.88 }, HI = 2;
  const U = Array.from({ length: NIn }, () => [r(), r()]);
  const u = (i, f) => { const g = grp[IC[i]], st = Math.min(0.95, Math.max(0.05, g + (U[i][0] - .5) * 0.7)); return st * (1 - f) + (g + (U[i][0] - .5) * 0.07) * f; };
  const mat = (cx, cy, z) => {                       // the 𝓛 glyph: a block tridiagonal matrix
    const b = z / 5;
    svg.append(s("rect", { x: cx - z / 2, y: cy - z / 2, width: z, height: z, class: "st-mat" }));
    for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) if (Math.abs(i - j) <= 1) svg.append(s("rect", { x: cx - z / 2 + j * b + 1, y: cy - z / 2 + i * b + 1, width: b - 2, height: b - 2, class: i === j ? "st-matd" : "st-mato" }));
  };
  // a tiny cluster glyph from a to b (fractions of len), tapered at its ends (born / dies); vert: runs down the page
  const mini = (x, y, len, a, b, h, on, vert) => {
    const p = (q, d) => vert ? `${x + d},${y + q}` : `${x + q},${y + d}`;
    const A = a * len, B = b * len, k = 0.22 * (B - A);
    svg.append(s("path", { d: `M${p(A, 0)} C${p(A + k, -h)} ${p(B - k, -h)} ${p(B, 0)} C${p(B - k, h)} ${p(A + k, h)} ${p(A, 0)} Z`, class: "st-mini" + (on ? " on" : "") }));
  };
  const dots = (pos, n) => {
    for (let i = 0; i < NIn; i++) for (let q = 0; q + 1 < n; q++) { const a = pos(q, i), b = pos(q + 1, i); svg.append(s("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: "st-tie" + (i === HI ? " on" : "") })); }
    for (let i = 0; i < NIn; i++) for (let q = 0; q < n; q++) { const [x, y] = pos(q, i); svg.append(s("circle", { cx: x, cy: y, r: i === HI ? 5 : 4, fill: cls(IC[i]), class: "st-sdot" + (i === HI ? " on" : "") })); }
  };
  const lab = 24, LX = 700, BX = 836;
  // ---------------- row A: through depth (layers left to right)
  const yA = 160;
  svg.append(tx(lab, yA - 12, "st-h", "through depth"), tx(lab, yA + 18, "st-s", "layers →"));
  const nS = 5, SX = q => 250 + q * 66, SW = 36, SK = 20, SH = 118, SY = yA - SH / 2 - SK / 2;
  resnet(svg, { x: SX(0) - 8, y: SY - 22, w: SX(nS - 1) + SW - SX(0) + 16, stages: [[2, 1], [2, 2], [2, 4]], h: 16 });
  const posA = (q, i) => { const v = 0.1 + 0.8 * u(i, q / (nS - 1)), w = 0.2 + 0.6 * U[i][1]; return [SX(q) + SW * w, SY + SK * (1 - w) + SH * v]; };
  for (let q = 0; q < nS; q++) svg.append(s("path", { d: `M${SX(q)},${SY + SK}L${SX(q) + SW},${SY}V${SY + SH}L${SX(q)},${SY + SK + SH}Z`, class: "st-sheet" }));
  dots(posA, nS);
  svg.append(tx(SX(0) + SW / 2, SY + SH + SK + 24, "st-s st-sm", "layer 1", "middle"), tx(SX(nS - 1) + SW / 2, SY + SH + SK + 24, "st-s st-sm", "L", "middle"));
  svg.append(tx((SX(0) + SX(nS - 1) + SW) / 2, SY + SH + SK + 24, "st-s st-sm", "input — itself, next layer", "middle"));
  svg.append(arrow(SX(nS - 1) + SW + 16, yA, LX - 50, yA)); mat(LX, yA, 70);
  svg.append(tx(LX, yA + 62, "st-m", "𝓛", "middle"));
  svg.append(arrow(LX + 48, yA, BX - 12, yA), tx((LX + 48 + BX - 12) / 2, yA - 12, "st-s st-sm", "k-means", "middle"));
  const BL = 180, GX = BX + 28;
  mini(GX, yA - 34, BL, 0, 0.55, 10, false); mini(GX, yA, BL, 0.22, 0.82, 13, true); mini(GX, yA + 34, BL, 0.5, 1, 10, false);
  svg.append(tx(GX + 0.22 * BL - 8, yA + 6, "st-acc st-sm st-word", "born", "end"), tx(GX + 0.82 * BL + 8, yA + 6, "st-acc st-sm st-word", "dies", "start"));
  svg.append(tx(BX, yA - 74, "st-m", "C ⊂ inputs × layers"), tx(GX + BL / 2, yA + 74, "st-s st-sm", "layer →", "middle"));

  // ---------------- row B: through training (one layer; checkpoints run DOWN the page)
  const yB0 = 318;
  svg.append(s("line", { x1: 20, y1: yB0 - 26, x2: 1040, y2: yB0 - 26, class: "st-rule" }));
  svg.append(tx(lab, yB0 + 66, "st-h", "through training"), tx(lab, yB0 + 96, "st-s", "one layer,"), tx(lab, yB0 + 120, "st-s", "checkpoints ↓"));
  const nC = 4, CH = 24, CK = 20, CW = 256, CX = 250, CY = q => yB0 + 46 + q * 64;
  const netB = resnet(svg, { x: CX + 10, y: yB0 + 6, w: CW - 10, stages: [[2, 1], [2, 2], [2, 4]], h: 16, on: [3] });
  svg.append(s("line", { x1: netB.block(3), y1: yB0 + 10, x2: netB.block(3), y2: CY(0) - 4, class: "st-drop" }));
  const posB = (q, i) => { const v = 0.06 + 0.88 * u(i, q / (nC - 1)), w = 0.25 + 0.5 * U[i][1]; return [CX + CK * (1 - w) + CW * v, CY(q) + CH * w]; };
  for (let q = 0; q < nC; q++) svg.append(s("path", { d: `M${CX + CK},${CY(q)}H${CX + CK + CW}L${CX + CW},${CY(q) + CH}H${CX}Z`, class: "st-sheet" }));
  dots(posB, nC);
  const SL = CX + CK + CW + 14;
  svg.append(tx(SL, CY(0) + CH / 2 + 5, "st-s st-sm", "step 0"), tx(SL, CY(nC - 1) + CH / 2 + 5, "st-s st-sm", "end"));
  svg.append(arrow(SL + 16, CY(0) + CH + 12, SL + 16, CY(nC - 1) - 10));
  svg.append(tx(CX + (CK + CW) / 2, CY(nC - 1) + CH + 30, "st-s st-sm", "input — itself, next checkpoint", "middle"));
  const yB = (CY(0) + CY(nC - 1) + CH) / 2;
  svg.append(arrow(SL + 56, yB, LX - 50, yB)); mat(LX, yB, 70);
  svg.append(tx(LX, yB + 62, "st-m", "same 𝓛", "middle"));
  svg.append(arrow(LX + 48, yB, BX - 12, yB), tx((LX + 48 + BX - 12) / 2, yB - 12, "st-s st-sm", "k-means", "middle"));
  const VT = CY(0), VL = CY(nC - 1) + CH - VT;
  mini(BX + 16, VT, VL, 0, 0.6, 10, false, true); mini(BX + 52, VT, VL, 0.3, 1, 13, true, true); mini(BX + 88, VT, VL, 0.45, 1, 10, false, true);
  svg.append(tx(BX + 52 + 18, VT + 0.3 * VL + 4, "st-acc st-sm st-word", "born"));
  svg.append(tx(BX, VT - 30, "st-m", "C ⊂ inputs × checkpoints"), tx(BX + 120, VT + VL, "st-s st-sm", "step ↓"));

  // ---------------- inset: Coherent Modes (same sheets; a bracket; walks averaged; flat clusters)
  const IX = 1076, IW = W - IX - 10, ic = IX + IW / 2;
  svg.append(s("rect", { x: IX, y: 30, width: IW, height: H - 44, rx: 12, class: "st-inset" }));
  svg.append(tx(IX + 22, 70, "st-h", "Coherent Modes"), tx(IX + 22, 96, "st-s", "an aside, later"));
  const nG = 5, gp = 66, gw = 28, gk = 14, gh = 84, gx = k => ic - (nG - 1) * gp / 2 + k * gp - gw / 2, gy = 152, br = [1, 3];
  const sheet = (x, y, cl) => svg.append(s("path", { d: `M${x},${y + gk}L${x + gw},${y}V${y + gh}L${x},${y + gk + gh}Z`, class: "st-sheet" + (cl ? " " + cl : "") }));
  const posG = (x, y, k, i) => { const v = 0.12 + 0.76 * u(i, 0.25 + 0.15 * k), w = 0.2 + 0.6 * U[i][1]; return [x + gw * w, y + gk * (1 - w) + gh * v]; };
  for (let k = 0; k < nG; k++) {
    const inB = k >= br[0] && k <= br[1]; sheet(gx(k), gy, inB ? "" : "st-faint");
    for (let i = 0; i < NIn; i++) { const [x, y] = posG(gx(k), gy, k, i); svg.append(s("circle", { cx: x, cy: y, r: 3, fill: cls(IC[i]), class: "st-sdot" + (inB ? "" : " st-faint") })); }
  }
  const brk = (a, b, y) => svg.append(s("path", { d: `M${a},${y + 8} V${y} H${b} V${y + 8}`, class: "st-bracket" }));
  brk(gx(br[0]) - 8, gx(br[1]) + gw + 8, gy - 14);
  svg.append(tx(ic, gy + gh + gk + 26, "st-s st-sm", "a chosen bracket of layers", "middle"));
  svg.append(arrow(ic, gy + gh + gk + 38, ic, gy + gh + gk + 76));
  const ay = gy + gh + gk + 88, ax = ic - gw / 2 - 70;
  for (let k = br[0]; k <= br[1]; k++) sheet(ax + (k - br[0]) * 6, ay + (k - br[0]) * 3, "st-stack");
  for (let i = 0; i < NIn; i++) { const [x, y] = posG(ax + 6, ay + 3, 2, i); svg.append(s("circle", { cx: x, cy: y, r: 3.4, fill: cls(IC[i]), class: "st-sdot" })); }
  svg.append(tx(ax + gw + 34, ay + 28, "st-s", "their walks, averaged"), tx(ax + gw + 34, ay + 62, "st-m", "M̄ = mean_{ℓ} M_{ℓ}"));
  const fy = ay + gh + gk + 62;
  svg.append(arrow(ic, ay + gh + gk + 12, ic, fy - 40));
  const fa = gx(br[0]), fb = gx(br[1]) + gw;
  [[-22, 8, ""], [0, 10, "on"], [22, 7, ""]].forEach(([dy, h, c]) => svg.append(s("rect", { x: fa, y: fy + dy - h, width: fb - fa, height: 2 * h, rx: 3, class: "st-mini" + (c ? " " + c : "") })));
  brk(fa, fb, fy - 34);
  svg.append(tx(fb + 10, fy + 5, "st-word st-sm", "constant"), tx((fa + fb) / 2, fy + 52, "st-s st-sm", "layer →", "middle"));
  svg.append(tx(IX + 22, H - 34, "st-m", "C ⊂ inputs"), tx(IX + 140, H - 34, "st-acc st-s2", "inputs these layers treat alike"));
  body.replaceChildren(svg);
}

// ================================================================== data figures (round 7)
// Each figure is one "stage": a box with the figure's aspect ratio holding one SVG (viewBox W × H, 1:1 at 1920 × 1080 when
// presenting) and HTML pieces (scatter canvases, the slider) placed over reserved areas in the same coordinates.
// Colour: band strata and tile bars = class (--c-class-*); scatter rings, ring swatches, leaders and image frames = k-means
// cluster (--st-k0…11, a separate palette, always drawn as rings); orange = the thing pointed at (cursor, lit blocks, bracket).
const massOf = st => st.mass_by_slice ?? st.mass_profile ?? st.profile ?? [];
const classRows = st => st.class_by_slice ?? null;
const topOf = st => { const t = st.top; if (!t) return null; return t.find?.(q => q.slice === st.peak_slice) ?? t[0]; };
const centre = st => { const m = massOf(st); return m.reduce((a, v, l) => a + v * l, 0) / (m.reduce((a, v) => a + v, 0) || 1); };
const keepSets = doc => (doc.sets ?? []).filter(x => x.kept !== false).sort((a, b) => centre(a) - centre(b));
const gunzip = url => fetch(url).then(r => r.ok ? new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer() : null).then(b => b && new Uint8Array(b)).catch(() => null);
const REDUCED = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const kcol = k => `var(--st-k${k % 12})`;

function stage(body, W, H, label) {
  const st = el("div", "st-stage"); st.style.setProperty("--st-ar", String(W / H)); st.style.aspectRatio = `${W} / ${H}`;
  const svg = svgRoot(W, H, label); st.append(svg); body.replaceChildren(st);
  const place = (node, x, y, w, h) => { node.classList.add("st-ov"); Object.assign(node.style, { left: `${100 * x / W}%`, top: `${100 * y / H}%`, width: `${100 * w / W}%` }); if (h != null) node.style.height = `${100 * h / H}%`; st.append(node); return node; };
  return { st, svg, place };
}
// a probe image without a rim (the frame around a group says which cluster it is)
function img(i, x, y, z, SP) {
  const t = SP.tile ?? 32, cols = SP.cols ?? 50, rows = SP.rows ?? 40;
  return s("svg", { x, y, width: z, height: z, viewBox: `${(i % cols) * t} ${Math.floor(i / cols) * t} ${t} ${t}`, preserveAspectRatio: "none", class: "st-img" },
    s("image", { href: SETS + "sprite.png", x: 0, y: 0, width: t * cols, height: t * rows, preserveAspectRatio: "none" }));
}
// "○○○ colour = k-means cluster": the heading over every scatter
function kHead(svg, x, y, anchor = "start") {
  const g = s("g", {}), w = 3 * 17 + 10;
  const t = tx(x + (anchor === "start" ? w : 0), y, "st-khead", "colour = k-means cluster", anchor); g.append(t);
  const x0 = anchor === "start" ? x : x - 250 - w;
  [0, 7, 3].forEach((k, j) => g.append(s("circle", { cx: x0 + 8 + j * 17, cy: y - 7, r: 6, class: "st-kring", stroke: kcol(k) })));
  svg.append(g);
}

// ---- one clock (one Play button, one slider) driving any number of scatters
function makeClock(bar, { L, label, name, timing = { lead: 1, dur: 9, hold: 6 }, watch }) {
  const btn = el("button", "pf-btn pf-play", "Pause"), rg = el("input", "pf-range"), where = el("span", "st-where", "");
  Object.assign(rg, { type: "range", min: 0, max: L - 1, step: 0.01, value: 0 }); rg.setAttribute("aria-label", label); rg.setAttribute("data-scrub", "");
  btn.type = "button"; bar.classList.add("st-pbar"); bar.append(btn, rg, where);
  let t = 0, playing = !REDUCED(), clock = 0, last = null, vis = false;
  const fs = [], total = timing.lead + timing.dur + timing.hold;
  const C = { listen: f => { fs.push(f); f(t); }, setT, play, get t() { return t; } };
  function setT(v, from) { t = Math.max(0, Math.min(L - 1, v)); if (from !== "range") rg.value = t; where.textContent = name(Math.round(t)); fs.forEach(f => f(t)); }
  function play(on) { playing = on; btn.textContent = on ? "Pause" : "Play"; btn.setAttribute("aria-pressed", String(on));
    if (on) { if (t >= L - 1 - 1e-6) t = 0; clock = timing.lead + timing.dur * t / (L - 1); last = null; } }
  btn.addEventListener("click", () => play(!playing));
  rg.addEventListener("input", () => { play(false); setT(+rg.value, "range"); });
  new IntersectionObserver(es => es.forEach(e => vis = e.isIntersecting)).observe(watch);
  const tick = now => {
    if (vis && playing) { if (last != null) clock = (clock + Math.min(0.1, (now - last) / 1000)) % total; last = now;
      setT((L - 1) * Math.max(0, Math.min(1, (clock - timing.lead) / timing.dur))); } else last = null;
    requestAnimationFrame(tick);
  };
  play(playing); setT(playing ? 0 : L - 1); requestAnimationFrame(tick);
  return C;
}
// ---- one scatter canvas: the probe images in embedding coordinates 1 and 2, each a ring in its cluster's colour
// coords: uint8 [L][N][3], v -> (v / 127.5 - 1) * 4 (README); weights: uint8 [K][L][N], hard (0 or 255)
function makeScatter(cv) {
  let D = null, t = 0, col = null, word = "loading";
  const theme = () => { const cs = getComputedStyle(cv), v = n => cs.getPropertyValue(n).trim();
    return { k: Array.from({ length: 12 }, (_, i) => v(`--st-k${i}`) || "#888"), mute: v("--mute") || "#888" }; };
  addEventListener("themechange", () => { col = null; draw(); });
  new ResizeObserver(() => draw()).observe(cv);
  function load(d) {
    // d: {L, N, xy, w, K, rank: id -> colour index}
    D = d; const { L, N, K } = d;
    D.cl = new Int8Array(L * N).fill(-1);
    for (let l = 0; l < L; l++) for (let i = 0; i < N; i++) { let b = -1, bv = 127; for (let k = 0; k < K; k++) { const v = d.w[(k * L + l) * N + i]; if (v > bv) { bv = v; b = k; } } D.cl[l * N + i] = b < 0 ? -1 : d.rank[b] ?? -1; }
    D.R = Array.from({ length: L }, (_, l) => { const R = []; for (let i = 0; i < N; i++) { const q = (l * N + i) * 3; R.push(Math.abs(d.xy[q] / 127.5 - 1), Math.abs(d.xy[q + 1] / 127.5 - 1)); }
      R.sort((a, b) => a - b); return (R[Math.floor(R.length * 0.99)] || 1) * 1.08; });
    draw();
  }
  function draw(v) {
    if (v != null) t = v;
    const r = cv.getBoundingClientRect(), dpr = devicePixelRatio || 1; if (!r.width) return;
    const Wp = Math.round(r.width * dpr), Hp = Math.round(r.height * dpr); if (cv.width !== Wp || cv.height !== Hp) { cv.width = Wp; cv.height = Hp; }
    const c = cv.getContext("2d"); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, r.width, r.height);
    col ??= theme();
    if (!D) { c.fillStyle = col.mute; c.font = "500 17px sans-serif"; c.textAlign = "center"; c.fillText(word, r.width / 2, r.height / 2); return; }
    const a = Math.floor(t), b = Math.min(D.L - 1, a + 1), f = t - a, N = D.N, S = Math.min(r.width, r.height) / 2 - 8, cx = r.width / 2, cy = r.height / 2;
    const xy = (l, i, k) => D.xy[(l * N + i) * 3 + k] / 127.5 - 1, Rz = (1 - f) * D.R[a] + f * D.R[b], cl = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    const ln = Math.round(t), rad = Math.max(2.2, Math.min(3.4, r.width / 150));
    const paths = Array.from({ length: 13 }, () => new Path2D());
    for (let i = 0; i < N; i++) {
      const px = cl(cx + S * ((1 - f) * xy(a, i, 0) + f * xy(b, i, 0)) / Rz, 4, r.width - 4), py = cl(cy - S * ((1 - f) * xy(a, i, 1) + f * xy(b, i, 1)) / Rz, 4, r.height - 4);
      const k = D.cl[ln * N + i], p = paths[k < 0 ? 12 : k]; p.moveTo(px + rad, py); p.arc(px, py, rad, 0, 6.2832);
    }
    c.lineWidth = 1.4; c.globalAlpha = 0.85;
    paths.forEach((p, k) => { c.strokeStyle = k === 12 ? col.mute : col.k[k]; c.stroke(p); });
    c.globalAlpha = 1;
  }
  return { load, draw, pending: (w = "result pending") => { D = null; word = w; draw(); } };
}

// ---- χ² information kept: one small chart per walk, in a plot box. x: the number of clusters k = 2…16. y: the χ²
// information the groups keep as a share of ALL the information the point has about one step of the walk,
// I(B(X);Y) / I(X;Y): one fixed divisor per walk (operators[op].total in chi2.json), not one per k. Series: the
// k-means clusters, random groups of the same sizes, the ten classes as the groups (one point at k = 10), and the
// upper bound for any k groups, (σ₁² + … + σ²ₖ₋₁) / I(X;Y). A walk whose total is not in the file draws "pending".
function chi2Curves(C, match) {
  const op = Object.keys(C?.operators ?? {}).find(match), O = op ? C.operators[op] : null, T = O?.total;
  if (!(T > 0)) return null;
  const parts = {};
  for (const c of C.curves ?? []) if (c.operator === op && Array.isArray(c.retained)) parts[c.partition] = { k: c.k, abs: c.retained, y: c.retained.map(v => v / T) };
  const ks = Array.from({ length: 15 }, (_, i) => i + 2), sg = O.sigma2 ?? [];
  const bound = sg.length >= 16 ? { k: ks, y: ks.map(k => sg.slice(1, k).reduce((a, v) => a + v, 0) / T) } : null;
  return { total: T, parts, bound };
}
const CURVES = [["bound", "st-c-bound"], ["random", "st-c-rand"], ["kmeans", "st-c-seba"]];
const LEG = { kmeans: "k-means clusters", random: "random groups", class: "grouped by class", bound: "upper bound" };
const num = v => v >= 10 ? v.toFixed(1) : v.toFixed(2);
const pct = v => `${Math.round(100 * v)}%`;
// the smallest round axis top that clears v
const niceTop = v => [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1].find(q => q >= v) ?? 1;
const chi2Top = (C, match) => { const cv = C ? chi2Curves(C, match) : null; return cv ? Math.max(...(cv.bound?.y ?? []), ...(cv.parts.kmeans?.y ?? [0])) : 0; };
// the k-means partition at k: { abs: I(B(X);Y), total: I(X;Y), y: their ratio }, or null
const chi2At = (C, match, k) => { const cv = C ? chi2Curves(C, match) : null, km = cv?.parts.kmeans, i = km ? km.k.indexOf(k) : -1; return i >= 0 ? { abs: km.abs[i], total: cv.total, y: km.y[i] } : null; };
// the class-grouping marker: an open diamond, so it reads apart from the ring round the k shown
const diamond = (cx, cy, r) => s("path", { d: `M${cx},${cy - r} L${cx + r},${cy} L${cx},${cy + r} L${cx - r},${cy} Z`, class: "st-c-class" });
// the y-axis label, read upwards: I(B(X);Y) / I(X;Y), symbols coloured as on the Coarse-Graining slide
function chi2YLabel(x, y) {
  const t = s("text", { x, y, class: "st-s st-yl", "text-anchor": "middle", transform: `rotate(-90 ${x} ${y})` });
  const sp = (c, str) => s("tspan", c ? { class: c } : {}, str);
  t.append(sp("", "I("), sp("st-sym st-sym-b", "B(X)"), sp("", "; "), sp("st-sym st-sym-y", "Y"), sp("", ") / I("), sp("st-sym st-sym-x", "X"), sp("", "; "), sp("st-sym st-sym-y", "Y"), sp("", ")"));
  return t;
}
// `ring`: the k drawn on the slide. `top`: the y-axis top (shared by the charts of one slide). `direct`: name the
// series at the right ends of their lines (no legend). `note`: write "k = ring: kept of total" inside the plot.
function chi2Chart(svg, C, { x, y, w, h, match, ring, top, direct, note }) {
  svg.append(s("rect", { x, y, width: w, height: h, rx: 6, class: "st-box" }));
  const cv = C ? chi2Curves(C, match) : null;
  if (!cv || !Object.keys(cv.parts).length) { svg.append(tx(x + w / 2, y + h / 2, "st-quiet-t", "result pending", "middle")); return; }
  const ymax = niceTop(top ?? chi2Top(C, match));
  const px = x + 78, pw = w - 78 - (direct ? 122 : 22), py = y + 22, ph = h - 22 - 62;
  const kmin = 2, kmax = 16, X = k => px + pw * (k - kmin) / (kmax - kmin), Y = v => py + ph * (1 - v / ymax);
  svg.append(chi2YLabel(x + 24, y + h / 2 - 6));
  [0, ymax / 2, ymax].forEach(v => { svg.append(s("line", { x1: px, y1: Y(v), x2: px + pw, y2: Y(v), class: "st-grid" }), tx(px - 10, Y(v) + 6, "st-col", String(+v.toFixed(3)), "end")); });
  [2, 4, 8, 12, 16].concat([2, 4, 8, 12, 16].includes(ring) ? [] : [ring]).forEach(k => svg.append(tx(X(k), py + ph + 24, "st-col" + (k === ring ? " st-acc st-pct" : ""), String(k), "middle")));
  svg.append(tx(px + pw / 2, py + ph + 50, "st-s st-axl", "number of clusters k", "middle"));
  const series = { ...cv.parts, bound: cv.bound };
  for (const [key, c] of CURVES) {
    const cu = series[key]; if (!cu) continue;
    const pts = cu.k.map((k, i) => [k, cu.y[i]]).filter(([k]) => k >= kmin && k <= kmax);
    svg.append(s("path", { d: "M" + pts.map(([k, v]) => `${X(k)},${Y(v)}`).join(" L"), class: "st-cur " + c }));
    if (key === "kmeans") pts.forEach(([k, v]) => svg.append(s("circle", { cx: X(k), cy: Y(v), r: 3.2, class: "st-curd " + c })));
    if (direct) { const [, v] = pts[pts.length - 1]; svg.append(tx(px + pw + 10, Y(v) + (key === "kmeans" ? 15 : 1), "st-s st-leg" + (key === "kmeans" ? " st-acc" : ""), LEG[key].split(" ")[0] === "upper" ? LEG[key] : LEG[key].split(" ")[0])); }
  }
  const km = cv.parts.kmeans, ri = km ? km.k.indexOf(ring) : -1;
  if (ri >= 0) svg.append(s("circle", { cx: X(ring), cy: Y(km.y[ri]), r: 9, class: "st-km-ring" }));
  const cl = cv.parts.class;
  if (cl) { svg.append(diamond(X(cl.k[0]), Y(cl.y[0]), 8)); if (direct) svg.append(tx(X(cl.k[0]) + 14, Y(cl.y[0]) + 6, "st-s st-leg", LEG.class)); }
  if (note && ri >= 0) { const t2 = tx(px + 6, py + 8, "st-s st-leg", `k = ${ring}: `); t2.append(s("tspan", { class: "st-acc st-pct" }, num(km.abs[ri])), s("tspan", {}, ` of ${num(cv.total)}`)); svg.append(t2); }
}
function chi2Legend(svg, x, y) {
  let ly = y;
  Object.entries(LEG).forEach(([key, a]) => {
    if (key === "class") svg.append(diamond(x + 12, ly - 6, 7.5));
    else { const c = CURVES.find(q => q[0] === key)[1]; svg.append(s("line", { x1: x, y1: ly - 6, x2: x + 24, y2: ly - 6, class: "st-cur " + c })); if (key === "kmeans") svg.append(s("circle", { cx: x + 12, cy: ly - 6, r: 3, class: "st-curd " + c })); }
    svg.append(tx(x + 32, ly, "st-s st-leg", a));
    ly += 26;
  });
}

// up to n typical images of a cluster: the one nearest its centre (at its peak slice) from each of its main classes
// (at least 10% of it there, largest first), then the next nearest; so a mixed cluster shows its mix
function picks(q, n, SP) {
  const tp = topOf(q); if (!tp) return [];
  const cand = tp.images ?? [], row = classRows(q)?.[tp.slice ?? q.peak_slice] ?? [], out = [];
  row.map((f, c) => [f, c]).filter(([f]) => f >= 0.1).sort((a, b) => b[0] - a[0]).slice(0, n)
    .forEach(([, c]) => { const i = cand.find(im => SP.labels?.[im] === c && !out.includes(im)); if (i != null) out.push(i); });
  for (const im of cand) { if (out.length >= n) break; if (!out.includes(im)) out.push(im); }
  return out.slice(0, n);
}

// ---- t-seba-supra: through depth. Bands in a box under the network; each cluster's images beside its own band (early
// clusters on the left, late ones on the right); the scatter and, under it, the χ² chart.
async function supraFigure(body) {
  const [D, SP, C] = await Promise.all([getJSON(SETS + "supra_sets_kmeans_k12.json"), sprite(), getJSON(SETS + "chi2.json")]);
  const W = 1500, H = 800;
  const { st, svg, place } = stage(body, W, H, "ResNet-20 drawn across the top, layers left to right, the layer under the orange cursor lit. Beneath, one band per k-means cluster of the (image, layer) pairs: a band's thickness at a layer is the number of images in the cluster there, its colours the classes of those images (colour = class). Six clusters run from the stem to about block 5, with their typical images on the left; six run from about block 6 to the logits, with their typical images on the right. Each cluster's four images (the nearest to its centre from each of its main classes) sit in a frame in the cluster's colour beside a ring of the same colour. Right: the probe images at the layer under the cursor, each a ring coloured by its k-means cluster (not its class). Under it: chi-squared information kept against the number of clusters k, for k-means clusters, random groups of the same sizes and the grouping by class label.");
  if (!D || !SP) { svg.append(quiet(0, 40, 1020, 700)); return; }
  const sets = keepSets(D), L = D.slices.length, n = sets.length;
  const z = 50, NI = 4, FW = NI * z + (NI - 1) * 3 + 4;                 // one cluster's images: four in a frame
  const bx = FW + 30, BW = 534, top = 64, rowH = 720 / n;
  const x0 = bx + 22, x1 = bx + BW - 22, X = l => x0 + (x1 - x0) * l / (L - 1), pitch = (x1 - x0) / (L - 1);
  // the network over all sites: stem (square), the 9 blocks, pool and logits (circles); the site under the cursor lit
  const gy = 40;
  svg.append(s("line", { x1: X(0), y1: gy, x2: X(L - 1), y2: gy, class: "v2-net-s st-netline" }));
  const net = resnet(svg, { x: X(1) - pitch / 2, y: gy, pitch, stages: [[3, 1], [3, 2], [3, 4]] });
  const stem = s("rect", { x: X(0) - 6, y: gy - 6, width: 12, height: 12, rx: 2, class: "st-site" });
  const ends = [L - 2, L - 1].map(l => s("circle", { cx: X(l), cy: gy, r: 6, class: "st-site" }));
  svg.append(stem, ...ends);
  const sites = [stem, ...net.g.querySelectorAll("rect.v2-net-b"), ...ends];
  svg.append(s("rect", { x: bx, y: top - 6, width: BW, height: rowH * n + 12, rx: 8, class: "st-box" }));
  svg.append(tx(bx + BW - 14, top + 22, "st-s", "colour = class", "end"));
  const maxMass = Math.max(...sets.flatMap(massOf)), mid = (L - 1) / 2;
  sets.forEach((q, k) => {
    const cy = top + rowH * (k + 0.5), m = massOf(q), cr = classRows(q);
    band(svg, L, X, () => cy, l => rowH * 0.94 * m[l] / maxMass, l => cr?.[l]);
    const early = centre(q) <= mid, fx = early ? 2 : bx + BW + 28;
    svg.append(s("circle", { cx: early ? bx - 14 : bx + BW + 14, cy, r: 6, class: "st-kring", stroke: kcol(k) }));
    const ims = picks(q, NI, SP);
    if (!ims.length) return;
    ims.forEach((im, j) => svg.append(img(im, fx + 2 + j * (z + 3), cy - z / 2, z, SP)));
    svg.append(s("rect", { x: fx, y: cy - z / 2 - 2, width: FW, height: z + 4, rx: 3, class: "st-kframe", stroke: kcol(k) }));
  });
  const cur = s("line", { x1: X(0), x2: X(0), y1: top - 6, y2: top + rowH * n + 6, class: "st-cursor" }); svg.append(cur);
  // the scatter, its layer readout, and the χ² chart under it
  const SX = W - 452, SY = top - 6, SW = 452;
  kHead(svg, SX, SY - 18);
  svg.append(s("rect", { x: SX, y: SY, width: SW, height: SW, rx: 8, class: "st-box" }));
  const cv = place(el("canvas", "st-cv"), SX, SY, SW, SW), bar = place(el("div", "st-rbar"), SX + SW - 160, SY - 40, 160);
  const sc = makeScatter(cv);
  const K = makeClock(bar, { L, label: "Layer", name: l => `layer ${D.slices[l]}`, watch: st });
  K.listen(v => { cur.setAttribute("x1", X(v)); cur.setAttribute("x2", X(v)); sc.draw(v); const r = Math.round(v); sites.forEach((e, l) => e.classList.toggle("on", l === r)); });
  svg.addEventListener("click", e => { const m = svg.getScreenCTM(); if (!m) return; const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
    if (p.x > x0 - 20 && p.x < x1 + 20 && p.y > top - 10 && p.y < top + rowH * n + 10) { K.play(false); K.setT(Math.round((p.x - x0) / pitch)); } });
  const cy0 = SY + SW + 40;
  // title: what is kept, then the absolute amount at the k shown, of the total (the y-axis is their ratio)
  const isSupra = op => op === "supra_tstar", kv = chi2At(C, isSupra, 12);
  svg.append(tx(SX, cy0, "st-t", "χ² information kept by the 12 clusters"));
  if (kv) { const t2 = tx(SX, cy0 + 25, "st-s st-sub", ""); t2.append(s("tspan", { class: "st-acc st-pct" }, num(kv.abs)), s("tspan", {}, ` of ${num(kv.total)} (${pct(kv.y)})`)); svg.append(t2); }
  chi2Chart(svg, C, { x: SX, y: cy0 + 38, w: SW, h: H - 4 - (cy0 + 38), match: isSupra, ring: 12, direct: true });
  const [xy, w] = await Promise.all([gunzip(SETS + "supra_coords.bin.gz"), gunzip(SETS + (D.weights?.file ?? "supra_weights_kmeans_k12.bin.gz"))]);
  if (!xy || !w || xy.length !== L * D.n * 3) return sc.pending();
  sc.load({ L, N: D.n, xy, w, K: D.weights?.shape?.[0] ?? n, rank: Object.fromEntries(sets.map((q, k) => [q.id, k])) });
  sc.draw(K.t);
}

// ---- t-seba-train: block 5 and block 9 side by side (a divider between them), checkpoints running down, one clock for both
async function trainFigure(body) {
  const [SP, ...Ds] = await Promise.all([sprite(), ...[5, 9].map(b => getJSON(`${SETS}train_sets_b${b}_lin_kmeans_k12.json`))]);
  const W = 1500, H = 800;
  const { st, svg, place } = stage(body, W, H, "ResNet-20 across the top with two blocks lit: block 5 and the last block, block 9; a divider between their two halves. In each half, its k-means clusters of (image, checkpoint) pairs: training checkpoints run down the page, one vertical band per cluster, its width at a checkpoint the number of images in the cluster then, its colours the classes of those images (colour = class); a ring in the cluster's colour above each band and two typical probe images below it (the nearest to its centre from its main classes). Beside the bands, that block's probe images at the checkpoint under the orange cursor, each a ring coloured by its k-means cluster. One Play button and one slider step both through training.");
  const net = resnet(svg, { x: 600, y: 40, w: 300, stages: [[3, 1], [3, 2], [3, 4]], on: [4, 8] });
  const HW = 740, halves = [5, 9].map((b, j) => ({ b, x: j * (W - HW), D: Ds[j] }));
  const PW = 400, Y0 = 156, Y1 = 556, ax = 76, z = 44, top = 130;
  const steps = Ds.find(Boolean)?.steps ?? [], L = steps.length || 51, Yl = l => Y0 + (Y1 - Y0) * l / (L - 1);
  const at = v => { let l = steps.findIndex(q => q >= v); if (l <= 0) return Yl(Math.max(0, l < 0 ? L - 1 : 0)); return Yl(l - 1 + (v - steps[l - 1]) / ((steps[l] - steps[l - 1]) || 1)); };
  const fmt = v => v >= 1000 ? `${Math.round(v / 1000)}k` : String(v);
  const curs = [], scs = [];
  svg.append(s("line", { x1: W / 2, y1: 104, x2: W / 2, y2: H - 2, class: "st-div" }));
  halves.forEach(hf => {
    const tcx = hf.x + HW / 2;
    svg.append(s("path", { d: `M${net.block(hf.b - 1)},${46} V${56} H${tcx} V${64}`, class: "st-drop" }), tx(tcx, 88, "st-t", hf.b === 9 ? "block 9 (last)" : `block ${hf.b}`, "middle"));
    svg.append(tx(hf.x + PW, 116, "st-s", "colour = class", "end"));
    svg.append(s("rect", { x: hf.x, y: top - 6, width: PW, height: Y1 - top + 14, rx: 8, class: "st-box" }));
    const SX = hf.x + PW + 22, SW = HW - PW - 22;
    kHead(svg, SX, 116);
    svg.append(s("rect", { x: SX, y: top - 6, width: SW, height: SW, rx: 8, class: "st-box" }));
    const cv = place(el("canvas", "st-cv"), SX, top - 6, SW, SW), sc = makeScatter(cv); scs.push(sc); hf.sc = sc;
    if (!hf.D || !SP) { svg.append(tx(hf.x + PW / 2, (Y0 + Y1) / 2, "st-quiet-t", "result pending", "middle")); return; }
    const sets = keepSets(hf.D), n = sets.length, cw = (PW - ax - 8) / n, cx = k => hf.x + ax + cw * (k + 0.5);
    hf.sets = sets;
    const maxMass = Math.max(...sets.flatMap(massOf)), g = s("g", { transform: "matrix(0 1 1 0 0 0)" }); svg.append(g);
    sets.forEach((q, k) => {
      const m = massOf(q), cr = classRows(q);
      band(g, L, Yl, () => cx(k), l => cw * 0.86 * m[l] / maxMass, l => cr?.[l]);
      svg.append(s("circle", { cx: cx(k), cy: top + 9, r: 6, class: "st-kring", stroke: kcol(k) }));
      const ims = picks(q, 2, SP), iy = k % 2 ? Y1 + 126 : Y1 + 22;
      svg.append(s("line", { x1: cx(k), y1: Y1 + 8, x2: cx(k), y2: iy - 3, class: "st-klead", stroke: kcol(k) }));
      if (!ims.length) return;
      ims.forEach((im, j) => svg.append(img(im, cx(k) - z / 2, iy + j * (z + 3), z, SP)));
      svg.append(s("rect", { x: cx(k) - z / 2 - 2, y: iy - 2, width: z + 4, height: ims.length * (z + 3) + 1, rx: 3, class: "st-kframe", stroke: kcol(k) }));
    });
    [0, 16000, 32000, 48000, 64000].filter(v => v <= (steps.at(-1) ?? 0)).forEach(v => svg.append(tx(hf.x + ax - 12, at(v) + 6, "st-col", fmt(v), "end")));
    [32000, 48000].forEach(v => svg.append(s("line", { x1: hf.x + ax - 4, y1: at(v), x2: hf.x + PW - 6, y2: at(v), class: "st-grid st-lrdrop" }), tx(hf.x + ax - 12, at(v) + 25, "st-s st-dim", "lr ↓", "end")));
    svg.append(tx(hf.x + ax - 12, top + 17, "st-s st-axl", "step ↓", "end"));
    const c = s("line", { x1: hf.x + ax - 4, x2: hf.x + PW - 6, y1: Y0, y2: Y0, class: "st-cursor" }); svg.append(c); curs.push(c);
  });
  const bar = place(el("div", "st-rbar st-cbar"), W / 2 - 110, 58, 220);
  const K = makeClock(bar, { L, label: "Training step", name: l => steps[l] == null ? "" : `step ${steps[l].toLocaleString("en-GB")}`, watch: st });
  K.listen(v => { curs.forEach(c => { c.setAttribute("y1", Yl(v)); c.setAttribute("y2", Yl(v)); }); scs.forEach(q => q.draw(v)); });
  svg.addEventListener("click", e => { const m = svg.getScreenCTM(); if (!m) return; const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
    const inP = halves.some(hf => p.x > hf.x && p.x < hf.x + PW); if (inP && p.y > Y0 - 10 && p.y < Y1 + 10) { K.play(false); K.setT(Math.round((p.y - Y0) / (Y1 - Y0) * (L - 1))); } });
  await Promise.all(halves.map(async hf => {
    if (!hf.D) return hf.sc.pending();
    const [xy, w] = await Promise.all([gunzip(`${SETS}train_coords_b${hf.b}.bin.gz`), gunzip(SETS + (hf.D.weights?.file ?? `train_weights_b${hf.b}_lin_kmeans_k12.bin.gz`))]);
    if (!xy || !w || xy.length !== L * hf.D.n * 3) return hf.sc.pending();
    hf.sc.load({ L, N: hf.D.n, xy, w, K: hf.D.weights?.shape?.[0] ?? hf.sets.length, rank: Object.fromEntries(hf.sets.map((q, k) => [q.id, k])) });
    hf.sc.draw(K.t);
  }));
}

// ---- t-cm: Coherent Modes. Three columns (stem – b5, b6 – logits, all layers), dividers between them. Per bracket: the
// network with the bracket over its layers, tagged L̄ (the bracketed layers' Laplacians averaged; key in the left column),
// the k = 10 clusters of INPUTS as tiles (three typical images with class rings, a class bar, and the class name in its
// colour only where the cluster is clearly one class), and that bracket's χ² chart underneath.
const BRK = [["early", "stem – b5", [0, 5]], ["late", "b6 – logits", [6, 11]], ["all", "all layers", [0, 11]]];
const CLS = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"];
const NAMED = 0.7;                                                 // a tile is named only when at least this share is one class
async function cmFigure(body) {
  const [D, C, SP] = await Promise.all([getJSON(SETS + "cm_kmeans_sets.json"), getJSON(SETS + "chi2.json"), sprite()]);
  const W = 1500, H = 812;
  const { svg } = stage(body, W, H, "Coherent Modes on ResNet-20 for three brackets of layers, left to right: stem to block 5, block 6 to the logits, all layers. For each bracket the Laplacians of its layers are averaged into one, L-bar, and k-means on that gives 10 clusters of input images, the same at every layer of the bracket. Each cluster is a tile with three typical images (rings: colour = class) and a bar of its class make-up; a tile is named, in its class's colour, only where at least 70% of its images are one class. The early bracket gives class-mixed clusters; the late bracket and all layers give clusters that are mostly one class. Under each column: chi-squared information kept against the number of clusters k for that bracket's averaged walk.");
  const CG = 40, C0 = 190, CW = (W - C0 - 2 * CG) / 3, cls10 = D?.classes ?? CLS, gy = 80, ty0 = 106, TH = 94, cy0 = 614;
  // left column: the key to L̄ and the colours; the χ² title and legend beside the charts
  svg.append(tx(0, 32, "st-m st-lbar", "L̄"), tx(19, 30, "st-s", "= mean of the"), tx(0, 54, "st-s", "bracketed layers’ L"));
  svg.append(tx(0, ty0 + 20, "st-s", "colour = class"));
  svg.append(tx(0, cy0 + 22, "st-t", "χ² information"), tx(0, cy0 + 46, "st-t", "kept"));
  chi2Legend(svg, 0, cy0 + 86);
  const chiTop = Math.max(...BRK.map(([k]) => chi2Top(C, op => op === `cm_avg_${k}`)));     // one y-axis for the three charts
  [1, 2].forEach(j => { const x = C0 + j * (CW + CG) - CG / 2; svg.append(s("line", { x1: x, y1: 0, x2: x, y2: H, class: "st-div" })); });
  BRK.forEach(([key, nm, [a, b]], j) => {
    const cx0 = C0 + j * (CW + CG), pitch = 32, X = l => cx0 + (CW - 11 * pitch) / 2 + pitch * l;
    // the network over all 12 sites: stem (square), 9 blocks, pool and logits (circles); the bracketed sites lit
    svg.append(s("line", { x1: X(0), y1: gy, x2: X(11), y2: gy, class: "v2-net-s st-netline" }));
    resnet(svg, { x: X(1) - pitch / 2, y: gy, pitch, stages: [[3, 1], [3, 2], [3, 4]], on: Array.from({ length: 9 }, (_, q) => q).filter(q => q + 1 >= a && q + 1 <= b) });
    svg.append(s("rect", { x: X(0) - 6, y: gy - 6, width: 12, height: 12, rx: 2, class: "st-site" + (a <= 0 ? " on" : "") }));
    [10, 11].forEach(l => svg.append(s("circle", { cx: X(l), cy: gy, r: 6, class: "st-site" + (l <= b ? " on" : "") })));
    svg.append(s("path", { d: `M${X(a) - 10},${gy - 38} V${gy - 46} H${X(b) + 10} V${gy - 38}`, class: "st-bracket" }), tx((X(a) + X(b)) / 2, gy - 56, "st-t", nm, "middle"));
    svg.append(tx(X(b) + 16, gy - 34, "st-m st-lbar", "L̄"));
    chi2Chart(svg, C, { x: cx0, y: cy0, w: CW, h: H - cy0 - 4, match: op => op === `cm_avg_${key}`, ring: 10, top: chiTop, note: true });
    // tiles
    const R = D?.ranges?.[`${key}_k10`];
    if (!R || !SP) { svg.append(tx(cx0 + CW / 2, 380, "st-quiet-t", "result pending", "middle")); return; }
    const sets = R.sets.filter(q => q.kept !== false).sort((u, v) => classIdx(u.top_class, cls10) - classIdx(v.top_class, cls10) || v.size - u.size);
    const TW = (CW - 12) / 2;
    sets.forEach((q, i) => {
      const x = cx0 + (i % 2) * (TW + 12), y = ty0 + Math.floor(i / 2) * (TH + 4), row = q.class ?? [];
      const main = row.indexOf(Math.max(...row)), pure = (q.purity ?? Math.max(...row)) >= NAMED;
      svg.append(s("rect", { x, y, width: TW, height: TH, rx: 5, class: "st-tile" }));
      if (pure) { const t = tx(x + 8, y + 20, "st-s st-tname", cls10[main]); t.setAttribute("style", `fill: ${cls(main)}`); svg.append(t); }
      let bx = x + 116; const bw = TW - 124;
      row.forEach((f, c) => { if (f > 0.004) { svg.append(s("rect", { x: bx, y: y + 8, width: f * bw, height: 12, fill: cls(c), class: "st-strat" })); bx += f * bw; } });
      const zz = Math.min((TW - 16 - 12) / 3, TH - 38);
      (q.top?.[0]?.images ?? []).slice(0, 3).forEach((im, m) => svg.append(thumb(im, x + 8 + m * (zz + 6), y + 30, zz, SP)));
    });
  });
}

export const V2SETS = {
  "seba-intro": sebaIntro,
  "seba-build": sebaBuild,
  "seba-supra": body => supraFigure(body),
  "seba-train": body => trainFigure(body),
  "cm-sets": body => cmFigure(body),
};
