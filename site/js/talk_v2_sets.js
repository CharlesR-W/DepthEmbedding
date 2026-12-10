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
//   seba-supra  (t-seba-supra)  data: one band per set of the through-depth supra-Laplacian (supra_sets.json), a scatter
//                               player of the probe images at each layer (supra_coords.bin.gz) linked to the bands by a
//                               depth cursor and the set numbers, and the boxed χ² plot for the supra walk (chi2.json).
//   seba-train  (t-seba-train)  data: the through-training sets at two sites of the same ResNet-20, bands running down,
//                               and the same player stepping through checkpoints (train_coords_<site>.bin.gz).
//   cm-sets     (t-cm)          data: Coherent Modes sets for three brackets (cm_sets.json), flat bands over the bracket,
//                               and a boxed χ² plot (chi2.json).
// Data: assets/talk/sets/ (format: its README.md). A missing file gives a quiet "result pending" state, never invented sets.
import { s, el, rng, tx, cls, SIGN, resnet } from "./talk_v2_common.js";

const SETS = "assets/talk/sets/";
// The data slides draw k-means CLUSTERS (sets_kmeans.py) by default; ?sets=seba (also after the #) restores the SEBA sets;
// &kmk=16 gives 16 clusters on the depth and training slides instead of 12.
const KM = !/[?&]sets=seba/.test(location.search + location.hash), KMK = /[?&]kmk=16/.test(location.search + location.hash) ? 16 : 12;
const SETWORD = KM ? "cluster" : "set";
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
// a flat band from xa to xb (Coherent Modes: one weight per input, the same across the bracket)
function flatBand(parent, xa, xb, cy, T, row) {
  const g = s("g", { class: "st-band" }); let y = cy - T / 2;
  row.forEach((f, c) => { const h = (f || 0) * T; if (h > 0.15) g.append(s("rect", { x: xa, y, width: xb - xa, height: h, fill: cls(c), class: "st-strat" })); y += h; });
  g.append(s("rect", { x: xa, y: cy - T / 2, width: xb - xa, height: T, rx: Math.min(4, T / 2), class: "st-edge" }));
  parent.append(g); return g;
}
// a small "class names" switch (off by default); toggles every .st-names group in the figure
function namesSwitch(svg, x, y) {
  const g = s("g", { class: "st-switch", tabindex: 0, role: "switch", "aria-checked": "false" });
  const knob = s("circle", { cx: x - 30, cy: y - 6, r: 5.5, class: "st-knob" });
  g.append(s("rect", { x: x - 42, y: y - 14, width: 26, height: 16, rx: 8, class: "st-track" }), knob, tx(x - 8, y, "st-s st-sm", "class names"));
  const set = on => { svg.classList.toggle("st-show-names", on); g.setAttribute("aria-checked", String(on)); knob.setAttribute("cx", on ? x - 22 : x - 30); };
  g.addEventListener("click", () => set(!svg.classList.contains("st-show-names")));
  g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); set(!svg.classList.contains("st-show-names")); } });
  svg.append(g); set(false);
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

// ================================================================== data figures
const massOf = st => st.mass_by_slice ?? st.mass_profile ?? st.profile ?? st.membership ?? st.share_by_slice ?? [];
const classRows = st => st.class_by_slice ?? st.classes_by_slice ?? null;
const topOf = st => { const t = st.top ?? st.typical ?? st.images; if (!t) return null; if (Array.isArray(t) && typeof t[0] === "number") return { images: t, slice: st.peak_slice }; return t.find?.(q => q.slice === st.peak_slice) ?? t[0]; };
const centre = st => { const m = massOf(st); return m.reduce((a, v, l) => a + v * l, 0) / (m.reduce((a, v) => a + v, 0) || 1); };
const keepSets = doc => (doc.sets ?? []).filter(x => x.kept !== false).sort((a, b) => centre(a) - centre(b));
// alive at slice l: at least one image above the file's threshold (0.5); without counts, 8% of the set's peak mass
const aliveAt = st => { const sz = st.size_by_slice, m = massOf(st), pk = Math.max(...m); return l => sz ? sz[l] > 0 : m[l] > 0.08 * pk; };

// ---- the scatter player shared by t-seba-supra and t-seba-train
// coords: uint8 [slices][2000][3], value v -> (v / 127.5 - 1) * 4 (unit-variance supra eigenvectors 1-3, clipped at ±4; README)
// weights: uint8 [n_sets][slices][2000], w = v / 255
const gunzip = url => fetch(url).then(r => r.ok ? new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer() : null).then(b => b && new Uint8Array(b)).catch(() => null);
const REDUCED = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
function makePlayer(host, { label, timing = { lead: 1, dur: 9, hold: 6 } }) {
  const wrap = el("div", "st-player"), head = el("div", "st-phead"), cv = el("canvas", "st-cv"), bar = el("div", "st-pbar");
  const btn = el("button", "pf-btn pf-play", "Pause"), rg = el("input", "pf-range"), where = el("span", "st-where", "");
  Object.assign(rg, { type: "range", min: 0, step: 0.01, value: 0 }); rg.setAttribute("aria-label", label);
  btn.type = "button"; bar.append(btn, rg, where); wrap.append(head, cv, bar, el("div", "st-pnote", KM ? "dot = probe image · number = cluster" : "dot = probe image · grey = in no set · number = set")); host.append(wrap);
  let D = null, t = 0, focus = null, playing = !REDUCED(), clock = 0, last = null, vis = false, onT = () => {}, col = null;
  const total = () => timing.lead + timing.dur + timing.hold;
  const theme = () => { const cs = getComputedStyle(document.documentElement), v = n => cs.getPropertyValue(n).trim();
    return { cls: Array.from({ length: 10 }, (_, i) => v(`--c-class-${i}`)), mute: v("--mute") || "#888", fg: v("--fg") || "#000", bg: v("--bg") || "#fff", accent: v("--accent") }; };
  addEventListener("themechange", () => { col = null; draw(); });
  const P = { onT: f => (onT = f), setT, focus: k => { focus = focus === k ? null : k; draw(); return focus; }, play, load, pending, head };
  function pending(word = "result pending") { D = null; wrap.classList.add("st-pending"); where.textContent = ""; btn.disabled = rg.disabled = true; head.textContent = ""; draw(word); }
  function load(d) {
    // d: {L, N, xy: Uint8Array, w: Uint8Array, sets: [{id, num}], labels: Uint8Array|[] (class per image), name: l -> string}
    D = d; wrap.classList.remove("st-pending"); btn.disabled = rg.disabled = false; rg.max = D.L - 1;
    // per-slice zoom at the 99th percentile of |coordinate| (as the primer players do per layer), interpolated in between
    D.R = Array.from({ length: D.L }, (_, l) => { const R = []; for (let i = 0; i < D.N; i++) { const q = (l * D.N + i) * 3; R.push(Math.abs(D.xy[q] / 127.5 - 1), Math.abs(D.xy[q + 1] / 127.5 - 1)); }
      R.sort((a, b) => a - b); return (R[Math.floor(R.length * 0.99)] || 1) * 1.08; });
    setT(d.keepT ? t : playing ? 0 : D.L - 1);
  }
  function setT(v, from) { if (!D) return; t = Math.max(0, Math.min(D.L - 1, v)); if (from !== "range") rg.value = t; where.textContent = D.name(Math.round(t)); onT(t); draw(); }
  function play(on) { playing = on; btn.textContent = on ? "Pause" : "Play"; btn.setAttribute("aria-pressed", String(on));
    if (on && D) { if (t >= D.L - 1 - 1e-6) t = 0; clock = timing.lead + timing.dur * t / (D.L - 1); last = null; } }
  btn.addEventListener("click", () => play(!playing));
  rg.addEventListener("input", () => { play(false); setT(+rg.value, "range"); });
  new IntersectionObserver(es => es.forEach(e => vis = e.isIntersecting)).observe(wrap);
  const tick = now => {
    if (vis && playing && D) { if (last != null) clock = (clock + Math.min(0.1, (now - last) / 1000)) % total(); last = now;
      setT((D.L - 1) * Math.max(0, Math.min(1, (clock - timing.lead) / timing.dur))); } else last = null;
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
  new ResizeObserver(() => draw()).observe(cv);
  function draw(word) {
    const r = cv.getBoundingClientRect(), dpr = devicePixelRatio || 1; if (!r.width) return;
    const Wp = Math.round(r.width * dpr), Hp = Math.round(r.height * dpr); if (cv.width !== Wp || cv.height !== Hp) { cv.width = Wp; cv.height = Hp; }
    const c = cv.getContext("2d"); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, r.width, r.height);
    col ??= theme();
    if (!D) { c.fillStyle = col.mute; c.font = "500 17px var(--sans), sans-serif"; c.textAlign = "center"; c.fillText(word ?? "loading", r.width / 2, r.height / 2); return; }
    const a = Math.floor(t), b = Math.min(D.L - 1, a + 1), f = t - a, N = D.N, S = Math.min(r.width, r.height) / 2 - 10, cx = r.width / 2, cy = r.height / 2;
    const xy = (l, i, k) => D.xy[(l * N + i) * 3 + k] / 127.5 - 1, w = (id, l, i) => D.w[(id * D.L + l) * N + i] / 255;
    const Rz = (1 - f) * D.R[a] + f * D.R[b], cl = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    const px = new Float32Array(N), py = new Float32Array(N), best = new Int16Array(N).fill(-1), bw = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      px[i] = cl(cx + S * ((1 - f) * xy(a, i, 0) + f * xy(b, i, 0)) / Rz, 4, r.width - 4); py[i] = cl(cy - S * ((1 - f) * xy(a, i, 1) + f * xy(b, i, 1)) / Rz, 4, r.height - 4);
      const list = focus == null ? D.sets : D.sets.filter(q => q.id === focus);
      for (const q of list) { const v = (1 - f) * w(q.id, a, i) + f * w(q.id, b, i); if (v > bw[i]) { bw[i] = v; best[i] = q.num; } }
    }
    // not in a set (weight ≤ 0.5): small and grey; in a set: class colour, opaque
    c.fillStyle = col.mute; c.globalAlpha = 0.35;
    for (let i = 0; i < N; i++) if (bw[i] <= 0.5) { c.beginPath(); c.arc(px[i], py[i], 1.6, 0, 7); c.fill(); }
    c.globalAlpha = 0.9;
    for (let i = 0; i < N; i++) if (bw[i] > 0.5) { c.fillStyle = col.cls[D.labels[i] ?? 0] || col.fg; c.beginPath(); c.arc(px[i], py[i], 2.6, 0, 7); c.fill(); }
    c.globalAlpha = 1;
    // set numbers at the centre of each living set (same numbers as the bands)
    c.font = "600 15px var(--sans), sans-serif"; c.textAlign = "center"; c.textBaseline = "middle"; c.lineJoin = "round";
    for (const q of D.sets) {
      if (focus != null && q.id !== focus) continue;
      let sx = 0, sy = 0, n = 0; for (let i = 0; i < N; i++) if (best[i] === q.num && bw[i] > 0.5) { sx += px[i]; sy += py[i]; n++; }
      if (n < 8) continue;
      c.lineWidth = 4; c.strokeStyle = col.bg; c.strokeText(String(q.num), sx / n, sy / n); c.fillStyle = focus != null ? col.accent : col.fg; c.fillText(String(q.num), sx / n, sy / n);
    }
  }
  return P;
}
// a cursor that follows the player on the bands, and a click on the band box that moves the player
function linkCursor(svg, P, line, toT) {
  P.onT(line); svg.addEventListener("click", e => { if (e.target.closest(".st-switch, .st-hit")) return; const m = svg.getScreenCTM(); if (!m) return;
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse()), v = toT(p.x, p.y); if (v != null) { P.play(false); P.setT(v); } });
}

// ---- t-seba-supra: through depth (bands, player, χ²)
async function supraFigure(body, fig) {
  const [D, SP, C] = await Promise.all([getJSON(SETS + (KM ? `supra_sets_kmeans_k${KMK}.json` : fig?.dataset.src ?? "supra_sets.json")), sprite(), getJSON(SETS + "chi2.json")]);
  const wrap = el("div", "st-row st-row3"); body.replaceChildren(wrap);
  const W = 860, x0 = 96, x1 = 620, top = 120;
  if (!D || !SP) { const svg = svgRoot(W, 560, "Coherent sets through depth: result pending."); svg.append(quiet(x0 - 30, top, x1 - x0 + 60, 400)); wrap.append(svg); return; }
  const sets = keepSets(D), L = D.slices.length, n = sets.length, rowH = Math.min(62, 440 / n), boxH = rowH * n, H = top + boxH + 60;
  const svg = svgRoot(W, H, KM ? "ResNet-20 drawn across the top, layers left to right. Beneath, one band per k-means cluster of the (image, layer) pairs of the supra-Laplacian: a band's thickness at a layer is the number of images in the cluster there, its colours the classes of those images. Early clusters fade out by about block 6 while late clusters begin at about block 5. At the right, each cluster's most typical probe images at the layer where it is largest. A cursor marks the layer shown by the player beside it." : "ResNet-20 drawn across the top, layers left to right. Beneath, one band per coherent set of the supra-Laplacian: a band's thickness at a layer is the set's soft size there (the sum of its membership weights), its colours the classes of that weight. Early sets fade out by about block 6 while late sets grow from about block 3. At the right, each set's most typical probe images at the layer where it is largest. A cursor marks the layer shown by the player beside it.");
  wrap.append(svg);
  const X = l => x0 + (x1 - x0) * l / (L - 1), pitch = (x1 - x0) / (L - 1);
  const bi = D.slices.indexOf("b1");
  resnet(svg, { x: X(bi >= 0 ? bi : 1) - pitch / 2, y: 52, w: pitch * 9, pitch, stages: [[3, 1], [3, 2], [3, 4]], label: "ResNet-20" });
  D.slices.forEach((nm, l) => svg.append(tx(X(l), 96, "st-col", nm, "middle")));
  svg.append(box(x0 - 30, top - 8, x1 - x0 + 60, boxH + 16));
  const maxMass = Math.max(...sets.flatMap(massOf)), names = s("g", { class: "st-names" }), labs = [];
  sets.forEach((st, k) => {
    const cy = top + rowH * (k + 0.5), m = massOf(st), cr = classRows(st);
    band(svg, L, X, () => cy, l => rowH * 0.86 * m[l] / maxMass, l => cr?.[l]);
    const lab = tx(x0 - 40, cy + 6, "st-setlab", `${SETWORD} ${k + 1}`, "end"); svg.append(lab); labs.push(lab);
    if (st.label) names.append(tx(X(m.indexOf(Math.max(...m))) + (m.at(-1) === Math.max(...m) ? -6 : 6), cy - rowH * 0.3, "st-setnum", st.label.replace(/^[a-z-]+: /, ""), m.at(-1) === Math.max(...m) ? "end" : "start"));
  });
  svg.append(names);
  const al = sets.map(aliveAt), born = sets.findIndex((st, k) => !al[k](0) && al[k](L - 1)), dies = sets.findIndex((st, k) => al[k](0) && !al[k](L - 1));
  const mark = (k, first) => {
    if (k < 0) return; const idx = [...Array(L).keys()].filter(al[k]), l = first ? idx[0] : idx.at(-1);
    const x = X(l) + (first ? -pitch * 0.5 : pitch * 0.5), y = top + rowH * (k + 0.5);
    svg.append(s("circle", { cx: x, cy: y, r: 4, class: "st-mark" }), tx(x + (first ? -8 : 8), y - 10, "st-acc st-word", first ? "born" : "dies", first ? "end" : "start"));
  };
  mark(born, true); mark(dies, false);
  svg.append(tx(x0 - 30, top + boxH + 40, "st-s", KM ? "thickness = image count · (colour = class)" : "thickness = Σ_{x} w(x, ℓ) · (colour = class)"));
  namesSwitch(svg, x1 - 150, top + boxH + 40);
  const ix = x1 + 46, z = Math.min(36, rowH - 6);
  svg.append(tx(ix, top - 18, "st-s", "typical images"));
  sets.forEach((st, k) => {
    const cy = top + rowH * (k + 0.5), tp = topOf(st); if (!tp) return;
    tp.images.slice(0, 3).forEach((im, j) => svg.append(thumb(im, ix + j * (z + 4), cy - z / 2, z, SP)));
    svg.append(tx(ix + 3 * (z + 4) + 2, cy + 5, "st-s st-sm st-dim", D.slices[tp.slice ?? st.peak_slice] ?? ""));
  });
  // the depth cursor, and a hit row per set that singles the set out in the player
  const cur = s("line", { x1: X(0), x2: X(0), y1: top - 14, y2: top + boxH + 14, class: "st-cursor" }); svg.append(cur);
  const P = makePlayer(wrap, { label: "Layer" });
  P.head.append(el("span", "st-ptitle", "the probe images, layer by layer"));
  sets.forEach((st, k) => { const hit = s("rect", { x: 0, y: top + rowH * k, width: x0 - 34, height: rowH, class: "st-hit" }); svg.append(hit);
    hit.addEventListener("click", () => { const on = P.focus(st.id); labs.forEach((t, j) => t.classList.toggle("st-on", on === sets[j].id)); }); });
  linkCursor(svg, P, v => { cur.setAttribute("x1", X(v)); cur.setAttribute("x2", X(v)); },
    (x, y) => y > top - 10 && y < top + boxH + 10 && x > x0 - 30 && x < x1 + 30 ? Math.round((x - x0) / pitch) : null);
  const [xy, w] = await Promise.all([gunzip(SETS + "supra_coords.bin.gz"), gunzip(SETS + (D.weights?.file ?? "supra_weights_k16.bin.gz"))]);
  if (!xy || !w || xy.length !== L * D.n * 3) P.pending(); else
    P.load({ L, N: D.n, xy, w, sets: sets.map((st, k) => ({ id: st.id, num: k + 1 })), labels: SP.labels ?? [], name: l => D.slices[l] });
  // χ², the same plot as on the Coherent Modes slide
  const cs = svgRoot(440, H, KM ? `Share of the chi-squared information kept, against the number of clusters k, for the supra-Laplacian's random walk on (image, layer) pairs: k-means clusters (the ringed point is the partition shown), recursive Fiedler cuts, the class partition, and a random partition of the same sizes.` : `Share of the chi-squared information kept, against the number of sets k, for the supra-Laplacian's random walk on (image, layer) pairs: SEBA sets (each pair in its largest-weight set), SEBA sets above weight 0.5, recursive Fiedler cuts, k-means, the class partition, and a random partition of the same sizes.`);
  wrap.append(cs);
  chi2Plot(cs, C, { x: 6, y: top - 8, w: 428, h: boxH + 16 }, { match: op => op === "supra_tstar", ring: KM ? KMK : null });
}

// ---- t-seba-train: through training, two sites of the same network, checkpoints running down
async function loadTrain(fig) {
  const k = fig?.dataset.k ?? "16";
  const per = (await Promise.all(["b5", "b9"].map(site => getJSON(`${SETS}train_sets_${site}_lin_${KM ? "kmeans_" : ""}k${KM ? KMK : k}.json`)))).filter(Boolean);
  if (per.length === 2 || KM) return per;
  const main = await getJSON(SETS + "train_sets.json");
  if (main?.sites?.length) return main.sites;
  return per.length ? per : main ? [main] : [];
}
const blockOf = site => { const m = String(site ?? "").match(/(\d+)/); return m ? +m[1] : null; };
async function trainFigure(body, fig) {
  const W = 1180, H = 704, C = await getJSON(SETS + "chi2.json"), sites = (await loadTrain(fig)).sort((a, b) => (blockOf(a.site) ?? 0) - (blockOf(b.site) ?? 0)), SP = sites.length ? await sprite() : null;
  const wrap = el("div", "st-row st-row3t"); body.replaceChildren(wrap);
  const svg = svgRoot(W, H, KM ? "ResNet-20 across the top with two blocks lit: a middle block and the last block. Beneath each, the k-means clusters of that block through training: training checkpoints run down the page, one vertical band per cluster, its width at a checkpoint the number of images in the cluster then, its colours the classes of those images; under each band the cluster's most typical probe images. A cursor marks the checkpoint shown by the player beside it." : "ResNet-20 across the top with two blocks lit: a middle block and the last block. Beneath each, the coherent sets of that block through training: training checkpoints run down the page, one vertical band per set, its width at a checkpoint the set's soft size there, its colours the classes of that weight; under each band the set's most typical probe images. A cursor marks the checkpoint shown by the player beside it.");
  wrap.append(svg);
  const PW = 560, PX = [16, W - 16 - PW], top = 128, bot = H - 94;
  const want = [5, 9], byBlock = b => sites.find(d => blockOf(d.site ?? d.experiment) === b) ?? (sites.length === 1 && b === 9 && blockOf(sites[0].site) == null ? sites[0] : null);
  const net = resnet(svg, { x: 360, y: 52, w: 460, stages: [[3, 1], [3, 2], [3, 4]], label: "ResNet-20", on: want.map(b => b - 1) });
  const panels = want.map((b, j) => ({ x: PX[j], b, D: byBlock(b) }));
  panels.forEach(p => svg.append(s("path", { d: `M${net.block(p.b - 1)},${58} V${top - 46} H${p.x + PW / 2} V${top - 34}`, class: "st-drop" })));
  const name = b => b === 9 ? "block 9 (last)" : `block ${b}`;
  const ax = 86, z = 26, thumbH = 2 * z + 14, Y0 = top + 46, Y1 = bot - thumbH - 18;
  let Lg = 51, stepsG = null;
  panels.forEach(p => {
    svg.append(tx(p.x + PW / 2, top - 12, "st-t", name(p.b), "middle"));
    p.rect = box(p.x, top, PW, bot - top); svg.append(p.rect);
    const D = p.D;
    if (!D || !SP) { svg.append(tx(p.x + PW / 2, (top + bot) / 2, "st-quiet-t", "result pending", "middle")); return; }
    const sets = keepSets(D), L = (D.slices ?? massOf(sets[0])).length, n = sets.length, Yl = l => Y0 + (Y1 - Y0) * l / Math.max(1, L - 1);
    const steps = D.steps ?? D.monitor?.steps ?? (D.slices ?? []).map(v => +String(v).replace(/,/g, ""));
    Lg = L; stepsG = steps; p.sets = sets;
    const cw = (PW - ax - 12) / n, cx = k => p.x + ax + cw * (k + 0.5);
    const maxMass = Math.max(...sets.flatMap(massOf));
    const g = s("g", { transform: "matrix(0 1 1 0 0 0)" }); svg.append(g);
    sets.forEach((st, k) => { const m = massOf(st), cr = classRows(st); band(g, L, Yl, () => cx(k), l => cw * 0.84 * m[l] / maxMass, l => cr?.[l]);
      svg.append(tx(cx(k), top + 26, "st-col st-sm", String(k + 1), "middle")); });
    const fmt = v => v >= 1000 ? `${Math.round(v / 1000)}k` : String(v), last = steps.at(-1) ?? 0;
    const at = v => { let l = steps.findIndex(x => x >= v); if (l < 0) return Yl(L - 1); if (l === 0) return Yl(0); const f = (v - steps[l - 1]) / ((steps[l] - steps[l - 1]) || 1); return Yl(l - 1 + f); };
    const ticks = last >= 32000 ? [0, 16000, 32000, 48000, 64000].filter(v => v <= last) : [steps[0], steps[Math.floor(L / 2)], last];
    ticks.forEach(v => svg.append(tx(p.x + ax - 14, at(v) + 5, "st-col st-sm", fmt(v), "end"), s("line", { x1: p.x + ax - 8, y1: at(v), x2: p.x + ax - 2, y2: at(v), class: "st-axis" })));
    [32000, 48000].filter(v => v < last).forEach(v => svg.append(s("line", { x1: p.x + ax, y1: at(v), x2: p.x + PW - 10, y2: at(v), class: "st-grid" })));
    [32000, 48000].filter(v => v < last).forEach(v => svg.append(tx(p.x + ax - 14, at(v) + 22, "st-s st-sm st-dim", "lr ↓", "end")));
    svg.append(tx(p.x + ax - 14, top + 26, "st-s st-sm", "step ↓", "end"));
    const zz = Math.min(z, cw - 6);
    sets.forEach((st, k) => { const tp = topOf(st); if (!tp) return; tp.images.slice(0, 2).forEach((im, q) => svg.append(thumb(im, cx(k) - zz / 2, Y1 + 18 + q * (zz + 6), zz, SP))); });
  });
  // measured on the k-means clusters (k = 12; sets_kmeans.py): share of images sitting in their cluster's main class, and the spans of the clusters
  const FIND = !KM ? { 5: ["most sets run through all of training"], 9: ["class sets re-form around the first lr drop", "before and after share 70–92% of images"] }
    : KMK !== 12 ? {} : { 5: ["class-mixed throughout (about 40% in the main class)", "4 clusters end by step 33k; 7 begin between 15k and 32k"],
      9: ["3 mixed clusters split into 9, from step 31k to 40k", "images in their cluster's main class: 32% → 81%"] };
  panels.forEach(p => { if (p.D) (FIND[p.b] ?? []).forEach((line, i) => svg.append(tx(p.x + PW / 2, bot + 26 + i * 22, i ? "st-s st-sm" : "st-s st-find", line, "middle"))); });
  svg.append(tx(16, H - 10, "st-s st-sm", KM ? "width = number of images in the cluster · (colour = class)" : "width = Σ_{x} w(x, step) · (colour = class)"));
  // the step cursor runs down both panels; the player shows one block at a time
  const Yl = l => Y0 + (Y1 - Y0) * l / Math.max(1, Lg - 1);
  const cur = s("g", { class: "st-cursor-g" }); panels.forEach(p => cur.append(s("line", { x1: p.x + ax - 4, x2: p.x + PW - 6, y1: Yl(0), y2: Yl(0), class: "st-cursor" }))); svg.append(cur);
  const P = makePlayer(wrap, { label: "Training step" });
  const fmtS = v => v == null ? "" : `step ${v.toLocaleString("en-GB")}`;
  const cs = svgRoot(440, H, KM ? `Share of the chi-squared information kept, against the number of clusters k, for the supra-Laplacian's random walk on (image, checkpoint) pairs at the block picked: k-means clusters (the ringed point is the partition shown), recursive Fiedler cuts, the class partition, and a random partition of the same sizes.` : `Share of the chi-squared information kept, against the number of sets k, for the supra-Laplacian's random walk on (image, checkpoint) pairs at the block picked: SEBA sets, SEBA sets above weight 0.5, recursive Fiedler cuts, k-means, the class partition, and a random partition of the same sizes.`), cg = s("g", {});
  cs.append(cg); wrap.append(cs);
  const cache = {};
  const show = async j => {
    picks.forEach((b, q) => b.classList.toggle("on", q === j)); panels.forEach((p, q) => p.rect.classList.toggle("st-picked", q === j));
    const p = panels[j];
    cg.replaceChildren(); chi2Plot(cg, C, { x: 6, y: top, w: 428, h: bot - top }, { match: op => op === "supra_train_b" + p.b, sub: name(p.b), ring: KM ? KMK : null });
    if (!p.D) return P.pending();
    const xy = cache[p.b] ??= await gunzip(`${SETS}train_coords_b${p.b}.bin.gz`), w = cache["w" + p.b] ??= await gunzip(SETS + (p.D.weights?.file ?? `train_weights_b${p.b}_lin_k16.bin.gz`));
    const L = p.D.slices?.length ?? Lg;
    if (!xy || !w || xy.length !== L * p.D.n * 3) return P.pending();
    P.load({ L, N: p.D.n, xy, w, sets: p.sets.map((st, k) => ({ id: st.id, num: k + 1 })), labels: SP.labels ?? [], name: l => fmtS(stepsG?.[l]), keepT: true });
  };
  const picks = panels.map((p, j) => { const b = el("button", "st-pick", name(p.b)); b.type = "button"; b.addEventListener("click", () => show(j)); P.head.append(b); return b; });
  linkCursor(svg, P, v => cur.querySelectorAll("line").forEach(ln => { ln.setAttribute("y1", Yl(v)); ln.setAttribute("y2", Yl(v)); }),
    (x, y) => y > Y0 - 10 && y < Y1 + 10 ? Math.round((y - Y0) / (Y1 - Y0) * (Lg - 1)) : null);
  await show(0);
}

// ---- t-cm: Coherent Modes sets for three brackets, in the same motif, + the χ² plot
const BRK = [["all", "all layers"], ["early", "stem – b5"], ["late", "b6 – logits"]];
async function cmFigure(body, fig) {
  const k = KM ? "10" : fig?.dataset.k ?? "8";
  const [D, C, SP] = await Promise.all([getJSON(SETS + (KM ? "cm_kmeans_sets.json" : "cm_sets.json")), getJSON(SETS + "chi2.json"), sprite()]);
  const W = 1500, H = 600, svg = svgRoot(W, H, KM ? "Coherent Modes clusters of ResNet-20 for three hand-chosen brackets of layers: all layers, stem to block 5, block 6 to the logits. Each k-means cluster (k = 10) is a flat band across its bracket, as thick as the number of images in it and coloured by class, with its most typical probe images. Right: the share of chi-squared information kept by k-means clusters, recursive Fiedler cuts, the class partition and a random partition, against the number of clusters." : "Coherent Modes sets of ResNet-20 for three hand-chosen brackets of layers: all layers, stem to block 5, block 6 to the logits. Each set is a flat band across its bracket, as thick as its soft size and coloured by class, with its most typical probe images. All layers: class sets only. Early bracket: class-mixed sets. Late bracket: class sets. Right: the share of chi-squared information kept by SEBA sets, recursive Fiedler cuts, k-means, the class partition and a random partition, against the number of sets.");
  const PW = 344, gap = 18, top = 96, bot = H - 54, ax0 = 18, axW = 212;
  const ranges = BRK.map(([key]) => D?.ranges?.[`${key}_k${k}`]);
  const all = ranges.filter(Boolean).flatMap(r => r.sets.filter(x => x.kept !== false));
  const maxMass = Math.max(1, ...all.map(x => x.mass ?? 0)), nRow = Math.max(1, ...ranges.map(r => r ? r.sets.filter(x => x.kept !== false).length : 0));
  const rowH = Math.min(58, (bot - top - 44) / nRow), slicesN = D?.slices?.length ?? 12;
  BRK.forEach(([key, nm], j) => {
    const px = j * (PW + gap), R = ranges[j], X = l => px + ax0 + axW * l / (slicesN - 1);
    svg.append(box(px, top, PW, bot - top));
    const [a, b] = R?.layers ?? (key === "early" ? [0, 5] : key === "late" ? [6, 11] : [0, 11]);
    svg.append(tx(px + PW / 2, top - 46, "st-t", nm, "middle"));
    // layer ticks along the top of the box, bracket in orange
    for (let l = 0; l < slicesN; l++) svg.append(s("line", { x1: X(l), y1: top + 14, x2: X(l), y2: top + 20, class: "st-axis" }));
    svg.append(s("path", { d: `M${X(a) - 6},${top - 8} V${top - 18} H${X(b) + 6} V${top - 8}`, class: "st-bracket" }));
    if (!R || !SP) { svg.append(tx(px + PW / 2, (top + bot) / 2, "st-quiet-t", "result pending", "middle")); return; }
    const sets = R.sets.filter(x => x.kept !== false).sort((u, v) => classIdx(u.top_class, D.classes) - classIdx(v.top_class, D.classes) || (v.mass - u.mass));
    const names = s("g", { class: "st-names" });
    sets.forEach((st, q) => {
      const cy = top + 40 + rowH * (q + 0.5), T = rowH * 0.8 * (st.mass ?? 0) / maxMass;
      flatBand(svg, X(a) - 4, X(b) + 4, cy, T, st.class ?? Array(10).fill(0.1));
      names.append(tx((X(a) + X(b)) / 2, cy + 5, "st-setnum", KM ? String(st.label ?? "").replace(/^\w+:\s*/, "") : String(st.top_class ?? ""), "middle"));
      const tp = st.top?.[0], z = Math.min(30, rowH - 10);
      tp?.images.slice(0, 3).forEach((im, i) => svg.append(thumb(im, px + ax0 + axW + 12 + i * (z + 4), cy - z / 2, z, SP)));
    });
    svg.append(names);
  });
  svg.append(tx(0, H - 14, "st-s", KM ? "thickness = image count · (colour = class)" : "thickness = Σ_{x} w(x) · (colour = class)"));
  namesSwitch(svg, 3 * PW + 2 * gap - 120, H - 14);
  chi2Plot(svg, C, { x: 3 * (PW + gap) + 18, y: top, w: W - (3 * (PW + gap) + 18) - 4, h: bot - top }, { ring: KM ? 10 : null });
  body.replaceChildren(svg);
}

// χ² information kept, against the number of sets k. Reads either {curves: [{operator|bracket, partition, k, frac_bound|…}]}
// or {<bracket>: {<partition>: {k, frac_bound|…}}}. Bracket selector: all / early / late (the three panels).
const YF = ["frac_bound", "frac", "retained_frac", "fraction", "frac_total", "retained"];
function chi2Curves(C, bracket, match) {
  const out = {};
  const yOf = c => { for (const f of YF) if (Array.isArray(c[f])) return [f, c[f]]; return [null, null]; };
  if (Array.isArray(C?.curves)) {
    for (const c of C.curves) {
      const op = String(c.operator ?? c.bracket ?? c.range ?? "");
      if (match ? !match(op) : !op.includes(bracket) || (/prod/.test(op) && C.curves.some(d => String(d.operator ?? "").includes("avg_" + bracket)))) continue;
      const [f, y] = yOf(c); if (y) out[c.partition ?? c.method] = { k: c.k, y, f };
    }
  } else if (C?.[bracket]) for (const [p, c] of Object.entries(C[bracket])) { const [f, y] = yOf(c); if (y) out[p] = { k: c.k, y, f }; }
  return out;
}
function chi2Plot(svg, C, { x, y, w, h }, { match, sub, ring } = {}) {
  const g = s("g", {}); svg.append(g);
  svg.append(tx(x + w / 2, y - 46, "st-t", "χ² information kept", "middle"));
  if (sub) svg.append(tx(x + w / 2, y - 18, "st-s st-sm", sub, "middle"));
  const draw = bracket => {
    g.replaceChildren();
    g.append(box(x, y, w, h));
    const cv = C ? chi2Curves(C, bracket, match) : {};
    if (!Object.keys(cv).length) { g.append(tx(x + w / 2, y + h / 2, "st-quiet-t", "result pending", "middle")); return; }
    const px = x + 58, pw = w - 58 - 136, py = y + 52, ph = h - 52 - 50;
    const shown = (KM ? ["random", "kmeans", "fiedler", "class", "classes"] : ["random", "kmeans", "fiedler", "seba", "seba_cm", "class", "classes"]).map(k => cv[k]).filter(Boolean);
    const ks = shown.flatMap(c => c.k), kmin = Math.min(2, ...ks), kmax = Math.max(16, ...ks);
    const ys = shown.flatMap(c => c.y), frac = Object.values(cv)[0].f !== "retained";
    const ylo = frac ? 0 : 0, yhi = frac ? 1 : Math.max(...ys) * 1.05;
    const X = k => px + pw * (k - kmin) / (kmax - kmin), Y = v => py + ph * (1 - (v - ylo) / (yhi - ylo));
    [0, 0.5, 1].forEach(v => { const vv = ylo + v * (yhi - ylo); g.append(s("line", { x1: px, y1: Y(vv), x2: px + pw, y2: Y(vv), class: "st-grid" }), tx(px - 8, Y(vv) + 5, "st-col st-sm", frac ? String(vv) : vv.toFixed(2), "end")); });
    [kmin, 4, 8, 12, kmax].filter((v, i, a) => a.indexOf(v) === i).forEach(k => g.append(tx(X(k), py + ph + 22, "st-col st-sm", String(k), "middle")));
    g.append(tx(px + pw / 2, py + ph + 44, "st-s st-sm", KM ? "number of clusters k" : "number of sets k", "middle"));
    g.append(tx(px - 8, py - 18, "st-s st-sm", frac ? "share of the best possible" : "χ² kept"));
    const order = KM ? [["random", "random", "st-c-rand"], ["fiedler", "Fiedler cuts", "st-c-fied"], ["kmeans", "k-means", "st-c-seba"]]
      : [["random", "random", "st-c-rand"], ["kmeans", "k-means", "st-c-km"], ["fiedler", "Fiedler cuts", "st-c-fied"], ["seba", "SEBA, w > 0.5", "st-c-core"], ["seba_cm", "SEBA sets", "st-c-seba"]];
    const labs = [];
    for (const [key, lab, c] of order) {
      const cu = cv[key]; if (!cu) continue;
      g.append(s("path", { d: "M" + cu.k.map((k, i) => `${X(k)},${Y(cu.y[i])}`).join(" L"), class: "st-cur " + c }));
      cu.k.forEach((k, i) => g.append(s("circle", { cx: X(k), cy: Y(cu.y[i]), r: 2.6, class: "st-curd " + c })));
      labs.push([Y(cu.y.at(-1)), lab, c]);
    }
    const km = ring && cv.kmeans, ri = km ? km.k.indexOf(ring) : -1;                 // ?sets=kmeans: ring the k-means point that is drawn on the slide
    if (ri >= 0) g.append(s("circle", { cx: X(ring), cy: Y(km.y[ri]), r: 8, class: "st-km-ring" }), tx(X(ring), Y(km.y[ri]) - 14, "st-s st-sm st-acc", `shown, k = ${ring}`, "middle"));
    const cl = cv["class"] ?? cv["classes"];
    if (cl) { const kx = X(cl.k[0]), ky = Y(cl.y[0]); g.append(s("circle", { cx: kx, cy: ky, r: 6, class: "st-c-class" }), KM ? tx(kx - 10, ky + 24, "st-s st-sm", "classes", "end") : tx(kx, ky + 26, "st-s st-sm", "classes", "middle")); }
    labs.sort((a, b) => a[0] - b[0]).forEach((l, i, A) => { if (i && l[0] - A[i - 1][0] < 18) l[0] = A[i - 1][0] + 18; g.append(tx(px + pw + 8, l[0] + 5, "st-s st-sm " + l[2] + "-t", l[1])); });
  };
  if (match) return draw(null);
  // bracket selector
  const sel = s("g", { class: "st-sel" }); svg.append(sel);
  const opts = BRK.map(([key, nm], i) => { const t = tx(x + w / 2 + (i - 1) * 104, y - 16, "st-opt", key === "all" ? "all" : key, "middle"); t.addEventListener("click", () => pick(key)); sel.append(t); return [key, t]; });
  const pick = key => { opts.forEach(([k2, t]) => t.classList.toggle("on", k2 === key)); draw(key); };
  pick("all");
}

export const V2SETS = {
  "seba-intro": sebaIntro,
  "seba-build": sebaBuild,
  "seba-supra": (body, fig) => supraFigure(body, fig),
  "seba-train": (body, fig) => trainFigure(body, fig),
  "cm-sets": (body, fig) => cmFigure(body, fig),
};
