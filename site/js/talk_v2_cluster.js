// Talk tab, round 7: the two concept slides of step 4 (t-seba "Clustering", t-seba-build "Through Depth, Through Training").
// Figure names: "cluster-intro", "cluster-build". (The round-6b versions, sebaIntro / sebaBuild in talk_v2_sets.js, stay
// there unused.) Colour = class in the deck's toy palette (classes 0-3: airplane, car, bird, cat = blue, teal, amber, red,
// as on "Coupling the Layers"); the input followed through the figure is drawn in the foreground colour, not orange.
//   cluster-intro (t-seba)        cartoon: the joint embedding Φ(x, ℓ) with each input's points joined along depth (its
//                                 trajectory) → k-means → dashed cluster outlines around bundles of trajectory SEGMENTS
//                                 (input x passes from one cluster to the next) → the clusters along depth as bands, one
//                                 row each, thickness = points at that layer, strata = class, labelled with class names.
//   cluster-build (t-seba-build)  through depth (layers →) and through training (one layer, checkpoints ↓) → the same 𝓛
//                                 → k-means → clusters as bands over a range of layers / of checkpoints. Aside, boxed:
//                                 Coherent Modes (a bracket of layers, L̄ = mean of their Laplacians, clusters = sets of
//                                 inputs, the same at every layer of the bracket).
import { s, rng, tx, cls, net, resnet } from "./talk_v2_common.js";

const SPRITE = "assets/talk/sets/";
const NAMES = ["airplane", "car", "bird", "cat"];

function svgRoot(W, H, label) {
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "cl-svg", role: "img", "aria-label": label });
  svg.append(s("defs", {}, s("marker", { id: "cl-ah", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto" },
    s("path", { d: "M0,1 L10,5 L0,9 z", class: "cl-ahead" }))));
  return svg;
}
const arrow = (x1, y1, x2, y2) => s("line", { x1, y1, x2, y2, class: "cl-arrow", "marker-end": "url(#cl-ah)" });
const box = (x, y, w, h) => s("rect", { x, y, width: w, height: h, rx: 8, class: "cl-plot" });

// ---- a band: L slices at X(l), centre cy(l), thickness th(l), class fractions classAt(l) (10 numbers summing to 1).
// Smooth between slices (cubic, horizontal tangents). Returns the stratum cuts so a caller can find a class's stratum.
function band(parent, L, X, cy, th, classAt) {
  let lo = 0, hi = L - 1; while (lo < L - 1 && th(lo) <= 0) lo++; while (hi > 0 && th(hi) <= 0) hi--;
  lo = Math.max(0, lo - 1); hi = Math.min(L - 1, hi + 1);
  const cut = Array.from({ length: L }, (_, l) => { const T = th(l), row = classAt(l) ?? Array(10).fill(0.1); let acc = -T / 2; return [acc, ...row.map(f => (acc += (f || 0) * T))]; });
  const curve = (fy, rev) => {
    const idx = Array.from({ length: hi - lo + 1 }, (_, j) => lo + j); if (rev) idx.reverse();
    let d = ""; idx.forEach((l, j) => {
      const x = X(l), y = cy(l) + fy(l);
      if (!j) d += `${rev ? "L" : "M"}${x},${y}`;
      else { const lp = idx[j - 1], xm = (X(lp) + x) / 2; d += ` C${xm},${cy(lp) + fy(lp)} ${xm},${y} ${x},${y}`; }
    });
    return d;
  };
  const g = s("g", { class: "cl-band" });
  for (let c = 0; c < 10; c++) {
    let any = false; for (let l = lo; l <= hi; l++) if ((classAt(l)?.[c] ?? 0) * th(l) > 0.15) { any = true; break; }
    if (any) g.append(s("path", { d: curve(l => cut[l][c], false) + " " + curve(l => cut[l][c + 1], true) + " Z", fill: cls(c), class: "cl-strat" }));
  }
  g.append(s("path", { d: curve(l => cut[l][0], false) + " " + curve(l => cut[l][10], true) + " Z", class: "cl-edge" }));
  parent.append(g);
  return cut;
}
// class fractions of a list of class indices
const fracs = cs => { const v = Array(10).fill(0); cs.forEach(c => v[c] += 1 / cs.length); return v; };

// a padded, rounded outline around a set of points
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
// a smooth path through points (Catmull-Rom as cubic Béziers)
const smooth = P => {
  let d = `M${P[0][0]},${P[0][1]}`;
  for (let i = 0; i + 1 < P.length; i++) {
    const p0 = P[Math.max(0, i - 1)], p1 = P[i], p2 = P[i + 1], p3 = P[Math.min(P.length - 1, i + 2)];
    d += ` C${p1[0] + (p2[0] - p0[0]) / 6},${p1[1] + (p2[1] - p0[1]) / 6} ${p2[0] - (p3[0] - p1[0]) / 6},${p2[1] - (p3[1] - p1[1]) / 6} ${p2[0]},${p2[1]}`;
  }
  return d;
};

// ================================================================== t-seba: clustering the joint embedding (cartoon)
// 12 inputs (3 airplanes, 3 cars, 3 birds, 3 cats) × 8 layers = 96 points of the joint embedding. Early layers: every
// input near the middle, all together (cluster E). Then vehicles (V) and animals (A) part; later the animals split into
// birds (B) and cats (C). Each input leaves a cluster at its own layer, so the bands change thickness.
const NI = 12, NL = 8, ICL = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3];
const T1 = [3, 4, 3, 3, 3, 4, 3, 2, 3, 3, 3, 4];             // first layer (0-based) outside the early cluster
const T2 = [9, 9, 9, 9, 9, 9, 5, 6, 6, 5, 6, 6];             // first layer in the bird / cat cluster (animals only)
const FX = 9;                                                // the input followed: a cat, E → A → C
const E = 0, V = 1, A = 2, B = 3, C = 4;
const KC = (i, l) => l < T1[i] ? E : ICL[i] < 2 ? V : l < T2[i] ? A : ICL[i] === 2 ? B : C;
const PHI = (() => {
  const r = rng(23), rad = d => d * Math.PI / 180;
  const J = Array.from({ length: NI }, (_, i) => ({ a0: (i * 137.5 + 40 * r()) % 360, r0: 0.08 + 0.17 * Math.sqrt(r()), ja: r() - 0.5, jr: r() - 0.5 }));
  return Array.from({ length: NI }, (_, i) => Array.from({ length: NL }, (_, l) => {
    const k = KC(i, l), { a0, r0, ja, jr } = J[i], c = ICL[i];
    let th, R;
    if (k === E) { th = a0 + 7 * l * (i % 2 ? 1 : -1); R = r0 + 0.012 * l; }                  // mixed, near the middle
    else if (k === V) { th = (c ? 197 : 163) + ja * 14 + 4 * (l - T1[i]) * (c ? 1 : -1); R = 0.46 + 0.1 * (l - T1[i]) + jr * 0.08; }
    else if (k === A) { th = (c === 2 ? 10 : -10) + ja * 16; R = 0.44 + 0.07 * (l - T1[i]) + jr * 0.06; }
    else { th = (c === 2 ? 52 : -52) + ja * 14 + 5 * (l - T2[i]) * (c === 2 ? -1 : 1); R = 0.74 + 0.08 * (l - T2[i]) + jr * 0.06; }
    return [R * Math.cos(rad(th)), R * Math.sin(rad(th))];
  }));
})();

function clusterIntro(body) {
  const W = 1500, H = 470;
  const svg = svgRoot(W, H, "Cartoon, not data. The joint embedding: every input at every layer is one point Phi(x, layer); an input's points, joined in layer order, trace its path through the network. k-means cuts all the points into clusters; each cluster holds pieces of many paths, and the followed input x passes from an early cluster that holds every input, to an animals cluster, to a cats cluster. Right: the clusters along depth, one band per cluster, thickness = its number of points at each layer, coloured by class (airplane, car, bird, cat).");
  const Z = 330, TOP = 78, X1 = 10, X2 = 480, mid = TOP + Z / 2;
  const P = (x0, p) => [x0 + Z / 2 + p[0] * Z * 0.47, TOP + Z / 2 - p[1] * Z * 0.47];
  const paths = x0 => {
    const g = s("g");
    for (let i = 0; i < NI; i++) if (i !== FX) g.append(s("path", { d: smooth(PHI[i].map(p => P(x0, p))), stroke: cls(ICL[i]), class: "cl-traj" }));
    for (let i = 0; i < NI; i++) if (i !== FX) PHI[i].forEach(p => { const [x, y] = P(x0, p); g.append(s("circle", { cx: x, cy: y, r: 4.6, fill: cls(ICL[i]), class: "cl-pt" })); });
    g.append(s("path", { d: smooth(PHI[FX].map(p => P(x0, p))), class: "cl-traj-x-halo" }), s("path", { d: smooth(PHI[FX].map(p => P(x0, p))), stroke: cls(ICL[FX]), class: "cl-traj-x" }));
    PHI[FX].forEach(p => { const [x, y] = P(x0, p); g.append(s("circle", { cx: x, cy: y, r: 6, fill: cls(ICL[FX]), class: "cl-pt-x" })); });
    const [ex, ey] = P(x0, PHI[FX][NL - 1]);
    g.append(tx(ex + 12, ey + 22, "cl-x", "x"));
    svg.append(g);
  };
  // ---- the joint embedding
  svg.append(tx(X1 + Z / 2, TOP - 50, "cl-h", "joint embedding", "middle"), box(X1, TOP, Z, Z));
  paths(X1);
  svg.append(tx(X1 + Z / 2, TOP + Z + 40, "cl-m", "Φ(x, ℓ)", "middle"));
  // ---- k-means
  svg.append(arrow(X1 + Z + 18, mid, X2 - 18, mid), tx((X1 + Z + X2) / 2, mid - 16, "cl-t", "k-means", "middle"));
  // ---- the clusters
  svg.append(tx(X2 + Z / 2, TOP - 50, "cl-h", "clusters", "middle"), box(X2, TOP, Z, Z));
  for (const k of [E, V, A, B, C]) {
    const pts = []; for (let i = 0; i < NI; i++) for (let l = 0; l < NL; l++) if (KC(i, l) === k) pts.push(P(X2, PHI[i][l]));
    svg.append(s("path", { d: blob(pts, 13), class: "cl-outline" }));
  }
  paths(X2);
  svg.append(tx(X2 + Z / 2, TOP + Z + 40, "cl-m", "C_{1}, …, C_{k} ⊂ inputs × layers", "middle"));

  // ---- the clusters along depth: one band per cluster (rows), thickness = its points at each layer, strata = class
  const BX0 = 1000, P4 = 54, bX = l => BX0 + l * P4, SC = 6.5, ROWS = [E, A, C, B, V];
  const mem = (k, l) => { const m = []; for (let i = 0; i < NI; i++) if (KC(i, l) === k) m.push(i); return m; };
  const thick = k => l => mem(k, l).length * SC;
  const maxT = k => Math.max(...Array.from({ length: NL }, (_, l) => thick(k)(l)));
  const GAP = 20, tot = ROWS.reduce((a, k) => a + maxT(k), 0) + GAP * (ROWS.length - 1);
  const BOXX = BX0 - 40, BOXW = W - 8 - BOXX;
  svg.append(arrow(X2 + Z + 18, mid, BOXX - 14, mid));
  svg.append(tx(BOXX + BOXW / 2, TOP - 50, "cl-h", "clusters through depth", "middle"), box(BOXX, TOP, BOXW, Z));
  net(svg, { x: bX(0), y: TOP - 18, w: bX(NL - 1) - bX(0), h: 22, layers: NL, nodes: 3, r: 3.2 });
  let y = mid - tot / 2; const cyOf = {}, cuts = {};
  for (const k of ROWS) { const cy = y + maxT(k) / 2; cyOf[k] = cy; y += maxT(k) + GAP;
    cuts[k] = band(svg, NL, bX, () => cy, thick(k), l => { const m = mem(k, l); return m.length ? fracs(m.map(i => ICL[i])) : null; }); }
  // class names on the strata, at the right end of the bands that reach the last layer
  const Ll = NL - 1;
  for (const k of [C, B, V]) { const cut = cuts[k][Ll];
    for (let c = 0; c < 4; c++) if (cut[c + 1] - cut[c] > 1) {
      const t = tx(bX(Ll) + 14, cyOf[k] + (cut[c] + cut[c + 1]) / 2 + 6, "cl-cname", NAMES[c]); t.setAttribute("fill", cls(c)); svg.append(t);
    }
  }
  // input x through the bands: one point per layer, in its own cluster's row, inside its class stratum
  const hx = Array.from({ length: NL }, (_, l) => { const k = KC(FX, l), cut = cuts[k][l], c = ICL[FX]; return [bX(l), cyOf[k] + (cut[c] + cut[c + 1]) / 2]; });
  svg.append(s("path", { d: "M" + hx.map(p => p.join(",")).join(" L"), class: "cl-hop" }));
  hx.forEach(([x, y]) => svg.append(s("circle", { cx: x, cy: y, r: 4.4, class: "cl-hop-pt" })));
  svg.append(tx(hx[0][0] - 14, hx[0][1] + 8, "cl-x", "x", "end"));
  body.replaceChildren(svg);
}

// ================================================================== t-seba-build: two constructions, one 𝓛, k-means (+ Coherent Modes)
function clusterBuild(body) {
  const W = 1500, H = 640;
  const svg = svgRoot(W, H, "Two constructions, one method. Through depth: one trained ResNet-20, its layers as sheets from left to right, each input tied to itself at the next layer; the supra-Laplacian; k-means; clusters that each occupy a range of layers. Through training: one fixed layer of the same network, its training checkpoints as sheets running down the page, each input tied to itself at the next checkpoint; the same supra-Laplacian and k-means; clusters that each occupy a range of checkpoints. Aside, Coherent Modes: a chosen bracket of layers, their graph Laplacians averaged into one, L-bar; its clusters are sets of inputs, the same at every layer of the bracket.");
  const r = rng(7), NIn = 8, IC = [0, 0, 1, 1, 2, 2, 3, 3], grp = { 0: 0.12, 1: 0.37, 2: 0.63, 3: 0.88 }, HI = 2;
  const U = Array.from({ length: NIn }, () => [r(), r()]);
  const u = (i, f) => { const g = grp[IC[i]], st = Math.min(0.95, Math.max(0.05, g + (U[i][0] - .5) * 0.7)); return st * (1 - f) + (g + (U[i][0] - .5) * 0.07) * f; };
  const mat = (cx, cy, z) => {                       // the 𝓛 glyph: a block-tridiagonal matrix
    const b = z / 5;
    svg.append(s("rect", { x: cx - z / 2, y: cy - z / 2, width: z, height: z, class: "cl-mat" }));
    for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) if (Math.abs(i - j) <= 1) svg.append(s("rect", { x: cx - z / 2 + j * b + 1, y: cy - z / 2 + i * b + 1, width: b - 2, height: b - 2, class: i === j ? "cl-matd" : "cl-mato" }));
  };
  const dots = (pos, n) => {
    for (let i = 0; i < NIn; i++) for (let q = 0; q + 1 < n; q++) { const a = pos(q, i), b = pos(q + 1, i); svg.append(s("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: "cl-tie" + (i === HI ? " on" : "") })); }
    for (let i = 0; i < NIn; i++) for (let q = 0; q < n; q++) { const [x, y] = pos(q, i); svg.append(s("circle", { cx: x, cy: y, r: i === HI ? 5.5 : 4.2, fill: cls(IC[i]), class: "cl-sdot" + (i === HI ? " on" : "") })); }
  };
  // three cartoon clusters (the same in both rows): early, all inputs; then vehicles; then animals. counts[q] per class.
  const KL = [
    q => q <= 1 ? [2, 2, 2, 2] : q === 2 ? [0, 0, 2, 2] : null,
    q => q >= 2 ? [2, 2, 0, 0] : null,
    q => q >= 3 ? [0, 0, 2, 2] : null,
  ];
  const kBand = (parent, n, X, cys, sc) => KL.forEach((f, k) => band(parent, n, X, () => cys[k], q => (f(q) ?? [0]).reduce((a, b) => a + b, 0) * sc,
    q => { const v = f(q); if (!v) return null; const t = v.reduce((a, b) => a + b, 0), o = Array(10).fill(0); v.forEach((x, c) => o[c] = x / t); return o; }));
  const lab = 24, LX = 690, BX = 820;
  // ---------------- row A: through depth (layers left to right)
  const yA = 170;
  svg.append(tx(lab, yA - 6, "cl-h", "through depth"), tx(lab, yA + 24, "cl-s", "layers →"));
  const nS = 5, SX = q => 240 + q * 66, SW = 36, SK = 20, SH = 118, SY = yA - SH / 2 - SK / 2;
  resnet(svg, { x: SX(0) + SW / 2 - 33, y: SY - 22, w: 66 * nS, stages: [[2, 1], [2, 2], [1, 4]], h: 16 });
  const posA = (q, i) => { const v = 0.1 + 0.8 * u(i, q / (nS - 1)), w = 0.2 + 0.6 * U[i][1]; return [SX(q) + SW * w, SY + SK * (1 - w) + SH * v]; };
  for (let q = 0; q < nS; q++) svg.append(s("path", { d: `M${SX(q)},${SY + SK}L${SX(q) + SW},${SY}V${SY + SH}L${SX(q)},${SY + SK + SH}Z`, class: "cl-sheet" }));
  dots(posA, nS);
  svg.append(arrow(SX(nS - 1) + SW + 16, yA, LX - 50, yA)); mat(LX, yA, 70);
  svg.append(tx(LX, yA + 66, "cl-m", "𝓛", "middle"));
  svg.append(arrow(LX + 48, yA, BX - 12, yA), tx((LX + 48 + BX - 12) / 2, yA - 14, "cl-s", "k-means", "middle"));
  const GX = BX + 14, GP = 46, gA = s("g");
  kBand(gA, nS, q => GX + q * GP, [yA - 40, yA + 6, yA + 46], 3.6); svg.append(gA);
  svg.append(tx(GX + 2 * GP, yA - 88, "cl-m", "C ⊂ inputs × layers", "middle"));

  // ---------------- row B: through training (one layer; checkpoints run DOWN the page)
  const yB0 = 330;
  svg.append(s("line", { x1: 20, y1: yB0 - 28, x2: 1040, y2: yB0 - 28, class: "cl-rule" }));
  svg.append(tx(lab, yB0 + 96, "cl-h", "through training"), tx(lab, yB0 + 126, "cl-s", "one layer,"), tx(lab, yB0 + 150, "cl-s", "checkpoints ↓"));
  const nC = 4, CH = 24, CK = 20, CW = 256, CX = 240, CY = q => yB0 + 52 + q * 64;
  const netB = resnet(svg, { x: CX + 10, y: yB0 + 8, w: CW - 10, stages: [[2, 1], [2, 2], [2, 4]], h: 16, on: [3] });
  svg.append(s("line", { x1: netB.block(3), y1: yB0 + 12, x2: netB.block(3), y2: CY(0) - 4, class: "cl-drop" }));
  const posB = (q, i) => { const v = 0.06 + 0.88 * u(i, q / (nC - 1)), w = 0.25 + 0.5 * U[i][1]; return [CX + CK * (1 - w) + CW * v, CY(q) + CH * w]; };
  for (let q = 0; q < nC; q++) svg.append(s("path", { d: `M${CX + CK},${CY(q)}H${CX + CK + CW}L${CX + CW},${CY(q) + CH}H${CX}Z`, class: "cl-sheet" }));
  dots(posB, nC);
  const yB = (CY(0) + CY(nC - 1) + CH) / 2;
  svg.append(arrow(CX + CK + CW + 22, yB, LX - 50, yB)); mat(LX, yB, 70);
  svg.append(tx(LX, yB + 66, "cl-m", "same 𝓛", "middle"));
  svg.append(arrow(LX + 48, yB, BX - 12, yB), tx((LX + 48 + BX - 12) / 2, yB - 14, "cl-s", "k-means", "middle"));
  // the same bands, running down the page: x and y swapped
  const VT = CY(0) + CH / 2, VP = (CY(nC - 1) - CY(0)) / (nC - 1), gB = s("g", { transform: "matrix(0 1 1 0 0 0)" });
  kBand(gB, nC, q => VT + q * VP, [BX + 30, BX + 76, BX + 116], 3.6); svg.append(gB);
  svg.append(tx(BX + 76, VT - 44, "cl-m", "C ⊂ inputs × checkpoints", "middle"));

  // ---------------- aside: Coherent Modes (boxed; its own network glyph on top)
  const IX = 1100, IW = W - IX - 6, ic = IX + IW / 2;
  svg.append(s("rect", { x: IX, y: 18, width: IW, height: H - 30, rx: 14, class: "cl-aside" }));
  svg.append(tx(IX + 22, 56, "cl-h", "Coherent Modes"), tx(IX + IW - 20, 56, "cl-tag", "aside", "end"));
  const nG = 5, gp = 62, gw = 28, gk = 14, gh = 76, gx = k => ic - (nG - 1) * gp / 2 + k * gp - gw / 2, gy = 140, br = [1, 3];
  resnet(svg, { x: gx(0) + gw / 2 - gp / 2, y: 104, w: gp * nG, stages: [[2, 1], [2, 2], [1, 4]], h: 16, on: [1, 2, 3] });
  const sheet = (x, y, w, h, k, cl) => svg.append(s("path", { d: `M${x},${y + k}L${x + w},${y}V${y + h}L${x},${y + k + h}Z`, class: "cl-sheet" + (cl ? " " + cl : "") }));
  // inputs that stay together over the bracket: each keeps its place, give or take a little, at every layer
  const V0 = [0.10, 0.22, 0.34, 0.44, 0.58, 0.70, 0.80, 0.90], SETOF = [0, 0, 0, 0, 1, 1, 1, 1];
  const posG = (x, y, w, h, k, kk, i) => { const v = V0[i] + 0.05 * Math.sin(2.1 * i + 1.7 * kk), q = 0.25 + 0.5 * U[i][1]; return [x + w * q, y + k * (1 - q) + h * v]; };
  for (let k = 0; k < nG; k++) {
    const inB = k >= br[0] && k <= br[1]; sheet(gx(k), gy, gw, gh, gk, inB ? "" : "cl-faint");
    for (let i = 0; i < NIn; i++) { const [x, y] = posG(gx(k), gy, gw, gh, gk, k, i); svg.append(s("circle", { cx: x, cy: y, r: 3.2, fill: cls(IC[i]), class: "cl-sdot" + (inB ? "" : " cl-faint") })); }
  }
  svg.append(s("path", { d: `M${gx(br[0]) - 8},${gy - 2} V${gy - 10} H${gx(br[1]) + gw + 8} V${gy - 2}`, class: "cl-bracket" }));
  // averaged Laplacian
  const fy0 = gy + gh + gk + 10;
  svg.append(arrow(ic, fy0, ic, fy0 + 36));
  svg.append(tx(ic, fy0 + 74, "cl-m cl-big", "L̄ = ⅓ (L_{2} + L_{3} + L_{4})", "middle"));
  svg.append(arrow(ic, fy0 + 90, ic, fy0 + 126), tx(ic + 14, fy0 + 114, "cl-s", "k-means"));
  // clusters: sets of inputs, the same at every layer of the bracket (states, layer to layer)
  const cy0 = fy0 + 142, cw = 50, ch = 132, ck = 16, cp = 100, cx = k => ic - 16 - cp + k * cp - cw / 2;
  const hulls = [[], []], PP = [0, 1, 2].map(k => Array.from({ length: NIn }, (_, i) => posG(cx(k), cy0, cw, ch, ck, k + 1, i)));
  PP.forEach((_, k) => sheet(cx(k), cy0, cw, ch, ck, ""));
  [0, 1].forEach(sg => PP.forEach(P => hulls[sg].push(P.filter((_, i) => SETOF[i] === sg))));
  // ribbons: each set joined to itself at the next layer of the bracket
  [0, 1].forEach(sg => { for (let k = 0; k < 2; k++) {
    const a = hulls[sg][k], b = hulls[sg][k + 1], ya = a.map(p => p[1]), yb = b.map(p => p[1]), xa = Math.max(...a.map(p => p[0])) + 9, xb = Math.min(...b.map(p => p[0])) - 9;
    svg.append(s("path", { d: `M${xa},${Math.min(...ya) - 4} L${xb},${Math.min(...yb) - 4} L${xb},${Math.max(...yb) + 4} L${xa},${Math.max(...ya) + 4} Z`, class: "cl-ribbon" }));
  } });
  [0, 1].forEach(sg => hulls[sg].forEach(pts => svg.append(s("path", { d: blob(pts, 9), class: "cl-outline cl-set" + sg }))));
  PP.forEach(P => P.forEach(([x, y], i) => svg.append(s("circle", { cx: x, cy: y, r: 4.6, fill: cls(IC[i]), class: "cl-sdot" }))));
  const lx = cx(2) + cw + 16;
  [0, 1].forEach(sg => { const pts = hulls[sg][2], my = pts.reduce((a, p) => a + p[1], 0) / pts.length; svg.append(tx(lx, my + 7, "cl-m", `C_{${sg + 1}}`)); });
  svg.append(tx(ic, cy0 + ch + ck + 34, "cl-m", "C ⊂ inputs", "middle"));
  svg.append(tx(ic, cy0 + ch + ck + 60, "cl-s", "the same inputs at every layer", "middle"));
  body.replaceChildren(svg);
}

export const V2CLUSTER = { "cluster-intro": clusterIntro, "cluster-build": clusterBuild };
