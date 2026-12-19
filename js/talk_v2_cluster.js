// Talk tab, round 8: the two concept slides of step 4 (t-seba "Clustering", t-seba-build "Through Depth, Through Training").
// Figure names: "cluster-intro", "cluster-build". Colour = class in the deck's toy palette (classes 0-3: airplane, car,
// bird, cat = blue, teal, amber, red); cluster = a ring in the data slides' k-means palette (--st-k*); accent orange only
// for what is pointed at (the lit layer, the followed input).
//   cluster-intro (t-seba)        cartoon, one cycle (Play/Pause): a network across the top, its layer lit as the
//                                 joint embedding's paths are drawn layer by layer (colour = class) → k-means → the same
//                                 paths recoloured by cluster, layer by layer → one band per cluster ("cluster 1" … "cluster
//                                 5"), layers left to right, strata = class; under the clusters, what the χ² information
//                                 is between (a point X, one random-walk step, Y) and two bars: the information about Y
//                                 in the point X, and in its cluster B(X) (kept | lost, from the cartoon's coordinates).
//   cluster-build (t-seba-build)  through depth (layers →) and through training (one layer, checkpoints ↓) → the same 𝓛
//                                 → k-means → clusters as bands over a range of layers / of checkpoints. Aside, boxed,
//                                 left to right on the divider: ResNet, a bracket of layers and their graphs → L̄ → one
//                                 graph on the inputs, nodes ringed by cluster.
import { s, el, rng, tx, cls, net, resnet, cycle } from "./talk_v2_common.js";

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

// ================================================================== t-seba: clustering the joint embedding (cartoon)
// 12 inputs (3 airplanes, 3 cars, 3 birds, 3 cats) × 8 layers = 96 points of the joint embedding. Early layers: every
// input near the middle, all together (cluster E). Then vehicles (V, to the left) and animals (A, to the right) part;
// later the animals split into birds (B, up) and cats (C, down). Each input keeps its own direction (no crossings), and
// leaves a cluster at its own layer, so the bands change thickness.
const NI = 12, NL = 8, ICL = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3];
const T1 = [3, 4, 3, 3, 3, 4, 3, 2, 3, 3, 3, 4];             // first layer (0-based) outside the early cluster
const T2 = [9, 9, 9, 9, 9, 9, 5, 6, 6, 5, 6, 6];             // first layer in the bird / cat cluster (animals only)
const LANE = [203, 213, 223, 137, 147, 157, 12, 22, 32, -12, -22, -32];   // each input's own direction (degrees)
const E = 0, V = 1, A = 2, B = 3, C = 4;
const KC = (i, l) => l < T1[i] ? E : ICL[i] < 2 ? V : l < T2[i] ? A : ICL[i] === 2 ? B : C;
const PHI = (() => {
  const rad = d => d * Math.PI / 180;
  return Array.from({ length: NI }, (_, i) => Array.from({ length: NL }, (_, l) => {
    const k = KC(i, l), a = LANE[i], c = ICL[i];
    let th, R;
    if (k === E) { th = a; R = 0.05 + 0.035 * l; }
    else if (k === V) { th = 180 + (a - 180) * 0.8; R = 0.36 + 0.1 * (l - T1[i]); }
    else if (k === A) { th = a * 0.55; R = 0.36 + 0.06 * (l - T1[i]); }
    else { th = (c === 2 ? 50 : -50) + (a - (c === 2 ? 22 : -22)) * 0.7; R = 0.64 + 0.09 * (l - T2[i]); }
    return [R * Math.cos(rad(th)), R * Math.sin(rad(th))];
  }));
})();
// χ² information kept by the five clusters: for uniform weights, the between-cluster share of the variance of the
// embedding coordinates (the coarse-graining identity: lost = π-weighted within-cluster spread of Φ)
const KEPT = (() => {
  const all = PHI.flat(), mean = Q => [0, 1].map(d => Q.reduce((a, p) => a + p[d], 0) / Q.length);
  const ss = (Q, m) => Q.reduce((a, p) => a + (p[0] - m[0]) ** 2 + (p[1] - m[1]) ** 2, 0);
  let within = 0;
  for (let k = 0; k < 5; k++) { const Q = []; for (let i = 0; i < NI; i++) for (let l = 0; l < NL; l++) if (KC(i, l) === k) Q.push(PHI[i][l]); within += ss(Q, mean(Q)); }
  return 1 - within / ss(all, mean(all));
})();
// cluster colours: the data slides' k-means ring palette (--st-k*), never the class palette
const KCOL = [2, 0, 10, 5, 4].map(j => `var(--st-k${j})`);
// one segment (point i to i+1) of the Catmull-Rom curve through P
const segD = (P, i) => {
  const p0 = P[Math.max(0, i - 1)], p1 = P[i], p2 = P[i + 1], p3 = P[Math.min(P.length - 1, i + 2)], f = v => v.toFixed(1);
  return `M${f(p1[0])},${f(p1[1])} C${f(p1[0] + (p2[0] - p0[0]) / 6)},${f(p1[1] + (p2[1] - p0[1]) / 6)} ${f(p2[0] - (p3[0] - p1[0]) / 6)},${f(p2[1] - (p3[1] - p1[1]) / 6)} ${f(p2[0])},${f(p2[1])}`;
};
const clamp01 = v => Math.max(0, Math.min(1, v));

// one Play/Pause button (talk.js places it); runs by itself while on screen, pauses on the current frame
function player(body, host, frame, opts) {
  const b = el("button", "pf-btn pf-play", "Pause"); b.type = "button"; body.append(b);
  let run = cycle(host, frame, opts);
  b.addEventListener("click", () => {
    if (run) { run.stop(); run = null; b.textContent = "Play"; }
    else { run = cycle(host, frame, opts); b.textContent = "Pause"; }
  });
}

function clusterIntro(body) {
  const W = 1500, H = 584;
  const svg = svgRoot(W, H, "Cartoon, not data. A network across the top. Left, the joint embedding: every input at every layer is one point; each input's points, joined in layer order, trace its path, drawn layer by layer, coloured by class. Middle: k-means cuts all the points into five clusters; the same paths are recoloured by cluster, so one path can pass from one cluster to another. Under it, one bar: the chi-squared information this clustering keeps and loses. Right: one band per cluster, cluster 1 to cluster 5, layers left to right, thickness = its number of points at each layer, coloured by class.");
  const Z = 320, TOP = 150, X1 = 10, X2 = 470, mid = TOP + Z / 2;
  // fit the embedding into a panel (same scale on both axes)
  const all = PHI.flat(), lo = [0, 1].map(d => Math.min(...all.map(p => p[d]))), hi = [0, 1].map(d => Math.max(...all.map(p => p[d])));
  const sc = (Z - 56) / Math.max(hi[0] - lo[0], hi[1] - lo[1]), off = [0, 1].map(d => (Z - sc * (hi[d] - lo[d])) / 2);
  const P = (x0, p) => [x0 + off[0] + (p[0] - lo[0]) * sc, TOP + off[1] + (hi[1] - p[1]) * sc];

  // ---- the network, across the top: the source of all three panels; its active layer lit in step with the drawing
  const NW = 420, nx = W / 2 - NW / 2, ny = 46;
  const gl = net(svg, { x: nx, y: ny, w: NW, h: 36, layers: NL, nodes: 3, r: 4 });
  svg.append(tx(nx - 22, ny + 7, "cl-netlab", "network", "end"));
  const layLab = tx(nx + NW + 24, ny + 7, "cl-lay", ""); svg.append(layLab);
  const gnodes = [...gl.g.querySelectorAll(".v2-net-n")];

  // ---- panel 1: the joint embedding, paths drawn layer by layer (colour = class)
  const drawPaths = (x0, colourOf, ringOf) => {
    const g = s("g"), segs = [], pts = [];
    for (let i = 0; i < NI; i++) {
      const Q = PHI[i].map(p => P(x0, p));
      for (let l = 0; l + 1 < NL; l++) { const e = s("path", { d: segD(Q, l), stroke: colourOf(i, l), pathLength: 1, class: "cl-seg" }); g.append(e); segs.push({ e, l, i }); }
    }
    for (let i = 0; i < NI; i++) PHI[i].forEach((p, l) => {
      const [x, y] = P(x0, p);
      const e = ringOf ? s("circle", { cx: x.toFixed(1), cy: y.toFixed(1), r: 5, stroke: ringOf(i, l), class: "cl-ring" })
                       : s("circle", { cx: x.toFixed(1), cy: y.toFixed(1), r: 5, fill: colourOf(i, l), class: "cl-pt" });
      g.append(e); pts.push({ e, l, i });
    });
    svg.append(g);
    return { g, segs, pts };
  };
  svg.append(tx(X1 + Z / 2, TOP - 24, "cl-h", "joint embedding", "middle"), box(X1, TOP, Z, Z));
  const p1 = drawPaths(X1, i => cls(ICL[i]));
  // colour = class legend, under the panel that introduces the class colours
  { const ly = TOP + Z + 40, g = s("g");
    g.append(tx(X1, ly, "cl-key", "colour = class"));
    let x = X1; NAMES.forEach((nm, c) => { g.append(s("circle", { cx: x + 7, cy: ly + 28, r: 6, fill: cls(c) })); const t = tx(x + 18, ly + 34, "cl-key", nm); g.append(t); x += 18 + nm.length * 9.6 + 22; });
    svg.append(g); }

  // ---- k-means → panel 2: the same paths, then recoloured by cluster (segments and rings take the cluster's colour)
  svg.append(arrow(X1 + Z + 16, mid, X2 - 16, mid), tx((X1 + Z + X2) / 2, mid - 16, "cl-t", "k-means", "middle"));
  svg.append(tx(X2 + Z / 2, TOP - 24, "cl-h", "clusters", "middle"), box(X2, TOP, Z, Z));
  const p2a = drawPaths(X2, i => cls(ICL[i]));
  const p2b = drawPaths(X2, (i, l) => KC(i, l) === KC(i, l + 1) ? KCOL[KC(i, l)] : "var(--mute)", (i, l) => KCOL[KC(i, l)]);
  p2b.segs.forEach(({ e, i, l }) => { if (KC(i, l) !== KC(i, l + 1)) e.classList.add("cl-seg-x"); });

  // χ² information, in two small pieces under the clusters (drawn here, placed once BOXX is known):
  //   under the middle panel: a point X, one random-walk step, where it lands Y  (what the information is between)
  //   under the bands: the χ² information about Y in the point X (the whole bar) and in its cluster B(X) (kept | lost;
  //   the kept share is computed from the cartoon's own coordinates). X, Y, B(X) coloured as on Coarse-Graining.
  const cy0 = TOP + Z + 30, gchi = s("g", { class: "cl-chi" });
  const sym = (x, y, str, c, anchor) => tx(x, y, "cl-sym " + c, str, anchor);
  { const y = cy0 + 34, xa = X2 + 60, xb = X2 + Z - 60;
    gchi.append(s("circle", { cx: X2 + 12, cy: y, r: 7, class: "cl-xd" }), sym(X2 + 28, y + 7, "X", "cl-x"),
                arrow(xa, y, xb, y), tx((xa + xb) / 2, y - 12, "cl-key", "one random-walk step", "middle"),
                s("circle", { cx: X2 + Z - 40, cy: y, r: 7, class: "cl-yd" }), sym(X2 + Z - 24, y + 7, "Y", "cl-y")); }
  const chiBars = x0 => {
    const lw = 196, bw = 290, bh = 24, bx = x0 + lw, y1 = cy0 + 18, y2 = y1 + bh + 10, kw = bw * KEPT;
    const head = tx(x0, cy0 + 4, "cl-key", "χ^{2} information about "); head.append(s("tspan", { class: "cl-sym cl-y" }, "Y"));
    const l1 = tx(x0, y1 + bh / 2 + 6, "cl-key", "in the point "); l1.append(s("tspan", { class: "cl-sym cl-x" }, "X"));
    const l2 = tx(x0, y2 + bh / 2 + 6, "cl-key", "in its cluster "); l2.append(s("tspan", { class: "cl-sym cl-b" }, "B(X)"));
    gchi.append(head, l1, l2,
      s("rect", { x: bx, y: y1, width: bw, height: bh, class: "cl-kept" }), s("rect", { x: bx, y: y1, width: bw, height: bh, class: "cl-chibox" }),
      s("rect", { x: bx, y: y2, width: kw, height: bh, class: "cl-kept" }), s("rect", { x: bx, y: y2, width: bw, height: bh, class: "cl-chibox" }),
      tx(bx + 10, y2 + bh / 2 + 6, "cl-kept-t", "kept"), tx(bx + bw + 10, y2 + bh / 2 + 6, "cl-key", "lost"));
  };

  // ---- panel 3: one band per cluster (rows), layers left to right, thickness = its points at each layer, strata = class
  const BOXX = 930, BOXW = W - 6 - BOXX, BX0 = BOXX + 36, P4 = 50, bX = l => BX0 + l * P4, SC = 5.6, ROWS = [E, V, A, B, C];
  chiBars(BOXX); svg.append(gchi);
  const mem = (k, l) => { const m = []; for (let i = 0; i < NI; i++) if (KC(i, l) === k) m.push(i); return m; };
  const thick = k => l => mem(k, l).length * SC;
  const maxT = k => Math.max(...Array.from({ length: NL }, (_, l) => thick(k)(l)));
  const GAP = 18, tot = ROWS.reduce((a, k) => a + maxT(k), 0) + GAP * (ROWS.length - 1);
  svg.append(arrow(X2 + Z + 16, mid, BOXX - 16, mid));
  svg.append(tx(BOXX + BOXW / 2, TOP - 24, "cl-h", "clusters", "middle"), box(BOXX, TOP, BOXW, Z));
  const clipR = s("rect", { x: BOXX, y: TOP, width: 0, height: Z });
  svg.querySelector("defs").append(s("clipPath", { id: "cl-reveal" }, clipR));
  const gB = s("g", { "clip-path": "url(#cl-reveal)" }), gL = s("g", { class: "cl-fade" });
  let y = mid - 14 - tot / 2;
  ROWS.forEach((k, n) => {
    const cy = y + maxT(k) / 2; y += maxT(k) + GAP;
    band(gB, NL, bX, () => cy, thick(k), l => { const m = mem(k, l); return m.length ? fracs(m.map(i => ICL[i])) : null; });
    let last = NL - 1; while (!mem(k, last).length) last--;
    const lx = bX(Math.min(NL - 1, last + 1)) + 22;
    gL.append(s("circle", { cx: lx, cy, r: 6.5, stroke: KCOL[k], class: "cl-ring" }), tx(lx + 14, cy + 6, "cl-cl", `cluster ${n + 1}`));
  });
  svg.append(gB, gL);
  // depth axis under the bands
  const ay = TOP + Z - 26;
  svg.append(arrow(bX(0), ay, bX(NL - 1), ay), tx(bX(NL - 1) + 12, ay + 6, "cl-key", "layer"));

  // ---- one cycle: paths draw → recolour by cluster → bands and χ² appear → hold
  const DUR = 14, uneased = u => u < 0.5 ? Math.sqrt(u / 2) : 1 - Math.sqrt((1 - u) / 2);
  const phase = (t, a, b) => clamp01((t - a) / (b - a));
  const light = l => { gnodes.forEach(n => n.classList.toggle("on", l != null && +n.dataset.k === l)); layLab.textContent = l == null ? "" : `layer ${l + 1}`; };
  const grow = (P, lam) => {
    P.segs.forEach(({ e, l }) => { const f = clamp01(lam - l); e.style.strokeDashoffset = (1 - f).toFixed(3); e.style.opacity = f > 0 ? "" : 0; });
    P.pts.forEach(({ e, l }) => { e.style.opacity = lam >= l - 0.02 ? "" : 0; });
  };
  const frame = u => {
    const t = uneased(u) * DUR;
    const lam = phase(t, 0.3, 5.3) * (NL - 1);                // paths grow, both panels
    const rho = phase(t, 6.0, 9.6) * NL;                      // recolour, layer by layer
    const beta = phase(t, 10.2, 12.8);                        // bands revealed left to right
    const chi = phase(t, 12.6, 13.6);
    grow(p1, lam); grow(p2a, lam);
    p2a.pts.forEach(({ e, l }) => { if (lam >= l - 0.02) e.style.opacity = (1 - clamp01(rho - l)).toFixed(3); });
    p2a.segs.forEach(({ e, l }) => { if (lam > l) e.style.opacity = (1 - clamp01(rho - l - 0.5)).toFixed(3); });
    p2b.pts.forEach(({ e, l }) => { e.style.opacity = clamp01(rho - l).toFixed(3); });
    p2b.segs.forEach(({ e, l }) => { e.style.opacity = clamp01(rho - l - 0.5).toFixed(3); });
    clipR.setAttribute("width", (beta >= 1 ? BOXW : bX(0) - BOXX + beta * (NL - 1) * P4).toFixed(1));
    gL.style.opacity = phase(t, 12.2, 12.9).toFixed(3);
    gchi.style.opacity = chi.toFixed(3);
    light(t < 5.4 && t > 0.3 ? Math.round(lam) : t > 6 && t < 9.7 ? Math.min(NL - 1, Math.floor(rho)) : t > 10.2 && t < 12.9 ? Math.round(beta * (NL - 1)) : null);
  };
  body.replaceChildren(svg);
  player(body, svg, frame, { dur: DUR, hold: 7, lead: 0.8 });
}

// ================================================================== t-seba-build: two constructions, one 𝓛, k-means (+ Coherent Modes)
function clusterBuild(body) {
  const W = 1640, H = 640;
  const svg = svgRoot(W, H, "Two constructions, one method. Through depth: one trained ResNet-20, its layers as sheets from left to right, each input tied to itself at the next layer; the supra-Laplacian; k-means; clusters that each occupy a range of layers. Through training: one fixed layer of the same network, its training checkpoints as sheets running down the page, each input tied to itself at the next checkpoint; the same supra-Laplacian and k-means; clusters that each occupy a range of checkpoints. Aside, Coherent Modes: a chosen bracket of layers, their graph Laplacians averaged into one, L-bar; its clusters are sets of inputs, the same at every layer of the bracket.");
  const r = rng(7), NIn = 8, IC = [0, 0, 1, 1, 2, 2, 3, 3], grp = { 0: 0.12, 1: 0.37, 2: 0.63, 3: 0.88 }, HI = 2;
  const U = Array.from({ length: NIn }, () => [r(), r()]);
  const u = (i, f) => { const g = grp[IC[i]], st = Math.min(0.95, Math.max(0.05, g + (U[i][0] - .5) * 0.7)); return st * (1 - f) + (g + (U[i][0] - .5) * 0.07) * f; };
  const mat = (cx, cy, z) => {                       // the 𝓛 glyph: a block-tridiagonal matrix
    const b = z / 5;
    svg.append(s("rect", { x: cx - z / 2, y: cy - z / 2, width: z, height: z, class: "cl-mat" }));
    for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) if (Math.abs(i - j) <= 1) svg.append(s("rect", { x: cx - z / 2 + j * b + 1, y: cy - z / 2 + i * b + 1, width: b - 2, height: b - 2, class: i === j ? "cl-matd" : "cl-mato" }));
  };
  // the followed input (HI) as on "Coupling the Layers": its ties and a ring round each of its dots in the accent
  // colour, drawn last so that no other dot covers it; ring and dot share one centre
  const dots = (pos, n) => {
    const order = [...Array(NIn).keys()].filter(i => i !== HI).concat(HI);
    for (const i of order) for (let q = 0; q + 1 < n; q++) { const a = pos(q, i), b = pos(q + 1, i); svg.append(s("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: "cl-tie" + (i === HI ? " on" : "") })); }
    for (const i of order) for (let q = 0; q < n; q++) { const [x, y] = pos(q, i); svg.append(s("circle", { cx: x, cy: y, r: 4.2, fill: cls(IC[i]), class: "cl-sdot" })); }
    for (let q = 0; q < n; q++) { const [x, y] = pos(q, HI); svg.append(s("circle", { cx: x, cy: y, r: 7, class: "cl-ring-a" })); }
  };
  // three cartoon clusters (the same in both rows): early, all inputs; then vehicles; then animals. counts[q] per class.
  const KL = [
    q => q <= 1 ? [2, 2, 2, 2] : q === 2 ? [0, 0, 2, 2] : null,
    q => q >= 2 ? [2, 2, 0, 0] : null,
    q => q >= 3 ? [0, 0, 2, 2] : null,
  ];
  const kBand = (parent, n, X, cys, sc) => KL.forEach((f, k) => band(parent, n, X, () => cys[k], q => (f(q) ?? [0]).reduce((a, b) => a + b, 0) * sc,
    q => { const v = f(q); if (!v) return null; const t = v.reduce((a, b) => a + b, 0), o = Array(10).fill(0); v.forEach((x, c) => o[c] = x / t); return o; }));
  const lab = 24, LX = 640, BX = 760;
  // ---------------- row A: through depth (layers left to right)
  const yA = 170;
  svg.append(tx(lab, yA - 6, "cl-h", "through depth"), tx(lab, yA + 24, "cl-s", "layers →"));
  const nS = 5, SX = q => 240 + q * 66, SW = 36, SK = 20, SH = 118, SY = yA - SH / 2 - SK / 2;
  resnet(svg, { x: SX(0) + SW / 2 - 33, y: SY - 22, w: 66 * nS, stages: [[2, 1], [2, 2], [1, 4]], h: 16, label: "ResNet" });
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
  svg.append(s("line", { x1: 20, y1: yB0 - 28, x2: 975, y2: yB0 - 28, class: "cl-rule" }));
  svg.append(tx(lab, yB0 + 96, "cl-h", "through training"), tx(lab, yB0 + 126, "cl-s", "one layer,"), tx(lab, yB0 + 150, "cl-s", "checkpoints ↓"));
  const nC = 4, CH = 24, CK = 20, CW = 256, CX = 240, CY = q => yB0 + 52 + q * 64;
  const netB = resnet(svg, { x: CX + 10, y: yB0 + 8, w: CW - 10, stages: [[2, 1], [2, 2], [2, 4]], h: 16, on: [3], label: "ResNet" });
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

  // ---------------- aside: Coherent Modes (boxed), read left to right and centred on the divider between the rows:
  // the ResNet with a bracket of layers and their graphs → L̄ (on the arrow) → one graph on the inputs, nodes ringed
  // in the colour of their cluster (rings = cluster, as on the data slides)
  const IX = 990, IW = W - IX - 6, YD = yB0 - 28, AT = YD - 178, AH = 280;
  svg.append(s("rect", { x: IX, y: AT, width: IW, height: AH, rx: 14, class: "cl-aside" }));
  svg.append(tx(IX + 22, AT + 38, "cl-h", "Coherent Modes"), tx(IX + IW - 20, AT + 38, "cl-tag", "aside", "end"));
  const gp = 40, gw = 26, gk = 12, gh = 84, g0 = IX + 24, gx = k => g0 + k * gp + (gp - gw) / 2, gy = YD - gh / 2 - gk / 2 + 14, br = [1, 3], nG = 5;
  const gnet = resnet(svg, { x: g0, y: gy - 32, w: gp * nG, stages: [[2, 1], [2, 2], [1, 4]], h: 14, on: [1, 2, 3] });
  svg.append(tx(g0 - 4, gnet.top - 4, "v2-net-lab", "ResNet"));
  const sheet = (x, y, w, h, k, cl) => svg.append(s("path", { d: `M${x},${y + k}L${x + w},${y}V${y + h}L${x},${y + k + h}Z`, class: "cl-sheet" + (cl ? " " + cl : "") }));
  // inputs that stay together over the bracket: each keeps its place, give or take a little, at every layer
  const V0 = [0.10, 0.22, 0.34, 0.44, 0.58, 0.70, 0.80, 0.90], SETOF = [0, 0, 0, 0, 1, 1, 1, 1];
  const posG = (x, y, w, h, k, kk, i) => { const v = V0[i] + 0.05 * Math.sin(2.1 * i + 1.7 * kk), q = 0.25 + 0.5 * U[i][1]; return [x + w * q, y + k * (1 - q) + h * v]; };
  const knn = (P, m) => { const E = new Set(); P.forEach((p, i) => P.map((q, j) => [j, (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2]).filter(([j]) => j !== i).sort((a, b) => a[1] - b[1]).slice(0, m).forEach(([j]) => E.add(i < j ? `${i},${j}` : `${j},${i}`))); return [...E].map(e => e.split(",").map(Number)); };
  for (let k = 0; k < nG; k++) {
    const inB = k >= br[0] && k <= br[1], f = inB ? "" : " cl-faint"; sheet(gx(k), gy, gw, gh, gk, inB ? "" : "cl-faint");
    const P = Array.from({ length: NIn }, (_, i) => posG(gx(k), gy, gw, gh, gk, k, i));
    knn(P, 2).forEach(([a, b]) => svg.append(s("line", { x1: P[a][0], y1: P[a][1], x2: P[b][0], y2: P[b][1], class: "cl-gedge" + f })));
    P.forEach(([x, y], i) => svg.append(s("circle", { cx: x, cy: y, r: 3.2, fill: cls(IC[i]), class: "cl-sdot" + f })));
  }
  svg.append(s("path", { d: `M${gx(br[0]) - 6},${gy - 2} V${gy - 9} H${gx(br[1]) + gw + 6} V${gy - 2}`, class: "cl-bracket" }));
  // L̄ on the arrow (the bar drawn as a line over the L, so it sits where it should)
  const ax0 = g0 + gp * nG + 14, ax1 = ax0 + 215;
  svg.append(arrow(ax0, YD, ax1, YD));
  { const ex = ax0 + 6, ey = YD - 16, t = tx(ex + 4, ey, "cl-m cl-big", "L"); svg.append(t, s("line", { x1: ex + 6, y1: ey - 22, x2: ex + 19, y2: ey - 22, class: "cl-lbar" }));
    svg.append(tx(ex + 24, ey, "cl-m cl-big", "= (L_{2} + L_{3} + L_{4} ) / 3")); }
  // one graph on the inputs (the bracket's averaged graph), nodes ringed by cluster
  const RX = ax1 + 16, RW = IX + IW - 20 - RX, RH = 180, RY = YD - RH / 2 + 4;
  const PR = Array.from({ length: NIn }, (_, i) => { const a = (i % 4) * Math.PI / 2 + 0.6 + 0.25 * U[i][0], sgn = SETOF[i]; return [RX + RW * (0.5 + 0.24 * Math.cos(a)), RY + RH * (sgn ? 0.77 : 0.23) + RH * 0.13 * Math.sin(a)]; });
  // two communities: dense inside each cluster, one weak edge between them
  const GE = [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]].flatMap(([a, b]) => [[a, b], [a + 4, b + 4]]);
  GE.forEach(([a, b]) => svg.append(s("line", { x1: PR[a][0], y1: PR[a][1], x2: PR[b][0], y2: PR[b][1], class: "cl-gedge cl-gedge-big" })));
  { let best = [0, 4], bd = 1e9; for (let a = 0; a < 4; a++) for (let b = 4; b < 8; b++) { const d = (PR[a][0] - PR[b][0]) ** 2 + (PR[a][1] - PR[b][1]) ** 2; if (d < bd) { bd = d; best = [a, b]; } }
    svg.append(s("line", { x1: PR[best[0]][0], y1: PR[best[0]][1], x2: PR[best[1]][0], y2: PR[best[1]][1], class: "cl-gedge cl-gedge-weak" })); }
  PR.forEach(([x, y], i) => svg.append(s("circle", { cx: x, cy: y, r: 9, stroke: KCOL[SETOF[i] ? 2 : 0], class: "cl-ring" }), s("circle", { cx: x, cy: y, r: 4.6, fill: cls(IC[i]), class: "cl-sdot" })));
  body.replaceChildren(svg);
}

export const V2CLUSTER = { "cluster-intro": clusterIntro, "cluster-build": clusterBuild };
