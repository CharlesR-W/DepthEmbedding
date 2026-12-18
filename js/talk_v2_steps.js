// Talk tab, method-step slides drawn on the primer's toy network (assets/primer/toys.json, made by
// site/primer/make_toys.py). Both slides read left to right.
//   step-embed   (t-modes) one layer's activations (the network glyph above, that layer lit) -> its nearest-neighbour
//                graph -> the graph Laplacian L and L phi = lambda phi (one line) -> phi_1, phi_2 painted on the graph
//                -> the embedding at (phi_1, phi_2). One layer; the stages light up in turn.
//   step-couple  (t-graph) layer sheets with the coupling ties (violet) and the glyph underneath -> the supra-Laplacian
//                (coupling blocks violet) -> spectral embedding each layer separately (net.own) vs all layers jointly
//                (net.joint). On this slide the first two stages light up; the embedding stays grey (it is next).
//   step-joint   (t-joint) the same drawing with the first two stages lit from the start and the embedding lit, its
//                paths growing (own loop with the slide's one Play/Pause button)
//   Order (2026-12-15): the layers are coupled first and the one coupled graph is then embedded, so the old single
//   coupling slide is two slides, method steps 2 Couple and 3 Embed; t-modes is the one-layer warm-up (steps 1 and 3).
//   Round 8: both slides light up left to right, stage by stage (grey -> lit), then hold and repeat; on t-graph the
//   paths then play twice in each cycle. The orange A chain through the sheets and the Phi(A, l) tag are gone.
// The toy = toys.json `net` (10 layers, 240 points, 4 groups). The graph drawn here is the project's rule (union k-NN,
// symmetric Sinkhorn: invert/dm.py:knn_kernel) with k = 10 so the drawing stays legible; eigenvectors are solved in
// the browser. A, the input pointed at, is in the blue group (class 0), so the orange highlight never sits on orange dots.
import { s, el, tx, cls, SIGN, net } from "./talk_v2_common.js";

const LAYER = 6, K = 10, NL = 10;     // the slide's layer (layer 7); neighbours per input
let toys;
const load = () => (toys ??= fetch("assets/primer/toys.json").then(r => { if (!r.ok) throw new Error(`toys.json: HTTP ${r.status}`); return r.json(); }).then(prep));
const d2 = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;

// ------------------------------------------------------------------ maths
function knn(X, k) {
  return X.map((p, i) => X.map((q, j) => [j === i ? Infinity : d2(p, q), j]).sort((a, b) => a[0] - b[0]).slice(0, k).map(e => e[1]));
}
// union k-NN graph (edge 1, non-edge 1e-6), symmetric Sinkhorn so every row sums to 1
function walk(nn, n) {
  const W = Array.from({ length: n }, () => new Float64Array(n).fill(1e-6));
  for (let i = 0; i < n; i++) { W[i][i] = 0; for (const j of nn[i]) W[i][j] = W[j][i] = 1; }
  let v = new Float64Array(n).fill(1 / Math.sqrt(2 * K));
  for (let it = 0; it < 2000; it++) {
    let err = 0; const nv = new Float64Array(n);
    for (let i = 0; i < n; i++) { let r = 0; for (let j = 0; j < n; j++) r += W[i][j] * v[j]; r *= v[i]; err = Math.max(err, Math.abs(r - 1)); nv[i] = v[i] / Math.sqrt(r); }
    v = nv; if (err < 1e-10) break;
  }
  return W.map((row, i) => row.map((w, j) => v[i] * w * v[j]));
}
// symmetric eigendecomposition (Householder tridiagonalisation + implicit QL, after JAMA). Returns eigenvalues in
// descending order and V[i][k] = component i of eigenvector k.
function eigSym(A) {
  const n = A.length, V = A.map(r => Float64Array.from(r)), d = new Float64Array(n), e = new Float64Array(n);
  for (let j = 0; j < n; j++) d[j] = V[n - 1][j];
  for (let i = n - 1; i > 0; i--) {
    let scale = 0, h = 0;
    for (let k = 0; k < i; k++) scale += Math.abs(d[k]);
    if (scale === 0) { e[i] = d[i - 1]; for (let j = 0; j < i; j++) { d[j] = V[i - 1][j]; V[i][j] = 0; V[j][i] = 0; } }
    else {
      for (let k = 0; k < i; k++) { d[k] /= scale; h += d[k] * d[k]; }
      let f = d[i - 1], g = Math.sqrt(h); if (f > 0) g = -g;
      e[i] = scale * g; h -= f * g; d[i - 1] = f - g;
      for (let j = 0; j < i; j++) e[j] = 0;
      for (let j = 0; j < i; j++) {
        f = d[j]; V[j][i] = f; g = e[j] + V[j][j] * f;
        for (let k = j + 1; k <= i - 1; k++) { g += V[k][j] * d[k]; e[k] += V[k][j] * f; }
        e[j] = g;
      }
      f = 0;
      for (let j = 0; j < i; j++) { e[j] /= h; f += e[j] * d[j]; }
      const hh = f / (h + h);
      for (let j = 0; j < i; j++) e[j] -= hh * d[j];
      for (let j = 0; j < i; j++) { f = d[j]; g = e[j]; for (let k = j; k <= i - 1; k++) V[k][j] -= f * e[k] + g * d[k]; d[j] = V[i - 1][j]; V[i][j] = 0; }
    }
    d[i] = h;
  }
  for (let i = 0; i < n - 1; i++) {
    V[n - 1][i] = V[i][i]; V[i][i] = 1; const h = d[i + 1];
    if (h !== 0) {
      for (let k = 0; k <= i; k++) d[k] = V[k][i + 1] / h;
      for (let j = 0; j <= i; j++) { let g = 0; for (let k = 0; k <= i; k++) g += V[k][i + 1] * V[k][j]; for (let k = 0; k <= i; k++) V[k][j] -= g * d[k]; }
    }
    for (let k = 0; k <= i; k++) V[k][i + 1] = 0;
  }
  for (let j = 0; j < n; j++) { d[j] = V[n - 1][j]; V[n - 1][j] = 0; }
  V[n - 1][n - 1] = 1; e[0] = 0;
  // QL
  for (let i = 1; i < n; i++) e[i - 1] = e[i];
  e[n - 1] = 0;
  let f = 0, tst1 = 0; const eps = 2 ** -52;
  for (let l = 0; l < n; l++) {
    tst1 = Math.max(tst1, Math.abs(d[l]) + Math.abs(e[l]));
    let m = l; while (m < n) { if (Math.abs(e[m]) <= eps * tst1) break; m++; }
    if (m > l) {
      do {
        let g = d[l], p = (d[l + 1] - g) / (2 * e[l]), r = Math.hypot(p, 1); if (p < 0) r = -r;
        d[l] = e[l] / (p + r); d[l + 1] = e[l] * (p + r);
        const dl1 = d[l + 1]; let h = g - d[l];
        for (let i = l + 2; i < n; i++) d[i] -= h;
        f += h; p = d[m];
        let c = 1, c2 = c, c3 = c, el1 = e[l + 1], s1 = 0, s2 = 0;
        for (let i = m - 1; i >= l; i--) {
          c3 = c2; c2 = c; s2 = s1; g = c * e[i]; h = c * p; r = Math.hypot(p, e[i]);
          e[i + 1] = s1 * r; s1 = e[i] / r; c = p / r; p = c * d[i] - s1 * g; d[i + 1] = h + s1 * (c * g + s1 * d[i]);
          for (let k = 0; k < n; k++) { h = V[k][i + 1]; V[k][i + 1] = s1 * V[k][i] + c * h; V[k][i] = c * V[k][i] - s1 * h; }
        }
        p = -s1 * s2 * c3 * el1 * e[l] / dl1; e[l] = s1 * p; d[l] = c * p;
      } while (Math.abs(e[l]) > eps * tst1);
    }
    d[l] += f; e[l] = 0;
  }
  const ord = Array.from(d.keys()).sort((a, b) => d[b] - d[a]);
  return { lam: ord.map(k => d[k]), vec: ord.map(k => Float64Array.from(V, row => row[k] * Math.sqrt(n))) };   // unit rms
}

// ------------------------------------------------------------------ the toy at one layer, and the example input A
function prep(d) {
  const N = d.net, n = N.n, G = N.groups, X = N.x[LAYER], nn1 = knn(X, K);
  // A: in the blue group (class 0), the input nearest that group's centre at this layer
  const I = G.map((g, i) => g === 0 ? i : -1).filter(i => i >= 0), c = [0, 1].map(k => I.reduce((a, i) => a + X[i][k], 0) / I.length);
  const A = I.reduce((b, i) => d2(X[i], c) < d2(X[b], c) ? i : b, I[0]);
  return { N, n, G, X, nn1, A };
}
let EIG = null;
const eigen = D => (EIG ??= (() => { const P = walk(D.nn1, D.n), E = eigSym(P);
  // orient eigenvectors 1, 2 like the layer picture (x right, y up) so the embedding and the graph read the same way
  for (const k of [1, 2]) if (E.vec[k].reduce((a, v, i) => a + v * D.X[i][k - 1], 0) < 0) E.vec[k] = E.vec[k].map(v => -v);
  return { P, ...E }; })());

// ------------------------------------------------------------------ drawing helpers
const W = 1480;                                          // both slides: the same canvas width
// fit points into a box, keeping the aspect ratio
function fit(P, x, y, w, h, pad = 10) {
  const lo = [0, 1].map(k => Math.min(...P.map(p => p[k]))), hi = [0, 1].map(k => Math.max(...P.map(p => p[k])));
  const sc = Math.min((w - 2 * pad) / (hi[0] - lo[0]), (h - 2 * pad) / (hi[1] - lo[1])), cx = (lo[0] + hi[0]) / 2, cy = (lo[1] + hi[1]) / 2;
  return p => [x + w / 2 + (p[0] - cx) * sc, y + h / 2 - (p[1] - cy) * sc];
}
// a symmetric box around 0 for coordinates whose largest |value| is amp
const centred = (x, y, w, h, amp, pad = 10) => { const k = (Math.min(w, h) / 2 - pad) / amp; return v => [x + w / 2 + k * v[0], y + h / 2 - k * v[1]]; };
const f1 = v => v.toFixed(1);
const seg = (a, b) => `M${f1(a[0])},${f1(a[1])}L${f1(b[0])},${f1(b[1])}`;
const edgePath = (M, X, pairs) => pairs.map(([i, j]) => seg(M(X[i]), M(X[j]))).join("");
const undirected = nn => { const o = [], seen = new Set(); nn.forEach((row, i) => row.forEach(j => { const k = i < j ? `${i},${j}` : `${j},${i}`; if (!seen.has(k)) { seen.add(k); o.push([i, j]); } })); return o; };
const MID = "#7d8596";
const hex = c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16));
function bwr(v, amp) {
  const t = Math.max(-1, Math.min(1, v / amp)), a = hex(MID), b = hex(t >= 0 ? SIGN.pos : SIGN.neg), u = Math.abs(t);
  return `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * u)).join(",")})`;
}
let uid = 0;
function defs(svg) { let d = svg.querySelector("defs"); if (!d) svg.prepend(d = s("defs")); return d; }
function gradient(svg, vertical = false) {
  const id = `v2s-g${uid++}`;
  defs(svg).append(s("linearGradient", { id, x1: 0, y1: vertical ? 1 : 0, x2: vertical ? 0 : 1, y2: 0 },
    s("stop", { offset: 0, "stop-color": SIGN.neg }), s("stop", { offset: 0.5, "stop-color": MID }), s("stop", { offset: 1, "stop-color": SIGN.pos })));
  return `url(#${id})`;
}
function clip(svg, x, y, w, h) {
  const id = `v2s-c${uid++}`;
  defs(svg).append(s("clipPath", { id }, s("rect", { x, y, width: w, height: h, rx: 10 })));
  return `url(#${id})`;
}
// the reading-order arrow between stages, with an optional label above and a symbol below
function arrow(svg, x1, y, x2, above, below) {
  let id = svg.dataset.arrow;
  if (!id) { id = svg.dataset.arrow = `v2s-ar${uid++}`; defs(svg).append(s("marker", { id, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto" }, s("path", { d: "M0,0 L10,5 L0,10 z", class: "v2s-arhead" }))); }
  svg.append(s("path", { d: `M${x1},${y}H${x2}`, class: "v2s-arrow", "marker-end": `url(#${id})` }));
  if (above) svg.append(tx((x1 + x2) / 2, y - 14, "v2s-alab", above, "middle"));
  if (below) svg.append(tx((x1 + x2) / 2, y + 34, "v2s-math", below, "middle"));
}
// the frame that gives a panel of plotted points its own place on the slide
const frame = (svg, x, y, w, h) => svg.append(s("rect", { x, y, width: w, height: h, rx: 10, class: "v2s-frame" }));
const dots = (g, M, P, G, r, extra = "") => P.forEach((p, i) => { const [x, y] = M(p, i); g.append(s("circle", { cx: f1(x), cy: f1(y), r, fill: cls(G[i]), class: "v2s-dot " + extra })); });
// nearest point of P (in screen units of M) to the pointer, within a radius
const svgRoot = (H, label) => s("svg", { viewBox: `0 0 ${W} ${H}`, class: "v2s-svg", role: "img", "aria-label": label });

// Round 8: both slides light up left to right. wrap() moves everything drawn since child `from` into one stage group;
// lit(groups, k) shows the first k stages lit and the rest grey (CSS .v2s-st.off).
const wrap = (svg, from) => { const g = s("g", { class: "v2s-st" }); g.append(...[...svg.childNodes].slice(from)); svg.append(g); return g; };
const lit = (groups, k) => groups.forEach((g, q) => g.classList.toggle("off", q >= k));

const smooth = u => u * u * (3 - 2 * u);
const clamp01 = u => Math.max(0, Math.min(1, u));
const NET1 = [2, 3, 4, 5, 5, 4, 4, 3, 3, 2];     // the toy network's glyph (2-D in and out)

// An animation loop with the timing of talk_v2_common.cycle (lead, one pass, hold; repeat) plus the slide's one
// Play/Pause button (talk.js moves it to the slide's fixed slot and binds Space to it). Starts playing; runs only while
// `host` is on screen; prefers-reduced-motion draws the final state and starts paused. Returns the button.
function player(host, frame, { dur = 7, hold = 6, lead = 1 } = {}) {
  const btn = el("button", "pf-btn pf-play", "Pause"), one = lead + dur + hold;
  btn.type = "button";
  let clock = 0, last = null, vis = false, playing = !matchMedia("(prefers-reduced-motion: reduce)").matches;
  const draw = () => frame(clock < lead ? 0 : clock < lead + dur ? (clock - lead) / dur : 1);
  const tick = now => {
    if (vis && playing) { if (last != null) clock = (clock + Math.min(0.1, (now - last) / 1000)) % one; last = now; draw(); } else last = null;
    requestAnimationFrame(tick);
  };
  btn.addEventListener("click", () => { playing = !playing; btn.textContent = playing ? "Pause" : "Play"; });
  if (!playing) { clock = lead + dur; btn.textContent = "Play"; }
  // arriving on the slide restarts the cycle, so it is always seen from the start
  new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting && !vis && playing) clock = 0; vis = e.isIntersecting; })).observe(host);
  draw(); requestAnimationFrame(tick);
  return btn;
}

// ------------------------------------------------------------------ 1+3 · graph and spectral embedding, one layer (t-modes)
// One layer, read left to right: its activations (the glyph above, that layer lit) -> the nearest-neighbour graph
// (A's neighbours lit) -> the graph Laplacian L (a nodes-by-nodes grid) and L phi = lambda phi on one line under the
// pictures -> phi_1, phi_2 painted on the graph ("a number at each point") -> the points placed at (phi_1, phi_2).
async function stepEmbed(body) {
  const D = await load(), E = eigen(D), { G, X, nn1, A, n } = D, H = 452;
  const stages = []; let st0;
  const svg = svgRoot(H, "One layer of the toy network: its activations as points; the nearest-neighbour graph on them; the graph Laplacian L, drawn as a grid with one row and one column per point, and the eigenvalue equation L phi = lambda phi; the two lowest eigenfunctions phi 1 and phi 2 painted on the graph, blue negative and red positive, a number at each point; and the points placed at (phi 1, phi 2), which is the spectral embedding of the layer.");
  const amp = Math.max(...[1, 2].flatMap(k => Array.from(E.vec[k], Math.abs))) * 1.04, mid = 252, HY = 44;
  const edges = undirected(nn1);
  defs(svg);                                               // first, so the stage groups below are the only other children
  const ringA = (M, r = 7) => { const [x, y] = M(X[A]); return s("circle", { cx: x, cy: y, r, class: "v2s-ring-a" }); };
  const head = (x, str) => svg.append(tx(x, HY, "v2s-colh", str, "middle"));
  // stage 1: the activations at one layer, the network glyph above with that layer lit
  st0 = svg.childNodes.length;
  const S = 190, xa = 2, ya = mid - S / 2;
  head(xa + S / 2, "activations");
  net(svg, { x: xa + 14, y: ya - 42, w: S - 28, h: 34, layers: NL, nodes: NET1, on: [LAYER], r: 3 });
  frame(svg, xa, ya, S, S);
  const Ma = fit(X, xa, ya, S, S, 12), ga = s("g"); dots(ga, Ma, X, G, 3); svg.append(ga);
  // stage 2: the neighbour graph, A's own neighbours lit
  stages.push(wrap(svg, st0)); st0 = svg.childNodes.length;
  const xg = xa + S + 72;
  arrow(svg, xa + S + 12, mid, xg - 12);
  head(xg + S / 2, "neighbour graph");
  frame(svg, xg, ya, S, S);
  const Mg = fit(X, xg, ya, S, S, 12);
  svg.append(s("path", { d: edgePath(Mg, X, edges), class: "v2s-edge" }), s("path", { d: edgePath(Mg, X, nn1[A].map(j => [A, j])), class: "v2s-edge-on" }));
  const gg = s("g"); dots(gg, Mg, X, G, 3); svg.append(gg, ringA(Mg));
  stages.push(wrap(svg, st0)); st0 = svg.childNodes.length;
  // stage 3: L (one row and one column per point; inputs ordered by group, then by phi_1) times phi = lambda phi;
  // the equation is one line of symbols under the pictures, each symbol under the picture it names
  const MS = 172, xm = xg + S + 76, ym = mid - MS / 2, cw = 15, c1 = xm + MS + 14, c2 = c1 + cw + 58, u = MS / n;
  arrow(svg, xg + S + 12, mid, xm - 12);
  head(xm + MS / 2, "graph Laplacian");
  const ord = Array.from({ length: n }, (_, i) => i).sort((i, j) => G[i] - G[j] || E.vec[1][i] - E.vec[1][j]), at = new Array(n);
  ord.forEach((i, r) => at[i] = r);
  const cell = Math.max(u, 1.3);
  let off = "", dia = "";
  for (const [i, j] of edges) for (const [r, c] of [[at[i], at[j]], [at[j], at[i]]]) off += `M${f1(xm + c * u)},${f1(ym + r * u)}h${cell}v${cell}h${-cell}z`;
  for (let r = 0; r < n; r++) dia += `M${f1(xm + r * u)},${f1(ym + r * u)}h${cell}v${cell}h${-cell}z`;
  svg.append(s("rect", { x: xm, y: ym, width: MS, height: MS, class: "v2s-mat" }), s("path", { d: off, class: "v2s-matoff" }), s("path", { d: dia, class: "v2s-matdia" }));
  svg.append(s("path", { d: `M${xm - 6},${f1(ym + (at[A] + 0.5) * u)}H${xm + MS + 6}`, class: "v2s-rowA" }));
  const column = x => {
    const g = s("g");
    ord.forEach((i, r) => g.append(s("rect", { x, y: f1(ym + r * u), width: cw, height: f1(u + 0.35), fill: bwr(E.vec[1][i], amp) })));
    g.append(s("rect", { x, y: ym, width: cw, height: MS, class: "v2s-colbox" }), s("path", { d: `M${x - 5},${f1(ym + (at[A] + 0.5) * u)}h${cw + 10}`, class: "v2s-rowA" }));
    svg.append(g);
  };
  column(c1); column(c2);
  const ey0 = ym + MS + 42, gap = (c1 + cw + c2) / 2;          // the equation's one baseline
  svg.append(tx(xm + MS / 2, ey0, "v2s-eq", "L", "middle"), tx(c1 + cw / 2, ey0, "v2s-eq", "φ", "middle"),
    tx(gap - 12, ey0, "v2s-eq v2s-eq-rel", "=", "middle"), tx(gap + 13, ey0, "v2s-eq", "λ", "middle"), tx(c2 + cw / 2, ey0, "v2s-eq", "φ", "middle"));
  stages.push(wrap(svg, st0)); st0 = svg.childNodes.length;
  // stage 4: the eigenfunctions phi_1 and phi_2 painted on the graph; under them, what an eigenfunction is
  const Q = 140, xp = c2 + cw + 70, ys = [mid - Q - 10, mid + 10];
  arrow(svg, c2 + cw + 14, mid, xp - 12);
  head(xp + Q / 2 + 16, "graph eigenfunctions");
  [1, 2].forEach((k, q) => {
    frame(svg, xp, ys[q], Q, Q);
    const M = fit(X, xp, ys[q], Q, Q, 8);
    svg.append(s("path", { d: edgePath(M, X, edges), class: "v2s-edge" }));
    const g = s("g"); X.forEach((p, i) => { const [x, y] = M(p); g.append(s("circle", { cx: f1(x), cy: f1(y), r: 2.6, fill: bwr(E.vec[k][i], amp), class: "v2s-dot" })); });
    svg.append(g, ringA(M, 6), tx(xp + Q + 10, ys[q] + Q / 2 + 12, "v2s-phi", `φ_{${k}}`));
  });
  svg.append(tx(xp + Q / 2 + 16, ys[1] + Q + 34, "v2s-lab", "a number at each point", "middle"));
  stages.push(wrap(svg, st0)); st0 = svg.childNodes.length;
  // stage 5: the embedding, axes phi_1 and phi_2 (still: this slide is about one layer)
  const ES = 290, ex = W - ES - 4, ey = mid - ES / 2 - 8, bar = 8;
  arrow(svg, xp + Q + 50, mid, ex - 34);
  head(ex + ES / 2, "spectral embedding");
  frame(svg, ex, ey, ES, ES);
  const Mc = centred(ex, ey, ES, ES, amp, 14), P = X.map((_, i) => Mc([E.vec[1][i], E.vec[2][i]]));
  svg.append(s("path", { d: `M${ex + 6},${ey + ES / 2}H${ex + ES - 6}M${ex + ES / 2},${ey + 6}V${ey + ES - 6}`, class: "v2s-zero" }));
  svg.append(s("rect", { x: ex, y: ey + ES + 8, width: ES, height: bar, fill: gradient(svg), rx: 2 }), s("rect", { x: ex - 8 - bar, y: ey, width: bar, height: ES, fill: gradient(svg, true), rx: 2 }));
  svg.append(tx(ex + ES, ey + ES + 44, "v2s-phi", "φ_{1}", "end"), tx(ex - 24, ey + 24, "v2s-phi", "φ_{2}", "end"));
  const [axx, ayy] = P[A];
  svg.append(s("path", { d: `M${f1(axx)},${f1(ayy)}V${ey + ES + 6}M${f1(axx)},${f1(ayy)}H${ex - 6}`, class: "v2s-drop" }));
  const ge = s("g"); P.forEach((p, i) => ge.append(s("circle", { cx: f1(p[0]), cy: f1(p[1]), r: 3.2, fill: cls(G[i]), class: "v2s-dot" })));
  svg.append(ge, s("circle", { cx: f1(axx), cy: f1(ayy), r: 7, class: "v2s-ring-a" }));
  stages.push(wrap(svg, st0));
  body.replaceChildren(svg);
  whyAngles(body);
  // the five stages light up left to right (one every 1.2 s), hold, then go grey and start again
  const DUR = 6.6;
  body.append(player(svg, u => lit(stages, u >= 1 ? 5 : Math.floor((u * DUR + 0.4) / 1.2)), { dur: DUR, hold: 5, lead: 0 }));
}

// The side drawing by the Why line on t-modes (muted): two networks' planes, the same two clusters ("cats", "dogs")
// at the ends of two vectors from the origin, 90 degrees apart in network A and 150 degrees apart in network B.
// Locally the same, globally different. Colours are the deck's class colours (CIFAR-10: cat 3, dog 5).
function whyAngles(body) {
  const why = body.closest(".tslide")?.querySelector(".t-why"); if (!why) return;
  why.querySelector(".v2s-why")?.remove();
  const PW = 150, PH = 96, gap = 22, svg = s("svg", { viewBox: `0 0 ${2 * PW + gap} ${PH + 30}`, class: "v2s-why", role: "img",
    "aria-label": "Two planes, network A and network B. In each, two vectors from the origin point to a cluster of cats and a cluster of dogs; the clusters are the same in both, but the vectors are 90 degrees apart in network A and 150 degrees apart in network B." });
  const blob = [[0, 0], [5, -3], [-4, -4], [3, 5], [-5, 3], [7, 3], [-1, -8], [0, 7]];      // one cluster's dots, the same everywhere
  [["network A", 90], ["network B", 150]].forEach(([name, ang], q) => {
    const x0 = q * (PW + gap), ox = x0 + PW / 2, oy = PH - 14, R = 52;
    svg.append(s("rect", { x: x0 + 1, y: 1, width: PW - 2, height: PH - 2, rx: 6, class: "v2s-why-box" }));
    svg.append(s("circle", { cx: ox, cy: oy, r: 2.4, class: "v2s-why-o" }));
    [[3, "cats", 90 + ang / 2], [5, "dogs", 90 - ang / 2]].forEach(([c, word, deg]) => {
      const a = deg * Math.PI / 180, ux = Math.cos(a), uy = -Math.sin(a), tx0 = ox + R * ux, ty0 = oy + R * uy;
      svg.append(s("path", { d: `M${ox},${oy}L${f1(ox + (R - 9) * ux)},${f1(oy + (R - 9) * uy)}`, class: "v2s-why-v" }));
      blob.forEach(([dx, dy]) => svg.append(s("circle", { cx: f1(tx0 + dx), cy: f1(ty0 + dy), r: 2.6, fill: cls(c) })));
      svg.append(tx(tx0 - 8 * Math.sign(ux), ty0 - 15, "v2s-why-lab", word, "middle"));
      svg.lastChild.setAttribute("fill", cls(c));
    });
    svg.append(tx(ox, PH + 24, "v2s-why-name", name, "middle"));
  });
  why.append(svg);
}

// ------------------------------------------------------------------ 2 · coupling the layers (t-graph), 3 · embedding
// them jointly (t-joint): one drawing, `mode` "couple" or "joint" says which part the slide is about
// Layer sheets left to right, each with its neighbour graph (grey), every input tied to itself on the next sheet
// (the coupling, violet), the network glyph underneath with leads to the layers shown -> the supra-Laplacian (block
// matrix: L_1, L_2, ... on the diagonal grey, the coupling blocks beside them violet) -> spectral embedding of each
// layer separately vs all layers jointly, as paths through depth that grow (Play/Pause): layer by layer, then a rest.
async function stepCouple(body, mode = "couple") {
  const D = await load(), { N, G, A } = D, own = N.own, joint = N.joint[1], H = 520;
  const svg = svgRoot(H, "Layers 2, 4, 6, 8 and 10 of the toy network as sheets from left to right, each with its neighbour graph, every input tied to itself on the next sheet (the coupling), the network drawn underneath; the supra-Laplacian, a block matrix with each layer's Laplacian L1, L2, ... on the diagonal and the coupling blocks beside them; then paths through depth of four inputs: spectral embedding of each layer separately, whose paths flip and cross, against all layers jointly (the supra-Laplacian), whose paths are smooth.");
  // tracked inputs: A and, in each other group, the input nearest its group's centre in the joint picture at the last layer
  const trk = [A];
  for (let g = 0; g < 4; g++) if (g !== G[A]) {
    const I = G.map((x, i) => x === g ? i : -1).filter(i => i >= 0), c = [0, 1].map(k => I.reduce((a, i) => a + joint[NL - 1][i][k], 0) / I.length);
    trk.push(I.reduce((b, i) => d2(joint[NL - 1][i], c) < d2(joint[NL - 1][b], c) ? i : b, I[0]));
  }
  const stages = []; let st0; defs(svg);
  // stage 1: five equally spaced layers (2, 4, 6, 8, 10) as sheets, left to right; a few inputs per group, their graph,
  // ties to the next sheet
  st0 = svg.childNodes.length;
  const sheets = [1, 3, 5, 7, 9], PITCH = 88, SW = 54, SK = 32, SH = 270, SY = 64, X1 = 24, sx = q => X1 + q * PITCH, mid = SY + SK / 2 + SH / 2;
  const sub = [A]; for (let g = 0; g < 4; g++) { const I = G.map((x, i) => x === g && i !== A ? i : -1).filter(i => i >= 0); for (let q = 0; q < 6; q++) sub.push(I[Math.floor(q * I.length / 6)]); }
  const allP = sheets.flatMap(l => sub.map(i => N.x[l][i])), lo = [0, 1].map(k => Math.min(...allP.map(p => p[k]))), hi = [0, 1].map(k => Math.max(...allP.map(p => p[k])));
  const pos = (q, i) => { const p = N.x[sheets[q]][i], u = 0.12 + 0.76 * (p[1] - lo[1]) / (hi[1] - lo[1]), v = 0.08 + 0.84 * (p[0] - lo[0]) / (hi[0] - lo[0]);
    return [sx(q) + u * SW, SY + SK * (1 - u) + (1 - v) * SH]; };
  { const t = tx(X1, SY - 26, "v2s-colh", "neighbour graphs + "); t.append(s("tspan", { class: "v2s-cplw" }, "coupling")); svg.append(t); }
  sheets.forEach((l, q) => {
    const x = sx(q), gq = s("g");
    gq.append(s("path", { d: `M${x},${SY + SK}L${x + SW},${SY}V${SY + SH}L${x},${SY + SK + SH}Z`, class: "v2s-sheet" }));
    const P = sub.map(i => N.x[l][i]), nn = knn(P, 3);
    gq.append(s("path", { d: undirected(nn).map(([a, b]) => seg(pos(q, sub[a]), pos(q, sub[b]))).join(""), class: "v2s-edge v2s-edge-sheet" }));
    if (q < sheets.length - 1) gq.append(s("path", { d: sub.map(i => seg(pos(q, i), pos(q + 1, i))).join(""), class: "v2s-tie" }));
    for (const i of sub) { const [x2, y2] = pos(q, i); gq.append(s("circle", { cx: f1(x2), cy: f1(y2), r: 4, fill: cls(G[i]), class: "v2s-dot" })); }
    svg.append(gq);
  });
  // the network underneath the sheets, the layers shown led up to their sheets; the current layer lit
  const gy = SY + SK + SH + 64, gx0 = X1 + 4, gx1 = sx(sheets.length - 1) + SW / 2;
  const gl = net(svg, { x: gx0, y: gy, w: gx1 - gx0, h: 34, layers: NL, nodes: NET1, r: 3.2 });
  sheets.forEach((l, q) => svg.append(s("path", { d: `M${f1(gl.layer(l))},${gy - 24}L${f1(sx(q) + SW / 2)},${SY + SK + SH + 8}`, class: "v2s-toylead" })));
  const gnodes = [...gl.g.querySelectorAll(".v2-net-n")];                // each node carries data-k = its layer
  const layLab = tx(gx1 + 22, gy + 8, "v2s-lay", ""); svg.append(layLab);
  stages.push(wrap(svg, st0)); st0 = svg.childNodes.length;
  // stage 2: the supra-Laplacian: a block matrix, one block row and column per layer (each block nodes x nodes);
  // the layers' own Laplacians on the diagonal, the coupling (the identity: each input to itself) beside them
  const MS = 230, nb = 5, bs = MS / nb, xm = sx(sheets.length - 1) + SW + 96, ym = mid - MS / 2, mat = s("g");
  arrow(svg, sx(sheets.length - 1) + SW + 26, mid, xm - 16);
  const lab = ["L_{1}", "L_{2}", "L_{3}", "⋱", "L_{10}"];
  for (let r = 0; r < nb; r++) for (let c = 0; c < nb; c++) {
    const x = xm + c * bs, y = ym + r * bs;
    if (r === c) {
      mat.append(s("rect", { x: x + 1.5, y: y + 1.5, width: bs - 3, height: bs - 3, rx: 2, class: r === 3 ? "v2s-blk v2s-blk-dots" : "v2s-blk" }));
      mat.append(tx(x + bs / 2, y + bs / 2 + 8, r === 3 ? "v2s-blkdots" : "v2s-blklab", lab[r], "middle"));
    } else if (Math.abs(r - c) === 1) {
      mat.append(s("rect", { x: x + 1.5, y: y + 1.5, width: bs - 3, height: bs - 3, rx: 2, class: "v2s-cpl" }), s("path", { d: `M${x + 7},${y + 7}L${x + bs - 7},${y + bs - 7}`, class: "v2s-cpld" }));
    }
  }
  mat.append(s("rect", { x: xm, y: ym, width: MS, height: MS, class: "v2s-mat" }));
  svg.append(mat);
  { const t = tx(xm + MS / 2, ym - 22, "v2s-colh", "Supra-Laplacian ", "middle"); t.append(s("tspan", { class: "v2s-sym2" }, "𝓛")); svg.append(t); }
  // "coupling", pointing at the lowest off-diagonal block, in the coupling colour
  const cbx = xm + 3.5 * bs, cby = ym + 5 * bs;
  svg.append(s("path", { d: `M${cbx},${cby - 8}V${cby + 16}`, class: "v2s-lead v2s-cpll" }), tx(cbx, cby + 40, "v2s-lab v2s-cplw", "coupling", "middle"));
  stages.push(wrap(svg, st0)); st0 = svg.childNodes.length;
  // stage 3: spectral embedding, each layer separately  vs  all layers jointly; paths through depth that grow
  const PS = 250, pg = 66, px0 = xm + MS + 92, PY = mid - PS / 2;
  arrow(svg, xm + MS + 16, mid, px0 - 16);
  const panels = [{ Y: own, lab: ["each layer separately"], x: px0 }, { Y: joint, lab: ["all layers jointly", "(supra-Laplacian)"], x: px0 + PS + pg }];
  svg.append(tx(px0 + PS + pg / 2, PY + PS / 2 + 8, "v2s-vs", "vs", "middle"));
  svg.append(tx(px0 + PS + pg / 2, PY - 22, "v2s-colh", "spectral embedding", "middle"));
  const dyn = panels.map(R => {
    frame(svg, R.x, PY, PS, PS);
    R.lab.forEach((str, k) => svg.append(tx(R.x + PS / 2, PY + PS + 34 + 28 * k, k ? "v2s-lab" : "v2s-colh v2s-colh2", str, "middle")));
    // scale. Separately: one box for all layers. Jointly: the picture grows ~6x through depth, so a camera follows it
    // (fits the tracked paths at the current layer, never zooming in more than 2.4x; outliers are clipped)
    const J = R.Y === joint;
    const ampAll = Math.max(...R.Y.flat(2).map(Math.abs)) * 1.04;
    const ampL = R.Y.map(Ly => Math.max(ampAll / 2.4, Math.max(...trk.flatMap(i => Ly[i].map(Math.abs))) * 1.12));
    const ampAt = f => { if (!J) return ampAll; const l = Math.min(NL - 2, Math.floor(f)), w = clamp01(f - l); return ampL[l] + (ampL[l + 1] - ampL[l]) * w; };
    let M = centred(R.x, PY, PS, PS, ampAt(NL - 1), J ? 10 : 12);
    svg.append(s("path", { d: `M${R.x + 6},${PY + PS / 2}H${R.x + PS - 6}M${R.x + PS / 2},${PY + 6}V${PY + PS - 6}`, class: "v2s-zero" }));
    const g = s("g", J ? { "clip-path": clip(svg, R.x, PY, PS, PS) } : {}); svg.append(g);
    const cloud = R.Y[0].map((_, i) => { const c = s("circle", { r: 2.1, fill: cls(G[i]), class: "v2s-dot v2s-faint" }); g.append(c); return c; });
    const order = [...trk.slice(1), A];
    const lines = order.map(i => { const p = s("polyline", { class: i === A ? "v2s-path v2s-path-a" : "v2s-path", ...(i === A ? {} : { stroke: cls(G[i]) }) }); g.append(p); return p; });
    const heads = order.map(i => { const c = s("circle", { r: i === A ? 6 : 4.5, fill: cls(G[i]), class: i === A ? "v2s-trk v2s-trk-a" : "v2s-trk" }); g.append(c); return c; });
    const at = (i, f) => { const l = Math.min(NL - 2, Math.floor(f)), w = smooth(clamp01(f - l)), a = R.Y[l][i], b = R.Y[l + 1][i]; return M([a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w]); };
    return { g, draw(f) {                                                    // f in [0, NL-1]: fractional layer
      if (J) M = centred(R.x, PY, PS, PS, ampAt(f), 10);
      cloud.forEach((c, i) => { const [x, y] = at(i, f); c.setAttribute("cx", f1(x)); c.setAttribute("cy", f1(y)); });
      order.forEach((i, q) => {
        const pts = []; for (let l = 0; l <= Math.floor(f) && l < NL; l++) pts.push(M(R.Y[l][i]));
        const e = at(i, f); pts.push(e);
        lines[q].setAttribute("points", pts.map(p => p.map(f1).join(",")).join(" "));
        heads[q].setAttribute("cx", f1(e[0])); heads[q].setAttribute("cy", f1(e[1]));
      });
    } };
  });
  stages.push(wrap(svg, st0));
  function show(f, op) {
    for (const r of dyn) { r.draw(f); r.g.style.opacity = op; }
    const L = Math.round(f); gnodes.forEach(c => c.classList.toggle("on", +c.dataset.k === L));
    layLab.textContent = `layer ${L + 1}`;
  }
  // one cycle (28.8 s): the three stages light up left to right (at 0.8, 2.0, 3.2 s; the paths wait at layer 1), then
  // the paths play twice: glide through the ten layers (8.5 s, easing into every layer), hold (2 s), fade out (0.6 s),
  // fade in at layer 1 (0.6 s), glide again, hold (5 s); then everything goes grey and the cycle starts again
  const glide = (t, hold) => t < 8.5 ? [(NL - 1) * t / 8.5, 1] : t < 8.5 + hold ? [NL - 1, 1] : [NL - 1, 1 - (t - 8.5 - hold) / 0.6];
  const T = 28.8, sched = t => t < 3.6 ? [0, 1, Math.floor((t + 0.4) / 1.2)]
    : t < 14.7 ? [...glide(t - 3.6, 2), 3] : t < 15.3 ? [0, (t - 14.7) / 0.6, 3] : [...glide(t - 15.3, 5), 3];
  show(NL - 1, 1);
  body.replaceChildren(svg);
  if (mode === "couple") {
    // this slide is the coupling: sheets, then the matrix, light up in turn (at 0.8 and 2.0 s), hold, repeat. The
    // embedding is the next slide, so it stays grey here, its paths at rest at the last layer and no layer lit below.
    gnodes.forEach(c => c.classList.remove("on")); layLab.textContent = "";
    const DUR = 3.2;
    body.append(player(svg, u => lit(stages, u >= 1 ? 2 : Math.min(2, Math.floor((u * DUR + 0.4) / 1.2))), { dur: DUR, hold: 6, lead: 0 }));
    return;
  }
  // "joint": the coupled graph is already there (stages 1 and 2 lit throughout); the paths play twice per cycle, as
  // in sched() from 3.6 s on
  const TJ = T - 3.6;
  body.append(player(svg, u => { const [f, op] = u >= 1 ? [NL - 1, 1] : sched(3.6 + u * TJ); show(f, clamp01(op)); lit(stages, 3); }, { dur: TJ, hold: 0, lead: 0 }));
}

export const V2STEPS = { "step-embed": stepEmbed, "step-couple": b => stepCouple(b, "couple"), "step-joint": b => stepCouple(b, "joint") };
export const _test = { knn, walk, eigSym };
