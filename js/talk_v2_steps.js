// Talk tab, method-step slides drawn on the primer's toy networks (assets/primer/toys.json, made by
// site/primer/make_toys.py). Every slide opens with the same toy box (top left, exported as toyBox) and reads left to right.
//   step-graph   (t-neighbours) two networks as two rows: one layer's points -> distance A-B (differs, !=) ->
//                A's nearest neighbours (agree, =) -> keep the neighbour graph
//   step-embed   (t-modes) the graph -> L (nodes x nodes grid) times phi (a column as tall) = lambda phi -> phi_1, phi_2
//                painted on the graph -> the embedding, animated (cycle): points glide between graph layout and (phi_1, phi_2)
//   step-couple  (t-graph) layer sheets, each input tied to itself -> the supra-Laplacian block matrix -> spectral
//                embedding each layer separately (net.own) vs all layers jointly (net.joint), paths growing (cycle)
// Network 1 = toys.json `net` (10 layers). Network 2 = `net2`: the same inputs and flow at 4 of those depths, each layer
// in its own bent coordinates. The graph drawn here is the project's rule (union k-NN, symmetric Sinkhorn:
// invert/dm.py:knn_kernel) with k = 10 so the drawing stays legible; eigenvectors are solved in the browser.
import { s, tx, cls, SIGN, net, cycle } from "./talk_v2_common.js";

const LAYER = 6, AT2 = 2, K = 10, NL = 10;     // network 1's layer 7 = network 2's layer 3;  neighbours per input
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

// ------------------------------------------------------------------ the two toys, one layer, and the example inputs A and B
function prep(d) {
  const N = d.net, N2 = d.net2, n = N.n, G = N.groups, X = N.x[LAYER], X2 = N2.x[AT2];
  const nn1 = knn(X, K), nn2 = knn(X2, K);
  const shared = i => nn1[i].filter(j => nn2[i].includes(j)).length;
  const rad = P => { const m = [0, 1].map(k => P.reduce((a, p) => a + p[k], 0) / P.length); return P.reduce((a, p) => a + Math.sqrt(d2(p, m)), 0) / P.length; };
  const r1 = rad(X), r2 = rad(X2), dist = (P, r, i, j) => Math.sqrt(d2(P[i], P[j])) / r;
  // A keeps all its neighbours in both networks and sits inside its group (so its label stays clear of the frame);
  // B (in the other pair of groups) is far from A in network 1 and near, but not on top of it, in network 2
  const cen = P => [0, 1, 2, 3].map(g => { const I = P.filter((_, i) => G[i] === g); return [0, 1].map(k => I.reduce((a, p) => a + p[k], 0) / I.length); });
  const c1 = cen(X), c2 = cen(X2), inner = (P, c, r, i) => Math.sqrt(d2(P[i], c[G[i]])) / r < 0.35;
  let best = [0, 0, 1];
  for (let i = 0; i < n; i++) if (shared(i) === K && inner(X, c1, r1, i) && inner(X2, c2, r2, i)) for (let j = 0; j < n; j++) if (G[j] >> 1 !== G[i] >> 1) {
    const e2 = dist(X2, r2, i, j); if (e2 < 0.4) continue;
    const q = dist(X, r1, i, j) / e2; if (q > best[0]) best = [q, i, j];
  }
  const [, A, B] = best;
  return { N, N2, n, G, X, X2, nn1, nn2, A, B };
}
let EIG = null;
const eigen = D => (EIG ??= (() => { const P = walk(D.nn1, D.n), E = eigSym(P);
  // orient eigenvectors 1, 2 like the layer picture (x right, y up) so the embedding and the graph read the same way
  for (const k of [1, 2]) if (E.vec[k].reduce((a, v, i) => a + v * D.X[i][k - 1], 0) < 0) E.vec[k] = E.vec[k].map(v => -v);
  return { P, ...E }; })());

// ------------------------------------------------------------------ drawing helpers
const W = 1480, X0 = 300;                                // every slide: same canvas width; the argument starts at X0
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

// cycle() hands frame() an eased u; these slides keep their own schedule inside a pass, so undo the easing first
const unease = v => v < 0.5 ? Math.sqrt(v / 2) : 1 - Math.sqrt((1 - v) / 2);
const smooth = u => u * u * (3 - 2 * u);
const clamp01 = u => Math.max(0, Math.min(1, u));
const NET1 = [2, 3, 4, 5, 5, 4, 4, 3, 3, 2], NET2 = [2, 5, 4, 2];     // the two toy networks' glyphs (2-D in and out)

// The toy box, the same on every slide that uses the toy (top left): the toy network above three of its layers'
// point clouds (layers 1, 5 and 10): the 240 points enter as one mixed cloud and the flow pulls the groups apart.
// toyBox(svg, {x, y, w}) appends the box at once and fills in the clouds when toys.json has loaded. Returns {g, w, h}.
export function toyBox(svg, { x = 0, y = 0, w = 264 } = {}) {
  const g = s("g", { class: "v2s-toy", transform: `translate(${x},${y})` }), pad = 14, PS = 66, h = 200, LS = [0, 4, NL - 1];
  g.append(s("rect", { x: 0.5, y: 0.5, width: w - 1, height: h - 1, rx: 10, class: "v2s-toybox" }));
  g.append(tx(pad, 31, "v2s-toyt", "toy example"), tx(w - pad, 31, "v2s-toyl", "10 layers", "end"));
  const c0 = pad + PS / 2, c2 = w - pad - PS / 2, col = k => c0 + (c2 - c0) * k / (NL - 1), ny = 62, cy = 96;
  const glyph = net(g, { x: c0, y: ny, w: c2 - c0, h: 18, layers: NL, nodes: NET1, r: 2.5 });
  const clouds = s("g"); g.append(clouds);
  g.append(tx(pad, h - 16, "v2s-toyl", "240 points"));
  svg.append(g);
  load().then(D => {
    LS.forEach((l, q) => {
      const cx = col(l), bx = Math.max(pad - 4, Math.min(w - pad + 4 - PS, cx - PS / 2));
      clouds.append(s("path", { d: `M${f1(glyph.layer(l))},${ny + 13}L${f1(bx + PS / 2)},${cy - 2}`, class: "v2s-toylead" }));
      clouds.append(s("rect", { x: bx, y: cy, width: PS, height: PS, rx: 5, class: "v2s-toyframe" }));
      dots(clouds, fit(D.N.x[l], bx, cy, PS, PS, 5), D.N.x[l], D.G, 1.7, "v2s-tiny");
    });
  });
  return { g, w, h };
}

// ------------------------------------------------------------------ 1 · similarity graph (t-neighbours)
// Two toy networks as two rows from the start. Columns, read left to right: one layer's points; the distance between
// the same two inputs A and B (differs between the rows); A's nearest neighbours (agree); so keep the neighbour graph.
async function stepGraph(body) {
  const D = await load(), { G, X, X2, nn1, nn2, A, B } = D, H = 482;
  const svg = svgRoot(H, "Two toy networks, one per row. For each: the points of one layer; the distance between the same two inputs A and B, which differs between the networks (2.7 against 0.6); A's ten nearest neighbours, which are the same in both; and so the whole nearest-neighbour graph of each network is kept.");
  toyBox(svg);
  const Q = 168, xa = X0 + 156, gap = (W - 44 - xa - 4 * Q) / 3, col = k => xa + k * (Q + gap), rows = [58, 58 + Q + 78];
  // column heads, joined by the reading arrows
  ["points", "distance A–B", "A's neighbours", "neighbour graph"].forEach((t, k) => svg.append(tx(col(k) + Q / 2, 30, "v2s-colh", t, "middle")));
  for (let k = 0; k < 3; k++) arrow(svg, col(k) + Q + 14, 22, col(k + 1) - 14);
  const R = [{ P: X, nn: nn1, L: NL, on: LAYER, nodes: NET1, lab: "network 1" }, { P: X2, nn: nn2, L: 4, on: AT2, nodes: NET2, lab: "network 2" }];
  const scale = P => { const m = [0, 1].map(k => P.reduce((a, p) => a + p[k], 0) / P.length); return P.reduce((a, p) => a + Math.sqrt(d2(p, m)), 0) / P.length; };
  R.forEach((t, q) => {
    const y = rows[q], my = y + Q / 2;
    // the network, beside its row (same pitch for both: depth comparable)
    svg.append(tx(X0, my - 18, "v2s-colh", t.lab));
    net(svg, { x: X0 + 4, y: my + 22, w: 14 * (t.L - 1), h: t.nodes.some(n => n > 3) ? 40 : 20, layers: t.L, nodes: t.nodes, on: [t.on], r: 3 });
    // (a) the points of one layer
    frame(svg, col(0), y, Q, Q);
    const Ma = fit(t.P, col(0), y, Q, Q, 10), ga = s("g"); dots(ga, Ma, t.P, G, 2.6); svg.append(ga);
    // (b) global distance: A and B joined, the distance written beside the line
    frame(svg, col(1), y, Q, Q);
    const Mb = fit(t.P, col(1), y, Q, Q, 10), gb = s("g"); dots(gb, Mb, t.P, G, 2.2, "v2s-faint");
    const a = Mb(t.P[A]), b = Mb(t.P[B]);
    gb.append(s("path", { d: seg(a, b), class: "v2s-ab" }), s("circle", { cx: a[0], cy: a[1], r: 6.5, class: "v2s-ring-a" }), s("circle", { cx: b[0], cy: b[1], r: 6, class: "v2s-ring-b" }));
    const lab = (p, o, str, c) => {
      const L = Math.hypot(p[0] - o[0], p[1] - o[1]) || 1, u = [(p[0] - o[0]) / L, (p[1] - o[1]) / L];
      return tx(Math.max(col(1) + 14, Math.min(col(1) + Q - 14, p[0] + 17 * u[0])), Math.max(y + 22, Math.min(y + Q - 8, p[1] + 17 * u[1] + 8)), c, str, "middle");
    };
    gb.append(lab(a, b, "A", "v2s-tag v2s-acc"), lab(b, a, "B", "v2s-tag"));
    // the distance in units of the cloud's mean radius, written at the middle of the line, off to one side
    const dAB = Math.sqrt(d2(t.P[A], t.P[B])) / scale(t.P), m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], nL = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
    let nx = -(b[1] - a[1]) / nL, ny = (b[0] - a[0]) / nL;             // on the side of the line facing the panel's centre
    if (nx * (col(1) + Q / 2 - m[0]) + ny * (y + Q / 2 - m[1]) < 0) { nx = -nx; ny = -ny; }
    gb.append(tx(Math.max(col(1) + 22, Math.min(col(1) + Q - 22, m[0] + 24 * nx)), Math.max(y + 22, Math.min(y + Q - 8, m[1] + 24 * ny + 7)), "v2s-num", dAB.toFixed(1), "middle"));
    svg.append(gb);
    // (c) neighbours: a close-up of A joined to its k nearest neighbours (a star)
    const c = t.P[A], RZ = 1.45 * Math.sqrt(Math.max(...t.nn[A].map(j => d2(t.P[j], c)))), kz = (Q / 2 - 10) / RZ;
    const Mz = p => [col(2) + Q / 2 + (p[0] - c[0]) * kz, y + Q / 2 - (p[1] - c[1]) * kz];
    frame(svg, col(2), y, Q, Q);
    const z = s("g", { "clip-path": clip(svg, col(2), y, Q, Q) });
    dots(z, Mz, t.P, G, 3.6, "v2s-faint");
    z.append(s("path", { d: edgePath(Mz, t.P, t.nn[A].map(j => [A, j])), class: "v2s-edge-on" }));
    for (const j of t.nn[A]) { const [x, yy] = Mz(t.P[j]); z.append(s("circle", { cx: f1(x), cy: f1(yy), r: 4.4, fill: cls(G[j]), class: "v2s-dot" }), s("circle", { cx: f1(x), cy: f1(yy), r: 7, class: "v2s-ring-n" })); }
    const [ax, ay] = Mz(c); z.append(s("circle", { cx: ax, cy: ay, r: 5, fill: cls(G[A]), class: "v2s-dot" }), s("circle", { cx: ax, cy: ay, r: 9, class: "v2s-ring-a" }));
    svg.append(z);
    // (d) the whole neighbour graph, kept
    frame(svg, col(3), y, Q, Q);
    const Md = fit(t.P, col(3), y, Q, Q, 10);
    svg.append(s("path", { d: edgePath(Md, t.P, undirected(t.nn)), class: "v2s-edge" }));
    const gd = s("g"); dots(gd, Md, t.P, G, 2.6); svg.append(gd);
    svg.append(tx(col(3) + Q + 12, y + Q / 2 + 10, "v2s-sym", "L"));
  });
  // the relations between the two rows: distances differ, neighbours agree
  const ry = rows[0] + Q + 78 / 2 + 18;
  svg.append(tx(col(1) + Q / 2, ry, "v2s-rel", "≠", "middle"), tx(col(2) + Q / 2, ry, "v2s-rel", "=", "middle"));
  const shared = nn1[A].filter(j => nn2[A].includes(j)).length;
  svg.append(tx(col(2) + Q / 2 + 30, ry - 12, "v2s-num", `${shared} of ${K}`));
  body.replaceChildren(svg);
}

// ------------------------------------------------------------------ 2 · spectral embedding (t-modes)
// The graph -> its Laplacian L (a nodes-by-nodes grid) acting on an eigenvector phi (a column as tall as the grid):
// L phi = lambda phi -> phi as a number on every point (phi_1, phi_2 painted on the graph) -> the points placed at
// (phi_1, phi_2). The last panel animates by itself: the points glide between the graph's layout and the embedding.
async function stepEmbed(body) {
  const D = await load(), E = eigen(D), { G, X, nn1, A, n } = D, H = 470;
  const svg = svgRoot(H, "The toy's neighbour graph; its Laplacian L drawn as a grid with one row and one column per point, times an eigenvector phi drawn as a column of one cell per point, equals lambda times phi; the two lowest eigenvectors phi 1 and phi 2 painted on the graph, blue negative and red positive; then the points glide from their place in the graph to their place at (phi 1, phi 2).");
  toyBox(svg);
  const amp = Math.max(...[1, 2].flatMap(k => Array.from(E.vec[k], Math.abs))) * 1.04, mid = 262;
  const edges = undirected(nn1);
  const ringA = (M, r = 7) => { const [x, y] = M(X[A]); return s("circle", { cx: x, cy: y, r, class: "v2s-ring-a" }); };
  // stage 1: the graph
  const S = 188, xa = X0, ya = mid - S / 2;
  svg.append(tx(xa + S / 2, ya - 18, "v2s-colh", "graph", "middle"));
  frame(svg, xa, ya, S, S);
  const Ma = fit(X, xa, ya, S, S, 10);
  svg.append(s("path", { d: edgePath(Ma, X, edges), class: "v2s-edge" }));
  const ga = s("g"); dots(ga, Ma, X, G, 2.8); svg.append(ga, ringA(Ma));
  // stage 2: L (one row and one column per point; inputs ordered by group, then by phi_1) times phi = lambda phi
  const MS = 172, xm = xa + S + 64, ym = mid - MS / 2, cw = 15, c1 = xm + MS + 12, c2 = c1 + cw + 76, u = MS / n;
  arrow(svg, xa + S + 12, mid, xm - 12);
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
  svg.append(tx(xm + MS / 2, ym + MS + 36, "v2s-sym", "L", "middle"), tx(c1 + cw / 2, ym + MS + 36, "v2s-sym", "φ", "middle"), tx(c2 + cw / 2, ym + MS + 36, "v2s-sym", "φ", "middle"));
  svg.append(tx((c1 + cw + c2) / 2 - 14, mid + 10, "v2s-rel2", "=", "middle"), tx((c1 + cw + c2) / 2 + 18, mid + 10, "v2s-math", "λ", "middle"));
  // stage 3: phi_1 and phi_2 painted on the graph: a number on every point
  const Q = 140, xp = c2 + cw + 62, ys = [mid - Q - 12, mid + 12];
  arrow(svg, c2 + cw + 14, mid, xp - 12);
  svg.append(tx(xp + Q / 2 + 14, ys[0] - 16, "v2s-lab", "a number on every point", "middle"));
  [1, 2].forEach((k, q) => {
    frame(svg, xp, ys[q], Q, Q);
    const M = fit(X, xp, ys[q], Q, Q, 8);
    svg.append(s("path", { d: edgePath(M, X, edges), class: "v2s-edge" }));
    const g = s("g"); X.forEach((p, i) => { const [x, y] = M(p); g.append(s("circle", { cx: f1(x), cy: f1(y), r: 2.6, fill: bwr(E.vec[k][i], amp), class: "v2s-dot" })); });
    svg.append(g, ringA(M, 6), tx(xp + Q + 10, ys[q] + Q / 2 + 12, "v2s-phi", `φ_{${k}}`));
  });
  // stage 4: the embedding, axes phi_1 and phi_2, animated: graph layout <-> (phi_1, phi_2)
  const ES = 296, ex = W - ES - 6, ey = mid - ES / 2 - 8, bar = 8;
  arrow(svg, xp + Q + 50, mid, ex - 30);
  frame(svg, ex, ey, ES, ES);
  const Mc = centred(ex, ey, ES, ES, amp, 14), Mg = fit(X, ex, ey, ES, ES, 16);
  const P1 = X.map((_, i) => Mc([E.vec[1][i], E.vec[2][i]])), P0 = X.map(p => Mg(p));
  svg.append(s("path", { d: `M${ex + 6},${ey + ES / 2}H${ex + ES - 6}M${ex + ES / 2},${ey + 6}V${ey + ES - 6}`, class: "v2s-zero" }));
  svg.append(s("rect", { x: ex, y: ey + ES + 8, width: ES, height: bar, fill: gradient(svg), rx: 2 }), s("rect", { x: ex - 8 - bar, y: ey, width: bar, height: ES, fill: gradient(svg, true), rx: 2 }));
  svg.append(tx(ex + ES, ey + ES + 44, "v2s-phi", "φ_{1}", "end"), tx(ex - 24, ey + 24, "v2s-phi", "φ_{2}", "end"));
  const eg = s("path", { class: "v2s-edge" }), drop = s("path", { class: "v2s-drop" }), dg = s("g"), ra = s("circle", { r: 7, class: "v2s-ring-a" });
  const cs = X.map((_, i) => { const c = s("circle", { r: 3.2, fill: cls(G[i]), class: "v2s-dot" }); dg.append(c); return c; });
  svg.append(eg, drop, dg, ra);
  // b = 0: at (phi_1, phi_2);  b = 1: in the graph's layout
  function place(b) {
    const P = P1.map((p, i) => [p[0] + (P0[i][0] - p[0]) * b, p[1] + (P0[i][1] - p[1]) * b]);
    cs.forEach((c, i) => { c.setAttribute("cx", f1(P[i][0])); c.setAttribute("cy", f1(P[i][1])); });
    eg.setAttribute("d", edges.map(([i, j]) => seg(P[i], P[j])).join(""));
    eg.style.strokeOpacity = 0.12 + 0.3 * b;
    const [x, y] = P[A]; ra.setAttribute("cx", f1(x)); ra.setAttribute("cy", f1(y));
    drop.setAttribute("d", `M${f1(x)},${f1(y)}V${ey + ES + 6}M${f1(x)},${f1(y)}H${ex - 6}`); drop.style.opacity = clamp01(1 - 3 * b);
  }
  // one pass (7.5 s): resting at the embedding, back to the graph's layout (1.6 s), a beat there, then slowly out to
  // the embedding (3 s) and rest. Three passes, then a longer rest.
  const T = 7.5, sched = t => t < 1.6 ? smooth(t / 1.6) : t < 2.6 ? 1 : t < 5.6 ? 1 - smooth((t - 2.6) / 3) : 0;
  place(0);
  body.replaceChildren(svg);
  cycle(svg, u => place(u >= 1 ? 0 : sched(unease(u) * T)), { dur: T, hold: 0, lead: 0, repeats: 3, rest: 8 });
}

// ------------------------------------------------------------------ 3 · coupling the layers (t-graph)
// Layer sheets left to right, every input tied to itself on the next sheet -> the supra-Laplacian (block matrix:
// L_1, L_2, ... on the diagonal, the coupling beside) -> spectral embedding of each layer separately vs all layers
// jointly, as paths through depth. The paths grow by themselves (cycle): smooth, layer by layer, then a rest.
async function stepCouple(body) {
  const D = await load(), { N, G, A } = D, own = N.own, joint = N.joint[1], H = 470;
  const svg = svgRoot(H, "Layers 6 to 10 of the toy as sheets from left to right, each with its neighbour graph, every input tied to itself on the next sheet; the supra-Laplacian, a block matrix with each layer's Laplacian L1, L2, ... on the diagonal and the coupling beside it; then paths through depth of four inputs: spectral embedding of each layer separately, whose paths flip and cross, against spectral embedding of all layers jointly, whose paths are smooth.");
  toyBox(svg);
  // tracked inputs: A and, in each other group, the input nearest its group's centre in the joint picture at the last layer
  const trk = [A];
  for (let g = 0; g < 4; g++) if (g !== G[A]) {
    const I = G.map((x, i) => x === g ? i : -1).filter(i => i >= 0), c = [0, 1].map(k => I.reduce((a, i) => a + joint[NL - 1][i][k], 0) / I.length);
    trk.push(I.reduce((b, i) => d2(joint[NL - 1][i], c) < d2(joint[NL - 1][b], c) ? i : b, I[0]));
  }
  // stage 1: five consecutive layers as sheets, left to right; a few inputs per group, their graph, ties to the next sheet
  const sheets = [5, 6, 7, 8, 9], PITCH = 74, SW = 48, SK = 30, SH = 250, SY = 96, sx = q => X0 + 4 + q * PITCH, mid = SY + SK / 2 + SH / 2;
  const sub = [A]; for (let g = 0; g < 4; g++) { const I = G.map((x, i) => x === g && i !== A ? i : -1).filter(i => i >= 0); for (let q = 0; q < 6; q++) sub.push(I[Math.floor(q * I.length / 6)]); }
  const allP = sheets.flatMap(l => sub.map(i => N.x[l][i])), lo = [0, 1].map(k => Math.min(...allP.map(p => p[k]))), hi = [0, 1].map(k => Math.max(...allP.map(p => p[k])));
  const pos = (q, i) => { const p = N.x[sheets[q]][i], u = 0.12 + 0.76 * (p[1] - lo[1]) / (hi[1] - lo[1]), v = 0.08 + 0.84 * (p[0] - lo[0]) / (hi[0] - lo[0]);
    return [sx(q) + u * SW, SY + SK * (1 - u) + (1 - v) * SH]; };
  svg.append(tx(X0, SY - 40, "v2s-lab", "each input tied to itself, next layer"));
  sheets.forEach((l, q) => {
    const x = sx(q), gq = s("g");
    gq.append(s("path", { d: `M${x},${SY + SK}L${x + SW},${SY}V${SY + SH}L${x},${SY + SK + SH}Z`, class: "v2s-sheet" }));
    const P = sub.map(i => N.x[l][i]), nn = knn(P, 3);
    gq.append(s("path", { d: undirected(nn).map(([a, b]) => seg(pos(q, sub[a]), pos(q, sub[b]))).join(""), class: "v2s-edge v2s-edge-sheet" }));
    if (q < sheets.length - 1) gq.append(s("path", { d: sub.filter(i => i !== A).map(i => seg(pos(q, i), pos(q + 1, i))).join(""), class: "v2s-tie" }));
    for (const i of sub) { const [x2, y2] = pos(q, i); gq.append(s("circle", { cx: f1(x2), cy: f1(y2), r: 3.8, fill: cls(G[i]), class: "v2s-dot" })); }
    gq.append(tx(x + SW / 2, SY + SK + SH + 32, "v2s-lay2", q ? `${l + 1}` : `layer ${l + 1}`, "middle"));
    svg.append(gq);
  });
  const chain = sheets.map((_, q) => pos(q, A));
  svg.append(s("path", { d: "M" + chain.map(p => p.map(f1).join(",")).join("L"), class: "v2s-tie-a" }));
  chain.forEach(([x, y]) => svg.append(s("circle", { cx: x, cy: y, r: 6, class: "v2s-ring-a" })));
  { const [x, y] = chain[0]; svg.append(tx(x - 11, y + 7, "v2s-tag v2s-acc", "A", "end")); }
  // stage 2: the supra-Laplacian: a block matrix, one block row and column per layer (each block nodes x nodes);
  // the layers' own Laplacians on the diagonal, the coupling (the identity: each input to itself) beside them
  const MS = 206, nb = 5, bs = MS / nb, xm = sx(sheets.length - 1) + SW + 66, ym = mid - MS / 2 + 6, mat = s("g");
  arrow(svg, sx(sheets.length - 1) + SW + 14, mid, xm - 14);
  const lab = ["L_{1}", "L_{2}", "L_{3}", "⋱", "L_{10}"];
  for (let r = 0; r < nb; r++) for (let c = 0; c < nb; c++) {
    const x = xm + c * bs, y = ym + r * bs;
    if (r === c) {
      mat.append(s("rect", { x: x + 1.5, y: y + 1.5, width: bs - 3, height: bs - 3, rx: 2, class: r === 3 ? "v2s-blk v2s-blk-dots" : "v2s-blk" }));
      mat.append(tx(x + bs / 2, y + bs / 2 + 8, r === 3 ? "v2s-blkdots" : "v2s-blklab", lab[r], "middle"));
    } else if (Math.abs(r - c) === 1) {
      mat.append(s("rect", { x: x + 1.5, y: y + 1.5, width: bs - 3, height: bs - 3, rx: 2, class: "v2s-cpl" }), s("path", { d: `M${x + 6},${y + 6}L${x + bs - 6},${y + bs - 6}`, class: "v2s-cpld" }));
    }
  }
  mat.append(s("rect", { x: xm, y: ym, width: MS, height: MS, class: "v2s-mat" }));
  svg.append(mat);
  { const t = tx(xm + MS / 2, ym - 22, "v2s-colh", "Supra-Laplacian ", "middle"); t.append(s("tspan", { class: "v2s-sym2" }, "𝓛")); svg.append(t); }
  // "coupling", pointing at the lowest off-diagonal block
  const cbx = xm + 3.5 * bs, cby = ym + 5 * bs;
  svg.append(s("path", { d: `M${cbx},${cby - 6}V${cby + 16}`, class: "v2s-lead" }), tx(cbx, cby + 38, "v2s-lab", "coupling", "middle"));
  // stage 3: spectral embedding, each layer separately  vs  all layers jointly; paths through depth that grow by themselves
  const PS = 214, pg = 62, px0 = xm + MS + 64, PY = mid - PS / 2 + 18;
  arrow(svg, xm + MS + 14, mid, px0 - 14);
  const panels = [{ Y: own, lab: "each layer separately", x: px0 }, { Y: joint, lab: "all layers jointly", x: px0 + PS + pg }];
  svg.append(tx(px0 + PS + pg / 2, PY + PS / 2 + 8, "v2s-vs", "vs", "middle"));
  // the network above both panels, the current layer lit
  const gl = net(svg, { x: px0 + 10, y: PY - 94, w: 2 * PS + pg - 110, h: 20, layers: NL, nodes: NET1, r: 3 });
  const gnodes = [...gl.g.querySelectorAll(".v2-net-n")];                // each node carries data-k = its layer
  const layLab = tx(px0 + 2 * PS + pg, PY - 86, "v2s-lay", "", "end"); svg.append(layLab);
  const dyn = panels.map(R => {
    frame(svg, R.x, PY, PS, PS);
    svg.append(tx(R.x + PS / 2, PY - 44, "v2s-lab v2s-small", "spectral embedding", "middle"), tx(R.x + PS / 2, PY - 16, "v2s-colh v2s-colh2", R.lab, "middle"));
    // scale. Separately: one box for all layers. Jointly: the picture grows ~6x through depth, so a camera follows it
    // (fits the tracked paths at the current layer, never zooming in more than 2.4x; outliers are clipped) and says so
    const J = R.Y === joint, cx0 = R.x + PS / 2, cy0 = PY + PS / 2;
    const ampAll = Math.max(...R.Y.flat(2).map(Math.abs)) * 1.04;
    const ampL = R.Y.map(Ly => Math.max(ampAll / 2.4, Math.max(...trk.flatMap(i => Ly[i].map(Math.abs))) * 1.12));
    const ampAt = f => { if (!J) return ampAll; const l = Math.min(NL - 2, Math.floor(f)), w = clamp01(f - l); return ampL[l] + (ampL[l + 1] - ampL[l]) * w; };
    let M = centred(R.x, PY, PS, PS, ampAt(NL - 1), J ? 10 : 12);
    const zoom = J ? tx(R.x + 8, PY + 20, "v2s-lab v2s-small v2s-zoom", "", "start") : null; if (zoom) svg.append(zoom);
    svg.append(s("path", { d: `M${R.x + 6},${PY + PS / 2}H${R.x + PS - 6}M${R.x + PS / 2},${PY + 6}V${PY + PS - 6}`, class: "v2s-zero" }));
    const g = s("g", J ? { "clip-path": clip(svg, R.x, PY, PS, PS) } : {}); svg.append(g);
    const cloud = R.Y[0].map((_, i) => { const c = s("circle", { r: 2.1, fill: cls(G[i]), class: "v2s-dot v2s-faint" }); g.append(c); return c; });
    const order = [...trk.slice(1), A];
    const lines = order.map(i => { const p = s("polyline", { class: i === A ? "v2s-path v2s-path-a" : "v2s-path", ...(i === A ? {} : { stroke: cls(G[i]) }) }); g.append(p); return p; });
    const heads = order.map(i => { const c = s("circle", { r: i === A ? 6 : 4.5, fill: cls(G[i]), class: i === A ? "v2s-trk v2s-trk-a" : "v2s-trk" }); g.append(c); return c; });
    // the tag rides out along A's final direction, always beyond the cloud, so it never sits on the clump
    const tag = J ? tx(0, 0, "v2s-tag v2s-acc v2s-phiA", "Φ(A, ℓ)") : null; if (tag) svg.append(tag);
    let tagK = 0; const leader = J ? s("path", { class: "v2s-phiA-lead" }) : null; if (leader) svg.insertBefore(leader, tag);
    const fA = M(R.Y[NL - 1][A]), uA = (([dx, dy]) => { const n = Math.hypot(dx, dy) || 1; return [dx / n, dy / n]; })([fA[0] - cx0, fA[1] - cy0]);
    const at = (i, f) => { const l = Math.min(NL - 2, Math.floor(f)), w = smooth(clamp01(f - l)), a = R.Y[l][i], b = R.Y[l + 1][i]; return M([a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w]); };
    return { g, draw(f) {                                                    // f in [0, NL-1]: fractional layer
      if (J) { const a = ampAt(f); M = centred(R.x, PY, PS, PS, a, 10); const z = ampAll / a; zoom.textContent = z > 1.05 ? `zoom \u00d7${z.toFixed(1)}` : ""; }
      const rr = [], P = [];
      cloud.forEach((c, i) => { const [x, y] = at(i, f); c.setAttribute("cx", f1(x)); c.setAttribute("cy", f1(y)); rr.push(Math.hypot(x - cx0, y - cy0)); P.push([x, y]); });
      const rc = rr.sort((a, b) => a - b)[Math.floor(rr.length * 0.92)];   // the cloud's radius, ignoring the few strays
      order.forEach((i, q) => {
        const pts = []; for (let l = 0; l <= Math.floor(f) && l < NL; l++) pts.push(M(R.Y[l][i]));
        const e = at(i, f); pts.push(e);
        lines[q].setAttribute("points", pts.map(p => p.map(f1).join(",")).join(" "));
        heads[q].setAttribute("cx", f1(e[0])); heads[q].setAttribute("cy", f1(e[1]));
        if (tag && i === A) {
          // first choice: the panel corner A heads for (a thin leader to the head); else beside the head. Each candidate is
          // the tag's box (x, baseline y, anchor 0/0.5/1); keep the first that stays in the panel, off the head and (nearly)
          // off the cloud, else the one covering fewest points
          const W = 74, Hh = 20, m = 8;
          const corner = [uA[0] > 0 ? R.x + PS - m : R.x + m, uA[1] > 0 ? PY + PS - m - 4 : PY + m + Hh + 18, uA[0] > 0 ? 1 : 0];
          const cands = [corner, [e[0] - 14, e[1] + 6, 1], [e[0] + 14, e[1] + 6, 0], [e[0], e[1] - 14, 0.5], [e[0], e[1] + 26, 0.5]];
          const box = ([x, y, a]) => [x - a * W, y - Hh + 4, x - a * W + W, y + 4];
          const covers = c => { const [l, tp, r, b] = box(c); return P.filter(([x, y]) => x > l - 3 && x < r + 3 && y > tp - 3 && y < b + 3).length; };
          const inside = c => { const [l, tp, r, b] = box(c); return l >= R.x + m - 1 && r <= R.x + PS - m + 1 && tp >= PY + m && b <= PY + PS - m && !(e[0] > l - 5 && e[0] < r + 5 && e[1] > tp - 5 && e[1] < b + 5); };
          const good = c => inside(c) && covers(c) <= 2;                       // stay with the last choice while it works (no flicker)
          let k = good(cands[tagK]) ? tagK : cands.findIndex(good);
          if (k < 0) { const ok = cands.map((c, q) => q).filter(q => inside(cands[q])); k = ok.length ? ok.reduce((a, q) => covers(cands[q]) < covers(cands[a]) ? q : a) : 0; }
          tagK = k; const pick = cands[k], [l, tp, r, b] = box(pick);
          const lx = Math.max(l, Math.min(r, e[0])), ly = Math.max(tp, Math.min(b, e[1])), far = Math.hypot(e[0] - lx, e[1] - ly) > 26;
          leader.setAttribute("d", far ? `M${f1(lx + Math.sign(e[0] - lx) * 3)},${f1(ly + Math.sign(e[1] - ly) * 3)}L${f1(e[0])},${f1(e[1])}` : "");
          tag.setAttribute("x", f1(pick[0])); tag.setAttribute("y", f1(pick[1])); tag.setAttribute("text-anchor", ["start", "middle", "end"][pick[2] * 2]);
        }
      });
    } };
  });
  function show(f, op) {
    for (const r of dyn) { r.draw(f); r.g.style.opacity = op; }
    const L = Math.round(f); gnodes.forEach(c => c.classList.toggle("on", +c.dataset.k === L));
    layLab.textContent = `layer ${L + 1}`;
  }
  // one pass (16 s): fade in at layer 1, glide through the ten layers (8.5 s, easing into every layer), hold the
  // finished paths (6 s), fade out; then the next pass
  const T = 16, sched = t => t < 0.6 ? [0, t / 0.6] : t < 9.1 ? [(NL - 1) * (t - 0.6) / 8.5, 1] : t < 15.1 ? [NL - 1, 1] : [NL - 1, 1 - (t - 15.1) / 0.9];
  show(NL - 1, 1);
  body.replaceChildren(svg);
  cycle(svg, u => { const [f, op] = u >= 1 ? [NL - 1, 1] : sched(unease(u) * T); show(f, clamp01(op)); }, { dur: T, hold: 0, lead: 0 });
}

export const V2STEPS = { "step-graph": stepGraph, "step-embed": stepEmbed, "step-couple": stepCouple };
export const _test = { knn, walk, eigSym };
