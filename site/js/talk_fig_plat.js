// Talk tab: slides t-cloud, t-plateaus and t-cells, drawn as one picture that is built up across the three slides.
//   cloud3   (t-cloud):    ResNet-20 as the shared stream glyph; the N = 2,000 probe images give one point cloud per
//                          layer (real data: per-layer 2-D PCA, view depth-pca); image i ringed in every cloud.
//   plateau4 (t-plateaus): the same glyph and the same cloud at layer l = block 9; a zoom into it with cells drawn
//                          over the real points; one activation h, the arrow h + eps v crossing one cell boundary,
//                          and the plateau curve along that arrow.
//   cells3   (t-cells):    the same zoom and the same cells: (a) organised by kind, (b) meso-cells from the
//                          nearest-neighbour graph of the probe points.
import { s, tx, rng, cls, stream, CLASS_NOTE } from "./talk_fig_common.js";

// ResNet-20 has 12 sites: stem, blocks 1-9, pool, logits. Drawn as 11 grey blocks, so stream site k = data site k.
const NET = { x: 200, y: 66, w: 1240, blocks: 11 };
const SITE_NAME = ["stem", "block 1", "block 2", "block 3", "block 4", "block 5", "block 6", "block 7", "block 8", "block 9", "pool", "logits"];
const DIM = { 0: "16,384", 5: "8,192", 9: "4,096" };   // 16·32·32, 32·16·16, 64·8·8
const ELL = 9;                                          // the layer of slides t-plateaus and t-cells
const ZC = [-0.12, -0.04], ZS = 0.2;                   // zoom window (data units, radius-normalised) at layer ELL

// ---------------------------------------------------------------- data (cached)
let DATA;
const getJson = async u => { const r = await fetch(u); if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`); return r.json(); };
const getBuf = async (u, gz) => {
  const r = await fetch(u); if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`);
  return gz ? new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer() : r.arrayBuffer();
};
const load = () => DATA ??= (async () => {
  const [meta, buf, lab, pm] = await Promise.all([
    getJson("assets/primer/views/depth-pca.json"), getBuf("assets/primer/views/depth-pca.bin.gz", true),
    getBuf("d/labels.bin"), getJson("d/meta.json")]);
  const N = meta.n, raw = new Int16Array(buf), labels = new Uint8Array(lab);
  // network 0 (ResNet-20 seed 0); each layer scaled by the 99th-percentile radius; y up
  const layers = new Map();
  const layer = a => {
    if (layers.has(a)) return layers.get(a);
    const P = new Float64Array(2 * N), rs = [];
    for (let i = 0; i < N; i++) { const o = (a * N + i) * 2; P[2 * i] = raw[o]; P[2 * i + 1] = raw[o + 1]; rs.push(Math.hypot(raw[o], raw[o + 1])); }
    rs.sort((x, y) => x - y); const r = rs[Math.floor(0.99 * (N - 1))] || 1;
    for (let k = 0; k < 2 * N; k++) P[k] /= r;
    layers.set(a, P); return P;
  };
  const sprite = new Image(); sprite.src = "d/sprite.webp"; await sprite.decode().catch(() => {});
  const order = Array.from({ length: N }, (_, i) => i), R = rng(3);
  for (let i = N - 1; i > 0; i--) { const j = Math.floor(R() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
  return { N, labels, layer, order, sprite, cols: pm.sprite_cols || 50 };
})();

// ---------------------------------------------------------------- geometry: a Voronoi tiling of the box [0,1000]²
const BOX = [0, 0, 1000, 1000];
const d2 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const nearest = (pts, p, skip = -1) => { let b = -1, bd = Infinity; pts.forEach((q, j) => { if (j === skip) return; const d = d2(q, p); if (d < bd) { bd = d; b = j; } }); return b; };
function vcell(seeds, i, [x0, y0, x1, y1]) {
  let P = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
  const [ax, ay] = seeds[i];
  seeds.forEach(([bx, by], j) => {
    if (j === i) return;
    const nx = bx - ax, ny = by - ay, c = (nx * (ax + bx) + ny * (ay + by)) / 2, f = ([x, y]) => nx * x + ny * y - c, out = [];
    P.forEach((p, k) => {
      const q = P[(k + 1) % P.length], fp = f(p), fq = f(q);
      if (fp <= 0) out.push(p);
      if ((fp < 0) !== (fq < 0) && fp !== fq) { const u = fp / (fp - fq); out.push([p[0] + u * (q[0] - p[0]), p[1] + u * (q[1] - p[1])]); }
    });
    P = out;
  });
  return P;
}
function tile(seeds) {
  const P = seeds.map((_, i) => vcell(seeds, i, BOX)), E = [], B = [], eps = 1e-6;
  P.forEach((Q, i) => Q.forEach((p, k) => {
    const q = Q[(k + 1) % Q.length], m = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2];
    if (Math.abs(m[0] - BOX[0]) < eps || Math.abs(m[0] - BOX[2]) < eps || Math.abs(m[1] - BOX[1]) < eps || Math.abs(m[1] - BOX[3]) < eps) { B.push([p, q, i]); return; }
    const j = nearest(seeds, m, i);
    if (Math.abs(d2(m, seeds[i]) - d2(m, seeds[j])) < 1e-3 && i < j) E.push([p, q, i, j]);
  }));
  return { P, E, B };
}
const SEEDS = (() => { const R = rng(41), out = [], n = 11, jit = 0.75; for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) out.push([(c + (1 - jit) / 2 + jit * R()) / n * 1000, (r + (1 - jit) / 2 + jit * R()) / n * 1000]); return out; })();
const TILE = tile(SEEDS);
const cellOf = p => nearest(SEEDS, p);

// probe points inside the zoom window, in box units
function zoomPts(D) {
  const P = D.layer(ELL), out = [];
  for (let i = 0; i < D.N; i++) {
    const u = (P[2 * i] - (ZC[0] - ZS / 2)) / ZS, v = ((ZC[1] + ZS / 2) - P[2 * i + 1]) / ZS;
    if (u > 0.015 && u < 0.985 && v > 0.015 && v < 0.985) out.push({ i, c: D.labels[i], p: [u * 1000, v * 1000] });
  }
  return out;
}
// the activation h and the arrow h + εv: a probe point near the middle of the zoom and a direction in which the arrow
// stays in the cell of h for a fraction TAU of its length, then crosses one boundary into one neighbouring cell
// (as long as possible, so that it is visible; clear of other probe points)
let PICK;
function pickH(Z) {
  if (PICK) return PICK;
  const TAU = 0.38; let best = null;
  Z.forEach(h => {
    if (h.p[0] < 280 || h.p[0] > 720 || h.p[1] < 280 || h.p[1] > 720) return;
    const ci = cellOf(h.p);
    for (let t = 0; t < 72; t++) {
      const th = t / 72 * 2 * Math.PI, dir = [Math.cos(th), Math.sin(th)], at = u => [h.p[0] + dir[0] * u, h.p[1] + dir[1] * u];
      let e = 0; while (e < 400 && cellOf(at(e)) === ci) e += 2;
      const L = e / TAU; if (L > 330) continue;
      const j = cellOf(at(e + 1)); let ok = true;
      for (let u = e + 2; u <= L + 12 && ok; u += 3) if (cellOf(at(u)) !== j) ok = false;
      for (const z of Z) if (z !== h) for (let u = 0; u <= L && ok; u += 10) if (d2(z.p, at(u)) < 20) ok = false;
      if (!ok) continue;
      const da = Math.abs(((th - Math.PI * 1.85 + 3 * Math.PI) % (2 * Math.PI)) - Math.PI), score = e - 12 * da;
      if (!best || score > best.score) best = { h, ci, j, dir, e, L, tip: at(L), score };
    }
  });
  return PICK = { ...best, tau: TAU };
}

// ---------------------------------------------------------------- drawing helpers
const ln = (x1, y1, x2, y2, cl, extra = {}) => s("line", { x1, y1, x2, y2, class: cl, ...extra });
const arrowDefs = (svg, id, fill) => svg.append(s("defs", {}, s("marker", { id, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 5, markerHeight: 5, orient: "auto-start-reverse" }, s("path", { d: "M0,0 L10,5 L0,10 z", fill }))));
const poly = (Q, f) => Q.map(p => f(p).map(v => v.toFixed(1)).join(",")).join(" ");

// a whole layer's cloud in a square panel; returns the map from data coordinates to the panel
function cloud(g, D, a, x, y, size, { r = 2.1, ring = -1 } = {}) {
  const P = D.layer(a), E = 1.08, M = (u, v) => [x + (u / E + 1) / 2 * size, y + (1 - v / E) / 2 * size];
  g.append(s("rect", { x, y, width: size, height: size, rx: 6, class: "tp-panel" }));
  const dots = s("g", {});
  D.order.forEach(i => {
    const u = P[2 * i], v = P[2 * i + 1]; if (Math.abs(u) > E * 0.985 || Math.abs(v) > E * 0.985) return;
    const [px, py] = M(u, v); dots.append(s("circle", { cx: px.toFixed(1), cy: py.toFixed(1), r, fill: cls(D.labels[i]) }));
  });
  g.append(dots);
  let at = null;
  if (ring >= 0) { at = M(P[2 * ring], P[2 * ring + 1]); g.append(s("circle", { cx: at[0], cy: at[1], r: 9, class: "tp-ring" })); }
  return { M, at };
}
function thumb(svg, D, i, x, y, sz, cl) {
  const c = D.sprite.naturalWidth / D.cols;
  if (c) {
    // the page CSS sizes every nested <svg> to 100% width, so crop the sprite with a clip path instead
    const id = `tp-clip-${i}-${Math.round(x)}`, k = sz / c;
    svg.append(s("clipPath", { id }, s("rect", { x, y, width: sz, height: sz })));
    svg.append(s("image", { href: "d/sprite.webp", x: x - (i % D.cols) * c * k, y: y - Math.floor(i / D.cols) * c * k, width: D.sprite.naturalWidth * k, height: D.sprite.naturalHeight * k, "clip-path": `url(#${id})`, style: "image-rendering: pixelated" }));
  }
  svg.append(s("rect", { x, y, width: sz, height: sz, class: cl }));
}

// ================= slide t-cloud
async function cloud3(body) {
  const D = await load(), Z = zoomPts(D), H0 = pickH(Z), img = H0.h.i;
  const W = 1480, H = 572, SZ = 320;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", class: "tc-svg", "aria-label": "ResNet-20 drawn as a residual stream with grey blocks; N = 2,000 images go in. At the stem, block 5 and block 9 the activations of all images are shown as a point cloud (2-D PCA projection, colour = class); one image i is ringed in every cloud." });
  arrowDefs(svg, "tp-ar-fg", "var(--fg)");
  const net = stream(svg, { ...NET, read: [0, 5, 9], labels: { output: "logits" } });
  svg.append(tx(NET.x + NET.w / 2, 18, "tp-netname", "ResNet-20", "middle"));
  // input: a stack of probe images, image i on top
  [1203, 777, 58].forEach((k, j) => thumb(svg, D, k, 38 + j * 12, 22 + j * 12, 64, "tp-thumb"));
  thumb(svg, D, img, 74, 58, 64, "tp-thumb tp-thumb-i");
  svg.append(tx(106, 150, "tp-acc tp-lab22", "image i", "middle"), tx(106, 176, "td-s", "of N = 2,000", "middle"));
  svg.append(s("path", { d: `M${146},${NET.y} H${NET.x - 6}`, class: "tp-in", "marker-end": "url(#tp-ar-fg)" }));
  // three layers, each cloud under the site it is read from
  const xs = [110, 610, 1020];
  [0, 5, 9].forEach((a, k) => {
    const x = xs[k], y = 190, sx = net.site(a);
    svg.append(s("path", { d: `M${sx},${NET.y + 9} L${x + SZ / 2},${y - 4}`, class: "tp-lead" }));
    const { at } = cloud(svg, D, a, x, y, SZ, { ring: img });
    svg.append(tx(at[0] + 14, at[1] - 12, "tp-acc tp-lab22 tp-halo", "h_{i}^{ℓ}"));
    const lab = tx(x + SZ / 2, y + SZ + 32, "tp-lab24", `ℓ = ${SITE_NAME[a]}`, "middle");
    lab.append(s("tspan", { class: "tp-dimt", dx: 16 }, `d = ${DIM[a]}`));
    svg.append(lab);
  });
  svg.append(tx(W / 2, H - 6, "td-s", `each panel: 2-D PCA projection of the 2,000 activations at that layer (${CLASS_NOTE})`, "middle"));
  body.replaceChildren(svg);
}

// ================= slide t-plateaus
async function plateau4(body) {
  const D = await load(), Z = zoomPts(D), A = pickH(Z);
  const W = 1480, H = 572;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", class: "tc-svg", "aria-label": "Left: the point cloud of ResNet-20 at layer l = block 9 (colour = class) with a small square zoomed. Middle: the zoomed square, divided into cells; the activation h of one image, and an arrow h + eps v that crosses one cell boundary. Right: distance of g_l(h + eps v) from g_l(h) against eps along the arrow: flat while h + eps v stays in the cell of h, then rising quickly after the boundary." });
  arrowDefs(svg, "tp-ar-acc", "var(--accent)"); arrowDefs(svg, "tp-ar-fg", "var(--fg)");
  const net = stream(svg, { ...NET, read: [ELL], labels: { input: "images", output: "logits" } });
  svg.append(tx(NET.x + NET.w / 2, 18, "tp-netname", "ResNet-20", "middle"));
  const s9 = net.site(ELL), s11 = net.site(11);
  svg.append(s("circle", { cx: s11, cy: NET.y, r: 7, class: "tp-out" }));
  svg.append(s("path", { d: `M${s9},${NET.y + 14} V${NET.y + 24} H${s11} V${NET.y + 14}`, class: "tp-brk" }));
  svg.append(tx((s9 + s11) / 2 + 6, NET.y + 54, "tp-lab22", "g_{ℓ}: rest of network", "middle"));
  svg.append(tx(s9 - 16, NET.y + 30, "tp-acc tp-lab22", "h at layer ℓ", "end"));

  // (left) the whole cloud at layer ℓ with the zoom square
  const cx = 16, cy = 134, CS = 290;
  svg.append(s("path", { d: `M${s9},${NET.y + 10} V${112} H${cx + CS / 2} V${cy - 3}`, class: "tp-lead" }));
  const { M } = cloud(svg, D, ELL, cx, cy, CS, { r: 1.6, ring: A.h.i });
  const z0 = M(ZC[0] - ZS / 2, ZC[1] + ZS / 2), z1 = M(ZC[0] + ZS / 2, ZC[1] - ZS / 2);
  svg.append(s("rect", { x: z0[0], y: z0[1], width: z1[0] - z0[0], height: z1[1] - z0[1], class: "tp-zoom" }));
  svg.append(tx(cx + CS / 2, cy + CS + 32, "tp-lab22", "layer ℓ = block 9", "middle"));
  svg.append(tx(cx + CS / 2, cy + CS + 58, "td-s", `(${CLASS_NOTE}, 2-D PCA)`, "middle"));

  // (middle) the zoom: cells over the real points
  const zx = 360, zy = 134, ZW = 400, k = ZW / 1000, F = p => [zx + p[0] * k, zy + p[1] * k];
  svg.append(ln(z1[0], z0[1], zx, zy, "tp-zl"), ln(z1[0], z1[1], zx, zy + ZW, "tp-zl"));
  const g = s("g", {});
  TILE.P.forEach((Q, i) => g.append(s("polygon", { points: poly(Q, F), class: i === A.ci ? "tp-cell-h" : i === A.j ? "tp-cell-j" : "tp-cell" })));
  TILE.E.forEach(([p, q]) => { const a = F(p), b = F(q); g.append(ln(a[0], a[1], b[0], b[1], "tp-edge")); });
  g.append(s("rect", { x: zx, y: zy, width: ZW, height: ZW, class: "tp-zbox" }));
  Z.forEach(z => { if (z === A.h) return; const [x, y] = F(z.p); g.append(s("circle", { cx: x, cy: y, r: 6.5, fill: cls(z.c), class: "tp-dot" })); });
  const hp = F(A.h.p), tp = F(A.tip), xp = F([A.h.p[0] + A.dir[0] * A.e, A.h.p[1] + A.dir[1] * A.e]);
  g.append(s("path", { d: `M${hp[0]},${hp[1]} L${tp[0]},${tp[1]}`, class: "tp-pert", "marker-end": "url(#tp-ar-acc)" }));
  g.append(s("circle", { cx: hp[0], cy: hp[1], r: 7, fill: cls(A.h.c), class: "tp-dot" }), s("circle", { cx: hp[0], cy: hp[1], r: 11, class: "tp-ring" }));
  g.append(s("circle", { cx: xp[0], cy: xp[1], r: 5.5, class: "tp-cross" }));
  svg.append(g);
  svg.append(tx(hp[0] - 16, hp[1] + 30, "tp-acc tp-lab24 tp-halo", "h", "end"));
  svg.append(tx(tp[0] + 4, tp[1] - 16, "tp-acc tp-lab22 tp-halo", "h + εv", "middle"));
  svg.append(tx(zx + ZW / 2, zy + ZW + 30, "tp-lab22", "cells (schematic): g_{ℓ} nearly constant on each", "middle"));

  // (right) the plateau curve along the arrow
  const px0 = 880, px1 = 1450, pyb = 480, pyt = 170, tau = A.tau;
  const fn = r => 0.03 * r + 0.62 / (1 + Math.exp(-(r - tau) / 0.022)) + 0.55 * Math.max(0, r - tau) ** 1.2, fm = fn(1);
  const X = r => px0 + r * (px1 - px0), Y = v => pyb - (v / fm) * (pyb - pyt - 10);
  svg.append(s("rect", { x: X(0), y: pyt, width: X(tau) - X(0), height: pyb - pyt, class: "tp-band-h" }));
  svg.append(s("rect", { x: X(tau), y: pyt, width: X(1) - X(tau), height: pyb - pyt, class: "tp-band-j" }));
  svg.append(s("path", { d: `M${px0},${pyt - 6} V${pyb} H${px1 + 6}`, class: "tp-axis" }));
  svg.append(ln(X(tau), pyt, X(tau), pyb, "tp-thr"));
  svg.append(s("path", { d: "M" + Array.from({ length: 201 }, (_, i) => `${X(i / 200).toFixed(1)},${Y(fn(i / 200)).toFixed(1)}`).join(" L"), class: "tp-curve" }));
  svg.append(s("circle", { cx: X(tau), cy: Y(fn(tau)), r: 5.5, class: "tp-cross" }));
  svg.append(tx(X(tau / 2), pyt + 30, "tp-lab22", "plateau", "middle"), tx(X(tau / 2), pyt + 56, "td-s", "same cell as h", "middle"));
  svg.append(tx(X(tau) + 12, pyt + 30, "tp-lab22", "boundary crossed"), tx(X(tau) + 12, pyt + 56, "td-s", "next cell"));
  svg.append(tx(px0, pyb + 26, "td-s", "0", "middle"), tx(px1, pyb + 28, "tp-acc tp-lab22", "h + εv", "end"));
  svg.append(tx((px0 + px1) / 2, pyb + 34, "tp-lab22", "ε: distance along the arrow from h", "middle"));
  const yl = s("g", { transform: `translate(${px0 - 22} ${(pyb + pyt) / 2}) rotate(-90)` });
  yl.append(tx(0, 0, "tp-lab22", "‖g_{ℓ}(h + εv) − g_{ℓ}(h)‖", "middle"));
  svg.append(yl);
  svg.append(s("path", { d: `M${s11},${NET.y + 12} V${NET.y + 60} M${s11},${NET.y + 60} L${s11},${pyt - 14}`, class: "tp-lead2", "marker-end": "url(#tp-ar-fg)" }));
  svg.append(tx(s11 + 14, NET.y + 30, "tp-lab22", "g_{ℓ}(h)", "start"));
  body.replaceChildren(svg);
}

// ================= slide t-cells
const KINDS = [
  { n: "tabby cat", c: 3, at: [190, 210], mix: "white 28%" },
  { n: "black cat", c: 3, at: [400, 110], mix: "black 45%" },
  { n: "terrier", c: 5, at: [150, 700], mix: "black 35%" },
  { n: "poodle", c: 5, at: [410, 830], mix: "white 25%" },
  { n: "", c: 3, at: [320, 400], mix: "" },
  { n: "", c: 5, at: [300, 600], mix: "white 5%" },
  { n: "truck", c: 9, at: [820, 260], mix: "" },
  { n: "automobile", c: 1, at: [820, 760], mix: "" },
];
const animal = c => c >= 2 && c <= 7;
const kcol = k => !animal(k.c) ? "color-mix(in srgb, var(--fg) 9%, transparent)" : k.mix ? `color-mix(in srgb, ${cls(k.c)}, ${k.mix.split(" ")[0]} ${k.mix.split(" ")[1]})` : cls(k.c);
const KIND = (() => { const R = rng(5); return SEEDS.map(p => { let b = 0, bd = Infinity; KINDS.forEach((k, j) => { const d = d2(p, k.at) * (1 + 0.3 * (R() - 0.5)); if (d < bd) { bd = d; b = j; } }); return b; }); })();

// k-means of the probe points in the zoom (2-D, seeded), then each cell takes the group of its nearest probe point
function mesoOf(Z, K = 6) {
  const R = rng(11); let C = Array.from({ length: K }, (_, j) => Z[Math.floor((j + R() * 0.9) / K * Z.length)].p.slice());
  let a = Z.map(() => 0);
  for (let it = 0; it < 30; it++) {
    a = Z.map(z => nearest(C, z.p));
    C = C.map((c, j) => { const m = Z.filter((_, i) => a[i] === j); return m.length ? [m.reduce((s, z) => s + z.p[0], 0) / m.length, m.reduce((s, z) => s + z.p[1], 0) / m.length] : c; });
  }
  const pts = Z.map(z => z.p);
  return SEEDS.map(p => a[nearest(pts, p)]);
}

async function cells3(body) {
  const D = await load(), Z = zoomPts(D);
  const W = 1480, H = 570, PS = 470, py = 46;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", class: "tc-svg", "aria-label": "The same zoomed cells at layer l twice. (a) The goal: cells coloured by class with shades for kinds within a class: tabby cat, black cat, terrier, poodle, truck, automobile; the cat and dog cells together form the animal region. (b) This talk: the probe points (colour = class) and their nearest-neighbour graph; meso-cells, bold outlines each a union of many cells." });
  const k = PS / 1000;
  // ---------------- (a) the goal
  const ax = 6, A = p => [ax + p[0] * k, py + p[1] * k];
  svg.append(tx(ax, 28, "tp-h", "(a) The goal: how the cells are organised"));
  TILE.P.forEach((Q, i) => svg.append(s("polygon", { points: poly(Q, A), class: "tp-kind", style: `fill: ${kcol(KINDS[KIND[i]])}` })));
  TILE.E.forEach(([p, q, i, j]) => {
    const a = A(p), b = A(q), ki = KINDS[KIND[i]], kj = KINDS[KIND[j]];
    const c = animal(ki.c) !== animal(kj.c) ? "tp-animal" : KIND[i] === KIND[j] ? "tp-edge" : ki.c !== kj.c ? "tp-fam" : "tp-sub";
    svg.append(ln(a[0], a[1], b[0], b[1], c));
  });
  TILE.B.forEach(([p, q, i]) => { if (animal(KINDS[KIND[i]].c)) { const a = A(p), b = A(q); svg.append(ln(a[0], a[1], b[0], b[1], "tp-animal")); } });
  svg.append(s("rect", { x: ax, y: py, width: PS, height: PS, class: "tp-zbox" }));
  KINDS.forEach((kd, j) => {
    if (!kd.n) return;
    const mem = SEEDS.filter((_, i) => KIND[i] === j), m = [mem.reduce((s, p) => s + p[0], 0) / mem.length, mem.reduce((s, p) => s + p[1], 0) / mem.length], [x, y] = A(m);
    svg.append(tx(x, y + 8, animal(kd.c) ? "tp-klab" : "tp-klab tp-mute", kd.n, "middle"));
  });
  const lx0 = ax + PS + 18;
  svg.append(tx(lx0, py + 40, "tp-acc tp-lab24", "animal"), tx(lx0, py + 68, "tp-lab22", "= cat ∪ dog"));
  svg.append(tx(lx0, py + 150, "tp-lab22", "cat"), tx(lx0, py + 178, "tp-lab22", "= tabby ∪ black ∪ …"));
  svg.append(tx(lx0, py + 290, "tp-lab22", "colour = class,"), tx(lx0, py + 318, "tp-lab22", "shade = kind"));

  // ---------------- (b) this talk
  const bx = 760, B = p => [bx + p[0] * k, py + p[1] * k], MESO = mesoOf(Z);
  svg.append(tx(bx, 28, "tp-h", "(b) This talk: meso-cells"));
  const adj = new Map(); TILE.E.forEach(([, , i, j]) => { const a = MESO[i], b = MESO[j]; if (a !== b) { (adj.get(a) ?? adj.set(a, new Set()).get(a)).add(b); (adj.get(b) ?? adj.set(b, new Set()).get(b)).add(a); } });
  const mc = []; [...new Set(MESO)].sort((a, b) => a - b).forEach(m => { let c = 0; while ([...(adj.get(m) ?? [])].some(n => mc[n] === c)) c++; mc[m] = c; });
  TILE.P.forEach((Q, i) => svg.append(s("polygon", { points: poly(Q, B), class: `tp-m${mc[MESO[i]] % 4}` })));
  TILE.E.forEach(([p, q, i, j]) => { if (MESO[i] === MESO[j]) { const a = B(p), b = B(q); svg.append(ln(a[0], a[1], b[0], b[1], "tp-edge")); } });
  const pts = Z.map(z => z.p), seen = new Set();
  pts.forEach((p, i) => pts.map((q, j) => [d2(p, q), j]).filter(([, j]) => j !== i).sort((a, b) => a[0] - b[0]).slice(0, 3).forEach(([, j]) => {
    const key = i < j ? `${i}-${j}` : `${j}-${i}`; if (seen.has(key)) return; seen.add(key);
    const a = B(p), b = B(pts[j]); svg.append(ln(a[0], a[1], b[0], b[1], "tp-knn"));
  }));
  TILE.E.forEach(([p, q, i, j]) => { if (MESO[i] !== MESO[j]) { const a = B(p), b = B(q); svg.append(ln(a[0], a[1], b[0], b[1], "tp-meso")); } });
  svg.append(s("rect", { x: bx, y: py, width: PS, height: PS, class: "tp-zbox" }));
  Z.forEach(z => { const [x, y] = B(z.p); svg.append(s("circle", { cx: x, cy: y, r: 6.5, fill: cls(z.c), class: "tp-dot" })); });
  // pointers on the right
  const lx = bx + PS + 22;
  const anchor = [lx, py + 46], rp = Z.map(z => B(z.p)).reduce((b, q) => (d2(q, anchor) < d2(b, anchor) ? q : b));
  svg.append(tx(lx, py + 40, "tp-lab22", "probe image h_{i}^{ℓ}"), tx(lx, py + 66, "td-s", `(${CLASS_NOTE})`));
  svg.append(s("path", { d: `M${lx - 4},${py + 46} L${rp[0] + 8},${rp[1]}`, class: "tp-ptr" }));
  svg.append(tx(lx, py + 150, "tp-lab22", "nearest-neighbour"), tx(lx, py + 176, "tp-lab22", "graph (grey lines)"));
  svg.append(tx(lx, py + 260, "tp-lab22", "meso-cell (bold):"), tx(lx, py + 286, "tp-lab22", "a union of cells"));
  svg.append(tx(lx, py + 370, "tp-lab22", "As N grows, the"), tx(lx, py + 396, "tp-lab22", "meso-cells refine"), tx(lx, py + 422, "tp-lab22", "towards the cells."));
  svg.append(tx(0, H - 8, "tp-quiet", "(extremely schematic: part of the problem is that cells are not locally organised this way, and are not labelled)"));
  body.replaceChildren(svg);
}

export const PLAT = { cloud3, plateau4, cells3 };
