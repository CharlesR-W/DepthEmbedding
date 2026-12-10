// Talk tab: the two faces of the problem, one slide each. Both use the same two rows: micro (the exact state) above,
// macro (the coarse-grained state) below.
// coarse (t-problems): left, a computer: a noisy voltage trace (micro) read as bits (macro). Right, a network (shared
//   stream glyph): at four layers the activations of 20 images (micro, colour = class), and below them the groups of
//   images, merging through depth as a tree (macro).
// universal (t-universal): the same picture for two chips (different voltages, the same bits) and three networks
//   (different activations; are the groups and merges the same?).
import { s, rng, tx, marker, cls, stream, CLASS_NOTE } from "./talk_fig_common.js";

const gauss = R => Math.sqrt(-2 * Math.log(R() + 1e-9)) * Math.cos(2 * Math.PI * R());
const svgOf = (W, H, label, extra) => s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label, class: `tq-svg ${extra}` });

// ---------------------------------------------------------------- the groups (shared by both slides)
// 20 images, 5 per class; classes drawn with the CIFAR-10 palette (airplane, cat, frog, ship).
const CLASSES = [0, 3, 6, 8];
const N = 20, clsOf = i => CLASSES[Math.floor(i / 5)];
const rangeA = (a, b) => Array.from({ length: b - a + 1 }, (_, k) => a + k);
// groups at four layers: 9 -> 6 -> 5 -> 4; each group is a union of groups of the layer before
const GROUPS = [
  [[0, 1], [2, 3, 4], [5, 6], [7], [8, 9], [10, 11], [12, 13, 14], [15, 16, 17], [18, 19]],
  [rangeA(0, 4), [5, 6, 7], [8, 9], [10, 11], [12, 13, 14], rangeA(15, 19)],
  [rangeA(0, 4), rangeA(5, 9), [10, 11], [12, 13, 14], rangeA(15, 19)],
  [rangeA(0, 4), rangeA(5, 9), rangeA(10, 14), rangeA(15, 19)],
];

// The tree: at column k (x = xs[k]) one pill per group holding its images as class-coloured dots; a branch joins each
// group to the group it merges into at the next column.
function tree(svg, { xs, top, pitch, gap, r, sp }) {
  const g = s("g", { class: "tq-tree" });
  const ys = [];
  let row = 0;
  ys.push(GROUPS[0].map((m, j) => {
    const y = top + row * pitch + Math.floor(m[0] / 5) * gap; row++; return y;
  }));
  for (let k = 1; k < GROUPS.length; k++) ys.push(GROUPS[k].map(m => {
    const kids = GROUPS[k - 1].map((c, j) => [c, j]).filter(([c]) => m.includes(c[0])).map(([, j]) => ys[k - 1][j]);
    return kids.reduce((a, b) => a + b, 0) / kids.length;
  }));
  const half = m => (m.length * sp) / 2 + r * 0.6;
  for (let k = 0; k < GROUPS.length - 1; k++) GROUPS[k].forEach((m, j) => {
    const p = GROUPS[k + 1].findIndex(q => q.includes(m[0]));
    const x0 = xs[k] + half(m), y0 = ys[k][j], x1 = xs[k + 1] - half(GROUPS[k + 1][p]), y1 = ys[k + 1][p], mx = (x0 + x1) / 2;
    g.append(s("path", { d: `M${x0},${y0} C${mx},${y0} ${mx},${y1} ${x1},${y1}`, class: "tq-branch" }));
  });
  GROUPS.forEach((col, k) => col.forEach((m, j) => {
    const w = 2 * half(m), h = 2 * r + r * 1.2, x = xs[k] - w / 2, y = ys[k][j];
    g.append(s("rect", { x, y: y - h / 2, width: w, height: h, rx: h / 2, class: "tq-pill" }));
    m.forEach((i, q) => g.append(s("circle", { cx: x + r * 0.6 + sp * (q + 0.5), cy: y, r, style: `fill: ${cls(clsOf(i))}`, class: "tq-dot" })));
  }));
  svg.append(g);
  return ys;
}

// Point clouds consistent with the groups: at layer k every group of GROUPS[k] is a clump around its own centre.
// `seed` changes the layout (another network: other coordinates, same groups).
function clouds(seed, stretch = 1) {
  const R = rng(seed), off = Array.from({ length: N }, () => [gauss(R), gauss(R)]);
  return GROUPS.map(col => {
    const cs = [];
    for (const m of col) {
      let c, tries = 0;
      do { c = [0.16 + 0.68 * R(), 0.16 + 0.68 * R()]; tries++; } while (tries < 200 && cs.some(d => Math.hypot(d[0] - c[0], d[1] - c[1]) < 0.26));
      cs.push(c);
    }
    const a = R() * Math.PI;
    const pts = new Array(N);
    col.forEach((m, j) => m.forEach(i => {
      const sg = 0.03 + 0.012 * Math.sqrt(m.length), [u, v] = off[i];
      const du = u * sg * stretch, dv = v * sg / stretch;
      pts[i] = [cs[j][0] + du * Math.cos(a) - dv * Math.sin(a), cs[j][1] + du * Math.sin(a) + dv * Math.cos(a)];
    }));
    return pts;
  });
}
function cloud(svg, cx, y, P, pts, r) {
  svg.append(s("rect", { x: cx - P / 2, y, width: P, height: P, rx: 8, class: "tq-panel" }));
  pts.forEach((p, i) => svg.append(s("circle", { cx: cx - P / 2 + p[0] * P, cy: y + p[1] * P, r, style: `fill: ${cls(clsOf(i))}`, class: "tq-dot" })));
}

// ---------------------------------------------------------------- the computer
const BITS = [0, 1, 1, 0, 1, 0];
// a voltage trace for BITS: second-order response to the logic level (ringing if zeta < 1) plus noise
function trace(svg, { x, y, w, h, hi, seed, om, zeta, noise }) {
  const R = rng(seed), P = w / BITS.length, lo = 0.05;
  let v = lo, dv = 0; const pts = [];
  for (let t = 0; t <= w; t += 1.5) {
    const L = BITS[Math.min(BITS.length - 1, Math.floor(t / P))] ? hi : lo;
    for (let q = 0; q < 3; q++) { const acc = om * om * (L - v) - 2 * zeta * om * dv; dv += acc * 0.5; v += dv * 0.5; }
    pts.push(`${(x + t).toFixed(1)},${(y + h - Math.max(-0.02, Math.min(1.02, v + noise * gauss(R))) * h).toFixed(1)}`);
  }
  svg.append(s("polyline", { points: pts.join(" "), class: "tq-wave" }));
}
function scope(svg, { x, y, w, h, hi, vmax, thr, seed, om, zeta, noise }) {
  const P = w / BITS.length;
  svg.append(s("rect", { x, y, width: w, height: h, rx: 6, class: "tq-panel" }));
  for (let k = 1; k < BITS.length; k++) svg.append(s("line", { x1: x + k * P, y1: y, x2: x + k * P, y2: y + h, class: "tq-clock" }));
  svg.append(s("line", { x1: x, y1: y + h - thr * h, x2: x + w, y2: y + h - thr * h, class: "tq-thr" }));
  trace(svg, { x, y, w, h, hi, seed, om, zeta, noise });
  svg.append(tx(x - 10, y + 12, "tq-s", vmax, "end"), tx(x - 10, y + h + 4, "tq-s", "0", "end"));
}
function bits(svg, x, y, w, sz) {
  const P = w / BITS.length;
  BITS.forEach((b, k) => {
    svg.append(s("rect", { x: x + k * P + (P - sz) / 2, y, width: sz, height: sz, rx: 6, class: "tq-bitbox" }));
    svg.append(tx(x + k * P + P / 2, y + sz * 0.72, "tq-bit", String(b), "middle"));
  });
}

// ---------------------------------------------------------------- slide t-problems
function coarse(body) {
  const W = 1600, H = 640;
  const svg = svgOf(W, H, "Two descriptions, micro and macro. Left, a computer: the micro description is a noisy voltage on a wire over six clock ticks; the macro description reads each tick as a bit, 0 1 1 0 1 0, by comparing the voltage with a threshold. Right, a neural network drawn as a residual stream with four blocks: the micro description is the activation vector of each of 20 images at four layers, drawn as point clouds coloured by class; the macro description is the grouping of the images at each layer, nine groups at the first layer merging to four at the last. The groups are not given and have to be found. Wanted: the fewest groups that still predict what the network does next.", "tq-coarse");
  marker(svg, "tq-a", "var(--fg)");
  // row labels in the left gutter, with the coarse-graining arrow between them
  const ROWM = 190, ROWC = 455;
  svg.append(tx(46, ROWM, "tq-row", "micro", "middle"), tx(46, ROWC, "tq-row", "macro", "middle"));
  svg.append(s("path", { d: `M46,${ROWM + 22} V${ROWC - 40}`, class: "tq-cg", "marker-end": "url(#tq-a)" }));
  const lab = s("text", { transform: `translate(30,${(ROWM + ROWC) / 2 - 10}) rotate(-90)`, class: "tq-s", "text-anchor": "middle" }, "coarse-grain");
  svg.append(lab);
  svg.append(s("line", { x1: 100, y1: 330, x2: W, y2: 330, class: "tq-rule" }), s("line", { x1: 620, y1: 0, x2: 620, y2: 590, class: "tq-rule" }));

  // ---- computer
  const cx0 = 190, cw = 400;
  svg.append(tx(110, 28, "tq-h", "A computer"));
  svg.append(tx(110, 72, "tq-t", "voltage on a wire: v(t) ∈ ℝ"));
  scope(svg, { x: cx0, y: 96, w: cw, h: 170, hi: 0.8, vmax: "5 V", thr: 0.5, seed: 3, om: 0.16, zeta: 0.42, noise: 0.025 });
  svg.append(tx(cx0 + cw, 296, "tq-s", "time t →", "end"));
  svg.append(tx(110, 372, "tq-t", "bit = 1 if v > 2.5 V (dashed)"));
  bits(svg, cx0, 398, cw, 52);
  svg.append(tx(110, 512, "tq-t", "Many voltages give the same bits;"));
  svg.append(tx(110, 544, "tq-t", "the program is written in bits."));

  // ---- network
  const nx = 700, nw = 860;
  svg.append(tx(650, 28, "tq-h", "A neural network"));
  const net = stream(svg, { x: nx, y: 100, w: nw, blocks: 4, read: [1, 2, 3, 4], id: "tq-ar" });
  svg.append(tx(nx - 10, 107, "tq-t", "x", "end"));
  const xs = [1, 2, 3, 4].map(net.site), P = 132, CY = 140;
  const C = clouds(11);
  xs.forEach((x, k) => { svg.append(s("line", { x1: x, y1: 108, x2: x, y2: CY, class: "tq-hang" })); cloud(svg, x, CY, P, C[k], 6); });
  xs.forEach((x, k) => svg.append(tx(x, CY + P + 28, "tq-s", `ℓ = ${k + 1}`, "middle")));
  ["activation", "h_{i}^{ℓ} ∈ ℝ^{d}", "of image i", `(${CLASS_NOTE})`].forEach((l, q) => svg.append(tx(650, 182 + q * 30, q === 1 ? "tq-t" : "tq-s", l)));
  tree(svg, { xs, top: 365, pitch: 21, gap: 7, r: 6, sp: 14 });
  ["group of", "image i", "at layer ℓ:", "not given,", "must be found"].forEach((l, q) => svg.append(tx(650, 400 + q * 30, q < 3 ? "tq-t" : "tq-s tq-acc", l)));

  svg.append(tx(W / 2 + 50, 625, "tq-q", "Wanted: the fewest groups that still predict what the network does next.", "middle"));
  body.replaceChildren(svg);
}

// ---------------------------------------------------------------- slide t-universal
const NETS = [
  { name: "ResNet-20, seed 0", blocks: 8, read: [2, 4, 6, 8], seed: 11, stretch: 1 },
  { name: "ResNet-20, seed 1", blocks: 8, read: [2, 4, 6, 8], seed: 29, stretch: 1.6 },
  { name: "ResNet-56", blocks: 12, read: [3, 6, 9, 12], seed: 47, stretch: 2.2 },
];
function universal(body) {
  const W = 1600, H = 640;
  const svg = svgOf(W, H, "Left: the same program on two chips, one with 5 volt logic and one with 1.2 volt logic. Their voltage traces differ; read as bits, both give 0 1 1 0 1 0. Right: three networks, ResNet-20 with seed 0, ResNet-20 with seed 1 and ResNet-56, each drawn as a residual stream with grey blocks. Under four layers of each, the activations of the same 20 images (colour = class) are laid out differently in each network. Below, the grouping of the images, merging through depth, drawn the same for all three with a question mark between them: are the groups and their merges the same?", "tq-univ");
  marker(svg, "tq-a", "var(--fg)");
  const MID = 284;
  svg.append(s("line", { x1: 0, y1: MID, x2: W, y2: MID, class: "tq-rule" }), s("line", { x1: 330, y1: 0, x2: 330, y2: 560, class: "tq-rule" }));

  // ---- two chips
  svg.append(tx(0, 28, "tq-h", "One program, two chips"));
  const cx0 = 70, cw = 236;
  svg.append(tx(0, 62, "tq-t", "chip A (5 V logic)"));
  scope(svg, { x: cx0, y: 74, w: cw, h: 62, hi: 0.8, vmax: "5 V", thr: 0.5, seed: 3, om: 0.26, zeta: 0.4, noise: 0.02 });
  svg.append(tx(0, 168, "tq-t", "chip B (1.2 V logic)"));
  scope(svg, { x: cx0, y: 180, w: cw, h: 62, hi: 0.8, vmax: "1.2 V", thr: 0.42, seed: 8, om: 0.09, zeta: 1.0, noise: 0.05 });
  svg.append(tx(0, 272, "tq-t", "different voltages"));
  svg.append(tx(0, 362, "tq-t", "A"), tx(0, 442, "tq-t", "B"));
  bits(svg, cx0, 336, cw, 36);
  svg.append(tx(cx0 + cw / 2, 408, "tq-eq", "=", "middle"));
  bits(svg, cx0, 416, cw, 36);
  svg.append(tx(0, 500, "tq-t", "the same bits"));

  // ---- three networks
  const X0 = 366, CW = 364, GAP = 52, P = 72;
  NETS.forEach((n, c) => {
    const x = X0 + c * (CW + GAP);
    svg.append(tx(x, 28, "tq-h", n.name));
    const net = stream(svg, { x: x + 4, y: 90, w: CW - 20, blocks: n.blocks, bw: Math.min(28, (CW - 20) / (n.blocks + 1) * 0.6), bh: 22, read: n.read, id: "tq-ar" });
    const xs = n.read.map(net.site), C = clouds(n.seed, n.stretch);
    xs.forEach((sx, k) => { svg.append(s("line", { x1: sx, y1: 97, x2: sx, y2: 120, class: "tq-hang" })); cloud(svg, sx, 120, P, C[k], 4); });
    tree(svg, { xs, top: 316, pitch: 21, gap: 6, r: 4.2, sp: 10 });
    if (c > 0) svg.append(tx(x - GAP / 2 + 2, 422, "tq-ne", "=?", "middle"));
  });
  const nmid = X0 + (3 * CW + 2 * GAP) / 2;
  svg.append(tx(nmid, 238, "tq-t", `the same 20 images, different activations h_{i}^{ℓ} (${CLASS_NOTE})`, "middle"));
  svg.append(tx(nmid, 548, "tq-t tq-acc", "the same groups, merging in the same order?", "middle"));

  svg.append(tx(W / 2, 600, "tq-q", "Quotient out the degrees of freedom irrelevant to the computation.", "middle"));
  svg.append(tx(W / 2, 634, "tq-q", "What is left can be compared across architectures.", "middle"));
  body.replaceChildren(svg);
}

export const PROB = { face1: coarse, face2: universal };
