// Talk tab: closing-section figures. Each entry draws into <figure class="tfig" data-tfig="KEY"><div class="tfig-body"></div></figure>; talk.js calls fn(body, figure).
// limits2 (t-limits): the proposed test of a fading distinction. goal2 (t-goal): the coarse-graining trade-off.
// summary-method, summary-results (t-end): the method in one compact picture, and real embeddings compared across networks.

import { drawOverview } from "./talk_fig_method.js";
import { cls, CLASS_NOTE } from "./talk_fig_common.js";

const NS = "http://www.w3.org/2000/svg";
const s = (tag, attrs = {}, ...kids) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...kids); return e;
};
const rng = seed => () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
// text with _{sub} and ^{sup}
function t(x, y, cls, str, anchor) {
  const e = s("text", { x, y, class: cls, ...(anchor ? { "text-anchor": anchor } : {}) });
  const re = /([_^])\{([^}]*)\}/g; let last = 0, m;
  while ((m = re.exec(str))) {
    if (m.index > last) e.append(s("tspan", {}, str.slice(last, m.index)));
    const dy = m[1] === "_" ? 0.3 : -0.45;
    e.append(s("tspan", { dy: `${dy}em`, "font-size": "72%" }, m[2]), s("tspan", { dy: `${-dy}em` }, "​"));
    last = re.lastIndex;
  }
  if (last < str.length) e.append(s("tspan", {}, str.slice(last)));
  return e;
}
const ts = (svg, x, y, cls, strs, anchor, dy = 28) => strs.forEach((str, i) => svg.append(t(x, y + i * dy, cls, str, anchor)));
function net(svg, { xs, y, n = 4, du = 18, r = 6.5, hl = [] }) {
  const g = s("g", { class: "tn-net" }), ys = Array.from({ length: n }, (_, i) => y + (i - (n - 1) / 2) * du), pad = r + 7;
  for (let c = 0; c + 1 < xs.length; c++) for (const a of ys) for (const b of ys) g.append(s("line", { x1: xs[c], y1: a, x2: xs[c + 1], y2: b, class: "tn-wire" }));
  xs.forEach((x, c) => {
    g.append(s("rect", { x: x - pad, y: ys[0] - pad, width: 2 * pad, height: ys[n - 1] - ys[0] + 2 * pad, rx: pad, class: hl.includes(c) ? "tn-layer tn-hl" : "tn-layer" }));
    ys.forEach(yy => g.append(s("circle", { cx: x, cy: yy, r, class: "tn-unit", style: "stroke: var(--fg)" })));
  });
  svg.append(g);
  return { top: ys[0] - pad, bottom: ys[n - 1] + pad };
}
const marker = (svg, id) => svg.append(s("defs", {}, s("marker", { id, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, s("path", { d: "M0,0 L10,5 L0,10 z", fill: "context-stroke" }))));
const arrow = (svg, d, id, cls = "td-arrow") => svg.append(s("path", { d, class: cls, "marker-end": `url(#${id})` }));
const svgOf = (W, H, label) => s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label, class: "tk-svg" });
const XT = "x̃";

// ------------------------------------------------------------------ slide t-limits: the proposed test
function limits2(body) {
  const W = 1480, H = 560;
  const svg = svgOf(W, H, "Left: an input pair x and x-tilde, the same dog on a white and on a black background, goes through a network F. Two readouts: the embedding distance at layer l and the change in the logits at the output. Right: a two by two table of embedding distance against output change, with the meaning of each cell. Below: output change as a function of a perturbation at layer l is the activation-plateau measurement.");
  marker(svg, "tk-a");
  svg.append(s("rect", { x: 0, y: 0, width: 640, height: 470, rx: 12, class: "tc-panel" }), s("rect", { x: 670, y: 0, width: 810, height: 470, rx: 12, class: "tc-panel" }));

  // ---- left: the pair and the two readouts
  svg.append(t(20, 34, "td-h", "Test: change one factor of the input"));
  const inp = [[96, "tk-white", "x"], [196, "tk-black", XT]];
  inp.forEach(([y, cls, lab]) => {
    svg.append(s("rect", { x: 22, y: y - 34, width: 92, height: 68, rx: 6, class: cls }));
    const d = t(68, y + 8, "td-t", "dog", "middle"); d.setAttribute("style", `fill: ${cls === "tk-white" ? "#161616" : "#f6f6f4"}`); svg.append(d);
    svg.append(t(132, y - 6, "td-t td-bold", lab), t(132, y + 20, "td-s", cls === "tk-white" ? "white background" : "black background"));
  });
  arrow(svg, "M296,96 C316,96 322,130 342,140", "tk-a"); arrow(svg, "M296,196 C316,196 322,164 342,154", "tk-a");
  const xs = [374, 424, 474, 524, 574], ny = 147;
  const nb = net(svg, { xs, y: ny, n: 4, du: 26, r: 8, hl: [3] });
  svg.append(t(474, nb.top - 14, "td-t", "network F", "middle"));
  svg.append(s("path", { d: `M356,${nb.bottom + 18} H592`, class: "tn-fwd", "marker-end": "url(#tk-a)" }), t(474, nb.bottom + 44, "td-s", "forward pass", "middle"));
  // readout 1: layer ℓ
  const lx = xs[3];
  arrow(svg, `M${lx},${nb.bottom + 54} V290`, "tk-a", "td-arrow tk-acc"); svg.append(t(lx - 12, nb.bottom + 80, "td-t td-acc", "layer ℓ", "end"));
  // readout 2: output
  svg.append(s("path", { d: `M${xs[4] + 18},${ny} H612 V418`, class: "td-arrow" })); arrow(svg, "M612,418 H590", "tk-a");
  svg.append(s("rect", { x: 20, y: 296, width: 560, height: 72, rx: 10, class: "tk-read" }));
  svg.append(t(36, 324, "td-s", "at layer ℓ: embedding distance"), t(36, 356, "td-t td-acc", "‖Φ(x, ℓ) − Φ(" + XT + ", ℓ)‖"));
  svg.append(t(300, 356, "td-s", "or overlap of the k-NN lists"));
  svg.append(s("rect", { x: 20, y: 382, width: 560, height: 72, rx: 10, class: "tk-read" }));
  svg.append(t(36, 410, "td-s", "at the output: change in the logits"), t(36, 442, "td-t td-bold", "‖F(x) − F(" + XT + ")‖"));

  // ---- right: the 2 x 2 table
  const ox = 670;
  svg.append(t(ox + 20, 34, "td-h", "Reading the two numbers together"));
  const tx = ox + 170, ty = 108, cw = 300, ch = 170;
  svg.append(t(tx + cw, 70, "td-t", "output change ‖F(x) − F(" + XT + ")‖", "middle"));
  ["small", "large"].forEach((lab, j) => svg.append(t(tx + cw / 2 + j * cw, ty - 8, "td-s", lab, "middle")));
  const rl = t(0, 0, "td-t", "embedding distance at ℓ", "middle"); rl.setAttribute("transform", `translate(${ox + 50} ${ty + ch}) rotate(-90)`); svg.append(rl);
  ["small", "large"].forEach((lab, i) => svg.append(t(tx - 14, ty + ch / 2 + i * ch + 7, "td-s", lab, "end")));
  const cells = [
    [0, 0, true, ["distinction", "discarded"]],
    [0, 1, false, ["embedding", "misses it"]],
    [1, 0, false, ["output", "ignores it"]],
    [1, 1, true, ["distinction", "used"]],
  ];
  cells.forEach(([i, j, agree, head]) => {
    const x = tx + j * cw, y = ty + i * ch;
    svg.append(s("rect", { x, y, width: cw, height: ch, class: agree ? "tk-agree" : "tk-disagree" }));
    ts(svg, x + cw / 2, y + ch / 2 - 6, "td-big", head, "middle", 34);
  });

  // ---- link to activation plateaus
  svg.append(s("rect", { x: 0, y: 490, width: W, height: 66, rx: 12, class: "tc-band" }));
  svg.append(t(W / 2, 532, "td-big", "Activation plateaus: output change as a function of a perturbation h ↦ h + r·v at layer ℓ is the plateau measurement.", "middle"));
  body.replaceChildren(svg);
}

// ------------------------------------------------------------------ slide t-goal: the trade-off
function goal2(body) {
  const W = 1480, H = 520;
  const svg = svgOf(W, H, "A decreasing curve: predictive information lost by coarse-graining against the size of the description. The loss is large for very coarse descriptions, falls steeply, and flattens at a knee marked as the coarsest description that still predicts. Below the axis, the same point cloud partitioned into 2, 4 and 12 cells, with arrows to their positions on the axis.");
  marker(svg, "tg-a");
  // plot geometry: x = |B| from 1 to 16
  const px0 = 150, px1 = 1440, py0 = 280, py1 = 30, kmax = 16;
  const X = k => px0 + Math.log2(k) / Math.log2(kmax) * (px1 - px0);
  const f = k => { const u = Math.log2(k); return 0.2 * Math.log1p(Math.exp((2 - u) / 0.2)) + 0.06 * (4 - u) / 4; }, f1 = f(1);
  const Y = v => py0 - v / f1 * (py0 - py1 - 10);
  svg.append(s("path", { d: `M${px0},${py1 - 10} V${py0} H${px1 + 20}`, class: "tc-axis", "marker-end": "url(#tg-a)" }));
  svg.append(s("path", { d: "M" + Array.from({ length: 151 }, (_, i) => { const k = 1 + i * (kmax - 1) / 150; return `${X(k).toFixed(1)},${Y(f(k)).toFixed(1)}`; }).join(" L"), class: "td-curve" }));
  const yl = t(0, 0, "td-s", "information lost", "middle"); yl.setAttribute("transform", `translate(${px0 - 62} ${(py0 + py1) / 2}) rotate(-90)`); svg.append(yl);
  const yl2 = t(0, 0, "td-s", "I(X;Y) − I(B(X);Y)", "middle"); yl2.setAttribute("transform", `translate(${px0 - 34} ${(py0 + py1) / 2}) rotate(-90)`); svg.append(yl2);
  svg.append(t(px0 - 10, py0 + 6, "td-s", "0", "end"));
  [1, 2, 4, 8, 16].forEach(k => svg.append(s("line", { x1: X(k), y1: py0, x2: X(k), y2: py0 + 8, class: "tc-axis" }), t(X(k) + (k === 1 ? 0 : 0), py0 + 30, "td-s", String(k), "middle")));
  svg.append(t((px0 + px1) / 2, H - 12, "td-t", "size of the description: cells |B| of a partition B of the inputs (or eigenvectors K kept), log scale", "middle"));
  // knee
  const kk = 4;
  svg.append(s("circle", { cx: X(kk), cy: Y(f(kk)), r: 9, class: "tg-knee" }));
  svg.append(s("path", { d: `M${X(kk) + 40},${Y(f(kk)) - 90} L${X(kk) + 12},${Y(f(kk)) - 16}`, class: "td-arrow", "marker-end": "url(#tg-a)" }));
  svg.append(t(X(kk) + 46, Y(f(kk)) - 96, "td-t td-acc td-bold", "coarsest description that still predicts"));
  // the two ends
  ts(svg, X(1) + 20, py0 - 64, "td-s", ["too coarse: loses what", "the network computes"], null, 25);
  ts(svg, px1, py0 - 66, "td-s", ["too fine: keeps irrelevant", "degrees of freedom"], "end", 25);

  // ---- the same point cloud at three partition sizes, under their x positions
  const R = rng(7), cent = [[0.24, 0.27], [0.76, 0.25], [0.26, 0.76], [0.74, 0.75]], pts = [];
  cent.forEach((c, ci) => { for (let n = 0; n < 9; n++) pts.push([c[0] + (R() - 0.5) * 0.34, c[1] + (R() - 0.5) * 0.34, ci]); });
  const parts = [
    { k: 2, cuts: [[0.5, 0, 0.5, 1]] },
    { k: 4, cuts: [[0.5, 0, 0.5, 1], [0, 0.5, 1, 0.5]] },
    { k: 12, cuts: [[0.25, 0, 0.25, 1], [0.5, 0, 0.5, 1], [0.75, 0, 0.75, 1], [0, 1 / 3, 1, 1 / 3], [0, 2 / 3, 1, 2 / 3]] },
  ];
  const bw = 168, bh = 124, by = 356;
  parts.forEach(P => {
    const cx = X(P.k), x0 = cx - bw / 2, U = u => x0 + u * bw, V = v => by + v * bh;
    svg.append(s("path", { d: `M${cx},${by - 6} V${py0 + 40}`, class: "td-arrow", "marker-end": "url(#tg-a)" }));
    svg.append(s("rect", { x: x0, y: by, width: bw, height: bh, rx: 10, class: "tc-set" }));
    P.cuts.forEach(([a, b, c, d]) => svg.append(s("line", { x1: U(a), y1: V(b), x2: U(c), y2: V(d), class: "tc-cut" })));
    pts.forEach(([u, v, ci]) => svg.append(s("circle", { cx: U(u), cy: V(v), r: 5, class: "tc-pt", style: `fill: var(--c-set-${[0, 1, 2, 6][ci]})` })));
    svg.append(t(cx - 14, by - 14, "td-t td-bold", `|B| = ${P.k}`, "end"));
  });
  body.replaceChildren(svg);
}

// ------------------------------------------------------------------ slide t-end: the summary
// summary-method: the method overview (talk_fig_method.js drawOverview), redrawn compactly: rows 0, 1 and 3 only,
// pushed apart so that each step has a one-line label above it. summary-results: real embeddings at one late layer.
const SUM_TXT = (x, y, c, str, anchor = "start") => { const e = t(x, y, c, str, anchor); return e; };
function summaryMethod(body) {
  const W = 680, k = 0.618, ox = -410 * k, oy = 54, OY = v => oy + k * v;
  const D = [23, 122.5, 0, 30];                       // extra downward shift (overview units) of rows 0, 1, (2 hidden), 3
  const svg = s("svg", { viewBox: `0 0 ${W} 540`, role: "img", class: "tsum-svg",
    "aria-label": "The method: a network drawn as a residual stream, read at layer 1, layer 2 and layer L. Under each read site: the activations of the images, a point cloud coloured by class; then a nearest-neighbour graph on each cloud; then the layer graphs joined through depth, each image to itself at the next layer. The eigenvectors of the joined graph give every image a trajectory through the layers." });
  const ov = drawOverview();
  ov.querySelectorAll(".tov-lay, .tov-name, .tov-sub, .tov-num, .tov-numt, .tov-spine").forEach(e => e.remove());
  const rows = ov.querySelectorAll("g.tov-row");
  rows[2].remove();
  [0, 1, 3].forEach(r => rows[r].setAttribute("transform", `translate(0 ${D[r]})`));
  ov.querySelectorAll(".tov-tap").forEach(p => p.setAttribute("d", p.getAttribute("d").replace(/V[\d.]+$/, `V${108 + D[0] - 2}`)));
  const g = s("g", { transform: `translate(${ox} ${oy}) scale(${k})` });
  g.append(...ov.childNodes);
  svg.append(g);
  const X = u => ox + k * u;
  svg.append(SUM_TXT(0, 26, "tsum-h", "The method"));
  [1, 4, 7].forEach((site, l) => svg.append(SUM_TXT(X(420 + 125 * (site + 0.5)), OY(8), "tsum-lay", ["layer 1", "layer 2", "layer L"][l], "middle")));
  const rowTop = r => OY(108 + r * 140 + D[r]);
  const lab = (y, cls, str) => svg.append(SUM_TXT(0, y, cls + " tsum-halo", str));
  lab(rowTop(0) - 10, "tsum-step", "Activations at every layer (" + CLASS_NOTE + ")");
  lab(rowTop(1) - 40, "tsum-step", "Nearest-neighbour graph at every layer");
  lab(rowTop(1) - 10, "tsum-idea", "inputs are similar if the network processes them similarly");
  lab(rowTop(3) - 10, "tsum-step", "Layers coupled through depth: supra-Laplacian");
  lab(rowTop(3) + 126 * k + 34, "tsum-step", "Its eigenvectors give each image a trajectory ℓ ↦ Φ(i, ℓ)");
  body.replaceChildren(svg);
  // the first label crosses the dashed read lines: give the labels a background
  svg.querySelectorAll(".tsum-halo").forEach(e => { const b = e.getBBox(); if (b.width) e.before(s("rect", { x: b.x - 4, y: b.y, width: b.width + 8, height: b.height, class: "tsum-bg" })); });
}

async function sumView(id) {
  const [meta, buf] = await Promise.all([
    fetch(`assets/primer/views/${id}.json`).then(r => r.json()),
    fetch(`assets/primer/views/${id}.bin.gz`).then(r => new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer())]);
  return { meta, data: new Int16Array(buf) };
}
const SUM_ROWS = [
  { view: "x1-data", site: "b9", head: ["Seeds and", "training data"], verdict: "similar", nets: [["c10-s0", "CIFAR-10"], ["c10-s1", "other seed"], ["in32-s0", "ImageNet-32"]] },
  { view: "depth-modes", site: "b9", head: ["Architecture", "families"], verdict: "less similar", nets: [["r20s0", "ResNet-20"], ["r56s0", "ResNet-56"], ["v16s0", "VGG-16"]] },
  { view: "vitb-modes", site: "b12", head: ["Training", "objectives"], verdict: "different", nets: [["vitb-sup-deit", "labels"], ["vitb-dino", "no labels: crops"], ["vitb-mae", "masked patches"]] },
];
async function summaryResults(body) {
  const W = 800, S = 146, GX = 40, HX = 196, Y0 = 78, RH = 186;
  const svg = s("svg", { viewBox: `0 0 ${W} ${Y0 + 3 * RH - 8}`, role: "img", class: "tsum-svg",
    "aria-label": "What the method gives: the same 2,000 CIFAR-10 test images embedded by several networks, shown at the last block, coloured by class. Top row, ResNet-20 trained on CIFAR-10 with two seeds and on ImageNet at 32 pixels: the three embeddings look alike. Middle row, ResNet-20, ResNet-56 and VGG-16: the two ResNets look alike, VGG-16 less so. Bottom row, ViT-B trained with labels, with DINO and as a masked autoencoder: the masked autoencoder's embedding differs." });
  const [lab, ...views] = await Promise.all([fetch("d/labels.bin").then(r => r.arrayBuffer()), ...SUM_ROWS.map(r => sumView(r.view))]);
  const cl = new Uint8Array(lab);
  svg.append(SUM_TXT(0, 26, "tsum-h", "What it gives"), SUM_TXT(182, 26, "tsum-note", `the same images at the last block (${CLASS_NOTE})`));
  svg.append(SUM_TXT(0, 58, "tsum-idea", "networks are similar if they process the same inputs similarly"));
  SUM_ROWS.forEach((row, r) => {
    const { meta, data } = views[r], N = meta.n, La = meta.sites.length, a = meta.sites.indexOf(row.site), y = Y0 + r * RH;
    const js = row.nets.map(([id]) => meta.nets.findIndex(n => n.id === id));
    svg.append(SUM_TXT(0, y + 40, "tsum-row", row.head[0]), SUM_TXT(0, y + 68, "tsum-row", row.head[1]), SUM_TXT(0, y + 102, "tsum-verdict", row.verdict));
    js.forEach((j, c) => {
      // each panel framed on its own cloud: the 1st to 99th percentile box, centred, one scale for both axes
      const q = d => { const v = []; for (let i = 0; i < N; i++) v.push(data[((j * La + a) * N + i) * 2 + d]); v.sort((m, n) => m - n); return [v[Math.floor(0.01 * N)], v[Math.floor(0.99 * N)]]; };
      const [qx, qy] = [q(0), q(1)], mx = (qx[0] + qx[1]) / 2, my = (qy[0] + qy[1]) / 2;
      const x0 = HX + c * (S + GX), cx = x0 + S / 2, cy = y + S / 2, sc = (S - 20) / Math.max(qx[1] - qx[0], qy[1] - qy[0], 1);
      const gp = s("g");
      gp.append(s("rect", { x: x0, y, width: S, height: S, rx: 6, class: "tsum-panel" }));
      for (let i = 0; i < N; i++) {
        const o = ((j * La + a) * N + i) * 2, px = (data[o] - mx) * sc, py = (data[o + 1] - my) * sc;
        if (Math.abs(px) > S / 2 - 2 || Math.abs(py) > S / 2 - 2) continue;
        gp.append(s("circle", { cx: (cx + px).toFixed(1), cy: (cy - py).toFixed(1), r: 1.9, fill: cls(cl[i]), "fill-opacity": 0.85 }));
      }
      gp.append(SUM_TXT(cx, y + S + 23, "tsum-net", row.nets[c][1], "middle"));
      svg.append(gp);
    });
  });
  body.replaceChildren(svg);
}

export const CLOSE = { limits2, goal2, "summary-method": summaryMethod, "summary-results": summaryResults };
