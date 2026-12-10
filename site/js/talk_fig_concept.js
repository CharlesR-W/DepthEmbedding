// Talk tab: redesigned concept figures. Each entry draws into <figure class="tfig" data-tfig="KEY"><div class="tfig-body"></div></figure>; talk.js calls fn(body, figure).
// problems2 (t-problems), plateau2 (t-plateaus), supra-matrix (t-graph).

const NS = "http://www.w3.org/2000/svg";
const s = (tag, attrs = {}, ...kids) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...kids); return e;
};
const rng = seed => () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
// text with _{sub} and ^{sup}: subscripts and superscripts become shifted, smaller tspans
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

// a network, drawn as in talk.js: rounded layer columns of units, wires between neighbouring layers
function net(svg, { xs, y, n = 4, du = 18, r = 6.5, ink = "var(--fg)", hl = [] }) {
  const g = s("g", { class: "tn-net" }), ys = Array.from({ length: n }, (_, i) => y + (i - (n - 1) / 2) * du), pad = r + 7;
  for (let c = 0; c + 1 < xs.length; c++) for (const a of ys) for (const b of ys) g.append(s("line", { x1: xs[c], y1: a, x2: xs[c + 1], y2: b, class: "tn-wire" }));
  xs.forEach((x, c) => {
    g.append(s("rect", { x: x - pad, y: ys[0] - pad, width: 2 * pad, height: ys[n - 1] - ys[0] + 2 * pad, rx: pad, class: hl.includes(c) ? "tn-layer tn-hl" : "tn-layer" }));
    ys.forEach(yy => g.append(s("circle", { cx: x, cy: yy, r, class: "tn-unit", style: `stroke: ${ink}` })));
  });
  svg.append(g);
  return { top: ys[0] - pad, bottom: ys[n - 1] + pad, pad };
}
const marker = (svg, id) => svg.append(s("defs", {}, s("marker", { id, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, s("path", { d: "M0,0 L10,5 L0,10 z", fill: "context-stroke" }))));
function fwd(svg, x1, x2, y, id, label = "forward pass") {
  svg.append(s("path", { d: `M${x1},${y} H${x2}`, class: "tn-fwd", "marker-end": `url(#${id})` }));
  if (label) svg.append(t((x1 + x2) / 2, y + 26, "tn-fwdt", label, "middle"));
}
// Voronoi cell of seed i inside the box [x0,x1]×[y0,y1], by clipping the box with one half-plane per other seed
function cell(seeds, i, [x0, y0, x1, y1]) {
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
const near = (seeds, p) => seeds.reduce((b, q, j) => (Math.hypot(q[0] - p[0], q[1] - p[1]) < Math.hypot(seeds[b][0] - p[0], seeds[b][1] - p[1]) ? j : b), 0);
const poly = P => P.map(p => p.map(v => v.toFixed(1)).join(",")).join(" ");
const svgOf = (W, H, label) => s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label, class: "tc-svg" });

// ------------------------------------------------------------------ slide t-problems: the two problems
function problems2(body) {
  const W = 1480, H = 560, R = rng(11);
  const svg = svgOf(W, H, "Two panels. Left, coarse-graining: a set of inputs X partitioned finely and coarsely by maps q to X/~. Right, quotienting: two networks of different width and depth, and the transformations that change a network while leaving its computation alone. A band below: both need a similarity on inputs that belongs to the computation.");
  marker(svg, "tc-pa"); marker(svg, "tc-pb");
  svg.append(s("rect", { x: 0, y: 0, width: 715, height: 462, rx: 12, class: "tc-panel" }), s("rect", { x: 765, y: 0, width: 715, height: 462, rx: 12, class: "tc-panel" }));

  // ---- panel 1: coarse-graining
  svg.append(t(22, 34, "td-h", "1 · Coarse-graining"));
  net(svg, { xs: [44, 94, 144, 194], y: 88, n: 3, du: 20 });
  fwd(svg, 30, 210, 134, "tc-pa");
  ts(svg, 250, 84, "td-t", ["Inputs X, partitioned by q : X → X/∼", "x ∼ x′  ⇔  the network computes"], null, 30);
  svg.append(t(250, 144, "td-t", "the same thing on x and x′"));
  // the same points, a fine and a coarse partition (the coarse one is a union of fine cells)
  const pts = Array.from({ length: 30 }, () => [0.04 + 0.92 * R(), 0.05 + 0.9 * R()]);
  const fine = ([x, y]) => (y < 0.5 ? 0 : 3) + (x < 0.36 ? 0 : x < 0.68 ? 1 : 2), coarse = p => { const f = fine(p); return f % 3 === 0 ? 0 : f < 3 ? 1 : 2; };
  const boxes = [{ x: 40, lab: "fine partition: 6 cells", part: fine, cuts: [[0.36, 0, 0.36, 1], [0.68, 0, 0.68, 1], [0, 0.5, 1, 0.5]], k: 6 },
                 { x: 380, lab: "coarser partition: 3 cells", part: coarse, cuts: [[0.36, 0, 0.36, 1], [0.36, 0.5, 1, 0.5]], k: 3 }];
  const bw = 290, bh = 128, by = 222;
  for (const B of boxes) {
    const X = u => B.x + u * bw, Y = v => by + v * bh;
    svg.append(s("rect", { x: B.x, y: by, width: bw, height: bh, rx: 14, class: "tc-set" }));
    B.cuts.forEach(([a, b, c, d]) => svg.append(s("line", { x1: X(a), y1: Y(b), x2: X(c), y2: Y(d), class: "tc-cut" })));
    pts.forEach(p => svg.append(s("circle", { cx: X(p[0]), cy: Y(p[1]), r: 6.5, class: "tc-pt", style: `fill: var(--c-set-${B.part(p)})` })));
    svg.append(t(B.x, by - 12, "td-s", B.lab));
    // q: down to X/∼, one dot per cell
    svg.append(s("path", { d: `M${B.x + bw / 2},${by + bh + 6} V${by + bh + 30}`, class: "td-arrow", "marker-end": "url(#tc-pa)" }));
    svg.append(t(B.x + bw / 2 + 12, by + bh + 28, "td-t", "q"));
    const qy = by + bh + 52, gap = 34, x0 = B.x + bw / 2 - (B.k - 1) * gap / 2;
    for (let c = 0; c < B.k; c++) svg.append(s("circle", { cx: x0 + c * gap, cy: qy, r: 10, class: "tc-pt", style: `fill: var(--c-set-${c})` }));
    svg.append(t(x0 + (B.k - 1) * gap + 22, qy + 7, "td-t", "X/∼"));
  }
  svg.append(t(357, 444, "td-q", "Which partition is the network's own?", "middle"));

  // ---- panel 2: quotienting
  const ox = 765;
  svg.append(t(ox + 22, 34, "td-h", "2 · Quotienting (universality)"));
  net(svg, { xs: [ox + 50, ox + 110, ox + 170], y: 122, n: 5, du: 17 });
  fwd(svg, ox + 34, ox + 188, 186, "tc-pb");
  svg.append(t(ox + 110, 62, "td-t", "network A", "middle"));
  net(svg, { xs: [ox + 420, ox + 466, ox + 512, ox + 558, ox + 604, ox + 650], y: 122, n: 3, du: 19 });
  fwd(svg, ox + 404, ox + 666, 186, "tc-pb");
  svg.append(t(ox + 535, 62, "td-t", "network B", "middle"));
  ts(svg, ox + 300, 104, "td-s", ["same", "computation?"], "middle", 24);
  svg.append(s("path", { d: `M${ox + 222},${140} H${ox + 380}`, class: "tc-dbl", "marker-end": "url(#tc-pb)", "marker-start": "url(#tc-pb)" }));
  svg.append(t(ox + 22, 252, "td-s", "Changes to a network that leave its computation alone:"));
  const rows = [["change of basis", "h ↦ Qh,  Q ∈ O(d_{ℓ})   (includes permuting neurons)"], ["width", "d_{ℓ}"], ["depth", "L;  reparametrisation of layers"], ["random seed", "initialisation, data order"]];
  rows.forEach(([a, b], i) => { const y = 288 + i * 36; svg.append(t(ox + 40, y, "td-t td-bold", a), t(ox + 230, y, "td-t", b)); });
  svg.append(t(ox + 357, 444, "td-q", "Universality = what is invariant under these", "middle"));

  // ---- joining band
  svg.append(s("path", { d: "M357,462 V488", class: "td-arrow", "marker-end": "url(#tc-pa)" }), s("path", { d: `M${ox + 357},462 V488`, class: "td-arrow", "marker-end": "url(#tc-pa)" }));
  svg.append(s("rect", { x: 0, y: 490, width: W, height: 66, rx: 12, class: "tc-band" }));
  svg.append(t(W / 2, 532, "td-big", "Both need a notion of similarity that belongs to the computation: which inputs are processed similarly.", "middle"));
  body.replaceChildren(svg);
}

// ------------------------------------------------------------------ slide t-plateaus: activation plateaus
function plateau2(body) {
  const W = 1480, H = 560;
  const svg = svgOf(W, H, "Three panels. (a) An activation h at layer l is perturbed to h + r v; the change in output stays near zero up to a radius r0, then rises steeply. (b) Activation space tiled into plateau cells, with inputs as points. (c) Two inputs whose activations fall in the same cell are neighbours in the k-NN graph.");
  marker(svg, "tc-qa");
  [[0, 470], [500, 470], [1000, 480]].forEach(([x, w]) => svg.append(s("rect", { x, y: 0, width: w, height: 534, rx: 12, class: "tc-panel" })));

  // ---- (a) the measurement
  svg.append(t(18, 32, "td-h", "(a) The measurement"));
  const xs = [50, 110, 170, 230, 290, 350];
  net(svg, { xs, y: 122, n: 3, du: 22, hl: [1] });
  svg.append(t(110, 78, "td-t td-acc", "h", "middle"), t(110, 190, "td-s", "layer ℓ", "middle"));
  svg.append(s("path", { d: "M155,86 V78 H365 V86", class: "tc-brace" }), t(260, 68, "td-t", "g_{ℓ}: rest of the network", "middle"));
  svg.append(s("path", { d: "M372,122 H410", class: "td-arrow", "marker-end": "url(#tc-qa)" }), t(418, 129, "td-s", "out"));
  svg.append(t(18, 228, "td-t", "h  ↦  h + r·v,   unit direction ‖v‖ = 1"));
  // plot
  const px0 = 90, px1 = 445, py0 = 474, py1 = 262, r0 = 0.55;
  const f = r => 0.05 * r + 0.15 * Math.log1p(Math.exp((r - r0) / 0.05)), fm = f(1);
  const X = r => px0 + r * (px1 - px0), Y = v => py0 - (v / fm) * (py0 - py1);
  svg.append(s("rect", { x: X(0), y: py1, width: X(r0) - X(0), height: py0 - py1, class: "tc-plat" }));
  svg.append(s("path", { d: `M${px0},${py1 - 6} V${py0} H${px1 + 6}`, class: "tc-axis" }));
  svg.append(s("path", { d: "M" + Array.from({ length: 101 }, (_, k) => `${X(k / 100).toFixed(1)},${Y(f(k / 100)).toFixed(1)}`).join(" L"), class: "td-curve" }));
  svg.append(s("line", { x1: X(r0), y1: py1, x2: X(r0), y2: py0, class: "td-guide" }));
  svg.append(t(X(r0), py0 + 26, "td-t", "r_{0}", "middle"), t(px0, py0 + 26, "td-s", "0", "middle"));
  svg.append(t(X(r0 / 2), py0 - 26, "td-t td-bold", "plateau", "middle"));
  svg.append(t(px1, py0 + 50, "td-s", "perturbation radius r", "end"));
  const yl = t(0, 0, "td-s", "‖g_{ℓ}(h + r v) − g_{ℓ}(h)‖", "middle"); yl.setAttribute("transform", `translate(${px0 - 22} ${(py0 + py1) / 2}) rotate(-90)`); svg.append(yl);

  // ---- (b) the dream
  const bx = 500;
  svg.append(t(bx + 18, 32, "td-h", "(b) The dream"));
  svg.append(t(bx + 235, 72, "td-t", "activation space ℝ^{dℓ} at layer ℓ", "middle"));
  const box = [bx + 30, 90, bx + 440, 370], R = rng(5);
  const seeds = [[0.12, 0.2], [0.42, 0.12], [0.78, 0.18], [0.25, 0.6], [0.58, 0.47], [0.9, 0.62], [0.14, 0.92], [0.48, 0.86], [0.8, 0.92]].map(([u, v]) => [box[0] + u * (box[2] - box[0]), box[1] + v * (box[3] - box[1])]);
  seeds.forEach((_, i) => svg.append(s("polygon", { points: poly(cell(seeds, i, box)), class: "tc-cell", style: `fill: var(--c-set-${i % 8})` })));
  for (let k = 0; k < 26; k++) { const p = [box[0] + 12 + R() * (box[2] - box[0] - 24), box[1] + 12 + R() * (box[3] - box[1] - 24)]; svg.append(s("circle", { cx: p[0], cy: p[1], r: 5.5, class: "tc-act" })); }
  ts(svg, bx + 30, 404, "td-t", ["coloured cells: plateaus", "dots: activations h(x) of inputs x"], null, 30);
  ts(svg, bx + 30, 466, "td-s", ["The plateaus are the network's own", "discrete states: a coarse-graining of the", "computation supplied by the network."], null, 26);

  // ---- (c) the relation to this talk
  const cx = 1000;
  svg.append(t(cx + 18, 32, "td-h", "(c) Relation to this talk"));
  const cb = [cx + 30, 56, cx + 450, 296];
  const cs = [[0.2, 0.28], [0.62, 0.22], [0.36, 0.8], [0.85, 0.75]].map(([u, v]) => [cb[0] + u * (cb[2] - cb[0]), cb[1] + v * (cb[3] - cb[1])]);
  cs.forEach((_, i) => svg.append(s("polygon", { points: poly(cell(cs, i, cb)), class: "tc-cell", style: `fill: var(--c-set-${[3, 4, 6, 2][i]})` })));
  const A = [cx + 108, 112], B = [cx + 170, 152], others = [[cx + 300, 102], [cx + 360, 132], [cx + 200, 250], [cx + 140, 230], [cx + 380, 250]];
  // a few thin k-NN edges among other inputs, then the pair
  [[0, 1], [2, 3], [4, 1], [2, 4]].forEach(([i, j]) => svg.append(s("line", { x1: others[i][0], y1: others[i][1], x2: others[j][0], y2: others[j][1], class: "tc-knn" })));
  svg.append(s("circle", { cx: A[0], cy: A[1], r: 34, class: "td-perturb" }));
  svg.append(s("line", { x1: A[0], y1: A[1], x2: B[0], y2: B[1], class: "td-nbedge" }));
  others.forEach(p => svg.append(s("circle", { cx: p[0], cy: p[1], r: 6, class: "tc-act" })));
  [A, B].forEach(p => svg.append(s("circle", { cx: p[0], cy: p[1], r: 8, class: "tc-act tc-actA" })));
  svg.append(t(A[0] - 10, A[1] - 42, "td-t", "h(x)", "middle"), t(B[0] + 14, B[1] + 30, "td-t", "h(x′)"));
  ts(svg, cx + 30, 332, "td-s", ["dashed circle: plateau around one input x", "thick line: x, x′ neighbours in the k-NN graph", "thin lines: other k-NN edges between inputs"], null, 27);
  ts(svg, cx + 30, 434, "td-s", ["Hoped-for correspondence:"], null);
  svg.append(t(cx + 240, 480, "td-q", "same plateau  ⇔  nearby in the embedding", "middle"));

  svg.append(t(0, 556, "tc-quiet", "Joint work in progress with Brianna Grado-White and Adrià Garriga-Alonso."));
  svg.append(t(W, 556, "tc-quiet", "schematic", "end"));
  body.replaceChildren(svg);
}

// ------------------------------------------------------------------ slide t-graph: the supra-Laplacian as a block matrix
function supraMatrix(body) {
  const W = 690, H = 404;
  const svg = svgOf(W, H, "The supra-Laplacian as a block-tridiagonal matrix: diagonal blocks L_l/c_l plus t or 2t times the identity, first off-diagonal blocks minus t times the identity, zeros elsewhere.");
  svg.append(t(W / 2, 26, "tc-title", "Supra-Laplacian 𝓛_{t} = diag(L_{ℓ}/c_{ℓ}) + t Δ_{path} ⊗ I_{N}", "middle"));
  const x0 = 108, y0 = 76, b = 80, e = 42, sz = [b, b, b, e], off = [0, b, 2 * b, 3 * b];
  const names = ["layer 1", "layer 2", "layer 3", "⋯"];
  names.forEach((nm, k) => { svg.append(t(x0 + off[k] + sz[k] / 2, y0 - 10, "tc-lab", nm, "middle"), t(x0 - 10, y0 + off[k] + sz[k] / 2 + 7, "tc-lab", nm === "⋯" ? "⋮" : nm, "end")); });
  const diag = ["L_{1}/c_{1}|+ t𝐼", "L_{2}/c_{2}|+ 2t𝐼", "L_{3}/c_{3}|+ 2t𝐼"];
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
    const x = x0 + off[j], y = y0 + off[i], w = sz[j], h = sz[i];
    if (i === 3 || j === 3) {
      const sym = i === j ? "⋱" : i === 3 ? "⋮" : "⋯";
      svg.append(s("rect", { x, y, width: w, height: h, class: "tc-blk0" }));
      if (Math.abs(i - j) <= 1 || i === j) svg.append(t(x + w / 2, y + h / 2 + 8, "tc-lab", sym, "middle"));
      continue;
    }
    if (i === j) {
      svg.append(s("rect", { x, y, width: w, height: h, class: "tc-blkD" }));
      const [l1, l2] = diag[i].split("|");
      svg.append(t(x + w / 2, y + h / 2 - 4, "tc-bl", l1, "middle"), t(x + w / 2, y + h / 2 + 22, "tc-bl", l2, "middle"));
    } else if (Math.abs(i - j) === 1) {
      svg.append(s("rect", { x, y, width: w, height: h, class: "tc-blkO" }), s("line", { x1: x + 6, y1: y + 6, x2: x + w - 6, y2: y + h - 6, class: "tc-id" }));
      svg.append(t(x + w / 2 + 10, y + h / 2 - 6, "tc-bl", "−t𝐼", "middle"));
    } else {
      svg.append(s("rect", { x, y, width: w, height: h, class: "tc-blk0" }), t(x + w / 2, y + h / 2 + 8, "tc-lab tc-zero", "0", "middle"));
    }
  }
  const M = 3 * b + e;
  // braces: one block is N × N; the whole matrix NL × NL
  svg.append(s("path", { d: `M${x0},${y0 + M + 8} v8 H${x0 + b} v-8`, class: "tc-brace" }), t(x0 + b / 2, y0 + M + 40, "tc-lab", "N", "middle"));
  svg.append(s("path", { d: `M${x0 + M + 8},${y0} h8 V${y0 + M} h-8`, class: "tc-brace" }), t(x0 + M + 26, y0 + M / 2 + 7, "tc-lab", "NL"));
  // key
  const kx = 470;
  svg.append(s("rect", { x: kx, y: 92, width: 30, height: 30, class: "tc-blkD" }));
  ts(svg, kx + 42, 106, "tc-key", ["L_{ℓ}/c_{ℓ}: within-layer", "graph Laplacian"], null, 26);
  svg.append(s("rect", { x: kx, y: 222, width: 30, height: 30, class: "tc-blkO" }), s("line", { x1: kx + 4, y1: 226, x2: kx + 26, y2: 248, class: "tc-id" }));
  ts(svg, kx + 42, 236, "tc-key", ["−t𝐼: same image,", "adjacent layers"], null, 26);
  body.replaceChildren(svg);
}

export const CONCEPT = { problems2, plateau2, "supra-matrix": supraMatrix };
