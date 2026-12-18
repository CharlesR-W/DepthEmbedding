// Talk tab: slides t-neighbours (global distances differ between two networks, nearest neighbours agree) and
// t-laplace (graph Laplacian = local averaging, next to the calculus Laplacian).
// Data for t-neighbours: the primer's strip toy (assets/primer/toys.json, site/primer/make_toys.py): 360 points on one
// strip, laid out rolled up (a) and bent into an S (b), points in order along the strip (u), 15-NN lists nnA / nnB,
// symmetrised walk neighbours Pidx; distances are reported in strip widths (d * unit / width).
import { s, tx, stream, SIGN } from "./talk_fig_common.js";

let toys = null;
const load = () => (toys ??= fetch("assets/primer/toys.json").then(r => { if (!r.ok) throw new Error(`toys.json: HTTP ${r.status}`); return r.json(); }));
const parse = x => { x = x.trim(); if (x[0] === "#") { let h = x.slice(1); if (h.length === 3) h = [...h].map(c => c + c).join(""); return [0, 2, 4].map(o => parseInt(h.slice(o, o + 2), 16)); } const m = x.match(/[\d.]+/g); return m ? m.slice(0, 3).map(Number) : [128, 128, 128]; };
const cssv = n => parse(getComputedStyle(document.documentElement).getPropertyValue(n));

// a matrix (n x n, values in [0, 1], 1 = bright) as an SVG image, drawn in the foreground colour on the surface colour
function matrix(n, val, x, y, size) {
  const cv = document.createElement("canvas"); cv.width = cv.height = n;
  const g = cv.getContext("2d"), im = g.createImageData(n, n), fg = cssv("--fg"), bg = cssv("--surface");
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const v = val(i, j), o = (i * n + j) * 4;
    for (let c = 0; c < 3; c++) im.data[o + c] = bg[c] + (fg[c] - bg[c]) * v;
    im.data[o + 3] = 255;
  }
  g.putImageData(im, 0, 0);
  return s("image", { href: cv.toDataURL(), x, y, width: size, height: size, preserveAspectRatio: "none", class: "tl-mat" });
}

// ------------------------------------------------------------------ t-neighbours: global differs, local agrees
async function neighbours(body) {
  const S = (await load()).strip, n = S.n, sw = { a: S.unitA / S.width, b: S.unitB / S.width };
  const W = 1488, R = 160, rowY = [62, 62 + R + 46], H = rowY[1] + R + 32;
  const x1 = 250, xm1 = x1 + R + 24, xv = xm1 + R, VW = 190, x2 = xv + VW, w2 = 2 * R, xm2 = x2 + w2 + 24;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "tl-svg", role: "img",
    "aria-label": "Two networks lay out the same points as a roll and as an S. Distances between far points differ; the nearest neighbours of a point agree." });
  body.replaceChildren(svg);
  const dist = (P, i, j) => Math.hypot(P[i][0] - P[j][0], P[i][1] - P[j][1]);

  // column heads: the network glyph, its name
  const head = (x, blocks, name) => {
    stream(svg, { x, y: 40, w: 150, blocks, read: [blocks - 1], bh: 22, id: "tl-ar" });
    svg.append(tx(x + 168, 47, "tl-h", name));
  };
  head(x1, 3, "network 1"); head(x2, 4, "network 2");
  svg.append(tx(0, 22, "tl-note", "toy example:"), tx(0, 46, "tl-note", "the same points"), tx(0, 70, "tl-note", "in two networks"));

  // row labels and verdicts
  const rowLab = (y, a, b, c) => { svg.append(tx(0, y + 52, "tl-row", a), tx(0, y + 84, "tl-rs", b)); if (c) svg.append(tx(0, y + 110, "tl-rs", c)); };
  rowLab(rowY[0], "Global", "distances between", "far points");
  rowLab(rowY[1], "Local", "nearest neighbours", "(the graph W)");
  svg.append(tx(0, rowY[1] + R + 2, "tl-cap", "matrices: points in"), tx(0, rowY[1] + R + 26, "tl-cap", "order along the strip"));
  const cx = xv + VW / 2;
  svg.append(tx(cx, rowY[0] + R / 2 + 4, "tl-sym", "≠", "middle"), tx(cx, rowY[0] + R / 2 + 42, "tl-verd", "differ", "middle"));
  svg.append(tx(cx, rowY[1] + R / 2 - 6, "tl-sym", "=", "middle"), tx(cx, rowY[1] + R / 2 + 32, "tl-verd", "agree", "middle"));
  const shared = tx(cx, rowY[1] + R / 2 + 62, "tl-rs", "", "middle"); svg.append(shared);

  // panels
  const box = (x, y, w, h) => svg.append(s("rect", { x, y, width: w, height: h, rx: 6, class: "tl-box" }));
  const lay = [
    { P: S.a, x: x1, w: R, ay: Math.max(...S.a.map(p => Math.abs(p[1]))), u: sw.a, nn: S.nnA, xm: xm1 },
    { P: S.b, x: x2, w: w2, ay: Math.max(...S.b.map(p => Math.abs(p[1]))), u: sw.b, nn: S.nnB, xm: xm2 },
  ];
  for (const L of lay) {
    const pad = 12, sc = Math.min((L.w - 2 * pad) / 2, (R - 2 * pad) / (2 * L.ay));
    L.map = p => [L.x + L.w / 2 + sc * p[0], rowY[0] + R / 2 - sc * p[1]];
    box(L.x, rowY[0], L.w, R); box(L.x, rowY[1], R, R);
    const g = s("g", { class: "tl-pts" });
    for (const p of L.P) { const [x, y] = L.map(p); g.append(s("circle", { cx: x.toFixed(1), cy: y.toFixed(1), r: 2.3 })); }
    svg.append(g);
    // matrices: rows and columns are the points in order along the strip
    svg.append(matrix(n, (i, j) => Math.pow(1 - Math.min(dist(L.P, i, j) * L.u / 10, 1), 1.6), L.xm, rowY[0], R));
    const adj = new Uint8Array(n * n); L.nn.forEach((js, i) => js.forEach(j => { adj[i * n + j] = adj[j * n + i] = 1; }));
    svg.append(matrix(n, (i, j) => adj[i * n + j], L.xm, rowY[1], R));
    svg.append(s("rect", { x: L.xm, y: rowY[0], width: R, height: R, class: "tl-mbox" }), s("rect", { x: L.xm, y: rowY[1], width: R, height: R, class: "tl-mbox" }));
    // clip for the zoomed neighbourhood
    L.clip = `tl-clip-${L.x}`;
    svg.append(s("clipPath", { id: L.clip }, s("rect", { x: L.x, y: rowY[1], width: R, height: R, rx: 6 })));
  }
  const cap = (x, y, str, c = "tl-cap") => svg.append(tx(x, y, c, str, "middle"));
  lay.forEach(L => { cap(L.xm + R / 2, rowY[0] + R + 26, "all distances"); cap(L.x + R / 2, rowY[1] + R + 26, "around A (zoom)"); cap(L.xm + R / 2, rowY[1] + R + 26, "graph W"); });
  const dcap = lay.map(L => { const e = tx(L.x + L.w / 2, rowY[0] + R + 27, "tl-dist", "", "middle"); svg.append(e); return e; });

  const hi = s("g"); svg.append(hi);
  const HALF = 1.55;                                   // zoom window half-side, in strip widths
  const draw = A => {
    hi.replaceChildren();
    let B = -1, bd = Infinity;
    for (let i = 0; i < n; i++) if (Math.abs(S.u[i] - S.u[A]) > 0.22) { const x = dist(S.a, A, i); if (x < bd) { bd = x; B = i; } }
    lay.forEach((L, k) => {
      const [ax, ay] = L.map(L.P[A]), [bx, by] = L.map(L.P[B]), d = (dist(L.P, A, B) * L.u).toFixed(1);
      // row 1: the far pair, its distance; the zoom window
      const half = HALF / L.u, [zx0, zy0] = L.map([L.P[A][0] - half, L.P[A][1] + half]), [zx1, zy1] = L.map([L.P[A][0] + half, L.P[A][1] - half]);
      hi.append(s("rect", { x: zx0, y: zy0, width: zx1 - zx0, height: zy1 - zy0, class: "tl-zoom" }));
      hi.append(s("path", { d: `M${ax},${ay}L${bx},${by}`, class: "tl-far" }));
      hi.append(s("circle", { cx: ax, cy: ay, r: 6, class: "tl-a" }), s("circle", { cx: bx, cy: by, r: 6, class: "tl-b" }));
      hi.append(tx(ax + 8, ay - 10, "tl-lab", "A"), tx(bx + 9, by - 9, "tl-lab", "B"));
      dcap[k].textContent = `far pair: |AB| = ${d}`;
      // row 2: zoomed neighbourhood of A, its graph edges, A's neighbours in accent
      const zs = R / (2 * half), zx = R / 2 + L.x, zy = rowY[1] + R / 2;
      const zm = p => [zx + zs * (p[0] - L.P[A][0]), zy - zs * (p[1] - L.P[A][1])];
      const inWin = i => Math.abs(L.P[i][0] - L.P[A][0]) < half * 1.2 && Math.abs(L.P[i][1] - L.P[A][1]) < half * 1.2;
      const g = s("g", { "clip-path": `url(#${L.clip})` }); hi.append(g);
      let e = "";
      for (let i = 0; i < n; i++) if (inWin(i)) for (const j of L.nn[i]) if (inWin(j)) { const [p, q] = zm(L.P[i]), [r, t] = zm(L.P[j]); e += `M${p.toFixed(1)},${q.toFixed(1)}L${r.toFixed(1)},${t.toFixed(1)}`; }
      g.append(s("path", { d: e, class: "tl-edge" }));
      let ea = ""; for (const j of L.nn[A]) { const [p, q] = zm(L.P[j]); ea += `M${zx},${zy}L${p.toFixed(1)},${q.toFixed(1)}`; }
      g.append(s("path", { d: ea, class: "tl-aedge" }));
      const nb = new Set(L.nn[A]);
      for (let i = 0; i < n; i++) if (inWin(i)) { const [p, q] = zm(L.P[i]); g.append(s("circle", { cx: p.toFixed(1), cy: q.toFixed(1), r: nb.has(i) ? 5 : 3.6, class: nb.has(i) ? "tl-nb" : "tl-pt" })); }
      g.append(s("circle", { cx: zx, cy: zy, r: 7.5, class: "tl-a" }), tx(zx + 10, zy - 11, "tl-lab", "A"));
    });
    const same = S.nnA[A].filter(j => S.nnB[A].includes(j)).length;
    shared.textContent = `${same} of ${S.k} shared`;
  };
  let cur = S.u.findIndex(u => u > 0.3); draw(cur);
  // hover a point in the top layouts to move A
  svg.addEventListener("pointermove", ev => {
    if (ev.pointerType !== "mouse") return;
    const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY; const m = pt.matrixTransform(svg.getScreenCTM().inverse());
    if (m.y < rowY[0] || m.y > rowY[0] + R) return;
    let best = -1, bd = 14 * 14;
    for (const L of lay) for (let i = 0; i < n; i++) { const [x, y] = L.map(L.P[i]), d = (x - m.x) ** 2 + (y - m.y) ** 2; if (d < bd) { bd = d; best = i; } }
    if (best >= 0 && best !== cur) { cur = best; draw(cur); }
  });
}

// ------------------------------------------------------------------ t-laplace: local averaging, continuous and on a graph
function laplace(body) {
  const W = 1488, H = 330, PW = 700, gx = W - PW;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "tl-svg", role: "img",
    "aria-label": "Left: a curve f, a point x, the average of f over a small interval around x, and the gap between f(x) and that average. Right: a node i of a graph, its neighbours coloured by the value of f, their weighted average, and the gap." });
  body.replaceChildren(svg);
  svg.append(tx(0, 26, "tl-h", "Calculus: f on ℝ^{d}"), tx(gx, 26, "tl-h", "Graph: f on the images"));

  // left: the curve, x, the interval [x - r, x + r], the average, the gap
  const X0 = 40, X1 = PW - 150, Y0 = 84, Y1 = H - 40;
  const f = t => 0.55 + 0.35 * Math.sin(2.4 * t + 0.3) + 0.12 * Math.sin(5.3 * t);   // t in [0, 2.2]
  const tm = 0.46, tr = 0.42, T = 2.2, px = t => X0 + (X1 - X0) * t / T, py = v => Y1 - (Y1 - Y0) * v;
  let avg = 0; const K = 200; for (let k = 0; k <= K; k++) avg += f(tm - tr + 2 * tr * k / K) / (K + 1);
  svg.append(s("path", { d: `M${X0},${Y1}H${X1}`, class: "tl-axis" }), tx(X1 + 8, Y1 + 6, "tl-cap", "x"));
  svg.append(s("rect", { x: px(tm - tr), y: Y0 + 10, width: px(tm + tr) - px(tm - tr), height: Y1 - Y0 - 10, class: "tl-ball" }));
  let d = ""; for (let k = 0; k <= 200; k++) { const t = T * k / 200; d += `${k ? "L" : "M"}${px(t).toFixed(1)},${py(f(t)).toFixed(1)}`; }
  svg.append(s("path", { d, class: "tl-curve" }));
  svg.append(s("path", { d: `M${px(tm - tr)},${py(avg)}H${px(tm + tr)}`, class: "tl-avg" }));
  svg.append(s("path", { d: `M${px(tm)},${py(f(tm))}V${Y1}`, class: "tl-drop" }));
  svg.append(s("circle", { cx: px(tm), cy: py(f(tm)), r: 7, class: "tl-a" }));
  svg.append(tx(px(tm), Y1 + 28, "tl-lab", "x", "middle"), tx(px(tm + tr), Y1 + 28, "tl-cap", "x+r", "middle"), tx(px(tm - tr), Y1 + 28, "tl-cap", "x−r", "middle"));
  svg.append(tx(px(tm - tr) - 8, py(avg) + 7, "tl-cap", "average", "end"));
  svg.append(tx(px(tm), py(f(tm)) - 16, "tl-lab", "f(x)", "middle"));
  const bx = px(tm + tr) + 22;
  svg.append(s("path", { d: `M${bx - 6},${py(f(tm))}H${bx}V${py(avg)}H${bx - 6}`, class: "tl-gap" }), s("path", { d: `M${px(tm) + 8},${py(f(tm))}H${bx - 6}`, class: "tl-guide" }));
  svg.append(tx(bx + 10, (py(f(tm)) + py(avg)) / 2 + 8, "tl-gapt", "gap ∝ −Δf(x)"));
  svg.append(tx(px(1.6), py(f(1.6)) - 18, "tl-cap", "f", "middle"));

  // right: node i, its five neighbours (value of f in blue/red), two outer nodes; then the value scale
  const ci = [gx + 200, 185], Rn = 112;
  const nb = [0.15, -0.35, 0.4, 0.05, -0.1], fi = 0.8, gav = nb.reduce((a, b) => a + b, 0) / nb.length;
  const pos = nb.map((_, k) => { const a = -Math.PI / 2 + (k + 0.3) * 2 * Math.PI / nb.length; return [ci[0] + Rn * Math.cos(a), ci[1] + Rn * Math.sin(a)]; });
  const outer = [[pos[0][0] + 95, pos[0][1] - 18, -0.2], [pos[2][0] + 92, pos[2][1] + 16, 0.3], [pos[4][0] - 80, pos[4][1] - 60, -0.5]];
  const fill = v => { const c = v < 0 ? SIGN.neg : SIGN.pos, a = Math.min(Math.abs(v), 1); return `color-mix(in srgb, ${c} ${Math.round(25 + 75 * a)}%, var(--surface))`; };
  const edges = s("g");
  svg.append(edges);
  pos.forEach(p => edges.append(s("path", { d: `M${ci[0]},${ci[1]}L${p[0]},${p[1]}`, class: "tl-gaedge" })));
  [[0, 0], [1, 2], [2, 4]].forEach(([o, k]) => edges.append(s("path", { d: `M${outer[o][0]},${outer[o][1]}L${pos[k][0]},${pos[k][1]}`, class: "tl-gedge" })));
  edges.append(s("path", { d: `M${pos[0][0]},${pos[0][1]}L${pos[1][0]},${pos[1][1]}M${pos[3][0]},${pos[3][1]}L${pos[4][0]},${pos[4][1]}`, class: "tl-gedge" }));
  const node = (x, y, v, r, cls) => svg.append(s("circle", { cx: x, cy: y, r, style: `fill:${fill(v)}`, class: cls }), tx(x, y + 7, "tl-val", v.toFixed(1).replace("-", "−"), "middle"));
  outer.forEach(([x, y, v]) => node(x, y, v, 22, "tl-node tl-far-node"));
  pos.forEach(([x, y], k) => node(x, y, nb[k], 27, "tl-node"));
  node(ci[0], ci[1], fi, 31, "tl-node tl-inode");
  svg.append(tx(ci[0] + 36, ci[1] - 26, "tl-lab", "i"));
  svg.append(tx(ci[0] + 50, ci[1] + 80, "tl-cap", "W_{ij} = 1/5"));

  // value scale for the graph side
  const sx = gx + 470, vy = v => 290 - (v + 0.5) * 190;
  svg.append(s("path", { d: `M${sx},${vy(-0.55)}V${vy(0.95)}`, class: "tl-axis" }), tx(sx, vy(0.95) - 14, "tl-cap", "value of f", "middle"));
  nb.forEach(v => svg.append(s("circle", { cx: sx, cy: vy(v), r: 7, style: `fill:${fill(v)}`, class: "tl-tickdot" })));
  svg.append(s("circle", { cx: sx, cy: vy(fi), r: 9, style: `fill:${fill(fi)}`, class: "tl-tickdot tl-inode" }), tx(sx - 16, vy(fi) + 7, "tl-lab", "f_{i}", "end"));
  svg.append(s("path", { d: `M${sx - 30},${vy(gav)}H${sx + 30}`, class: "tl-avg" }), tx(sx + 14, vy(gav) + 34, "tl-cap", "average Σ_{j} W_{ij} f_{j}"));
  const gb = sx + 44;
  svg.append(s("path", { d: `M${gb - 6},${vy(fi)}H${gb}V${vy(gav)}H${gb - 6}`, class: "tl-gap" }));
  svg.append(tx(gb + 10, (vy(fi) + vy(gav)) / 2 + 8, "tl-gapt", "gap = (Lf)_{i}"));
}

export const LOCAL = { "local-global": neighbours, "laplace-avg": laplace };
