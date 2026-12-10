// Talk tab: the spectral-embedding toy (slide t-modes), static, drawn as a flow graph -> eigenvectors -> embedding.
// Data: the primer's rolled strip (assets/primer/toys.json, site/primer/make_toys.py: 360 points, union k-NN graph,
// symmetric doubly stochastic walk, first two non-constant eigenvectors, each scaled to unit root-mean-square).
// A = a point whose two eigenvector values have opposite signs; B, C = two points on facing turns of the roll.

import { s, tx, marker, SIGN } from "./talk_fig_common.js";

const A_IDX = 248, B_IDX = 67, C_IDX = 329;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const css = c => `rgb(${c.map(Math.round).join(",")})`;
function parseCol(x) {
  x = x.trim();
  if (x[0] === "#") { let h = x.slice(1); if (h.length === 3) h = [...h].map(c => c + c).join(""); return [0, 2, 4].map(o => parseInt(h.slice(o, o + 2), 16)); }
  const m = x.match(/[\d.]+/g); return m ? m.slice(0, 3).map(Number) : [128, 128, 128];
}
function ramp() {                        // faint grey at 0, SIGN.neg / SIGN.pos at the extremes
  const cs = getComputedStyle(document.documentElement), v = n => parseCol(cs.getPropertyValue(n));
  const bg = v("--bg"), fg = v("--fg"), dark = bg[0] + bg[1] + bg[2] < 380;
  const faint = mix(v("--surface"), fg, dark ? 0.24 : 0.18), neg = parseCol(SIGN.neg), pos = parseCol(SIGN.pos);
  return x => css(x < 0 ? mix(faint, neg, clamp(-x / 0.75, 0, 1) ** 0.8) : mix(faint, pos, clamp(x / 0.75, 0, 1) ** 0.8));
}

let toys = null;
const num = x => x.toFixed(2).replace("-", "−");

function draw(body, S) {
  const div = ramp(), n = S.n, m = S.modes, sc = m.map(v => Math.max(...v.map(Math.abs)));
  const val = (k, i) => m[k][i] / sc[k];                       // in [-1, 1]
  const col = (k, i) => div(val(k, i));
  const W = 1488, PB = 352, PE = 316, IG = 14, AG = (W - 2 * PB - 2 * PE - IG) / 2;
  const top = 42, H = top + PB + 4;
  const X = [0, PB + AG, PB + AG + PE + IG, PB + 2 * AG + 2 * PE + IG];    // panel left edges
  const SZ = [PB, PE, PE, PB];
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "tsm-svg", role: "img",
    "aria-label": "Flow: a rolled strip of points with its nearest-neighbour graph; the first two Laplacian eigenvectors drawn on the graph as colours; the points placed at their two eigenvector values, which unrolls the strip. Point A has a positive first value and a negative second value, which are its x and y coordinates." });
  marker(svg, "tsm-ar", "var(--accent)");
  const box = k => svg.append(s("rect", { x: X[k], y: top, width: SZ[k], height: SZ[k], rx: 8, class: "tsm-box" }));
  const roll = (k, p) => { const P = SZ[k]; return [X[k] + P / 2 + (P / 2 - 16) * p[0], top + P / 2 - (P / 2 - 16) * p[1]]; };
  const ring = (x, y, r, cls) => svg.append(s("circle", { cx: x, cy: y, r, class: cls }));
  const lab = (x, y, str, cls, anchor) => svg.append(tx(x, y, cls, str, anchor));

  // stage headers and the arrows between stages
  lab(X[0], 26, "Graph", "tsm-h"); lab(X[0] + 80, 26, "toy example", "tsm-s");
  lab(X[1], 26, "Eigenvectors of its Laplacian", "tsm-h");
  const kx = X[2] + PE - 118, ky = 18;
  const grad = s("linearGradient", { id: "tsm-ramp", x1: 0, x2: 1, y1: 0, y2: 0 });
  for (const f of [0, 0.25, 0.5, 0.75, 1]) grad.append(s("stop", { offset: f, "stop-color": div(2 * f - 1) }));
  svg.append(s("defs", {}, grad));
  lab(kx - 8, ky + 8, "−", "tsm-k", "end");
  svg.append(s("rect", { x: kx, y: ky - 7, width: 96, height: 14, rx: 3, fill: "url(#tsm-ramp)" }));
  lab(kx + 104, ky + 8, "+", "tsm-k");
  lab(X[3], 26, "Embedding", "tsm-h"); lab(X[3] + 142, 26, "i ↦ (φ^{(1)}(i), φ^{(2)}(i))", "tsm-v");
  for (const [a, b] of [[X[0] + PB, X[1]], [X[2] + PE, X[3]]]) {
    const y = top + PB / 2;
    svg.append(s("path", { d: `M${a + 10},${y} H${b - 10}`, class: "tsm-flow", "marker-end": "url(#tsm-ar)" }));
  }

  // 1: the point cloud and its nearest-neighbour graph
  box(0);
  let d = "";
  for (let i = 0; i < n; i++) for (const j of S.Pidx[i]) if (j > i) { const [ax, ay] = roll(0, S.a[i]), [bx, by] = roll(0, S.a[j]); d += `M${ax.toFixed(1)},${ay.toFixed(1)}L${bx.toFixed(1)},${by.toFixed(1)}`; }
  svg.append(s("path", { d, class: "tsm-edge" }));
  for (let i = 0; i < n; i++) { const [x, y] = roll(0, S.a[i]); svg.append(s("circle", { cx: x, cy: y, r: 2.8, class: "tsm-pt" })); }
  const pair = (b, c, dx) => {                       // B, C rings joined by a dashed line, letters outside
    svg.append(s("path", { d: `M${b[0]},${b[1]} L${c[0]},${c[1]}`, class: "tsm-bc" }));
    ring(...b, 8, "tsm-ringbc"); ring(...c, 8, "tsm-ringbc");
    lab(b[0] - dx[0], b[1] + 7, "B", "tsm-bcl", "end"); lab(c[0] + dx[1], c[1] + 7, "C", "tsm-bcl");
  };
  pair(roll(0, S.a[B_IDX]), roll(0, S.a[C_IDX]), [13, 13]);
  const [gax, gay] = roll(0, S.a[A_IDX]);
  svg.append(s("circle", { cx: gax, cy: gay, r: 6, class: "tsm-adot" })); ring(gax, gay, 11, "tsm-ring");
  lab(gax + 15, gay - 12, "A", "tsm-a");

  // 2, 3: each eigenvector drawn on the graph, node colour = its value
  for (const k of [0, 1]) {
    const p = k + 1; box(p);
    for (let i = 0; i < n; i++) { const [x, y] = roll(p, S.a[i]); svg.append(s("circle", { cx: x, cy: y, r: 3.3, fill: col(k, i) })); }
    const [x, y] = roll(p, S.a[A_IDX]);
    svg.append(s("circle", { cx: x, cy: y, r: 7, fill: col(k, A_IDX), class: "tsm-vd" })); ring(x, y, 12, "tsm-ring");
    lab(x + 15, y - 13, "A", "tsm-a");
    lab(X[p] + 14, top + 34, `φ^{(${k + 1})}`, "tsm-phi");
    const vy = top + PE + 34, vx = X[p] + 4;
    lab(vx, vy, `φ^{(${k + 1})}(A) =`, "tsm-v");
    svg.append(s("circle", { cx: vx + 128, cy: vy - 8, r: 10, fill: col(k, A_IDX), class: "tsm-vd" }));
    lab(vx + 146, vy, num(m[k][A_IDX]), "tsm-v");
  }

  // 4: the embedding, point i at (phi1(i), phi2(i))
  box(3);
  const L = X[3], pad = 30, R = 1.12;
  const emb = (u, v) => [L + pad + (PB - 2 * pad) * (u + R) / (2 * R), top + PB - pad - (PB - 2 * pad) * (v + R) / (2 * R)];
  const [zx, zy] = emb(0, 0);
  svg.append(s("path", { d: `M${L + 10},${zy}H${L + PB - 10}M${zx},${top + PB - 10}V${top + 10}`, class: "tsm-axis" }));
  lab(L + PB - 14, zy - 12, "φ^{(1)}", "tsm-ax", "end");
  lab(zx + 10, top + 32, "φ^{(2)}", "tsm-ax");
  for (let i = 0; i < n; i++) { const [x, y] = emb(val(0, i), val(1, i)); svg.append(s("circle", { cx: x, cy: y, r: 2.8, class: "tsm-pt" })); }
  pair(emb(val(0, B_IDX), val(1, B_IDX)), emb(val(0, C_IDX), val(1, C_IDX)), [13, 13]);
  const [px, py] = emb(val(0, A_IDX), val(1, A_IDX));
  svg.append(s("path", { d: `M${px},${py}V${zy}M${px},${py}H${zx}`, class: "tsm-drop" }));
  svg.append(s("circle", { cx: px, cy: zy, r: 9, fill: col(0, A_IDX), class: "tsm-vd" }));
  svg.append(s("circle", { cx: zx, cy: py, r: 9, fill: col(1, A_IDX), class: "tsm-vd" }));
  lab(px - 8, zy - 16, num(m[0][A_IDX]), "tsm-tick", "end");
  lab(zx - 15, py + 7, num(m[1][A_IDX]), "tsm-tick", "end");
  svg.append(s("circle", { cx: px, cy: py, r: 6, class: "tsm-adot" })); ring(px, py, 11, "tsm-ring");
  lab(px + 15, py + 22, "A", "tsm-a");
  body.replaceChildren(svg);
}

async function stripModes(body) {
  toys ??= fetch("assets/primer/toys.json").then(r => { if (!r.ok) throw new Error(`toys.json: HTTP ${r.status}`); return r.json(); });
  const S = (await toys).strip;
  draw(body, S);
  addEventListener("themechange", () => requestAnimationFrame(() => draw(body, S)));
}

export const MODES = { "strip-modes": stripModes };
