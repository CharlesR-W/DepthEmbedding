// Talk tab: slide t-tie. The primer's toy network (assets/primer/toys.json, made by site/primer/make_toys.py) as
// small multiples: the toy's layers, each layer's own two lowest Laplacian eigenvectors (t = 0), and the
// supra-Laplacian's (t = t*), plus the paths of two example points through the ten layers.

const NS = "http://www.w3.org/2000/svg";
const s = (tag, attrs = {}, ...kids) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...kids); return e;
};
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
const f1 = v => v.toFixed(1);

async function toyCoupling(body) {
  const N = (await (await fetch("assets/primer/toys.json")).json()).net;
  const L = N.L, n = N.n, G = N.groups;
  const rows = [
    { Y: N.x, plain: true },
    { Y: N.own, head: "t = 0: lowest two eigenvectors (φ^{1}, φ^{2}) of each layer's k-NN graph Laplacian L_{ℓ}, solved separately" },
    { Y: N.joint[1], head: `t = t* ≈ ${N.tstar.toFixed(2)}: lowest two eigenvectors of the supra-Laplacian 𝓛_{t}, read at layer ℓ` },
  ];
  // two example points: the one nearest its group's centre at the last layer, in groups 1 and 4
  const pick = c => { const I = G.map((g, i) => g === c ? i : -1).filter(i => i >= 0), X = N.x[L - 1];
    const m = [0, 1].map(k => I.reduce((a, i) => a + X[i][k], 0) / I.length);
    return I.reduce((b, i) => Math.hypot(X[i][0] - m[0], X[i][1] - m[1]) < Math.hypot(X[b][0] - m[0], X[b][1] - m[1]) ? i : b, I[0]); };
  const ex = [[pick(0), "a"], [pick(3), "b"]];

  const W = 1480, H = 548, P = 112, pitch = 120, gx = 0, TX = 1262, TS = 164;
  const rowY = [70, 230, 390];            // top of each row's panels
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "tt-svg", role: "img", "aria-label": "Toy network: its ten layers, each layer's own eigenvectors, and the supra-Laplacian eigenvectors" });
  svg.append(t(0, 22, "tt-lead", "Toy network (computed), layer ℓ: 240 points h^{ℓ}_{i} ∈ ℝ², 4 planted groups (colour). One blob at layer 1, two pairs by layer 5, four groups by layer 10."));
  for (let l = 0; l < L; l++) svg.append(t(gx + l * pitch + P / 2, 60, "tt-col", `ℓ = ${l + 1}`, "middle"));

  rows.forEach((R, r) => {
    const y0 = rowY[r], amp = Math.max(...R.Y.flat(2).map(Math.abs)) * 1.06, sc = (P / 2) / amp;
    if (R.head) svg.append(t(0, y0 - 12, "tt-head", R.head));
    for (let l = 0; l < L; l++) {
      const x0 = gx + l * pitch, cx = x0 + P / 2, cy = y0 + P / 2, g = s("g");
      g.append(s("rect", { x: x0, y: y0, width: P, height: P, rx: 4, class: "tt-box" }));
      if (!R.plain) g.append(s("path", { d: `M${x0 + 4},${cy}H${x0 + P - 4}M${cx},${y0 + 4}V${y0 + P - 4}`, class: "tt-ax" }));
      for (let i = 0; i < n; i++) g.append(s("circle", { cx: f1(cx + sc * R.Y[l][i][0]), cy: f1(cy - sc * R.Y[l][i][1]), r: 1.7, class: `tt-dot`, style: `fill: var(--c-set-${G[i]})` }));
      for (const [i, lab] of ex) {
        const px = cx + sc * R.Y[l][i][0], py = cy - sc * R.Y[l][i][1];
        g.append(s("circle", { cx: f1(px), cy: f1(py), r: 7, class: "tt-halo" }), s("circle", { cx: f1(px), cy: f1(py), r: 7, class: lab === "a" ? "tt-ring" : "tt-ring tt-ring-b" }));
        if (!R.plain && l === L - 1) g.append(t(px + (px > cx ? -9 : 9), py + (py > cy ? -6 : 18), "tt-ex", lab, px > cx ? "end" : "start"));
      }
      svg.append(g);
    }
    // right column: the paths of a and b through the ten layers, in this row's coordinates
    if (!R.plain) {
      const x0 = TX + (W - TX - TS) / 2, yy = y0 + P / 2 - TS / 2 + (r === 1 ? -6 : 6), cx = x0 + TS / 2, cy = yy + TS / 2, k = (TS / 2) / amp, g = s("g");
      g.append(s("rect", { x: x0, y: yy, width: TS, height: TS, rx: 4, class: "tt-box" }));
      g.append(s("path", { d: `M${x0 + 4},${cy}H${x0 + TS - 4}M${cx},${yy + 4}V${yy + TS - 4}`, class: "tt-ax" }));
      for (const [i, lab] of ex) {
        const pts = R.Y.map(Yl => [cx + k * Yl[i][0], cy - k * Yl[i][1]]);
        g.append(s("polyline", { points: pts.map(p => p.map(f1).join(",")).join(" "), class: "tt-path", style: `stroke: var(--c-set-${G[i]})` }));
        pts.forEach((p, l) => g.append(s("circle", { cx: f1(p[0]), cy: f1(p[1]), r: l === 0 ? 5 : l === L - 1 ? 5.5 : 3, class: l === 0 ? "tt-pstart" : "tt-pdot", style: l === 0 ? `stroke: var(--c-set-${G[i]})` : `fill: var(--c-set-${G[i]})` })));
        const [ex1, ey1] = pts[L - 1];
        g.append(t(ex1 + (ex1 > cx ? -10 : 10), ey1 + (ey1 > cy ? -8 : 20), "tt-num", lab, ex1 > cx ? "end" : "start"));
      }
      svg.append(g);
    }
  });
  // right column titles and the key
  const mx = TX + (W - TX) / 2;
  svg.append(t(mx, 96, "tt-head", "path ℓ ↦ (φ^{1}, φ^{2})", "middle"), t(mx, 122, "tt-sub", "of points a and b,", "middle"), t(mx, 146, "tt-sub", "○ ℓ = 1, ● ℓ = 2 … 10", "middle"));
  svg.append(t(0, H - 4, "tt-sub", "Each panel: horizontal axis φ^{1}, vertical axis φ^{2} (eigenvector coordinates 1 and 2). Solid ring: example point a; dashed ring: example point b."));
  body.replaceChildren(svg);
}

export const TOY = { "toy-coupling": toyCoupling };
