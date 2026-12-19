// Talk tab: slide t-goal (the aim; the chi-squared identity).
// Picture: states x at their spectral coordinates Phi(x) (first two drawn), a partition into three blocks drawn as
// three sectors, each block's mean, and a segment from every state to its block mean. The same 21 states with the
// same 3-sector partition rotated by 60 degrees: one follows the clusters, one cuts across them. The number shown
// under each panel is the right-hand side of the identity for these points (pi uniform, two coordinates).
import { s, tx, rng } from "./talk_fig_common.js";

function points() {
  const r = rng(11), g = () => (r() + r() + r() - 1.5) * 0.3, out = [];
  [90, 210, 330].forEach(a => {
    const cx = 0.56 * Math.cos(a * Math.PI / 180), cy = 0.56 * Math.sin(a * Math.PI / 180);
    for (let k = 0; k < 7; k++) out.push([cx + g(), cy + g()]);
  });
  return out;
}

// block of point p for a partition into three 120-degree sectors whose first boundary is at angle a0 (degrees)
const sector = (p, a0) => Math.floor((((Math.atan2(p[1], p[0]) * 180 / Math.PI - a0) % 360 + 360) % 360) / 120);

function panel(svg, pts, a0, { x, y, P, labels }) {
  const X = u => x + (u + 1) / 2 * P, Y = v => y + (1 - v) / 2 * P;
  const id = `aim-clip-${a0}`;
  svg.append(s("defs", {}, s("clipPath", { id }, s("rect", { x, y, width: P, height: P }))));
  const g = s("g", { "clip-path": `url(#${id})` });
  const blk = pts.map(p => sector(p, a0));
  const means = [0, 1, 2].map(b => {
    const m = pts.filter((_, i) => blk[i] === b);
    return [m.reduce((a, p) => a + p[0], 0) / m.length, m.reduce((a, p) => a + p[1], 0) / m.length];
  });
  for (let b = 0; b < 3; b++) {
    const a = (a0 + 120 * b) * Math.PI / 180;
    g.append(s("path", { d: `M${X(0)},${Y(0)} L${X(2 * Math.cos(a))},${Y(2 * Math.sin(a))}`, class: "aim-cut" }));
  }
  pts.forEach((p, i) => g.append(s("path", { d: `M${X(p[0])},${Y(p[1])} L${X(means[blk[i]][0])},${Y(means[blk[i]][1])}`, class: "aim-seg" })));
  pts.forEach(p => g.append(s("circle", { cx: X(p[0]), cy: Y(p[1]), r: 5.5, class: "aim-dot" })));
  means.forEach(m => g.append(s("circle", { cx: X(m[0]), cy: Y(m[1]), r: 7.5, class: "aim-mean" })));
  svg.append(g, s("rect", { x, y, width: P, height: P, class: "aim-frame" }));
  svg.append(tx(x + P / 2, y + P + 26, "aim-ax", "Φ_{1}", "middle"), tx(x - 10, y + P / 2 + 8, "aim-ax", "Φ_{2}", "end"));
  if (labels) {
    // the top block: one state, its block mean, the block's name
    const top = blk[pts.findIndex(p => p[1] > 0.4)];
    const own = pts.map((p, i) => [p, i]).filter(([, i]) => blk[i] === top);
    const [px] = own.reduce((a, b) => (b[0][0] > a[0][0] ? b : a));
    const m = means[top];
    svg.append(s("path", { d: `M${X(px[0]) + 8},${Y(px[1]) - 4} L${X(0.5)},${Y(0.8)}`, class: "aim-lead" }), tx(X(0.52), Y(0.8) + 8, "aim-lab", "Φ(x)"));
    const lx = X(-0.78), ly = Y(0.3) + 14;
    svg.append(s("path", { d: `M${X(m[0]) - 8},${Y(m[1]) + 5} L${X(-0.5)},${Y(0.3)}`, class: "aim-lead" }), tx(lx, ly, "aim-lab", "Φ_{b}"), s("path", { d: `M${lx + 2},${ly - 21} h16`, class: "aim-bar" }));
    svg.append(tx(X(-0.92), Y(0.84), "aim-lab", "block b"));
  }
  // pi uniform: sum_x pi(x) ||Phi(x) - mean of its block||^2
  return pts.reduce((a, p, i) => a + ((p[0] - means[blk[i]][0]) ** 2 + (p[1] - means[blk[i]][1]) ** 2) / pts.length, 0);
}

export const AIM = {
  aim(body) {
    const P = 262, W = 540, H = 2 * P + 104;
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "aim-svg", role: "img", "aria-label": "States at their spectral coordinates, grouped into three blocks two ways; segments join each state to its block mean." });
    const pts = points();
    const rows = [
      { a0: 30, y: 8, t: ["blocks follow", "the clusters"], labels: true },
      { a0: 90, y: P + 70, t: ["blocks cut across", "the clusters"] },
    ];
    rows.forEach(rw => {
      const loss = panel(svg, pts, rw.a0, { x: 44, y: rw.y, P, labels: rw.labels });
      const cx = 44 + P + 24;
      svg.append(tx(cx, rw.y + 44, "aim-cap", rw.t[0]), tx(cx, rw.y + 72, "aim-cap", rw.t[1]));
      svg.append(tx(cx, rw.y + 128, "aim-lossk", "information lost"), tx(cx, rw.y + 162, "aim-loss", `= ${loss.toFixed(3)}`));
    });
    svg.append(tx(44 + P + 24, H - 4, "aim-note", "toy example"));
    body.append(svg);
  },
};
