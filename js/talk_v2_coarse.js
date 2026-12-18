// Talk tab: the coarse-graining slide (t-coarse). Round 7: two stages read left to right.
//   coarse-lump  A small network with layers ℓ (purple) and ℓ+1 (green) lit, directly above the picture of that step
//                drawn as a lumping, twice: points X at layer ℓ, lumped into four blocks, and where they go, Y at layer
//                ℓ+1. Top row: blocks cut across the flow, so the orange block lands in two places. Bottom row: blocks
//                follow the flow, so it lands in one place. Orange points travel along their paths. Cartoon, not data.
//                One Play/Pause button (pf-play).
//   The theorem (stage ii) is HTML + KaTeX in talk.html, with the same three colours: X / layer ℓ, Y / layer ℓ+1,
//   and orange for the block B(X).
//   Round 6's coarse-why (a swirly cloud under the network, P_ℓ) was dropped in round 7.
//   Mock-up only (Choice 2):  coarse-strip  option b's narrow strip (why and lumping side by side, small);
//                             coarse-phi    option c's picture of the identity (points Φ(x), block means, spread).
// All motion uses cycle() (slow, rests at the end).
import { s, el, rng, tx, net, cycle } from "./talk_v2_common.js";

// ---------------------------------------------------------------- the schematic flow (stage ii)
// One blob at layer ℓ; its four quadrants drift apart along the diagonals, so at layer ℓ+1 there are four groups.
const PTS = (() => {
  const r = rng(7), N = 60, out = [];
  for (let i = 0; i < N; i++) {
    const rad = 0.66 * Math.sqrt((i + 0.5) / N) + (r() - .5) * .05;
    let deg = (((i * 2.39996323 + (r() - .5) * .25) * 180 / Math.PI) % 360 + 360) % 360;
    const off = deg % 45; if (off < 5) deg += 5 - off; if (off > 40) deg -= off - 40;   // keep clear of both sets of cuts
    const th = deg * Math.PI / 180, x = rad * Math.cos(th), y = rad * Math.sin(th);
    out.push({ x, y, deg, g: (y > 0 ? 0 : 2) + (x > 0 ? 1 : 0) });
  }
  return out;
})();
const DIR = [[-1, 1], [1, 1], [-1, -1], [1, -1]].map(([a, b]) => [a / Math.SQRT2, b / Math.SQRT2]);
const pos = (p, after) => after ? [.3 * p.x + .68 * DIR[p.g][0], .3 * p.y + .68 * DIR[p.g][1]] : [p.x, p.y];
const GOOD = p => p.g === 0;                       // block = top-left quadrant: one of the four groups
const BAD = p => p.deg > 45 && p.deg < 135;        // block = top wedge: half of two groups
const scr = (b, q) => [b.x + b.w / 2 + q[0] * b.w * .44, b.y + b.h / 2 - q[1] * b.h * .44];

// ---------------------------------------------------------------- the messy cloud (stage i)
// A tangle of crossing streaks (anisotropic blobs); the motion is one smooth map: split along both axes, turn 35°.
const MESS = (() => {
  const r = rng(23), g = () => (r() + r() + r() - 1.5) * 1.15, blobs = [];
  for (let k = 0; k < 9; k++) {
    const a = r() * Math.PI, c = [(r() - .5) * .9, (r() - .5) * .9];
    blobs.push({ c, a, sx: .16 + r() * .14, sy: .025 + r() * .04 });
  }
  const out = [];
  for (let i = 0; i < 210; i++) {
    const b = blobs[i % blobs.length], u = g() * b.sx, v = g() * b.sy;
    out.push([b.c[0] + u * Math.cos(b.a) - v * Math.sin(b.a), b.c[1] + u * Math.sin(b.a) + v * Math.cos(b.a)]);
  }
  return out;
})();
const TURN = 35 * Math.PI / 180;
const flowAt = (p, t) => {                       // position of point p a fraction t of the way through the step
  const q = [p[0] * (1 - .55 * t) + t * .42 * Math.tanh(6 * p[0]), p[1] * (1 - .55 * t) + t * .42 * Math.tanh(6 * p[1])];
  const c = Math.cos(TURN * t), sn = Math.sin(TURN * t);
  return [c * q[0] - sn * q[1], sn * q[0] + c * q[1]];
};

function stepNet(svg, { x, y, w, h = 46, r = 4.5 }) {   // a small MLP, left to right, the step ℓ → ℓ+1 lit
  const N = net(svg, { x, y, w, h, layers: 6, nodes: [3, 5, 5, 5, 4, 2], r });
  N.g.querySelectorAll("circle").forEach(e => { const cx = +e.getAttribute("cx"); if (cx === N.layer(2)) e.classList.add("cg-x"); if (cx === N.layer(3)) e.classList.add("cg-y"); });
  N.g.querySelectorAll("line").forEach(e => { if (+e.getAttribute("x1") === N.layer(2)) e.classList.add("cg-step"); });
  return N;
}

// a boxed panel of the messy cloud with the motion drawn as growing trails; returns the frame function
function messPanel(svg, P, { dotR = 3.2 } = {}) {
  svg.append(s("rect", { x: P.x, y: P.y, width: P.w, height: P.w, rx: 8, class: "cg-box" }));
  const S = q => [P.x + P.w / 2 + q[0] * P.w * .5, P.y + P.w / 2 - q[1] * P.w * .5];
  const gT = s("g", { class: "cg-mtrail" }), gD = s("g", { class: "cg-mdots" });
  const items = MESS.map(p => {
    const pts = Array.from({ length: 13 }, (_, k) => S(flowAt(p, k / 12)));
    const tr = s("path", { d: "M" + pts.map(q => q.map(v => v.toFixed(1)).join(",")).join(" L"), pathLength: 1, "stroke-dasharray": "1 1", "stroke-dashoffset": 1 });
    const c = s("circle", { r: dotR, class: "cg-mdot" });
    gT.append(tr); gD.append(c);
    return { p, tr, c };
  });
  svg.append(gT, gD);
  return f => items.forEach(({ p, tr, c }) => {
    const q = S(flowAt(p, f));
    c.setAttribute("cx", q[0].toFixed(1)); c.setAttribute("cy", q[1].toFixed(1));
    tr.setAttribute("stroke-dashoffset", (1 - f).toFixed(3));
  });
}

// one Play/Pause button for the slide (talk.js places it); autoplays, pauses on the current frame
export function playButton(body, start) {
  const b = el("button", "pf-btn pf-play", "Pause"); b.type = "button"; body.append(b);
  let run = start();
  b.addEventListener("click", () => {
    if (run) { run.forEach(r => r.stop()); run = null; b.textContent = "Play"; }
    else { run = start(); b.textContent = "Pause"; }
  });
}

// ======================================================================= coarse-lump (stage ii)
function lumpRows(svg, { x0 = 0, y0, P, gap, rowGap, labels = true, trailBend = 70 }) {
  const rows = [{ kind: "across", block: BAD, a: ["blocks cut", "across the flow"], b: ["lands in", "two places"] },
                { kind: "follow", block: GOOD, a: ["blocks follow", "the flow"], b: ["lands in", "one place"] }];
  const movers = [];
  rows.forEach((rw, ri) => {
    const y = y0 + ri * (P + rowGap), A = { x: x0, y, w: P, h: P }, B = { x: x0 + P + gap, y, w: P, h: P };
    svg.append(s("rect", { x: A.x, y, width: P, height: P, rx: 8, class: "cg-box" }), s("rect", { x: B.x, y, width: P, height: P, rx: 8, class: "cg-box" }));
    const cx = A.x + P / 2, cy = y + P / 2, R = P / 2 - 5;
    (rw.kind === "follow" ? [0, 90] : [45, 135]).forEach(a => {
      const dx = R * Math.cos(a * Math.PI / 180), dy = R * Math.sin(a * Math.PI / 180);
      svg.append(s("line", { x1: cx - dx, y1: cy - dy, x2: cx + dx, y2: cy + dy, class: "cg-cut" }));
    });
    const qs = PTS.filter(rw.block), ends = q => [scr(A, pos(q, 0)), scr(B, pos(q, 1))];
    const gT = s("g", { class: "cg-trail" });
    qs.forEach(q => { const [a, b] = ends(q); gT.append(s("path", { d: `M${a[0]},${a[1]} C${a[0] + trailBend},${a[1]} ${b[0] - trailBend},${b[1]} ${b[0]},${b[1]}` })); });
    svg.append(gT);
    const r = P > 170 ? 5 : P > 120 ? 4 : 3;
    for (const [bx, after] of [[A, 0], [B, 1]]) {
      const g = s("g", { class: after ? "cg-in-y" : "cg-in-x" });
      PTS.forEach(q => { if (!rw.block(q)) { const [x, y2] = scr(bx, pos(q, after)); g.append(s("circle", { cx: x, cy: y2, r, class: "cg-dot" })); } });
      PTS.forEach(q => { if (rw.block(q)) { const [x, y2] = scr(bx, pos(q, after)); g.append(s("circle", { cx: x, cy: y2, r: r + .5, class: "cg-dot on" })); } });
      svg.append(g);
    }
    if (labels) {
      rw.a.forEach((w, j) => svg.append(tx(A.x + P / 2, y + P + 30 + 27 * j, "cg-row", w, "middle")));
      rw.b.forEach((w, j) => svg.append(tx(B.x + P / 2, y + P + 30 + 27 * j, "cg-out", w, "middle")));
    }
    const gM = s("g", { class: "cg-move" });
    qs.forEach(q => { const [a, b] = ends(q), c = s("circle", { r: r + 1, cx: a[0], cy: a[1], opacity: 0 }); gM.append(c); movers.push({ c, a, b }); });
    svg.append(gM);
  });
  const bez = (a, b, f) => {
    const c1 = [a[0] + trailBend, a[1]], c2 = [b[0] - trailBend, b[1]], u = 1 - f;
    return [0, 1].map(i => u * u * u * a[i] + 3 * u * u * f * c1[i] + 3 * u * f * f * c2[i] + f * f * f * b[i]);
  };
  return f => movers.forEach(m => { const p = bez(m.a, m.b, f); m.c.setAttribute("cx", p[0].toFixed(1)); m.c.setAttribute("cy", p[1].toFixed(1)); m.c.setAttribute("opacity", f > 0.001 ? .95 : 0); });
}

function coarseLump(body) {
  const P = 196, gap = 112, W = 2 * P + gap, H = 722, svg = s("svg", { viewBox: `-4 0 ${W + 8} ${H}`, class: "cg-svg cg-lump", role: "img",
    "aria-label": "A small network with layer l and layer l+1 lit. Below, that step drawn twice as a lumping: points at layer l are lumped into four blocks, and lines carry one block's points to where they go at layer l+1. Blocks that cut across the flow send the block to two places; blocks that follow the flow send it to one place. Cartoon." });
  // the network, its two lit layers directly above the two columns
  const xA = P / 2, xB = P + gap + P / 2;
  const N = net(svg, { x: 24, y: 36, w: W - 48, h: 50, layers: 6, nodes: [3, 5, 5, 5, 4, 2], r: 5.5 });
  N.g.querySelectorAll("circle").forEach(e => { const k = +e.dataset.k; if (k === 2) e.classList.add("cg-x"); if (k === 3) e.classList.add("cg-y"); });
  N.g.querySelectorAll("line").forEach(e => { if (+e.getAttribute("x1") === N.layer(2)) e.classList.add("cg-step"); });
  const hy = 124;
  svg.append(s("path", { d: `M${N.layer(2)},${N.bottom + 10}L${xA},${hy - 30}`, class: "cg-lead cg-xs" }), s("path", { d: `M${N.layer(3)},${N.bottom + 10}L${xB},${hy - 30}`, class: "cg-lead cg-ys" }));
  const head = (x, cls, v, rest) => { const t = tx(x, hy, "cg-head " + cls, "", "middle"); t.append(s("tspan", { class: "cg-var" }, v), s("tspan", {}, rest)); svg.append(t); };
  head(xA, "cg-xt", "X", ": layer ℓ");
  head(xB, "cg-yt", "Y", ": layer ℓ+1");
  const frame = lumpRows(svg, { y0: 140, P, gap, rowGap: 116, trailBend: 80 });
  body.append(svg);
  playButton(body, () => [cycle(svg, frame, { dur: 6, hold: 6, lead: 1.5 })]);
}

// ======================================================================= mock-up only: option b's strip
function coarseStrip(body) {
  const svg = s("svg", { viewBox: "0 0 1240 230", class: "cg-svg cg-strip", role: "img", "aria-label": "Why coarse-grain, and lumping, drawn small in one row. Cartoon." });
  const N = stepNet(svg, { x: 10, y: 40, w: 190, h: 40, r: 3.6 });
  svg.append(tx((N.layer(2) + N.layer(3)) / 2, 10, "cg-p", "P_{ℓ}", "middle"));
  svg.append(s("path", { d: `M${N.layer(2)},${N.bottom + 6} L230,8 M${N.layer(3)},${N.bottom + 6} L230,214`, class: "cg-zoom" }));
  const f1 = messPanel(svg, { x: 230, y: 4, w: 210 }, { dotR: 2.4 });
  svg.append(s("path", { d: "M650,110 H700", class: "cg-arrow" }), s("path", { d: "M700,110 l-10,-6 v12 z", class: "cg-arrowh" }));
  // the two lumpings side by side, small, labels to the right of each
  const g = s("g", { transform: "translate(720,6)" }); svg.append(g);
  const f2 = lumpRows(g, { y0: 0, P: 96, gap: 44, rowGap: 14, labels: false, trailBend: 36 });
  [["cut across the flow", "two places"], ["follow the flow", "one place"]].forEach(([a, b], k) => {
    g.append(tx(252, 44 + k * 110, "cg-row cg-sm", a), tx(252, 74 + k * 110, "cg-out cg-sm", "→ " + b));
  });
  body.append(svg);
  cycle(svg, f => { f1(f); f2(f); }, { dur: 7, hold: 6, lead: 1.2 });
}

// ======================================================================= mock-up only: option c's picture of the identity
// Points Φ(x) (cartoon: where x lands, so the four groups are four tight clusters), the same two lumpings as stage ii,
// each point joined to its block mean. The orange block is drawn in orange, the rest grey.
function coarsePhi(body) {
  const P = 170, svg = s("svg", { viewBox: `-4 0 ${P + 230} 520`, class: "cg-svg cg-phi", role: "img",
    "aria-label": "The points Phi(x) for the two lumpings, each joined to the mean of its block. When blocks cut across the flow the segments are long; when they follow the flow they are short. Cartoon." });
  const jit = rng(5), J = PTS.map(() => [(jit() - .5) * .14, (jit() - .5) * .14]);
  const phi = PTS.map((p, i) => { const q = pos(p, 1); return [q[0] + J[i][0], q[1] + J[i][1]]; });
  const head = tx(P / 2, 22, "cg-head cg-yt", "", "middle"); head.append(s("tspan", { class: "cg-var" }, "Φ(x)")); svg.append(head);
  [{ blk: p => p.deg > 45 && p.deg < 135 ? 0 : p.deg >= 135 && p.deg < 225 ? 1 : p.deg >= 225 && p.deg < 315 ? 2 : 3, on: 0, lab: ["information lost:", "large"] },
   { blk: p => p.g, on: 0, lab: ["information lost:", "small"] }].forEach((rw, ri) => {
    const y = 44 + ri * (140 + 92), A = { x: 0, y: y - 15, w: P, h: P };
    svg.append(s("rect", { x: 0, y: y - 15, width: P, height: P, rx: 8, class: "cg-box" }));
    const b = PTS.map(rw.blk), K = Math.max(...b) + 1;
    const mean = Array.from({ length: K }, (_, k) => { const m = phi.filter((_, i) => b[i] === k); return [m.reduce((a, q) => a + q[0], 0) / m.length, m.reduce((a, q) => a + q[1], 0) / m.length]; });
    const g = s("g", {});
    phi.forEach((q, i) => { const a = scr(A, q), c = scr(A, mean[b[i]]); g.append(s("line", { x1: a[0], y1: a[1], x2: c[0], y2: c[1], class: "cg-seg" + (b[i] === rw.on ? " on" : "") })); });
    phi.forEach((q, i) => { const a = scr(A, q); g.append(s("circle", { cx: a[0], cy: a[1], r: 3.4, class: "cg-dot" + (b[i] === rw.on ? " on" : "") })); });
    mean.forEach((m, k) => { const c = scr(A, m); g.append(s("circle", { cx: c[0], cy: c[1], r: 6.5, class: "cg-mean" + (k === rw.on ? " on" : "") })); });
    svg.append(g);
    svg.append(tx(P + 18, y + 54, "cg-row", rw.lab[0]), tx(P + 18, y + 86, "cg-out", rw.lab[1]));
  });
  body.append(svg);
}

export const V2COARSE = { "coarse-lump": coarseLump, "coarse-strip": coarseStrip, "coarse-phi": coarsePhi };
