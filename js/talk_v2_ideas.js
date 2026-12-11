// Talk tab: the two ideas (t-idea, t-two-nets) and the closing comparison (t-compare).
//   idea-paths : one network; two dogs and a cat enter at well-separated places. From the third layer on the two dogs
//                travel together (one orange ring round them at each layer); the cat goes its own way. At the second
//                layer the dachshund passes close by the cat: one dotted orange circle marks that near-approach (alike
//                at one layer, not over the whole path). Play reveals the layers one by one; "similar" appears on the
//                dogs at the end.
//   idea-nets  : (t-two-nets) the same six inputs (three dogs, three cats) through three networks drawn one above
//                another on a shared depth axis (ResNet, MLP, VGG). The inputs enter at the same heights in every
//                network; in each one the dogs bundle together, the cats bundle together and the two bundles part,
//                along paths that differ from network to network. Play draws all three panels together, in step, with
//                one depth cursor and each glyph's active layer lit.
//   cmp-overlay: (t-compare) toy networks 1 and 2 (assets/primer/toys.json), one row each: network -> its PCA
//                picture -> its own SLaTE embedding. One player glides all four panels through depth together.
// Colours: class colours (dog = cls(1), cat = cls(8), bird = cls(2), ship = cls(0)); orange only for what the slide
// points at. Each animated figure has one <button class="pf-play"> (talk.js moves it to the slide's play slot).
import { s, el, tx, cls, marker, net, resnet } from "./talk_v2_common.js";

const DOG = 1, CAT = 8;
let uid = 0;

// ------------------------------------------------------------------ small drawn pictures (40 x 40 local units)
const PIC = {
  // a large spotted dog standing, facing right, on grass
  dal: () => {
    const g = s("g"), o = { stroke: "#2b2b2b", "stroke-width": 0.7 }, W = "#f6f6f2", K = "#232323";
    g.append(s("rect", { x: 0, y: 0, width: 40, height: 40, fill: "#cfe0ea" }), s("rect", { x: 0, y: 30, width: 40, height: 10, fill: "#93bd6c" }));
    g.append(s("path", { d: "M9.5 19 Q4 15 5.2 8.5", stroke: "#2b2b2b", "stroke-width": 3.2, fill: "none", "stroke-linecap": "round" }),
      s("path", { d: "M9.5 19 Q4 15 5.2 8.5", stroke: W, "stroke-width": 1.8, fill: "none", "stroke-linecap": "round" }));
    for (const lx of [11.2, 14.8, 22.2, 25.6]) g.append(s("rect", { x: lx, y: 22, width: 2.7, height: 10.5, rx: 1.2, fill: W, ...o }));
    g.append(s("path", { d: "M25 18 L28.5 9.5 L32.5 11.5 L29 22 Z", fill: W, ...o }));
    g.append(s("ellipse", { cx: 19, cy: 20.5, rx: 10.5, ry: 5.4, fill: W, ...o }));
    g.append(s("ellipse", { cx: 31, cy: 10.5, rx: 4.4, ry: 3.8, fill: W, ...o }), s("ellipse", { cx: 35.3, cy: 12.2, rx: 3.1, ry: 2.1, fill: W, ...o }));
    g.append(s("ellipse", { cx: 29, cy: 12, rx: 1.7, ry: 3.4, fill: K, transform: "rotate(14 29 12)" }));
    g.append(s("circle", { cx: 37.9, cy: 11.7, r: 1, fill: K }), s("circle", { cx: 32, cy: 9.6, r: 0.75, fill: K }));
    for (const [x, y, r] of [[13.5, 18.5, 1.4], [17.5, 22.6, 1.2], [21.5, 17.6, 1.3], [25, 21.2, 1.1], [11.5, 22, 0.9], [19.8, 20, 0.8], [16, 28.5, 0.8], [23.4, 26.8, 0.9], [27.6, 15.5, 0.8]])
      g.append(s("circle", { cx: x, cy: y, r, fill: K }));
    return g;
  },
  // a small brown long-bodied dog with short legs, facing left, indoors, red collar
  dach: () => {
    const g = s("g"), B = "#9a5426", D = "#5c2b0f", K = "#1c1410";
    g.append(s("rect", { x: 0, y: 0, width: 40, height: 40, fill: "#ecdcc0" }), s("rect", { x: 0, y: 31, width: 40, height: 9, fill: "#b48a5e" }));
    g.append(s("path", { d: "M31.5 23 Q35.5 20.5 36.5 15.5", stroke: B, "stroke-width": 1.9, fill: "none", "stroke-linecap": "round" }));
    for (const lx of [11, 14.4, 25.6, 29]) g.append(s("rect", { x: lx, y: 25.5, width: 2.8, height: 6, rx: 1.1, fill: D }));
    g.append(s("rect", { x: 9, y: 20, width: 24.5, height: 8.2, rx: 4.1, fill: B }));
    g.append(s("ellipse", { cx: 9.3, cy: 18.2, rx: 4.2, ry: 3.7, fill: B }), s("ellipse", { cx: 4.4, cy: 20, rx: 3.8, ry: 1.9, fill: B }));
    g.append(s("line", { x1: 12.4, y1: 15.6, x2: 13.4, y2: 21.6, stroke: "#c8352f", "stroke-width": 1.6 }));
    g.append(s("ellipse", { cx: 10.8, cy: 20.4, rx: 1.9, ry: 3.8, fill: D, transform: "rotate(-8 10.8 20.4)" }));
    g.append(s("circle", { cx: 1.1, cy: 19.6, r: 0.95, fill: K }), s("circle", { cx: 8, cy: 17, r: 0.75, fill: K }));
    return g;
  },
  // a grey cat sitting, facing the viewer
  cat: () => {
    const g = s("g"), C = "#50535c", L = "#c9ccd3";
    g.append(s("rect", { x: 0, y: 0, width: 40, height: 40, fill: "#d5dde2" }), s("rect", { x: 0, y: 33, width: 40, height: 7, fill: "#a7b2b9" }));
    g.append(s("path", { d: "M26 34 Q35.5 34 33.5 24.5", stroke: C, "stroke-width": 2.6, fill: "none", "stroke-linecap": "round" }));
    g.append(s("ellipse", { cx: 20, cy: 26.5, rx: 8.4, ry: 7.6, fill: C }));
    g.append(s("ellipse", { cx: 20, cy: 28, rx: 3.6, ry: 5, fill: "#6a6e78" }));
    g.append(s("ellipse", { cx: 16.6, cy: 33.6, rx: 2.4, ry: 1.3, fill: L }), s("ellipse", { cx: 23.4, cy: 33.6, rx: 2.4, ry: 1.3, fill: L }));
    g.append(s("circle", { cx: 20, cy: 14.5, r: 6.3, fill: C }));
    g.append(s("polygon", { points: "14.3,12.4 15.2,4.8 19.3,9.4", fill: C }), s("polygon", { points: "25.7,12.4 24.8,4.8 20.7,9.4", fill: C }));
    g.append(s("polygon", { points: "15.6,10.6 16,6.8 18,9.2", fill: "#c78e96" }), s("polygon", { points: "24.4,10.6 24,6.8 22,9.2", fill: "#c78e96" }));
    g.append(s("ellipse", { cx: 17.6, cy: 14.2, rx: 1, ry: 1.4, fill: "#e2cf55" }), s("ellipse", { cx: 22.4, cy: 14.2, rx: 1, ry: 1.4, fill: "#e2cf55" }));
    g.append(s("polygon", { points: "19.1,16.8 20.9,16.8 20,17.9", fill: "#d99aa3" }));
    for (const [a, b] of [[[13, 17], [18.6, 17.6]], [[13.2, 19.2], [18.6, 18.2]], [[27, 17], [21.4, 17.6]], [[26.8, 19.2], [21.4, 18.2]]])
      g.append(s("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: L, "stroke-width": 0.4 }));
    return g;
  },
  // a bird on a branch, a ship at sea (the inputs on t-two-nets)
  bird: () => {
    const g = s("g");
    g.append(s("rect", { x: 0, y: 0, width: 40, height: 40, fill: "#bcd6e6" }));
    g.append(s("path", { d: "M2 31 L38 27", stroke: "#6b4a2b", "stroke-width": 2.4, "stroke-linecap": "round" }));
    g.append(s("ellipse", { cx: 19, cy: 22, rx: 8, ry: 5.5, fill: "#c0573a" }), s("circle", { cx: 27, cy: 16.5, r: 4, fill: "#c0573a" }));
    g.append(s("polygon", { points: "30.5,16 35,17 30.5,18.2", fill: "#e2b040" }), s("circle", { cx: 28.2, cy: 15.5, r: 0.8, fill: "#111" }));
    g.append(s("path", { d: "M11 21 L4 19 L8 24 Z", fill: "#8f3c27" }));
    return g;
  },
  ship: () => {
    const g = s("g");
    g.append(s("rect", { x: 0, y: 0, width: 40, height: 40, fill: "#c9dbe9" }), s("rect", { x: 0, y: 26, width: 40, height: 14, fill: "#3f6f95" }));
    g.append(s("path", { d: "M5 24 L35 24 L31 30 L9 30 Z", fill: "#e9e7e1" }), s("rect", { x: 14, y: 17, width: 12, height: 7, fill: "#e9e7e1" }), s("rect", { x: 18, y: 11, width: 3, height: 6, fill: "#c8352f" }));
    return g;
  },
};
// a picture tile of side `size` with its top-left corner at (x, y); `on` gives it an orange frame
function pic(svg, id, x, y, size, on = false) {
  const k = `v2i-clip-${uid++}`, sc = size / 40;
  svg.append(s("defs", {}, s("clipPath", { id: k }, s("rect", { x: 0, y: 0, width: 40, height: 40, rx: 4 }))));
  const g = s("g", { transform: `translate(${x},${y}) scale(${sc})`, class: "v2i-pic", "data-in": id });
  const inner = s("g", { "clip-path": `url(#${k})` }); inner.append(PIC[id]()); g.append(inner);
  g.append(s("rect", { x: 0, y: 0, width: 40, height: 40, rx: 4, class: "v2i-tile" + (on ? " on" : ""), "stroke-width": (on ? 2.6 : 1) / sc }));
  svg.append(g);
  return g;
}

// ------------------------------------------------------------------ shared bits
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const ease = u => u <= 0 ? 0 : u >= 1 ? 1 : u * u * (3 - 2 * u);
// smooth path through points (Catmull-Rom as cubic Béziers)
function smooth(P) {
  let d = `M${P[0][0].toFixed(1)},${P[0][1].toFixed(1)}`;
  for (let i = 0; i < P.length - 1; i++) {
    const p0 = P[Math.max(0, i - 1)], p1 = P[i], p2 = P[i + 1], p3 = P[Math.min(P.length - 1, i + 2)];
    const c1 = [p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6], c2 = [p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6];
    d += ` C${c1[0].toFixed(1)},${c1[1].toFixed(1)} ${c2[0].toFixed(1)},${c2[1].toFixed(1)} ${p2[0].toFixed(1)},${p2[1].toFixed(1)}`;
  }
  return d;
}
// light one column of a net() glyph (k < 0: none)
function lighter(N) {
  const ns = [...N.g.querySelectorAll(".v2-net-n")];
  return k => ns.forEach(n => n.classList.toggle("on", k >= 0 && Math.abs(+n.getAttribute("cx") - N.layer(k)) < 0.5));
}
// ------------------------------------------------------------------ one Play/Pause button for a looping animation
// Like cycle() (lead, one slow pass, a long hold on the final picture, repeat; runs only while on screen; starts by
// itself) but pausable: the slide's single <button class="pf-play"> (talk.js moves it to the slide's play slot).
function player(body, frame, { dur = 8, hold = 7, lead = 1 } = {}) {
  const btn = el("button", "pf-btn pf-play", "Pause"); btn.type = "button"; body.append(btn);
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { frame(1); btn.textContent = "Play"; btn.disabled = true; return; }
  const total = lead + dur + hold;
  let clock = 0, last = null, vis = false, run = true;
  const tick = now => {
    if (vis && run) { if (last != null) clock = (clock + Math.min(0.1, (now - last) / 1000)) % total; last = now;
      frame(ease(clamp((clock - lead) / dur, 0, 1))); } else last = null;
    requestAnimationFrame(tick);
  };
  btn.addEventListener("click", () => {
    if (run) { run = false; btn.textContent = "Play"; return; }
    if (clock >= lead + dur) clock = 0;                // paused on the final picture: Play starts the pass again
    run = true; btn.textContent = "Pause";
  });
  new IntersectionObserver(es => es.forEach(e => vis = e.isIntersecting)).observe(body);
  frame(0); requestAnimationFrame(tick);
}

// ------------------------------------------------------------------ idea 1: processed together
// Positions u in [-1, 1] (up is negative) at each of 8 layers. The three inputs enter far apart (the cat between
// the dogs); from layer 3 on the two dogs sit together (one orange ring per layer); the cat goes its own way.
const P1 = {
  dal:  [-0.78, -0.58, -0.40, -0.34, -0.30, -0.33, -0.38, -0.42],
  dach: [0.50, 0.08, -0.25, -0.20, -0.17, -0.20, -0.25, -0.29],
  cat:  [-0.12, 0.20, 0.46, 0.52, 0.58, 0.62, 0.66, 0.70],
};
const NEAR = 1;                                  // the layer at which the dachshund passes close by the cat
const TOGETHER = 2;                              // first layer (0-based) at which the dogs share a ring
function ideaPaths(body) {
  const W = 960, H = 332, L = 8, X0 = 250, X1 = 760;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "v2i v2i-paths", role: "img", "aria-label": "Two dogs and a cat enter one network at separate places; from the third layer on the two dogs travel together (ringed at every layer) and the cat goes its own way" });
  const N = net(svg, { x: X0, y: 36, w: X1 - X0, h: 38, layers: L, nodes: [3, 5, 6, 6, 5, 5, 4, 2], r: 3, labels: { input: "in", output: "out" } });
  const light = lighter(N), lx = N.layer;
  const PT = 92, PB = 336, py = u => (PT + PB) / 2 + u * (PB - PT) / 2;
  const guides = s("g", { class: "v2i-guides" });
  for (let k = 0; k < L; k++) guides.append(s("line", { x1: lx(k), y1: 54, x2: lx(k), y2: py(0.84) }));
  svg.append(guides);
  // everything revealed layer by layer sits under one clip
  const cid = `v2i-reveal-${uid++}`, clipR = s("rect", { x: 0, y: 0, width: W, height: H });
  svg.append(s("defs", {}, s("clipPath", { id: cid }, clipR)));
  const live = s("g", { "clip-path": `url(#${cid})` }); svg.append(live);
  const PP = Object.fromEntries(Object.entries(P1).map(([id, u]) => [id, u.map((v, k) => [lx(k), py(v)])]));
  // the dogs' shared ring at each layer from TOGETHER on
  for (let k = TOGETHER; k < L; k++) {
    const y0 = Math.min(PP.dal[k][1], PP.dach[k][1]) - 13, y1 = Math.max(PP.dal[k][1], PP.dach[k][1]) + 13;
    live.append(s("rect", { x: lx(k) - 13, y: y0, width: 26, height: y1 - y0, rx: 13, class: "v2i-lump on" }));
  }
  for (const [id, c] of [["cat", CAT], ["dal", DOG], ["dach", DOG]]) {
    live.append(s("path", { d: smooth(PP[id]), class: "v2i-path", stroke: cls(c) }));
    PP[id].forEach(([x, y]) => live.append(s("circle", { cx: x, cy: y, r: 4.6, fill: cls(c), class: "v2i-dot" })));
  }
  // pictures at the left, each at the height where its input enters
  const TS = 58, TX = 116;
  for (const [id, c] of [["dal", DOG], ["cat", CAT], ["dach", DOG]]) {
    const [x0, y0] = PP[id][0], ty = y0 - TS / 2;
    svg.append(s("path", { d: `M${TX + TS + 4},${y0} H${x0 - 8}`, class: "v2i-lead", stroke: cls(c) }));
    pic(svg, id, TX, ty, TS);
  }
  // one word at the right, on the dogs' last ring
  const yd = (PP.dal[L - 1][1] + PP.dach[L - 1][1]) / 2, right = tx(X1 + 26, yd + 7, "v2i-lab v2i-big2 v2i-acc v2i-fade", "similar");
  svg.append(right);
  // one dotted orange circle where the dachshund's path passes close by the cat's: alike at this one layer only
  const near = s("circle", { cx: lx(NEAR), cy: (PP.dach[NEAR][1] + PP.cat[NEAR][1]) / 2, r: 23, class: "v2i-near" });
  svg.append(near);
  body.replaceChildren(svg);
  // one slow pass revealing the layers left to right, then a long rest on the whole picture
  player(body, u => {
    const v = u * (L - 1);
    near.style.opacity = v >= NEAR - 0.05 ? 1 : 0;
    clipR.setAttribute("width", lx(0) - 30 + (lx(L - 1) - lx(0) + 50) * u);
    light(u > 0 && u < 1 ? Math.round(v) : -1);
    right.style.opacity = u >= 0.995 ? 1 : 0;
  }, { dur: 8, hold: 7, lead: 1 });
}

// ------------------------------------------------------------------ idea 2: the same inputs through three networks
// Six inputs (three dogs, three cats) enter every network at the same heights (the same images), interleaved. Each
// network: the y of the dogs' bundle and of the cats' bundle at 7 equally spaced depths (in units of the panel's
// half-height), and how far each input has moved from its entry height into its bundle (w). The bundles form and part
// at different depths and along different paths in each network; in all three the same inputs travel together.
const ENTRY = [-0.8, -0.48, -0.16, 0.16, 0.48, 0.8], GROUP = [0, 1, 0, 1, 1, 0];   // 0 = dog, 1 = cat
const RANK = [-1, -1, 0, 0, 1, 1];                                                  // place within its bundle
const NETS2 = [
  { name: "ResNet", dog: [0, -0.08, -0.3, -0.52, -0.62, -0.64, -0.62], cat: [0, 0.08, 0.3, 0.52, 0.62, 0.64, 0.62], w: [0, 0.45, 0.85, 1, 1, 1, 1] },
  { name: "MLP", dog: [0, 0.25, 0.55, 0.4, 0.5, 0.66, 0.6], cat: [0, -0.3, -0.55, -0.7, -0.45, -0.5, -0.62], w: [0, 0.7, 1, 1, 1, 1, 1] },
  { name: "VGG", dog: [0, 0.12, 0.14, 0.1, 0.3, 0.5, 0.62], cat: [0, -0.2, -0.42, -0.64, -0.62, -0.46, -0.6], w: [0, 0.3, 0.65, 0.9, 1, 1, 1] },
];
// smooth curve through points equally spaced in x, with every Bézier control point a third of the way along x, so x
// runs linearly through each segment and y can be read off at any x
function curve(P) {
  const ctl = (i, j) => { const a = P[Math.max(0, i - 1)], b = P[Math.min(P.length - 1, i + 1)]; return (b[1] - a[1]) / 6 * j; };
  const seg = i => { const [x0, y0] = P[i], [x1, y1] = P[i + 1], d = (x1 - x0) / 3; return [x0, y0, x0 + d, y0 + ctl(i, 1), x1 - d, y1 - ctl(i + 1, 1), x1, y1]; };
  let d = `M${P[0][0].toFixed(1)},${P[0][1].toFixed(1)}`;
  for (let i = 0; i < P.length - 1; i++) { const q = seg(i).map(v => v.toFixed(1)); d += ` C${q[2]},${q[3]} ${q[4]},${q[5]} ${q[6]},${q[7]}`; }
  const at = x => {
    const i = clamp(Math.floor((x - P[0][0]) / (P[1][0] - P[0][0])), 0, P.length - 2), q = seg(i), t = clamp((x - q[0]) / (q[6] - q[0]), 0, 1), m = 1 - t;
    return m * m * m * q[1] + 3 * m * m * t * q[3] + 3 * m * t * t * q[5] + t * t * t * q[7];
  };
  return { d, at };
}
function ideaNets(body) {
  const W = 960, RH = 150, TOP = 8, H = TOP + 3 * RH, X0 = 236, X1 = 770, A = 38, K = 7;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "v2i v2i-nets", role: "img", "aria-label": "The same three dogs and three cats go into three networks, a ResNet, an MLP and a VGG, drawn one above another on a shared depth axis. In every network the dogs travel together, the cats travel together and the two groups part, though the paths differ from network to network." });
  const xk = j => X0 + (X1 - X0) * j / (K - 1);
  // one clip for the three panels: the paths are drawn left to right together
  const cid = `v2i-nc-${uid++}`, clipR = s("rect", { x: 0, y: 0, width: 0, height: H });
  svg.append(s("defs", {}, s("clipPath", { id: cid }, clipR)));
  const rows = NETS2.map((R, ri) => {
    const top = TOP + ri * RH, gy = top + 22, yc = top + 92;
    let G, light;
    if (R.name === "MLP") {
      const N = net(svg, { x: X0, y: gy, w: X1 - X0, h: 26, layers: 6, nodes: [3, 5, 6, 6, 4, 2], r: 2.8 });
      const ns = [...N.g.querySelectorAll(".v2-net-n")], gap = (X1 - X0) / 5;
      light = x => { const k = x == null ? -1 : Math.round((x - X0) / gap); ns.forEach(n => n.classList.toggle("on", k >= 0 && +n.dataset.k === k)); };
    } else {
      const skip = R.name === "ResNet";
      G = resnet(svg, skip ? { x: X0, y: gy + 11, w: X1 - X0, stages: [[3, 1], [3, 2], [3, 4]], h: 20 }
                           : { x: X0, y: gy, w: X1 - X0, stages: [[2, 1], [2, 2], [2, 4]], h: 20, skip: false });
      const bs = [...G.g.querySelectorAll(".v2-net-b")], p = (X1 - X0) / bs.length;
      light = x => { const k = x == null ? -1 : Math.min(bs.length - 1, Math.floor((x - X0) / p)); bs.forEach((b, i) => b.classList.toggle("on", i === k)); };
    }
    svg.append(tx(X0 - 58, gy + 7, "v2i-name", R.name, "end"));
    svg.append(tx(X0 - 14, gy + 5, "v2-net-lab", "in", "end"), tx(X1 + 14, gy + 5, "v2-net-lab", "out"));
    svg.append(s("rect", { x: X0 - 12, y: yc - A - 14, width: X1 - X0 + 24, height: 2 * A + 28, class: "v2-plot v2i-box" }));
    const band = s("g", { "clip-path": `url(#${cid})` }); svg.append(band);
    const heads = s("g"); svg.append(heads);
    const paths = ENTRY.map((v0, i) => {
      const gc = GROUP[i] ? R.cat : R.dog, c = cls(GROUP[i] ? CAT : DOG);
      const P = gc.map((g, j) => [xk(j), yc + A * (v0 + (g + RANK[i] * 0.15 - v0) * R.w[j])]);
      const C = curve(P);
      band.append(s("path", { d: C.d, class: "v2i-trail", stroke: c }));
      const dot = s("circle", { r: 4.2, fill: c, class: "v2i-dot" }); heads.append(dot);
      return { at: C.at, dot };
    });
    // the groups named at the out end, in their colours
    const labs = s("g", { class: "v2i-fade" });
    labs.append(tx(X1 + 22, yc + A * R.dog[K - 1] + 6, "v2i-lab", "dogs"), tx(X1 + 22, yc + A * R.cat[K - 1] + 6, "v2i-lab", "cats"));
    labs.children[0].style.fill = cls(DOG); labs.children[1].style.fill = cls(CAT);
    svg.append(labs);
    return { light, paths, labs };
  });
  // the current depth, one line through all three networks
  const cursor = s("line", { x1: 0, x2: 0, y1: TOP + 4, y2: H - 6, class: "v2i-cursor" });
  svg.insertBefore(cursor, svg.firstChild.nextSibling);
  body.replaceChildren(svg);
  // one slow pass: all three networks draw together, in step, left to right; then a long rest on the whole picture
  player(body, u => {
    const x = X0 + (X1 - X0) * u, moving = u > 0 && u < 1;
    clipR.setAttribute("width", x);
    cursor.setAttribute("x1", x); cursor.setAttribute("x2", x); cursor.style.opacity = moving ? 1 : 0;
    for (const R of rows) {
      R.light(moving ? x : null);
      for (const p of R.paths) { p.dot.setAttribute("cx", x); p.dot.setAttribute("cy", p.at(x)); }
      R.labs.style.opacity = u >= 0.98 ? 1 : 0;
    }
  }, { dur: 9, hold: 7, lead: 1.2 });
}

// ------------------------------------------------------------------ t-compare: each network's PCA, then its own SLaTE embedding
// Data: assets/primer/toys.json `net2` (site/primer/make_toys.py net2()): at the 4 shared depths, both networks' PCA
// pictures (network 2's turned onto network 1's per layer) and both networks' coupled embeddings (network 2's turned
// onto network 1's by one rotation for all layers). For display only, each depth's PCA pair is turned by one more
// rotation onto the depth before, so the PCA panels move smoothly (PCA fixes its axes only up to a turn or flip);
// positions between the 4 depths are interpolated.
let toys;
const loadToys = () => (toys ??= fetch("assets/primer/toys.json").then(r => { if (!r.ok) throw new Error(`toys.json: HTTP ${r.status}`); return r.json(); }));
// the turn (or turn and flip) of Y that best matches T (2-D orthogonal Procrustes), applied to each of `sets`
function turnOnto(T, Y, sets) {
  const best = flip => { let a = 0, b = 0; Y.forEach(([y0, y1], i) => { const z1 = flip ? -y1 : y1, [t0, t1] = T[i]; a += t0 * y0 + t1 * z1; b += t1 * y0 - t0 * z1; }); return { flip, th: Math.atan2(b, a), sc: Math.hypot(a, b) }; };
  const r0 = best(false), r1 = best(true), { flip, th } = r1.sc > r0.sc ? r1 : r0, c = Math.cos(th), sn = Math.sin(th);
  return sets.map(P => P.map(([y0, y1]) => { const z1 = flip ? -y1 : y1; return [y0 * c - z1 * sn, y0 * sn + z1 * c]; }));
}
async function cmpOverlay(body) {
  const D = await loadToys(), T = D.net2, G = D.net.groups, K = T.L, n = G.length;
  // PCA pairs, each depth turned onto the one before (the same turn for both networks keeps them matched)
  const pca = [[T.pca1[0], T.pca2[0]]];
  for (let k = 1; k < K; k++) pca.push(turnOnto(pca[k - 1][0], T.pca1[k], [T.pca1[k], T.pca2[k]]));
  const PANEL = [[k => pca[k][0], k => T.slate1[k]], [k => pca[k][1], k => T.slate2[k]]];
  const W = 1200, H = 532, P = 222, gapR = 28, top0 = 40, PX = [508, 862], NX0 = 70, NW = 300;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "v2i v2i-ov", role: "img", "aria-label": "Two toy networks, one row each: the network, its PCA picture, and its own SLaTE embedding. The two PCA pictures differ; the two SLaTE embeddings agree. One player moves all four through depth." });
  const ar = `v2i-ar-${uid++}`; marker(svg, ar, "var(--ink-2)");
  svg.append(tx(PX[0] + P / 2, top0 - 14, "v2i-colh", "PCA", "middle"), tx(PX[1] + P / 2, top0 - 14, "v2i-colh", "SLaTE", "middle"));
  const nets = [], panels = [];
  [{ lab: "network 1", L: 10, nodes: [2, 4, 5, 6, 6, 5, 5, 4, 4, 3] }, { lab: "network 2", L: 4, nodes: [2, 6, 7, 3] }].forEach((R, q) => {
    const y = top0 + q * (P + gapR), ym = y + P / 2;
    svg.append(tx(NX0, ym - 44, "v2i-name2", R.lab));
    const N = net(svg, { x: NX0, y: ym + 6, w: NW, h: 44, layers: R.L, nodes: R.nodes, r: 3.4 });
    nets.push({ N, L: R.L, ns: [...N.g.querySelectorAll(".v2-net-n")] });
    svg.append(s("path", { d: `M${NX0 + NW + 22},${ym + 6}H${PX[0] - 18}`, class: "v2i-arrow2", "marker-end": `url(#${ar})` }));
    svg.append(s("path", { d: `M${PX[0] + P + 18},${ym}H${PX[1] - 18}`, class: "v2i-arrow2", "marker-end": `url(#${ar})` }));
    PANEL[q].forEach((get, c) => {
      const x = PX[c], amp = Math.max(...Array.from({ length: K }, (_, k) => Math.max(...get(k).flat().map(Math.abs)))) * 1.04;
      svg.append(s("rect", { x, y, width: P, height: P, class: "v2-plot" }));
      const cid = `v2i-ovc-${uid++}`, sc = (P / 2 - 12) / amp;
      svg.append(s("defs", {}, s("clipPath", { id: cid }, s("rect", { x: x + 1, y: y + 1, width: P - 2, height: P - 2, rx: 5 }))));
      const g = s("g", { "clip-path": `url(#${cid})` });
      const dots = G.map(c2 => { const d = s("circle", { r: 2.7, fill: cls(c2), class: "v2i-odot" }); g.append(d); return d; });
      svg.append(g);
      panels.push({ get, dots, cx: x + P / 2, cy: y + P / 2, sc });
    });
  });
  const smooth3 = f => f * f * (3 - 2 * f);
  function set(t) {                                   // t in [0, K-1]: depth, continuous
    t = Math.max(0, Math.min(K - 1, t));
    const k = Math.min(K - 2, Math.floor(t)), f = smooth3(Math.max(0, Math.min(1, t - k)));
    for (const Pn of panels) {
      const A = Pn.get(k), B = Pn.get(k + 1);
      for (let i = 0; i < n; i++) {
        const u = A[i][0] + (B[i][0] - A[i][0]) * f, v = A[i][1] + (B[i][1] - A[i][1]) * f;
        Pn.dots[i].setAttribute("cx", (Pn.cx + u * Pn.sc).toFixed(1)); Pn.dots[i].setAttribute("cy", (Pn.cy - v * Pn.sc).toFixed(1));
      }
    }
    // light each network's column nearest the current depth
    const tt = k + f;
    for (const R of nets) { const col = tt / (K - 1) * (R.L - 1), j = Math.round(col), on = Math.abs(col - j) < 0.3 ? j : -1;
      R.ns.forEach(c => c.classList.toggle("on", on >= 0 && Math.abs(+c.getAttribute("cx") - R.N.layer(on)) < 0.5)); }
  }
  body.replaceChildren(svg);
  // the player: Play glides from the first depth to the last (each layer-to-layer step eased) and rests there
  const bar = el("div", "v2i-ctl v2i-ctl-ov"), play = el("button", "pf-btn pf-play", "Play"), range = el("input", "pf-range");
  const lab = el("span", "v2i-deplab", "");
  play.type = "button"; Object.assign(range, { type: "range", min: 0, max: K - 1, step: 0.01, value: 0 }); range.setAttribute("aria-label", "depth");
  bar.append(play, range, lab); body.append(bar);
  let raf = 0;
  const show = t => { range.value = t; set(t); lab.textContent = `depth ${Math.round(t) + 1} of ${K}`; };
  const stop = () => { cancelAnimationFrame(raf); raf = 0; play.textContent = "Play"; };
  range.addEventListener("input", () => { stop(); show(+range.value); });
  play.addEventListener("click", () => {
    if (raf) return stop();
    const t0v = +range.value >= K - 1.001 ? 0 : +range.value, SEC = 2.2, start = performance.now();
    play.textContent = "Pause";
    const tick = now => { const t = Math.min(K - 1, t0v + Math.max(0, now - start) / 1000 / SEC); show(t); if (t < K - 1) raf = requestAnimationFrame(tick); else stop(); };
    raf = requestAnimationFrame(tick);
  });
  show(0);
}

export const V2IDEAS = { "idea-paths": ideaPaths, "idea-nets": ideaNets, "cmp-overlay": cmpOverlay };
