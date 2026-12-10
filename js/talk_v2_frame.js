// Talk tab, third pass: the framing pieces of the deck.
//   picto(step, opts)  one pictogram per method step (1 Graph, 2 Embed, 3 Couple, 4 Cluster), lit or dim
//   orientStrip(step)  the slim strip of the four steps under the title of each method slide, this step lit
//   path               the five sections on each divider slide, the current one lit and earlier ones passed
//   method-four        the overview: the four steps as an outline, a divider, then a preview of what they produce
//                      (the real two-network player, primer.js "player", each panel headed by its network glyph)
//   fit-brackets       under the PCA / UMAP / SLaTE players: one fit per layer against one fit for all layers
//   tally              the closing scorecard: click a row to add a stroke, shift-click to take one away
import { s, el, tx, rng, cls, marker, resnet } from "./talk_v2_common.js";

const STEPS = ["Graph", "Embed", "Couple", "Cluster"];     // the four method steps (round 6b: Cluster joined the method)
const NSTEP = 4;
// THE list of the talk's parts. Divider slides name their station (data-at="Sets", or a 1-based number); the path on
// each divider, its "Part n of m" kicker and the progress line on content slides all read this list.
export const SECTIONS = ["Problem", "Cells", "SLaTE", "Results", "Agenda"];
export const secIndex = v => { if (v == null || v === "") return 0; const k = SECTIONS.indexOf(v); return k >= 0 ? k + 1 : +v || 0; };
const R = 6.2;                                              // dot radius in the 100 x 100 pictogram box
const KC = [3, 1, 0];                                       // the three pictogram classes: red, green, blue (as in the first mock-ups)
const col = c => cls(KC[c]);
const dot = (x, y, c, r = R) => s("circle", { cx: x, cy: y, r, fill: col(c), class: "fr-d" });
const head = (x, y, ang, L = 9) => {                        // a filled arrowhead with its tip at (x, y), pointing along ang
  const a = ang + Math.PI, w = 0.5, p = (d, t) => `${(x + d * Math.cos(a + t)).toFixed(1)},${(y + d * Math.sin(a + t)).toFixed(1)}`;
  return s("path", { d: `M${x},${y} L${p(L, w)} L${p(L, -w)} Z`, class: "fr-ah" });
};
const axes = g => {                                         // two coordinate axes, as in Embed and Overlay
  const o = [14, 88];
  g.append(s("path", { d: `M${o[0]},10 V${o[1]} H92`, class: "fr-ax" }), head(o[0], 8, -Math.PI / 2), head(94, o[1], 0));
};
const CL = [[34, 24, 0], [78, 66, 1], [40, 66, 2]];         // the three class clusters in embedding coordinates

// ------------------------------------------------------------------ the four pictograms
const DRAW = {
  // 1 Graph: dots of three classes, each joined to its nearest neighbours (and a few joins between groups)
  1(g) {
    const P = [[22, 30, 0], [36, 19, 0], [37, 38, 0], [68, 20, 1], [81, 33, 1], [64, 40, 1], [34, 70, 2], [50, 82, 2], [58, 64, 2]];
    const E = [[0, 1], [1, 2], [0, 2], [3, 4], [4, 5], [3, 5], [6, 7], [7, 8], [6, 8], [2, 5], [2, 8], [5, 8], [1, 3]];
    for (const [a, b] of E) g.append(s("line", { x1: P[a][0], y1: P[a][1], x2: P[b][0], y2: P[b][1], class: "fr-e" }));
    for (const [x, y, c] of P) g.append(dot(x, y, c));
  },
  // 2 Embed: the same three groups, pulled apart along two coordinate axes
  2(g) {
    axes(g);
    const off = [[-5, -4], [6, -3], [0, 6], [-6, 5]];
    for (const [cx, cy, c] of CL) for (const [dx, dy] of off) g.append(dot(cx + dx, cy + dy, c, 5.4));
  },
  // 3 Couple: three layers as sheets side by side (depth runs left to right), each input tied to itself on the next sheet
  3(g) {
    const X = [16, 50, 84], Y = [[26, 50, 74], [30, 48, 72], [24, 52, 76]], sk = 7, hw = 8;
    const sheet = x => `M${x - hw},${12 + sk} L${x + hw},${12 - sk} V${88 - sk} L${x - hw},${88 + sk} Z`;
    for (let k = 0; k < 3; k++) g.append(s("path", { d: sheet(X[k]), class: "fr-sheet" }));
    for (let k = 1; k < 3; k++) for (let i = 0; i < 3; i++) g.append(s("line", { x1: X[k - 1], y1: Y[k - 1][i], x2: X[k], y2: Y[k][i], class: "fr-tie" }));
    for (let k = 0; k < 3; k++) for (let i = 0; i < 3; i++) g.append(dot(X[k], Y[k][i], i, 5.4));
  },
  // 4 Cluster: the points gathered into three sets, each a soft outline round its points, hairlines only inside a set
  4(g) {
    const SETS = [
      { e: [31, 30, 21, 17, -20], c: 0, P: [[20, 31], [30, 20], [41, 27], [33, 40]] },
      { e: [74, 34, 17, 20, 15], c: 1, P: [[70, 21], [82, 30], [68, 43], [77, 46]] },
      { e: [44, 75, 25, 15, 8], c: 2, P: [[27, 72], [41, 82], [51, 68], [62, 79]] },
    ];
    for (const { e: [cx, cy, rx, ry, a] } of SETS) g.append(s("ellipse", { cx, cy, rx, ry, transform: `rotate(${a} ${cx} ${cy})`, class: "fr-set" }));
    for (const { P } of SETS) for (let i = 0; i < P.length; i++) for (let j = i + 1; j < P.length; j++)
      if ((j - i) % P.length !== 2 || P.length < 4) g.append(s("line", { x1: P[i][0], y1: P[i][1], x2: P[j][0], y2: P[j][1], class: "fr-e" }));
    for (const { P, c } of SETS) for (const [x, y] of P) g.append(dot(x, y, c, 5.4));
  },
};

// A pictogram for step 1..4 as an <svg> of `size` px (CSS may override), lit (full colour, accent frame) or dim.
export function picto(step, { size = 56, lit = true, frame = true } = {}) {
  const svg = s("svg", { viewBox: "-6 -6 112 112", width: size, height: size, class: `fr-pic ${lit ? "lit" : "dim"}`, role: "img", "aria-label": `${step} ${STEPS[step - 1]}` });
  if (frame) svg.append(s("rect", { x: -4, y: -4, width: 108, height: 108, rx: 16, class: "fr-tile" }));
  const g = s("g"); DRAW[step](g); svg.append(g);
  return svg;
}
const label = (step, cl = "fr-lab") => { const e = el("span", cl); e.append(el("b", null, String(step)), " " + STEPS[step - 1]); return e; };

// ------------------------------------------------------------------ orientation strip on the method slides
// Compact and centred: each pictogram with its number and name beneath it, this slide's step lit.
export const orientStrip = step => {
  if (!(step >= 1 && step <= NSTEP)) return null;
  const nav = el("div", "fr-strip"); nav.setAttribute("aria-label", `Step ${step} of ${NSTEP}: ${STEPS[step - 1]}`);
  for (let k = 1; k <= NSTEP; k++) {
    const item = el("div", "fr-si" + (k === step ? " on" : ""));
    item.append(picto(k, { size: 40, lit: k === step }), label(k));
    nav.append(item);
    if (k < NSTEP) nav.append(el("span", "fr-sarrow"));
  }
  return nav;
};

// ------------------------------------------------------------------ section dividers: the parts as stations on a line
function path(body, figure) {
  const at = secIndex(figure?.dataset.at || 1), W = 1240, H = 96, x0 = 60, x1 = W - 60, y = 30;
  const X = k => x0 + (x1 - x0) * k / (SECTIONS.length - 1);
  const kick = figure?.closest(".tslide")?.querySelector(".t-kicker"); if (kick) kick.textContent = `Part ${at} of ${SECTIONS.length}`;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "fr-path", role: "img", "aria-label": `Part ${at} of ${SECTIONS.length}: ${SECTIONS[at - 1]}` });
  svg.append(s("line", { x1: X(0), y1: y, x2: X(SECTIONS.length - 1), y2: y, class: "fr-rail" }));
  if (at > 1) svg.append(s("line", { x1: X(0), y1: y, x2: X(at - 1), y2: y, class: "fr-rail done" }));
  SECTIONS.forEach((name, k) => {
    const st = k + 1 < at ? "done" : k + 1 === at ? "now" : "next";
    if (st === "now") svg.append(s("circle", { cx: X(k), cy: y, r: 17, class: "fr-halo" }));
    svg.append(s("circle", { cx: X(k), cy: y, r: st === "now" ? 10 : 7, class: `fr-st ${st}` }));
    svg.append(tx(X(k), y + 52, `fr-stn ${st}`, name, "middle"));
  });
  body.replaceChildren(svg);
}

// the same stations, small and quiet, for the bottom edge of content slides (talk.js places it; CSS can switch it off)
export function progressLine(at) {
  const n = SECTIONS.length, W = 74 * (n - 1) + 60, x0 = 30, y = 7, X = k => x0 + 74 * k;
  const svg = s("svg", { viewBox: `0 0 ${W} 26`, width: W, height: 26, class: "fr-prog", role: "img", "aria-label": `Part ${at} of ${n}: ${SECTIONS[at - 1]}` });
  svg.append(s("line", { x1: X(0), y1: y, x2: X(n - 1), y2: y, class: "fr-rail" }));
  if (at > 1) svg.append(s("line", { x1: X(0), y1: y, x2: X(at - 1), y2: y, class: "fr-rail done" }));
  SECTIONS.forEach((name, k) => {
    const st = k + 1 < at ? "done" : k + 1 === at ? "now" : "next";
    svg.append(s("circle", { cx: X(k), cy: y, r: st === "now" ? 3.6 : 2.6, class: `fr-st ${st}` }));
    svg.append(tx(X(k), y + 16, `fr-stn ${st}`, name, "middle"));
  });
  return svg;
}

// ------------------------------------------------------------------ method overview: the outline of the steps, then a boxed preview
// Outline: the four pictograms, unboxed and quiet, names beneath. Preview (boxed, labelled): probe images into
// ResNet-20 and ResNet-56 (resnet(), one pitch), then three boxed panels PCA | UMAP | SLaTE, each showing both
// networks (the real primer.js players, their own bars hidden), one shared play button and layer slider.
// Layout "rows" (default): one row per network, one column per method. Layout "cols" (class t-preview-cols on .talk,
// Choice 4 option b): the networks drawn once above, each method box holds both networks side by side.
const PNETS = [{ id: "r20s0", name: "ResNet-20", stages: [[3, 1], [3, 2], [3, 4]] }, { id: "r56s0", name: "ResNet-56", stages: [[9, 1], [9, 2], [9, 4]] }];
const PMETHODS = [{ view: "depth-pca", name: "PCA" }, { view: "depth-umap", name: "UMAP" }, { view: "depth-modes", name: "SLaTE", lit: true }];
const PITCH = 8;
function probeStack(svg, x, y, sz = 22) {                   // three small image tiles, fanned: "probe images"
  for (let i = 2; i >= 0; i--) svg.append(s("rect", { x: x + i * 5, y: y - sz / 2 - i * 5, width: sz, height: sz, rx: 3, class: "fr-probe", fill: cls([0, 3, 1][i]) }));
  return { right: x + sz + 10, y: y - 5 };
}
async function methodFour(body, figure) {
  const cols = !!figure.closest(".talk")?.classList.contains("t-preview-cols");
  const root = el("div", "fr-four" + (cols ? " fr-cols" : " fr-rows"));
  // outline
  const outline = el("div", "fr-outline"), pipe = el("div", "fr-pipe");
  outline.append(el("div", "fr-seclab", "<span>Outline</span>"));
  for (let k = 1; k <= NSTEP; k++) {
    const st = el("div", "fr-pst"); st.append(picto(k, { size: 56, lit: true }), label(k, "fr-plab"));
    pipe.append(st); if (k < NSTEP) pipe.append(el("span", "fr-parrow"));
  }
  outline.append(pipe);
  // preview
  const preview = el("div", "fr-preview"), tag = el("div", "fr-ptag", "Preview");
  const grid = el("div", "fr-pgrid"), nets = el("div", "fr-pnets"), netSvg = s("svg", { class: "fr-pnetsvg", "aria-hidden": "true" });
  nets.append(netSvg); grid.append(nets);
  const boxes = PMETHODS.map(m => { const b = el("div", "fr-mbox" + (m.lit ? " lit" : "")), h = el("div", "fr-mname", m.name), hold = el("div", "fr-mhold"); b.append(h, hold); grid.append(b); return { ...m, b, hold }; });
  const bar = el("div", "fr-pbar"), play = el("button", "pf-btn pf-play fr-pplay", "Play"), range = el("input", "pf-range fr-prange"), where = el("span", "fr-pwhere");
  play.type = "button"; Object.assign(range, { type: "range", min: 0, max: 11, step: 0.01, value: 0 }); range.setAttribute("aria-label", "layer");
  bar.append(play, range, where);
  preview.append(tag, grid, bar);
  root.append(outline, preview);
  body.replaceChildren(root);

  // the network column: drawn to the measured height of the panels so each network sits level with its row
  let glyphs = [];
  const drawNets = () => {
    const r = nets.getBoundingClientRect(); if (!r.width) return;
    const W = r.width, H = r.height; netSvg.setAttribute("viewBox", `0 0 ${W} ${H}`); netSvg.setAttribute("width", W); netSvg.setAttribute("height", H);
    netSvg.replaceChildren(); marker(netSvg, "fr-par", "var(--mute)");
    const cv = [...boxes[0].hold.querySelectorAll("canvas")].map(c => c.getBoundingClientRect());
    const ys = cols ? [H * 0.3, H * 0.74] : cv.length === 2 ? cv.map(c => c.top + c.height / 2 - r.top + 10) : [H * 0.28, H * 0.72];
    const px = 4, p = probeStack(netSvg, px, (ys[0] + ys[1]) / 2 + 16);
    const ly = (ys[0] + ys[1]) / 2 + 46;
    netSvg.append(tx(px + 18, ly, "fr-plabel", "probe", "middle"), tx(px + 18, ly + 16, "fr-plabel", "images", "middle"));
    const x0 = p.right + 30, nw = PITCH * 27;
    glyphs = PNETS.map((n, i) => {
      netSvg.append(s("path", { d: `M${p.right},${p.y} H${p.right + 12} C${p.right + 30},${p.y} ${x0 - 30},${ys[i]} ${x0 - 12},${ys[i]}`, class: "fr-pfeed", "marker-end": "url(#fr-par)" }));
      const R = resnet(netSvg, { x: x0, y: ys[i], w: nw, stages: n.stages, pitch: PITCH, h: 18 });
      netSvg.append(tx(x0, ys[i] + 24, "fr-pnetname", n.name));
      if (!cols) netSvg.append(s("line", { x1: R.right + 14, y1: ys[i], x2: W - 4, y2: ys[i], class: "fr-pfeed", "marker-end": "url(#fr-par)" }));
      return R;
    });
    lightBlocks(+range.value);
  };
  const lightBlocks = d => glyphs.forEach(R => R.g.querySelectorAll("rect").forEach((e, k) => e.classList.toggle("on", Math.round(d / 11 * (R.n + 1)) - 1 === k)));
  new ResizeObserver(() => requestAnimationFrame(drawNets)).observe(grid);

  // the three real players, driven by the one slider
  let players = [];
  try {
    const m = await import("./primer.js");
    await new Promise(r => setTimeout(r, 0));
    for (const b of boxes) {
      const fig = el("figure", "pfig fr-pfig");
      Object.assign(fig.dataset, { fig: "player", view: b.view, nets: PNETS.map(n => n.id).join(","), minimal: "", minimalNote: "none" });
      fig.append(el("div", "pfig-body")); b.hold.append(fig);
      m.mount(b.hold);
    }
  } catch (err) { console.error("talk figure method-four:", err); }
  const ranges = () => boxes.map(b => b.hold.querySelector(".pf-range")).filter(Boolean);
  const set = d => {
    range.value = d; lightBlocks(d);
    for (const r of ranges()) { r.value = d; r.dispatchEvent(new Event("input")); }
    const k = Math.round(d); where.textContent = k === 0 ? "input" : k >= 11 ? "output" : `layer ${k}`;
  };
  range.addEventListener("input", () => { stop(); set(+range.value); });
  // play: one slow pass through depth, rest at the output, repeat while on screen
  let raf = 0, t0 = 0, vis = false, on = false;
  const DUR = 9000, HOLD = 3000;
  const tick = now => { if (!on) return; if (!t0) t0 = now - (+range.value / 11) * DUR; const t = (now - t0) % (DUR + HOLD); set(Math.min(11, 11 * t / DUR)); raf = requestAnimationFrame(tick); };
  const start = () => { if (on) return; on = true; t0 = 0; play.textContent = "Pause"; raf = requestAnimationFrame(tick); };
  function stop() { on = false; cancelAnimationFrame(raf); play.textContent = "Play"; }
  let userStop = false;
  play.addEventListener("click", () => { if (on) { userStop = true; stop(); } else { userStop = false; if (+range.value >= 11) range.value = 0; start(); } });
  // the players need a moment to load their views; then start once on screen
  const ready = () => ranges().length === boxes.length;
  new IntersectionObserver(es => { vis = es.some(e => e.isIntersecting); if (!vis) stop(); else if (!userStop) (function wait() { if (ready()) { set(+range.value); start(); requestAnimationFrame(drawNets); } else setTimeout(wait, 150); })(); }).observe(root);
}

// ------------------------------------------------------------------ projections: one fit per layer vs one fit for all
function fitBrackets(body, figure) {
  const slide = figure.closest(".tslide"), grid = el("div", "fr-fits");
  const VW = 400, x0 = 6, x1 = VW - 6, yb = 6, hb = 14;
  const cols = [];
  const build = La => {
    grid.replaceChildren(); cols.length = 0;
    ["one fit per layer", "one fit per layer", "one fit for all layers"].forEach((txt, c) => {
      const svg = s("svg", { viewBox: `0 0 ${VW} 64`, class: "fr-fit" + (c === 2 ? " one" : "") });
      const parts = [];
      if (c < 2) {
        const w = (x1 - x0) / La, gap = Math.min(5, w * 0.22);
        for (let a = 0; a < La; a++) {
          const l = x0 + a * w + gap / 2, r = x0 + (a + 1) * w - gap / 2;
          const p = s("path", { d: `M${l},${yb} V${yb + hb} H${r} V${yb}`, class: "fr-br" }); svg.append(p); parts.push(p);
        }
      } else {
        svg.append(s("path", { d: `M${x0},${yb} V${yb + hb} H${x1} V${yb}`, class: "fr-br fr-long" }));
        const m = s("circle", { cx: x0, cy: yb + hb, r: 5.5, class: "fr-mark" }); svg.append(m); parts.push(m);
      }
      svg.append(tx(VW / 2, 54, "fr-fitlab" + (c === 2 ? " one" : ""), txt, "middle"));
      grid.append(svg); cols.push(parts);
    });
  };
  build(12);
  body.replaceChildren(grid);
  setTimeout(() => dispatchEvent(new Event("resize")), 250);   // talk.js re-fits the slide (narrows the players) now that this row takes height
  // line the three columns up under the three players (talk.js may narrow and zoom the players' figure to fit the screen)
  let at = "";
  const align = () => {
    const c = [...slide.querySelectorAll(".t-trio .t-trio-row > div")].map(d => d.getBoundingClientRect()), me = body.getBoundingClientRect();
    if (c.length !== 3 || !c[0].width) return;
    const key = [c[0].left - me.left, c[2].right - c[0].left, c[1].left - c[0].right].map(v => v.toFixed(1)).join();
    if (key === at) return; at = key;
    const [ml, w, gap] = key.split(",");
    Object.assign(grid.style, { marginLeft: `${ml}px`, width: `${w}px`, columnGap: `${gap}px` });
  };
  // follow the players: the bracket of the layer on show is drawn bright; the marker rides along SLaTE's one bracket
  let on = false, last = "";
  const tick = () => {
    if (!on) return;
    align();
    const rs = [...slide.querySelectorAll(".t-trio .pf-range")];
    if (rs.length === 3) {
      const La = +rs[0].max > 0 ? +rs[0].max + 1 : 12;
      if (La !== cols[0].length) build(La);
      const d = rs.map(r => +r.value), key = d.map(v => v.toFixed(2)).join();
      if (key !== last) {
        last = key;
        for (let c = 0; c < 2; c++) { const a = Math.round(d[c]); cols[c].forEach((p, j) => p.classList.toggle("cur", j === a)); }
        cols[2][0].setAttribute("cx", (x0 + (x1 - x0) * d[2] / (La - 1)).toFixed(1));
      }
    }
    requestAnimationFrame(tick);
  };
  new IntersectionObserver(es => { const v = es.some(e => e.isIntersecting); if (v && !on) { on = true; requestAnimationFrame(tick); } else if (!v) on = false; }).observe(figure);
}

// ------------------------------------------------------------------ the scorecard
const TALLY = [
  ["something is a Hankel matrix", 7],
  ["Completing the System of German Idealism", 3],
  ["Human Instrumentality Project", 1],
  ["Unsupervised Discovery of the Kantian Categories in ResNet", 4],
];
function tally(body) {
  const root = el("div", "fr-tally");
  TALLY.forEach(([what, n0], row) => {
    const r = el("button", "fr-trow"); r.type = "button";
    r.title = "click: one more · shift-click: one fewer";
    const t = el("span", "fr-tq"); t.append(el("span", "fr-tpre", "Times I didn't say "), el("span", "fr-twhat", what));
    const svg = s("svg", { class: "fr-marks", "aria-hidden": "true" });
    r.append(t, svg);
    let n = n0;
    const draw = (fresh = false) => {
      const H = 84, gw = 112, sw = 17, rand = rng(1000 * (row + 1));
      const groups = Math.max(1, Math.ceil(n / 5)), W = Math.max(gw, groups * gw);
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.style.setProperty("--n-groups", groups);
      svg.replaceChildren();
      for (let i = 0; i < n; i++) {
        const gI = Math.floor(i / 5), k = i % 5, gx = gI * gw + 10, j = () => (rand() - 0.5);
        let d;
        if (k < 4) {
          const x = gx + k * sw + 6 + j() * 3, xt = x + j() * 5, y0 = 8 + j() * 5, y1 = H - 8 + j() * 5;
          d = `M${xt.toFixed(1)},${y0.toFixed(1)} Q${(x + j() * 6).toFixed(1)},${(H / 2).toFixed(1)} ${(x + j() * 3).toFixed(1)},${y1.toFixed(1)}`;
        } else {
          const xa = gx - 4 + j() * 3, xb = gx + 3 * sw + 18 + j() * 3, ya = H - 16 + j() * 6, yb = 16 + j() * 6;
          d = `M${xa.toFixed(1)},${ya.toFixed(1)} Q${((xa + xb) / 2 + j() * 6).toFixed(1)},${((ya + yb) / 2 + j() * 6).toFixed(1)} ${xb.toFixed(1)},${yb.toFixed(1)}`;
        }
        const isNew = fresh && i === n - 1;
        svg.append(s("path", { d, class: "fr-stroke" + (isNew ? " fresh" : ""), ...(isNew ? { pathLength: 1 } : {}) }));
      }
    };
    draw();
    r.addEventListener("click", e => { const more = !e.shiftKey; n = Math.max(0, n + (more ? 1 : -1)); draw(more); });
    root.append(r);
  });
  body.replaceChildren(root);
}

export const V2FRAME = { path, "method-four": methodFour, "fit-brackets": fitBrackets, tally };
