// Talk tab, round 7: the language-model slides (two slides, in this order).
//   lm-point  (t-lm-ext)  "What About Transformer LLMs?", static. Left, "Vision classifier": probe image ->
//                         4 patches + CLS as the bottom row -> ViT-B -> "horse"; at every block the patches write into
//                         the CLS row; filled purple dots on the CLS row = the activations we use. Right, "Transformer
//                         LLMs": 1 no canonical token (the same glyph, the present token "on" in purple with filled dots,
//                         the context tokens' dots hollow, -> "the"); 2 different lengths (a prompt's activations as one
//                         long vector: 3 tokens vs 5 tokens, "vector 1" vs "vector 2"; context cells hollow, present filled).
//   lm-head   (t-lm)      over the real two-model player, in CSS px over its panels: the probe set (8 texts, 2,048
//                         tokens, colour = text) -> a causal transformer centred over each panel; names underlined in
//                         their chart colour at the panels' left edges (as on the image results slides).
//   lm-chart  (t-lm)      under the panels: D_l, spectral projector distance from Pythia-1b (assets/talk/lm_curves.json,
//                         site/primer/lm_curves.py), with OLMo's tokens shuffled as the control; cursor follows the layer.
// What the current version does (site/primer/lm_view.py, TransformerModes): 256 positions from each of 8 texts (2,048 tokens),
// residual stream at 17 layers from a causal pass over each whole text; per-layer 15-NN cosine graph over the tokens as an
// unordered bag; each token tied to itself at the next layer; no edges between positions. Nothing here contradicts that.
import { s, tx, transformer } from "./talk_v2_common.js";

const SET = k => `var(--c-set-${k})`;
// the 8 texts of the view (lm-depth.json classes), grouped by kind; colour index = the player's "set" palette
const KINDS = [["maths", [5, 7]], ["code", [1, 6]], ["web text", [2, 3]], ["patents", [4]], ["PubMed", [0]]];
const THUMBS = new URL("../assets/talk/train_thumbs.png", import.meta.url).href;   // CIFAR sprite; the horse is at (192, 128), 32 px

function defs(svg) {
  const m = (id, c) => s("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto" }, s("path", { d: "M0,1 L10,5 L0,9 z", class: c }));
  svg.append(s("defs", {}, m("lm-ah", "lm-ahead"), m("lm-aho", "lm-ahead on")));
}
const arrow = (x1, y1, x2, y2, on = false) => s("line", { x1, y1, x2, y2, class: "lm-arrow" + (on ? " on" : ""), "marker-end": `url(#${on ? "lm-aho" : "lm-ah"})` });
const word = (x, y, w, cl = "lm-word") => tx(x, y, cl, w, "end");
function crop(g, x, y, z, [cx, cy, cz] = [192, 128, 32]) {      // a square crop of the horse thumbnail
  g.append(s("svg", { x, y, width: z, height: z, viewBox: `${cx} ${cy} ${cz} ${cz}`, preserveAspectRatio: "none", style: "overflow:hidden" },
    s("image", { href: THUMBS, x: 0, y: 0, width: 256, height: 160, preserveAspectRatio: "none" })));
}

// ------------------------------------------------------------------ t-lm-ext: What About Transformer LLMs?
// Both columns draw a transformer the same way: one residual stream per token, the last row at the bottom, and at every
// block the rows above write into the bottom row (thin arrows). Purple (--lm-act) marks activations: filled on the ViT's
// CLS stream (the ones we use), hollow on every stream of the LM (no canonical token; how to use them is open).
const P = 4, GAP = 26, TW = 260;                                   // blocks, stream spacing, glyph length (both glyphs)
function writes(g, T, rows, into) {                                // at each block, rows[] -> into (thin arrows)
  const p = TW / P;
  for (let k = 0; k < P; k++) {
    const cx = T.block(k), aL = cx - p * 0.28, aR = aL + Math.max(4, p * 0.22);
    for (const j of rows)
      g.append(s("path", { d: `M${aL - 20},${T.stream(j)} C${aL + 2},${T.stream(j)} ${aR - 10},${T.stream(into)} ${aR + 4},${T.stream(into)}`, class: "lm-att", "marker-end": "url(#lm-ah)" }));
  }
}
function acts(g, T, rows, filled) {                                // one activation dot per stream per block (after the MLP)
  const p = TW / P;
  for (let k = 0; k < P; k++) for (const j of rows)
    g.append(s("circle", { cx: T.block(k) + p * 0.5, cy: T.stream(j), r: 6.5, class: filled ? "lm-act" : "lm-act lm-hollow" }));
}
const actKey = (x, y, filled, str) => [s("circle", { cx: x + 7, cy: y - 7, r: 6.5, class: filled ? "lm-act" : "lm-act lm-hollow" }), tx(x + 22, y, "lm-note", str)];

// left: probe image -> 4 patches + CLS (bottom row) -> ViT-B -> "horse"; filled dots on the CLS stream only
function vision(g, { x, yb }) {                                    // yb = height of the bottom (CLS) stream
  const n = 5, cy = yb - (n - 1) * GAP / 2, z = 64, tz = 16, tx0 = x + z + 40, nx = tx0 + tz + 26;
  const T = transformer(g, { x: nx, y: cy, w: TW, blocks: P, tokens: n, gap: GAP, kind: "vit" });
  // the shared glyph marks its first row as CLS; here CLS is the bottom row
  T.g.querySelector(".v2-net-s.cls")?.classList.remove("cls");
  T.g.querySelectorAll(".v2-net-s")[n - 1]?.classList.add("lm-clsline");
  crop(g, x, cy - z / 2, z);
  g.append(s("rect", { x, y: cy - z / 2, width: z, height: z, class: "lm-tframe" }));
  g.append(s("path", { d: `M${x + z / 2},${cy - z / 2} V${cy + z / 2} M${x},${cy} H${x + z}`, class: "lm-grid" }));
  g.append(arrow(x + z + 8, cy, tx0 - 10, cy));
  [[192, 128], [208, 128], [192, 144], [208, 144]].forEach(([a, b], j) => {   // the four patches, one per row
    crop(g, tx0, T.stream(j) - tz / 2, tz, [a, b, 16]);
    g.append(s("rect", { x: tx0, y: T.stream(j) - tz / 2, width: tz, height: tz, class: "lm-tframe" }));
  });
  g.append(tx(tx0 + tz, T.stream(n - 1) + 6, "lm-cls", "CLS", "end"));
  writes(g, T, [0, 1, 2, 3], n - 1);
  acts(g, T, [n - 1], true);
  g.append(tx(nx + TW / 2, T.top - 16, "lm-name", "ViT-B", "middle"));
  const ax = T.right + 14, oy = T.stream(n - 1);
  g.append(arrow(ax, oy, ax + 34, oy), tx(ax + 44, oy + 8, "lm-out", "“horse”"));
  return T;
}

// right, 1: no canonical token. The same glyph for a causal transformer LLM: the present token "on" (bottom row, level
// with CLS) in purple with filled dots, the context tokens' dots hollow; its prediction "the" as the ViT's "horse"
function tokenProblem(g, { x, y, yb }) {
  head(g, x, y, 1, "No canonical token");
  const words = ["The", "cat", "sat", "on"], n = words.length, cy = yb - (n - 1) * GAP / 2, nx = x + 70;
  const T = transformer(g, { x: nx, y: cy, w: TW, blocks: P, tokens: n, gap: GAP, kind: "lm" });
  T.g.querySelectorAll(".v2-net-s")[n - 1]?.classList.add("lm-clsline");
  words.forEach((wd, j) => g.append(word(nx - 16, T.stream(j) + 6, wd, "lm-word sm" + (j === n - 1 ? " lm-now" : ""))));
  writes(g, T, [0, 1, 2], n - 1);
  acts(g, T, [0, 1, 2], false);
  acts(g, T, [n - 1], true);
  g.append(tx(nx + TW / 2, T.top - 16, "lm-name", "transformer LLM", "middle"));
  const ax = T.right + 14, oy = T.stream(n - 1);
  g.append(arrow(ax, oy, ax + 34, oy), tx(ax + 44, oy + 8, "lm-out", "“the”"));
  return T;
}

// right, 2: different lengths. A prompt's activations (one layer) written as one long vector, the tokens' vectors side by
// side; the context tokens' cells hollow purple, the present (last) token's filled, as the dots in 1
function longVec(g, x, y, words, seg, seed, label) {
  const cells = 4, cw = seg / cells, h = 18, vy = y + 40, sh = [0.85, 0.35, 0.6, 0.2, 0.75, 0.45, 0.3, 0.9, 0.55, 0.15];
  words.forEach((w, i) => {
    g.append(s("rect", { x: x + i * seg + 3, y, width: seg - 6, height: 28, rx: 4, class: "lm-seg" }));
    const now = i === words.length - 1;
    g.append(tx(x + i * seg + seg / 2, y + 20, "lm-word xs" + (now ? " lm-now" : ""), w, "middle"));
    for (let c = 0; c < cells; c++)
      g.append(s("rect", { x: x + i * seg + c * cw + 2, y: vy + 2, width: cw - 4, height: h - 4, rx: 1.5, class: now ? "lm-vec" : "lm-vec lm-hollow",
        ...(now ? { "fill-opacity": 0.45 + 0.55 * sh[(seed + i * cells + c) % sh.length] } : {}) }));
    if (i) g.append(s("line", { x1: x + i * seg, x2: x + i * seg, y1: vy - 3, y2: vy + h + 3, class: "lm-vsep" }));
  });
  const W = words.length * seg;
  g.append(s("rect", { x: x - 2, y: vy - 2, width: W + 4, height: h + 4, rx: 2, class: "lm-vecbox" }));
  g.append(tx(x + W + 16, vy + h - 1, "lm-note", label));
  return vy + h;
}
function lengthProblem(g, { x, y }) {
  head(g, x, y, 2, "Different length sequences cannot be compared");
  const seg = 76, bx = x + 26;
  const y1 = longVec(g, bx, y + 26, ["The", "cat", "sat"], seg, 0, "vector 1");
  longVec(g, bx, y1 + 22, ["The", "dog", "sat", "on", "it"], seg, 3, "vector 2");
}
function head(g, x, y, n, title) {
  g.append(tx(x, y, "lm-pnum", String(n)), tx(x + 26, y, "lm-ph", title));
}

function lmPoint(body) {
  const W = 1240, H = 540, dx = 606, rx = dx + 40, yb = 232;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "lm-svg lm-what", role: "img", "aria-label": "Left, a vision classifier (ViT-B): the image patches write into the CLS token's stream at every block, and we use only the CLS token's activations; it predicts horse. Right, transformer LLMs: 1, no canonical token: the present token, on, has its own activations, and it is open how to incorporate the activations from the context; it predicts the; 2, a prompt's activations written as one long vector have different lengths for prompts of 3 and 5 tokens." });
  defs(svg);
  const g = s("g"); svg.append(g);
  // column headings, centred over their columns
  g.append(tx(dx / 2, 34, "lm-side", "Vision classifier", "middle"));
  g.append(tx((rx + W) / 2, 34, "lm-side", "Transformer LLMs", "middle"));
  g.append(s("line", { x1: dx, y1: 4, x2: dx, y2: H, class: "lm-divline" }));
  // left: the ViT, its bottom (CLS) row level with the LLM's last row; the key under it
  vision(g, { x: 0, yb });
  const t1 = s("text", { x: 0, y: yb + 62, class: "lm-note" }, s("tspan", { class: "lm-clsw" }, "CLS"), s("tspan", {}, " = the canonical classification token"));
  g.append(t1);
  // right: 1 no canonical token (same height as the ViT), 2 different lengths
  tokenProblem(g, { x: rx, y: 92, yb });
  g.append(...actKey(rx + 26, yb + 62, false, "how to incorporate activations from context?"));
  lengthProblem(g, { x: rx, y: 372 });
  body.replaceChildren(svg);
}

// ------------------------------------------------------------------ t-lm: the probe set -> two transformers -> names
// Drawn in CSS px over the player's real panels (found in the same slide; redrawn when they move), as on the image
// results slides: each model's glyph centred over its panel, its name at the panel's left edge, underlined in its chart
// colour (Pythia-1b, the reference, in the foreground colour).
const MODELS = [["pythia", "Pythia-1b", "var(--fg)"], ["olmo", "OLMo-1B", "#3fb3e8"]];   // #3fb3e8 = the results slides' first line colour
function panelsX(host, player) {
  const panels = [...(player?.querySelectorAll(".pf-panels .pf-panel") ?? [])], W = host.clientWidth;
  if (!W || panels.length < 2) return null;
  const r0 = host.getBoundingClientRect(), k = r0.width / W || 1;
  return { W, k, r0, cols: panels.map(p => { const r = p.getBoundingClientRect(); return { x0: (r.left - r0.left) / k, x1: (r.right - r0.left) / k }; }) };
}
function drawHead(body, player) {
  const P = panelsX(body, player); if (!P) return;
  const { W, cols } = P, H = 196;
  const svg = s("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, class: "lm-svg lm-headsvg", role: "img", "aria-label": "The probe set, 8 texts and 2,048 tokens, goes through two transformer LLMs, Pythia-1b and OLMo-1B, one above each panel" });
  defs(svg);
  // 1 the probe set: one box, colour = which text, grouped by kind
  const bw = 1000, bx = (W - bw) / 2, by = 4, bh = 56;
  svg.append(s("rect", { x: bx, y: by, width: bw, height: bh, rx: 10, class: "lm-probe" }));
  const row = s("g"); svg.append(row);
  let x = 0;
  const put = (e, adv) => { e.setAttribute("transform", `translate(${x},0)`); row.append(e); x += adv; };
  put(tx(0, by + 36, "lm-probe-t", "probe set"), 132);
  put(tx(0, by + 36, "lm-probe-n", "8 texts · 2,048 tokens"), 252);
  const kw = { maths: 58, code: 48, "web text": 78, patents: 70, PubMed: 74 };
  KINDS.forEach(([name, ks]) => {
    const k = s("g");
    ks.forEach((c, m) => k.append(s("circle", { cx: 7 + m * 15, cy: by + 30, r: 6.5, fill: SET(c), class: "lm-sw" })));
    k.append(tx(7 + ks.length * 15, by + 36, "lm-key", name));
    put(k, 7 + ks.length * 15 + kw[name] + 22);
  });
  row.setAttribute("transform", `translate(${bx + (bw - x + 22) / 2},0)`);
  // 2 per panel: a causal transformer centred over the panel, its name at the panel's left edge. The feed is routed as
  // the probe-images fan on the image results slides: down from the probe set's centre to a bus, along it, down to each
  // glyph's level, round corner, arrow into the glyph's input end
  const gw = 300, gy = 118, ny = H - 14, r = 8, fy = by + bh, bus = fy + 18, ins = [];
  MODELS.forEach(([, name, col], j) => {
    const c = cols[j]; if (!c) return;
    const gx = (c.x0 + c.x1) / 2 - gw / 2;
    const T = transformer(svg, { x: gx, y: gy, w: gw, blocks: 6, tokens: 4, gap: 11, kind: "lm" });
    ins.push([gx - 40, T.left - 10]);
    const t = tx(c.x0 + 2, ny, "rs-name lm-mname", name); svg.append(t);
    requestAnimationFrame(() => {
      let w = 0; try { w = t.getComputedTextLength(); } catch { w = name.length * 10; }
      svg.append(s("line", { x1: c.x0 + 2, x2: c.x0 + 2 + w, y1: ny + 7, y2: ny + 7, class: "rs-uline", style: `stroke: ${col}` }));
    });
  });
  if (ins.length === 2) {
    const [[a0, e0], [a1, e1]] = ins;
    svg.append(s("path", { d: `M${W / 2},${fy} V${bus} M${a0 + r},${bus} H${a1 - r}`, class: "lm-arrow" }));
    svg.append(s("path", { d: `M${a0 + r},${bus} Q${a0},${bus} ${a0},${bus + r} V${gy - r} Q${a0},${gy} ${a0 + r},${gy} H${e0}`, class: "lm-arrow", "marker-end": "url(#lm-ah)" }));
    svg.append(s("path", { d: `M${a1 - r},${bus} Q${a1},${bus} ${a1},${bus + r} V${gy - r} Q${a1},${gy} ${a1 + r},${gy} H${e1}`, class: "lm-arrow", "marker-end": "url(#lm-ah)" }));
  }
  body.replaceChildren(svg);
}
function lmHead(body, figure) {
  const player = figure.closest("section")?.querySelector('.pfig[data-fig="player"]');
  let key = "";
  const redraw = () => {                                           // only when the panels have moved
    const P = panelsX(body, player), k = P ? [P.W, ...P.cols.flatMap(c => [c.x0, c.x1])].map(v => Math.round(v)).join() : "";
    if (k && k !== key) { key = k; drawHead(body, player); }
  };
  if (player) {
    new ResizeObserver(redraw).observe(player);
    new MutationObserver(redraw).observe(player.querySelector(".pfig-body") ?? player, { childList: true });
  }
  new ResizeObserver(redraw).observe(body);
  redraw();
}

// ------------------------------------------------------------------ t-lm: the chart under the panels
// D_l, the spectral projector distance between the two models' embeddings at each layer (the image results slides'
// definition), and the same with OLMo's tokens shuffled. Numbers: assets/talk/lm_curves.json (site/primer/lm_curves.py).
// The x axis is aligned with the player's slider; a cursor follows the player's layer (pf-depth, data-emit-depth).
const GUT = 150;
function drawChart(st) {
  const { box, svg, data, player } = st, W = box.clientWidth; if (!W) return;
  const H = 176, top = 14, bot = 136, La = data.sites.length, Y = v => bot - (bot - top) * Math.min(v, 1.04);
  const rng = player?.querySelector(".pf-range"), r0 = box.getBoundingClientRect(), k = r0.width / W || 1;
  let x0 = GUT + 50, x1 = W - 150;
  if (rng && rng.clientWidth) { const r = rng.getBoundingClientRect(); x0 = (r.left - r0.left) / k + 10; x1 = (r.right - r0.left) / k - 10; }
  const X = a => x0 + (x1 - x0) * a / (La - 1);
  st.geo = { X, Y, bot };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("width", W); svg.setAttribute("height", H);
  svg.replaceChildren(s("rect", { x: GUT, y: 0.5, width: W - GUT - 0.5, height: H - 1, rx: 8, class: "rs-box" }));
  svg.append(tx(0, top + 12, "rs-stage", "distance from"), tx(0, top + 34, "rs-stage", "Pythia-1b"),
    tx(0, top + 62, "rs-stage-sub lm-measure", "spectral projector"), tx(0, top + 80, "rs-stage-sub lm-measure", "distance"),
    tx(0, top + 124, "rs-stage-sub", "0 = same"));
  for (const v of [0, 0.5, 1]) svg.append(s("line", { x1: x0, x2: x1, y1: Y(v), y2: Y(v), class: v ? "rs-grid" : "rs-zero" }), tx(x0 - 10, Y(v) + 6, "rs-tick", String(v), "end"));
  svg.append(tx(x0, bot + 28, "rs-end", "input"), tx(x1, bot + 28, "rs-end", "output", "end"), tx((x0 + x1) / 2, bot + 28, "rs-end", "layer", "middle"));
  for (let a = 0; a < La; a++) svg.append(s("line", { x1: X(a), x2: X(a), y1: bot, y2: bot + 6, class: "rs-grid" }));
  const path = v => v.map((y, a) => `${a ? "L" : "M"}${X(a).toFixed(1)},${Y(y).toFixed(1)}`).join("");
  const sh = data.lines.find(l => l.id === "shuffled"), ol = data.lines.find(l => l.id === "olmo");
  if (sh) svg.append(s("path", { d: path(sh.proj), class: "rs-line rs-dash", style: "stroke: var(--mute)" }),
    tx(x0 + 8, Math.max(...sh.proj.slice(0, 6).map(Y)) + 19, "rs-lab rs-lab-q", "tokens shuffled"));
  if (ol) {
    svg.append(s("path", { d: path(ol.proj), class: "rs-line", style: `stroke: ${MODELS[1][2]}` }));
    const t = tx(x1 + 12, Y(ol.proj.at(-1)) + 6, "rs-lab", MODELS[1][1]); t.style.fill = MODELS[1][2]; svg.append(t);
  }
  svg.querySelectorAll(".rs-lab-q").forEach(t => { t.style.fill = "var(--mute)"; });
  svg.append(s("g", { class: "rs-cur" }));
  cursor(st);
}
function cursor(st) {
  const g = st.svg.querySelector(".rs-cur"), ol = st.data.lines.find(l => l.id === "olmo"); if (!g || !st.geo || !ol) return;
  const La = st.data.sites.length, a = Math.max(0, Math.min(La - 1, st.depth)), i = Math.min(La - 2, Math.floor(a)), t = a - i, x = st.geo.X(a), v = ol.proj;
  g.replaceChildren(s("line", { x1: x, x2: x, y1: 8, y2: st.geo.bot, class: "rs-cline" }),
    s("circle", { cx: x, cy: st.geo.Y(v[i] + (v[i + 1] - v[i]) * t), r: 5.5, class: "rs-dot", style: `fill: ${MODELS[1][2]}` }));
}
async function lmChart(body, figure) {
  const data = await fetch("assets/talk/lm_curves.json").then(r => r.json());
  const player = figure.closest("section")?.querySelector('.pfig[data-fig="player"]');
  const box = document.createElement("div"); box.className = "rs-chart lm-chart";
  const svg = s("svg", { class: "rs-svg", role: "img", "aria-label": `Line chart: spectral projector distance between Pythia-1b's and OLMo-1B's embeddings at each of ${data.sites.length} layers, and with OLMo's tokens shuffled.` });
  box.append(svg); body.replaceChildren(box);
  const st = { box, svg, data, player, depth: data.sites.length - 1, geo: null };
  const redraw = () => { const r = player?.querySelector(".pf-range"); if (r && r.value !== "") st.depth = +r.value; drawChart(st); };
  new ResizeObserver(redraw).observe(box);
  if (player) {
    player.addEventListener("pf-depth", e => { st.depth = e.detail.depth; cursor(st); });
    new ResizeObserver(redraw).observe(player);
  }
  redraw();
}

export const V2LM = { "lm-head": lmHead, "lm-chart": lmChart, "lm-point": lmPoint };
