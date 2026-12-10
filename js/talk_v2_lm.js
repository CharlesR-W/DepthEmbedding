// Talk tab, round 6: the language-model slides (two slides, in this order).
//   lm-point  (t-lm-ext)  "What About Transformer Language Models (LMs)?": vision classifier at the left (probe image cut into
//                         patches -> ViT-B with its CLS token in orange -> "horse"; the CLS token gives one point per layer;
//                         the CLS caveat under it) | vertical divider | "Problems with this method for transformer LMs" at the
//                         right: 1 different length sequences cannot be compared (prompts of 3 and 5 tokens, a vector
//                         h^(token i) under each token); 2 how to use earlier tokens' activations? (a causal transformer;
//                         at every block the last token attends to the earlier ones). One slow cycle() pass draws the ViT's
//                         points, then the attention arrows block by block.
//   lm-head   (t-lm)      header over the real two-model player: the probe set (8 texts, 2,048 tokens, colour = text)
//                         flows into two causal transformers, Pythia-1b and OLMo-1B, each above its own panel;
//                         "one dot = one token at one layer" small at the right.
// What the current version does (site/primer/lm_view.py, TransformerModes): 256 positions from each of 8 texts (2,048 tokens),
// residual stream at 17 layers from a causal pass over each whole text; per-layer 15-NN cosine graph over the tokens as an
// unordered bag; each token tied to itself at the next layer; no edges between positions. Nothing here contradicts that.
import { s, tx, cls, transformer, cycle } from "./talk_v2_common.js";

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
const clamp01 = v => Math.max(0, Math.min(1, v));
function crop(g, x, y, z, [cx, cy, cz] = [192, 128, 32]) {      // a square crop of the horse thumbnail
  g.append(s("svg", { x, y, width: z, height: z, viewBox: `${cx} ${cy} ${cz} ${cz}`, preserveAspectRatio: "none", style: "overflow:hidden" },
    s("image", { href: THUMBS, x: 0, y: 0, width: 256, height: 160, preserveAspectRatio: "none" })));
}

// A causal transformer glyph: rows = token positions (top = first), columns = layers. Node (i, k) is fed by nodes (j <= i, k-1).

// ------------------------------------------------------------------ t-lm-ext: What About Transformer LMs?
// 0 the vision classifier: probe image -> patches + CLS -> ViT-B -> "horse"; CLS gives one point per layer (drawn above it)
function vision(g, { x, y, w, blocks = 6, z = 84, head = true, ox = 30, labAbove = false }) {
  if (head) g.append(tx(x, y + 22, "lm-col", "Vision classifier"));
  const T0 = 5, gap = 19, cy = y + 128;                          // CLS + 4 patches; cy = centre of the streams
  crop(g, x + ox, cy - z / 2, z);
  g.append(s("rect", { x: x + ox, y: cy - z / 2, width: z, height: z, class: "lm-tframe" }));
  g.append(s("path", { d: `M${x + ox + z / 2},${cy - z / 2} V${cy + z / 2} M${x + ox},${cy} H${x + ox + z}`, class: "lm-grid" }));
  g.append(arrow(x + ox + z + 8, cy, x + ox + z + 40, cy));
  const tx0 = x + ox + z + 54, tz = 16, nx = tx0 + tz + 26;
  const T = transformer(g, { x: nx, y: cy, w, blocks, tokens: T0, gap, kind: "vit" });
  [[192, 128], [208, 128], [192, 144], [208, 144]].forEach(([a, b], j) => {   // the four patches, one per stream
    crop(g, tx0, T.stream(j + 1) - tz / 2, tz, [a, b, 16]);
    g.append(s("rect", { x: tx0, y: T.stream(j + 1) - tz / 2, width: tz, height: tz, class: "lm-tframe" }));
  });
  g.append(tx(tx0 + tz, T.stream(0) + 6, "lm-cls", "CLS", "end"));
  g.append(tx(nx + w / 2, T.bottom + 28, "lm-name", "ViT-B", "middle"));
  // the label out of the class token
  const ax = T.right + 14, oy = T.stream(0);
  const out = s("g", {}, arrow(ax, oy, ax + 46, oy), tx(ax + 58, oy + 7, "lm-out", "horse")); g.append(out);
  // one point per layer: the class token after each block (plus the input), raised above the streams
  const p = w / blocks, PX = [nx - 2, ...Array.from({ length: blocks }, (_, k) => T.block(k) + p * 0.42)];
  const wig = [4, -6, 6, -3, 8, -5, 2], py = T.top - 46, PY = PX.map((_, k) => py + wig[k % wig.length]);
  const drops = PX.map((px, k) => { const d = s("line", { x1: px, y1: oy - 6, x2: px, y2: PY[k] + 9, class: "lm-drop" }); g.append(d); return d; });
  const segs = PX.slice(1).map((px, k) => { const e = s("line", { x1: PX[k], y1: PY[k], x2: px, y2: PY[k + 1], class: "lm-traj" }); g.append(e); return e; });
  const pts = PX.map((px, k) => { const c = s("circle", { cx: px, cy: PY[k], r: 7, fill: cls(7), class: "lm-pt" }); g.append(c); return c; });
  const lab = labAbove ? tx((PX[0] + PX.at(-1)) / 2, py - 22, "lm-sub", "one point per layer", "middle") : tx(PX.at(-1) + 18, py + 6, "lm-sub", "one point per layer"); g.append(lab);
  const pulse = s("circle", { r: 5.5, cy: oy, class: "lm-pulse" }); g.append(pulse);
  const x0 = T.left - 4, x1 = T.right + 4;
  return {
    bottom: T.bottom + 34,
    frame(u) {                                                   // u in [0,1]: the image runs through, the points appear
      const px = x0 + (x1 - x0) * u;
      pulse.setAttribute("cx", px); pulse.style.opacity = u > 0 && u < 1 ? 1 : 0;
      PX.forEach((X, k) => { const o = clamp01((px - X) / 18 + 1); pts[k].style.opacity = drops[k].style.opacity = o; if (k) segs[k - 1].style.opacity = o; });
      lab.style.opacity = out.style.opacity = clamp01((u - 0.9) / 0.1);
    },
  };
}

// 1 different length sequences cannot be compared: two prompts (3 and 5 tokens), a column vector h^(token i) under each token
function vecGlyph(g, cx, y, seed) {                               // a small column vector: 4 cells, shaded like entries
  const w = 13, h = 9, sh = [0.85, 0.35, 0.6, 0.2, 0.75, 0.45, 0.3, 0.9];
  g.append(s("rect", { x: cx - w / 2 - 2, y: y - 2, width: w + 4, height: 4 * h + 4, rx: 2, class: "lm-vecbox" }));
  for (let i = 0; i < 4; i++) g.append(s("rect", { x: cx - w / 2, y: y + i * h, width: w, height: h - 1.5, class: "lm-vec", "fill-opacity": sh[(seed * 3 + i) % sh.length] }));
}
function prompt(g, x, y, words, seg) {
  words.forEach((w, i) => {
    const cx = x + i * seg + (seg - 10) / 2;
    g.append(s("rect", { x: x + i * seg, y, width: seg - 10, height: 30, rx: 4, class: "lm-seg" }));
    g.append(tx(cx, y + 21, "lm-word xs", w, "middle"));
    g.append(s("line", { x1: cx, y1: y + 33, x2: cx, y2: y + 41, class: "lm-tick" }));
    vecGlyph(g, cx, y + 44, i + words.length);
    g.append(tx(cx, y + 104, "lm-h", `h^{(token ${i + 1})}`, "middle"));
  });
  return y + 112;
}
function head(g, x, y, n, title) {
  g.append(tx(x, y, "lm-pnum", String(n)), tx(x + 26, y, "lm-ph", title));
}
function lengthProblem(g, { x, y }) {
  head(g, x, y, 1, "Different length sequences cannot be compared");
  const seg = 84, bx = x + 26;
  const y1 = prompt(g, bx, y + 22, ["The", "cat", "sat"], seg);
  prompt(g, bx, y1 + 10, ["The", "dog", "sat", "on", "it"], seg);
}

// 2 how to use earlier tokens' activations? a causal transformer; at every block the last token attends to the earlier ones
function attnProblem(g, { x, y, w = 420 }) {
  head(g, x, y, 2, "How to use earlier tokens’ activations?");
  const words = ["The", "cat", "sat", "on"], i = words.length - 1, blocks = 4, gap = 30;
  const nx = x + 100, cy = y + 92;
  const T = transformer(g, { x: nx, y: cy, w, blocks, tokens: words.length, gap, kind: "lm" });
  words.forEach((wd, j) => g.append(word(nx - 16, T.stream(j) + 6, wd, "lm-word sm" + (j === i ? " on" : ""))));
  const p = w / blocks, K = [];
  for (let k = 0; k < blocks; k++) {
    const cx = T.block(k), aL = cx - p * 0.28, aR = aL + Math.max(4, p * 0.22), set = [];
    for (let j = 0; j < i; j++) {
      const d = `M${aL - 22},${T.stream(j)} C${aL + 2},${T.stream(j)} ${aR - 10},${T.stream(i)} ${aR + 4},${T.stream(i)}`;
      const e = s("path", { d, class: "lm-kv", pathLength: 1, "marker-end": "url(#lm-aho)" }); g.append(e); set.push(e);
    }
    K.push(set);
  }
  const lab = tx(nx + w / 2, T.bottom + 34, "lm-kv-lab", "attention to earlier tokens, at every layer", "middle"); g.append(lab);
  return {
    bottom: T.bottom + 44,
    frame(u) {                                                   // block by block, the arrows draw in
      K.forEach((set, k) => { const v = clamp01(u * blocks - k); for (const e of set) { e.style.strokeDashoffset = 1 - v; e.style.opacity = v > 0 ? 1 : 0; e.setAttribute("marker-end", v >= 1 ? "url(#lm-aho)" : ""); } });
      lab.style.opacity = clamp01(u * blocks);
    },
  };
}

// the CLS caveat, next to the ViT: two short lines, "CLS" in the accent colour
function clsNote(g, x, y) {
  const t1 = s("text", { x, y, class: "lm-clsnote" }, s("tspan", { class: "lm-clsw" }, "CLS"), s("tspan", {}, ": the token all patches write to;"));
  const t2 = s("text", { x, y: y + 26, class: "lm-clsnote" }, "we use only its activations");
  g.append(t1, t2);
}

function lmPoint(body) {
  const W = 1240, H = 560, dx = 556, rx = dx + 36;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "lm-svg lm-what", role: "img", "aria-label": "A vision classifier (ViT-B) gives one point per layer through its CLS token. Problems with this method for transformer LMs: different length sequences cannot be compared (one prompt gives three vectors, another five), and how to use the earlier tokens' activations, which attention reads at every layer." });
  defs(svg);
  const g = s("g"); svg.append(g);
  // left: the vision classifier
  g.append(tx(0, 30, "lm-side", "Vision classifier"), s("line", { x1: 0, y1: 46, x2: 250, y2: 46, class: "lm-sidebar" }));
  const V = vision(g, { x: 0, y: 196, w: 230, blocks: 4, z: 72, ox: 0, labAbove: true, head: false });
  clsNote(g, 0, V.bottom + 34);
  // divider
  g.append(s("line", { x1: dx, y1: 0, x2: dx, y2: H, class: "lm-divline" }));
  // right: the problems
  g.append(tx(rx, 30, "lm-side lm-prob", "Problems with this method for transformer LMs"), s("line", { x1: rx, y1: 46, x2: W, y2: 46, class: "lm-sidebar lm-prob" }));
  lengthProblem(g, { x: rx, y: 94 });
  const S = attnProblem(g, { x: rx, y: 392, w: 420 });
  body.replaceChildren(svg);
  // one slow pass: the ViT's points, then the attention arrows block by block; rest on the full picture
  cycle(svg, u => { V.frame(clamp01(u / 0.45)); S.frame(clamp01((u - 0.5) / 0.5)); }, { dur: 9, hold: 6, lead: 1 });
}

// ------------------------------------------------------------------ t-lm: the probe set -> two transformers -> one dot
function lmHead(body, figure) {
  const W = 1240, H = 176, svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "lm-svg lm-headsvg", role: "img", "aria-label": "The probe set, 8 texts and 2,048 tokens, goes through two language models, Pythia-1b and OLMo-1B; one dot is one token at one layer" });
  defs(svg);
  // 1 the probe set: one box, colour = which text, grouped by kind
  const bx = 120, bw = 1000, by = 4, bh = 56;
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
  // 2 two causal transformers, each centred over its own panel (panels: two columns, 64 px apart)
  const pw = (W - 64) / 2, gw = 270, gy = 128;
  [["Pythia-1b", pw / 2], ["OLMo-1B", W - pw / 2]].forEach(([name, c]) => {
    const gx = c - gw / 2 + 40;
    const T = transformer(svg, { x: gx, y: gy, w: gw, blocks: 6, tokens: 4, gap: 11, kind: "lm" });
    svg.append(tx(gx - 22, gy + 8, "lm-mname", name, "end"));
    svg.append(s("path", { d: `M${gx - 6},${by + bh + 2} V${T.top - 8}`, class: "lm-arrow", "marker-end": "url(#lm-ah)" }));
  });
  // 3 what a dot is
  svg.append(s("circle", { cx: W - 270, cy: H - 8, r: 5.5, class: "lm-dot" }));
  svg.append(tx(W, H - 2, "lm-dotnote", "one dot = one token at one layer", "end"));
  body.replaceChildren(svg);
  void figure;
}

export const V2LM = { "lm-head": lmHead, "lm-point": lmPoint };
