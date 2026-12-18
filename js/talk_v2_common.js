// Talk tab, second pass: the one picture of a network used by every new figure, and re-exports of the shared helpers.
//   net(svg, opts) draws columns of small nodes with hairlines between neighbouring columns (one column = one layer).
//   A dot is one input, dot colour = class (cls(c)); orange (--accent) only for the thing pointed at;
//   blue/red (SIGN) only for eigenvector values; structure in greys.
export { s, el, rng, tx, marker, cls, SIGN } from "./talk_fig_common.js";
import { s, tx } from "./talk_fig_common.js";

//   x, y, w  : left end, centre height and length (user units of the caller's viewBox)
//   h        : height of the tallest column;  layers: number of columns;  nodes: nodes per column (number or array;
//              default [3, 4, ..., 4, 2]).  Each node carries data-k = its column, for lighting a layer.
//   on       : layer indices (0-based) drawn in the accent colour;  dim: everything muted (for a thumbnail)
//   r        : node radius;  labels: { input, output } optional words at the two ends
// Returns { g, layer: k => x of column k, top, bottom, y }.
export function net(svg, { x, y, w, h = 44, layers = 6, nodes, on = [], dim = false, r, labels = {} }) {
  const g = s("g", { class: "v2-net" + (dim ? " v2-dim" : "") });
  // default: a wider middle and narrower ends (input 3, hidden 4, output 2), so the picture reads as a network
  nodes ??= layers < 3 ? 3 : Array.from({ length: layers }, (_, k) => k === 0 ? 3 : k === layers - 1 ? 2 : 4);
  const n = k => Array.isArray(nodes) ? nodes[k % nodes.length] : nodes, nmax = Math.max(...Array.from({ length: layers }, (_, k) => n(k)));
  const step = nmax > 1 ? h / (nmax - 1) : 0, R = r ?? Math.max(2.2, Math.min(5, step * 0.3 || 4));
  const layer = k => layers === 1 ? x + w / 2 : x + w * k / (layers - 1);
  const ny = (k, j) => y + (j - (n(k) - 1) / 2) * step;
  for (let k = 0; k < layers - 1; k++) for (let i = 0; i < n(k); i++) for (let j = 0; j < n(k + 1); j++)
    g.append(s("line", { x1: layer(k), y1: ny(k, i), x2: layer(k + 1), y2: ny(k + 1, j), class: "v2-net-e" }));
  for (let k = 0; k < layers; k++) for (let j = 0; j < n(k); j++)
    g.append(s("circle", { cx: layer(k), cy: ny(k, j), r: R, class: "v2-net-n" + (on.includes(k) ? " on" : ""), "data-k": k }));
  if (labels.input) g.append(tx(x - R - 10, y + 5, "v2-net-lab", labels.input, "end"));
  if (labels.output) g.append(tx(x + w + R + 10, y + 5, "v2-net-lab", labels.output));
  svg.append(g);
  return { g, layer, top: y - h / 2, bottom: y + h / 2, y };
}

// ---- Round 6 (9 Dec, evening): one picture per kind of network, all running left to right. ----
// Signatures are fixed (every figure file calls them); the frame designer may refine how they are drawn.
//
// resnet: the residual stream is a horizontal line at height y; every block is a rectangle sitting above the line,
//   joined to it by a branch-off and a merge-back hairline. Rectangle height follows the stage's channel width; the
//   number of rectangles follows depth (in proportion, not necessarily the true count).
//   stages : [[blocks, relWidth], ...]   e.g. ResNet-20 [[3,1],[3,2],[3,4]], ResNet-56 [[9,1],[9,2],[9,4]]
//   skip:false draws a plain chain (VGG): rectangles in series on the line, no stream running past them.
//   on: block indices in the accent colour; label: name written at the left end (e.g. "ResNet-20").
//   mini: the small form, one rectangle per stage (at most four) along the same length, so a glyph about 100 px wide
//   reads as a network and not a bar chart; by default it is used when blocks would be narrower than 5.5 units.
// Returns { g, block: k => x of block k's centre, n, left, right, top, bottom, y }.
export function resnet(svg, { x, y, w, stages = [[3, 1], [3, 2], [3, 4]], h = 26, skip = true, on = [], dim = false, label, pitch, mini }) {
  const g = s("g", { class: "v2-net v2-res" + (dim ? " v2-dim" : "") });
  const blocks = stages.flatMap(([n, rel]) => Array.from({ length: n }, () => rel)), n = blocks.length, relMax = Math.max(...blocks);
  const p = pitch ?? w / n, W = p * n, bw = Math.max(3, p * 0.56), block = k => x + p * (k + 0.5);
  if (mini ?? p < 5.5) {
    // stages of equal width merged, then the last ones merged until at most four groups remain
    let grp = []; stages.forEach(([nb, rel]) => { const l = grp.at(-1); if (l && l[1] === rel) l[0] += nb; else grp.push([nb, rel]); });
    while (grp.length > 4) { const b = grp.pop(); grp.at(-1)[0] += b[0]; grp.at(-1)[1] = Math.max(grp.at(-1)[1], b[1]); }
    const gap = Math.max(3, Math.min(8, W * 0.06));
    if (skip) g.append(s("line", { x1: x - 6, y1: y, x2: x + W + 6, y2: y, class: "v2-net-s" }));
    let k0 = 0, prevR = null;
    grp.forEach(([nb, rel]) => {
      const l = x + p * k0 + gap / 2, r = x + p * (k0 + nb) - gap / 2, bh = Math.max(6, h * Math.sqrt(rel / relMax));
      const lit = on.some(k => k >= k0 && k < k0 + nb), c = "v2-net-b" + (lit ? " on" : "");
      if (skip) {
        const top = y - 6 - bh, lx = Math.min(4, (r - l) * 0.2);
        g.append(s("path", { d: `M${l + lx},${y} V${top + bh} M${r - lx},${top + bh} V${y}`, class: "v2-net-leg" }));
        g.append(s("rect", { x: l, y: top, width: r - l, height: bh, rx: 2, class: c }));
      } else {
        if (prevR != null) g.append(s("line", { x1: prevR, y1: y, x2: l, y2: y, class: "v2-net-s" }));
        g.append(s("rect", { x: l, y: y - bh / 2, width: r - l, height: bh, rx: 2, class: c }));
      }
      prevR = r; k0 += nb;
    });
    if (label) g.append(tx(x - 12, y + 5, "v2-net-lab", label, "end"));
    svg.append(g);
    return { g, block, n, left: x, right: x + W, top: y - 6 - h, bottom: y + (skip ? 2 : h / 2), y };
  }
  if (skip) g.append(s("line", { x1: x - 8, y1: y, x2: x + W + 8, y2: y, class: "v2-net-s" }));
  blocks.forEach((rel, k) => {
    const bh = Math.max(5, h * Math.sqrt(rel / relMax)), cx = block(k), c = "v2-net-b" + (on.includes(k) ? " on" : "");
    if (skip) {
      const top = y - 7 - bh;
      const lx = Math.max(0.8, bw * 0.28);                    // two short legs: the block reads from the stream and writes back to it
      g.append(s("path", { d: `M${cx - lx},${y} V${top + bh} M${cx + lx},${top + bh} V${y}`, class: "v2-net-leg" }));
      g.append(s("rect", { x: cx - bw / 2, y: top, width: bw, height: bh, rx: 1.5, class: c }));
    } else {
      if (k) g.append(s("line", { x1: block(k - 1) + bw / 2, y1: y, x2: cx - bw / 2, y2: y, class: "v2-net-s" }));
      g.append(s("rect", { x: cx - bw / 2, y: y - bh / 2, width: bw, height: bh, rx: 1.5, class: c }));
    }
  });
  if (label) g.append(tx(x - 14, y + 5, "v2-net-lab", label, "end"));
  svg.append(g);
  return { g, block, n, left: x, right: x + W, top: y - 7 - h, bottom: y + (skip ? 2 : h / 2), y };
}

// transformer: `tokens` parallel residual streams (one per token position, top to bottom); each block is a tall
//   attention rectangle spanning all streams followed by one small MLP rectangle per stream.
//   kind "lm": causal (a faint triangle in the attention box); kind "vit": the first stream is the class token (CLS).
//   words: optional token strings written at the left end of the streams.
//   mini: the small form, the streams and at most four plain blocks spanning them (no attention/MLP split); by default
//   used when the glyph is narrower than 120 units.
// Returns { g, block: k => x of block k's centre, stream: j => y of stream j, n, left, right, top, bottom }.
export function transformer(svg, { x, y, w, blocks = 4, tokens = 3, gap = 12, kind = "lm", on = [], dim = false, label, words, mini }) {
  const g = s("g", { class: "v2-net v2-tf v2-tf-" + kind + (dim ? " v2-dim" : "") });
  const p = w / blocks, block = k => x + p * (k + 0.5), stream = j => y + (j - (tokens - 1) / 2) * gap, top = stream(0) - 5, H = stream(tokens - 1) + 5 - top;
  for (let j = 0; j < tokens; j++) {
    g.append(s("line", { x1: x - 6, y1: stream(j), x2: x + w + 6, y2: stream(j), class: "v2-net-s" + (kind === "vit" && j === 0 ? " cls" : "") }));
    if (words?.[j]) g.append(tx(x - 12, stream(j) + 4, "v2-net-tok", words[j], "end"));
  }
  if (mini ?? w < 120) {
    const m = Math.min(4, blocks), q = w / m, bw = Math.max(6, q * 0.42);
    for (let i = 0; i < m; i++) {
      const lit = on.some(k => Math.floor(k * m / blocks) === i);
      g.append(s("rect", { x: x + q * (i + 0.5) - bw / 2, y: top - 1, width: bw, height: H + 2, rx: 2, class: "v2-net-b" + (lit ? " on" : "") }));
    }
    if (label) g.append(tx(x, top - 8, "v2-net-lab", label));
    svg.append(g);
    return { g, block, stream, n: blocks, left: x, right: x + w, top, bottom: top + H };
  }
  for (let k = 0; k < blocks; k++) {
    const cx = block(k), aw = Math.max(4, p * 0.22), c = on.includes(k) ? " on" : "";
    g.append(s("rect", { x: cx - p * 0.28, y: top, width: aw, height: H, rx: 1.5, class: "v2-net-b att" + c }));
    for (let j = 0; j < tokens; j++) g.append(s("rect", { x: cx + p * 0.06, y: stream(j) - 3.5, width: aw, height: 7, rx: 1.5, class: "v2-net-b mlp" + c }));
  }
  if (label) g.append(tx(x, top - 8, "v2-net-lab", label));
  svg.append(g);
  return { g, block, stream, n: blocks, left: x, right: x + w, top, bottom: top + H };
}

// cycle: the timing every drawn (non-data) animation uses. One slow pass, a long hold on the final state, repeat.
//   frame(u) is called with u in [0,1] (already eased); it runs only while `host` is on screen.
//   dur: seconds for one pass; hold: seconds resting at u = 1; lead: seconds resting at u = 0 before each pass.
//   repeats: passes played back to back before a long rest (`rest` seconds), e.g. { repeats: 3, hold: 1.5, rest: 8 }.
// Returns { stop(), restart() }. With prefers-reduced-motion it draws the final state once.
export function cycle(host, frame, { dur = 7, hold = 6, lead = 1, repeats = 1, rest } = {}) {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { frame(1); return { stop() {}, restart() {} }; }
  const ease = u => u < 0.5 ? 2 * u * u : 1 - 2 * (1 - u) * (1 - u), one = lead + dur + hold, total = one * repeats + (rest ?? 0);
  let clock = 0, last = null, vis = false, raf = 0;
  const tick = now => {
    if (vis) { if (last != null) clock = (clock + Math.min(0.1, (now - last) / 1000)) % total; last = now;
      const t = clock >= one * repeats ? one : clock % one; frame(ease(Math.max(0, Math.min(1, (t - lead) / dur)))); } else last = null;
    raf = requestAnimationFrame(tick);
  };
  new IntersectionObserver(es => es.forEach(e => vis = e.isIntersecting)).observe(host);
  frame(0); raf = requestAnimationFrame(tick);
  return { stop() { cancelAnimationFrame(raf); }, restart() { clock = 0; } };
}
