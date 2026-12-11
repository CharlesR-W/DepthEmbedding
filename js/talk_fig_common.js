// Talk tab: the shared visual language. Every talk figure that draws a network, a point cloud or a class colour
// takes it from here, so that the audience learns each convention once.
//   network   = a residual stream (one horizontal arrow) with grey blocks hanging off it: stream()
//   one dot   = one image (its activation at some layer); dot colour = class: cls(c), classes 0..9 (CIFAR-10)
//   accent    = the thing the slide is about (the layer being read, image i)
//   blue/red  = negative/positive value of an eigenvector: SIGN.neg / SIGN.pos (never used for classes in the same panel)

const NS = "http://www.w3.org/2000/svg";
export const s = (tag, attrs = {}, ...kids) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...kids); return e;
};
export const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
export const rng = seed => () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
// SVG text; "_{…}" and "^{…}" in str become sub- and superscripts
export function tx(x, y, cls, str, anchor) {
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
export const marker = (svg, id, fill = "var(--fg)") => svg.append(s("defs", {}, s("marker", { id, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, s("path", { d: "M0,0 L10,5 L0,10 z", fill }))));

export const cls = c => `var(--c-class-${((c % 10) + 10) % 10})`;
export const SIGN = { neg: "#4a8fe0", pos: "#e0564a" };
export const CLASS_NOTE = "colour = class";

// The network, drawn the same way on every slide: a residual stream with `blocks` grey blocks.
//   x, y, w : left end, stream height and length of the stream (user units of the caller's viewBox)
//   bw, bh  : block size; the blocks sit above the stream, each joined to it by a read tap and a write tap
//   read    : sites to mark with an accent dot. Site k is the point on the stream after block k (0 = before block 1)
//   dim     : draw everything muted (for a corner thumbnail)
//   labels  : { input, output } optional words at the two ends
//   residual: false draws a network with no residual stream: the blocks sit on the line, chained in series (no bypass)
// Returns { site: k => x of site k, block: k => centre x of block k (1-based), top: y of the blocks' top edge, y }.
export function stream(svg, { x, y, w, blocks = 6, bw, bh = 26, read = [], dim = false, labels = {}, id = "tg-ar", residual = true }) {
  // Drawn as columns of small nodes joined by hairlines (the talk's one picture of a network). Column k sits at
  // site k (0 = the input side, k = after block k), so `read` lights whole columns. `bw`, `id`, `residual` are
  // accepted for the older callers and no longer change the drawing.
  const g = s("g", { class: "v2-net tg-net" + (dim ? " v2-dim" : "") });
  const gap = w / (blocks + 1), lift = bh * 0.55 + 6, h = Math.min(bh * 1.5, gap * 1.6), R = Math.max(1.8, Math.min(4.5, h * 0.14, gap * 0.18));
  const block = k => x + gap * k, site = k => x + gap * (k + 0.5), ny = j => y + (j - 1) * h / 2;
  for (let k = 0; k < blocks; k++) for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++)
    g.append(s("line", { x1: site(k), y1: ny(i), x2: site(k + 1), y2: ny(j), class: "v2-net-e" }));
  for (let k = 0; k <= blocks; k++) for (let j = 0; j < 3; j++)
    g.append(s("circle", { cx: site(k), cy: ny(j), r: R, class: "v2-net-n" + (read.includes(k) ? " on" : "") }));
  if (labels.input) g.append(tx(site(0) - R - 10, y + 6, "tg-lab", labels.input, "end"));
  if (labels.output) g.append(tx(site(blocks) + R + 10, y + 6, "tg-lab", labels.output));
  svg.append(g);
  return { site, block, top: y - Math.max(lift + bh, h / 2 + 6), y, g };
}
