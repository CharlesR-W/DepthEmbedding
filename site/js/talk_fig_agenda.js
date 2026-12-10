// Talk tab: research-agenda flowchart (slide t-agenda). Grey nodes: earlier ideas; coloured: active now.
// The chart reads left to right: every edge leaves the right side of a node and enters the left side of a later one.
// SLaTE (this talk) is the large node in the middle; edges into and out of it are drawn in the accent colour.
// To edit: change NODES (column, top y, words, link) and EDGES ([from, to, y at the source, y at the target,
// optional channel y for edges that must pass between rows]); all y values are in viewBox units.

// ---- the data -------------------------------------------------------------------------------------------------
const NODES = {
  spec:    { col: 0, y: 0,   active: false, lines: ["Spectral", "computation"], href: "https://charlesr-w.github.io/crw-blog/A-Spectral-Theory-of-Computation/" },
  entk:    { col: 0, y: 168, active: false, lines: ["eNTK and PCCA+", "for coarse-graining"], href: "https://charlesr-w.github.io/crw-blog/Coarse-Graining-the-Tangent-Kernel/" },
  power:   { col: 0, y: 318, active: false, lines: ["Power laws and", "discrete coding"], href: "https://charlesr-w.github.io/crw-blog/Power-Laws-for-Mechinterp/" },
  hebb:    { col: 1, y: 0,   active: true,  lines: ["Hebbian learning of", "graph Laplacians"] },
  modes:   { col: 1, y: 170, active: true,  lines: ["Coherent Modes"], href: "https://charlesr-w.github.io/crw-blog/Coherent-Modes/" },
  crit:    { col: 1, y: 430, active: false, lines: ["Critical periods and", "non-local flatness"] },
  plat:    { col: 2, y: 330, active: true,  lines: ["Plateaus and", "cells"] },
  slate:   { col: 3, y: 168, active: true,  here: true, lines: ["Supra-Laplacian", "Trajectory", "Embedding"], sub: "(SLaTE; this talk)", href: "https://charlesr-w.github.io/DepthEmbedding/" },
  neurons: { col: 4, y: 0,   active: true,  lines: ["Biological Neurons", "as Distributed", "Optimizers"], href: "https://charlesr-w.github.io/crw-blog/Neural-Circuits-as-Variational-Linear-Algebra/" },
  lm:      { col: 4, y: 189, active: true,  lines: ["LayerSpace", "TransformerModes", "TokenDepthEmbedding"], sub: "language models",
             lineHref: { 0: "https://charlesr-w.github.io/LayerSpace/" } },
};
const EDGES = [
  ["spec", "hebb", 36, 36], ["spec", "slate", 60, 196, 130], ["spec", "modes", 82, 188],
  ["entk", "modes", 218, 218],
  ["hebb", "neurons", 48, 48],
  ["modes", "slate", 203, 266],
  ["power", "plat", 348, 352], ["power", "crit", 384, 462], ["crit", "plat", 476, 396],
  ["plat", "slate", 374, 346],
  ["slate", "lm", 266, 266],
];

// ---- drawing --------------------------------------------------------------------------------------------------
const NS = "http://www.w3.org/2000/svg";
const s = (tag, attrs = {}, ...kids) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...kids); return e;
};
const W = 1480, H = 560, COLX = [0, 304, 608, 888, 1214], COLW = [242, 242, 218, 268, 266];
const PAD = 18, LH = 30, LHS = 28, LH_HERE = 38;
const lh = n => n.here ? LH_HERE : LH;
const boxH = n => 2 * PAD + lh(n) * n.lines.length + (n.sub ? LHS + (n.here ? 6 : 0) : 0) + (n.here ? 12 : 0);
const box = id => { const n = NODES[id]; return { x: COLX[n.col], y: n.y, w: COLW[n.col], h: boxH(n) }; };

function agenda(body) {
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", class: "tk-svg ta-svg",
    "aria-label": "Flowchart of research ideas, read left to right; arrows go from an idea to the ideas it led to. " +
      "In the centre: Supra-Laplacian Trajectory Embedding (SLaTE; this talk). Edges: " +
      EDGES.map(([a, b]) => `${NODES[a].lines.join(" ")} to ${NODES[b].lines.join(" ")}`).join("; ") + "." });
  const marker = (id, cls, k) => s("marker", { id, viewBox: "0 0 12 10", refX: 11, refY: 5, markerWidth: 6 * k, markerHeight: 5 * k,
    markerUnits: "strokeWidth", orient: "auto" }, s("path", { d: "M0,0 L12,5 L0,10 z", class: cls }));
  svg.append(s("defs", {}, marker("ta-a", "ta-head", 1.3), marker("ta-a-hot", "ta-head ta-head-hot", 1)));

  const eg = s("g");
  for (const [a, b, y1, y2, ch] of EDGES) {
    const A = box(a), B = box(b), x1 = A.x + A.w, x2 = B.x - 1;
    let d;
    if (ch == null) { const dx = (x2 - x1) * 0.5; d = `M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2},${y2}`; }
    else {   // drop into a channel in the first gap, run along it, rise out of it in the last gap
      const g1 = COLX[NODES[a].col + 1], g2 = COLX[NODES[b].col - 1] + COLW[NODES[b].col - 1];
      const m1 = (x1 + g1) / 2, m2 = (g2 + x2) / 2;
      d = `M${x1},${y1} C${m1},${y1} ${m1},${ch} ${g1},${ch} L${g2},${ch} C${m2},${ch} ${m2},${y2} ${x2},${y2}`;
    }
    const hot = a === "slate" || b === "slate";
    eg.append(s("path", { d, class: hot ? "ta-edge ta-edge-hot" : "ta-edge", "marker-end": `url(#${hot ? "ta-a-hot" : "ta-a"})` }));
  }
  svg.append(eg);

  for (const [id, n] of Object.entries(NODES)) {
    const b = box(id), g = s("g", { class: `ta-node ${n.active ? "ta-on" : "ta-off"}${n.here ? " ta-here" : ""}` });
    g.append(s("rect", { x: b.x, y: b.y, width: b.w, height: b.h, rx: 14 }));
    const L = lh(n), textH = L * n.lines.length + (n.sub ? LHS + (n.here ? 6 : 0) : 0);
    const top = b.y + (b.h - textH) / 2, cx = b.x + b.w / 2;
    n.lines.forEach((ln, k) => {
      const t = s("text", { x: cx, y: top + L * (k + 0.74), "text-anchor": "middle", class: "ta-t" }, ln);
      const url = n.lineHref?.[k];
      if (url) {
        t.append(s("tspan", { class: "ta-go", dx: 8 }, "↗"));
        const a = s("a", { href: url, target: "_blank", rel: "noopener", class: "ta-link" }, t);
        a.append(s("title", {}, "Open in a new tab"));
        g.append(a);
      } else g.append(t);
    });
    if (n.sub) g.append(s("text", { x: cx, y: top + L * n.lines.length + (n.here ? 6 : 0) + LHS * 0.74, "text-anchor": "middle", class: "ta-s" }, n.sub));
    if (n.href) {
      g.append(s("text", { x: b.x + b.w - 12, y: b.y + 24, "text-anchor": "end", class: "ta-go", "aria-hidden": "true" }, "↗"));
      const a = s("a", { href: n.href, target: "_blank", rel: "noopener", class: "ta-link" }, g);
      a.append(s("title", {}, "Open in a new tab"));
      svg.append(a);
    } else svg.append(g);
  }

  // key
  const kx = W, ky = H - 16, kg = s("g", { class: "ta-key" });
  kg.append(s("rect", { x: kx - 316, y: ky - 20, width: 26, height: 24, rx: 6, class: "ta-sw ta-sw-off" }), s("text", { x: kx - 282, y: ky, class: "ta-s" }, "earlier"));
  kg.append(s("rect", { x: kx - 176, y: ky - 20, width: 26, height: 24, rx: 6, class: "ta-sw ta-sw-on" }), s("text", { x: kx - 142, y: ky, class: "ta-s" }, "active now"));
  svg.append(kg);
  body.replaceChildren(svg);
}

export const AGENDA = { agenda };
