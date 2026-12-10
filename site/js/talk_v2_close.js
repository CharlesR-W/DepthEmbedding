// Talk tab, closing slides.
//   agenda2    (t-agenda) the research ideas on a quiet time axis: early ideas one after another on the left, plateaus
//              and cells as a long bar, the recent burst on the right; SLaTE in the accent colour, with the
//              directions it opens drawn as open arrows (no boxes). Same nodes and edges as talk_fig_agenda.js.
//   summary2   (t-end) the four method pictograms (Graph, Embed, Couple, Cluster), then the results as boxed "A ≈ B ≠ C"
//              sentences of small real embeddings (the same 2,000 CIFAR-10 probe images, last block), each with what was
//              varied drawn above it (the network; the dataset + network; the objective + network). A fourth group,
//              "through training" (SEBA sets at a middle and the last block, training running downward), appears when
//              assets/talk/sets/train_sets.json (or train_sets_b9_lin_k16.json + the b5 file) exists, unless data-slots="3".
//   future     (t-future) two sketches of choosing the probe set to ask one question: animals only, for a ResNet
//              (left); aligned / unaligned rollouts of a language model, two overlapping clouds apart above / below (right). The list of further directions is plain HTML in talk.html
//              and becomes the third, smaller column.
//   leave-up   (t-final) one strip through the talk's five parts: problem → cells → the method → a real result
//              (looping player) → the agenda in miniature; links underneath.
import { s, el, tx, rng, cls, net, resnet, transformer, cycle } from "./talk_v2_common.js";
import { picto } from "./talk_v2_frame.js";

const STEP = ["Graph", "Embed", "Couple", "Cluster"];   // the four method steps; pictograms from picto(1..4) in talk_v2_frame.js
const BLOG = "https://charlesr-w.github.io/crw-blog/";

// ------------------------------------------------------------------ the agenda
// x, y: top-left of each box (viewBox units; x is time, roughly). bar: right end of a long single-line bar.
const AG = {
  spec:    { x: 0,    y: 20,  era: 0, lines: ["Spectral", "computation"], href: BLOG + "A-Spectral-Theory-of-Computation/" },
  entk:    { x: 120,  y: 150, era: 0, lines: ["eNTK and PCCA+", "for coarse-graining"], href: BLOG + "Coarse-Graining-the-Tangent-Kernel/" },
  power:   { x: 240,  y: 280, era: 0, lines: ["Power laws and", "discrete coding"], href: BLOG + "Power-Laws-for-Mechinterp/" },
  crit:    { x: 360,  y: 410, era: 0, lines: ["Critical periods and", "non-local flatness"] },
  plat:    { x: 520,  y: 552, era: 1, bar: 1080, lines: ["Plateaus and cells"] },
  modes:   { x: 1110, y: 150, era: 2, lines: ["Coherent Modes"], href: BLOG + "Coherent-Modes/" },
  slate:   { x: 1160, y: 298, era: 2, here: true, lines: ["Supra-Laplacian", "Trajectory", "Embedding"], sub: "SLaTE · this talk", href: "https://charlesr-w.github.io/DepthEmbedding/" },
  hebb:    { x: 1370, y: 20,  era: 2, lines: ["Hebbian learning of", "graph Laplacians"] },
  neurons: { x: 1440, y: 138, era: 2, lines: ["Biological neurons", "as distributed", "optimizers"], href: BLOG + "Neural-Circuits-as-Variational-Linear-Algebra/" },
};
// what SLaTE opens: directions, not projects (open arrows, italic, no box)
const DIRS = ["language models", "a space of layers"];
const RECENT_X = 1095;                                       // where "the last two months" begins on the axis

async function agendaDraw(body, { mini = false } = {}) {
  const k = mini ? 0.5 : 1;                                  // the miniature is squeezed in time (x) only
  const svg = s("svg", { class: "tcl-ag" + (mini ? " tcl-ag-mini" : ""), role: "img",
    "aria-label": "Research ideas on a time axis, earliest on the left. Spectral computation; then eNTK and PCCA+ for coarse-graining, " +
      "power laws and discrete coding, critical periods and non-local flatness, each a little later; plateaus and cells, a long line of work; " +
      "then, in the last two months: Coherent Modes, Supra-Laplacian Trajectory Embedding (this talk), Hebbian learning of graph Laplacians, " +
      "biological neurons as distributed optimizers. From SLaTE, open directions: " + DIRS.join(", ") + "." });
  body.replaceChildren(svg);
  await document.fonts?.ready;
  const defs = s("defs");
  const head = (id, c) => defs.append(s("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6.5, markerHeight: 6.5, markerUnits: "strokeWidth", orient: "auto" }, s("path", { d: "M0,0 L10,5 L0,10 z", class: c })));
  const uid = mini ? "m" : "f";
  head(`tcl-h-${uid}`, "tcl-ah"); head(`tcl-hh-${uid}`, "tcl-ah tcl-ah-hot"); head(`tcl-hd-${uid}`, "tcl-ah tcl-ah-dir");
  svg.append(defs);
  const edges = s("g"), nodes = s("g");
  svg.append(edges, nodes);

  // boxes, sized to their words
  const B = {};
  for (const [id, n] of Object.entries(AG)) {
    const here = !!n.here, LH = here ? 40 : 33, PX = here ? 24 : 18, PY = here ? 18 : 15;
    const g = s("g", { class: `tcl-n tcl-e${n.era}${here ? " tcl-here" : ""}` });
    const tg = s("g");
    n.lines.forEach((ln, k) => tg.append(s("text", { x: 0, y: k * LH, class: "tcl-nt" }, ln)));
    if (n.sub) tg.append(s("text", { x: 0, y: n.lines.length * LH + 2, class: "tcl-ns" }, n.sub));
    nodes.append(g); g.append(tg);
    const bb = tg.getBBox();
    const go = n.href && !mini ? 22 : 0;
    const X = n.x * k, w = Math.round((n.bar ? n.bar - n.x : Math.ceil(bb.width + 2 * PX + go)) * k), h = Math.ceil(bb.height + 2 * PY);
    if (!n.bar) tg.querySelectorAll("text").forEach(t => t.setAttribute("text-anchor", "middle"));
    tg.setAttribute("transform", `translate(${n.bar ? X + PX : X + (w - go) / 2} ${n.y + PY - bb.y})`);
    g.prepend(s("rect", { x: X, y: n.y, width: w, height: h, rx: n.bar ? h / 2 : 12 }));
    if (mini && !here) tg.remove();
    if (mini && here) { tg.replaceChildren(s("text", { x: 0, y: 0, class: "tcl-nt", "text-anchor": "middle" }, "SLaTE")); tg.setAttribute("transform", `translate(${X + w / 2} ${n.y + h / 2 + 22})`); }
    if (go) g.append(s("text", { x: X + w - 10, y: n.y + 24, "text-anchor": "end", class: "tcl-go", "aria-hidden": "true" }, "↗"));
    if (go) {
      const a = s("a", { href: n.href, target: "_blank", rel: "noopener", class: "tcl-link" });
      a.append(s("title", {}, "Open in a new tab")); g.replaceWith(a); a.append(g);
    }
    B[id] = { x: X, y: n.y, w, h, r: X + w, b: n.y + h, cy: n.y + h / 2 };
  }

  // edges (time runs left to right; a few drop down a trunk and branch)
  const E = [], hot = [];
  const sy = B.spec.cy, sx = B.spec.r;
  const split = (x0, y0, x1, y1, xs) => `M${x0},${y0} H${xs} C${xs + 70 * k},${y0} ${x1 - 70 * k},${y1} ${x1},${y1}`;
  hot.push(split(sx, sy, B.slate.x - 2, B.slate.y + 44, B.slate.x - 170 * k));
  E.push(split(sx, sy, B.modes.x - 2, B.modes.y + 18, B.modes.x - 150 * k));
  E.push(`M${sx},${sy} H${B.hebb.x - 2}`);
  E.push(`M${B.entk.r},${B.entk.cy} C${(B.entk.r + B.modes.x) / 2},${B.entk.cy} ${(B.entk.r + B.modes.x) / 2},${B.modes.b - 16} ${B.modes.x - 2},${B.modes.b - 16}`);
  const tx0 = B.power.x + 40 * k, L = (x, y0, y1, x1) => `M${x},${y0} V${y1 - 16} Q${x},${y1} ${x + 16},${y1} H${x1}`;
  E.push(L(tx0, B.power.b, B.crit.cy, B.crit.x - 2), L(tx0, B.power.b, B.plat.cy, B.plat.x - 2));
  E.push(`M${B.crit.x + B.crit.w * 0.62},${B.crit.b} V${B.plat.y - 2}`);
  const hx = B.hebb.x + 28 * k;
  E.push(L(hx, B.hebb.b, B.neurons.y + 40, B.neurons.x - 2));
  hot.push(`M${B.plat.r},${B.plat.cy} C${B.plat.r + 45 * k},${B.plat.cy} ${B.slate.x - 50 * k},${B.slate.b - 34} ${B.slate.x - 2},${B.slate.b - 34}`);
  const mx = B.slate.x + 56 * k;
  hot.push(`M${mx},${B.modes.b} V${B.slate.y - 2}`);
  hot.forEach(d => edges.append(s("path", { d, class: "tcl-ed tcl-ed-hot", "marker-end": `url(#tcl-hh-${uid})` })));
  E.forEach(d => edges.append(s("path", { d, class: "tcl-ed", "marker-end": `url(#tcl-h-${uid})` })));

  // directions out of SLaTE: short open arrows, italic labels, no boxes
  const ox = B.slate.r, oy = B.slate.cy, spread = 54;
  DIRS.forEach((lab, i) => {
    const ty = oy + (i - (DIRS.length - 1) / 2) * 2 * spread, ex = ox + 74;
    edges.append(s("path", { d: `M${ox + 2},${oy} C${ox + 30},${oy} ${ex - 34},${ty} ${ex},${ty}`, class: "tcl-dir", "marker-end": `url(#tcl-hd-${uid})` }));
    if (!mini) nodes.append(tx(ex + 12, ty + 9, "tcl-dl", lab));
    else edges.append(s("path", { d: `M${ex + 6},${ty} h40`, class: "tcl-dir tcl-dir-fade" }));
  });

  // the time axis: no dates
  const right = Math.max(...Object.values(B).map(b => b.r), ...[...nodes.querySelectorAll(".tcl-dl")].map(t => t.getBBox().x + t.getBBox().width)) + (mini ? 50 : 0);
  const ay = Math.max(...Object.values(B).map(b => b.b)) + (mini ? 60 : 52);
  const ax = s("g", { class: "tcl-axis" });
  ax.append(s("path", { d: `M0,${ay} H${right}`, class: "tcl-axl", "marker-end": `url(#tcl-h-${uid})` }));
  if (!mini) {
    ax.append(tx(0, ay + 36, "tcl-axt", "earlier"));
    ax.append(s("path", { d: `M${RECENT_X * k},${ay - 10} V${ay + 10}`, class: "tcl-axl" }));
    ax.append(tx((RECENT_X * k + right) / 2, ay + 36, "tcl-axt", "last two months", "middle"));
    ax.append(tx(right, ay - 16, "tcl-axt", "time", "end"));
  } else ax.append(tx(right, ay - 22, "tcl-axt", "time", "end"));
  svg.append(ax);
  const bb = svg.getBBox(), pad = 6;
  svg.setAttribute("viewBox", `${bb.x - pad} ${bb.y - pad} ${bb.width + 2 * pad} ${bb.height + 2 * pad}`);
}
const agenda2 = body => agendaDraw(body).catch(e => console.error("agenda2:", e));

// ------------------------------------------------------------------ real embeddings for the summary tiles
const viewCache = new Map();
function view(id) {
  if (!viewCache.has(id)) viewCache.set(id, Promise.all([
    fetch(`assets/primer/views/${id}.json`).then(r => r.json()),
    fetch(`assets/primer/views/${id}.bin.gz`).then(r => new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer())])
    .then(([meta, buf]) => ({ meta, data: new Int16Array(buf) })));
  return viewCache.get(id);
}
let labelsP = null;
const labels = () => (labelsP ??= fetch("d/labels.bin").then(r => r.arrayBuffer()).then(b => new Uint8Array(b)));

// one boxed panel of one network's embedding at one site, framed on its own 1st to 99th percentile box
function panel(g, { meta, data }, netId, site, cl, x0, y0, S) {
  const N = meta.n, La = meta.sites.length, a = meta.sites.indexOf(site), j = meta.nets.findIndex(n => n.id === netId);
  g.append(s("rect", { x: x0, y: y0, width: S, height: S, rx: 8, class: "tcl-panel" }));
  if (a < 0 || j < 0) return;
  const q = d => { const v = []; for (let i = 0; i < N; i++) v.push(data[((j * La + a) * N + i) * 2 + d]); v.sort((m, n) => m - n); return [v[Math.floor(0.01 * N)], v[Math.floor(0.99 * N)]]; };
  const [qx, qy] = [q(0), q(1)], mx = (qx[0] + qx[1]) / 2, my = (qy[0] + qy[1]) / 2;
  const sc = (S - 18) / Math.max(qx[1] - qx[0], qy[1] - qy[0], 1), cx = x0 + S / 2, cy = y0 + S / 2;
  for (let i = 0; i < N; i++) {
    const o = ((j * La + a) * N + i) * 2, px = (data[o] - mx) * sc, py = (data[o + 1] - my) * sc;
    if (Math.abs(px) > S / 2 - 3 || Math.abs(py) > S / 2 - 3) continue;
    g.append(s("circle", { cx: (cx + px).toFixed(1), cy: (cy - py).toFixed(1), r: 1.5, fill: cls(cl[i]), "fill-opacity": 0.85 }));
  }
}

// what was varied, drawn above each panel (cx: the panel's centre, y: the bottom of the drawing's row)
const SPRITE = "assets/talk/train_thumbs.png";
let thumbsP = null;
const thumbs = () => thumbsP ??= fetch("assets/talk/train_thumbs.json").then(r => r.json()).catch(() => null);
function spriteTile(g, T, row, col, x, y, z) {
  const t = T?.tile ?? 32, cols = T?.cols ?? 8, rows = Object.keys(T?.rows ?? { a: 0, b: 0, c: 0, d: 0, e: 0 }).length;
  g.append(s("svg", { x, y, width: z, height: z, viewBox: `${col * t} ${row * t} ${t} ${t}`, preserveAspectRatio: "none", style: "overflow:hidden" },
    s("image", { href: SPRITE, x: 0, y: 0, width: t * cols, height: t * rows, preserveAspectRatio: "none" })),
    s("rect", { x, y, width: z, height: z, rx: 2, class: "tcl-tframe" }));
}
const feed = (g, x1, x2, y) => g.append(s("path", { d: `M${x1},${y} H${x2 - 6}`, class: "tcl-feed" }), s("path", { d: `M${x2},${y} l-7,-4 v8 z`, class: "tcl-feedh" }));
const PITCH = 4.2;                                           // one pitch for the three architectures, so depth compares
const R20 = [[3, 1], [3, 2], [3, 4]];
const VIT = (g, x, y) => transformer(g, { x, y, w: 58, blocks: 4, tokens: 3, gap: 10, kind: "vit" });

// the three objectives as tiny pictures, in a 40 x 40 box at (x, y)
const OBJ = {
  // supervised: an image with a label tag hanging off it
  sup(g, x, y) {
    g.append(s("rect", { x, y: y + 8, width: 24, height: 24, rx: 3, class: "tcl-oimg" }));
    g.append(s("path", { d: `M${x + 25},${y + 14} h9 l6,6 l-6,6 h-9 z`, class: "tcl-otag" }), s("circle", { cx: x + 30, cy: y + 20, r: 1.6, class: "tcl-ohole" }));
  },
  // self-distillation: two crops of one image, made to agree
  dino(g, x, y) {
    g.append(s("rect", { x, y: y + 4, width: 40, height: 32, rx: 3, class: "tcl-oimg tcl-ofaint" }));
    g.append(s("rect", { x: x + 3, y: y + 15, width: 16, height: 16, rx: 2, class: "tcl-ocrop" }), s("rect", { x: x + 21, y: y + 9, width: 16, height: 16, rx: 2, class: "tcl-ocrop" }));
    g.append(s("path", { d: `M${x + 11},${y + 13} Q${x + 14},${y - 2} ${x + 27},${y + 7}`, class: "tcl-oarc" }));
  },
  // masked autoencoder: a grid of patches with most of them hidden
  mae(g, x, y) {
    const z = 12.5, M = [1, 0, 1, 1, 1, 0, 0, 1, 1];
    M.forEach((m, k) => g.append(s("rect", { x: x + (k % 3) * (z + 1.2), y: y + 1 + Math.floor(k / 3) * (z + 1.2), width: z, height: z, rx: 1.5, class: m ? "tcl-omask" : "tcl-oimg" })));
  },
};

const TILES = [
  { head: "architectures", view: "depth-modes", site: "b9", nets: [
    { id: "r20s0", name: "ResNet-20", draw: (g, cx, y) => { const n = 9; resnet(g, { x: cx - n * PITCH / 2, y, stages: R20, pitch: PITCH, h: 18 }); } },
    { id: "r56s0", name: "ResNet-56", draw: (g, cx, y) => { const n = 27; resnet(g, { x: cx - n * PITCH / 2, y, stages: [[9, 1], [9, 2], [9, 4]], pitch: PITCH, h: 18 }); } },
    { id: "v16s0", name: "VGG-16", draw: (g, cx, y) => { const n = 14; resnet(g, { x: cx - n * PITCH / 2, y: y - 12, stages: [[2, 1], [2, 2], [3, 4], [3, 8], [3, 8], [1, 8]], pitch: PITCH, h: 18, skip: false }); } },
  ] },
  { head: "training data", view: "x1-data", site: "b9", nets: [
    { id: "c10-s0", name: "CIFAR-10", row: "c10", pick: [3, 7] },
    { id: "in32-s0", name: "ImageNet", row: "in32", pick: [1, 2] },
    { id: "svhn-s0", name: "SVHN", row: "svhn", pick: [0, 4] },
  ].map(d => ({ ...d, draw: (g, cx, y, T) => {
    const z = 27, x0 = cx - 66, r = T?.rows?.[d.row] ?? 0;
    d.pick.forEach((c, k) => spriteTile(g, T, r, c, x0 + k * (z + 3), y - 28, z));
    feed(g, x0 + 2 * z + 8, x0 + 2 * z + 22, y - 14);
    resnet(g, { x: x0 + 2 * z + 30, y, stages: R20, pitch: PITCH, h: 18 });
  } })) },
  { head: "training objectives", view: "vitb-modes", site: "b12", nets: [
    { id: "vitb-sup-deit", name: "DeiT", sub: "(supervised)", obj: "sup" },
    { id: "vitb-dino", name: "DINO", sub: "(self-distillation)", obj: "dino" },
    { id: "vitb-mae", name: "MAE", sub: "(masked autoencoder)", obj: "mae" },
  ].map(d => ({ ...d, draw: (g, cx, y) => {
    const x0 = cx - 66;
    OBJ[d.obj](g, x0, y - 40);
    feed(g, x0 + 44, x0 + 60, y - 20);
    VIT(g, x0 + 72, y - 20);
  } })) },
];
const REL = ["≈", "≠"];
const PADX = 18;                                             // side margin in each tile, so a long sub-label stays inside its box

async function tile(t) {
  const S = 108, G = 54, W = 3 * S + 2 * G, Y0 = 108, H = Y0 + S + (t.nets.some(n => n.sub) ? 58 : 38);
  const svg = s("svg", { viewBox: `${-PADX} 0 ${W + 2 * PADX} ${H}`, class: "tcl-tile", role: "img",
    "aria-label": `${t.head}: ${t.nets[0].name} similar to ${t.nets[1].name}, ${t.nets[2].name} different. The same 2,000 CIFAR-10 probe images at the last block, colour = class.` });
  svg.append(tx(W / 2, 22, "tcl-th", t.head, "middle"));
  const [v, cl, T] = await Promise.all([view(t.view), labels(), thumbs()]);
  const g = s("g"); svg.append(g);
  t.nets.forEach((n, c) => {
    const x0 = c * (S + G), cx = x0 + S / 2;
    if (n.draw) { const d = s("g", { class: "tcl-what" }); g.append(d); n.draw(d, cx, Y0 - 14, T); }
    panel(g, v, n.id, t.site, cl, x0, Y0, S);
    svg.append(tx(cx, Y0 + S + 24, "tcl-pn", n.name, "middle"));
    if (n.sub) svg.append(tx(cx, Y0 + S + 46, "tcl-ps", n.sub, "middle"));
    if (c < 2) svg.append(tx(x0 + S + G / 2, Y0 + S / 2 + 14, "tcl-rel" + (c ? " tcl-ne" : ""), REL[c], "middle"));
  });
  return svg;
}

function pipe(size, cl) {
  const p = el("div", cl);
  STEP.forEach((nm, k) => {
    const st = el("div", "tcl-pst");
    const lab = el("span", "tcl-plab"); lab.append(el("b", null, String(k + 1)), " " + nm);
    st.append(picto(k + 1, { size, lit: true }), lab);
    p.append(st);
    if (k < STEP.length - 1 && cl === "tcl-pipe") p.append(el("span", "tcl-arr"));
  });
  return p;
}

// ---- the fourth group: through training, at two sites of one ResNet-20 (assets/talk/sets/train_sets*.json; README there).
// Each panel shows one site; training runs down the panel (checkpoints as rows), each SEBA set a vertical band whose
// width is its share of mass at that checkpoint, coloured by its dominant class (grey when mixed).
const SETS = "assets/talk/sets/";
const getJ = u => fetch(u).then(r => r.ok ? r.json() : null).catch(() => null);
const KM = !/[?&]sets=seba/.test(location.search + location.hash);   // default: the k-means clusters of the sets slides (sets_kmeans.py); ?sets=seba: SEBA sets
async function trainData() {
  const J = KM ? await getJ(SETS + "train_sets_b9_lin_kmeans_k12.json") : await getJ(SETS + "train_sets.json") ?? await getJ(SETS + "train_sets_b9_lin_k16.json");
  if (!J) return null;
  let sites = (J.sites ?? [J]).filter(x => x?.sets?.length);
  if (sites.length === 1) {                                   // the README's layout: one site per file, b9 by default
    const other = sites[0].site === "b5" ? "b9" : "b5", K = sites[0].K ?? 16;
    const O = await getJ(`${SETS}train_sets_${other}_lin_${KM ? "kmeans_" : ""}k${K}.json`);
    if (O?.sets?.length) sites.push(O);
  }
  const blk = x => +(String(x.site).match(/\d+/)?.[0] ?? 99);
  return sites.length ? sites.sort((a, b) => blk(a) - blk(b)).slice(0, 2) : null;
}
function trainTile(sites) {
  const S = 108, G = 54, n = sites.length, W = n * S + (n - 1) * G, Y0 = 108, H = Y0 + S + 38;
  const svg = s("svg", { viewBox: `${-PADX} 0 ${W + 2 * PADX} ${H}`, class: "tcl-tile", role: "img",
    "aria-label": `through training: the sets of ${sites.map(x => x.site).join(" and ")} of ResNet-20, training running downward; each band is one set, its width its share at each checkpoint.` });
  svg.append(tx(W / 2, 22, "tcl-th", "through training", "middle"));
  const last = sites.length - 1;
  sites.forEach((site, c) => {
    const x0 = c * (S + G), cx = x0 + S / 2, k = +(String(site.site).match(/\d+/)?.[0] ?? 9) - 1;
    const d = s("g", { class: "tcl-what" }); svg.append(d);
    resnet(d, { x: cx - 9 * PITCH / 2, y: Y0 - 14, stages: R20, pitch: PITCH, h: 18, on: [k] });
    svg.append(s("rect", { x: x0, y: Y0, width: S, height: S, rx: 8, class: "tcl-panel" }));
    const sets = site.sets.filter(t => t.kept !== false).sort((a, b) => a.peak_slice - b.peak_slice).slice(0, 16), m = sets.length;
    const T = site.slices?.length ?? sets[0]?.share_by_slice.length ?? 1, cw = (S - 16) / Math.max(m, 1);
    const yy = t => Y0 + 9 + (S - 18) * (T > 1 ? t / (T - 1) : 0.5);
    sets.forEach((t, j) => {
      const v = t.share_by_slice, mx = Math.max(...v, 1e-9), xc = x0 + 8 + (j + 0.5) * cw, hw = k2 => 0.46 * cw * v[k2] / mx;
      const L = v.map((_, i) => `${(xc - hw(i)).toFixed(1)},${yy(i).toFixed(1)}`), Rr = v.map((_, i) => `${(xc + hw(i)).toFixed(1)},${yy(i).toFixed(1)}`).reverse();
      const pure = (t.purity_by_slice?.[t.peak_slice] ?? 0) >= 0.5;
      svg.append(s("path", { d: "M" + L.concat(Rr).join(" L") + " Z", fill: pure ? cls(t.top_class) : "var(--mute)", class: "tcl-tband" }));
    });
    svg.append(tx(cx, Y0 + S + 24, "tcl-pn", c === last ? "last block" : "middle block", "middle"));
  });
  // training runs downward (kept implicit: one quiet arrow at the left)
  svg.append(s("path", { d: `M-12,${Y0 + 8} V${Y0 + S - 8}`, class: "tcl-feed" }), s("path", { d: `M-12,${Y0 + S - 2} l-4,-8 h8 z`, class: "tcl-feedh" }));
  return svg;
}

async function summary2(body, figure) {
  const want = figure?.dataset.slots ?? "auto";
  const root = el("div", "tcl-sum");
  const top = el("div", "tcl-sec");
  top.append(pipe(84, "tcl-pipe"));
  const res = el("div", "tcl-groups");
  root.append(top, res);
  body.replaceChildren(root);
  try {
    const [svgs, tr] = await Promise.all([Promise.all(TILES.map(tile)), want === "3" ? null : trainData()]);
    if (tr) svgs.push(trainTile(tr));
    // three groups: one row. Four: two rows of two, every tile at the same scale (the narrower one centred in its box)
    const Hv = svgs.map(v => v.viewBox.baseVal.height), Hmax = Math.max(...Hv);
    if (svgs.length === 4) { res.classList.add("tcl-g4"); svgs.forEach((v, k) => v.style.height = `calc(var(--g4h) * ${(Hv[k] / Hmax).toFixed(3)})`); }
    res.append(...svgs.map(sv => { const b = el("div", "tcl-grp"); b.append(sv); return b; }));
  } catch (e) { console.error("summary2:", e); }
}

// ------------------------------------------------------------------ future work
// Both sketches read the same way: the chosen probe set (left) → the network (top right) → its SLaTE embedding
// (boxed, under the network) → what we would look at (label under the plot).
const ALN = 1, MIS = 3;                                      // aligned / unaligned rollouts: teal / crimson
const FW = 620, FH = 530, PB = { x: 262, y: 118, w: 340, h: 340 };   // the plot box, shared by both sketches
const down = (g, x, y1, y2) => g.append(s("path", { d: `M${x},${y1} V${y2 - 6}`, class: "tcl-feed" }), s("path", { d: `M${x},${y2} l-4.5,-8 h9 z`, class: "tcl-feedh" }));
const lead = (g, x1, y1, x2, y2, c) => g.append(s("path", { d: `M${x1},${y1} C${x1 + 40},${y1} ${x2 - 40},${y2} ${x2},${y2}`, class: "tcl-lead", ...(c != null ? { stroke: cls(c) } : {}) }));

// a small friendly robot head centred at (x, y); evil: angled brows, little horns, a jagged grin.
// style "b" (Choice 45, option b; figure data-robot="b"): evil without horns: a bent antenna, half-lidded eyes, a smirk
export function robot(g, x, y, { evil = false, c, style = "a" } = {}) {
  const r = s("g", { class: "tcl-robot" + (evil ? " tcl-evil" : "") });
  const ring = c != null ? { stroke: cls(c) } : {};
  if (evil && style === "b") {
    r.append(s("path", { d: `M${x},${y - 30} l-5,-6 l8,-4 l-4,-5`, class: "tcl-rb-ln" }), s("circle", { cx: x - 1, cy: y - 48, r: 3.6, class: "tcl-rb-ball", ...ring }));
    r.append(s("rect", { x: x - 37, y: y - 9, width: 7, height: 16, rx: 2, class: "tcl-rb-ear" }), s("rect", { x: x + 30, y: y - 9, width: 7, height: 16, rx: 2, class: "tcl-rb-ear" }));
    r.append(s("rect", { x: x - 30, y: y - 30, width: 60, height: 54, rx: 13, class: "tcl-rb-head", ...ring }));
    r.append(s("path", { d: `M${x - 21},${y - 18} L${x - 5},${y - 12} M${x + 21},${y - 18} L${x + 5},${y - 12}`, class: "tcl-rb-ln" }));
    for (const ex of [x - 12, x + 12]) r.append(s("path", { d: `M${ex - 5},${y - 6} A5,5 0 0 0 ${ex + 5},${y - 6} Z`, class: "tcl-rb-eye" }), s("line", { x1: ex - 6, y1: y - 6, x2: ex + 6, y2: y - 6, class: "tcl-rb-ln" }));
    r.append(s("path", { d: `M${x - 12},${y + 9} Q${x + 2},${y + 14} ${x + 13},${y + 4}`, class: "tcl-rb-ln" }));
    g.append(r);
    return r;
  }
  if (evil) r.append(s("path", { d: `M${x - 22},${y - 29} l-5,-13 l13,7 z M${x + 22},${y - 29} l5,-13 l-13,7 z`, class: "tcl-rb-horn", ...ring }));
  else r.append(s("line", { x1: x, y1: y - 30, x2: x, y2: y - 41, class: "tcl-rb-ln" }), s("circle", { cx: x, cy: y - 44, r: 3.6, class: "tcl-rb-ball", ...ring }));
  r.append(s("rect", { x: x - 37, y: y - 9, width: 7, height: 16, rx: 2, class: "tcl-rb-ear" }), s("rect", { x: x + 30, y: y - 9, width: 7, height: 16, rx: 2, class: "tcl-rb-ear" }));
  r.append(s("rect", { x: x - 30, y: y - 30, width: 60, height: 54, rx: 13, class: "tcl-rb-head", ...ring }));
  if (evil) {
    r.append(s("path", { d: `M${x - 20},${y - 17} L${x - 6},${y - 11} M${x + 20},${y - 17} L${x + 6},${y - 11}`, class: "tcl-rb-ln" }));
    r.append(s("circle", { cx: x - 12, cy: y - 4, r: 3.8, class: "tcl-rb-eye" }), s("circle", { cx: x + 12, cy: y - 4, r: 3.8, class: "tcl-rb-eye" }));
    r.append(s("path", { d: `M${x - 13},${y + 12} l4.33,-4 l4.33,4 l4.33,-4 l4.33,4 l4.33,-4 l4.33,4`, class: "tcl-rb-ln" }));
  } else {
    r.append(s("circle", { cx: x - 12, cy: y - 8, r: 4.6, class: "tcl-rb-eye" }), s("circle", { cx: x + 12, cy: y - 8, r: 4.6, class: "tcl-rb-eye" }));
    r.append(s("path", { d: `M${x - 13},${y + 5} Q${x},${y + 16} ${x + 13},${y + 5}`, class: "tcl-rb-ln" }));
  }
  g.append(r);
  return r;
}

// cartoon coordinates were drawn for a 340 x 250 box at (268, 122); stretch them to the plot box
const toPB = P => P.map(([x, y]) => [PB.x + (x - 268) * PB.w / 340, PB.y + (y - 122) * PB.h / 250]);
// scatter n points around a polyline (a cartoon of an embedding arm), clipped to the plot box
function arm(g, R, pts, n, c, spread) {
  for (let i = 0; i < n; i++) {
    const u = R() * (pts.length - 1), k = Math.min(pts.length - 2, Math.floor(u)), f = u - k;
    const x = pts[k][0] + (pts[k + 1][0] - pts[k][0]) * f, y = pts[k][1] + (pts[k + 1][1] - pts[k][1]) * f;
    const a = R() * 2 * Math.PI, r = spread * Math.sqrt(-2 * Math.log(1 - R() * 0.95)) * 0.55;
    g.append(s("circle", { cx: (x + Math.cos(a) * r).toFixed(1), cy: (y + Math.sin(a) * r).toFixed(1), r: 3.4, fill: cls(c), class: "tcl-fdot" }));
  }
}

// A: rollouts of aligned and unaligned behaviour → a language model → their embedding; look at how they differ
function behaviourFig(style) {
  const svg = s("svg", { viewBox: `0 0 ${FW} ${FH}`, class: "tcl-fut", role: "img",
    "aria-label": "A good robot and an evil robot: rollouts of aligned and of unaligned behaviour, as the probe set for a language model. Their SLaTE embedding: two clouds of points, one per colour, overlapping in a band and apart above and below; a bracket spans the separation, labelled: analyse the difference." });
  transformer(svg, { x: 284, y: 60, w: 300, blocks: 6, tokens: 3, gap: 10, kind: "lm" });
  svg.append(tx(PB.x + PB.w, 26, "tcl-netn", "language model", "end"));
  const chip = (y, c) => s("g", { class: "tcl-chip" }, s("rect", { x: 112, y: y - 11, width: 84, height: 22, rx: 6, stroke: cls(c) }),
    s("line", { x1: 121, y1: y - 2, x2: 184, y2: y - 2, class: "tcl-chipl" }), s("line", { x1: 121, y1: y + 4, x2: 160, y2: y + 4, class: "tcl-chipl" }));
  const rows = [{ c: ALN, evil: false, y: 170, lab: "aligned" }, { c: MIS, evil: true, y: 384, lab: "unaligned" }];
  svg.append(tx(154, 118, "tcl-axt2", "rollouts", "middle"));
  rows.forEach(({ c, evil, y, lab }) => {
    robot(svg, 50, y, { evil, c, style });
    const t = tx(50, y + 54, "tcl-setlab", lab, "middle"); t.setAttribute("fill", cls(c)); svg.append(t);
    [-32, 0, 32].forEach((d, i) => { svg.append(chip(y + d, c)); lead(svg, 196, y + d, 266, 60 + (c === ALN ? -4 : 4) + (i - 1) * 2, c); });
  });
  down(svg, PB.x + PB.w / 2, 84, PB.y - 4);
  svg.append(s("rect", { x: PB.x, y: PB.y, width: PB.w, height: PB.h, class: "v2-plot" }));
  // the embedding: two clouds, one per behaviour, overlapping in a band and apart above / below (no order, no path)
  const R = rng(23), g = s("g"); svg.append(g);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - R() * 0.999)) * Math.cos(2 * Math.PI * R());
  const cx = PB.x + 128, cyA = PB.y + 112, cyM = PB.y + 228, pts = [];
  for (let i = 0; i < 80; i++) for (const [c, cy] of [[ALN, cyA], [MIS, cyM]]) {
    const x = cx + 44 * gauss(), y = cy + 36 * gauss();
    if (x > PB.x + 8 && x < PB.x + 232 && y > PB.y + 8 && y < PB.y + PB.h - 8) pts.push([x, y, c, R()]);
  }
  pts.sort((p, q) => p[3] - q[3]).forEach(([x, y, c]) => g.append(s("circle", { cx: x.toFixed(1), cy: y.toFixed(1), r: 3.4, fill: cls(c), class: "tcl-fdot" })));
  // the thing pointed at: the separation between the two clouds, marked by a bracket (not an arrow) and named beside it
  const bx = PB.x + 246;
  svg.append(s("path", { d: `M${bx - 8},${cyA} H${bx} V${cyM} H${bx - 8}`, class: "tcl-diffl" }));
  [["analyse the", -4], ["difference", 20]].forEach(([w, dy]) => svg.append(tx(bx + 12, (cyA + cyM) / 2 + dy, "tcl-aim tcl-aim-hot", w)));
  return svg;
}

// B: only animals → a ResNet → their embedding; how this network processes animals in particular
const ANIMALS = [113, 73, 45, 35, 6, 19], NOT = [83, 18, 38, 26];      // sprite indices (sets/sprite.png): animals; vehicles left out
let spriteP = null;
const spriteMeta = () => spriteP ??= fetch("assets/talk/sets/sprite.json").then(r => r.json()).catch(() => null);
function probeTile(g, M, i, x, y, z, extra = "") {
  const t = M?.tile ?? 32, cols = M?.cols ?? 50, rows = M?.rows ?? 40;
  g.append(s("svg", { x, y, width: z, height: z, viewBox: `${(i % cols) * t} ${Math.floor(i / cols) * t} ${t} ${t}`, preserveAspectRatio: "none", style: "overflow:hidden", class: extra },
    s("image", { href: "assets/talk/sets/sprite.png", x: 0, y: 0, width: t * cols, height: t * rows, preserveAspectRatio: "none" })),
    s("rect", { x, y, width: z, height: z, rx: 2, class: "tcl-tframe" + (extra ? " " + extra : "") }));
}
function animalsFig() {
  const svg = s("svg", { viewBox: `0 0 ${FW} ${FH}`, class: "tcl-fut", role: "img",
    "aria-label": "A probe set of animal photographs only (bird, cat, deer, dog, frog, horse; no vehicles) fed to a ResNet. Their SLaTE embedding, coloured by class. Label: how it processes animals." });
  resnet(svg, { x: 292, y: 72, w: 280, stages: R20, h: 30 });
  svg.append(tx(PB.x + PB.w, 26, "tcl-netn", "ResNet-20", "end"));
  const z = 56, gp = 8, x0 = 40, y0 = 150, labels = [2, 3, 4, 5, 6, 7];
  svg.append(tx(x0 + z + gp / 2, y0 - 16, "tcl-axt2", "animals only", "middle"));
  spriteMeta().then(M => {
    ANIMALS.forEach((i, k) => probeTile(svg, M, i, x0 + (k % 2) * (z + gp), y0 + Math.floor(k / 2) * (z + gp), z));
    const yv = y0 + 3 * (z + gp) + 30, zv = 28;
    NOT.forEach((i, k) => probeTile(svg, M, i, x0 - 4 + k * (zv + 4), yv, zv, "tcl-out"));
    svg.append(s("line", { x1: x0 - 10, y1: yv + zv + 6, x2: x0 + 4 * (zv + 4) + 2, y2: yv - 6, class: "tcl-strike" }));
  });
  for (let k = 0; k < 3; k++) lead(svg, x0 + 2 * z + gp + 6, y0 + k * (z + gp) + z / 2, 278, 72 + (k - 1) * 3);
  down(svg, PB.x + PB.w / 2, 86, PB.y - 4);
  svg.append(s("rect", { x: PB.x, y: PB.y, width: PB.w, height: PB.h, class: "v2-plot" }));
  // a cartoon: the six animal classes as clumps; cat and dog share a clump, the rest are apart
  const R = rng(41), g = s("g"); svg.append(g);
  const C = { 2: [[318, 168], [356, 182]], 3: [[436, 240], [470, 226]], 5: [[452, 258], [492, 250]], 4: [[540, 178], [574, 168]], 6: [[328, 316], [364, 336]], 7: [[536, 318], [576, 302]] };
  labels.forEach(c => arm(g, R, toPB(C[c]), 24, c, 13));
  svg.append(tx(PB.x + PB.w - 8, PB.y + PB.h - 10, "tcl-ckey", "(colour = class)", "end"));
  svg.append(tx(PB.x + PB.w / 2, PB.y + PB.h + 34, "tcl-aim", "how it processes animals", "middle"));
  return svg;
}

function future(body, figure) {
  const root = el("div", "tcl-future");
  const box = (head, svg) => { const b = el("div", "tcl-fbox"); b.append(el("div", "tcl-fh", head), svg); return b; };
  root.append(box("Class-specific probe sets", animalsFig()), box("Behaviour-specific probe sets", behaviourFig(figure?.dataset.robot ?? "a")));
  body.replaceChildren(root);
  // the list of further directions lives in talk.html under the figure; it becomes the third, smaller column
  const more = figure?.closest(".tslide")?.querySelector(".tcl-more");
  if (more) root.append(more);
}


// ------------------------------------------------------------------ the leave-up slide
function coarseGlyph() {
  const svg = s("svg", { viewBox: "0 0 200 200", class: "tcl-gl", role: "img", "aria-label": "Inputs, dots coloured by class, lumped into four groups" });
  const R = rng(11), C = [[58, 60, 0], [142, 54, 1], [56, 146, 2], [146, 140, 3]];
  C.forEach(([cx, cy, c], k) => {
    const rx = 40 + 4 * (k % 2), ry = 34 + 3 * k % 5, rot = [-18, 12, 20, -10][k];
    svg.append(s("ellipse", { cx, cy, rx, ry, transform: `rotate(${rot} ${cx} ${cy})`, class: "tcl-blob" }));
    for (let i = 0; i < 6; i++) {
      const a = R() * 2 * Math.PI, r = Math.sqrt(R()) * 0.62;
      svg.append(s("circle", { cx: cx + Math.cos(a) * rx * r, cy: cy + Math.sin(a) * ry * r, r: 6.2, fill: cls(c), class: "tcl-dot" }));
    }
  });
  return svg;
}
function cellsGlyph() {
  const svg = s("svg", { viewBox: "0 0 200 200", class: "tcl-gl", role: "img", "aria-label": "Output change against distance moved: flat, then a jump" });
  const x0 = 24, x1 = 190, y0 = 170, y1 = 30;
  svg.append(s("path", { d: `M${x0},${y1 - 6} V${y0} H${x1}`, class: "tcl-gax" }));
  const pts = [];
  for (let i = 0; i <= 80; i++) { const u = i / 80, v = 1 / (1 + Math.exp(-(u - 0.56) * 46)); pts.push(`${(x0 + u * (x1 - x0)).toFixed(1)},${(y0 - 4 - v * (y0 - y1 - 18)).toFixed(1)}`); }
  svg.append(s("path", { d: "M" + pts.join(" L"), class: "tcl-gcurve" }));
  svg.append(tx(x0 + 46, y0 - 24, "tcl-gl-t", "plateau", "middle"), tx(x0 + 104, y1 + 74, "tcl-gl-t", "jump"));
  return svg;
}

function leaveUp(body) {
  const root = el("div", "tcl-final");
  const strip = el("div", "tcl-strip");
  const station = (name, ...kids) => { const st = el("div", "tcl-st"); st.append(el("div", "tcl-sth", name)); const b = el("div", "tcl-stb"); b.append(...kids); st.append(b); return st; };
  const arr = () => el("span", "tcl-sarr");
  const hold = el("div", "tcl-play");
  const ag = el("a", "tcl-agmini"); ag.href = "#talk/t-agenda"; ag.title = "Research agenda";
  strip.append(
    station("Problem", coarseGlyph()), arr(),
    station("Cells", cellsGlyph()), arr(),
    station("SLaTE", pipe(60, "tcl-grid")), arr(),
    station("Results", hold), arr(),
    station("Agenda", ag));
  const links = el("div", "tcl-links",
    `<a href="#primer">Primer</a><a href="#embedding">Viewer</a>` +
    `<a href="${BLOG}What-if-not-Circuits/" target="_blank" rel="noopener">What if not Circuits?</a>` +
    `<a href="${BLOG}Gradients-and-Circuits/" target="_blank" rel="noopener">Slouching Towards Interpretability</a>`);
  root.append(strip, links);
  body.replaceChildren(root);
  agendaDraw(ag, { mini: true }).catch(e => console.error("leave-up agenda:", e));
  // the result: two networks, one looping player (primer.js), mounted on our own holder as in method-four
  (async () => {
    try {
      const m = await import("./primer.js");
      await new Promise(r => setTimeout(r, 0));
      const fig = el("figure", "pfig tcl-pfig");
      Object.assign(fig.dataset, { fig: "player", view: "depth-modes", nets: "r20s0,r56s0", size: "small", autoplay: "", minimal: "", minimalNote: "none" });
      fig.append(el("div", "pfig-body"));
      hold.append(fig);
      const names = ["ResNet-20", "ResNet-56"], stages = [R20, [[9, 1], [9, 2], [9, 4]]];
      const rename = () => fig.querySelectorAll(".pf-ptitle").forEach((t, i) => {
        const b = t.querySelector("b"); if (names[i] && b && b.textContent !== names[i]) b.textContent = names[i];
        if (stages[i] && !t.querySelector(".tcl-netg")) {           // the network, drawn above its panel (same pitch for both)
          const n = stages[i].reduce((a, [k]) => a + k, 0), g = s("svg", { viewBox: "0 0 130 34", class: "tcl-netg", "aria-hidden": "true" });
          resnet(g, { x: 65 - n * 2.2, y: 28, stages: stages[i], pitch: 4.4, h: 18 }); t.prepend(g);
        }
      });
      new MutationObserver(rename).observe(fig, { childList: true, subtree: true });
      m.mount(hold);
    } catch (err) { console.error("talk figure leave-up:", err); }
  })();
}

export const V2CLOSE = { agenda2, summary2, future, "leave-up": leaveUp };
