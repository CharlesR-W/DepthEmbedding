// Talk tab, closing slides.
//   agenda2    (t-agenda) the research projects on a bare time arrow: four earlier ones (grey) on the left, the active ones
//              (green: plateaus and cells, Coherent Modes, biological neurons), SLaTE in the accent colour, and out of
//              SLaTE the next two projects as open arrows in the future colour (blue), each name underlined by what it is.
//              A tiny legend: earlier / active / future.
//   summary2   (t-end) the four method pictograms; then the comparisons on one line (boxed "A ≈ B ≠ C" sentences of small
//              real embeddings, what was varied drawn above each); then the clusters: one group "optimal coarse-grainings of
//              the computation" (through depth, through training at the last block, Coherent Modes; real k-means clusters
//              in the band motif) and a dashed box "towards this for LLMs" (Pythia-1b and OLMo-1B, lm-depth at layer 8).
//   future     (t-future) two sketches of choosing the probe set to ask one question: animals only, for a ResNet (left);
//              one language model (a robot) writing aligned and unaligned rollouts, both fed back through it (right). The
//              list of further directions is plain HTML in talk.html (a box headed "Also") and becomes the third block,
//              a full-width row under the two sketches.
//   leave-up   (t-final) "Thank you" (the slide's h2), then one quiet strip through the talk: problem → cells → SLaTE →
//              results (comparisons, clusters, Coherent Modes, transformer LLMs: the summary slide's pictures, small); links.
import { s, el, tx, rng, cls, resnet, transformer } from "./talk_v2_common.js";
import { picto } from "./talk_v2_frame.js";

const STEP = ["Graph", "Embed", "Couple", "Cluster"];   // the four method steps; pictograms from picto(1..4) in talk_v2_frame.js
const BLOG = "https://charlesr-w.github.io/crw-blog/";

// ------------------------------------------------------------------ the agenda
// x, y: top-left of each box (viewBox units; x is time, roughly). bar: right end of a long single-line bar.
// era 0: earlier (grey); 1: active now (green); SLaTE (here) keeps the accent; FUT: the next projects (blue arrows).
const AG = {
  spec:    { x: 0,    y: 20,  era: 0, lines: ["Spectral", "computation"], href: BLOG + "A-Spectral-Theory-of-Computation/" },
  entk:    { x: 120,  y: 150, era: 0, lines: ["eNTK and PCCA+", "for coarse-graining"], href: BLOG + "Coarse-Graining-the-Tangent-Kernel/" },
  power:   { x: 240,  y: 280, era: 0, lines: ["Power laws and", "discrete coding"], href: BLOG + "Power-Laws-for-Mechinterp/" },
  crit:    { x: 360,  y: 410, era: 0, lines: ["Critical periods and", "non-local flatness"] },
  plat:    { x: 520,  y: 552, era: 1, bar: 1080, lines: ["Plateaus and cells"] },
  modes:   { x: 1110, y: 150, era: 1, lines: ["Coherent Modes"], href: BLOG + "Coherent-Modes/" },
  slate:   { x: 1160, y: 298, era: 2, here: true, lines: ["Supra-Laplacian", "Trajectory", "Embedding"], sub: "SLaTE · this talk", href: "https://charlesr-w.github.io/DepthEmbedding/" },
  neurons: { x: 1370, y: 20,  era: 1, lines: ["Biological neurons as", "distributed optimizers"], href: BLOG + "Neural-Circuits-as-Variational-Linear-Algebra/" },
};
// what SLaTE leads to next: two named projects, each underlined by what it is
const FUT = [["TransformerModes", "Coarse-graining for LLMs"], ["LayerSpace", "Systematic Comparison of Networks"]];

async function agenda2(body) {
  const svg = s("svg", { class: "tcl-ag", role: "img",
    "aria-label": "Research projects, earliest on the left. Earlier: spectral computation; eNTK and PCCA+ for coarse-graining; " +
      "power laws and discrete coding; critical periods and non-local flatness. Active: plateaus and cells; Coherent Modes; " +
      "biological neurons as distributed optimizers; and Supra-Laplacian Trajectory Embedding (this talk). Next, from SLaTE: " +
      FUT.map(([a, b]) => `${a} (${b})`).join("; ") + "." });
  body.replaceChildren(svg);
  await document.fonts?.ready;
  const defs = s("defs");
  const head = (id, c) => defs.append(s("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6.5, markerHeight: 6.5, markerUnits: "strokeWidth", orient: "auto" }, s("path", { d: "M0,0 L10,5 L0,10 z", class: c })));
  head("tcl-h", "tcl-ah"); head("tcl-hh", "tcl-ah tcl-ah-hot"); head("tcl-hd", "tcl-ah tcl-ah-fut");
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
    const go = n.href ? 22 : 0;
    const X = n.x, w = Math.round(n.bar ? n.bar - n.x : Math.ceil(bb.width + 2 * PX + go)), h = Math.ceil(bb.height + 2 * PY);
    if (!n.bar) tg.querySelectorAll("text").forEach(t => t.setAttribute("text-anchor", "middle"));
    tg.setAttribute("transform", `translate(${n.bar ? X + PX : X + (w - go) / 2} ${n.y + PY - bb.y})`);
    g.prepend(s("rect", { x: X, y: n.y, width: w, height: h, rx: n.bar ? h / 2 : 12 }));
    if (go) {
      g.append(s("text", { x: X + w - 10, y: n.y + 24, "text-anchor": "end", class: "tcl-go", "aria-hidden": "true" }, "↗"));
      const a = s("a", { href: n.href, target: "_blank", rel: "noopener", class: "tcl-link" });
      a.append(s("title", {}, "Open in a new tab")); g.replaceWith(a); a.append(g);
    }
    B[id] = { x: X, y: n.y, w, h, r: X + w, b: n.y + h, cy: n.y + h / 2 };
  }

  // edges (time runs left to right; a few drop down a trunk and branch)
  const E = [], hot = [];
  const sy = B.spec.cy, sx = B.spec.r;
  const split = (x0, y0, x1, y1, xs) => `M${x0},${y0} H${xs} C${xs + 70},${y0} ${x1 - 70},${y1} ${x1},${y1}`;
  hot.push(split(sx, sy, B.slate.x - 2, B.slate.y + 44, B.slate.x - 170));
  E.push(split(sx, sy, B.modes.x - 2, B.modes.y + 18, B.modes.x - 150));
  E.push(`M${sx},${sy} H${B.neurons.x - 2}`);                // the Hebbian line of work is now the biological-neurons project
  E.push(`M${B.entk.r},${B.entk.cy} C${(B.entk.r + B.modes.x) / 2},${B.entk.cy} ${(B.entk.r + B.modes.x) / 2},${B.modes.b - 16} ${B.modes.x - 2},${B.modes.b - 16}`);
  const tx0 = B.power.x + 40, L = (x, y0, y1, x1) => `M${x},${y0} V${y1 - 16} Q${x},${y1} ${x + 16},${y1} H${x1}`;
  E.push(L(tx0, B.power.b, B.crit.cy, B.crit.x - 2), L(tx0, B.power.b, B.plat.cy, B.plat.x - 2));
  E.push(`M${B.crit.x + B.crit.w * 0.62},${B.crit.b} V${B.plat.y - 2}`);
  hot.push(`M${B.plat.r},${B.plat.cy} C${B.plat.r + 45},${B.plat.cy} ${B.slate.x - 50},${B.slate.b - 34} ${B.slate.x - 2},${B.slate.b - 34}`);
  const mx = B.slate.x + 56;
  hot.push(`M${mx},${B.modes.b} V${B.slate.y - 2}`);
  E.forEach(d => edges.append(s("path", { d, class: "tcl-ed", "marker-end": "url(#tcl-h)" })));
  hot.forEach(d => edges.append(s("path", { d, class: "tcl-ed tcl-ed-hot", "marker-end": "url(#tcl-hh)" })));   // on top of the shared trunk

  // what comes next, out of SLaTE: open arrows in the future colour, each name underlined by what it is
  const ox = B.slate.r, oy = B.slate.cy, spread = 74;
  FUT.forEach(([name, what], i) => {
    const ty = oy + (i - (FUT.length - 1) / 2) * 2 * spread, ex = ox + 84;
    edges.append(s("path", { d: `M${ox + 2},${oy} C${ox + 34},${oy} ${ex - 40},${ty} ${ex},${ty}`, class: "tcl-fut-ar", "marker-end": "url(#tcl-hd)" }));
    const nm = tx(ex + 14, ty + 4, "tcl-fn", name); nodes.append(nm);
    const sub = tx(ex + 14, ty + 40, "tcl-fs", what); nodes.append(sub);
    const wv = Math.max(nm.getBBox().width, sub.getBBox().width);
    nodes.append(s("path", { d: `M${ex + 14},${ty + 14} h${wv}`, class: "tcl-fu" }));
  });

  // a bare time arrow under everything, and a tiny legend at its left end
  const right = Math.max(...Object.values(B).map(b => b.r), ...[...nodes.querySelectorAll(".tcl-fs, .tcl-fn")].map(t => t.getBBox().x + t.getBBox().width));
  const ay = Math.max(...Object.values(B).map(b => b.b)) + 52;
  const ax = s("g", { class: "tcl-axis" });
  ax.append(s("path", { d: `M0,${ay} H${right}`, class: "tcl-axl", "marker-end": "url(#tcl-h)" }));
  ax.append(tx(right, ay - 14, "tcl-axt", "time", "end"));
  const lg = s("g", { class: "tcl-leg" }); let lx = 0;
  svg.append(ax, lg);
  [["earlier", "tcl-e0"], ["active", "tcl-e1"], ["future", "tcl-lfut"]].forEach(([w, c]) => {
    const y = ay + 30;
    lg.append(c === "tcl-lfut" ? s("path", { d: `M${lx},${y + 11} h26`, class: "tcl-fut-ar", "marker-end": "url(#tcl-hd)" })
      : s("g", { class: "tcl-n " + c }, s("rect", { x: lx, y, width: 26, height: 22, rx: 5 })));
    const t = tx(lx + 36, y + 18, "tcl-lt", w); lg.append(t);
    lx += 36 + t.getBBox().width + 36;
  });
  const bb = svg.getBBox(), pad = 6;
  svg.setAttribute("viewBox", `${bb.x - pad} ${bb.y - pad} ${bb.width + 2 * pad} ${bb.height + 2 * pad}`);
}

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
const PITCH = 4.2;                                           // one pitch for the three architectures, so depth compares
const R20 = [[3, 1], [3, 2], [3, 4]];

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
  { head: "across architectures", view: "depth-modes", site: "b9", nets: [
    { id: "r20s0", name: "ResNet-20", draw: (g, cx, y) => { const n = 9; resnet(g, { x: cx - n * PITCH / 2, y, stages: R20, pitch: PITCH, h: 18 }); } },
    { id: "r56s0", name: "ResNet-56", draw: (g, cx, y) => { const n = 27; resnet(g, { x: cx - n * PITCH / 2, y, stages: [[9, 1], [9, 2], [9, 4]], pitch: PITCH, h: 18 }); } },
    { id: "v16s0", name: "VGG-16", draw: (g, cx, y) => { const n = 14; resnet(g, { x: cx - n * PITCH / 2, y: y - 12, stages: [[2, 1], [2, 2], [3, 4], [3, 8], [3, 8], [1, 8]], pitch: PITCH, h: 18, skip: false }); } },
  ] },
  // same architecture in the next two: only what was varied is drawn (the data / the objective), no network glyph
  { head: "across training data", view: "x1-data", site: "b9", nets: [
    { id: "c10-s0", name: "CIFAR-10", row: "c10", pick: [3, 7] },
    { id: "in32-s0", name: "ImageNet", row: "in32", pick: [1, 2] },
    { id: "svhn-s0", name: "SVHN", row: "svhn", pick: [0, 4] },
  ].map(d => ({ ...d, draw: (g, cx, y, T) => {
    const z = 38, gp = 5, r = T?.rows?.[d.row] ?? 0;
    d.pick.forEach((c, k) => spriteTile(g, T, r, c, cx - z - gp / 2 + k * (z + gp), y - z, z));
  } })) },
  { head: "across training objectives", view: "vitb-modes", site: "b12", nets: [
    { id: "vitb-sup-deit", name: "DeiT", sub: "(supervised)", obj: "sup" },
    { id: "vitb-dino", name: "DINO", sub: "(self-distillation)", obj: "dino" },
    { id: "vitb-mae", name: "MAE", sub: "(masked autoencoder)", obj: "mae" },
  ].map(d => ({ ...d, draw: (g, cx, y) => {
    const k = 1.15, p = s("g", { transform: `translate(${cx - 20 * k} ${y - 40 * k}) scale(${k})` }); g.append(p);
    OBJ[d.obj](p, 0, 0);
  } })) },
];
const REL = ["≈", "≠"];
const PADX = 18;                                             // side margin in each tile, so a long sub-label stays inside its box

async function tile(t) {
  const S = 108, G = 54, W = 3 * S + 2 * G, Y0 = 108, H = Y0 + S + 58;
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

// ---- the clusters: real k-means clusters (assets/talk/sets/, README there), drawn small in the deck's band motif
// (a cluster = one band; its thickness = its number of images; colour = class).
const SETS = "assets/talk/sets/";
const getJ = u => fetch(u).then(r => r.ok ? r.json() : null).catch(() => null);
const KM = !/[?&]sets=seba/.test(location.search + location.hash);   // default: k-means clusters (sets_kmeans.py); ?sets=seba: SEBA sets
const massOf = st => st.mass_by_slice ?? st.share_by_slice ?? [];
const centre = st => { const m = massOf(st); return m.reduce((a, v, l) => a + v * l, 0) / (m.reduce((a, v) => a + v, 0) || 1); };
const keep = D => (D?.sets ?? []).filter(x => x.kept !== false).sort((a, b) => centre(a) - centre(b));
let clP = null;
const clusterData = () => clP ??= Promise.all([
  getJ(SETS + (KM ? "supra_sets_kmeans_k12.json" : "supra_sets.json")),
  getJ(SETS + (KM ? "train_sets_b9_lin_kmeans_k12.json" : "train_sets_b9_lin_k16.json")),
  getJ(SETS + (KM ? "cm_kmeans_sets.json" : "cm_sets.json")),
]).then(([depth, train, cm]) => ({ depth, train, cm: cm?.ranges?.[KM ? "all_k10" : "all_k8"] ?? null }));

// one band: L slices at X(l), centre line cy(l), thickness th(l), class make-up classAt(l) (10 fractions); smooth between
// slices. Same construction as band() in talk_v2_sets.js; put it in a group with matrix(0 1 1 0 0 0) to run it downward.
function band(parent, L, X, cy, th, classAt) {
  const cut = Array.from({ length: L }, (_, l) => { const T = th(l), row = classAt(l) ?? Array(10).fill(0.1); let acc = -T / 2; return [acc, ...row.map(f => (acc += (f || 0) * T))]; });
  const curve = (fy, rev) => {
    const idx = [...Array(L).keys()]; if (rev) idx.reverse();
    let d = ""; idx.forEach((l, j) => {
      const x = X(l), y = cy(l) + fy(l);
      if (!j) d += `${rev ? "L" : "M"}${x.toFixed(1)},${y.toFixed(2)}`;
      else { const lp = idx[j - 1], xm = (X(lp) + x) / 2; d += ` C${xm.toFixed(1)},${(cy(lp) + fy(lp)).toFixed(2)} ${xm.toFixed(1)},${y.toFixed(2)} ${x.toFixed(1)},${y.toFixed(2)}`; }
    });
    return d;
  };
  for (let c = 0; c < 10; c++) {
    let any = false; for (let l = 0; l < L; l++) if ((classAt(l)?.[c] ?? 0) * th(l) > 0.12) { any = true; break; }
    if (any) parent.append(s("path", { d: curve(l => cut[l][c], false) + " " + curve(l => cut[l][c + 1], true) + " Z", fill: cls(c), class: "tcl-strat" }));
  }
}

// the three cluster pictures share one layer axis and one network glyph (ResNet-20, blocks 1-9 over the 12 slices)
const CW = 300, CT = 236, CH = 176, CL = 12, CP = (CW - 28) / (CL - 1);
const cX = (x0, l) => x0 + 14 + CP * l;
const glyph = (g, x0, y, on = []) => resnet(g, { x: cX(x0, 1) - CP / 2, y, w: CP * 9, pitch: CP, stages: R20, h: 22, on });
// through depth: one row per cluster, layers left to right
function depthPic(g, D, x0, y0, { net = true } = {}) {
  if (net) glyph(g, x0, y0 - 14);
  g.append(s("rect", { x: x0, y: y0, width: CW, height: CH, rx: 8, class: "tcl-panel" }));
  const sets = keep(D); if (!sets.length) return;
  const L = D.slices?.length ?? CL, n = sets.length, rh = (CH - 12) / n, mx = Math.max(...sets.flatMap(massOf));
  sets.forEach((st, k) => { const m = massOf(st); band(g, L, l => cX(x0, l * (CL - 1) / (L - 1)), () => y0 + 6 + rh * (k + 0.5), l => rh * 0.92 * m[l] / mx, l => st.class_by_slice?.[l]); });
}
// through training: the last block (9) lit; one column per cluster, checkpoints running down
function trainPic(g, D, x0, y0) {
  resnet(g, { x: x0 + CT / 2 - 9 * CP / 2, y: y0 - 14, w: CP * 9, pitch: CP, stages: R20, h: 22, on: [8] });
  g.append(s("rect", { x: x0, y: y0, width: CT, height: CH, rx: 8, class: "tcl-panel" }));
  g.append(s("path", { d: `M${x0 - 14},${y0 + 10} V${y0 + CH - 10}`, class: "tcl-feed" }), s("path", { d: `M${x0 - 14},${y0 + CH - 3} l-4.5,-9 h9 z`, class: "tcl-feedh" }));
  const sets = keep(D); if (!sets.length) return;
  const L = massOf(sets[0]).length, n = sets.length, cw = (CT - 12) / n, mx = Math.max(...sets.flatMap(massOf));
  const Y = l => y0 + 8 + (CH - 16) * l / Math.max(1, L - 1), t = s("g", { transform: "matrix(0 1 1 0 0 0)" }); g.append(t);
  sets.forEach((st, k) => { const m = massOf(st); band(t, L, Y, () => x0 + 6 + cw * (k + 0.5), l => cw * 0.9 * m[l] / mx, l => st.class_by_slice?.[l]); });
}
// Coherent Modes: the walks of all layers averaged (bracket over the glyph); one flat band per cluster
function cmPic(g, R, x0, y0) {
  const net = glyph(g, x0, y0 - 14), by = net.top - 12, a = cX(x0, 0) - 4, b = cX(x0, CL - 1) + 4;
  g.append(s("path", { d: `M${a},${by + 8} V${by} H${b} V${by + 8}`, class: "tcl-brk" }));
  g.append(s("rect", { x: x0, y: y0, width: CW, height: CH, rx: 8, class: "tcl-panel" }));
  const sets = (R?.sets ?? []).filter(x => x.kept !== false).sort((u, v) => (u.top_class ?? 0) - (v.top_class ?? 0) || (v.mass ?? 0) - (u.mass ?? 0));
  if (!sets.length) return;
  const n = sets.length, rh = (CH - 12) / n, mx = Math.max(...sets.map(x => x.mass ?? 0), 1);
  sets.forEach((st, k) => {
    const T = rh * 0.92 * (st.mass ?? 0) / mx; let y = y0 + 6 + rh * (k + 0.5) - T / 2;
    (st.class ?? []).forEach((f, c) => { const h = (f || 0) * T; if (h > 0.12) g.append(s("rect", { x: a, y, width: b - a, height: h, fill: cls(c), class: "tcl-strat" })); y += h; });
  });
}

// the LM first look (the deck's lm-depth view): Pythia-1b and OLMo-1B at one middle layer, one dot = one token, colour = text
const LM_SITE = "layer 8";
function lmPanel(g, { meta, data }, j, a, x0, y0, W, H) {
  g.append(s("rect", { x: x0, y: y0, width: W, height: H, rx: 8, class: "tcl-panel" }));
  const N = meta.n, La = meta.sites.length, lab = meta.labels ?? [];
  const q = d => { const v = []; for (let i = 0; i < N; i++) v.push(data[((j * La + a) * N + i) * 2 + d]); v.sort((m, n) => m - n); return [v[Math.floor(0.01 * N)], v[Math.floor(0.99 * N)]]; };
  const [qx, qy] = [q(0), q(1)], mx = (qx[0] + qx[1]) / 2, my = (qy[0] + qy[1]) / 2;
  const sc = Math.min((W - 18) / Math.max(qx[1] - qx[0], 1), (H - 18) / Math.max(qy[1] - qy[0], 1)), cx = x0 + W / 2, cy = y0 + H / 2;
  for (let i = 0; i < N; i += 2) {
    const o = ((j * La + a) * N + i) * 2, px = (data[o] - mx) * sc, py = (data[o + 1] - my) * sc;
    if (Math.abs(px) > W / 2 - 3 || Math.abs(py) > H / 2 - 3) continue;
    g.append(s("circle", { cx: (cx + px).toFixed(1), cy: (cy - py).toFixed(1), r: 1.5, fill: `var(--c-set-${lab[i] ?? 0})`, "fill-opacity": 0.85 }));
  }
}

const Y2 = 150, H2 = Y2 + CH + 62;                            // the second row's pictures: top of the plots, total height
async function clusterTile() {
  const G = 56, W = CW + CW + CT + 2 * G, X = [0, CW + G, 2 * CW + 2 * G];   // through depth, Coherent Modes, through training
  const svg = s("svg", { viewBox: `${-PADX - 10} 0 ${W + 2 * PADX + 10} ${H2}`, class: "tcl-tile", role: "img",
    "aria-label": "Optimal coarse-grainings: the k-means clusters of ResNet-20 (the same 2,000 CIFAR-10 probe images), drawn as bands, thickness = number of images, colour = class. Of the computation (through depth): one row per cluster, layers left to right. Of a subcomputation (Coherent Modes): the walks of all layers averaged, one flat band per cluster. Through training: one column per cluster at the last block, training running downward." });
  svg.append(tx(W / 2, 22, "tcl-th", "optimal coarse-grainings", "middle"));
  const D = await clusterData();
  const g = s("g", { class: "tcl-what" }); svg.append(g);
  depthPic(g, D.depth, X[0], Y2); cmPic(g, D.cm, X[1], Y2); trainPic(g, D.train, X[2], Y2);
  [["of the computation", X[0] + CW / 2], ["of a subcomputation", X[1] + CW / 2], ["through training", X[2] + CT / 2]].forEach(([w, x]) => svg.append(tx(x, 62, "tcl-sh", w, "middle")));
  [["through depth", X[0] + CW / 2], ["Coherent Modes", X[1] + CW / 2]].forEach(([w, x]) => svg.append(tx(x, Y2 + CH + 28, "tcl-pn tcl-pn-m", w, "middle")));
  svg.append(tx(W, Y2 + CH + 54, "tcl-ps", "(colour = class)", "end"));
  return svg;
}
async function lmTile() {
  const PW = 176, G = 34, W = 2 * PW + G;
  const svg = s("svg", { viewBox: `${-PADX} 0 ${W + 2 * PADX} ${H2}`, class: "tcl-tile", role: "img",
    "aria-label": `Towards SLaTE for LLMs: the same probe texts through Pythia-1b and OLMo-1B, their joint embedding at ${LM_SITE}, one dot per token, colour = text.` });
  svg.append(tx(W / 2, 22, "tcl-th", "towards SLaTE for LLMs", "middle"));
  const v = await view("lm-depth").catch(() => null);
  const g = s("g", { class: "tcl-what" }); svg.append(g);
  [["pythia", "Pythia-1b"], ["olmo", "OLMo-1B"]].forEach(([id, name], k) => {
    const x0 = k * (PW + G);
    transformer(g, { x: x0 + 14, y: Y2 - 34, w: PW - 28, blocks: 6, tokens: 3, gap: 8, kind: "lm" });
    const j = v?.meta.nets.findIndex(n => n.id === id) ?? -1, a = v?.meta.sites.indexOf(LM_SITE) ?? -1;
    if (j >= 0 && a >= 0) lmPanel(g, v, j, a, x0, Y2, PW, CH); else g.append(s("rect", { x: x0, y: Y2, width: PW, height: CH, rx: 8, class: "tcl-panel" }));
    svg.append(tx(x0 + PW / 2, Y2 + CH + 28, "tcl-pn", name, "middle"));
  });
  svg.append(tx(W, Y2 + CH + 54, "tcl-ps", "(colour = text)", "end"));
  return svg;
}

// Summary: the method in four pictograms; then the comparisons on one line; then the clusters (with the LM first look).
async function summary2(body) {
  const root = el("div", "tcl-sum");
  const top = el("div", "tcl-sec");
  top.append(pipe(68, "tcl-pipe"));
  const row1 = el("div", "tcl-row"), row2 = el("div", "tcl-row");
  root.append(top, row1, row2);
  body.replaceChildren(root);
  const put = (row, svg, cl = "") => { const b = el("div", "tcl-grp" + cl); b.style.flex = `${svg.viewBox.baseVal.width} 1 0`; b.append(svg); row.append(b); };
  try {
    const [t1, c, lm] = await Promise.all([Promise.all(TILES.map(tile)), clusterTile(), lmTile()]);
    t1.forEach(v => put(row1, v));
    put(row2, c, " tcl-grp-cl"); put(row2, lm, " tcl-grp-lm");
  } catch (e) { console.error("summary2:", e); }
}

// ------------------------------------------------------------------ future work
// Both sketches read the same way: the chosen probe set (left) → the network (top right) → its SLaTE embedding
// (boxed, under the network) → what we would look at (label under the plot).
const ALN = 1, MIS = 3;                                      // aligned / unaligned rollouts: teal / crimson
const FW = 620, FH = 530, FVB = `24 4 ${FW - 24} ${FH - 24}`, PB = { x: 262, y: 118, w: 340, h: 340 };   // the plot box, shared by both sketches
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

// A: one language model (the robot) produces aligned rollouts and unaligned rollouts; both go back through that same
// model → their embedding; look at where the computation went differently
function behaviourFig() {
  const svg = s("svg", { viewBox: FVB, class: "tcl-fut", role: "img",
    "aria-label": "One language model (a robot) produces two sets of rollouts: aligned rollouts and unaligned rollouts. Both go through that same model as the probe set. Their SLaTE embedding: two clouds of points, one per set, overlapping in a band and apart above and below; a bracket spans the separation, labelled: analyse the difference." });
  const defs = s("defs"); svg.append(defs);
  defs.append(s("marker", { id: "tcl-fk", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, markerUnits: "userSpaceOnUse", orient: "auto" }, s("path", { d: "M0,0 L10,5 L0,10 z", class: "tcl-feedh" })));
  const T = transformer(svg, { x: 284, y: 60, w: 300, blocks: 6, tokens: 3, gap: 10, kind: "lm" });
  svg.append(tx(PB.x + PB.w, 26, "tcl-netn", "language model", "end"));
  const chip = (y, c) => s("g", { class: "tcl-chip" }, s("rect", { x: 112, y: y - 11, width: 84, height: 22, rx: 6, stroke: cls(c) }),
    s("line", { x1: 121, y1: y - 2, x2: 184, y2: y - 2, class: "tcl-chipl" }), s("line", { x1: 121, y1: y + 4, x2: 160, y2: y + 4, class: "tcl-chipl" }));
  const rows = [{ c: ALN, y: 176, lab: "aligned rollouts" }, { c: MIS, y: 372, lab: "unaligned rollouts" }];
  // the model itself, top left, wired to its own layers: it writes both sets of rollouts
  const RX = 154, RY = 60;
  robot(svg, RX, RY);
  svg.append(s("path", { d: `M${RX - 26},${RY + 26} Q74,${RY + 30} 74,${RY + 72} V${rows[1].y - 8}`, class: "tcl-feed" }));
  rows.forEach(({ c, y, lab }) => {
    svg.append(s("path", { d: `M74,${y - 9} Q74,${y} 83,${y} H104`, class: "tcl-feed", "marker-end": "url(#tcl-fk)" }));
    [-32, 0, 32].forEach((d, i) => { svg.append(chip(y + d, c)); lead(svg, 196, y + d, 266, 60 + (c === ALN ? -4 : 4) + (i - 1) * 2, c); });
    const t = tx(154, y + 70, "tcl-setlab", lab, "middle"); t.setAttribute("fill", cls(c)); svg.append(t);
  });
  down(svg, PB.x + PB.w / 2, 84, PB.y - 4);
  svg.append(s("rect", { x: PB.x, y: PB.y, width: PB.w, height: PB.h, class: "v2-plot" }));
  // the embedding: two clouds, one per set of rollouts, overlapping in a band and apart above / below (no order, no path)
  const R = rng(23), g = s("g"); svg.append(g);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - R() * 0.999)) * Math.cos(2 * Math.PI * R());
  const cx = PB.x + 108, cyA = PB.y + 112, cyM = PB.y + 228, pts = [];
  for (let i = 0; i < 80; i++) for (const [c, cy] of [[ALN, cyA], [MIS, cyM]]) {
    const x = cx + 44 * gauss(), y = cy + 36 * gauss();
    if (x > PB.x + 8 && x < PB.x + 200 && y > PB.y + 8 && y < PB.y + PB.h - 8) pts.push([x, y, c, R()]);
  }
  pts.sort((p, q) => p[3] - q[3]).forEach(([x, y, c]) => g.append(s("circle", { cx: x.toFixed(1), cy: y.toFixed(1), r: 3.4, fill: cls(c), class: "tcl-fdot" })));
  // the thing pointed at: the separation between the two clouds, marked by a bracket (not an arrow) and named beside it
  const bx = PB.x + 214;                                    // the label sits inside the plot box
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
  const svg = s("svg", { viewBox: FVB, class: "tcl-fut", role: "img",
    "aria-label": "A probe set of animal photographs only (bird, cat, deer, dog, frog, horse; no vehicles) fed to a ResNet. Their SLaTE embedding, coloured by class. Label: “how it processes animals”." });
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
  svg.append(tx(PB.x + PB.w / 2, PB.y + PB.h + 34, "tcl-aim", "“how it processes animals”", "middle"));
  return svg;
}

function future(body, figure) {
  const root = el("div", "tcl-future");
  const box = (head, svg) => { const b = el("div", "tcl-fbox"); b.append(el("div", "tcl-fh", head), svg); return b; };
  root.append(box("Class-specific probe sets", animalsFig()), box("Behaviour-specific probe sets", behaviourFig()));
  body.replaceChildren(root);
  // the list of further directions lives in talk.html under the figure; it becomes the third block, under the two sketches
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

// the results stations reuse the summary slide's pictures, cropped to the drawing (no heads, no names)
const crop = (svg, pad = 4) => { const bb = svg.getBBox(); svg.setAttribute("viewBox", `${bb.x - pad} ${bb.y - pad} ${bb.width + 2 * pad} ${bb.height + 2 * pad}`); };
const pic = (aria, cl = "") => s("svg", { class: "tcl-gl tcl-gl-r" + cl, role: "img", "aria-label": aria, viewBox: "0 0 10 10" });
// comparisons: ResNet-20 ≈ ResNet-56 ≠ VGG-16 at the last block, as on the summary slide
async function cmpGlyph(holder) {
  const svg = pic("Comparisons: the embeddings of three networks at the last block, two similar and one different (colour = class)", " tcl-gl-cmp");
  holder.append(svg);
  const [v, cl] = await Promise.all([view("depth-modes"), labels()]), S = 108, G = 44;
  TILES[0].nets.forEach((n, c) => {
    panel(svg, v, n.id, "b9", cl, c * (S + G), 0, S);
    if (c < 2) svg.append(tx(c * (S + G) + S + G / 2, S / 2 + 14, "tcl-rel", REL[c], "middle"));
  });
  crop(svg);
}
// clusters: through depth and through training, side by side
async function clGlyph(holder) {
  const svg = pic("Clusters of ResNet-20: through depth (one band per cluster, layers left to right) and through training (one column per cluster, training running downward); colour = class");
  holder.append(svg);
  const D = await clusterData(), g = s("g", { class: "tcl-what" }); svg.append(g);
  depthPic(g, D.depth, 0, Y2); trainPic(g, D.train, CW + 48, Y2);
  crop(svg);
}
// Coherent Modes: the walks of all layers averaged, one flat band per cluster
async function cmGlyph(holder) {
  const svg = pic("Coherent Modes: one flat band per cluster; colour = class");
  holder.append(svg);
  const D = await clusterData(), g = s("g", { class: "tcl-what" }); svg.append(g);
  cmPic(g, D.cm, 0, Y2);
  crop(svg);
}
// transformer LLMs: Pythia-1b and OLMo-1B at one middle layer
async function lmGlyph(holder) {
  const svg = pic(`Transformer LLMs: Pythia-1b and OLMo-1B at ${LM_SITE}, one dot per token, colour = text`);
  holder.append(svg);
  const v = await view("lm-depth").catch(() => null), PW = 150, G = 24, g = s("g", { class: "tcl-what" }); svg.append(g);
  ["pythia", "olmo"].forEach((id, k) => {
    const x0 = k * (PW + G);
    transformer(g, { x: x0 + 12, y: Y2 - 30, w: PW - 24, blocks: 6, tokens: 3, gap: 7, kind: "lm" });
    const j = v?.meta.nets.findIndex(n => n.id === id) ?? -1, a = v?.meta.sites.indexOf(LM_SITE) ?? -1;
    if (j >= 0 && a >= 0) lmPanel(g, v, j, a, x0, Y2, PW, CH); else g.append(s("rect", { x: x0, y: Y2, width: PW, height: CH, rx: 8, class: "tcl-panel" }));
  });
  crop(svg);
}

// Thank you: the talk's structure as one quiet strip, Problem → Cells → SLaTE → Results (four small pictures); links under it.
function leaveUp(body) {
  const root = el("div", "tcl-final");
  const strip = el("div", "tcl-strip");
  const station = (name, cl, ...kids) => { const st = el("div", "tcl-st" + cl); st.append(el("div", "tcl-sth", name)); const b = el("div", "tcl-stb"); b.append(...kids); st.append(b); return st; };
  const arr = () => el("span", "tcl-sarr");
  const res = el("div", "tcl-res"), jobs = [];
  [["Comparisons", cmpGlyph], ["Clusters", clGlyph], ["Coherent Modes", cmGlyph], ["Transformer LLMs", lmGlyph]].forEach(([nm, f]) => {
    const c = el("div", "tcl-rc"), h = el("div", "tcl-rp");
    c.append(el("div", "tcl-rh", nm), h); res.append(c); jobs.push([nm, f, h]);
  });
  strip.append(
    station("Problem", "", coarseGlyph()), arr(),
    station("Cells", "", cellsGlyph()), arr(),
    station("SLaTE", "", pipe(52, "tcl-grid")), arr(),
    station("Results", " tcl-st-res", res));
  const links = el("div", "tcl-links",
    `<a href="#primer">Primer</a><a href="#embedding">Viewer</a>` +
    `<a href="${BLOG}What-if-not-Circuits/" target="_blank" rel="noopener">Essay: What if not Circuits?</a>` +
    `<a href="${BLOG}Gradients-and-Circuits/" target="_blank" rel="noopener">Essay: Slouching Towards Interpretability</a>`);
  root.append(strip, links);
  body.replaceChildren(root);
  jobs.forEach(([nm, f, h]) => f(h).catch(e => console.error(`leave-up ${nm}:`, e)));
}

export const V2CLOSE = { agenda2, summary2, future, "leave-up": leaveUp };
