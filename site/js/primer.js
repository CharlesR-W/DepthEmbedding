// Primer tab: every figure on the page. A figure is a mount point written in content/primer.html,
//   <figure class="pfig" data-fig="NAME" ...><div class="pfig-body"></div><figcaption>…</figcaption></figure>
// and is built the first time it comes near the viewport. Real-data players replay positions exported from the
// viewer itself (site/primer/export_views.py -> assets/primer/views/); the toys come from site/primer/make_toys.py
// (assets/primer/toys.json), computed with the project's own kernel and through-depth operator.

// ------------------------------------------------------------------ words drawn by the figures (captions live in primer.html)
import { labKinds } from "./primer_lab.js";

const T = {
  play: "Play", pause: "Pause", reset: "Reset",
  open: "Open this in the viewer →",
  tracked: "Ringed image",
  reference: "reference", residual: "overall residual",
  layerOf: (name, i, n) => `${name} · layer ${i} of ${n}`,
  blockWords: { res: "resblock", block: "block", conv: "conv" },     // the viewer's b6 / c6, spelled out
  tapHint: "Point at or tap a dot to ring that image in every panel.",
  heroHint: "Each dot is the same test image in all four panels. Play moves through the network's layers.",
  stripPremise: "Premise: imagine two networks laying out the same 360 points in these two ways (here, one strip bent two ways).",
  stripA: "Network 1: rolled up", stripB: "Network 2: bent into an S",
  stripShared: (k, n) => `${k} of ${n} nearest neighbours are the same in both layouts`,
  stripDist: (a, b) => `Straight-line distance from A to B: ${a} strip-widths rolled, ${b} as an S`,
  stripKey: ["A, the chosen point", "its nearest neighbours", "B, far from A along the strip, close in the roll", "colour: straight-line distance from A (near → about 4 strip-widths or more)"],
  smoothA: "1 · Average with neighbours, repeatedly", smoothB1: "2 · Smoothest colouring", smoothB2: "Second smoothest", smoothC: "3 · Each point placed at its two values",
  rounds: n => n === 0 ? "A blob of colour on point A" : `Averaged ${n.toLocaleString("en")} time${n === 1 ? "" : "s"}`,
  avgOnce: "Average once", valuesOf: (x, y) => `A = (${x}, ${y})`,
  axis1: "colouring 1 →", axis2: "colouring 2 ↑", mode1: "mode 1 →", mode2: "mode 2 ↑",
  layers: "The toy network: the same 240 points at each of its 10 layers",
  toyStages: ["layer 1: one blob", "two pairs", "layer 10: four groups"],
  ownMap: "Each layer's own map", jointMap: "One map for the whole stack",
  lines: k => `Every point's mode-${k} value, layer by layer`,
  layer: i => `layer ${i}`,
  tie: "Coupling between layers", ties: ["weak", "default", "strong"],
  tieNote: [
    "Weak coupling (t*/16): a pattern settles on the layers where it is cheapest and all but vanishes on the others.",
    "Default coupling (t*): the cheapest pattern that tells images apart costs the same as the cheapest one that only changes with depth.",
    "Strong coupling (16 t*): every point moves less through depth, at the price of more roughness inside each layer.",
  ],
  stackWithin: "links inside a layer: a point's neighbours there", stackThread: "thread: the same point, followed up through the layers (three of ten shown)",
  setupImages: "the same 2,000 images", setupAt: "at", inViewer: s => `${s} in the viewer`, setupNet: "ResNet-20, read at 12 places (arcs: skip connections)", setupCloud: "each image is one point",
  setupNote: "clouds: two axes of per-layer PCA, aligned across layers",
  loading: "Loading…", failed: "This figure could not be loaded.",
};

// ------------------------------------------------------------------ small helpers
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
function parseCol(s) {
  s = s.trim();
  if (s[0] === "#") { let h = s.slice(1); if (h.length === 3) h = [...h].map(c => c + c).join(""); return [0, 2, 4].map(o => parseInt(h.slice(o, o + 2), 16)); }
  const m = s.match(/[\d.]+/g); return m ? m.slice(0, 3).map(Number) : [128, 128, 128];
}
const rgba = (c, a = 1) => `rgba(${Math.round(c[0])},${Math.round(c[1])},${Math.round(c[2])},${a})`;
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
let themeCache = null;
function theme() {
  if (themeCache) return themeCache;
  const cs = getComputedStyle(document.documentElement), v = n => parseCol(cs.getPropertyValue(n));
  const t = { bg: v("--bg"), surface: v("--surface"), fg: v("--fg"), mute: v("--mute"), line: v("--line"), accent: v("--accent"),
    cls: Array.from({ length: 10 }, (_, i) => v(`--c-class-${i}`)), set: Array.from({ length: 8 }, (_, i) => v(`--c-set-${i}`)),
    neg: v("--c-neg"), mid: v("--c-mid"), pos: v("--c-pos") };
  t.dark = t.bg[0] + t.bg[1] + t.bg[2] < 380;
  t.faint = mix(t.surface, t.fg, t.dark ? 0.22 : 0.16);             // the "far" / "nothing here" end of a ramp
  t.seq = x => mix(t.accent, t.faint, clamp(x, 0, 1));             // 0 = near (accent) ... 1 = far (faint)
  t.div = x => x < 0 ? mix(t.faint, t.neg, clamp(-x, 0, 1)) : mix(t.faint, t.pos, clamp(x, 0, 1));
  if (t.dark) { t.neg = mix(t.neg, [120, 180, 255], 0.55); t.pos = mix(t.pos, [255, 120, 110], 0.5); }
  return (themeCache = t);
}
addEventListener("themechange", () => { themeCache = null; });

// monotone cubic between samples (the viewer's playback interpolation, js/embedding.js: herm)
function herm(ym, y0, y1, yp, t) {
  const d0 = y1 - y0, dm = ym === undefined ? d0 : y0 - ym, dp = yp === undefined ? d0 : yp - y1;
  const s0 = dm * d0 <= 0 ? 0 : 2 * dm * d0 / (dm + d0), s1 = d0 * dp <= 0 ? 0 : 2 * d0 * dp / (d0 + dp);
  const t2 = t * t, t3 = t2 * t;
  return (2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * s0 + (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * s1;
}

// a canvas that fills its CSS box; size() returns a context scaled to CSS pixels
class Cv {
  constructor(parent, cls, aspect) {
    this.el = el("canvas", cls); if (aspect) this.el.style.aspectRatio = String(aspect);
    parent.append(this.el); this.ctx = this.el.getContext("2d");
  }
  size() {
    const w = Math.max(1, this.el.clientWidth), h = Math.max(1, this.el.clientHeight), d = Math.min(devicePixelRatio || 1, 2);
    if (this.el.width !== Math.round(w * d) || this.el.height !== Math.round(h * d)) { this.el.width = Math.round(w * d); this.el.height = Math.round(h * d); }
    this.w = w; this.h = h; this.ctx.setTransform(d, 0, 0, d, 0, 0); this.ctx.clearRect(0, 0, w, h);
    return this.ctx;
  }
  // the CSS size, without touching what is drawn (for hit tests)
  measure() { this.w = Math.max(1, this.el.clientWidth); this.h = Math.max(1, this.el.clientHeight); }
  // pointer position in CSS pixels
  at(e) { const r = this.el.getBoundingClientRect(), k = this.el.offsetWidth / (r.width || 1) || 1; return [(e.clientX - r.left) * k, (e.clientY - r.top) * k]; }   // k: a scaled ancestor (the talk's zoom)
}
function dot(g, x, y, r) { g.moveTo(x + r, y); g.arc(x, y, r, 0, 6.2832); }
function text(g, s, x, y, col, opt = {}) {
  g.font = `${opt.weight || 400} ${opt.size || 12}px Inter, system-ui, sans-serif`; g.fillStyle = col;
  g.textAlign = opt.align || "left"; g.textBaseline = opt.base || "alphabetic"; g.fillText(s, x, y);
}
function button(parent, label, cls = "") { const b = el("button", `pf-btn ${cls}`.trim(), label); b.type = "button"; parent.append(b); return b; }
function segmented(parent, labels, onPick, picked = 0, name = "") {
  const seg = el("div", "pf-seg"); seg.setAttribute("role", "group"); if (name) seg.setAttribute("aria-label", name);
  const bs = labels.map((l, i) => { const b = button(seg, l, "pf-segb"); b.setAttribute("aria-pressed", String(i === picked)); b.addEventListener("click", () => { bs.forEach((x, j) => x.setAttribute("aria-pressed", String(j === i))); onPick(i); }); return b; });
  parent.append(seg); return seg;
}
function keyRow(parent, items) {       // a legend: [{swatch: css colour | null, ring: bool, dash: bool, label}]
  const k = el("div", "pf-key");
  for (const it of items) {
    const s = el("span", "pf-keyi"), m = el("i", "pf-sw" + (it.kind ? ` pf-sw-${it.kind}` : ""));
    if (it.col) m.style.setProperty("--sw", it.col);
    s.append(m, document.createTextNode(it.label)); k.append(s);
  }
  parent.append(k); return k;
}

// ------------------------------------------------------------------ data
const cache = new Map();
const once = (key, fn) => { if (!cache.has(key)) { const p = fn().catch(e => { cache.delete(key); throw e; }); cache.set(key, p); } return cache.get(key); };
async function getJson(url) { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); return r.json(); }
async function gunzip(url) {
  const r = await fetch(url); if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}
const toys = () => once("toys", () => getJson("assets/primer/toys.json"));
const probe = () => once("probe", async () => {
  const [meta, lab] = await Promise.all([getJson("d/meta.json"), fetch("d/labels.bin").then(r => r.arrayBuffer())]);
  const sprite = new Image(); sprite.src = "d/sprite.webp";
  await sprite.decode().catch(() => {});
  return { classes: meta.classes, cols: meta.sprite_cols, labels: new Uint8Array(lab), sprite, n: meta.n };
});
const view = id => once(`view:${id}`, async () => {
  const [meta, buf] = await Promise.all([getJson(`assets/primer/views/${id}.json`), gunzip(`assets/primer/views/${id}.bin.gz`)]);
  const data = new Int16Array(buf), La = meta.sites.length, N = meta.n;
  if (data.length !== meta.nets.length * La * N * 2) throw new Error(`view ${id}: unexpected size`);
  // one zoom for the whole view: the 99.5th percentile radius over every network and layer (a sample of points)
  const rs = [];
  for (let j = 0; j < meta.nets.length; j++) for (let a = 0; a < La; a++) for (let i = 0; i < N; i += 5) { const o = ((j * La + a) * N + i) * 2; rs.push(Math.hypot(data[o], data[o + 1])); }
  rs.sort((x, y) => x - y);
  // and one per (network, layer), so a player can keep the clouds in frame as they shrink with depth
  const zs = meta.nets.map((_, j) => Array.from({ length: La }, (_, a) => { const r = []; for (let i = 0; i < N; i += 3) { const o = ((j * La + a) * N + i) * 2; r.push(Math.hypot(data[o], data[o + 1])); } r.sort((x, y) => x - y); return r[Math.floor(0.99 * (r.length - 1))] || 1; }));
  return { meta, data, La, N, zoom: rs[Math.floor(0.995 * (rs.length - 1))] || 1, zs };
});
function thumb(g, pr, i, x, y, s) {
  const c = pr.sprite.naturalWidth / pr.cols; if (!c) return;
  g.imageSmoothingEnabled = false; g.drawImage(pr.sprite, (i % pr.cols) * c, Math.floor(i / pr.cols) * c, c, c, x, y, s, s); g.imageSmoothingEnabled = true;
}

// ------------------------------------------------------------------ figure base: lazy start, redraw on resize / theme, play loop
class Fig {
  constructor(fig, body) { this.fig = fig; this.body = body; this.visible = false; this.playing = false; this.queued = false; }
  redraw() { if (this.queued) return; this.queued = true; requestAnimationFrame(() => { this.queued = false; if (this.ready) this.draw(); }); }
  setVisible(v) { this.visible = v; if (v) { this.redraw(); if (this.playing) this.loop(); if (this.onShow) this.onShow(); } }
  play(on) { this.playing = on; this.last = 0; if (this.playBtn) { this.playBtn.textContent = this.minimal ? (on ? "Pause" : "Play") : (on ? T.pause : T.play); this.playBtn.setAttribute("aria-pressed", String(on)); } if (on) this.loop(); }
  loop() {
    if (this.looping) return; this.looping = true;
    const step = now => {
      if (!this.playing || !this.visible) { this.looping = false; return; }
      const dt = this.last ? Math.min(0.1, (now - this.last) / 1000) : 0; this.last = now;
      this.tick(dt); this.draw(); requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }
}

// the viewer's short layer names, spelled out: b6 is "resblock 6" in a ResNet and "block 6" in a transformer or ConvNeXt,
// c6 is "conv 6"; in "b14 → b15" the word is given once
function nice(name, netId = "") {
  const w = /^(vit|cnxt)/.test(netId) ? T.blockWords.block : T.blockWords.res; let first = true;
  return String(name).replace(/\b([bc])(\d+)\b/g, (m, k, n) => { const out = first ? `${k === "c" ? T.blockWords.conv : w} ${n}` : n; first = false; return out; });
}

// ------------------------------------------------------------------ real data: networks side by side through depth
class Player extends Fig {
  async init() {
    const d = this.fig.dataset;
    this.ids = (d.views || d.view).split(",").map(s => s.trim());
    this.labels = (d.viewLabels || "").split("|").map(s => s.trim());
    this.only = d.nets ? d.nets.split(",").map(s => s.trim()) : null;
    this.hero = d.size === "hero"; this.small = d.size === "small"; this.minimal = d.minimal !== undefined;
    this.loops = this.hero || d.autoplay !== undefined;     // hero, or opt-in data-autoplay: play by itself when shown, loop
    this.pr = await probe();
    const root = this.root = el("div", "pf-player" + (this.small ? " pf-small" : ""));
    if (this.hero && !this.minimal) root.append(el("div", "pf-hint", T.heroHint));
    const bar = el("div", "pf-bar");
    this.playBtn = button(bar, this.minimal ? "Play" : T.play, "pf-play");
    this.playBtn.addEventListener("click", () => { if (!this.v) return; this.userPaused = this.playing; if (!this.playing && (!this.moved || this.depth >= this.v.La - 1 - 1e-6)) this.depth = 0; this.moved = true; this.play(!this.playing); });
    const sw = el("div", "pf-slide");
    this.range = el("input", "pf-range"); Object.assign(this.range, { type: "range", min: 0, step: 0.01, value: 0 }); this.range.setAttribute("aria-label", "Layer");
    if (this.minimal) this.range.setAttribute("data-scrub", "");   // talk: the deck's footer scrub slot stands in for it (talk.js)
    this.ticks = el("div", "pf-ticks");
    sw.append(this.range, this.ticks); bar.append(sw);
    this.where = el("div", "pf-where"); bar.append(this.where);
    this.range.addEventListener("input", () => { if (!this.v) return; this.play(false); this.userPaused = true; this.moved = true; this.depth = +this.range.value; this.draw(); });
    root.append(bar);
    if (this.ids.length > 1) this.seg = segmented(root, this.ids.map((id, i) => this.labels[i] || id), i => this.setView(this.ids[i]), 0, "What is plotted");
    this.grid = el("div", "pf-panels"); root.append(this.grid);
    const foot = el("div", "pf-foot");
    this.legend = el("div", "pf-key pf-classes"); foot.append(this.legend);
    const tr = this.trackEl = el("div", "pf-track"); this.thumbCv = el("canvas", "pf-thumb"); this.thumbCv.width = this.thumbCv.height = 64;
    this.trackText = el("span"); tr.append(this.thumbCv, this.trackText); foot.append(tr);
    this.link = el("a", "pf-open", T.open); foot.append(this.link);
    root.append(foot);
    if (this.minimal && d.minimalNote !== "none") bar.append(el("div", "pf-min-note", d.minimalNote || "one dot = one image · colour = class"));
    this.body.replaceChildren(root);
    this.sel = Math.max(0, this.pr.labels.indexOf(7));      // a horse, by default
    const segs = this.seg ? [...this.seg.children] : []; segs.forEach(b => { b.disabled = true; });
    await this.setView(this.ids[0]);
    segs.forEach(b => { b.disabled = false; });
    this.ready = true;
    if (this.loops && !reduced()) { this.auto = true; if (this.visible) this.play(true); }
    this.draw();
  }
  onShow() { if (this.auto && !this.userPaused && !this.playing && this.ready) this.play(true); }
  async setView(id) {
    const want = this.want = id; let v;
    try { v = await view(id); } catch (e) { console.error(`primer view ${id}:`, e); if (!this.v) throw e; }
    if (this.want !== want) return;                                    // a later choice was made while this one loaded
    if (!v) { const k = this.ids.indexOf(this.id); if (this.seg) [...this.seg.children].forEach((b, j) => b.setAttribute("aria-pressed", String(j === k))); return; }
    const frac = this.v ? this.depth / (this.v.La - 1) : null, m = v.meta;
    this.v = v; this.id = id;
    this.idx = m.nets.map((n, j) => j).filter(j => !this.only || this.only.includes(m.nets[j].id));
    this.range.max = v.La - 1;
    this.depth = frac === null ? (this.loops ? 0 : Math.max(0, v.La - 3)) : Math.round(frac * (v.La - 1));
    this.ticks.replaceChildren(...m.sites.map((s, a) => { const t = el("span", "pf-tick", this.minimal ? "" : (a === 0 || a === v.La - 1 || (v.La > 6 && a === Math.round((v.La - 1) / 2)) ? nice(s, m.nets[0].id) : "")); t.style.left = `${100 * a / (v.La - 1)}%`; return t; }));
    this.grid.replaceChildren(); this.panels = [];
    this.grid.dataset.n = this.idx.length;
    for (const j of this.idx) {
      const n = m.nets[j], p = el("div", "pf-panel"), h = el("div", "pf-ptitle");
      const nm = el("b", null, n.label), res = el("span", "pf-psub"), sub = el("span", "pf-psub");
      res.textContent = this.minimal ? "" : n.sub != null ? n.sub : this.only ? "" : n.resid == null ? T.reference : `${T.residual} ${n.resid.toFixed(2)}`;
      const subs = el("span", "pf-psubs"); subs.append(res, sub); h.append(nm, subs); p.append(h);
      const cv = new Cv(p, "pf-cv", m.aspect || 1);
      cv.el.addEventListener("click", e => this.pick(cv, j, e));
      cv.el.addEventListener("pointermove", e => { if (e.pointerType === "mouse") this.pick(cv, j, e, 9); });
      cv.el.addEventListener("pointerleave", () => { if (this.minimal && this.hoverSel != null) { this.hoverSel = null; this.draw(); } });
      this.grid.append(p); this.panels.push({ j, n, cv, sub });
    }
    // optional view fields (a non-CIFAR view, e.g. lm-depth): labels/classes, palette "set", frame, aspect, dot, thumb, where, href
    this.lab = m.labels ? { classes: m.classes, labels: m.labels } : this.pr;
    this.byClass = Array.from({ length: this.lab.classes.length }, () => []);
    for (let i = 0; i < v.N; i++) this.byClass[this.lab.labels[i]].push(i);
    this.trackEl.hidden = m.thumb === false;
    this.legendDrawn = false;
    if (this.ready) this.draw();
  }
  tick(dt) {
    const end = this.v.La - 1;
    if (this.hold > 0) { this.hold -= dt; if (this.hold <= 0 && this.depth >= end) this.depth = 0; return; }
    this.depth = Math.min(end, this.depth + dt / 0.75);
    if (this.depth >= end) { if (this.loops) this.hold = 1.6; else this.play(false); }
  }
  // the zoom at the current depth: the largest cloud among the shown networks fills the panel (same zoom in every panel)
  zoom() {
    const { zs, La } = this.v, a = clamp(Math.floor(this.depth), 0, La - 2), t = clamp(this.depth - a, 0, 1);
    let z = 0; for (const j of this.idx) z = Math.max(z, zs[j][a] + (zs[j][a + 1] - zs[j][a]) * t);
    return z || this.v.zoom;
  }
  // screen position of point i of network j at the current depth
  xy(j, i, sc, cx, cy, sy = sc) {
    const { data, La, N } = this.v, a = clamp(Math.floor(this.depth), 0, La - 2), t = clamp(this.depth - a, 0, 1), o = (j * La + a) * N * 2 + i * 2, s = N * 2;
    const f = c => t < 1e-4 ? data[o + c] : t > 1 - 1e-4 ? data[o + s + c] : herm(a > 0 ? data[o - s + c] : undefined, data[o + c], data[o + s + c], a + 2 < La ? data[o + 2 * s + c] : undefined, t);
    return [cx + sc * f(0), cy - sy * f(1)];
  }
  // the x and y scales of a w x h panel: the view's per-layer frame [Rx, Ry] fills it (less 12 px), else the shared zoom
  scales(w, h) {
    const fr = this.v.meta.frame;
    if (!fr) { const sc = Math.min(w, h) * 0.44 / this.zoom(); return [sc, sc]; }
    const La = this.v.La, a = clamp(Math.floor(this.depth), 0, La - 2), t = clamp(this.depth - a, 0, 1), R = c => fr[a][c] + (fr[a + 1][c] - fr[a][c]) * t;
    return [(w / 2 - 12) / R(0), (h / 2 - 12) / R(1)];
  }
  pick(cv, j, e, reach = 18) {
    if (this.v.meta.thumb === false) return;
    const [mx, my] = cv.at(e), [sc, sy] = this.scales(cv.w, cv.h); let best = -1, bd = reach * reach;
    for (let i = 0; i < this.v.N; i++) { const [x, y] = this.xy(j, i, sc, cv.w / 2, cv.h / 2, sy), d = (x - mx) ** 2 + (y - my) ** 2; if (d < bd) { bd = d; best = i; } }
    if (this.minimal) { if (best !== this.hoverSel) { this.hoverSel = best < 0 ? null : best; this.draw(); } return; }
    if (best >= 0 && best !== this.sel) { this.sel = best; this.draw(); }
  }
  draw() {
    const th = theme(), v = this.v, m = v.meta, a0 = clamp(Math.round(this.depth), 0, v.La - 1);
    this.range.value = this.depth;
    this.where.textContent = this.minimal ? "" : m.where ? m.where[a0] : T.layerOf(nice(m.sites[a0], m.nets[0].id), a0 + 1, v.La);
    if (this.fig.dataset.emitDepth !== undefined) this.fig.dispatchEvent(new CustomEvent("pf-depth", { detail: { depth: this.depth, La: v.La } }));   // opt-in: talk slide t-lineup
    if (this.linkAt !== `${this.id}:${a0}`) { this.linkAt = `${this.id}:${a0}`; this.link.href = m.href || `${m.hash}&depth=${a0}`; }
    const pal = m.palette === "set" ? th.set : th.cls;
    for (const p of this.panels) {
      const g = p.cv.size(), w = p.cv.w, h = p.cv.h, [sc, scy] = this.scales(w, h), cx = w / 2, cy = h / 2;
      g.strokeStyle = rgba(th.line, 1); g.lineWidth = 1; g.beginPath(); g.moveTo(cx, 6); g.lineTo(cx, h - 6); g.moveTo(6, cy); g.lineTo(w - 6, cy); g.stroke();
      const r = m.dot || clamp(w / 230, 1.05, 2.1), fr = !!m.frame, edge = [];
      for (let c = 0; c < this.byClass.length; c++) {
        g.fillStyle = rgba(pal[c], 0.8); g.beginPath();
        for (const i of this.byClass[c]) {
          const [x, y] = this.xy(p.j, i, sc, cx, cy, scy);
          if (fr && (x < 11 || x > w - 11 || y < 11 || y > h - 11)) { edge.push(c, clamp(x, 12, w - 12), clamp(y, 12, h - 12)); continue; }   // beyond the frame: open circle on its edge
          dot(g, x, y, r);
        }
        g.fill();
      }
      g.lineWidth = 1.2;
      for (let k = 0; k < edge.length; k += 3) { g.strokeStyle = rgba(pal[edge[k]], 0.9); g.beginPath(); dot(g, edge[k + 1], edge[k + 2], r); g.stroke(); }
      if (m.thumb === false) { p.sub.textContent = ""; continue; }
      const ring = this.minimal ? this.hoverSel : this.sel;
      if (this.minimal && ring == null) { p.sub.textContent = ""; continue; }
      const [sx, sy] = this.xy(p.j, ring, sc, cx, cy, scy), selCol = rgba(pal[this.lab.labels[ring]], 1);
      if (sx < 4 || sx > w - 4 || sy < 4 || sy > h - 4) {
        const ex = clamp(sx, 12, w - 12), ey = clamp(sy, 12, h - 12), ang = Math.atan2(sy - ey, sx - ex);
        g.save(); g.translate(ex, ey); g.rotate(ang); g.beginPath(); g.moveTo(8, 0); g.lineTo(-5, -6.5); g.lineTo(-5, 6.5); g.closePath();
        g.fillStyle = selCol; g.fill(); g.lineWidth = 1.5; g.strokeStyle = rgba(th.fg, 1); g.stroke(); g.restore();
      } else {
        g.lineWidth = 3.5; g.strokeStyle = rgba(th.bg, 0.9); g.beginPath(); dot(g, sx, sy, 8); g.stroke();
        g.lineWidth = 2; g.strokeStyle = rgba(th.fg, 1); g.beginPath(); dot(g, sx, sy, 8); g.stroke();
        g.fillStyle = selCol; g.beginPath(); dot(g, sx, sy, 3.2); g.fill();
      }
      p.sub.textContent = this.minimal ? "" : `at ${p.n.pos ? nice(p.n.pos[a0], p.n.id) : ""}`;
    }
    if (this.minimal) { this.legend.replaceChildren(); this.trackEl.hidden = true; this.link.hidden = true; }
    if (!this.legendDrawn && !this.minimal) {
      this.legend.replaceChildren(...(m.labels ? [el("span", "pf-keyi", "colour = source text:")] : []), ...this.lab.classes.map((c, k) => { const s = el("span", "pf-keyi"), i = el("i", "pf-sw"); i.dataset.cls = k; s.append(i, document.createTextNode(c)); return s; }));
      this.legendDrawn = true;
    }
    this.legend.querySelectorAll("i").forEach(i => { i.style.setProperty("--sw", rgba(pal[+i.dataset.cls])); });
    if (!this.minimal && m.thumb !== false && this.drawnSel !== this.sel) {
      const g = this.thumbCv.getContext("2d"); g.clearRect(0, 0, 64, 64); thumb(g, this.pr, this.sel, 0, 0, 64);
      this.trackText.textContent = `${T.tracked}: ${this.lab.classes[this.lab.labels[this.sel]]}.${this.small ? "" : " " + T.tapHint}`; this.drawnSel = this.sel;
    }
  }
}

// ------------------------------------------------------------------ diagram: images -> network -> clouds
class Setup extends Fig {
  async init() {
    const [pr, v] = await Promise.all([probe(), view("depth-pca")]);
    this.body.replaceChildren(); this.cv = new Cv(this.body, "pf-cv pf-setup");
    this.pr = pr; this.v = v;
    this.pickI = [0, 3, 7, 8].map(c => Math.max(0, pr.labels.indexOf(c)));                // four probe images of different classes
    this.at = [0, Math.round((v.La - 1) * 0.55), v.La - 3];                               // three recorded layers: early, middle, late
    this.ready = true; this.resize(); this.draw();
  }
  resize() { const w = this.body.clientWidth; this.cv.el.style.height = `${Math.round(w < 560 ? w * 0.3 + 220 : clamp(w * 0.5 + 12, 332, 512))}px`; }
  draw() {
    this.resize();
    const g = this.cv.size(), th = theme(), w = this.cv.w, h = this.cv.h, v = this.v, m = v.meta, narrow = w < 560;
    const marks = [th.set[0], th.set[1], th.set[2], th.set[3]];
    // row 1: the images
    const ts = narrow ? 34 : 44, gap = 8, rowW = 4 * ts + 3 * gap + 34, x0 = (w - rowW) / 2, y0 = 20;
    text(g, T.setupImages, w / 2, 12, rgba(th.mute), { align: "center", size: 12 });
    this.pickI.forEach((i, k) => {
      const x = x0 + k * (ts + gap); thumb(g, this.pr, i, x, y0, ts);
      g.lineWidth = 2.5; g.strokeStyle = rgba(marks[k]); g.strokeRect(x - 1.5, y0 - 1.5, ts + 3, ts + 3);
    });
    text(g, "…", x0 + 4 * (ts + gap) + 4, y0 + ts * 0.62, rgba(th.mute), { size: 20 });
    // row 2: the network as a row of slabs
    const ny = y0 + ts + (narrow ? 56 : 52), nh = narrow ? 34 : 40, L = m.sites.length, pad = narrow ? 6 : 24, sw = (w - 2 * pad) / L;
    g.strokeStyle = rgba(th.mute, 0.9); g.lineWidth = 1.2; g.beginPath(); const ah = ny - 3, ax = pad + sw / 2, ay = y0 + ts + 14; g.moveTo(w / 2, y0 + ts + 6); g.lineTo(w / 2, ay); g.lineTo(ax, ay); g.lineTo(ax, ah - 7); g.stroke();
    g.fillStyle = rgba(th.mute, 0.9); g.beginPath(); g.moveTo(ax - 5, ah - 8); g.lineTo(ax + 5, ah - 8); g.lineTo(ax, ah); g.fill();
    for (let l = 0; l < L; l++) {
      const x = pad + l * sw + 2, on = this.at.includes(l);
      g.fillStyle = on ? rgba(th.accent, th.dark ? 0.28 : 0.16) : rgba(th.fg, 0.06); g.strokeStyle = on ? rgba(th.accent) : rgba(th.line);
      g.lineWidth = on ? 1.6 : 1; g.beginPath(); g.roundRect(x, ny, sw - 4, nh, 5); g.fill(); g.stroke();
      const blk = /^b(\d+)$/.exec(m.sites[l]);
      text(g, blk ? blk[1] : m.sites[l], x + (sw - 4) / 2, ny + nh / 2 + 4, on ? rgba(th.fg) : rgba(th.mute), { align: "center", size: narrow ? 9.5 : 11.5, weight: on ? 600 : 400 });
      if (blk) {                                                   // a residual block: its skip connection arcs over it
        g.strokeStyle = rgba(th.mute, 0.9); g.lineWidth = 1.1; g.beginPath(); g.moveTo(x - 2, ny + 3); g.bezierCurveTo(x - 2, ny - 13, x + sw - 2, ny - 13, x + sw - 2, ny + 3); g.stroke();
      }
    }
    text(g, T.setupNet, w / 2, ny - 17, rgba(th.mute), { size: narrow ? 11.5 : 12, align: "center" });
    // row 3: a cloud under three of the layers
    const cyTop = ny + nh + (narrow ? 26 : 34), cs = Math.min((w - 2 * pad - 2 * 14) / 3, h - cyTop - (narrow ? 60 : 46)), ref = 0, free = w - 2 * pad - 3 * cs;
    this.at.forEach((a, k) => {
      const cx = pad + free / 6 + cs / 2 + k * (cs + free / 3), cy = cyTop + cs / 2, sx = pad + a * sw + sw / 2;
      g.strokeStyle = rgba(th.accent, 0.8); g.lineWidth = 1.2; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(sx, ny + nh + 2); g.lineTo(cx, cyTop - 2); g.stroke(); g.setLineDash([]);
      g.fillStyle = rgba(th.surface); g.strokeStyle = rgba(th.line); g.lineWidth = 1; g.beginPath(); g.roundRect(cx - cs / 2, cyTop, cs, cs, 8); g.fill(); g.stroke();
      const sc = cs * 0.44 / v.zoom, o = (ref * v.La + a) * v.N * 2;
      g.fillStyle = rgba(th.mute, th.dark ? 0.55 : 0.45); g.beginPath();
      for (let i = 0; i < v.N; i += 2) dot(g, cx + sc * v.data[o + i * 2], cy - sc * v.data[o + i * 2 + 1], 1.1);
      g.fill();
      this.pickI.forEach((i, q) => {
        const x = cx + sc * v.data[o + i * 2], y = cy - sc * v.data[o + i * 2 + 1];
        g.fillStyle = rgba(marks[q]); g.strokeStyle = rgba(th.bg); g.lineWidth = 1.5; g.beginPath(); dot(g, x, y, 5); g.fill(); g.stroke();
      });
      const full = nice(m.sites[a], "r20"), short = full === m.sites[a] ? "" : `(${T.inViewer(m.sites[a])})`;
      if (narrow || !short) { text(g, `${T.setupAt} ${full}`, cx, cyTop + cs + 16, rgba(th.fg), { align: "center", size: 12, weight: 600 }); if (short) text(g, short, cx, cyTop + cs + 30, rgba(th.mute), { align: "center", size: 10.5 }); }
      else { const a1 = `${T.setupAt} ${full} `; g.font = `600 12px Inter, system-ui, sans-serif`; const w1 = g.measureText(a1).width; g.font = `400 12px Inter, system-ui, sans-serif`; const w2 = g.measureText(short).width, x0 = cx - (w1 + w2) / 2;
        text(g, a1, x0, cyTop + cs + 16, rgba(th.fg), { size: 12, weight: 600 }); text(g, short, x0 + w1, cyTop + cs + 16, rgba(th.mute), { size: 12 }); }
    });
    text(g, narrow ? T.setupNote : `${T.setupCloud} · ${T.setupNote}`, w / 2, h - 4, rgba(th.mute), { align: "center", size: narrow ? 10.5 : 12 });
  }
}

// ------------------------------------------------------------------ toy strip: neighbours survive bending, distances do not
function nearest(pts, mx, my, map, lim = 24) {
  let best = -1, bd = lim * lim;
  for (let i = 0; i < pts.length; i++) { const [x, y] = map(pts[i]), d = (x - mx) ** 2 + (y - my) ** 2; if (d < bd) { bd = d; best = i; } }
  return best;
}
const fit = (cv, ax, ay, pad = 14) => {          // map [-ax, ax] x [-ay, ay] into the canvas, keeping the aspect
  const s = Math.min((cv.w - 2 * pad) / (2 * ax), (cv.h - 2 * pad) / (2 * ay));
  return p => [cv.w / 2 + s * p[0], cv.h / 2 - s * p[1]];
};
class StripNbrs extends Fig {
  async init() {
    const S = this.S = (await toys()).strip;
    const root = el("div", "pf-strip2");
    this.pa = this.panel(root, T.stripA, 1, S.a); this.pb = this.panel(root, T.stripB, 1.9, S.b);
    this.out = el("div", "pf-readout"); this.out2 = el("div", "pf-readout pf-dim");
    const th = theme();
    this.body.replaceChildren(el("div", "pf-hint", T.stripPremise), root, this.out, this.out2);
    this.key = keyRow(this.body, [{ kind: "a", label: T.stripKey[0] }, { kind: "ring", label: T.stripKey[1] }, { kind: "b", label: T.stripKey[2] }, { kind: "ramp", label: T.stripKey[3] }]);
    this.body.classList.add("pf-plain");
    this.sel = S.u.findIndex(u => u > 0.3);       // on the inner turn, facing the outer one
    this.ready = true; this.draw();
  }
  panel(root, title, aspect, pts) {
    const p = el("div", "pf-panel"); p.append(el("div", "pf-ptitle", title));
    const cv = new Cv(p, "pf-cv", aspect); root.append(p);
    const ay = Math.max(...pts.map(q => Math.abs(q[1]))), o = { cv, pts, ay: Math.max(ay, 0.3) };
    const pick = e => { cv.measure(); const [mx, my] = cv.at(e), i = nearest(pts, mx, my, fit(cv, 1, o.ay)); if (i >= 0 && i !== this.sel) { this.sel = i; this.draw(); } else if (i >= 0) this.draw(); };
    cv.el.addEventListener("click", pick);
    cv.el.addEventListener("pointermove", e => { if (e.pointerType === "mouse") pick(e); });
    return o;
  }
  draw() {
    const S = this.S, th = theme(), A = this.sel;
    // B: far along the strip, but the closest such point by straight line in the roll
    const d = (P, i, j) => Math.hypot(P[i][0] - P[j][0], P[i][1] - P[j][1]);
    let B = -1, bd = Infinity;
    for (let i = 0; i < S.n; i++) if (Math.abs(S.u[i] - S.u[A]) > 0.22) { const x = d(S.a, A, i); if (x < bd) { bd = x; B = i; } }
    const far = 0.9 * S.unitA / S.width;          // in strip widths: the same colour range in both layouts
    const one = (o, nn, unit) => {
      const g = o.cv.size(), map = fit(o.cv, 1, o.ay), r = clamp(o.cv.w / 120, 2.2, 4.2);
      for (let i = 0; i < S.n; i++) { const [x, y] = map(o.pts[i]); g.fillStyle = rgba(th.seq(Math.pow(d(o.pts, A, i) * unit / S.width / far, 1.5)), 0.95); g.beginPath(); dot(g, x, y, r); g.fill(); }
      g.strokeStyle = rgba(th.fg); g.lineWidth = 1.6;
      for (const i of nn[A]) { const [x, y] = map(o.pts[i]); g.beginPath(); dot(g, x, y, r + 2.6); g.stroke(); }
      const [ax, ay] = map(o.pts[A]), [bx, by] = map(o.pts[B]);
      g.setLineDash([4, 4]); g.strokeStyle = rgba(th.fg, 0.75); g.lineWidth = 1.3; g.beginPath(); g.moveTo(ax, ay); g.lineTo(bx, by); g.stroke(); g.setLineDash([]);
      g.fillStyle = rgba(th.fg); g.beginPath(); dot(g, ax, ay, r + 3); g.fill();
      g.fillStyle = rgba(th.bg); g.strokeStyle = rgba(th.fg); g.lineWidth = 2; g.beginPath(); dot(g, bx, by, r + 2.4); g.fill(); g.stroke();
      const lab = (s, x, y) => { g.lineWidth = 3.5; g.strokeStyle = rgba(th.bg, 0.9); g.font = "700 14px Inter, system-ui, sans-serif"; g.textAlign = "left"; g.textBaseline = "alphabetic"; g.strokeText(s, x + 9, y - 8); text(g, s, x + 9, y - 8, rgba(th.fg), { size: 14, weight: 700 }); };
      lab("A", ax, ay); lab("B", bx, by);
    };
    one(this.pa, S.nnA, S.unitA); one(this.pb, S.nnB, S.unitB);
    const f = (P, unit) => (d(P, A, B) * unit / S.width).toFixed(1);
    this.out.textContent = T.stripShared(S.shared[A], S.k);
    this.out2.textContent = T.stripDist(f(S.a, S.unitA), f(S.b, S.unitB));
  }
}

// ------------------------------------------------------------------ toy strip: averaging -> smooth colourings -> coordinates
class StripSmooth extends Fig {
  async init() {
    const S = this.S = (await toys()).strip;
    const root = el("div", "pf-smooth");
    const mk = (title, aspect, cls) => { const p = el("div", `pf-panel ${cls}`); const t = el("div", "pf-ptitle", title); p.append(t); const cv = new Cv(p, "pf-cv", aspect); root.append(p); return { p, cv, t }; };
    this.A = mk(T.smoothA, 1, "pf-sa"); this.B1 = mk(T.smoothB1, 1, "pf-sb"); this.B2 = mk(T.smoothB2, 1, "pf-sb"); this.C = mk(T.smoothC, 1, "pf-sc");
    const bar = el("div", "pf-bar pf-inbar");
    this.playBtn = button(bar, T.play, "pf-play"); this.stepBtn = button(bar, T.avgOnce); this.resetBtn = button(bar, T.reset);
    this.count = el("span", "pf-where"); bar.append(this.count); this.A.p.append(bar);
    this.vals = el("div", "pf-readout"); this.C.p.append(this.vals);
    this.body.replaceChildren(root); this.body.classList.add("pf-plain");
    this.playBtn.addEventListener("click", () => { if (!this.playing && this.rounds >= 3000) this.resetHeat(); this.play(!this.playing); });
    this.stepBtn.addEventListener("click", () => { this.play(false); this.average(1); this.draw(); });
    this.resetBtn.addEventListener("click", () => { this.play(false); this.resetHeat(); this.draw(); });
    for (const o of [this.A, this.B1, this.B2]) o.cv.el.addEventListener("click", e => { o.cv.measure(); const [mx, my] = o.cv.at(e), i = nearest(S.a, mx, my, fit(o.cv, 1, 1)); if (i >= 0) { this.sel = i; this.resetHeat(); this.draw(); } });
    this.C.cv.el.addEventListener("click", e => { this.C.cv.measure(); const [mx, my] = this.C.cv.at(e), i = nearest(this.mpts(), mx, my, this.cmap()); if (i >= 0) { this.sel = i; this.resetHeat(); this.draw(); } });
    for (const o of [this.B1, this.B2]) o.cv.el.addEventListener("pointermove", e => { if (e.pointerType !== "mouse") return; o.cv.measure(); const [mx, my] = o.cv.at(e), i = nearest(S.a, mx, my, fit(o.cv, 1, 1), 14); if (i >= 0 && i !== this.sel) { this.sel = i; this.resetHeat(); this.draw(); } });
    this.C.cv.el.addEventListener("pointermove", e => { if (e.pointerType !== "mouse") return; this.C.cv.measure(); const [mx, my] = this.C.cv.at(e), i = nearest(this.mpts(), mx, my, this.cmap(), 14); if (i >= 0 && i !== this.sel) { this.sel = i; this.resetHeat(); this.draw(); } });
    this.sel = S.u.findIndex(u => u > 0.3); this.resetHeat();
    this.ready = true; this.draw();
    if (!reduced()) { this.auto = true; if (this.visible) { this.auto = false; this.play(true); } }
  }
  onShow() { if (this.auto) { this.auto = false; this.play(true); } }
  mpts() { const m = this.S.modes; return m[0].map((x, i) => [x, m[1][i]]); }
  cmap() { const m = this.S.modes, ax = Math.max(...m[0].map(Math.abs)) * 1.08, ay = Math.max(...m[1].map(Math.abs)) * 1.08; const cv = this.C.cv, pad = 26; return p => [pad + (cv.w - 2 * pad) * (p[0] + ax) / (2 * ax), cv.h - pad - (cv.h - 2 * pad) * (p[1] + ay) / (2 * ay)]; }
  resetHeat() { this.h = new Float64Array(this.S.n); this.h[this.sel] = 1; this.rounds = 0; this.acc = 0; }
  average(k) {          // the lazy walk of the method: stay put half the time, otherwise step to a neighbour
    const S = this.S; let h = this.h;
    for (let r = 0; r < k; r++) {
      const o = new Float64Array(S.n);
      for (let i = 0; i < S.n; i++) { let s = 0; const ix = S.Pidx[i], pv = S.Pval[i]; for (let q = 0; q < ix.length; q++) s += pv[q] * h[ix[q]]; o[i] = 0.5 * h[i] + 0.5 * s; }
      h = o;
    }
    this.h = h; this.rounds += k;
  }
  tick(dt) {
    const rate = this.rounds < 12 ? 6 : this.rounds < 80 ? 30 : this.rounds < 500 ? 160 : 500;     // rounds per second, speeding up
    this.acc += dt * rate; const k = Math.floor(this.acc); if (k > 0) { this.acc -= k; this.average(k); }
    if (this.rounds >= 3000) this.play(false);
  }
  draw() {
    const S = this.S, th = theme(), A = this.sel;
    const roll = (o, colour) => {
      const g = o.cv.size(), map = fit(o.cv, 1, 1), r = clamp(o.cv.w / 110, 1.9, 4);
      for (let i = 0; i < S.n; i++) { const [x, y] = map(S.a[i]); g.fillStyle = rgba(colour(i), 0.96); g.beginPath(); dot(g, x, y, r); g.fill(); }
      const [x, y] = map(S.a[A]); g.strokeStyle = rgba(th.fg); g.lineWidth = 2; g.beginPath(); dot(g, x, y, r + 3.4); g.stroke();
      text(g, "A", x + 9, y - 8, rgba(th.fg), { size: 13, weight: 700 });
    };
    let mx = 0; for (const x of this.h) if (x > mx) mx = x;
    roll(this.A, i => th.seq(1 - Math.pow(this.h[i] / mx, 0.6)));
    this.count.textContent = T.rounds(this.rounds);
    const s0 = Math.max(...S.modes[0].map(Math.abs)), s1 = Math.max(...S.modes[1].map(Math.abs));
    roll(this.B1, i => th.div(S.modes[0][i] / s0)); roll(this.B2, i => th.div(S.modes[1][i] / s1));
    // (c) every point at (value 1, value 2), coloured by value 1
    const g = this.C.cv.size(), map = this.cmap(), pts = this.mpts(), w = this.C.cv.w, h = this.C.cv.h;
    const [zx, zy] = map([0, 0]);
    g.strokeStyle = rgba(th.line); g.lineWidth = 1; g.beginPath(); g.moveTo(zx, 8); g.lineTo(zx, h - 8); g.moveTo(8, zy); g.lineTo(w - 8, zy); g.stroke();
    const r = clamp(w / 120, 1.9, 3.6);
    for (let i = 0; i < S.n; i++) { const [x, y] = map(pts[i]); g.fillStyle = rgba(th.div(S.modes[0][i] / s0), 0.96); g.beginPath(); dot(g, x, y, r); g.fill(); }
    const [x, y] = map(pts[A]); g.strokeStyle = rgba(th.fg); g.lineWidth = 2; g.beginPath(); dot(g, x, y, r + 3.4); g.stroke();
    text(g, "A", x + 9, y - 8, rgba(th.fg), { size: 13, weight: 700 });
    text(g, T.axis1, w - 8, zy - 6, rgba(th.mute), { align: "right", size: 11.5 }); text(g, T.axis2, zx + 6, 16, rgba(th.mute), { size: 11.5 });
    this.vals.textContent = T.valuesOf(pts[A][0].toFixed(2).replace("-", "−"), pts[A][1].toFixed(2).replace("-", "−"));
  }
}

// ------------------------------------------------------------------ toy network: each layer's own map, or one map for the stack
class ToyNet extends Fig {
  async init() {
    const Nt = this.Nt = (await toys()).net; this.joint = this.fig.dataset.fig === "net-joint";
    this.L = Nt.L; this.tie = 1; this.depth = this.joint ? this.L - 1 : this.L - 3; this.sel = 7;
    const root = el("div", "pf-toy");
    const top = el("div", "pf-panel pf-toplayers"); top.append(el("div", "pf-ptitle", T.layers)); this.strip = new Cv(top, "pf-cv pf-layerstrip"); root.append(top);
    const bar = el("div", "pf-bar");
    this.playBtn = button(bar, T.play, "pf-play");
    const sw = el("div", "pf-slide"); this.range = el("input", "pf-range"); Object.assign(this.range, { type: "range", min: 0, max: this.L - 1, step: 0.01 }); this.range.setAttribute("aria-label", "Layer"); sw.append(this.range); bar.append(sw);
    this.where = el("div", "pf-where"); bar.append(this.where); root.append(bar);
    if (this.joint) {
      const tb = el("div", "pf-tiebar"); tb.append(el("span", "pf-tielab", T.tie));
      segmented(tb, T.ties, i => { this.tie = i; this.note.textContent = T.tieNote[i]; this.draw(); }, 1, T.tie);
      this.note = el("div", "pf-readout pf-dim", T.tieNote[1]); root.append(tb, this.note);
    }
    const main = el("div", "pf-toymain");
    const mp = el("div", "pf-panel pf-toymap"); mp.append(el("div", "pf-ptitle", this.joint ? T.jointMap : T.ownMap)); this.map = new Cv(mp, "pf-cv", 1); main.append(mp);
    const lp = el("div", "pf-toylines");
    this.lines = [1, 2].map(k => { const p = el("div", "pf-panel"); p.append(el("div", "pf-ptitle", T.lines(k))); const cv = new Cv(p, "pf-cv", 2.5); lp.append(p); return cv; });
    main.append(lp); root.append(main);
    this.body.replaceChildren(root); this.body.classList.add("pf-plain");
    this.playBtn.addEventListener("click", () => { if (!this.playing && (!this.moved || this.depth >= this.L - 1 - 1e-6)) this.depth = 0; this.moved = true; this.play(!this.playing); });
    this.range.addEventListener("input", () => { this.play(false); this.moved = true; this.depth = +this.range.value; this.draw(); });
    this.strip.el.addEventListener("click", e => { const [mx] = this.strip.at(e); this.play(false); this.moved = true; this.depth = clamp(Math.floor(mx / (this.strip.w / this.L)), 0, this.L - 1); this.draw(); });
    this.map.el.addEventListener("click", e => {
      this.map.measure(); const [mx, my] = this.map.at(e), Y = this.coords(), sc = this.scale();
      const a = clamp(Math.floor(this.depth), 0, this.L - 2), t = clamp(this.depth - a, 0, 1), now = Y[a].map((p, i) => [p[0] + (Y[a + 1][i][0] - p[0]) * t, p[1] + (Y[a + 1][i][1] - p[1]) * t]);
      const i = nearest(now, mx, my, p => [this.map.w / 2 + sc * p[0], this.map.h / 2 - sc * p[1]]); if (i >= 0) { this.sel = i; this.draw(); }
    });
    this.map.el.addEventListener("pointermove", e => { if (e.pointerType === "mouse") this.map.el.dispatchEvent(new MouseEvent("click", { clientX: e.clientX, clientY: e.clientY })); });
    // one drawing scale for the figure (all three ties share it, so their spreads can be compared)
    const mxAbs = Y => Math.max(...Y.flat(2).map(Math.abs));
    this.amp = this.joint ? Math.max(...Nt.joint.map(mxAbs)) : mxAbs(Nt.own);
    this.ready = true; this.draw();
  }
  coords() { return this.joint ? this.Nt.joint[this.tie] : this.Nt.own; }
  scale() { return Math.min(this.map.w, this.map.h) * 0.45 / this.amp; }
  tick(dt) { this.depth = Math.min(this.L - 1, this.depth + dt / 0.8); if (this.depth >= this.L - 1) this.play(false); }
  draw() {
    const Nt = this.Nt, th = theme(), L = this.L, Y = this.coords(), cols = [th.set[0], th.set[1], th.set[2], th.set[3]];
    const a = clamp(Math.floor(this.depth), 0, L - 2), t = clamp(this.depth - a, 0, 1), cur = clamp(Math.round(this.depth), 0, L - 1);
    this.range.value = this.depth; this.where.textContent = T.layer(cur + 1);
    // the layer pictures
    { const hP = this.body.clientWidth < 760 ? 44 : 84, hB = this.body.clientWidth < 760 ? 72 : 100; this.strip.el.style.height = `${hP + hB}px`;
      const g = this.strip.size(), w = this.strip.w, h = this.strip.h, cw = w / L, s = Math.min(cw, hP) * 0.45;
      // top, a sketch: the four groups as one cable of four strands that parts into two pairs, then into four
      // (the timing of the two partings is the toy's own; the strand widths and gaps are schematic)
      { const X = l => l * cw + cw / 2, sm = (x, a, b) => { const u = clamp((x - a) / (b - a), 0, 1); return u * u * (3 - 2 * u); };
        const sw = (hB - 18) / 10.8, mid = 18 + (hB - 18) / 2, n = 60;
        const yc = (c, u) => mid + (c - 1.5) * sw + (c < 2 ? -1 : 1) * 2.2 * sw * sm(u, 0.05, 0.6) + (c % 2 ? 1 : -1) * 1.1 * sw * sm(u, 0.4, 0.98);
        for (let c = 0; c < 4; c++) {
          g.fillStyle = rgba(cols[c], 0.9); g.beginPath();
          for (let q = 0; q <= n; q++) { const u = q / n, x = X(0) + (X(L - 1) - X(0)) * u, y = yc(c, u) - sw / 2 + 0.5; if (q) g.lineTo(x, y); else g.moveTo(x, y); }
          for (let q = n; q >= 0; q--) { const u = q / n; g.lineTo(X(0) + (X(L - 1) - X(0)) * u, yc(c, u) + sw / 2 - 0.5); }
          g.closePath(); g.fill();
        }
        const ts = { size: w < 520 ? 10.5 : 12, weight: 600 };
        text(g, T.toyStages[0], 6, 12, rgba(th.fg), ts); text(g, T.toyStages[1], w / 2, 12, rgba(th.fg), { ...ts, align: "center" }); text(g, T.toyStages[2], w - 6, 12, rgba(th.fg), { ...ts, align: "right" });
      }
      for (let l = 0; l < L; l++) {
        const cx = l * cw + cw / 2, cy = hB + hP / 2;
        if (l === cur) { g.fillStyle = rgba(th.accent, th.dark ? 0.16 : 0.1); g.strokeStyle = rgba(th.accent); g.lineWidth = 1.5; g.beginPath(); g.roundRect(l * cw + 1.5, hB + 1.5, cw - 3, hP - 3, 6); g.fill(); g.stroke(); }
        for (let c = 0; c < 4; c++) { g.fillStyle = rgba(cols[c], 0.85); g.beginPath(); for (let i = 0; i < Nt.n; i++) if (Nt.groups[i] === c) dot(g, cx + s * Nt.x[l][i][0], cy - s * Nt.x[l][i][1], clamp(cw / 70, 0.7, 1.5)); g.fill(); }
      } }
    // the map at the current depth (straight-line interpolation between layers)
    { const g = this.map.size(), w = this.map.w, h = this.map.h, sc = this.scale(), cx = w / 2, cy = h / 2, r = clamp(w / 150, 1.8, 3.2);
      g.strokeStyle = rgba(th.line); g.lineWidth = 1; g.beginPath(); g.moveTo(cx, 8); g.lineTo(cx, h - 8); g.moveTo(8, cy); g.lineTo(w - 8, cy); g.stroke();
      const P = i => [cx + sc * (Y[a][i][0] + (Y[a + 1][i][0] - Y[a][i][0]) * t), cy - sc * (Y[a][i][1] + (Y[a + 1][i][1] - Y[a][i][1]) * t)];
      for (let c = 0; c < 4; c++) { g.fillStyle = rgba(cols[c], 0.85); g.beginPath(); for (let i = 0; i < Nt.n; i++) if (Nt.groups[i] === c) { const [x, y] = P(i); dot(g, x, y, r); } g.fill(); }
      const [x, y] = P(this.sel); g.lineWidth = 3.5; g.strokeStyle = rgba(th.bg, 0.9); g.beginPath(); dot(g, x, y, 7.5); g.stroke(); g.lineWidth = 2; g.strokeStyle = rgba(th.fg); g.beginPath(); dot(g, x, y, 7.5); g.stroke();
      text(g, T.mode1, w - 8, cy - 6, rgba(th.mute), { align: "right", size: 11.5 }); text(g, T.mode2, cx + 6, 16, rgba(th.mute), { size: 11.5 }); }
    // each point's value across the layers
    this.lines.forEach((cv, k) => {
      const g = cv.size(), w = cv.w, h = cv.h, pl = 8, pr = 8, pt = 6, pb = 18, X = l => pl + (w - pl - pr) * l / (L - 1), Yv = v => pt + (h - pt - pb) * (0.5 - 0.5 * v / this.amp);
      g.strokeStyle = rgba(th.line); g.lineWidth = 1; g.beginPath(); g.moveTo(pl, Yv(0)); g.lineTo(w - pr, Yv(0)); g.stroke();
      for (let l = 0; l < L; l++) { g.beginPath(); g.moveTo(X(l), h - pb + 2); g.lineTo(X(l), h - pb + 5); g.stroke(); }
      text(g, "1", X(0), h - 3, rgba(th.mute), { align: "center", size: 10.5 }); text(g, String(L), X(L - 1), h - 3, rgba(th.mute), { align: "center", size: 10.5 }); text(g, "layer", w / 2, h - 3, rgba(th.mute), { align: "center", size: 10.5 });
      g.lineWidth = 0.8;
      for (let c = 0; c < 4; c++) { g.strokeStyle = rgba(cols[c], 0.3); g.beginPath(); for (let i = 0; i < Nt.n; i++) if (Nt.groups[i] === c) for (let l = 0; l < L; l++) { const x = X(l), y = Yv(Y[l][i][k]); if (l) g.lineTo(x, y); else g.moveTo(x, y); } g.stroke(); }
      const line = (col, lw) => { g.strokeStyle = col; g.lineWidth = lw; g.beginPath(); for (let l = 0; l < L; l++) { const x = X(l), y = Yv(Y[l][this.sel][k]); if (l) g.lineTo(x, y); else g.moveTo(x, y); } g.stroke(); };
      line(rgba(th.bg, 0.9), 4.5); line(rgba(th.fg), 2);
      g.strokeStyle = rgba(th.accent); g.lineWidth = 1.5; g.beginPath(); g.moveTo(X(this.depth), pt); g.lineTo(X(this.depth), h - pb); g.stroke();
    });
  }
}

// ------------------------------------------------------------------ diagram: the layer graphs, stacked and threaded
class Stack extends Fig {
  async init() {
    const Nt = this.Nt = (await toys()).net;
    this.body.replaceChildren(); this.cv = new Cv(this.body, "pf-cv pf-stack");
    keyRow(this.body, [{ kind: "edge", label: T.stackWithin }, { kind: "thread", label: T.stackThread }]);
    this.at = [1, 5, 9];                                         // three of the toy network's ten layers: blob, two groups, four
    const per = 4, idx = []; for (let c = 0; c < 4; c++) for (let q = 0; q < per; q++) idx.push(c * (Nt.n / 4) + 5 + q * 11);
    this.idx = idx; this.hi = 5;
    // within each drawn layer: every node linked to its 3 nearest among the drawn nodes (an edge if either lists the other)
    this.edges = this.at.map(l => { const P = idx.map(i => Nt.x[l][i]), E = new Set(); P.forEach((p, i) => { P.map((q, j) => [Math.hypot(p[0] - q[0], p[1] - q[1]), j]).filter(d => d[1] !== i).sort((x, y) => x[0] - y[0]).slice(0, 3).forEach(([, j]) => E.add(i < j ? `${i},${j}` : `${j},${i}`)); }); return [...E].map(s => s.split(",").map(Number)); });
    const pick = e => { if (!this.pos) return; const [mx, my] = this.cv.at(e); let best = -1, bd = 22 * 22; for (const P of this.pos) P.forEach(([x, y], q) => { const d = (x - mx) ** 2 + (y - my) ** 2; if (d < bd) { bd = d; best = q; } }); if (best >= 0 && best !== this.hi) { this.hi = best; this.draw(); } };
    this.cv.el.addEventListener("click", pick); this.cv.el.addEventListener("pointermove", e => { if (e.pointerType === "mouse") pick(e); });
    this.cv.el.style.cursor = "pointer";
    this.ready = true; this.draw();
  }
  draw() {
    const wB = this.body.clientWidth; this.cv.el.style.height = `${Math.round(clamp(wB * 0.78, 330, 540))}px`;
    const g = this.cv.size(), th = theme(), w = this.cv.w, h = this.cv.h, Nt = this.Nt, K = this.at.length, cols = [th.set[0], th.set[1], th.set[2], th.set[3]];
    // a plane is the square [-1, 1]^2 seen from above and to the side: x across, y sheared back
    const pw = Math.min(w * 0.33, 215), sh = pw * 0.34, ph = pw * 0.24, gapY = (h - 2 * ph - 38) / (K - 1), cx = w / 2;
    const proj = (k, p) => [cx + pw * p[0] + sh * p[1], h - 28 - ph - k * gapY - ph * p[1]];
    // each layer's nodes are spread to fill its plane (each axis by its own range): only who links to whom matters here
    const pos = this.at.map((l, k) => { const r = c => { const v = this.idx.map(q => Nt.x[l][q][c]), lo = Math.min(...v), hi = Math.max(...v); return x => 0.8 * (2 * (x - lo) / (hi - lo) - 1); }; const fx = r(0), fy = r(1); return this.idx.map(i => proj(k, [fx(Nt.x[l][i][0]), fy(Nt.x[l][i][1])])); });
    this.pos = pos;
    for (let k = 0; k < K; k++) {
      const c = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(p => proj(k, p));
      // the threads up from the layer below are drawn first, so they end on this plane
      if (k > 0) for (const pass of [0, 1]) for (let q = 0; q < this.idx.length; q++) {
        const hi = q === this.hi; if (hi !== !!pass) continue;
        g.strokeStyle = hi ? rgba(th.accent) : rgba(th.mute, 0.7); g.lineWidth = hi ? 3 : 1.1; g.setLineDash(hi ? [] : [4, 4]);
        g.beginPath(); g.moveTo(...pos[k - 1][q]); g.lineTo(...pos[k][q]); g.stroke();
      }
      g.setLineDash([]);
      g.fillStyle = rgba(mix(th.surface, th.fg, 0.04), 0.9); g.strokeStyle = rgba(mix(th.line, th.fg, 0.25)); g.lineWidth = 1; g.beginPath(); c.forEach((p, i) => i ? g.lineTo(...p) : g.moveTo(...p)); g.closePath(); g.fill(); g.stroke();
      g.strokeStyle = rgba(th.fg, 0.55); g.lineWidth = 1.3; g.beginPath(); for (const [i, j] of this.edges[k]) { g.moveTo(...pos[k][i]); g.lineTo(...pos[k][j]); } g.stroke();
      this.idx.forEach((i, q) => { const [x, y] = pos[k][q], hi = q === this.hi; g.fillStyle = rgba(cols[Nt.groups[i]]); g.strokeStyle = hi ? rgba(th.fg) : rgba(th.bg); g.lineWidth = hi ? 2.4 : 1.2; g.beginPath(); dot(g, x, y, hi ? 7 : 5); g.fill(); g.stroke(); });
      text(g, T.layer(this.at[k] + 1), c[0][0], c[0][1] + 15, rgba(th.mute), { size: 12.5 });
    }
  }
}

// ------------------------------------------------------------------ the viewer, with numbered pins
class Guide extends Fig {
  async init() {
    const G = await getJson("assets/primer/viewer-guide.json"), wrap = el("div", "pf-guide");
    this.img = el("img"); this.img.alt = "The viewer: four networks side by side, with the layer slider above and the network picker on the right"; this.img.loading = "lazy";
    wrap.append(this.img);
    // pins (kept apart at phone width): 1 play and slider, 2 toolbar, 3 legend, 4 ready-made comparisons, 5 what lies below the plots
    const left = b => [b.x - 0.017, b.y + b.h / 2];
    const at = [left(G.play), [G.toolbar.x + G.toolbar.w + 0.015, G.toolbar.y + G.toolbar.h / 2], left(G.legend), [G.presets.x - 0.012, G.presets.y + G.presets.h * 0.6], [G.panel.x - 0.017, 0.955]];
    at.forEach(([x, y], n) => { const p = el("span", "pf-pin", String(n + 1)); p.style.left = `max(${100 * x}%, 11px)`; p.style.top = `${100 * y}%`; wrap.append(p); });
    this.body.replaceChildren(wrap); this.body.classList.add("pf-plain"); this.ready = true; this.draw();
  }
  draw() { const src = `assets/primer/viewer-${theme().dark ? "dark" : "light"}.webp`; if (!this.img.src.endsWith(src)) this.img.src = src; }
}

// ------------------------------------------------------------------ mount
const KINDS = { player: Player, setup: Setup, "strip-nbrs": StripNbrs, "strip-smooth": StripSmooth, "net-own": ToyNet, "net-joint": ToyNet, stack: Stack, "viewer-guide": Guide };
Object.assign(KINDS, labKinds({ el, clamp, rgba, mix, theme, Cv, dot, text, button, segmented, keyRow, nearest, fit, getJson, once, Fig }));   // the technical notes' toys (primer_lab.js)
export async function mount(root) {
  const figs = new Map();
  const start = async fig => {
    const body = fig.querySelector(".pfig-body"), K = KINDS[fig.dataset.fig];
    if (!body || !K) return null;
    const f = new K(fig, body); figs.set(fig, f);
    body.textContent = T.loading;
    try { await f.init(); } catch (e) { console.error(`primer figure ${fig.dataset.fig}:`, e); body.textContent = T.failed; }
    return f;
  };
  const near = new IntersectionObserver(es => { for (const e of es) if (e.isIntersecting && !figs.has(e.target)) { near.unobserve(e.target); start(e.target).then(f => f && f.setVisible(e.target.dataset.vis === "1")); } }, { rootMargin: "700px 0px" });
  const seen = new IntersectionObserver(es => { for (const e of es) { e.target.dataset.vis = e.isIntersecting ? "1" : "0"; const f = figs.get(e.target); if (f && f.ready) f.setVisible(e.isIntersecting); } }, { threshold: 0.15 });
  root.querySelectorAll("figure.pfig[data-fig]").forEach(f => { near.observe(f); seen.observe(f); });
  const all = () => { for (const f of figs.values()) if (f.ready) f.redraw(); };
  addEventListener("themechange", () => requestAnimationFrame(all));
  let rt = 0; new ResizeObserver(() => { clearTimeout(rt); rt = setTimeout(all, 60); }).observe(root);
  if (root.id === "primer-root") primerExtras(root);
}

// ------------------------------------------------------------------ the Primer tab only: the talk's figures, the
// four-step strip on method slides, and the rail's current slide. (talk.js calls mount() on its own root too; none of
// this runs there.) The talk modules are imported lazily and have no side effects on import.
async function primerExtras(root) {
  const rail = [...root.querySelectorAll(".p-rail a[href^='#primer/']")];
  const targets = rail.map(a => root.querySelector("#" + a.getAttribute("href").slice(8))).filter(Boolean);
  const mark = () => {
    const mid = innerHeight / 2; let on = 0;
    targets.forEach((t, i) => { if (t.getBoundingClientRect().top <= mid) on = i; });
    rail.forEach((a, i) => i === on ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current"));
  };
  let raf = 0; addEventListener("scroll", () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; mark(); }); }, { passive: true }); mark();

  const figs = [...root.querySelectorAll("figure.tfig[data-tfig]")], steps = [...root.querySelectorAll("section.pslide[data-mstep]")];
  if (!figs.length && !steps.length) return;
  let mods;
  try {
    mods = await Promise.all(["./talk_fig_motiv.js", "./talk_v2_coarse.js", "./talk_v2_cells.js", "./talk_v2_ideas.js", "./talk_v2_frame.js",
      "./talk_v2_steps.js", "./talk_fig_concept.js", "./talk_v2_cluster.js", "./talk_v2_results.js", "./talk_v2_sets.js"].map(u => import(u)));
  } catch (e) { console.error("primer: talk figures:", e); return; }
  const [motiv, coarse, cells, ideas, frame, stp, concept, cluster, results, sets] = mods;
  const DRAW = { ...motiv.MOTIV, ...coarse.V2COARSE, ...cells.V2CELLS, ...ideas.V2IDEAS, ...frame.V2FRAME, ...stp.V2STEPS, ...concept.CONCEPT, ...cluster.V2CLUSTER, ...results.V2RESULTS, ...sets.V2SETS };
  // the motivation figure was drawn for the talk: its column heading reads "This talk"
  const retitle = body => body.querySelectorAll("text, div, span").forEach(n => { if (n.childElementCount === 0 && n.textContent.trim() === "This talk") n.textContent = "This page"; });
  const io = new IntersectionObserver(es => { for (const e of es) if (e.isIntersecting) {
    io.unobserve(e.target); const body = e.target.querySelector(".tfig-body"), name = e.target.dataset.tfig;
    try { const r = DRAW[name]?.(body, e.target); if (name === "motivation") Promise.resolve(r).then(() => retitle(body)); } catch (err) { console.error("primer: talk figure " + name + ":", err); }
  } }, { rootMargin: "900px 0px" });
  figs.forEach(f => io.observe(f));
  steps.forEach(sl => {
    try {
      const strip = frame.orientStrip(sl.dataset.mstep); if (!strip) return;
      strip.classList.add("t-orient"); const wrap = document.createElement("div"); wrap.className = "talk p-tk p-orient"; wrap.append(strip);
      (sl.querySelector("h2") ?? sl.firstElementChild).after(wrap);
    } catch (err) { console.error("primer: orientation strip:", err); }
  });
}
