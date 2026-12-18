// Linked maps: the same images in several networks' maps, side by side, with one layer slider.
// Used by the Experiments pages (figure.x-maps[data-maps="assets/x/<id>.json#<key>"]).
//
// Spec: { root: "x/", panels: [{ op, title, sub?, R?, agree? }], layers: ["stem", ...], layerNames: ["first layer", ...],
//         start: <layer index>, picks: [<image index>, ...], k: 6, agreeLabel: "agreement" }
// The first panel is the reference. Every panel's 16 coordinates are turned by its own fixed R (fitted elsewhere,
// one turn for all layers) and drawn on the reference's two widest directions at the current layer. Those two
// directions are re-chosen at each layer and then turned in the plane so images move as little as possible from
// one layer to the next. Neighbours are nearest in all 16 coordinates of that network's own map at that layer.

const cssv = (v, d) => getComputedStyle(document.documentElement).getPropertyValue(v).trim() || d;
const cache = new Map();
const once = (key, fn) => { if (!cache.has(key)) { const p = fn().catch(e => { cache.delete(key); throw e; }); cache.set(key, p); } return cache.get(key); };
const getJSON = url => once("j:" + url, async () => { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); return r.json(); });
const getBytes = url => once("b:" + url, async () => { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); return r.arrayBuffer(); });
const getGz = url => once("z:" + url, async () => {
  const r = await fetch(url); if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
});
const getImage = url => once("i:" + url, () => new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = () => rej(new Error(url)); im.src = url; }));
const rel = (file, base) => new URL(file, base).href;
const CIFAR = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"];

function h(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const k in attrs) {
    const v = attrs[k]; if (v == null || v === false) continue;
    if (k === "text") e.textContent = v; else if (k === "html") e.innerHTML = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids) if (c != null) e.append(c);
  return e;
}

// ---- data: one network's coordinates, [L][N*K], each layer divided by that layer's overall size, then turned by R
async function loadPanel(root, p) {
  const url = rel(`${root}ops/${p.op}/op.json`, document.baseURI);
  const op = await getJSON(url), s = op.kinds.joint, [L, N, K] = s.shape;
  const buf = await getGz(rel(s.file, url));
  const q = s.dtype === "i8" ? new Int8Array(buf) : new Int16Array(buf);
  const R = p.R || null, layers = [];
  for (let l = 0; l < L; l++) {
    const sc = s.scale[l], nrm = op.site_norm.joint[l], out = new Float32Array(N * K), row = new Float32Array(K);
    for (let i = 0; i < N; i++) {
      const o = (l * N + i) * K;
      for (let k = 0; k < K; k++) row[k] = q[o + k] * sc[k] / nrm;
      if (R) for (let k = 0; k < K; k++) { let a = 0; for (let j = 0; j < K; j++) a += row[j] * R[j][k]; out[i * K + k] = a; }
      else out.set(row, i * K);
    }
    layers.push(out);
  }
  return { op, url, L, N, K, layers, chain: op.chain };
}

// top two eigenvectors of a symmetric KxK matrix (power iteration with deflation; K is 16)
function top2(C, K) {
  const vecs = [];
  for (let m = 0; m < 2; m++) {
    let v = new Float64Array(K).map((_, i) => Math.sin(i * 1.7 + m + 1));
    for (let it = 0; it < 300; it++) {
      const w = new Float64Array(K);
      for (let i = 0; i < K; i++) { let a = 0; for (let j = 0; j < K; j++) a += C[i * K + j] * v[j]; w[i] = a; }
      for (const u of vecs) { let d = 0; for (let i = 0; i < K; i++) d += w[i] * u[i]; for (let i = 0; i < K; i++) w[i] -= d * u[i]; }
      let n = 0; for (let i = 0; i < K; i++) n += w[i] * w[i]; n = Math.sqrt(n) || 1;
      for (let i = 0; i < K; i++) v[i] = w[i] / n;
    }
    vecs.push(v);
  }
  return vecs;
}
// project [N*K] onto two K-vectors, then apply a 2x2 matrix Q (row vector times Q)
function project(X, N, K, U, Q) {
  const P = new Float32Array(N * 2);
  for (let i = 0; i < N; i++) {
    let a = 0, b = 0;
    for (let k = 0; k < K; k++) { const x = X[i * K + k]; a += x * U[0][k]; b += x * U[1][k]; }
    P[2 * i] = a * Q[0] + b * Q[2]; P[2 * i + 1] = a * Q[1] + b * Q[3];
  }
  return P;
}
// the 2x2 turn or flip Q that brings points A closest to points B (A Q ≈ B)
function turn2(A, B, N) {
  let m00 = 0, m01 = 0, m10 = 0, m11 = 0;
  for (let i = 0; i < N; i++) { const ax = A[2 * i], ay = A[2 * i + 1], bx = B[2 * i], by = B[2 * i + 1]; m00 += ax * bx; m01 += ax * by; m10 += ay * bx; m11 += ay * by; }
  const rot = Math.hypot(m00 + m11, m10 - m01), ref = Math.hypot(m00 - m11, m10 + m01);
  if (rot >= ref) { const t = Math.atan2(m01 - m10, m00 + m11), c = Math.cos(t), s = Math.sin(t); return [c, s, -s, c]; }
  const t = Math.atan2(m01 + m10, m00 - m11), c = Math.cos(t), s = Math.sin(t); return [c, s, s, -c];
}

// Shared 2-D frames from a reference network: per layer, its two widest directions U, an in-plane turn Q that keeps
// images as still as possible from layer to layer (working back from the last layer), the reference's positions P
// and one scale per layer so the reference fills the panel.
function frames(ref) {
  const { L, N, K } = ref, U = [], Q = [], P = [], scale = [];
  for (let l = 0; l < L; l++) {
    const X = ref.layers[l], C = new Float64Array(K * K), mu = new Float64Array(K);
    for (let i = 0; i < N; i++) for (let k = 0; k < K; k++) mu[k] += X[i * K + k] / N;
    for (let i = 0; i < N; i++) for (let a = 0; a < K; a++) { const xa = X[i * K + a] - mu[a]; for (let b = a; b < K; b++) C[a * K + b] += xa * (X[i * K + b] - mu[b]); }
    for (let a = 0; a < K; a++) for (let b = 0; b < a; b++) C[a * K + b] = C[b * K + a];
    U.push(top2(C, K));
  }
  for (let l = L - 1; l >= 0; l--) {
    const raw = project(ref.layers[l], N, K, U[l], [1, 0, 0, 1]);
    Q[l] = l === L - 1 ? [1, 0, 0, 1] : turn2(raw, P[l + 1], N);
    P[l] = project(ref.layers[l], N, K, U[l], Q[l]);
  }
  for (let l = 0; l < L; l++) {
    const r = new Float32Array(N); for (let i = 0; i < N; i++) r[i] = Math.hypot(P[l][2 * i], P[l][2 * i + 1]);
    r.sort(); scale.push(1 / (r[Math.floor(N * 0.985)] * 1.18));
  }
  return { U, Q, P, scale };
}
// one network's positions in those frames: [L][N*2], scaled
function place(d, fr) { return d.layers.map((X, l) => { const A = project(X, d.N, d.K, fr.U[l], fr.Q[l]), s = fr.scale[l]; for (let i = 0; i < A.length; i++) A[i] *= s; return A; }); }
async function probeOf(ref) {
  const pr = ref.op.probe, o = {};
  o.labels = pr.labels ? new Uint8Array(await getBytes(rel(pr.labels, ref.url))) : new Uint8Array(ref.N);
  o.spriteUrl = pr.sprite ? rel(pr.sprite, ref.url) : null; o.cols = pr.sprite_cols || 50;
  try { const m = await getJSON(rel("d/meta.json", document.baseURI)); o.classes = Array.isArray(m.classes) ? m.classes : CIFAR; } catch (e) { o.classes = CIFAR; }
  return o;
}
function theme() {
  return { col: [...Array(10).keys()].map(i => cssv(`--c-class-${i}`, "#888")), fg: cssv("--fg", "#111"), surface: cssv("--surface", "#fff"), line: cssv("--line", "#ddd"), accent: cssv("--accent", "#c2410c"), mute: cssv("--mute", "#777") };
}
// class-coloured dots for positions A ([N*2], unit square coordinates) on a square canvas of device width W
function dots(g, A, labels, W, r, T, alpha = 0.8) {
  const h2 = W / 2; g.globalAlpha = alpha;
  for (let c = 0; c < 10; c++) {
    g.fillStyle = T.col[c]; g.beginPath();
    for (let i = 0; i < labels.length; i++) { if (labels[i] !== c) continue; const X = h2 + A[2 * i] * h2 * 0.96, Y = h2 - A[2 * i + 1] * h2 * 0.96; g.moveTo(X + r, Y); g.arc(X, Y, r, 0, 6.2832); }
    g.fill();
  }
  g.globalAlpha = 1;
}
function fit(cv) { const dpr = Math.min(window.devicePixelRatio || 1, 2), w = cv.clientWidth; if (!w) return 0; cv.width = cv.height = Math.round(w * dpr); return dpr; }

class Maps {
  constructor(fig, spec) {
    this.fig = fig; this.spec = spec; this.k = spec.k || 6;
    this.t = spec.start ?? 0; this.sel = spec.picks?.[0] ?? 0; this.hover = null; this.playing = false;
    this.cmode = spec.colour === "ref" ? "ref" : "kind"; this.refCol = [];
    this.ready = this.init();
  }
  async init() {
    const { spec, fig } = this, root = spec.root || "x/";
    const body = this.body = h("div", { class: "xm" });
    fig.insertBefore(body, fig.querySelector(":scope > figcaption"));
    body.append(h("div", { class: "xm-loading", text: "Loading the maps…" }));
    this.panels = await Promise.all(spec.panels.map(async p => ({ ...p, d: await loadPanel(root, p) })));
    const ref = this.panels[0].d; this.L = ref.L; this.N = ref.N; this.K = ref.K;
    Object.assign(this, await probeOf(ref));
    this.frames();
    this.build();
    this.setLayer(this.t, true);
    window.addEventListener("themechange", () => { this.colours(); this.draw(); });
    new ResizeObserver(() => this.resize()).observe(body);
  }
  frames() {
    const fr = frames(this.panels[0].d);
    for (const p of this.panels) p.pos = place(p.d, fr);
    // one zoom per layer for all panels: wide enough for the farthest image of any network, so nothing is clipped
    for (let l = 0; l < this.L; l++) {
      const lo = [Infinity, Infinity], hi = [-Infinity, -Infinity];
      for (const p of this.panels) { const A = p.pos[l]; for (let i = 0; i < A.length; i++) { const a = i & 1; if (A[i] < lo[a]) lo[a] = A[i]; if (A[i] > hi[a]) hi[a] = A[i]; } }
      // the frame is the box around every image of every network, with room for the selection ring
      const c = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2], m = Math.max(hi[0] - lo[0], hi[1] - lo[1]) / 2 * 1.08;
      for (const p of this.panels) { const A = p.pos[l]; for (let i = 0; i < A.length; i++) A[i] = (A[i] - c[i & 1]) / m; }
    }
  }
  colours() { Object.assign(this, theme()); }
  layerName(l) { const s = this.spec.layerNames?.[l]; return s ? s[0].toUpperCase() + s.slice(1) : `Layer ${l + 1}`; }
  // "ref" colouring: each image takes a colour from its place in the reference map at this layer (angle = hue,
  // distance from the centre of the reference cloud = strength), and keeps that colour in every panel
  refColours(l) {
    if (this.refCol[l]) return this.refCol[l];
    const A = this.panels[0].pos[l], N = this.N; let mx = 0, my = 0;
    for (let i = 0; i < N; i++) { mx += A[2 * i]; my += A[2 * i + 1]; } mx /= N; my /= N;
    const rad = new Float32Array(N); for (let i = 0; i < N; i++) rad[i] = Math.hypot(A[2 * i] - mx, A[2 * i + 1] - my);
    const r95 = Float32Array.from(rad).sort()[Math.floor(0.95 * (N - 1))] || 1, out = new Array(N);
    for (let i = 0; i < N; i++) {
      const hue = (Math.atan2(A[2 * i + 1] - my, A[2 * i] - mx) * 180 / Math.PI + 360) % 360, sat = 25 + 75 * Math.min(1, rad[i] / r95);
      out[i] = `hsl(${hue.toFixed(0)} ${sat.toFixed(0)}% 50%)`;
    }
    return this.refCol[l] = out;
  }
  colourOf(i) { return this.cmode === "ref" ? this.refColours(Math.round(this.t))[i] : this.col[this.labels[i]]; }
  setColour(mode) {
    this.cmode = mode;
    this.key.querySelectorAll("[data-mode]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.mode === mode)));
    this.key.querySelectorAll("[data-for]").forEach(e => { e.hidden = e.dataset.for !== mode; });
    this.draw();
  }
  build() {
    const { spec, body } = this; body.textContent = ""; this.colours();
    // transport: play, slider, where we are
    const play = this.playBtn = h("button", { class: "xm-play", type: "button", "aria-label": "Play through the layers", onclick: () => this.toggle() }, "▶ Play");
    const slider = this.slider = h("input", { type: "range", min: 0, max: this.L - 1, step: 1, value: this.t, "aria-label": "Layer", oninput: e => { this.stop(); this.setLayer(+e.target.value); } });
    this.where = h("div", { class: "xm-where" });
    const ends = h("div", { class: "xm-ends" });
    for (let l = 0; l < this.L; l++) ends.append(h("span", { text: String(l + 1) }));
    body.append(h("div", { class: "xm-bar" }, play, h("div", { class: "xm-slide" }, slider, ends), this.where));
    // the selected image and ready-made picks
    this.selBox = h("div", { class: "xm-sel" });
    const picks = h("div", { class: "xm-picks" }, h("button", { class: "xm-btn", type: "button", onclick: () => this.select(Math.floor(Math.random() * this.N)) }, "Another image"), h("span", { class: "xm-hint", text: spec.pickHint || "Or pick an image:" }));
    for (const i of spec.picks || []) picks.append(this.thumb(i, 40, { button: true, onclick: () => this.select(i) }));
    body.append(h("p", { class: "xm-how", html: spec.how || "" }));
    if (spec.view) this.where.after(h("p", { class: "xm-view", text: spec.view }));
    body.append(h("div", { class: "xm-selrow" }, this.selBox, picks));
    const choose = this.choose = h("div", { class: "xm-choose" }, h("span", { class: "xm-hint", text: spec.chooseHint || "Compare the reference with:" }));
    this.panels.forEach((p, pi) => { if (pi) choose.append(p.chip = h("button", { class: "xm-btn", type: "button", "data-i": pi, onclick: () => this.compareWith(pi) }, p.short || p.title)); });
    body.append(choose);
    // panels
    const grid = this.grid = h("div", { class: "xm-grid", style: `--n:${this.panels.length}` });
    this.panels.forEach((p, pi) => {
      const cv = p.cv = h("canvas", { class: "xm-cv" });
      cv.addEventListener("pointermove", e => this.point(p, e));
      cv.addEventListener("pointerleave", () => { if (this.hover != null) { this.hover = null; this.tip.hidden = true; this.draw(); } });
      cv.addEventListener("click", e => { const i = this.nearest(p, e); if (i != null) this.select(i); });
      p.meter = pi === 0 || !p.agree ? null : h("div", { class: "xm-meter", style: p.set ? `--mc:var(--x-set-${p.set})` : null }, h("span", { class: "xm-meter-l", text: spec.agreeLabel || "agreement" }), h("b"), h("span", { class: "xm-meter-bar" }, h("i")));
      p.strip = h("div", { class: "xm-strip" }); p.note = h("div", { class: "xm-note" });
      grid.append(p.el = h("div", { class: "xm-panel" + (pi === 0 ? " xm-ref" : "") },
        h("div", { class: "xm-title" }, h("b", { text: p.title }), p.sub ? h("span", { text: p.sub }) : null),
        p.meter || h("div", { class: "xm-meter xm-meter-ref", text: spec.refLabel || "the others are scored against this map" }),
        cv, h("div", { class: "xm-striplabel", text: spec.stripLabel || `Closest ${this.k} images to the selected one, in this network’s full map` }), p.strip, p.note));
    });
    body.append(grid);
    this.compareWith(spec.phoneDefault ?? 1);
    // class key
    this.live = spec.afterLive ? h("span", { class: "xm-live" }) : null;
    if (spec.outline || spec.after || this.live) body.append(h("p", { class: "xm-after" }, h("span", { class: "xm-outkey" }), (spec.outline || "") + " " + (spec.after || ""), this.live));
    // colour key; with a colour toggle it also holds the switch and shows the key of the mode in use
    const key = this.key = h("div", { class: "xm-key" }), tog = spec.colourToggle;
    if (tog) key.append(h("span", { class: "xm-hint", text: "Colour by:" }), ...["ref", "kind"].map((m, i) => h("button", { class: "xm-btn", type: "button", "data-mode": m, onclick: () => this.setColour(m) }, tog[i])));
    if (tog || this.cmode === "ref") key.append(h("span", { class: "xm-chip", "data-for": "ref" }, h("i", { class: "xm-wheel" }), spec.colourKey || "colour = where the image sits in the reference map at this layer"));
    const kind = h("span", { class: "xm-kinds", "data-for": "kind" }, h("span", { class: "xm-hint", text: tog ? "colour = what the image shows" : "Dot colour = what the image shows" }));
    this.classes.forEach((c, i) => kind.append(h("span", { class: "xm-chip" }, h("i", { style: `background:var(--c-class-${i})` }), c)));
    key.append(kind); body.append(key); this.setColour(this.cmode);
    if (spec.viewerLink) body.append(h("p", { class: "xm-more" }, h("a", { href: spec.viewerLink, text: spec.viewerText || "Explore related networks in the viewer →" })));
    this.tip = h("div", { class: "xm-tip", hidden: true }); body.append(this.tip);
    this.resize();
  }
  thumb(i, size, o = {}) {
    const c = i % this.cols, r = Math.floor(i / this.cols), cls = this.labels[i];
    const el = h(o.button ? "button" : "span", { class: "xm-th" + (o.cls ? " " + o.cls : ""), type: o.button ? "button" : null, title: this.classes[cls], "aria-label": o.button ? `Select this ${this.classes[cls]}` : null,
      style: `width:${size}px;height:${size}px;background-image:url(${this.spriteUrl});background-size:${this.cols * size}px auto;background-position:-${c * size}px -${r * size}px;--cc:var(--c-class-${cls})` });
    if (o.onclick) el.addEventListener("click", o.onclick);
    return el;
  }
  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    let changed = false;
    for (const p of this.panels) { const w = p.cv.clientWidth; if (!w) continue; changed ||= p.w !== w; p.w = w; p.cv.width = p.cv.height = Math.round(w * dpr); p.dpr = dpr; }
    if (changed && this.stripKey) { this.stripKey = null; this.strips(); }
    this.draw();
  }
  // position of image i in panel p at the (fractional) layer
  xy(p, i) {
    const l0 = Math.floor(this.t), l1 = Math.min(this.L - 1, l0 + 1), f = this.t - l0, A = p.pos[l0], B = p.pos[l1];
    return [A[2 * i] * (1 - f) + B[2 * i] * f, A[2 * i + 1] * (1 - f) + B[2 * i + 1] * f];
  }
  px(p, x, y) { const h2 = p.cv.width / 2; return [h2 + x * h2 * 0.96, h2 - y * h2 * 0.96]; }
  draw() {
    if (!this.panels || !this.panels[0].pos) return;
    for (const p of this.panels) {
      const cv = p.cv, g = cv.getContext("2d"), W = cv.width, d = p.dpr || 1; if (!W) continue;
      g.clearRect(0, 0, W, W);
      const r = Math.max(1.1, Math.min(1.9, p.w / 170)) * d, f = this.t - Math.floor(this.t);
      let A = p.pos[Math.floor(this.t)];
      if (f >= 1e-4) { A = new Float32Array(this.N * 2); for (let i = 0; i < this.N; i++) { const q = this.xy(p, i); A[2 * i] = q[0]; A[2 * i + 1] = q[1]; } }
      if (this.cmode === "ref") { const C = this.refColours(Math.round(this.t)), h2 = W / 2; g.globalAlpha = 0.85; for (let i = 0; i < this.N; i++) { const X = h2 + A[2 * i] * h2 * 0.96, Y = h2 - A[2 * i + 1] * h2 * 0.96; g.fillStyle = C[i]; g.beginPath(); g.arc(X, Y, r, 0, 6.2832); g.fill(); } g.globalAlpha = 1; }
      else dots(g, A, this.labels, W, r, this);
      const ring = (i, rad, lw, stroke) => { const [x, y] = this.xy(p, i), [X, Y] = this.px(p, x, y); g.beginPath(); g.arc(X, Y, rad * d, 0, 6.2832); g.fillStyle = this.colourOf(i); g.fill(); g.lineWidth = lw * d; g.strokeStyle = this.surface; g.stroke(); g.lineWidth = lw * 0.55 * d; g.strokeStyle = stroke; g.stroke(); };
      // the selected image: a large dot inside an open ring; its neighbours: small outlined dots
      if (p.nb) for (const j of p.nb) ring(j, 3.2, 2, this.fg);
      ring(this.sel, 5, 3, this.fg);
      { const [x, y] = this.xy(p, this.sel), [X, Y] = this.px(p, x, y); g.beginPath(); g.arc(X, Y, 10 * d, 0, 6.2832); g.lineWidth = 1.6 * d; g.strokeStyle = this.fg; g.stroke(); }
      if (this.hover != null && this.hover !== this.sel) ring(this.hover, 5, 2.6, this.fg);
    }
  }
  nearest(p, e) {
    const b = p.cv.getBoundingClientRect(), mx = (e.clientX - b.left) / b.width * p.cv.width, my = (e.clientY - b.top) / b.height * p.cv.height;
    let best = null, bd = (16 * (p.dpr || 1)) ** 2;
    for (let i = 0; i < this.N; i++) { const [x, y] = this.xy(p, i), [X, Y] = this.px(p, x, y), dd = (X - mx) ** 2 + (Y - my) ** 2; if (dd < bd) { bd = dd; best = i; } }
    return best;
  }
  point(p, e) {
    if (e.pointerType === "touch") return;
    const i = this.nearest(p, e);
    if (i === this.hover) return;
    this.hover = i; this.draw();
    if (i == null) { this.tip.hidden = true; return; }
    this.tip.textContent = ""; this.tip.append(this.thumb(i, 64), h("span", { text: this.classes[this.labels[i]] }));
    const bb = this.body.getBoundingClientRect(), cb = p.cv.getBoundingClientRect(), [x, y] = this.xy(p, i), [X, Y] = this.px(p, x, y);
    this.tip.hidden = false;
    this.tip.style.left = Math.min(bb.width - 150, Math.max(0, cb.left - bb.left + X / (p.dpr || 1) + 12)) + "px";
    this.tip.style.top = (cb.top - bb.top + Y / (p.dpr || 1) + 12) + "px";
  }
  // the k images nearest to the selected one in a network's own map (all K coordinates) at the nearest whole layer
  neighbours(p, l) {
    const X = p.d.layers[l], K = this.K, s = this.sel, d = new Float32Array(this.N);
    for (let i = 0; i < this.N; i++) { let a = 0; for (let k = 0; k < K; k++) { const u = X[i * K + k] - X[s * K + k]; a += u * u; } d[i] = a; }
    d[s] = Infinity;
    return [...d.keys()].sort((a, b) => d[a] - d[b]).slice(0, this.k);
  }
  strips() {
    const l = Math.round(this.t);
    if (this.stripKey === l + ":" + this.sel) return; this.stripKey = l + ":" + this.sel;
    let refSet = null;
    this.panels.forEach((p, pi) => {
      p.nb = this.neighbours(p, l);
      const sz = Math.max(22, Math.min(40, Math.floor(((p.w || 200) - 4 * (this.k - 1)) / this.k)));
      if (pi === 0) refSet = new Set(p.nb);
      p.strip.textContent = "";
      let shared = 0, same = 0;
      for (const j of p.nb) { const sh = pi > 0 && refSet.has(j); shared += sh; same += this.labels[j] === this.labels[this.sel]; p.strip.append(this.thumb(j, sz, { cls: sh ? "xm-shared" : "" })); }
      p.note.textContent = !this.spec.counts ? "" : `${same} of ${this.k} the same kind` + (pi > 0 ? ` · ${shared} of ${this.spec.counts} ${this.k}` : "");
    });
    this.selBox.textContent = "";
    this.selBox.append(this.thumb(this.sel, 64), h("div", {}, h("b", { text: this.classes[this.labels[this.sel]] }), h("span", { text: "selected image: the large ringed dot in every map. Small outlined dots are its closest images." })));
  }
  setLayer(t, force) {
    this.t = Math.max(0, Math.min(this.L - 1, Math.round(t)));
    if (this.slider && document.activeElement !== this.slider || force) this.slider.value = this.t;
    const l = Math.round(this.t);
    const note = this.spec.layerNotes?.[l];
    if (this.slider) this.slider.setAttribute("aria-valuetext", [`Layer ${l + 1} of ${this.L}`, note].filter(Boolean).join(", "));
    this.where.textContent = ""; this.where.append(h("b", { text: this.layerName(l) }), h("span", { text: [this.spec.layerNames?.[l] ? null : `of ${this.L}`, note].filter(Boolean).join(" · ") }));
    for (const p of this.panels) if (p.meter) {
      const l0 = Math.floor(this.t), l1 = Math.min(this.L - 1, l0 + 1), f = this.t - l0, v = p.agree[l0] * (1 - f) + p.agree[l1] * f;
      p.meter.querySelector("i").style.width = Math.max(0, Math.min(1, v)) * 100 + "%"; p.meter.querySelector("b").textContent = v.toFixed(2);
      if (this.spec.chipScores && p.chip) { p.chip.textContent = ""; p.chip.append(p.short || p.title, h("b", { text: " " + v.toFixed(2) })); }
    }
    if (this.live) { const a = this.spec.afterLive, v = a.values[l] || []; this.live.textContent = " " + a.text.replace("{n}", l + 1).replace("{a}", v[0]).replace("{b}", v[1]).replace("{c}", v[2]); }
    this.strips(); this.draw();
  }
  // on a phone only the reference and one chosen comparison are shown (CSS hides the rest)
  compareWith(pi) {
    this.panels.forEach((p, i) => p.el.classList.toggle("xm-on", i === 0 || i === pi));
    this.choose.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(+b.dataset.i === pi)));
    requestAnimationFrame(() => this.resize());
  }
  select(i) { this.sel = i; this.stripKey = null; this.strips(); this.draw(); }
  toggle() { this.playing ? this.stop() : this.play(); }
  stop() { this.playing = false; clearTimeout(this.raf); if (this.playBtn) { this.playBtn.textContent = "▶ Play"; this.playBtn.setAttribute("aria-label", "Play through the layers"); } }
  play() {
    this.playing = true; this.playBtn.textContent = "❚❚ Pause"; this.playBtn.setAttribute("aria-label", "Pause");
    if (this.t >= this.L - 1) this.setLayer(0, true);
    const tick = () => { if (!this.playing) return; if (this.t >= this.L - 1) { this.stop(); return; } this.setLayer(this.t + 1, true); this.raf = setTimeout(tick, 950); };
    this.raf = setTimeout(tick, 950);
  }
}

export async function mount(fig) {
  if (fig.__maps) return fig.__maps;
  const [url, key] = fig.dataset.maps.split("#");
  try {
    const obj = await getJSON(rel(url, document.baseURI));
    const spec = key ? key.split(".").reduce((o, k) => (o == null ? o : o[k]), obj) : obj;
    if (!spec) throw new Error(`${fig.dataset.maps}: no figure spec`);
    fig.__maps = new Maps(fig, spec);
    await fig.__maps.ready;
  } catch (e) {
    console.error("x-maps:", e);
    fig.insertBefore(h("div", { class: "xm xm-failed", text: "Figure not drawn: " + e.message }), fig.querySelector(":scope > figcaption"));
  }
  return fig.__maps;
}

// The recap picture (figure.x-recap-pic[data-op]): one network's map at three layers, with a few images' paths.
async function recap(fig) {
  const A = await loadPanel(fig.dataset.root || "x/", { op: fig.dataset.op }), pr = await probeOf(A), pos = place(A, frames(A));
  const at = [0, Math.floor((A.L - 1) / 2), A.L - 1], cv = h("canvas", { class: "xr-cv" }); fig.prepend(cv);
  const follow = [157, 1310].filter(i => i < A.N);
  const draw = () => {
    const T = theme(), dpr = Math.min(window.devicePixelRatio || 1, 2), w = cv.clientWidth, hh = cv.clientHeight; if (!w) return;
    cv.width = Math.round(w * dpr); cv.height = Math.round(hh * dpr);
    const g = cv.getContext("2d"), cell = cv.width / 3, R = Math.min(cell, cv.height) / 2 * 0.86;
    const xy = (c, i) => [cell * (c + 0.5) + pos[at[c]][2 * i] * R, cv.height / 2 - pos[at[c]][2 * i + 1] * R];
    at.forEach((l, c) => { g.globalAlpha = 0.7; for (let k = 0; k < 10; k++) { g.fillStyle = T.col[k]; g.beginPath(); for (let i = 0; i < A.N; i += 2) { if (pr.labels[i] !== k) continue; const [X, Y] = xy(c, i); g.moveTo(X + dpr * 0.8, Y); g.arc(X, Y, dpr * 0.8, 0, 6.2832); } g.fill(); } });
    g.globalAlpha = 1;
    for (const i of follow) {
      g.strokeStyle = T.fg; g.globalAlpha = 0.55; g.lineWidth = 1 * dpr; g.setLineDash([3 * dpr, 3 * dpr]); g.beginPath(); at.forEach((l, c) => { const [X, Y] = xy(c, i); c ? g.lineTo(X, Y) : g.moveTo(X, Y); }); g.stroke();
      g.setLineDash([]); g.globalAlpha = 1;
      at.forEach((l, c) => { const [X, Y] = xy(c, i); g.fillStyle = T.col[pr.labels[i]]; g.beginPath(); g.arc(X, Y, 3.6 * dpr, 0, 6.2832); g.fill(); g.lineWidth = 1.4 * dpr; g.strokeStyle = T.fg; g.stroke(); });
    }
  };
  draw(); window.addEventListener("themechange", draw); new ResizeObserver(draw).observe(fig);
}

export async function mountOther(fig) {
  if (fig.__x) return; fig.__x = true;
  try { await recap(fig); } catch (e) { console.error("x-recap:", e); }
}
