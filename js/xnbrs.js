// Neighbour counts for altered copies of an image (Experiments story pages).
//   figure.x-counts[data-nb="assets/x/<id>.json#story"][data-kind="main|setup|bar|paired"]
// story = { cohort, paired, firstfool, nbrs }  (written by site/xsite/gen_x3.py)
//   cohort: { layers, amounts, fooled[8], takeover[8], own[8][10], wrong[8][10], clean:{own,wrong}, noise:{own,wrong,fooled} }
//   nbrs:   { n, label[], dest[], kmin[], answers[n][10], copies[10] = clean, 1..8, speckle, nn: base64 uint16 [n][10][10][15],
//             presets[], classes[], sprite:{clean,u8,cols,size}, probe_op }
// A cell of the grid is one copy of one image at one layer: its 15 closest clean images, coloured by whether they are
// the image's original class, the "wrong" class (the answer given to the full-strength copy), or any other class.

const NS = "http://www.w3.org/2000/svg";
const cache = new Map();
const once = (key, fn) => { if (!cache.has(key)) { const p = fn().catch(e => { cache.delete(key); throw e; }); cache.set(key, p); } return cache.get(key); };
const getJSON = url => once("j:" + url, async () => { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); return r.json(); });
const getBytes = url => once("b:" + url, async () => { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); return r.arrayBuffer(); });
const getImage = url => once("i:" + url, () => new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = () => rej(new Error(url)); im.src = url; }));
const rel = (file, base) => new URL(file, base).href;
const fmt = v => (Math.round(v * 10 + (v >= 0 ? 1e-9 : -1e-9)) / 10).toFixed(1);
const thousands = n => n.toLocaleString("en-US");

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
const s = (tag, attrs = {}, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) if (attrs[k] != null) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; };

// ---- data
async function load(spec) {
  const [url, key] = spec.split("#"), abs = rel(url, document.baseURI);
  const story = (key || "story").split(".").reduce((o, k) => (o == null ? o : o[k]), await getJSON(abs));
  if (!story) throw new Error(`${spec}: no story data`);
  return story;
}
// neighbour ids, the clean reference images' classes and thumbnails, and the sample images' own pixels
async function loadNbrs(story) {
  return once("n:" + story.nbrs.probe_op, async () => {
    const nb = story.nbrs, bin = atob(nb.nn), bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const nn = new Uint16Array(bytes.buffer), C = nb.copies.length, L = nb.layers, K = nb.k;
    if (nn.length !== nb.n * C * L * K) throw new Error("neighbour table has the wrong size");
    const opUrl = rel(`x/ops/${nb.probe_op}/op.json`, document.baseURI), op = await getJSON(opUrl);
    const labels = new Uint8Array(await getBytes(rel(op.probe.labels, opUrl)));
    const D = { nb, nn, C, L, K, labels, probeSprite: rel(op.probe.sprite, opUrl), probeCols: op.probe.sprite_cols || 50,
      cleanUrl: rel(nb.sprite.clean, document.baseURI), u8Url: rel(nb.sprite.u8, document.baseURI), cols: nb.sprite.cols, size: nb.sprite.size };
    D.ids = (i, c, l) => nn.subarray(((i * C + c) * L + l) * K, ((i * C + c) * L + l + 1) * K);
    D.count = (i, c, l) => { let own = 0, wrong = 0; for (const j of D.ids(i, c, l)) { if (labels[j] === nb.label[i]) own++; else if (labels[j] === nb.dest[i]) wrong++; } return [own, wrong]; };
    return D;
  });
}
// original pixels of the two sample sprites (for drawing a copy at any amount)
async function pixels(D) {
  return once("px:" + D.cleanUrl, async () => {
    const read = async url => { const im = await getImage(url), cv = document.createElement("canvas"); cv.width = im.naturalWidth; cv.height = im.naturalHeight; const g = cv.getContext("2d", { willReadFrequently: true }); g.drawImage(im, 0, 0); return g; };
    return { clean: await read(D.cleanUrl), u8: await read(D.u8Url) };
  });
}
// the attacked copy of sample i at amount k/8 of the full change, as a canvas of the tile's own size
async function copyCanvas(D, i, k, cls = "xn-px") {
  const px = await pixels(D), z = D.size, x = (i % D.cols) * z, y = Math.floor(i / D.cols) * z;
  const a = px.clean.getImageData(x, y, z, z), b = px.u8.getImageData(x, y, z, z);
  for (let p = 0; p < a.data.length; p++) if ((p & 3) !== 3) a.data[p] = Math.round(a.data[p] + k / 8 * (b.data[p] - a.data[p]));
  const cv = h("canvas", { class: cls, width: z, height: z }); cv.getContext("2d").putImageData(a, 0, 0); return cv;
}
const kind = (D, i, j) => D.labels[j] === D.nb.label[i] ? "own" : D.labels[j] === D.nb.dest[i] ? "wrong" : "other";
function refThumb(D, j, size, i, onpick) {
  const c = j % D.probeCols, r = Math.floor(j / D.probeCols), name = D.nb.classes[D.labels[j]];
  return h(onpick ? "button" : "span", { class: "xn-th xn-" + kind(D, i, j), title: name, type: onpick ? "button" : null, "aria-label": onpick ? `Neighbour: ${name}` : null, onclick: onpick ? () => onpick(name) : null,
    style: `width:${size}px;height:${size}px;background-image:url(${D.probeSprite});background-size:${D.probeCols * size}px auto;background-position:-${c * size}px -${r * size}px` });
}
function sampleThumb(D, i, size, o = {}) {
  const c = i % D.cols, r = Math.floor(i / D.cols);
  const e = h(o.button ? "button" : "span", { class: "xn-sth", type: o.button ? "button" : null, title: D.nb.classes[D.nb.label[i]], "aria-label": o.button ? `Show this ${D.nb.classes[D.nb.label[i]]}` : null,
    style: `width:${size}px;height:${size}px;background-image:url(${D.cleanUrl});background-size:${D.cols * size}px auto;background-position:-${c * size}px -${r * size}px` });
  if (o.onclick) e.addEventListener("click", o.onclick);
  return e;
}
// the network's answer for copy c of sample i; orange only when it is the full-strength ("wrong class") answer
function answerChip(nb, i, c, mark) {
  const a = nb.answers[i][c], bad = a !== nb.label[i];
  return h("span", { class: "xn-chip" + (a === nb.dest[i] ? " xn-chip-wrong" : "") }, "network: ", h("b", { text: nb.classes[a] }), mark && bad ? " (wrong)" : "");
}
// 1-based layer numbers as ranges: [2,3,4,7] -> "2–4 and 7"
function ranges(v) {
  const out = []; for (let i = 0; i < v.length; i++) { let j = i; while (j + 1 < v.length && v[j + 1] === v[j] + 1) j++; out.push(j > i ? `${v[i]}–${v[j]}` : String(v[i])); i = j; }
  return out.length < 2 ? out.join("") : out.slice(0, -1).join(", ") + " and " + out[out.length - 1];
}
// a strip of the 15 neighbours of copy c of sample i at layer l; tapping one names its class in `say`
function fillStrip(D, strip, say, i, c, l) {
  say.textContent = "Tap an image to see its class.";
  strip.replaceChildren(...[...D.ids(i, c, l)].map((j, rank) => refThumb(D, j, strip.dataset.size ? +strip.dataset.size : 40, i, name => {
    say.textContent = `Neighbour ${rank + 1} of ${D.K}: ${name}.`;
    strip.querySelectorAll(".xn-picked").forEach(e => e.classList.remove("xn-picked")); strip.children[rank].classList.add("xn-picked");
  })));
}
// first layer (1-based) from which wrong stays ahead of own through the last layer; null if it is not ahead at the end
function lasting(own, wrong) { let L = null; for (let l = own.length - 1; l >= 0 && wrong[l] > own[l]; l--) L = l + 1; return L; }

// ---- a small line chart: series = [{ y, cls, label?, tag?, mid? }]
function chart(host, o) {
  const W = host.clientWidth; if (!W) return;
  const phone = W < 520, H = o.small ? 200 : phone ? 250 : 320, n = 10;
  const m = { l: 40, r: o.small ? 14 : phone ? (o.wideLabels ? 122 : 78) : (o.wideLabels ? 132 : 110), t: 14, b: 40 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
  const X = i => m.l + pw * i / (n - 1), Y = v => m.t + ph * (1 - v / 15);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": o.aria || "Neighbours out of 15, by layer" });
  for (const t of [0, 5, 10, 15]) { svg.append(s("line", { x1: m.l, x2: m.l + pw, y1: Y(t), y2: Y(t), class: "xch-grid" })); svg.append(s("text", { x: m.l - 7, y: Y(t) + 4, class: "xch-tick", "text-anchor": "end" }, String(t))); }
  for (let i = 0; i < n; i++) svg.append(s("text", { x: X(i), y: m.t + ph + 16, class: "xch-tick", "text-anchor": "middle" }, String(i + 1)));
  svg.append(s("text", { x: m.l + pw / 2, y: m.t + ph + 33, class: "xch-axis", "text-anchor": "middle" }, "layer"));
  svg.append(s("text", { x: 11, y: m.t + ph / 2, class: "xch-axis", "text-anchor": "middle", transform: `rotate(-90 11 ${m.t + ph / 2})` }, "out of 15"));
  const path = ys => ys.map((v, i) => `${i ? "L" : "M"}${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join("");
  for (const q of o.series) svg.append(s("path", { d: path(q.y), class: "xn-line " + q.cls }));
  // where the wrong class pulls ahead for good, on average
  if (o.tick) {
    const x = X(o.tick - 1);
    svg.append(s("line", { x1: x, x2: x, y1: m.t + ph - 26, y2: m.t + ph, class: "xn-tick" }));
    if (o.tickText && !phone) svg.append(s("text", { x: x - 6, y: m.t + ph - 15, class: "xn-ticktext", "text-anchor": "end" }, o.tickText));
  }
  // labels: at the right end (pushed apart), in the middle of a line, or a small tag near the end
  const labs = o.series.filter(q => q.label && !q.mid && !o.small).map(q => ({ q, y: Y(q.y[n - 1]), want: Y(q.y[n - 1]) })).sort((a, b) => a.y - b.y);
  for (let pass = 0; pass < 40; pass++) {
    let moved = false;
    for (let i = 1; i < labs.length; i++) { const d = labs[i].y - labs[i - 1].y; if (d < 15) { const p = (15 - d) / 2; labs[i - 1].y -= p; labs[i].y += p; moved = true; } }
    if (labs.length && labs[0].y < m.t + 5) { labs[0].y = m.t + 5; moved = true; }
    if (labs.length && labs[labs.length - 1].y > m.t + ph + 4) { labs[labs.length - 1].y = m.t + ph + 4; moved = true; }
    if (!moved) break;
  }
  for (const { q, y, want } of labs) {
    const x = m.l + pw + 5;
    svg.append(s("line", { x1: x - 2, x2: x + 8, y1: want, y2: y, class: "xn-leader " + q.cls }));
    svg.append(s("text", { x: x + 12, y: y + 4, class: "xch-label" }, phone ? q.short || q.label : q.label));
  }
  for (const q of o.series) {
    if (q.mid != null && q.label) svg.append(s("text", { x: X(q.mid), y: Y(q.y[q.mid]) - 8, class: "xn-midlabel", "text-anchor": "middle" }, phone ? q.short || q.label : q.label));
    if (q.tag) svg.append(s("text", { x: X(q.tagAt ?? 7) - 4, y: Y(q.y[q.tagAt ?? 7]) - 6, class: "xn-tag", "text-anchor": "end" }, q.tag));
  }
  if (o.at != null) {
    svg.append(s("line", { x1: X(o.at), x2: X(o.at), y1: m.t, y2: m.t + ph, class: "xch-rule" }));
    for (const q of o.series) if (!q.faint) svg.append(s("circle", { cx: X(o.at), cy: Y(q.y[o.at]), r: 3.2, class: "xn-dot " + q.cls }));
  }
  if (o.pick) {
    const hit = s("rect", { x: m.l - 10, y: m.t, width: pw + 20, height: ph + 20, fill: "transparent" });
    const at = e => { const b = svg.getBoundingClientRect(); o.pick(Math.max(0, Math.min(n - 1, Math.round((e.clientX - b.left - m.l) / pw * (n - 1))))); };
    hit.addEventListener("pointermove", e => { if (e.pointerType === "mouse") at(e); }); hit.addEventListener("pointerdown", at);
    hit.addEventListener("pointerleave", e => { if (e.pointerType === "mouse") o.pick(null); });
    svg.append(hit);
  }
  host.replaceChildren(svg);
}

// ---- main figure: amount table, cohort chart, one image
class Main {
  constructor(fig, story, D) {
    this.fig = fig; this.c = story.cohort; this.D = D; this.nb = story.nbrs;
    this.k = +(fig.dataset.start || 3); this.speckle = false; this.at = null;
    this.i = this.nb.presets[0]; this.cell = { row: 1, l: 9 };
    this.build(); this.update();
    new ResizeObserver(() => this.drawChart()).observe(this.chartHost);
  }
  build() {
    const c = this.c, body = this.body = h("div", { class: "xn" });
    this.fig.insertBefore(body, this.fig.querySelector(":scope > figcaption"));
    // the control: one column per saved amount
    const table = this.table = h("div", { class: "xn-amt", role: "radiogroup", "aria-label": "Amount of the same change" });
    const row = (label, cells, cls) => { table.append(h("div", { class: "xn-amt-l", text: label })); const r = h("div", { class: "xn-amt-r " + cls }); cells.forEach((t, j) => r.append(this.amtCell(t, j + 1, cls))); table.append(r); };
    row("Amount of the same change (/255)", c.amounts.map(String), "xn-amt-k");
    row("Network fooled (of 1,000)", c.fooled.map(thousands), "xn-amt-f");
    row("Wrong class overtakes on average from layer", c.takeover.map(t => t == null ? "none" : String(t)), "xn-amt-t");
    table.addEventListener("keydown", e => { const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0; if (!d) return; e.preventDefault(); this.setAmount(Math.max(1, Math.min(8, this.k + d)), true); });
    body.append(table, this.live = h("p", { class: "xn-live", "aria-live": "polite" }));
    // (a) the 1,000 images
    body.append(h("div", { class: "x-figtitle xn-title", text: "Of each attacked image’s 15 closest clean images: how many are its original class, how many the wrong class" }),
      h("p", { class: "xn-sub", text: "average over 1,000 images, at the amount chosen above" }));
    body.append(this.legend = h("p", { class: "xn-key xn-legend" }), this.chartHost = h("div", { class: "xch xn-chart", tabindex: 0, role: "slider", "aria-label": "Layer to read values at", "aria-valuemin": 1, "aria-valuemax": 10 }));
    this.chartHost.addEventListener("keydown", e => {
      const d = e.key === "ArrowRight" || e.key === "ArrowUp" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowDown" ? -1 : 0;
      if (e.key === "Escape") { this.at = null; this.drawChart(); return; }
      if (!d) return; e.preventDefault(); this.at = Math.max(0, Math.min(9, (this.at ?? (d > 0 ? -1 : 10)) + d)); this.drawChart();
    });
    const cb = h("input", { type: "checkbox", onchange: e => { this.speckle = e.target.checked; this.drawChart(); } });
    body.append(h("div", { class: "xch-bar" }, h("label", { class: "xch-toggle" }, cb, " Add random speckle (always 8/255)"), this.read = h("span", { class: "xch-note" })));
    // (b) one image
    const one = h("div", { class: "xn-one" });
    this.picker = h("div", { class: "xn-picker" });
    one.append(h("div", { class: "xn-onehead" }, h("b", { text: "See one image" }), this.picker));
    one.append(this.cap = h("p", { class: "xn-cap", "aria-live": "polite" }));
    one.append(this.grid = h("div", { class: "xn-grid" }));
    one.append(this.stripTitle = h("div", { class: "xn-striptitle" }), this.strip = h("div", { class: "xn-strip" }), this.say = h("p", { class: "xn-say", "aria-live": "polite" }));
    one.append(h("p", { class: "xn-key" }, h("i", { class: "xn-sq xn-own" }), "original class", h("i", { class: "xn-sq xn-wrong" }), "wrong class", h("i", { class: "xn-sq xn-other" }), "any other class",
      h("span", { text: " · numbers under each cell: original · wrong" })));
    one.append(h("p", { class: "xn-static", text: `The first image shown is one of the tidier examples; “Another image” picks at random from ${this.nb.n}.` }));
    body.append(one);
  }
  amtCell(text, k, cls) {
    const first = cls === "xn-amt-k";
    return h(first ? "button" : "span", { class: "xn-amt-c", type: first ? "button" : null, role: first ? "radio" : null, "data-k": k, "aria-label": first ? `${k}/255` : null, text, onclick: () => this.setAmount(k, first) });
  }
  setAmount(k, focus) { this.k = k; this.update(); if (focus) this.table.querySelector(`button[data-k="${k}"]`)?.focus(); }
  update() {
    const c = this.c, k = this.k;
    this.table.querySelectorAll(".xn-amt-c").forEach(e => { const on = +e.dataset.k === k; e.classList.toggle("xn-on", on); if (e.tagName === "BUTTON") { e.setAttribute("aria-checked", String(on)); e.tabIndex = on ? 0 : -1; } });
    const t0 = c.takeover[k - 1];
    this.live.textContent = `${k}/255: ${thousands(c.fooled[k - 1])} of 1,000 fooled · ` + (t0 ? `wrong class overtakes on average from layer ${t0}` : "no lasting lead on average");
    this.legend.replaceChildren(h("span", { class: "xn-item" }, h("i", { class: "xn-sq xn-own" }), "blue: original class"),
      h("span", { class: "xn-item" }, h("i", { class: "xn-sq xn-wrong" }), "orange: the network’s answer at full strength (8/255), even when it answers differently here"),
      h("span", { class: "xn-solid", text: `thick lines: ${k}/255 · thin faint lines: ${k === 8 ? 3 : 8}/255` }));
    this.drawChart(); this.drawOne();
  }
  drawChart() {
    const c = this.c, k = this.k, other = k === 8 ? 3 : 8, series = [];
    series.push({ y: c.clean.own, cls: "xn-ref", label: "unchanged image, original class", short: "unchanged", mid: 5 });
    series.push({ y: c.own[other - 1], cls: "xn-own xn-faint", faint: true }, { y: c.wrong[other - 1], cls: "xn-wrong xn-faint", faint: true });
    if (this.speckle) series.push({ y: c.noise.own, cls: "xn-own xn-dash", label: "speckle: original", short: "speckle: original" }, { y: c.noise.wrong, cls: "xn-wrong xn-dot2", label: "speckle: wrong" });
    series.push({ y: c.own[k - 1], cls: "xn-own", label: "original class", short: "original" }, { y: c.wrong[k - 1], cls: "xn-wrong", label: "wrong class", short: "wrong" });
    const t = c.takeover[k - 1];
    chart(this.chartHost, { series, wideLabels: this.speckle, tick: t, tickText: t ? "wrong class ahead from here (on average)" : null, at: this.at, pick: at => { if (at !== this.at) { this.at = at; this.drawChart(); } } });
    const a = this.at;
    this.chartHost.setAttribute("aria-valuenow", a == null ? 10 : a + 1);
    this.read.textContent = a == null ? "Point at or tap a layer (or focus the chart and press ← →) to read the values" :
      `Layer ${a + 1} · ${k}/255: original ${fmt(c.own[k - 1][a])}, wrong ${fmt(c.wrong[k - 1][a])} · ${other}/255: original ${fmt(c.own[other - 1][a])}, wrong ${fmt(c.wrong[other - 1][a])} · unchanged: original ${fmt(c.clean.own[a])}` + (this.speckle ? ` · speckle: original ${fmt(c.noise.own[a])}, wrong ${fmt(c.noise.wrong[a])}` : "");
    this.chartHost.setAttribute("aria-valuetext", this.read.textContent);
  }
  select(i) { this.i = i; this.drawOne(); }
  async drawOne() {
    const { D, nb, i, k } = this, cls = nb.classes, token = this.token = (this.token || 0) + 1;
    const attacked = await copyCanvas(D, i, k, "xn-px xn-rowpic");
    if (token !== this.token) return;
    // picker (rebuilt each time; keyboard focus returns to the same control)
    const pf = [...this.picker.children].indexOf(document.activeElement);
    this.picker.replaceChildren(sampleThumb(D, i, 44), h("span", { class: "xn-pickname", text: cls[nb.label[i]] }),
      h("button", { class: "xm-btn", type: "button", onclick: () => this.select(Math.floor(Math.random() * nb.n)) }, "Another image"), h("span", { class: "xm-hint", text: "Or pick:" }),
      ...nb.presets.map(p => sampleThumb(D, p, 36, { button: true, onclick: () => this.select(p) })));
    if (pf >= 0) this.picker.children[pf]?.focus({ preventScroll: true });
    // grid: header + three rows (unchanged, attacked, speckle) by ten layers; CSS transposes it on a phone
    const chip = c => answerChip(nb, i, c, true);
    const rows = [
      { name: "Unchanged", copy: 0, pic: sampleThumb(D, i, 40) },
      { name: `Attacked, ${k}/255`, copy: k, pic: attacked, tag: `first tested amount that fools this image: ${nb.kmin[i]}/255` },
      { name: "Random speckle, 8/255", copy: 9, pic: h("span", { class: "xn-nopic", text: "picture not saved" }) },
    ];
    const g = this.grid, refocus = g.contains(document.activeElement); g.replaceChildren();
    g.append(h("div", { class: "xn-corner", style: "--r:1;--c:1" }));
    for (let l = 0; l < D.L; l++) g.append(h("div", { class: "xn-lay", style: `--r:1;--c:${l + 2}` }, h("span", { text: "layer " }), String(l + 1)));
    rows.forEach((row, r) => {
      g.append(h("div", { class: "xn-rowhead", style: `--r:${r + 2};--c:1` }, row.pic, h("div", {}, h("b", { text: row.name }), chip(row.copy), row.tag ? h("small", { text: row.tag }) : null)));
      for (let l = 0; l < D.L; l++) {
        const [own, wrong] = D.count(i, row.copy, l), other = D.K - own - wrong, on = this.cell.row === r && this.cell.l === l;
        const stack = h("span", { class: "xn-stack" });
        for (let q = 0; q < D.K; q++) stack.append(h("i", { class: "xn-sq " + (q < own ? "xn-own" : q < own + other ? "xn-other" : "xn-wrong") }));
        g.append(h("button", { class: "xn-cell" + (on ? " xn-sel" : ""), type: "button", style: `--r:${r + 2};--c:${l + 2}`, "aria-pressed": String(on),
          "aria-label": `${row.name}, layer ${l + 1}: ${own} original class, ${wrong} wrong class, ${other} other`, onclick: () => { this.cell = { row: r, l }; this.drawOne(); } },
          stack, h("span", { class: "xn-num", text: `${own} · ${wrong}` })));
      }
    });
    // the selected cell's 15 closest clean images
    const row = rows[this.cell.row], l = this.cell.l;
    this.stripTitle.textContent = `Layer ${l + 1}, ${row.name.toLowerCase()}: its 15 closest clean images`;
    fillStrip(D, this.strip, this.say, i, row.copy, l);
    if (refocus) g.querySelector(".xn-sel")?.focus({ preventScroll: true });
    this.cap.textContent = this.caption();
  }
  caption() {
    const { D, nb, i, k } = this, cls = nb.classes, own = [], wrong = [];
    for (let l = 0; l < D.L; l++) { const [o, w] = D.count(i, k, l); own.push(o); wrong.push(w); }
    const a = nb.answers[i][k], y = nb.label[i], d = nb.dest[i], on = cls[y], dn = cls[d];
    const A = `Attacked copy at ${k}/255: ` + (a === y ? `the network answers ${cls[a]} (not fooled).` : a === d ? `the network answers ${cls[a]} (fooled).` : `the network answers ${cls[a]} (wrong). The full-strength answer is ${dn}.`);
    const L = lasting(own, wrong), last = D.L - 1;
    if (L == null) return A + (own[last] === wrong[last] ? ` Wrong-class (${dn}) neighbours never stay ahead: at layer 10 they are tied, ${own[last]} each.`
      : ` Wrong-class (${dn}) neighbours never stay ahead: at layer 10 it is ${own[last]} ${on} to ${wrong[last]} ${dn}.`);
    const early = []; for (let l = 0; l < L - 1; l++) if (wrong[l] > own[l]) early.push(l + 1);
    return A + (early.length ? ` Wrong-class (${dn}) neighbours outnumber original (${on}) ones for good from layer ${L}; they were also ahead earlier, at layer${early.length > 1 ? "s" : ""} ${ranges(early)}.`
      : ` Wrong-class (${dn}) neighbours outnumber original (${on}) ones from layer ${L} on.`);
  }
}

// ---- setup: the copies, and how a copy is read (one real strip of 15)
async function setup(fig, story, D) {
  const nb = story.nbrs, i = nb.presets[0], cls = nb.classes, l = +(fig.dataset.layer || 7) - 1, url = rel(fig.dataset.tiles, document.baseURI);
  const pos = n => `background-position:${n * 100 / 3}% 0`;
  const t = (n, cap, tag) => h("div", { class: "xn-setup-item" }, h("span", { class: "xn-tile", style: `background-image:url(${url});${pos(n)}` }, tag ? h("em", { text: tag }) : null), h("span", { class: "xn-setup-cap", html: cap }));
  const chip = c => answerChip(nb, i, c, false);
  const op = ch => h("span", { class: "xn-op", "aria-hidden": "true", text: ch });
  const A = h("div", { class: "xn-setup" },
    h("div", { class: "xn-setup-src" }, t(0, "test image")),
    h("div", { class: "xn-setup-rows" },
      h("div", { class: "xn-setup-row" }, op("+"), t(1, "random speckle", "illustration"), op("="), h("div", { class: "xn-setup-item" }, h("span", { class: "xn-tile xn-tile-none", text: "copy not saved" }), chip(9))),
      h("div", { class: "xn-setup-row" }, op("+"), t(2, "crafted speckle (the attack)"), op("="), h("div", { class: "xn-setup-item" }, h("span", { class: "xn-tile", style: `background-image:url(${url});${pos(3)}` }), chip(8)))));
  const ids = [...D.ids(i, 8, l)], [own, wrong] = D.count(i, 8, l);
  const say = h("p", { class: "xn-say xn-say-phone", "aria-live": "polite", text: "Tap an image to see its class." });
  const strip = h("div", { class: "xn-strip xn-strip-named" }, ...ids.map((j, rank) => h("span", { class: "xn-named" }, refThumb(D, j, 36, i, name => { say.textContent = `Neighbour ${rank + 1} of ${D.K}: ${name}.`; }), h("small", { text: cls[D.labels[j]] }))));
  // the network as a row of slabs, as in the primer; the numbers under it are this page's layers
  const slabs = ["stem", ...Array.from({ length: 9 }, (_, k) => String(k + 1)), "pool", "out"], block = l ? `resblock ${l}` : "stem";
  const net = h("div", { class: "x-net xn-net", style: "--n:12", role: "img", "aria-label": `ResNet-20: a stem, nine residual blocks with skip connections, pooling and the output. Layer ${l + 1} on this page is ${block}.` },
    h("div", { class: "x-net-cap", text: "ResNet-20 (arcs: skip connections) · numbers below the blocks: this page’s layers · the answer is read at “out”" }),
    ...slabs.map((s, k) => h("i", { class: [k === l ? "on" : "", k > 0 && k < 10 ? "res" : ""].join(" ").trim() || null, text: s })),
    ...Array.from({ length: 10 }, (_, k) => h("span", { class: k === l ? "on" : null, style: `grid-column:${k + 1}`, text: String(k + 1) })));
  const B = h("div", { class: "xn-read" }, net, h("div", { class: "xn-striptitle", text: `Attacked copy at layer ${l + 1} (${block}): its 15 closest clean images` }), strip, say,
    h("p", { class: "xn-tally" }, h("i", { class: "xn-sq xn-own" }), `${own} ${cls[nb.label[i]]}`, h("i", { class: "xn-sq xn-wrong" }), `${wrong} ${cls[nb.dest[i]]}`, h("i", { class: "xn-sq xn-other" }), `${D.K - own - wrong} other`));
  fig.insertBefore(h("div", { class: "xn xn-setupwrap" }, A, B), fig.querySelector(":scope > figcaption"));
}

// ---- one bar: when the wrong class takes a lasting lead, each image at its first tested fooling amount
function bar(fig, story) {
  const f = story.firstfool, total = f.l10 + f.earlier + f.never;
  const seg = (n, cls, label) => h("div", { class: "xn-seg " + cls, style: `flex:${n} 0 0` }, h("span", {}, h("b", { text: thousands(n) }), " " + label));
  const el = h("div", { class: "xn xn-barwrap" },
    h("div", { class: "x-figtitle", text: `${thousands(total)} images, each at the first tested amount that fools it: when does the wrong class take a lasting lead among its 15 closest?` }),
    h("div", { class: "xn-bar", role: "img", "aria-label": `from layer 10: ${f.l10}; earlier: ${f.earlier}; never: ${f.never}` }, seg(f.l10, "xn-seg-l10", "from layer 10"), seg(f.earlier, "xn-seg-early", "earlier"), seg(f.never_own, "xn-seg-never", "never: original still ahead at layer 10"), seg(f.never_tie, "xn-seg-tie", "never: tied")),
    h("ul", { class: "xn-barkey" },
      h("li", {}, h("i", { class: "xn-sq xn-wrong" }), h("b", { text: thousands(f.l10) }), " from layer 10"),
      h("li", {}, h("i", { class: "xn-sq xn-wrong xn-half" }), h("b", { text: thousands(f.earlier) }), " from an earlier layer"),
      h("li", {}, h("i", { class: "xn-sq xn-own" }), h("b", { text: thousands(f.never) }), ` never: original still ahead at layer 10 (${f.never_own}) or tied (${f.never_tie})`)));
  fig.insertBefore(el, fig.querySelector(":scope > figcaption"));
}

// ---- the paired check: the same images at two amounts
function paired(fig, story) {
  const p = story.paired, wrap = h("div", { class: "xn xn-paired" });
  const panels = [["at 3/255", p.k3], ["at 8/255", p.k8]].map(([title, d]) => { const host = h("div", { class: "xch" }); wrap.append(h("div", { class: "xn-pane" }, h("div", { class: "x-figtitle", text: title }), host)); return { host, d }; });
  wrap.append(h("p", { class: "xn-key" }, h("i", { class: "xn-sq xn-own" }), "original class", h("i", { class: "xn-sq xn-wrong" }), "wrong class", h("span", { text: " · tick: wrong class ahead from here, on average" })));
  fig.insertBefore(wrap, fig.querySelector(":scope > figcaption"));
  const draw = () => panels.forEach(({ host, d }) => chart(host, { small: true, tick: d.takeover, series: [{ y: d.own, cls: "xn-own" }, { y: d.wrong, cls: "xn-wrong" }] }));
  draw(); new ResizeObserver(draw).observe(wrap);
}

export async function mount(fig) {
  if (fig.__nb) return; fig.__nb = true;
  try {
    const story = await load(fig.dataset.nb), k = fig.dataset.kind || "main";
    if (k === "bar") bar(fig, story);
    else if (k === "paired") paired(fig, story);
    else { const D = await loadNbrs(story); if (k === "setup") await setup(fig, story, D); else fig.__main = new Main(fig, story, D); }
  } catch (e) {
    console.error("x-nb:", e);
    fig.insertBefore(h("div", { class: "xn xm-failed", text: "Figure not drawn: " + e.message }), fig.querySelector(":scope > figcaption"));
  }
}
