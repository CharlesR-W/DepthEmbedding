// Figures for the "is the computation monotonic?" page (figure.x-mono[data-mono="assets/x/mono.json#<key>"]).
// keys: depth    – distance of each layer's geometry to the logits', and the change per step, one panel per case
//       reversal – the planted back-step control (a toy chain whose order is known)
//       ends     – adjusted Rand index between the clusters from two ends and from every layer, with the two halves
//       planted  – the planted-layer control for the ends test
//       layers   – each layer's own clusters against the first and the last layer's
//       explore  – the clusters-through-depth explorer (bands of the talk's per-layer k-means, map, cluster tiles)
// The explorer's scatter and bands follow the Talk tab's "Clusters through depth" slide (js/talk_v2_sets.js): rings
// coloured by cluster on the map at one layer, a depth slider with Play, and bands whose thickness is the number of
// images in each per-layer cluster.
const h = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const NS = "http://www.w3.org/2000/svg";
const s = (tag, attrs = {}, text) => { const e = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v); if (text != null) e.textContent = text; return e; };
const rel = file => new URL(file, document.baseURI).href;
const bytes = b => Uint8Array.from(atob(b), c => c.charCodeAt(0));
const put = (fig, ...nodes) => { const cap = fig.querySelector(":scope > figcaption"); if (cap) cap.before(...nodes); else fig.append(...nodes); };
const f2 = v => (v < 0 ? "−" : "") + Math.abs(v).toFixed(2);
const f3 = v => (v < 0 ? "−" : "") + Math.abs(v).toFixed(3);
const sg4 = v => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(4);
const gunzip = url => fetch(rel(url)).then(r => { if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); return new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer(); }).then(b => new Uint8Array(b));
const cache = new Map();
const json = url => { if (!cache.has(url)) cache.set(url, fetch(rel(url)).then(r => { if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); return r.json(); })); return cache.get(url); };
const bin = url => { if (!cache.has(url)) cache.set(url, gunzip(url)); return cache.get(url); };
const REDUCED = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const CASE_SHORT = { cifar: "ResNet-20 · CIFAR-10", inval: "ResNet-50 · ImageNet", c10up: "ResNet-50 · CIFAR images" };

// cluster colours: the Talk tab's twelve cluster colours (--st-k0…11), then evenly spaced hues for k > 12
function palette(el) {
  const cs = getComputedStyle(el), dark = document.documentElement.dataset.theme === "dark" ||
    (!document.documentElement.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
  const base = Array.from({ length: 12 }, (_, i) => cs.getPropertyValue(`--st-k${i}`).trim() || "#888");
  return { k: j => j < 12 ? base[j] : `hsl(${(j * 137.508) % 360} ${dark ? 55 : 60}% ${dark ? 64 : 42}%)`,
           fg: cs.getPropertyValue("--fg").trim() || "#111", mute: cs.getPropertyValue("--mute").trim() || "#888",
           line: cs.getPropertyValue("--line").trim() || "#ccc", accent: cs.getPropertyValue("--accent").trim() || "#c2410c",
           surface: cs.getPropertyValue("--surface").trim() || "#fff" };
}

export async function mount(fig) {
  if (fig.__mono) return; fig.__mono = true;
  try {
    const [url, key] = fig.dataset.mono.split("#");
    const spec = (await json(url))[key];
    if (!spec) throw new Error(`${url}: no key ${key}`);
    ({ depth, reversal: reversalFig, ends, planted, layers, explore })[key](fig, spec);
  } catch (e) { console.error("x-mono:", e); fig.append(h("p", "x-err", "This figure could not be loaded.")); }
}

function seg(options, current, onPick, label) {
  const g = h("div", "xe-seg"); g.setAttribute("role", "group"); if (label) g.setAttribute("aria-label", label);
  const buttons = options.map(([v, text, title]) => {
    const b = h("button", null, text); b.type = "button"; b.dataset.v = v; if (title) b.title = title;
    b.addEventListener("click", () => { if (!b.disabled) onPick(v); });
    g.append(b); return b;
  });
  const set = (v, enabled) => buttons.forEach(b => { b.setAttribute("aria-pressed", String(b.dataset.v === String(v)));
    if (enabled) { b.disabled = !enabled(b.dataset.v); b.hidden = b.disabled; } });
  set(current);
  return { el: g, set };
}
// wide charts scroll sideways inside their own box on a phone, never the page
const wideWrap = svg => { const d = h("div", "xo-scroll"); d.append(svg); return d; };
const ctlRow = (...items) => { const d = h("div", "xo-ctl"); items.forEach(([lab, el]) => { const w = h("label", "xo-ctl-item"); w.append(h("span", "xo-ctl-lab", lab), el); d.append(w); }); return d; };

// ------------------------------------------------------------------------------------------------ depth (measure B)
function depth(fig, spec) {
  const W = 300, PH = 150, SH = 132, GAP = 30, LM = 40, RM = 10, TOP = 44;
  const host = h("div", "xo-depth");
  const read = h("p", "xo-read"); read.textContent = "Hover a step to read it.";
  spec.cases.forEach(c => {
    const L = c.sites.length, svg = s("svg", { viewBox: `0 0 ${W} ${TOP + PH + GAP + SH + 34}`, class: "xo-svg", role: "img",
      "aria-label": `${c.title}: distance of each layer's geometry to the logits', and its change at each step` });
    const X = i => LM + (W - LM - RM) * i / (L - 1), Y = v => TOP + PH * (1 - v);
    svg.append(s("text", { x: LM, y: 16, class: "xo-ptitle" }, c.title));
    [0, 0.5, 1].forEach(v => svg.append(s("line", { x1: LM, x2: W - RM, y1: Y(v), y2: Y(v), class: "xo-grid" }), s("text", { x: LM - 6, y: Y(v) + 4, class: "xo-tick", "text-anchor": "end" }, String(v))));
    svg.append(s("text", { x: 11, y: TOP + PH / 2, class: "xo-axl", transform: `rotate(-90 11 ${TOP + PH / 2})`, "text-anchor": "middle" }, "distance to logits"));
    // pixels → stem drawn dashed: the input is not a layer of the network
    svg.append(s("path", { d: `M${X(0)},${Y(c.distance[0])} L${X(1)},${Y(c.distance[1])}`, class: "xo-curve xo-dash" }));
    svg.append(s("path", { d: "M" + c.distance.slice(1).map((v, i) => `${X(i + 1)},${Y(v)}`).join(" L"), class: "xo-curve" }));
    const hot = s("path", { class: "xo-curve-hot", d: "" }); svg.append(hot);
    c.distance.forEach((v, i) => svg.append(s("circle", { cx: X(i), cy: Y(v), r: 2.4, class: "xo-dot" })));
    // per-step change, stem→resblock 1 … pooled→logits (step i sits between sites i+1 and i+2)
    const lo = -0.06, hi = 0.03, top2 = TOP + PH + GAP, Y2 = v => top2 + SH * (hi - Math.max(lo, Math.min(hi, v))) / (hi - lo);
    svg.append(s("rect", { x: LM, y: Y2(hi), width: W - LM - RM, height: Y2(0) - Y2(hi), class: "xo-away" }));
    svg.append(s("text", { x: W - RM - 4, y: Y2(hi) + 12, class: "xo-tick xo-away-t", "text-anchor": "end" }, "away from logits ↑"));
    [-0.05, 0, 0.02].forEach(v => svg.append(s("line", { x1: LM, x2: W - RM, y1: Y2(v), y2: Y2(v), class: v ? "xo-grid" : "xo-zero" }), s("text", { x: LM - 6, y: Y2(v) + 4, class: "xo-tick", "text-anchor": "end" }, v ? (v > 0 ? "+" : "−") + Math.abs(v).toFixed(2) : "0")));
    svg.append(s("text", { x: 11, y: top2 + SH / 2, class: "xo-axl", transform: `rotate(-90 11 ${top2 + SH / 2})`, "text-anchor": "middle" }, "change per step"));
    c.steps.forEach((v, i) => {
      const x = (X(i + 1) + X(i + 2)) / 2, [a, b] = c.ci[i], rise = v > 0, res = c.resolved.includes(i);
      svg.append(s("line", { x1: x, x2: x, y1: Y2(a), y2: Y2(b), class: "xo-ci" + (rise ? " xo-rise" : "") }));
      if (v < lo) svg.append(s("path", { d: `M${x - 4},${Y2(lo) - 6} L${x + 4},${Y2(lo) - 6} L${x},${Y2(lo)} Z`, class: "xo-clip" }));
      else svg.append(s("circle", { cx: x, cy: Y2(v), r: rise ? 4 : 2.6, class: rise ? (res ? "xo-rise-f" : "xo-rise-o") : "xo-step" }));
      const hit = s("rect", { x: x - (X(1) - X(0)) / 2, y: TOP, width: X(1) - X(0), height: PH + GAP + SH, class: "xo-hit" });
      const say = () => { hot.setAttribute("d", `M${X(i + 1)},${Y(c.distance[i + 1])} L${X(i + 2)},${Y(c.distance[i + 2])}`);
        read.innerHTML = ""; read.append(h("b", null, `${c.title}, ${c.sites[i + 1]} → ${c.sites[i + 2]}: `),
          `${sg4(v)} (95% interval ${sg4(a)} to ${sg4(b)})` + (rise ? (res ? " — a step away, interval above 0" : " — a step away, interval includes 0") : "")); };
      hit.addEventListener("pointerenter", say); hit.addEventListener("click", say);
      hit.addEventListener("pointerleave", () => hot.setAttribute("d", ""));
      svg.append(hit);
    });
    // x labels: first, a few blocks, last
    const show = new Set([0, L - 1, Math.round((L - 1) / 2)]);
    c.sites.forEach((n, i) => { if (show.has(i)) svg.append(s("text", { x: X(i), y: top2 + SH + 16, class: "xo-tick", "text-anchor": i === 0 ? "start" : i === L - 1 ? "end" : "middle" }, n)); });
    const tag = c.resolved.length ? `${c.rises.length} steps away, ${c.resolved.length} resolved` : c.rises.length ? `${c.rises.length} small steps away, none resolved` : "no step away";
    svg.append(s("text", { x: LM, y: 31, class: "xo-ptag" + (c.resolved.length ? " xo-ptag-hot" : "") }, tag));
    host.append(svg);
  });
  const key = h("div", "xo-key");
  key.innerHTML = '<span><i class="xo-k-step"></i>step toward the logits</span><span><i class="xo-k-o"></i>step away, 95% interval includes 0</span><span><i class="xo-k-f"></i>step away, interval above 0</span><span><i class="xo-k-clip"></i>larger drop, off the scale</span>';
  put(fig, host, key, read);
}

function reversalFig(fig, spec) {
  const W = 300, H = 150, LM = 34, RM = 10, TOP = 26, PH = 96;
  const host = h("div", "xo-depth");
  spec.cases.forEach(c => {
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "xo-svg", role: "img", "aria-label": `${CASE_SHORT[c.id]}: toy chain distances in order and with planted back-steps` });
    const n = c.ordered.length, X = i => LM + (W - LM - RM) * i / (n - 1), Y = v => TOP + PH * (1 - v);
    svg.append(s("text", { x: LM, y: 14, class: "xo-ptitle" }, CASE_SHORT[c.id]));
    [0, 1].forEach(v => svg.append(s("line", { x1: LM, x2: W - RM, y1: Y(v), y2: Y(v), class: "xo-grid" }), s("text", { x: LM - 6, y: Y(v) + 4, class: "xo-tick", "text-anchor": "end" }, String(v))));
    svg.append(s("path", { d: "M" + c.ordered.map((v, i) => `${X(i)},${Y(v)}`).join(" L"), class: "xo-curve" }));
    svg.append(s("path", { d: "M" + c.backtracking.map((v, i) => `${X(i)},${Y(v)}`).join(" L"), class: "xo-curve xo-curve-b" }));
    c.planted.forEach(e => svg.append(s("circle", { cx: (X(e) + X(e + 1)) / 2, cy: (Y(c.backtracking[e]) + Y(c.backtracking[e + 1])) / 2, r: 4.5, class: "xo-rise-f" })));
    svg.append(s("text", { x: LM, y: H - 8, class: "xo-tick" }, "stem"), s("text", { x: W - RM, y: H - 8, class: "xo-tick", "text-anchor": "end" }, "logits"));
    host.append(svg);
  });
  const key = h("div", "xo-key");
  key.innerHTML = '<span><i class="xo-k-line"></i>layers in order</span><span><i class="xo-k-line xo-k-line-b"></i>same layers, reordered to go back twice</span><span><i class="xo-k-f"></i>a planted step back, found</span>';
  put(fig, host, key);
}

// ------------------------------------------------------------------------------------------------ ends vs whole (measure A)
function ends(fig, spec) {
  const st = { k: spec.default, g: "stem" };
  const kSeg = seg(spec.ks.map(k => [String(k), String(k)]), st.k, v => { st.k = v; draw(); }, "number of clusters k");
  const gSeg = seg([["stem", "stem + logits"], ["pix", "pixels + logits"]], st.g, v => { st.g = v; draw(); }, "which two ends");
  const host = h("div", "xo-ends"), read = h("p", "xo-read", "Hover a mark to read it.");
  put(fig, ctlRow(["two ends", gSeg.el], ["clusters k", kSeg.el]), host, read);
  const ROWS = [["ends_full", "two ends  vs  every layer", "xo-m-main"],
                ["crop_full", "every layer, read at its two ends  vs  every layer", "xo-m-crop"],
                ["ends_crop", "two ends  vs  every layer, read at its two ends", "xo-m-re"]];
  function draw() {
    kSeg.set(st.k); gSeg.set(st.g); host.innerHTML = "";
    const narrow = fig.clientWidth < 620, rows = spec.by_k[st.k].filter(r => r.group === st.g), W = narrow ? 400 : 900, LM = narrow ? 12 : 330, RM = narrow ? 34 : 30, RH = narrow ? 34 : 24, TO = narrow ? 14 : 0, BH = RH * 3 + 30 + TO;
    const H = 26 + rows.length * BH + 30, X = v => LM + (W - LM - RM) * Math.max(0, v);
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "xo-svg xo-wide", role: "img", "aria-label": "Adjusted Rand index between clusterings, per case" });
    [0, 0.25, 0.5, 0.75, 1].forEach(v => svg.append(s("line", { x1: X(v), x2: X(v), y1: 20, y2: H - 26, class: v ? "xo-grid" : "xo-zero" }), s("text", { x: X(v), y: H - 10, class: "xo-tick", "text-anchor": "middle" }, String(v))));
    svg.append(s("text", { x: X(0), y: 12, class: "xo-tick" }, "0 = chance"), s("text", { x: X(1), y: 12, class: "xo-tick", "text-anchor": "end" }, "1 = same clusters"));
    rows.forEach((r, b) => {
      const y0 = 26 + b * BH;
      svg.append(s("text", { x: 4, y: y0 + 12, class: "xo-ptitle" }, CASE_SHORT[r.case]));
      ROWS.forEach(([key, label, cls], j) => {
        const y = y0 + 30 + TO + j * RH, v = r[key];
        svg.append(narrow ? s("text", { x: LM, y: y - 9, class: "xo-rowl" + (j ? "" : " xo-rowl-main") }, label) : s("text", { x: LM - 12, y: y + 4, class: "xo-rowl" + (j ? "" : " xo-rowl-main"), "text-anchor": "end" }, label));
        svg.append(s("line", { x1: X(0), x2: X(v), y1: y, y2: y, class: "xo-stem" }));
        if (j === 0) {
          // restart agreement: each construction re-run with other seeds (mean; hover for the 90% range)
          [["full", "every layer, run again"], ["ends", "two ends, run again"]].forEach(([q, word], u) => {
            const [m, a, z] = r.restart[q], x = X(m);
            svg.append(s("rect", { x: X(a), y: y - 9 - u * 0, width: Math.max(1, X(z) - X(a)), height: 3, class: "xo-rs-band", transform: `translate(0 ${u ? 15 : -3})` }));
            const t = s("line", { x1: x, x2: x, y1: y - 10, y2: y + 10, class: "xo-rs" + (u ? " xo-rs-b" : "") });
            const hit = s("rect", { x: x - 5, y: y - 12, width: 10, height: 24, class: "xo-hit" });
            const say = () => { read.innerHTML = ""; read.append(h("b", null, `${CASE_SHORT[r.case]}, ${word}: `), `${f2(m)} on average (90% of re-runs ${f2(a)}–${f2(z)}). The two-ends score can be read against this ceiling.`); };
            hit.addEventListener("pointerenter", say); hit.addEventListener("click", say);
            svg.append(t, hit);
          });
        }
        const mark = s("circle", { cx: X(v), cy: y, r: j ? 5 : 7, class: cls });
        const hit = s("rect", { x: X(0), y: y - RH / 2, width: X(v) - X(0) + 8, height: RH, class: "xo-hit" });
        const say = () => { read.innerHTML = ""; read.append(h("b", null, `${CASE_SHORT[r.case]}: `), `${label.replace(/\s+/g, " ")}: ARI ${f2(v)}`); };
        hit.addEventListener("pointerenter", say); hit.addEventListener("click", say);
        svg.append(mark, s("text", { x: X(v) + 11, y: y + 4, class: "xo-val" }, f2(v)), hit);
      });
    });
    host.append(narrow ? svg : wideWrap(svg));
    const key = h("div", "xo-key");
    key.innerHTML = '<span><i class="xo-k-rs"></i>every layer, run again (mean)</span><span><i class="xo-k-rs xo-k-rs-b"></i>two ends, run again (mean)</span><span><i class="xo-k-band"></i>90% of re-runs</span>';
    host.append(key);
  }
  draw();
  let wasNarrow = fig.clientWidth < 620;
  new ResizeObserver(() => { const n = fig.clientWidth < 620; if (n !== wasNarrow) { wasNarrow = n; draw(); } }).observe(fig);
}

function planted(fig, spec) {
  const W = 900, LM = 230, RM = 30, RH = 34, H = 36 + spec.rows.length * RH + 24, X = v => LM + (W - LM - RM) * v;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "xo-svg xo-wide", role: "img", "aria-label": "Two ends vs every layer, before and after one inner site is replaced by a random partition" });
  [0, 0.5, 1].forEach(v => svg.append(s("line", { x1: X(v), x2: X(v), y1: 24, y2: H - 22, class: "xo-grid" }), s("text", { x: X(v), y: H - 6, class: "xo-tick", "text-anchor": "middle" }, String(v))));
  svg.append(s("text", { x: X(0), y: 14, class: "xo-tick" }, "two ends vs every layer (ARI)"));
  spec.rows.forEach((r, i) => {
    const y = 40 + i * RH;
    svg.append(s("text", { x: LM - 12, y: y + 4, class: "xo-rowl", "text-anchor": "end" }, CASE_SHORT[r.case]));
    svg.append(s("line", { x1: X(r.before), x2: X(r.after), y1: y, y2: y, class: "xo-arrow" }));
    svg.append(s("circle", { cx: X(r.before), cy: y, r: 6, class: "xo-m-crop" }), s("circle", { cx: X(r.after), cy: y, r: 6, class: "xo-m-main" }));
    svg.append(s("text", { x: X(Math.max(r.before, r.after)) + 12, y: y + 4, class: "xo-val" }, `${f2(r.before)} → ${f2(r.after)}`));
  });
  const key = h("div", "xo-key");
  key.innerHTML = '<span><i class="xo-k-crop"></i>toy chain, stem to logits</span><span><i class="xo-k-main"></i>same chain, one inner site replaced by a random grouping</span>';
  put(fig, wideWrap(svg), key);
}

function layers(fig, spec) {
  const host = h("div", "xo-depth");
  spec.cases.forEach(c => {
    const W = 300, H = 170, LM = 30, RM = 10, TOP = 26, PH = 110, L = c.sites.length;
    const X = i => LM + (W - LM - RM) * i / (L - 1), Y = v => TOP + PH * (1 - v);
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "xo-svg", role: "img", "aria-label": `${CASE_SHORT[c.case]}: each layer's clusters against the first and last layer's` });
    svg.append(s("text", { x: LM, y: 14, class: "xo-ptitle" }, CASE_SHORT[c.case]));
    [0, 1].forEach(v => svg.append(s("line", { x1: LM, x2: W - RM, y1: Y(v), y2: Y(v), class: "xo-grid" }), s("text", { x: LM - 6, y: Y(v) + 4, class: "xo-tick", "text-anchor": "end" }, String(v))));
    svg.append(s("path", { d: "M" + c.first.map((v, i) => `${X(i)},${Y(v)}`).join(" L"), class: "xo-curve xo-curve-b" }));
    svg.append(s("path", { d: "M" + c.last.map((v, i) => `${X(i)},${Y(v)}`).join(" L"), class: "xo-curve" }));
    svg.append(s("text", { x: LM, y: H - 8, class: "xo-tick" }, c.sites[0]), s("text", { x: W - RM, y: H - 8, class: "xo-tick", "text-anchor": "end" }, c.sites[L - 1]));
    host.append(svg);
  });
  const key = h("div", "xo-key");
  key.innerHTML = '<span><i class="xo-k-line xo-k-line-b"></i>against the first layer’s clusters</span><span><i class="xo-k-line"></i>against the last layer’s clusters</span>';
  put(fig, host, key);
}

// ------------------------------------------------------------------------------------------------ explorer
const ROW_LABEL = { "full": "every layer", "full+pix": "every layer, with pixels", "stem-logits": "stem + logits", "pix-logits": "pixels + logits",
  "stem-labels": "stem + labels", "pix-labels": "pixels + labels", "classes": "true classes" };
const REF_LABEL = { "full": "every layer (stem to logits)", "full+pix": "every layer (pixels to logits)", "full/labels": "every layer, labels in place of logits (stem to labels)",
  "full+pix/labels": "every layer, labels in place of logits (pixels to labels)" };
// which sites a row's clusters are computed from, as a function of the reference chain's site names
const LIT = { "full": n => n !== "pixels", "full+pix": () => true, "stem-logits": n => n === "stem" || n === "logits", "pix-logits": n => n === "pixels" || n === "logits",
  "stem-labels": n => n === "stem" || n === "labels", "pix-labels": n => n === "pixels" || n === "labels", "classes": () => false };

function explore(fig, spec) {
  const st = { case: spec.cases[0].id, row: "stem-logits", k: null, t: 0, hi: -1, play: 0 };
  const caseSeg = seg(spec.cases.map(c => [c.id, CASE_SHORT[c.id]]), st.case, v => { st.case = v; st.k = null; load(); }, "case");
  const rowSeg = seg(spec.rows.map(r => [r, ROW_LABEL[r]]), st.row, v => { st.row = v; load(); }, "clusters from");
  const kSeg = seg([5, 10, 20, 40].map(k => [String(k), String(k)]), "10", v => { st.k = v; load(); }, "number of clusters k");
  const chain = h("div", "xo-chain"), readout = h("div", "xo-readout"), caveat = h("p", "xo-caveat");
  const stage = h("div", "xo-stage"), bandsBox = h("div", "xo-bands"), mapBox = h("div", "xo-map");
  const cv = h("canvas", "xo-cv"); cv.setAttribute("role", "img");
  const tip = h("div", "xo-tip"); tip.hidden = true;
  mapBox.append(cv, tip);
  const clock = h("div", "xo-clock"), playB = h("button", "xo-play", "▶ Play"), slider = h("input"), layerName = h("span", "xo-layer");
  playB.type = "button"; slider.type = "range"; slider.min = 0; slider.step = 0.01; slider.value = 0; slider.setAttribute("aria-label", "layer");
  clock.append(playB, slider, layerName);
  const mapCol = h("div", "xo-mapcol"); mapCol.append(mapBox, clock);
  stage.append(bandsBox, mapCol);
  const tilesHead = h("div", "xo-tiles-head"), tiles = h("div", "xo-tiles");
  put(fig, ctlRow(["case", caseSeg.el]), ctlRow(["clusters from", rowSeg.el], ["k", kSeg.el]), chain, readout, caveat, stage, tilesHead, tiles);
  let D = null, col = palette(fig), seq = 0;
  addEventListener("themechange", () => { col = palette(fig); if (D) { drawBands(); drawMap(); paintTiles(); } });
  new ResizeObserver(() => D && drawMap()).observe(cv);

  async function load() {
    const my = ++seq, meta = spec.cases.find(c => c.id === st.case);
    caseSeg.set(st.case);
    const doc = await json(meta.file); if (my !== seq) return;
    const avail = k => !!doc.parts[k]?.[st.row];
    if (!st.k || !avail(st.k)) st.k = avail(String(meta.default_k)) ? String(meta.default_k) : ["10", "5", "20", "40"].find(avail);
    rowSeg.set(st.row); kSeg.set(st.k, avail);
    const P = doc.parts[st.k][st.row], ref = P.ref, C = doc.chains[ref];
    const [xy, talk] = await Promise.all([bin(C.coords), bin(C.talk[st.k])]); if (my !== seq) return;
    const lab = bytes(P.labels), truth = bytes(doc.truth), k = +st.k, N = doc.n, L = C.L;
    // per-layer radius for the map, as the talk does (99th percentile of |coordinate|)
    const R = Array.from({ length: L }, (_, l) => { const a = []; for (let i = 0; i < N; i++) { const q = (l * N + i) * 3; a.push(Math.abs(xy[q] / 127.5 - 1), Math.abs(xy[q + 1] / 127.5 - 1)); } a.sort((x, y) => x - y); return (a[Math.floor(a.length * 0.99)] || 1) * 1.08; });
    D = { doc, meta, P, ref, C, xy, talk, lab, truth, k, N, L, R };
    st.t = Math.min(st.t, L - 1); slider.max = L - 1; slider.value = st.t; st.hi = -1;
    drawChain(); drawReadout(); drawBands(); drawMap(); drawTiles();
  }

  function drawChain() {
    const { C, ref } = D, names = C.sites, lit = LIT[st.row], n = names.length;
    chain.innerHTML = "";
    const net = h("div", "x-net xo-net"); net.style.setProperty("--n", n);
    net.setAttribute("role", "img"); net.setAttribute("aria-label", `Sites used: ${names.filter(lit).join(", ") || "none (true classes)"}`);
    names.forEach(nm => { const i = h("i", (lit(nm) ? "on" : "") + (nm.startsWith("resblock") ? " res" : ""), nm.startsWith("resblock") ? nm.slice(9) : nm === "pooled" ? "pool" : nm === "pixels" ? "pix" : nm); i.title = nm; net.append(i); });
    const cap = h("div", "xo-chain-cap");
    cap.append(h("b", null, st.row === "classes" ? "Clusters: the true classes." : `Clusters from: ${ROW_LABEL[st.row]}`), ` (highlighted). Map, bands and colours: ${REF_LABEL[ref]}.`);
    chain.append(net, cap);
  }

  function drawReadout() {
    const { P, ref } = D;
    readout.innerHTML = "";
    const same = st.row === ref;
    const a = h("span", "xo-ro"); a.append("ARI with ", h("b", null, REF_LABEL[ref].replace(/ \(.*\)/, "")), ": ", h("b", "xo-big", same ? "1 (this is it)" : f2(P.ari)));
    readout.append(a);
    if (P.restart) { const r = h("span", "xo-ro"); r.append(`run again with other seeds: ${f2(P.restart[0])} (90% ${f2(P.restart[1])}–${f2(P.restart[2])})`); readout.append(r); }
    const c = h("span", "xo-ro"); c.append(`ARI with the true classes: ${f2(P.classes)}`); readout.append(c);
    const isLabel = st.row.endsWith("labels"), atClasses = +st.k === D.meta.classes;
    caveat.hidden = !(isLabel || st.row === "classes");
    caveat.textContent = st.row === "classes" ? "Colours: each class takes the colour of the whole-path cluster it overlaps most."
      : atClasses ? `At k = ${st.k}, the number of classes, clusters built from ${ROW_LABEL[st.row]} are the true classes (ARI ${f2(P.classes)}): the label site dominates. Comparing them with every layer measures how class-like the whole-path clusters are, and the answer depends on an arbitrary scale chosen for the label site.`
      : `With labels as one end, k = ${st.k} differs from the number of classes (${D.meta.classes}), so these clusters are not simply the classes (ARI with the classes ${f2(P.classes)}). They still depend on an arbitrary scale chosen for the label site.`;
  }

  // bands: rows are the per-layer clusters of the reference chain's map (the talk's k-means of (image, layer) pairs),
  // ordered by mean depth; thickness at a layer = images in that cluster there; fill = the selected clusters
  function drawBands() {
    const { talk, lab, k, N, L, C } = D, W = 420, TOP = 20, BOT = 26, H = Math.max(300, Math.min(520, k * 22)) + TOP + BOT, LM = 8, RM = 8;
    const rowH = (H - TOP - BOT) / k, X = l => LM + (W - LM - RM) * l / (L - 1);
    const cnt = new Float32Array(k * L * k), tot = new Float32Array(k * L);
    for (let l = 0; l < L; l++) for (let i = 0; i < N; i++) { const c = talk[l * N + i]; cnt[(c * L + l) * k + lab[i]]++; tot[c * L + l]++; }
    let mx = 0; for (const v of tot) mx = Math.max(mx, v);
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "xo-svg xo-bandsvg", role: "img", "aria-label": "Per-layer clusters through depth, filled by the selected clusters" });
    const g = s("g"); svg.append(g);
    for (let c = 0; c < k; c++) {
      const cy = TOP + rowH * (c + 0.5), th = l => 0.92 * rowH * tot[c * L + l] / mx;
      let base = Array.from({ length: L }, (_, l) => cy - th(l) / 2);
      for (let j = 0; j < k; j++) {
        const hgt = Array.from({ length: L }, (_, l) => tot[c * L + l] ? th(l) * cnt[(c * L + l) * k + j] / tot[c * L + l] : 0);
        if (!hgt.some(v => v > 0.05)) { continue; }
        const top = base.map((v, l) => [X(l), v]), bot = base.map((v, l) => [X(l), v + hgt[l]]);
        g.append(s("path", { d: "M" + top.map(p => p.join(",")).join(" L") + " L" + bot.reverse().map(p => p.join(",")).join(" L") + " Z", fill: col.k(j), "data-j": j, class: "xo-stratum" }));
        base = base.map((v, l) => v + hgt[l]);
      }
    }
    const cur = s("line", { class: "xo-cursor", y1: TOP - 6, y2: H - BOT + 4 }); svg.append(cur);
    C.sites.forEach((n, l) => { if (l === 0 || l === L - 1 || l === Math.round((L - 1) / 2)) svg.append(s("text", { x: X(l), y: H - 8, class: "xo-tick", "text-anchor": l === 0 ? "start" : l === L - 1 ? "end" : "middle" }, n)); });
    svg.append(s("text", { x: W / 2, y: 12, class: "xo-tick", "text-anchor": "middle" }, `${k} groups of every image at every layer, one per row; depth left to right`));
    svg.addEventListener("pointermove", e => { const j = e.target.dataset?.j; highlight(j == null ? -1 : +j); });
    svg.addEventListener("pointerleave", () => highlight(-1));
    bandsBox.innerHTML = ""; bandsBox.append(svg);
    D.cursor = () => { const x = X(st.t); cur.setAttribute("x1", x); cur.setAttribute("x2", x); };
    D.cursor();
  }

  function drawMap() {
    if (!D) return;
    const r = cv.getBoundingClientRect(), dpr = devicePixelRatio || 1; if (!r.width) return;
    const Wp = Math.round(r.width * dpr), Hp = Math.round(r.height * dpr); if (cv.width !== Wp || cv.height !== Hp) { cv.width = Wp; cv.height = Hp; }
    const c = cv.getContext("2d"); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, r.width, r.height);
    const { xy, lab, N, L, R, k } = D, t = st.t, a = Math.floor(t), b = Math.min(L - 1, a + 1), f = t - a;
    const S = Math.min(r.width, r.height) / 2 - 8, cx = r.width / 2, cy = r.height / 2, Rz = (1 - f) * R[a] + f * R[b];
    const v = (l, i, q) => xy[(l * N + i) * 3 + q] / 127.5 - 1, cl = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
    const rad = Math.max(2.2, Math.min(3.4, r.width / 150)), pos = new Float32Array(N * 2);
    const paths = Array.from({ length: k }, () => new Path2D());
    for (let i = 0; i < N; i++) {
      const px = cl(cx + S * ((1 - f) * v(a, i, 0) + f * v(b, i, 0)) / Rz, 4, r.width - 4), py = cl(cy - S * ((1 - f) * v(a, i, 1) + f * v(b, i, 1)) / Rz, 4, r.height - 4);
      pos[2 * i] = px; pos[2 * i + 1] = py; const p = paths[lab[i]]; p.moveTo(px + rad, py); p.arc(px, py, rad, 0, 6.2832);
    }
    c.lineWidth = 1.4;
    paths.forEach((p, j) => { c.globalAlpha = st.hi < 0 ? 0.85 : j === st.hi ? 1 : 0.12; c.strokeStyle = col.k(j); c.stroke(p); });
    c.globalAlpha = 1; D.pos = pos; D.rad = rad;
    layerName.textContent = D.C.sites[Math.round(t)];
    cv.setAttribute("aria-label", `Map at ${D.C.sites[Math.round(t)]}: ${N} images as rings coloured by cluster`);
    D.cursor?.();
  }

  function sprite(id, px) {
    const sp = D.doc.sprite, e = h("span", "xe-tile xo-tile"), x = id % sp.cols, y = Math.floor(id / sp.cols);
    e.style.cssText = `--px:${px}px;background-image:url("${rel(sp.url)}");background-size:${sp.cols * px}px ${sp.rows * px}px;background-position:${-x * px}px ${-y * px}px`;
    return e;
  }

  function drawTiles() {
    const { P, lab, k, doc } = D, sizes = new Array(k).fill(0); lab.forEach(j => sizes[j]++);
    const order = [...sizes.keys()].filter(j => sizes[j]).sort((a, b) => sizes[b] - sizes[a]);
    tilesHead.textContent = `The ${order.length} clusters from ${ROW_LABEL[st.row]}, largest first: ${P.typical ? "typical images" : "the first images of each"} and the commonest classes. Hover one to pick out its images.`;
    tiles.innerHTML = "";
    order.forEach(j => {
      const card = h("div", "xo-card"); card.dataset.j = j;
      const head = h("div", "xo-card-h"), sw = h("i", "xo-sw"); head.append(sw, h("b", null, `${sizes[j]} images`));
      const ims = h("div", "xo-ims");
      const ids = P.typical ? (P.typical[String(j)] ?? []) : [...lab.keys()].filter(i => lab[i] === j).slice(0, 8);
      ids.forEach(i => ims.append(sprite(i, 30)));
      const cnt = P.counts[j] ?? [], tot = cnt.reduce((a, b) => a + b, 0) || 1;
      const top = [...cnt.keys()].sort((a, b) => cnt[b] - cnt[a]).slice(0, 3).filter(c => cnt[c] > 0);
      const cls = h("div", "xo-cls", top.map(c => `${doc.classes[c]} ${Math.round(100 * cnt[c] / tot)}%`).join(" · "));
      card.append(head, ims, cls);
      card.addEventListener("pointerenter", () => highlight(j)); card.addEventListener("pointerleave", () => highlight(-1));
      card.addEventListener("focus", () => highlight(j)); card.tabIndex = 0;
      tiles.append(card);
    });
    paintTiles();
  }
  function paintTiles() { tiles.querySelectorAll(".xo-card").forEach(cd => cd.querySelector(".xo-sw").style.background = col.k(+cd.dataset.j)); }

  function highlight(j) {
    if (st.hi === j) return; st.hi = j;
    bandsBox.querySelectorAll(".xo-stratum").forEach(p => p.classList.toggle("xo-dim", j >= 0 && +p.dataset.j !== j));
    tiles.querySelectorAll(".xo-card").forEach(cd => cd.classList.toggle("xo-on", +cd.dataset.j === j));
    drawMap();
  }

  // hover a ring: its image, class and cluster
  cv.addEventListener("pointermove", e => {
    if (!D?.pos) return; const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    let best = -1, bd = 64; for (let i = 0; i < D.N; i++) { const dx = D.pos[2 * i] - x, dy = D.pos[2 * i + 1] - y, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = i; } }
    if (best < 0) { tip.hidden = true; highlight(-1); return; }
    tip.innerHTML = ""; tip.append(sprite(best, 48), h("span", null, `${D.doc.classes[D.truth[best]]}`));
    tip.style.left = Math.min(r.width - 90, x + 12) + "px"; tip.style.top = Math.max(0, y - 70) + "px"; tip.hidden = false;
    highlight(D.lab[best]);
  });
  cv.addEventListener("pointerleave", () => { tip.hidden = true; highlight(-1); });

  slider.addEventListener("input", () => { stop(); st.t = +slider.value; drawMap(); });
  function stop() { if (st.play) cancelAnimationFrame(st.play); st.play = 0; playB.textContent = "▶ Play"; }
  playB.addEventListener("click", () => {
    if (st.play) { stop(); return; }
    if (REDUCED()) { st.t = st.t >= D.L - 1 ? 0 : Math.min(D.L - 1, Math.round(st.t) + 1); slider.value = st.t; drawMap(); return; }
    if (st.t >= D.L - 1) st.t = 0;
    playB.textContent = "❚❚ Pause"; let last = performance.now();
    const step = now => { st.t = Math.min(D.L - 1, st.t + (now - last) / 1000 * (D.L - 1) / 7); last = now; slider.value = st.t; drawMap();
      if (st.t < D.L - 1) st.play = requestAnimationFrame(step); else stop(); };
    st.play = requestAnimationFrame(step);
  });
  load().catch(e => { console.error("x-mono:", e); fig.append(h("p", "x-err", "This figure could not be loaded.")); });
}
