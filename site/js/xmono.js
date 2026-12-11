// Figures for the "is the computation monotonic?" page (figure.x-mono[data-mono="assets/x/mono.json#<key>"]).
// keys: depth    – distance of each layer's geometry to the logits', and the change per step, one panel per case
//       reversal – the planted back-step control (a toy chain whose order is known)
//       ends     – adjusted Rand index between the clusters from two ends and from every layer, with the two halves
//       planted  – the planted-layer control for the ends test
//       layers   – each layer's own clusters against the first and the last layer's
//       regroup  – R² of each layer's pair ranks fitted from the stem's and the logits', with two references
//       squares  – every layer against every other, under four similarity measures
//       spectral – distance to the logits inside the joint map, by coupling, with the raw curve for reference
//       explore  – the every-layer map beside the two-ends map (one rotation fitted on the shared sites), played together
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
    ({ regroup, depth, squares, spectral, reversal: reversalFig, ends, planted, layers, explore })[key](fig, spec);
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

// x labels for a chart over layers: residual-block numbers on one row (odd blocks when there are many),
// then "pixels, stem", "residual block →" and "logits" on a second row
function xLabels(svg, sites, X, y, lowest = -1) {
  const L = sites.length, every = L > 15 ? 2 : 1;
  sites.forEach((n, i) => { if (!n.startsWith("resblock")) return; const b = +n.slice(9);
    if ((b - 1) % every && i !== lowest) return;
    svg.append(s("text", { x: X(i), y, class: "xo-tick" + (i === lowest ? " xo-tick-hot" : ""), "text-anchor": "middle" }, String(b))); });
  svg.append(s("text", { x: X(0) - 4, y: y + 14, class: "xo-tick", "text-anchor": "start" }, sites[0] === "pixels" ? "pixels, stem" : sites[0]),
    s("text", { x: (X(2) + X(L - 3)) / 2, y: y + 14, class: "xo-tick", "text-anchor": "middle" }, "residual block →"),
    s("text", { x: X(L - 1) + 4, y: y + 14, class: "xo-tick", "text-anchor": "end" }, sites[L - 1]));
}

// ------------------------------------------------------------------------------------------------ depth (measure B)
function depth(fig, spec) {
  const W = 300, PH = 150, SH = 132, GAP = 30, LM = 40, RM = 10, TOP = 44;
  const host = h("div", "xo-depth");
  const read = h("p", "xo-read"); read.textContent = "Hover a step to read it.";
  spec.cases.forEach(c => {
    const L = c.sites.length, svg = s("svg", { viewBox: `0 0 ${W} ${TOP + PH + GAP + SH + 48}`, class: "xo-svg", role: "img",
      "aria-label": `${c.title}: distance of each layer's geometry to the logits', and its change at each step` });
    const X = i => LM + (W - LM - RM) * i / (L - 1), Y = v => TOP + PH * (1 - v);
    svg.append(s("text", { x: LM, y: 16, class: "xo-ptitle" }, c.title));
    [0, 0.5, 1].forEach(v => svg.append(s("line", { x1: LM, x2: W - RM, y1: Y(v), y2: Y(v), class: "xo-grid" }), s("text", { x: LM - 6, y: Y(v) + 4, class: "xo-tick", "text-anchor": "end" }, String(v))));
    svg.append(s("text", { x: 11, y: TOP + PH / 2, class: "xo-axl", transform: `rotate(-90 11 ${TOP + PH / 2})`, "text-anchor": "middle" }, "RSA distance to logits"));
    // pixels → stem drawn dashed: the input is not a layer of the network
    svg.append(s("path", { d: `M${X(0)},${Y(c.distance[0])} L${X(1)},${Y(c.distance[1])}`, class: "xo-curve xo-dash" }));
    svg.append(s("path", { d: "M" + c.distance.slice(1).map((v, i) => `${X(i + 1)},${Y(v)}`).join(" L"), class: "xo-curve" }));
    svg.append(s("line", { x1: X(c.lowest), x2: X(c.lowest), y1: TOP, y2: TOP + PH, class: "xo-mark" }),
      s("text", { x: X(c.lowest) - 4, y: TOP + 10, class: "xo-tick xo-tick-hot", "text-anchor": "end" }, `${c.sites[c.lowest].replace("resblock", "block")}: lowest R²`));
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
    xLabels(svg, c.sites, X, top2 + SH + 15, c.lowest);
    const tag = c.resolved.length ? `${c.rises.length} steps away, ${c.resolved.length} with 95% interval above 0` : c.rises.length ? `${c.rises.length} small steps away, none with interval above 0` : "no step away";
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
  const ROWS = [["ends_full", "two-ends map  vs  whole-path map", "xo-m-main", "two ends vs whole path"],
                ["crop_full", "whole-path map cut to its two end layers  vs  whole-path map", "xo-m-crop", "whole path cut to its ends vs whole path"],
                ["ends_crop", "two-ends map  vs  whole-path map cut to its two end layers", "xo-m-re", "two ends vs whole path cut to its ends"]];
  function draw() {
    kSeg.set(st.k); gSeg.set(st.g); host.innerHTML = "";
    const narrow = fig.clientWidth < 620, rows = spec.by_k[st.k].filter(r => r.group === st.g), W = narrow ? 400 : 900, LM = narrow ? 12 : 440, RM = narrow ? 34 : 30, RH = narrow ? 34 : 24, TO = narrow ? 14 : 0, BH = RH * 3 + 30 + TO;
    const H = 26 + rows.length * BH + 30, X = v => LM + (W - LM - RM) * Math.max(0, v);
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "xo-svg xo-wide", role: "img", "aria-label": "Adjusted Rand index between clusterings, per case" });
    [0, 0.25, 0.5, 0.75, 1].forEach(v => svg.append(s("line", { x1: X(v), x2: X(v), y1: 20, y2: H - 26, class: v ? "xo-grid" : "xo-zero" }), s("text", { x: X(v), y: H - 10, class: "xo-tick", "text-anchor": "middle" }, String(v))));
    svg.append(s("text", { x: X(0), y: 12, class: "xo-tick" }, "0 = chance"), s("text", { x: X(1), y: 12, class: "xo-tick", "text-anchor": "end" }, "1 = same clusters"));
    rows.forEach((r, b) => {
      const y0 = 26 + b * BH;
      svg.append(s("text", { x: 4, y: y0 + 12, class: "xo-ptitle" }, CASE_SHORT[r.case]));
      ROWS.forEach(([key, long, cls, short], j) => { const label = narrow ? short : long;
        const y = y0 + 30 + TO + j * RH, v = r[key];
        svg.append(narrow ? s("text", { x: LM, y: y - 9, class: "xo-rowl" + (j ? "" : " xo-rowl-main") }, label) : s("text", { x: LM - 12, y: y + 4, class: "xo-rowl" + (j ? "" : " xo-rowl-main"), "text-anchor": "end" }, label));
        svg.append(s("line", { x1: X(0), x2: X(v), y1: y, y2: y, class: "xo-stem" }));
        if (j === 0) {
          // restart agreement: each construction re-run with other seeds (mean; hover for the 90% range)
          [["full", "whole-path map, k-means re-run"], ["ends", "two-ends map, k-means re-run"]].forEach(([q, word], u) => {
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
    key.innerHTML = '<span><i class="xo-k-rs"></i>ceiling: whole-path map vs itself, k-means re-run with other seeds (mean)</span><span><i class="xo-k-rs xo-k-rs-b"></i>two-ends map vs itself, k-means re-run (mean)</span><span><i class="xo-k-band"></i>90% of re-runs</span>';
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

// ------------------------------------------------------------------------------------------------ regroup: what the two ends predict
// One panel per case, on the same depth axis as the depth figure below it (same width and margins).
function regroup(fig, spec) {
  const W = 300, PH = 170, LM = 40, RM = 10, TOP = 44;
  const host = h("div", "xo-depth"), read = h("p", "xo-read", "Hover a layer to read it.");
  spec.cases.forEach(c => {
    const L = c.sites.length, svg = s("svg", { viewBox: `0 0 ${W} ${TOP + PH + 48}`, class: "xo-svg", role: "img",
      "aria-label": `${c.title}: R² of each layer's pair ranks fitted from the stem's and the logits'` });
    const X = i => LM + (W - LM - RM) * i / (L - 1), Y = v => TOP + PH * (1 - v);
    svg.append(s("text", { x: LM, y: 16, class: "xo-ptitle" }, c.title));
    svg.append(s("text", { x: LM, y: 31, class: "xo-ptag xo-ptag-hot" }, `lowest: ${c.sites[c.lowest].replace("resblock", "block")}, R² ${f2(c.ends[c.lowest])}`));
    [0, 0.25, 0.5, 0.75, 1].forEach(v => svg.append(s("line", { x1: LM, x2: W - RM, y1: Y(v), y2: Y(v), class: "xo-grid" }), s("text", { x: LM - 6, y: Y(v) + 4, class: "xo-tick", "text-anchor": "end" }, String(v))));
    svg.append(s("text", { x: 11, y: TOP + PH / 2, class: "xo-axl", transform: `rotate(-90 11 ${TOP + PH / 2})`, "text-anchor": "middle" }, "R² from the two ends"));
    // the blend reference: lowest R² over every mix of the two ends' distances
    svg.append(s("line", { x1: X(1), x2: X(L - 1), y1: Y(c.blend), y2: Y(c.blend), class: "xo-blend" }));
    // the two layers beside it
    const side = c.either.map((v, i) => v == null ? null : `${X(i)},${Y(v)}`).filter(Boolean);
    svg.append(s("path", { d: "M" + side.join(" L"), class: "xo-curve xo-side" }));
    c.either.forEach((v, i) => { if (v != null) svg.append(s("circle", { cx: X(i), cy: Y(v), r: 2, class: "xo-side-dot" })); });
    svg.append(s("path", { d: `M${X(0)},${Y(c.ends[0])} L${X(1)},${Y(c.ends[1])}`, class: "xo-curve xo-dash" }));
    svg.append(s("path", { d: "M" + c.ends.slice(1).map((v, i) => `${X(i + 1)},${Y(v)}`).join(" L"), class: "xo-curve" }));
    c.ends.forEach((v, i) => svg.append(s("circle", { cx: X(i), cy: Y(v), r: i === c.lowest ? 4.5 : 2.4, class: i === c.lowest ? "xo-rise-f" : "xo-dot" })));
    svg.append(s("line", { x1: X(c.lowest), x2: X(c.lowest), y1: TOP, y2: TOP + PH, class: "xo-mark" }));
    const cur = s("line", { y1: TOP, y2: TOP + PH, class: "xo-cursor", visibility: "hidden" }); svg.append(cur);
    c.sites.forEach((n, i) => {
      const hit = s("rect", { x: X(i) - (X(1) - X(0)) / 2, y: TOP, width: X(1) - X(0), height: PH, class: "xo-hit" });
      const say = () => { cur.setAttribute("x1", X(i)); cur.setAttribute("x2", X(i)); cur.setAttribute("visibility", "visible");
        read.innerHTML = ""; read.append(h("b", null, `${c.title}, ${n}: `), `R² from the stem and logits ${f2(c.ends[i])}` +
          (c.either[i] != null ? `; from the two layers beside it ${f2(c.either[i])}` : "") + `; any mix of the two ends would score at least ${f2(c.blend)}.`); };
      hit.addEventListener("pointerenter", say); hit.addEventListener("click", say);
      hit.addEventListener("pointerleave", () => cur.setAttribute("visibility", "hidden"));
      svg.append(hit);
    });
    xLabels(svg, c.sites, X, TOP + PH + 15, c.lowest);
    host.append(svg);
  });
  const key = h("div", "xo-key");
  key.innerHTML = '<span><i class="xo-k-line"></i>this layer, fitted from the stem and the logits</span><span><i class="xo-k-line xo-k-blend"></i>a weighted mix of the two ends’ distances (lowest over all weights)</span><span><i class="xo-k-line xo-k-side"></i>this layer, fitted from the two layers beside it</span>';
  put(fig, host, key, read);
}

// ------------------------------------------------------------------------------------------------ squares: every layer against every other
const SHORT_SITE = n => n.startsWith("resblock") ? n.slice(9) : n === "pooled" ? "pool" : n === "pixels" ? "pix" : n;
function squares(fig, spec) {
  const st = { m: spec.measures[0].id };
  const mSeg = seg(spec.measures.map(m => [m.id, m.name]), st.m, v => { st.m = v; draw(); }, "similarity measure");
  const host = h("div", "xo-depth xo-sq"), read = h("p", "xo-read", "Hover a square to read it.");
  put(fig, ctlRow(["measure", mSeg.el]), host, read);
  function draw() {
    mSeg.set(st.m); host.innerHTML = ""; read.textContent = "Hover a square to read it.";
    const name = spec.measures.find(m => m.id === st.m).name;
    spec.cases.forEach(c => {
      const n = c.sites.length, lab = n - 1, lg = n - 2, LM = 36, TOP = 26, GAP = 5, W = 300, cell = (W - LM - 4 - GAP) / n;
      const P = i => i < lab ? i * cell : i * cell + GAP, H = TOP + n * cell + GAP + 34;
      const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "xo-svg", role: "img", "aria-label": `${c.title}: ${name} between every pair of layers` });
      svg.append(s("text", { x: LM, y: 16, class: "xo-ptitle" }, c.title));
      const M = c.m[st.m], g = s("g", { transform: `translate(${LM} ${TOP})` }); svg.append(g);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        const v = M[i][j], r = s("rect", { x: P(j), y: P(i), width: cell + 0.3, height: cell + 0.3, class: "xo-cell", "fill-opacity": Math.max(0.03, v).toFixed(3) });
        const say = () => { read.innerHTML = ""; read.append(h("b", null, `${c.title}, ${c.sites[i]} vs ${c.sites[j]}: `), `${name} ${f2(v)}` +
          (st.m === "rsa" && (i === lg || j === lg) && i !== j && i !== lab && j !== lab ? ` (the distance to the logits plotted above is 1 − this, ${f2(1 - v)})` : "")); hl(i, j); };
        r.addEventListener("pointerenter", say); r.addEventListener("click", say);
        g.append(r);
      }
      // the logits row (the depth curve's source) outlined; labels kept apart: they are a reference, not a layer
      g.append(s("rect", { x: 0, y: P(lg), width: P(lg) + cell, height: cell, class: "xo-row-out" }));
      const box = s("rect", { class: "xo-cell-hot", width: cell, height: cell, visibility: "hidden" }); g.append(box);
      const hl = (i, j) => { box.setAttribute("x", P(j)); box.setAttribute("y", P(i)); box.setAttribute("visibility", "visible"); };
      svg.addEventListener("pointerleave", () => box.setAttribute("visibility", "hidden"));
      const every = n > 15 ? 3 : 1;
      c.sites.forEach((nm, i) => {
        if (!(i <= 1 || i >= n - 3 || (i - 1) % every === 0)) return;
        g.append(s("text", { x: -4, y: P(i) + cell / 2 + 3.5, class: "xo-tick xo-sq-t", "text-anchor": "end" }, SHORT_SITE(nm)));
        const tx = P(i) + cell / 2 + 3, ty = n * cell + GAP + 4;
        g.append(s("text", { x: tx, y: ty, class: "xo-tick xo-sq-t", "text-anchor": "end", transform: `rotate(-90 ${tx} ${ty})` }, SHORT_SITE(nm)));
      });
      host.append(svg);
    });
  }
  draw();
  const key = h("div", "xo-key");
  key.innerHTML = '<span><i class="xo-k-ramp"></i>stronger colour = more alike (0 to 1)</span><span><i class="xo-k-out"></i>the logits row</span><span>labels (last row, set apart): the true classes, a reference rather than a layer</span>';
  put(fig, key);
}

// ------------------------------------------------------------------------------------------------ spectral: the trajectory inside the joint map, by coupling
function spectral(fig, spec) {
  const st = { r: spec.balance };
  const rSeg = seg(spec.ratios.map((r, i) => [String(i), i === spec.balance ? "1 (balance)" : r]), String(st.r), v => { st.r = +v; draw(); }, "coupling, times balance");
  const host = h("div", "xo-depth"), warn = h("p", "xo-caveat"), read = h("p", "xo-read", "Hover a step to read it.");
  put(fig, ctlRow(["coupling (× balance)", rSeg.el]), warn, host, read);
  const W = 300, PH = 170, LM = 40, RM = 10, TOP = 44;
  function draw() {
    rSeg.set(String(st.r)); host.innerHTML = ""; read.textContent = "Hover a step to read it.";
    warn.hidden = st.r > 2;
    warn.textContent = st.r === 0 ? "At 1/100 of balance the layers are only weakly tied: each of the map's 32 coordinates sits mostly on a few layers, and which coordinates are kept changes which steps rise. Read single steps here with care."
      : st.r === 1 ? "At 1/30 of balance the layers are weakly tied, and which coordinates are kept changes which steps rise. Read single steps with care."
      : "At 1/10 of balance, steps away appear even in ResNet-20, which never steps away in RSA distance on the activations. Read the broad shape, not single steps.";
    spec.cases.forEach(c => {
      const row = c.rows[st.r], L = c.sites.length;
      const svg = s("svg", { viewBox: `0 0 ${W} ${TOP + PH + 44}`, class: "xo-svg", role: "img", "aria-label": `${c.title}: distance to the logits inside the joint map at coupling ${spec.ratios[st.r]} × balance` });
      const lo = -0.05, hi = 1.12, X = i => LM + (W - LM - RM) * i / (L - 1), Y = v => TOP + PH * (hi - v) / (hi - lo);
      svg.append(s("text", { x: LM, y: 16, class: "xo-ptitle" }, c.title));
      const tag = row.rises.length ? `${row.rises.length} step${row.rises.length > 1 ? "s" : ""} away, 95% interval above 0` : "no step away with interval above 0";
      svg.append(s("text", { x: LM, y: 31, class: "xo-ptag" + (row.rises.length ? " xo-ptag-hot" : "") }, tag));
      [0, 0.5, 1].forEach(v => svg.append(s("line", { x1: LM, x2: W - RM, y1: Y(v), y2: Y(v), class: "xo-grid" }), s("text", { x: LM - 6, y: Y(v) + 4, class: "xo-tick", "text-anchor": "end" }, String(v))));
      svg.append(s("text", { x: 11, y: TOP + PH / 2, class: "xo-axl", transform: `rotate(-90 11 ${TOP + PH / 2})`, "text-anchor": "middle" }, "map distance to logits (stem = 1)"));
      const band = row.ci.map(([a], i) => `${X(i)},${Y(a)}`).concat(row.ci.map(([, b], i) => `${X(i)},${Y(b)}`).reverse());
      svg.append(s("path", { d: "M" + band.join(" L") + " Z", class: "xo-ciband" }));
      svg.append(s("path", { d: "M" + c.raw.map((v, i) => `${X(i)},${Y(v)}`).join(" L"), class: "xo-curve xo-raw" }));
      svg.append(s("path", { d: "M" + row.curve.map((v, i) => `${X(i)},${Y(v)}`).join(" L"), class: "xo-curve" }));
      const hot = s("path", { class: "xo-curve-hot", d: "" }); svg.append(hot);
      row.steps.forEach((v, i) => {
        const x = (X(i) + X(i + 1)) / 2, rise = row.rises.includes(i);
        if (rise) svg.append(s("circle", { cx: x, cy: (Y(row.curve[i]) + Y(row.curve[i + 1])) / 2, r: 4, class: "xo-rise-f" }));
        const hit = s("rect", { x: X(i), y: TOP, width: X(1) - X(0), height: PH, class: "xo-hit" });
        const say = () => { hot.setAttribute("d", `M${X(i)},${Y(row.curve[i])} L${X(i + 1)},${Y(row.curve[i + 1])}`);
          read.innerHTML = ""; read.append(h("b", null, `${c.title}, ${c.sites[i]} → ${c.sites[i + 1]}, coupling ${spec.ratios[st.r]} × balance: `),
            `joint map ${v > 0 ? "+" : "−"}${Math.abs(v).toFixed(3)}${rise ? " (a step away, 95% interval above 0)" : ""}; RSA distance (rescaled) ${(c.raw[i + 1] - c.raw[i]) > 0 ? "+" : "−"}${Math.abs(c.raw[i + 1] - c.raw[i]).toFixed(3)}.`); };
        hit.addEventListener("pointerenter", say); hit.addEventListener("click", say);
        hit.addEventListener("pointerleave", () => hot.setAttribute("d", ""));
        svg.append(hit);
      });
      xLabels(svg, c.sites, X, TOP + PH + 15);
      host.append(svg);
    });
  }
  draw();
  const key = h("div", "xo-key");
  key.innerHTML = '<span><i class="xo-k-line"></i>inside the joint map: RMS distance of each image from its own logits position, stem = 1</span><span><i class="xo-k-band"></i>95% interval</span><span><i class="xo-k-line xo-k-raw"></i>RSA distance to logits, without the map (the step chart’s curve, rescaled so stem = 1)</span><span><i class="xo-k-f"></i>step away, interval above 0</span>';
  put(fig, key);
}

// ------------------------------------------------------------------------------------------------ explorer: every layer beside the two ends
const ENDS_LABEL = { "stem-logits": "stem + logits", "pix-logits": "pixels + logits", "stem-labels": "stem + labels", "pix-labels": "pixels + labels" };
const COLOUR_LABEL = { truth: "true classes", every: "groups from every layer", ends: "groups from the two ends" };
function explore(fig, spec) {
  const st = { case: spec.cases[0].id, ends: spec.ends[0], cpl: spec.balance, colour: "every", k: null, t: 0, hov: -1, play: 0 };
  const caseSeg = seg(spec.cases.map(c => [c.id, CASE_SHORT[c.id]]), st.case, v => { st.case = v; st.k = null; load(); }, "network");
  const endsSeg = seg(spec.ends.map(e => [e, ENDS_LABEL[e]]), st.ends, v => { st.ends = v; if (v !== "stem-logits") st.cpl = spec.balance; load(); }, "two ends");
  const colSeg = seg(Object.entries(COLOUR_LABEL), st.colour, v => { st.colour = v; paint(); }, "colour by");
  const kSeg = seg(spec.ks.map(k => [String(k), String(k)]), "10", v => { st.k = v; paint(); }, "number of groups k");
  const cplSeg = seg(spec.couplings.map((r, i) => [String(i), i === spec.balance ? "1 (balance)" : r]), String(st.cpl), v => { st.cpl = +v; load(); }, "coupling of the every-layer map, times balance");
  const kItem = ctlRow(["k", kSeg.el]);
  const panel = (title) => {
    const box = h("div", "xo-pane"), head = h("div", "xo-pane-h"), net = h("div", "x-net xo-net xo-pnet"), mapBox = h("div", "xo-map"), cv = h("canvas", "xo-cv"), tip = h("div", "xo-tip"), now = h("div", "xo-now");
    tip.hidden = true; cv.setAttribute("role", "img"); mapBox.append(cv, tip); head.append(h("b", null, title));
    box.append(head, net, now, mapBox); return { box, head, net, now, cv, tip };
  };
  const left = panel("Every layer"), right = panel("Two ends only");
  const cplBox = h("div", "xo-cplbox"), rNote = h("div", "xo-cplbox"); left.head.after(cplBox); right.head.after(rNote);
  rNote.append(h("p", "xo-cplnote", "Built from these two layers alone; it has no middle layers to show."));
  const stage = h("div", "xo-stage xo-pair"); stage.append(left.box, right.box);
  const clock = h("div", "xo-clock"), playB = h("button", "xo-play", "▶ Play"), slider = h("input"), layerName = h("span", "xo-layer");
  playB.type = "button"; slider.type = "range"; slider.min = 0; slider.step = 0.01; slider.value = 0; slider.setAttribute("aria-label", "depth");
  clock.append(playB, slider, layerName);
  const readout = h("div", "xo-readout"), note = h("p", "xo-caveat");
  put(fig, ctlRow(["network", caseSeg.el], ["two ends", endsSeg.el]), ctlRow(["colour", colSeg.el]), kItem, stage, clock, readout, note);
  let D = null, col = palette(fig), seq = 0;
  addEventListener("themechange", () => { col = palette(fig); draw(); });
  new ResizeObserver(() => draw()).observe(stage);

  async function load() {
    const my = ++seq, meta = spec.cases.find(c => c.id === st.case);
    caseSeg.set(st.case); endsSeg.set(st.ends);
    const doc = await json(meta.file); if (my !== seq) return;
    const pr = doc.pairs[st.ends], url = pr.left[String(st.cpl)];
    const [lxy, rxy] = await Promise.all([bin(url), bin(pr.right)]); if (my !== seq) return;
    const N = doc.n, L = pr.L;
    // zoom: the 99.8th percentile of |coordinate| in each frame; both panels share the larger of the two at every moment
    const spread = (xy, l) => { const a = []; for (let i = 0; i < N; i++) { const q = (l * N + i) * 2; a.push(Math.abs(xy[q] / 127.5 - 1), Math.abs(xy[q + 1] / 127.5 - 1)); } a.sort((x, y) => x - y); return (a[Math.floor(a.length * 0.998)] || 1) * 1.08; };
    const R = Array.from({ length: L }, (_, l) => spread(lxy, l)), RR = [spread(rxy, 0), spread(rxy, 1)];
    D = { doc, meta, pr, lxy, rxy, N, L, R, RR, truth: bytes(doc.truth) };
    if (!st.k) st.k = String(meta.default_k);
    st.t = Math.min(st.t, L - 1); slider.max = L - 1; slider.value = st.t;
    cplBox.innerHTML = "";
    if (st.ends === "stem-logits") { cplSeg.set(String(st.cpl)); cplBox.append(ctlRow(["coupling (× balance)", cplSeg.el])); }
    else cplBox.append(h("p", "xo-cplnote", "At balance coupling (only the stem-to-logits map was swept)."));
    nets(); paint();
  }
  function nets() {
    const { pr } = D, names = pr.sites, n = names.length, label = nm => nm.startsWith("resblock") ? nm.slice(9) : nm === "pooled" ? "pool" : nm === "pixels" ? "pix" : nm;
    [[left, () => true], [right, (_, i) => i === 0 || i === n - 1]].forEach(([p, lit]) => {
      p.net.innerHTML = ""; p.net.style.setProperty("--n", n);
      names.forEach((nm, i) => { const e = h("i", (lit(nm, i) ? "on" : "") + (nm.startsWith("resblock") ? " res" : ""), label(nm)); e.title = nm; p.net.append(e); });
    });
    left.head.querySelector("b").textContent = `Whole path: ${names[0]} to ${names[n - 1]}, all ${n} layers in one map`;
    right.head.querySelector("b").textContent = `Two ends: ${names[0]} and ${names[n - 1]} only, rotated onto the left map`;
  }
  function labels() {
    const g = D.doc.groups[st.k]?.[st.ends];
    if (st.colour === "truth" || !g) return D.truth;
    return bytes(st.colour === "every" ? g.every : g.ends);
  }
  function paint() {
    if (!D) return;
    colSeg.set(st.colour); kSeg.set(st.k, k => !!D.doc.groups[k]?.[st.ends]); 
    D.lab = labels(); D.nlab = Math.max(...D.lab) + 1;
    const g = D.doc.groups[st.k]?.[st.ends], [fa, fb] = D.pr.fit, nm = D.pr.sites;
    readout.innerHTML = "";
    const a = h("span", "xo-ro"); a.append(`Rotation fitted on the two layers both maps share, against the left map at balance: the right map's two axes correlate with the left's at ${f2(fa[0])} and ${f2(fa[1])} (${nm[0]}), ${f2(fb[0])} and ${f2(fb[1])} (${nm[nm.length - 1]}).`); readout.append(a);
    if (g) { const b = h("span", "xo-ro"); b.append(`k = ${st.k} groups, two-ends map vs whole-path map: ARI `, h("b", "xo-big", f2(g.ari)), ` (whole-path map against itself, k-means re-run with other seeds: ${f2(g.restart[0])}).`); readout.append(b); }
    note.hidden = !(st.cpl !== spec.balance && st.colour !== "truth");
    note.textContent = "Groups were fitted at balance coupling; at other couplings the colours stay the same, only the positions change.";
    draw();
  }
  function frame(p, which) {
    const r = p.cv.getBoundingClientRect(), dpr = devicePixelRatio || 1; if (!r.width) return null;
    const Wp = Math.round(r.width * dpr), Hp = Math.round(r.height * dpr); if (p.cv.width !== Wp || p.cv.height !== Hp) { p.cv.width = Wp; p.cv.height = Hp; }
    const c = p.cv.getContext("2d"); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, r.width, r.height);
    const { N, L, R, RR, lab } = D, t = st.t, a = Math.floor(t), b = Math.min(L - 1, a + 1), f = t - a, w = t / (L - 1);
    const Rz = Math.max((1 - f) * R[a] + f * R[b], (1 - w) * RR[0] + w * RR[1]);
    const S = Math.min(r.width, r.height) / 2 - 8, cx = r.width / 2, cy = r.height / 2, cl = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
    let get;
    if (which === "left") { const xy = D.lxy, v = (l, i, q) => xy[(l * N + i) * 2 + q] / 127.5 - 1; get = (i, q) => (1 - f) * v(a, i, q) + f * v(b, i, q); }
    else { const xy = D.rxy, u = t / (L - 1), v = (e, i, q) => xy[(e * N + i) * 2 + q] / 127.5 - 1; get = (i, q) => (1 - u) * v(0, i, q) + u * v(1, i, q); }
    const rad = Math.max(2, Math.min(3.2, r.width / 160)), pos = new Float32Array(N * 2), paths = Array.from({ length: D.nlab }, () => new Path2D());
    for (let i = 0; i < N; i++) {
      const px = cl(cx + S * get(i, 0) / Rz, 4, r.width - 4), py = cl(cy - S * get(i, 1) / Rz, 4, r.height - 4);
      pos[2 * i] = px; pos[2 * i + 1] = py; const pth = paths[lab[i]]; pth.moveTo(px + rad, py); pth.arc(px, py, rad, 0, 6.2832);
    }
    c.lineWidth = 1.3;
    paths.forEach((pth, j) => { c.globalAlpha = st.hov < 0 ? 0.85 : 0.35; c.strokeStyle = col.k(j); c.stroke(pth); });
    c.globalAlpha = 1;
    if (st.hov >= 0) { const x = pos[2 * st.hov], y = pos[2 * st.hov + 1]; c.lineWidth = 2.4; c.strokeStyle = col.fg; c.beginPath(); c.arc(x, y, rad + 5, 0, 6.2832); c.stroke(); c.fillStyle = col.k(lab[st.hov]); c.beginPath(); c.arc(x, y, rad + 1, 0, 6.2832); c.fill(); }
    p.pos = pos;
    return true;
  }
  function draw() {
    if (!D) return;
    frame(left, "left"); frame(right, "right");
    const { L, pr } = D, nm = pr.sites, li = Math.round(st.t), u = st.t / (L - 1);
    layerName.textContent = nm[li];
    left.now.textContent = `now: ${nm[li]}`;
    right.now.textContent = u < 0.005 ? `now: ${nm[0]}` : u > 0.995 ? `now: ${nm[L - 1]}` : `in between ${nm[0]} and ${nm[L - 1]}: a straight line from one to the other (drawn, not fitted)`;
    [...left.net.children].forEach((e, i) => e.classList.toggle("xo-netnow", i === li));
    [...right.net.children].forEach((e, i) => e.classList.toggle("xo-netnow", (i === 0 && u < 0.005) || (i === L - 1 && u > 0.995)));
    left.cv.setAttribute("aria-label", `Every-layer map at ${nm[li]}: ${D.N} images as rings`);
    right.cv.setAttribute("aria-label", `Two-ends map, ${Math.round(100 * u)}% of the way from ${nm[0]} to ${nm[L - 1]}`);
  }
  function sprite(id, px) {
    const sp = D.doc.sprite, e = h("span", "xe-tile xo-tile"), x = id % sp.cols, y = Math.floor(id / sp.cols);
    e.style.cssText = `--px:${px}px;background-image:url("${rel(sp.url)}");background-size:${sp.cols * px}px ${sp.rows * px}px;background-position:${-x * px}px ${-y * px}px`;
    return e;
  }
  [left, right].forEach(p => {
    p.cv.addEventListener("pointermove", e => {
      if (!D || !p.pos) return; const r = p.cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
      let best = -1, bd = 64; for (let i = 0; i < D.N; i++) { const dx = p.pos[2 * i] - x, dy = p.pos[2 * i + 1] - y, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = i; } }
      [left, right].forEach(q => { if (q !== p) q.tip.hidden = true; });
      if (best < 0) { p.tip.hidden = true; if (st.hov !== -1) { st.hov = -1; draw(); } return; }
      p.tip.innerHTML = ""; p.tip.append(sprite(best, 48), h("span", null, D.doc.classes[D.truth[best]]));
      p.tip.style.left = Math.min(r.width - 90, x + 12) + "px"; p.tip.style.top = Math.max(0, y - 70) + "px"; p.tip.hidden = false;
      if (st.hov !== best) { st.hov = best; draw(); }
    });
    p.cv.addEventListener("pointerleave", () => { p.tip.hidden = true; st.hov = -1; draw(); });
  });
  slider.addEventListener("input", () => { stop(); st.t = +slider.value; draw(); });
  function stop() { if (st.play) cancelAnimationFrame(st.play); st.play = 0; playB.textContent = "▶ Play"; }
  playB.addEventListener("click", () => {
    if (st.play) { stop(); return; }
    if (REDUCED()) { st.t = st.t >= D.L - 1 ? 0 : Math.min(D.L - 1, Math.round(st.t) + 1); slider.value = st.t; draw(); return; }
    if (st.t >= D.L - 1) st.t = 0;
    playB.textContent = "❚❚ Pause"; let last = performance.now();
    const step = now => { st.t = Math.min(D.L - 1, st.t + (now - last) / 1000 * (D.L - 1) / 8); last = now; slider.value = st.t; draw();
      if (st.t < D.L - 1) st.play = requestAnimationFrame(step); else stop(); };
    st.play = requestAnimationFrame(step);
  });
  load().catch(e => { console.error("x-mono:", e); fig.append(h("p", "x-err", "This figure could not be loaded.")); });
}

