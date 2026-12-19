// Talk tab: charts drawn from saved results. Each entry draws into a
// <figure class="tfig" data-tfig="KEY"><div class="tfig-body"></div>…</figure>; talk.js calls it as fn(body, figure).
//
// No plotted number is written in this file. Each chart fetches its values when it is drawn:
//   assets/x/x1-data.facts.json        ResNet-20 cosine similarity C_ℓ (pair.c10_*.b9, zoo.raw.*, zoo.within.*, null.perm.b9)
//   assets/x/x1-data.json              the single network pairs behind each mean (story_trend.series[].pairs)
//   assets/x/pre-pipelines.facts.json  ViT-B cosine similarity C_ℓ (c10up.*.l13, inval.*.l13, perm.range): chart-recipes, chart-objective
//   assets/talk/within-layers.json     the within-class control at every layer (provenance inside the file)
//   assets/talk/lm-overlap.facts.json  language-model overlaps copied from the sibling project (provenance inside)
// Shared look: a 0-to-1 axis, one colour for trained networks with the true matching (--c-set-0), one for the
// re-pairing control (--c-set-1), grey for the two references (untrained, shuffled). A filled mark keeps the true
// matching of images or tokens; an open mark has it broken (re-paired or shuffled). Styles: css/talk_charts.css.

const NS = "http://www.w3.org/2000/svg";
const s = (tag, attrs = {}, ...kids) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...kids); return e;
};
const T = (x, y, cls, str, anchor) => s("text", { x, y, class: cls, ...(anchor ? { "text-anchor": anchor } : {}) }, str);
const R = (x, y, cls, str, anchor, extra = {}) => {          // text in which "_ℓ" is set as a subscript
  const t = s("text", { x, y, class: cls, ...(anchor ? { "text-anchor": anchor } : {}), ...extra });
  String(str).split(/(_ℓ)/).forEach(p => t.append(p === "_ℓ" ? s("tspan", { "baseline-shift": "sub", "font-size": "75%" }, "ℓ") : p));
  return t;
};
const tip = (node, str) => { if (str) node.append(s("title", {}, str)); return node; };

const X1 = "assets/x/x1-data.facts.json", X1D = "assets/x/x1-data.json", PRE = "assets/x/pre-pipelines.facts.json";
const WL = "assets/talk/within-layers.json", LM = "assets/talk/lm-overlap.facts.json";
const cache = new Map();
const getJson = url => {
  if (!cache.has(url)) cache.set(url, fetch(url).then(r => { if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); return r.json(); }).catch(e => { cache.delete(url); throw e; }));
  return cache.get(url);
};
const fact = (facts, key, file) => { const e = facts?.[key]; if (!e || e.value == null) throw new Error(`${file}: no fact "${key}"`); return e; };
const num = (facts, key, file) => { const e = fact(facts, key, file); if (typeof e.value !== "number" || !Number.isFinite(e.value)) throw new Error(`${file}: fact "${key}" is not a number`); return e; };
const minus = t => String(t).replace(/-/g, "−");
const f2 = v => minus(v.toFixed(2)), f3 = v => minus(v.toFixed(3));
const fail = (body, err) => { console.error("talk chart:", err); const p = document.createElement("p"); p.className = "tk-fail"; p.textContent = `This chart could not be drawn (${err.message}).`; body.replaceChildren(p); };
const safe = fn => (body, figure) => fn(body, figure).catch(err => fail(body, err));

// ------------------------------------------------------------------ shared: rows of dots on a 0-to-1 axis
const DMIN = -0.06, TICKS = [0, 0.25, 0.5, 0.75, 1], W = 1100;

// c = { aria, title, tag, labelHead, labelRight, rowH, axisTitle, key: [[glyph, text]],
//       panels: [{ head, x0, x1 }], rows: [{ label, sub, kind: "main" | "ctl" | "ref", cells: [cell | null] }] }
// cell = { v, text, tip, pairs }  a dot at v (with a rug of single values)   | { v, hollow: true, … } an open dot
//      | { lo, hi, text, tip }    a bar from lo to hi
function dots(body, c) {
  const subs = c.rows.some(r => r.sub), rowH = c.rowH, n = c.rows.length;
  const heads = c.labelHead || c.key || c.panels.some(p => p.head);
  const yTitle = 24, yHead = 66, yRow0 = (heads ? yHead : yTitle + 8) + (subs ? 42 : 36), yRow = i => yRow0 + i * rowH;
  const axl = [].concat(c.axisTitle), yTop = yRow0 - rowH / 2 + 4, yb = yRow(n - 1) + rowH / 2 + 4, H = yb + 38 + 24 * axl.length;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": c.aria, class: "tk-svg", preserveAspectRatio: "xMinYMid meet" });
  body.replaceChildren(svg);
  svg.append(R(0, yTitle, "tk-title", c.title));
  if (c.tag) {
    const t = T(W - 14, yTitle, "tk-tag", c.tag, "end"); svg.append(t);
    let w = 0; try { w = t.getComputedTextLength(); } catch { /* not rendered */ }
    if (!(w > 0)) w = c.tag.length * 8.8;
    svg.insertBefore(s("rect", { x: W - 28 - w, y: yTitle - 21, width: w + 28, height: 30, rx: 15, class: "tk-tagbox" }), t);
  }
  if (c.labelHead) svg.append(T(c.labelRight, yHead, "tk-sub", c.labelHead, "end"));
  c.panels.forEach((p, pi) => {
    const x = v => p.x0 + (v - DMIN) / (1 - DMIN) * (p.x1 - p.x0);
    if (p.head) svg.append(T(x(0), yHead, "tk-head", p.head));
    for (const t of TICKS) svg.append(s("line", { x1: x(t), x2: x(t), y1: yTop, y2: yb, class: t ? "tk-grid" : "tk-zero" }), T(x(t), yb + 22, "tk-tick", String(t), "middle"));
    c.rows.forEach((r, i) => {
      const y = yRow(i), cell = r.cells[pi], g = s("g", { class: `tk-${r.kind}` });
      svg.append(s("line", { x1: p.x0, x2: p.x1, y1: y, y2: y, class: "tk-guide" }), g);
      if (!cell) return;
      let xr;
      if (cell.lo != null) { g.append(s("line", { x1: x(cell.lo), x2: x(cell.hi), y1: y, y2: y, class: "tk-range" })); xr = x(cell.hi) + 5; }
      else {
        for (const q of cell.pairs || []) g.append(s("line", { x1: x(q), x2: x(q), y1: y + 13, y2: y + 23, class: "tk-rug" }));
        g.append(s("circle", { cx: x(cell.v), cy: y, r: cell.hollow ? 8.5 : 10, class: cell.hollow ? "tk-hollow" : "tk-dot" })); xr = x(cell.v) + 10;
      }
      g.append(T(xr + 9, y + 7, "tk-val", cell.text));
      tip(g, cell.tip);
    });
  });
  c.rows.forEach((r, i) => {
    const y = yRow(i);
    svg.append(T(c.labelRight, r.sub ? y - 3 : y + 7, "tk-lab", r.label, "end"));
    if (r.sub) svg.append(T(c.labelRight, y + 18, "tk-sub", r.sub, "end"));
  });
  let kx = c.panels[0].x0 + (0 - DMIN) / (1 - DMIN) * (c.panels[0].x1 - c.panels[0].x0);
  for (const [glyph, str] of c.key || []) {
    const g = s("g", { class: "tk-main" });
    if (glyph === "dot") g.append(s("circle", { cx: kx + 10, cy: yHead - 6, r: 8, class: "tk-dot" }));
    else g.append(s("line", { x1: kx + 10, x2: kx + 10, y1: yHead - 12, y2: yHead, class: "tk-rug" }));
    const t = T(kx + 26, yHead, "tk-sub", str); svg.append(g, t);
    let w = 0; try { w = t.getComputedTextLength(); } catch { /* not rendered */ }
    kx += 26 + (w > 0 ? w : str.length * 8.4) + 28;
  }
  const xa = c.panels[0].x0, xz = c.panels[c.panels.length - 1].x1;
  axl.forEach((str, i) => svg.append(R((xa + xz) / 2, yb + 50 + 24 * i, "tk-axt", str, "middle")));
}

const AGREE = ["cosine similarity C_ℓ of the two networks' embedding coordinates Φ_ℓ (16 per image)",
  "after one orthogonal map Q ∈ O(16) · 1 = same embedding · images shuffled ≈ 0"];
const SHUF = "image correspondence shuffled, then Q fitted again";

// One vertical scale aligned to the player panels; the first panel is the reference and has no dot.
function sharedScoreChart(body, { values, shuffled, reference, aria }) {
  const svg = s("svg", { viewBox: "0 0 1200 130", class: "tk-shared-score", role: "img", "aria-label": aria, preserveAspectRatio: "none" });
  const right = 1200, axisX = 76, top = 34, bottom = 105, y = v => bottom - v * (bottom - top);
  svg.append(T(axisX, 15, "tk-score-title", `cosine similarity to the ${reference} embedding  (1 = same)`));
  svg.append(s("line", { x1: axisX, x2: axisX, y1: top, y2: bottom, class: "tk-zero" }));
  for (const v of [0, 0.5, 1]) svg.append(s("line", { x1: axisX - 5, x2: right, y1: y(v), y2: y(v), class: v ? "tk-grid" : "tk-zero" }), T(axisX - 12, y(v) + 6, "tk-score-tick", String(v), "end"));
  svg.append(s("line", { x1: axisX, x2: right, y1: y(shuffled.value), y2: y(shuffled.value), class: "tk-shuffled" }),
    T(axisX + 12, y(shuffled.value) - 8, "tk-shuffled-label", "images shuffled"));
  values.forEach((v, i) => {
    if (!v) return;
    const x = 1200 * (i + 0.5) / values.length;
    const cy = y(v.value), g = s("g", { class: "tk-score-point tk-main" });
    g.append(s("circle", { cx: x, cy, r: 7, class: "tk-dot" }),
      T(x + 12, cy + 6, "tk-score-value", minus(v.text), "start"));
    tip(g, v.tip); svg.append(g);
  });
  body.replaceChildren(svg);
  const panelGrid = body.closest("section")?.querySelector('.pfig[data-fig="player"] .pf-panels');
  if (panelGrid) {
    const fit = () => {
      const w = panelGrid.getBoundingClientRect().width;
      if (!w) return;
      svg.style.width = `${w}px`;
      const rect = svg.getBoundingClientRect();
      const centers = [...panelGrid.querySelectorAll(":scope > .pf-panel")].map(panel => panel.getBoundingClientRect().left + panel.getBoundingClientRect().width / 2);
      const valueIndexes = values.map((v, i) => v ? i : -1).filter(i => i >= 0);
      svg.querySelectorAll(".tk-score-point").forEach((g, i) => {
        const valueIndex = valueIndexes[i];
        const cx = centers[valueIndex];
        if (cx != null && rect.width) {
          const x = (cx - rect.left) / rect.width * 1200;
          g.querySelector("circle").setAttribute("cx", x);
          g.querySelector("text").setAttribute("x", x + 12);
        }
      });
    };
    new ResizeObserver(fit).observe(panelGrid); fit();
  }
}

async function data(body) {
  const F = await getJson(X1);
  const specs = [null, ["pair.c10_c10.b9", "another CIFAR-10-trained ResNet-20"], ["pair.c10_in32.b9", "ImageNet-32 ResNet-20"],
    ["pair.c10_c100.b9", "CIFAR-100 ResNet-20"], ["pair.c10_svhn.b9", "SVHN ResNet-20"], ["pair.c10_init.b9", "untrained ResNet-20"]];
  const values = specs.map(q => q ? (() => { const e = num(F, q[0], X1); return { value: e.value, text: e.text, tip: `${e.text}: cosine similarity of CIFAR-10-trained and ${q[1]} embeddings at residual block 9.` }; })() : null);
  const sh = num(F, "null.perm.b9", X1);
  sharedScoreChart(body, { values, shuffled: { value: sh.value }, reference: "CIFAR-10 network's", aria: "Cosine similarity to the CIFAR-10 network embedding across training data. One dot per network except the reference. Dashed line: images shuffled." });
}

async function objective(body) {
  const F = await getJson(PRE);
  const pr = fact(F, "perm.range", PRE), m = /^\s*([−-]?\d*\.?\d+)\s*[–—-]\s*([−-]?\d*\.?\d+)\s*$/.exec(String(pr.text));
  const lo = m ? parseFloat(m[1].replace("−", "-")) : NaN, hi = m ? parseFloat(m[2].replace("−", "-")) : NaN;
  if (!(lo <= hi)) throw new Error(`${PRE}: cannot read the range in "perm.range"`);
  const specs = [null, ["c10up.dino.l13", "self-distilled DINO ViT-B"], ["c10up.mae.l13", "masked-autoencoder ViT-B"], ["c10up.init.l13", "untrained ViT-B"]];
  const values = specs.map(q => q ? (() => { const e = num(F, q[0], PRE); return { value: e.value, text: e.text, tip: `${e.text}: cosine similarity of the label-trained ViT-B and ${q[1]} embeddings at the last layer.` }; })() : null);
  sharedScoreChart(body, { values, shuffled: { value: (lo + hi) / 2 }, reference: "label-trained network's", aria: `Cosine similarity to the label-trained network embedding across training objectives. One dot per network except the reference. Dashed line: images shuffled, range ${minus(m[1])} to ${minus(m[2])}.` });
}

// ------------------------------------------------------------------ chart-recipes: ViT-B training recipes, two probe sets
async function recipes(body) {
  const F = await getJson(PRE);
  const probes = [["c10up", "CIFAR-10 images, upsampled"], ["inval", "ImageNet validation photos"]];
  const row = (label, sub, net, kind) => ({ label, sub, kind, cells: probes.map(([p, what]) => {
    const e = num(F, `${p === "c10up" ? "c10up" : "inval"}.${net}.l13`, PRE);
    return { v: e.value, text: minus(e.text), tip: `${f3(e.value)}: cosine similarity C_ℓ, label-trained ViT-B (DeiT) against ${label}, last layer (class token), scored on ${what}. One published checkpoint each; no spread over training runs is available.` };
  }) });
  const pr = fact(F, "perm.range", PRE), m = /^\s*([−-]?\d*\.?\d+)\s*[–—-]\s*([−-]?\d*\.?\d+)\s*$/.exec(String(pr.text));
  const lo = m ? parseFloat(m[1].replace("−", "-")) : NaN, hi = m ? parseFloat(m[2].replace("−", "-")) : NaN;
  if (!(lo <= hi)) throw new Error(`${PRE}: cannot read the range in "perm.range"`);
  const shuf = { lo, hi, text: `${minus(m[1])} to ${minus(m[2])}`, tip: `${minus(m[1])} to ${minus(m[2])}: cosine similarity C_ℓ after one network's images are put in random order and Q is fitted again; range over DeiT against each other ViT-B, both probe sets.` };
  const rows = [
    row("second label recipe (AugReg)", "trained with labels", "augreg", "main"),
    row("self-distillation (DINO)", "trained without labels", "dino", "main"),
    row("masked autoencoding (MAE)", "trained without labels", "mae", "main"),
    row("untrained", "random weights", "init", "ref"),
    { label: "images shuffled", sub: "range over all pairs (bar)", kind: "ref", cells: [shuf, shuf] },
  ];
  dots(body, {
    aria: `Two dot plots. Cosine similarity of the embeddings of a label-trained ViT-B (DeiT) with ViT-B networks from other training recipes, at the last layer. ${probes.map(([, what], i) => `Scored on ${what}: ${rows.map(r => `${r.label} ${r.cells[i].text}`).join("; ")}.`).join(" ")}`,
    title: "ViT-B trained with labels (DeiT) vs. ViT-B from other recipes · last layer, class token", tag: "one published checkpoint each",
    labelRight: 318, rowH: 50,
    panels: [{ head: "probe: 2,000 CIFAR-10 images", x0: 340, x1: 660 }, { head: "probe: 2,000 ImageNet photos", x0: 742, x1: 1062 }],
    rows, axisTitle: AGREE,
  });
}

// ------------------------------------------------------------------ chart-lm: two language models, overlap of 16 eigenvectors
async function lm(body) {
  const J = await getJson(LM), F = J.facts, k = key => `d1-depth.${key}`;
  const own = num(F, k("q4.agree.d32.construction.in_set.v"), LM), ref = num(F, k("q4.agree.d32.construction.in_set.ref"), LM);
  const mov = fact(F, k("q4.agree.d32.construction.in_set.mov"), LM), free = num(F, k("q3.free.max"), LM), draws = fact(F, k("draws"), LM).text;
  const modes = fact(F, k("k"), LM).text, a = fact(F, "depth.model.pythia", LM).text, b = fact(F, "depth.model.olmo", LM).text;
  const rows = [
    { label: "same occurrences", sub: "each token matched to itself", kind: "main", cells: [{ v: own.value, text: f2(own.value),
      tip: `${f3(own.value)}: overlap of the two models' first ${modes} eigenvectors on the set's own tokens, true matching, all layers together.` }] },
    { label: "re-paired within word piece", sub: `${mov.text} of tokens can move; the rest stay matched`, kind: "ctl", cells: [{ v: ref.value, hollow: true, text: f2(ref.value),
      tip: `${f3(ref.value)}: the same after one model's tokens are reordered among occurrences of the same word piece (mean of ${draws} reorderings). Only ${mov.text} of the tokens can move, so the drop has no clean reading.` }] },
    { label: "all tokens shuffled", sub: "reference", kind: "ref", cells: [{ v: free.value, hollow: true, text: `at most ${minus(free.text)}`,
      tip: `At most ${minus(free.text)}: after all tokens are reordered freely (mean of ${draws} reorderings); this is the largest value over all of that project's token sets, so an upper bound here.` }] },
  ];
  dots(body, {
    aria: `Dot plot. Overlap of the first ${modes} eigenvectors of ${a} and ${b}: ${rows.map(r => `${r.label} ${r.cells[0].text}`).join("; ")}.`,
    title: `${a} and ${b}: first ${modes} eigenvectors, all layers together · ${fact(F, "depth.set.d32.texts", LM).text} texts, ${fact(F, "depth.set.d32.n", LM).text} tokens`,
    labelRight: 372, rowH: 58, panels: [{ x0: 394, x1: 1000 }], rows,
    axisTitle: [`overlap of the subspaces spanned by the two models' first ${modes} eigenvectors`, "1 = same subspace · 0 = no shared direction"],
  });
}

// ------------------------------------------------------------------ chart-within: same image against same class, by depth
async function within(body) {
  const F = await getJson(X1), L = await getJson(WL).catch(e => { console.warn("talk chart: no per-layer file, drawing the two saved layers:", e.message); return null; });
  const rs = num(F, "zoo.raw.stem", X1), rb = num(F, "zoo.raw.b9", X1), ws = num(F, "zoo.within.stem", X1), wb = num(F, "zoo.within.b9", X1), nul = num(F, "null.perm.b9", X1);
  let same = [rs.value, rb.value], swap = [ws.value, wb.value], shuf = [nul.value, nul.value];
  const ok = a => Array.isArray(a) && a.length === 10 && a.every(Number.isFinite), near = (p, q) => Math.abs(p - q) < 1e-6;
  if (L) {                                                           // every layer, if the file's ends are the saved facts
    if (ok(L.same_image) && ok(L.same_class) && ok(L.shuffled) && near(L.same_image[0], rs.value) && near(L.same_image[9], rb.value) && near(L.same_class[0], ws.value) && near(L.same_class[9], wb.value))
      ({ same_image: same, same_class: swap, shuffled: shuf } = L);
    else console.warn(`talk chart: ${WL} does not match the facts in ${X1}; drawing the two saved layers only`);
  }
  const n = same.length, H = 430, xL = 116, yT = 88, yB = 330;
  const px = i => xL + 40 + i * (n > 2 ? 58 : 420), py = v => yB - (v - DMIN) / (1 - DMIN) * (yB - yT), xE = px(n - 1), xR = xE + 16;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", class: "tk-svg", preserveAspectRatio: "xMinYMid meet",
    "aria-label": `Line chart. Cosine similarity of the embeddings of two CIFAR-10-trained ResNet-20 seeds at each layer. Same image in both networks: ${minus(rs.text)} at the first layer, ${minus(rb.text)} at the last block. Each image exchanged for another of its class: ${minus(ws.text)} at the first layer, ${minus(wb.text)} at the last block. Images shuffled: about ${f2(shuf[n - 1])}.` });
  body.replaceChildren(svg);
  svg.append(R(0, 24, "tk-title", "ResNet-20, two training seeds on CIFAR-10: cosine similarity C_ℓ at each layer ℓ"),
    T(0, 52, "tk-sub", "one pair of networks · probe: 2,000 CIFAR-10 test images · three ways of matching network B's images to network A's"));
  for (const t of TICKS) svg.append(s("line", { x1: xL, x2: xR, y1: py(t), y2: py(t), class: "tk-grid" }), T(xL - 12, py(t) + 6, "tk-tick", String(t), "end"));
  const ym = (yT + yB) / 2;
  svg.append(R(20, ym, "tk-axt", "cosine similarity C_ℓ", "middle", { transform: `rotate(-90 20 ${ym})` }),
    R(44, ym, "tk-axt", "of the embeddings Φ_ℓ · 1 = same", "middle", { transform: `rotate(-90 44 ${ym})` }));
  const names = n > 2 ? ["stem", ...Array.from({ length: n - 1 }, (_, i) => String(i + 1))] : ["stem", "last block"];
  names.forEach((str, i) => svg.append(s("line", { x1: px(i), x2: px(i), y1: yB, y2: yB + 6, class: "tk-zero" }), T(px(i), yB + 28, "tk-tick", str, "middle")));
  if (n > 2) svg.append(s("path", { d: `M${px(1) - 10},${yB + 40} v5 H${xE + 10} v-5`, class: "tk-brace" }), T((px(1) + xE) / 2, yB + 68, "tk-axt", "residual block 1 to 9 (layer ℓ)", "middle"));
  const path = a => a.map((v, i) => `${i ? "L" : "M"}${px(i).toFixed(1)},${py(v).toFixed(1)}`).join(" ");
  const where = i => n > 2 ? (i ? `residual block ${i}` : "stem") : names[i];
  // shuffled reference, then the two series
  const g0 = s("g", { class: "tk-ref" }, s("path", { d: path(shuf), class: "tk-line tk-dash" }));
  tip(g0, `Images shuffled: cosine similarity C_ℓ after network B's images are put in random order and Q is fitted again${n > 2 ? `, this pair of networks (${f3(Math.min(...shuf))} to ${f3(Math.max(...shuf))})` : " (mean over all pairs of networks, last block)"}.`);
  svg.append(g0, T(xR + 8, py(shuf[n - 1]) + 7, "tk-val tk-ref", f2(shuf[n - 1])), T(xR + 76, py(shuf[n - 1]) + 7, "tk-lab tk-ref", "images shuffled"), T(xR + 76, py(shuf[n - 1]) + 29, "tk-sub", "random correspondence"));
  const series = (a, kind, hollow, what) => {
    const g = s("g", { class: `tk-${kind}` }, s("path", { d: path(a), class: "tk-line" }));
    a.forEach((v, i) => { const end = i === 0 || i === n - 1; g.append(tip(s("circle", { cx: px(i), cy: py(v), r: end ? 8.5 : 6, class: hollow ? "tk-hollow" : "tk-dot" }), `${f3(v)}: cosine similarity C_ℓ, ${what}, ${where(i)}. One pair of networks.`)); });
    svg.append(g);
  };
  series(swap, "ctl", true, "each image of network B replaced by another image of the same class, Q fitted again");
  series(same, "main", false, "each image matched to itself");
  // values at both ends (the saved facts) and the direct labels
  svg.append(T(px(0), py(same[0]) + 32, "tk-val tk-main", minus(rs.text), "middle"), T(px(0), py(swap[0]) - 18, "tk-val tk-ctl", minus(ws.text), "middle"));
  svg.append(T(xR + 8, py(same[n - 1]) + 4, "tk-val tk-main", minus(rb.text)), T(xR + 76, py(same[n - 1]) - 2, "tk-lab", "same image in both networks"), T(xR + 76, py(same[n - 1]) + 19, "tk-sub", "filled dots: image i paired with image i"));
  svg.append(T(xR + 8, py(swap[n - 1]) + 12, "tk-val tk-ctl", minus(wb.text)), T(xR + 76, py(swap[n - 1]) + 16, "tk-lab", "another image of its class"), T(xR + 76, py(swap[n - 1]) + 37, "tk-sub", "open dots: within-class control"));
}

export const CHARTS = { "chart-within": safe(within), "chart-data": safe(data), "chart-recipes": safe(recipes), "chart-lm": safe(lm), "chart-objective": safe(objective) };
