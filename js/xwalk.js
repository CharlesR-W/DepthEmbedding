// Walk explorer for the Experiments story pages (figure.x-walk[data-walk="assets/x/<id>.json#<key>"]).
// One straight walk between two images' activations: class probabilities above, change per step below, on one x axis.
// Spec: { classes: [name ×10], sprite (a row of 32 px tiles: pair i uses tiles 2i and 2i+1), note,
//         pairs: [{ a, b, label }], starts: [{ label, at, image? }],
//         views[pair][start]: { layers: [name], bandKey?, lo[256]?, hi[256]?, layerPace[layers][256], score[256], dots[65],
//                               prob: [[class, [257 values 0–1]]], band: [k0, k1] | null, route, pinA, pinB: { text, k, v } } }
const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs = {}, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) if (attrs[k] != null) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; };
const h = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const rel = (file, base) => new URL(file, base).href;
const N = 256, YMAX = 3, PTOP = 1.18;

function tile(img, i, px) {            // one 32 px sprite tile on a small canvas, drawn without smoothing
  const c = h("canvas", "xw-tile"); c.width = c.height = 32; c.style.width = c.style.height = px + "px";
  const g = c.getContext("2d"); g.imageSmoothingEnabled = false; g.drawImage(img, 32 * i, 0, 32, 32, 0, 0, 32, 32);
  return c;
}

function draw(S) {
  const { spec, st } = S, v = spec.views[st.pair][st.start], pair = spec.pairs[st.pair], start = spec.starts[st.start];
  const W = S.plot.clientWidth; if (!W) return;
  const phone = W < 520, m = { l: phone ? 34 : 44, r: phone ? 10 : 16 }, pw = W - m.l - m.r;
  const X = s => m.l + pw * s, at = st.at, colour = c => `var(--c-class-${c})`;
  const shade = (svg, top, hgt) => { if (v.band) svg.append(el("rect", { x: X(v.band[0] / N), width: Math.max(2, X(v.band[1] / N) - X(v.band[0] / N)), y: top, height: hgt, class: "xw-shade" })); };
  const rule = (svg, top, hgt) => { if (at != null) svg.append(el("line", { x1: X(at / N), x2: X(at / N), y1: top, y2: top + hgt, class: "xch-rule" })); };

  // panel A: class probability
  const ha = phone ? 110 : 150, ta = 4, A = el("svg", { viewBox: `0 0 ${W} ${ha + ta + 6}`, width: W, height: ha + ta + 6, role: "img", "aria-label": `Class probability along the walk. ${v.pinA}.` });
  const Ya = p => ta + ha * (1 - p / PTOP);
  shade(A, ta, ha);
  for (const t of [0, 0.5, 1]) {
    A.append(el("line", { x1: m.l, x2: m.l + pw, y1: Ya(t), y2: Ya(t), class: "xch-grid" }));
    A.append(el("text", { x: m.l - 7, y: Ya(t) + 4, class: "xch-tick", "text-anchor": "end" }, String(t * 100)));
  }
  for (const [c, p] of v.prob) A.append(el("path", { d: p.map((y, k) => `${k ? "L" : "M"}${X(k / N).toFixed(1)},${Ya(y).toFixed(1)}`).join(""), class: "xch-line", stroke: colour(c), "stroke-width": 2.5 }));
  for (const [c, p] of v.prob) {                       // each class named at its own highest point
    const k = p.indexOf(Math.max(...p)), s = k / N, t = el("text", { x: X(s) + (s < 0.15 ? 2 : s > 0.85 ? -2 : 0), y: Math.max(ta + 11, Ya(p[k]) - 6), class: "xch-label xw-cls", "text-anchor": s < 0.15 ? "start" : s > 0.85 ? "end" : "middle" });
    t.append(el("tspan", { fill: colour(c) }, "● "), el("tspan", {}, spec.classes[c]));
    A.append(t);
  }
  rule(A, ta, ha);
  if (at != null) for (const [c, p] of v.prob) A.append(el("circle", { cx: X(at / N), cy: Ya(p[at]), r: 3.4, fill: colour(c), class: "xch-dot" }));

  // panel B: change per step
  const hb = phone ? 190 : 230, tb = 6, bb = 34, B = el("svg", { viewBox: `0 0 ${W} ${hb + tb + bb}`, width: W, height: hb + tb + bb, role: "img", "aria-label": `Change per step along the walk. ${v.pinB.text}.` });
  const Yb = y => tb + hb * (1 - Math.min(YMAX, y) / YMAX), mid = k => X((k + 0.5) / N);
  shade(B, tb, hb);
  for (const t of [0, 1, 2, 3]) {
    B.append(el("line", { x1: m.l, x2: m.l + pw, y1: Yb(t), y2: Yb(t), class: t === 1 ? "xw-even" : "xch-grid" }));
    B.append(el("text", { x: m.l - 7, y: Yb(t) + 4, class: "xch-tick", "text-anchor": "end" }, (t ? "×" : "") + t));
  }
  if (v.lo) B.append(el("path", { d: v.hi.map((y, k) => `${k ? "L" : "M"}${mid(k).toFixed(1)},${Yb(y).toFixed(1)}`).join("") + v.lo.map((y, k) => [k, y]).reverse().map(([k, y]) => `L${mid(k).toFixed(1)},${Yb(y).toFixed(1)}`).join("") + "Z", class: "xw-band" }));
  B.append(el("path", { d: v.score.map((y, k) => `${k ? "L" : "M"}${mid(k).toFixed(1)},${Yb(y).toFixed(1)}`).join(""), class: "xw-line" }));
  v.dots.forEach((y, j) => B.append(el("circle", { cx: X(j / 64), cy: Yb(y), r: phone ? 2.8 : 3.5, class: "xw-dot" })));
  if (v.pinB.k != null) { const px = mid(v.pinB.k), py = Yb(v.pinB.v); B.append(el("path", { d: `M${px.toFixed(1)},${(py - 6).toFixed(1)}l-4.5,-7h9z`, class: "xw-peak" })); }   // the largest step, marked where it happens
  rule(B, tb, hb);
  [0, 0.25, 0.5, 0.75, 1].forEach((s, i) => B.append(el("text", { x: X(s), y: tb + hb + 15, class: "xch-tick", "text-anchor": i === 0 ? "start" : i === 4 ? "end" : "middle" }, String(s))));
  B.append(el("text", { x: m.l + pw / 2, y: tb + hb + 30, class: "xch-axis", "text-anchor": "middle" }, phone ? "position along the walk" : `position along the walk (0 = ${spec.classes[pair.a]} image, 1 = ${spec.classes[pair.b]} image)`));

  for (const svg of [A, B]) {
    const pick = e => { const b = svg.getBoundingClientRect(), k = Math.max(0, Math.min(N, Math.round((e.clientX - b.left - m.l) / pw * N))); if (k !== st.at) { st.at = k; draw(S); } };
    svg.addEventListener("pointermove", pick); svg.addEventListener("pointerdown", pick);
  }
  S.pa.replaceChildren(A); S.pb.replaceChildren(B);
  S.pinA.textContent = v.pinA; S.pinB.textContent = v.pinB.text; S.pinA.classList.toggle("xw-nomark", !v.band); S.pinB.classList.toggle("xw-nomark", v.pinB.k == null);

  // header strip: the two ends, where the pointer is, and the route of the winning class
  const s = (at ?? N / 2) / N;
  S.mixWrap.hidden = !start.image; S.mixLab.textContent = `${Math.round(100 * s)}% B`;
  if (start.image) { const g = S.mix.getContext("2d"); g.imageSmoothingEnabled = false; g.globalAlpha = 1; g.drawImage(S.img, 64 * st.pair, 0, 32, 32, 0, 0, 32, 32); g.globalAlpha = s; g.drawImage(S.img, 64 * st.pair + 32, 0, 32, 32, 0, 0, 32, 32); }
  const pct = Math.round(100 * s);
  S.where.textContent = at == null ? `${phone ? "Tap or drag on" : "Point at"} the charts to move along the walk` : `s = ${s.toFixed(2)}: ${100 - pct}% of A (${spec.classes[pair.a]}) + ${pct}% of B (${spec.classes[pair.b]}), ${start.at}`;
  S.route.textContent = v.route;
  S.ends[0].replaceChildren(tile(S.img, 2 * st.pair, 40)); S.ends[1].replaceChildren(tile(S.img, 2 * st.pair + 1, 40));

  // key, or the values at the pointer
  S.key.replaceChildren();
  const row = (cls, text) => { const r = h("span"); r.append(h("i", cls), text); S.key.append(r); };
  if (v.lo) row("xw-k-band", (S.text.keyBand || v.bandKey).replace("{first}", v.layers[0].replace(/^layer /, "")));
  row("xw-k-line", S.text.keyLine || "line: how far the scores moved in each step");
  row("xw-k-dot", S.text.keyDots || "dots: the scores’ instantaneous speed");
  S.key.hidden = at != null && phone; S.read.hidden = at == null;
  if (at != null) {
    const k = Math.min(N - 1, at), x = y => "×" + y.toFixed(2), line = (name, text) => { const p = h("div"); p.append(h("b", null, name), " " + text); return p; };
    S.read.replaceChildren(
      line("Class probability", [...v.prob].sort((a, b) => a[1].indexOf(Math.max(...a[1])) - b[1].indexOf(Math.max(...b[1]))).map(([c, p]) => `${spec.classes[c]} ${Math.round(100 * p[at])}%`).join(" · ")),
      line("Scores", `step ${x(v.score[k])} · rate at the nearest dot ${x(v.dots[Math.round(at / 4)])}`),
      ...(v.layers.length ? [line("Layers", v.layers.map((n, i) => `${n.replace(/^layer /, "")} ${x(v.layerPace[i][k])}`).join(" · "))] : []));
  }
}

export async function mount(fig) {
  if (fig.__walk) return; fig.__walk = true;
  try {
    const [url, key] = fig.dataset.walk.split("#"), r = await fetch(rel(url, document.baseURI));
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    const spec = key.split(".").reduce((o, k) => (o == null ? o : o[k]), await r.json());
    const img = new Image(); img.src = rel(spec.sprite, document.baseURI); await img.decode();
    const S = { spec, img, text: fig.dataset, st: { pair: 0, start: 0, at: null } }, cap = fig.querySelector(":scope > figcaption");
    const add = e => (fig.insertBefore(e, cap), e);

    // controls: which pair, and where the walk is drawn
    const group = (label, items, pick, cls) => {
      const g = h("div", "xw-ctl " + cls); g.setAttribute("role", "group"); g.setAttribute("aria-label", label);
      g.append(h("span", "xw-ctl-l", label));
      const bs = items.map((make, i) => { const b = h("button", "xw-btn"); b.type = "button"; make(b); b.addEventListener("click", () => { pick(i); bs.forEach((o, j) => o.setAttribute("aria-pressed", j === i)); draw(S); }); b.setAttribute("aria-pressed", i === 0); g.append(b); return b; });
      return add(g);
    };
    group("Walk between", spec.pairs.map((p, i) => b => b.append(tile(img, 2 * i, 28), tile(img, 2 * i + 1, 28), h("span", null, p.label))), i => { S.st.pair = i; }, "xw-pairs");
    add(h("p", "xw-note", fig.dataset.note || spec.note));
    group("Walk drawn at", spec.starts.map(s => b => b.append(s.label)), i => { S.st.start = i; }, "xw-starts");

    const head = add(h("div", "xw-head"));
    S.ends = [h("span", "xw-end"), h("span", "xw-end")]; S.mix = h("canvas", "xw-tile xw-mix"); S.mix.width = S.mix.height = 32;
    const mid = h("div", "xw-mid"), routeLine = h("div", "xw-route"); S.where = h("div", "xw-where"); S.route = h("b");
    routeLine.append("Winning class along this walk: ", S.route); mid.append(S.where, routeLine);
    S.mixWrap = h("span", "xw-mixwrap"); S.mixLab = h("small"); S.mixWrap.append(S.mix, S.mixLab);
    head.append(S.ends[0], mid, S.mixWrap, S.ends[1]);
    S.where.setAttribute("aria-live", "polite");

    S.plot = add(h("div", "xw-plot")); S.plot.tabIndex = 0; S.plot.setAttribute("role", "group");
    S.plot.setAttribute("aria-label", "Walk explorer. Use the left and right arrow keys to move along the walk one step at a time; hold Shift to move eight steps.");
    const title = (text, pinCls) => { const t = h("div", "xw-title"), pin = h("span", "xw-pin " + pinCls); t.append(h("span", null, text), pin); S.plot.append(t); return pin; };
    S.pinA = title("Class probability (%)", "xw-pin-a"); S.pa = h("div", "xw-panel"); S.plot.append(S.pa);
    S.pinB = title("Change per step (1 = this walk’s average)", "xw-pin-b"); S.pb = h("div", "xw-panel"); S.plot.append(S.pb);
    const foot = add(h("div", "xw-foot")); S.key = h("div", "xw-key"); S.read = h("div", "xw-read"); S.read.setAttribute("aria-live", "polite"); foot.append(S.key, S.read);

    // the plots are redrawn while the pointer is over them, so leaving is watched on the host, which stays
    S.plot.addEventListener("pointerleave", e => { if (e.pointerType === "mouse" && S.st.at != null) { S.st.at = null; draw(S); } });
    S.plot.addEventListener("keydown", e => {
      const k = e.key;
      if (k === "Escape") S.st.at = null;
      else if (k === "ArrowRight" || k === "ArrowLeft") S.st.at = Math.max(0, Math.min(N, (S.st.at ?? N / 2) + (k === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 8 : 1)));
      else return;
      e.preventDefault(); draw(S);
    });
    draw(S);
    new ResizeObserver(() => draw(S)).observe(fig);
  } catch (e) { console.error("x-walk:", e); }
}
