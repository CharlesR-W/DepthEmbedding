// Line chart for the Experiments story pages (figure.x-chart[data-chart="assets/x/<id>.json#<key>"]).
// Spec: { x: [..], xlabel, ylabel, yrange: [lo, hi], yticks: [..], floor?: { y, label },
//         series: [{ label, short, set, y: [..], pairs?: [[..], ..], dash?, width?, thin? }], extra?: [...], extraLabel? }
// Thick line = the series' y; thin lines = its single pairs. Lines are labelled at their right-hand end; pointing at
// (or tapping) a layer adds each line's value there to its label.
const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs = {}, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) if (attrs[k] != null) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; };
const rel = (file, base) => new URL(file, base).href;

function draw(host, spec, state) {
  const W = host.clientWidth; if (!W) return;
  const phone = W < 520, H = phone ? 250 : Math.min(360, Math.max(280, W * 0.36));
  const series = [...spec.series, ...(state.extra ? spec.extra || [] : [])];
  const m = { l: 62, r: phone ? 118 : 216, t: 12, b: 40 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
  const [y0, y1] = spec.yrange, n = spec.x.length;
  const X = i => m.l + pw * (n === 1 ? 0.5 : i / (n - 1)), Y = v => m.t + ph * (1 - (v - y0) / (y1 - y0));
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": `${spec.ylabel} by ${spec.xlabel.toLowerCase()}` });
  // grid and axes
  for (const t of spec.yticks) {
    svg.append(el("line", { x1: m.l, x2: m.l + pw, y1: Y(t), y2: Y(t), class: "xch-grid" }));
    svg.append(el("text", { x: m.l - 8, y: Y(t) + 4, class: "xch-tick", "text-anchor": "end" }, String(t)));
  }
  spec.x.forEach((v, i) => svg.append(el("text", { x: X(i), y: m.t + ph + 16, class: "xch-tick", "text-anchor": "middle" }, String(v))));
  svg.append(el("text", { x: X(0), y: m.t + ph + 32, class: "xch-end", "text-anchor": "middle" }, "first"));
  svg.append(el("text", { x: X(n - 1), y: m.t + ph + 32, class: "xch-end", "text-anchor": "middle" }, "last"));
  svg.append(el("text", { x: m.l + pw / 2, y: m.t + ph + 32, class: "xch-axis", "text-anchor": "middle" }, spec.xlabel));
  if (spec.floor) svg.append(el("text", { x: m.l + pw - 4, y: Y(Math.max(y0, spec.floor.y)) - 5, class: "xch-end", "text-anchor": "end" }, spec.floor.label));
  const path = ys => ys.map((v, i) => `${i ? "L" : "M"}${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join("");
  const colour = s => `var(--x-set-${s.set}, var(--fg))`;
  // thin single-pair lines first, then the thick means
  if (state.pairs) for (const s of series) if (s.pairs && s.thin !== false) for (const p of s.pairs) svg.append(el("path", { d: path(p), class: "xch-thin", stroke: colour(s) }));
  for (const s of series) svg.append(el("path", { d: path(s.y), class: "xch-line", stroke: colour(s), "stroke-width": s.width || 2, "stroke-dasharray": s.dash === "dot" ? "1.5 4" : s.dash ? "6 4" : null, "stroke-linecap": s.dash === "dot" ? "round" : null }));
  // direct labels at the right end, pushed apart
  const at = state.at, gap = phone ? 13 : 15;
  const labs = series.map(s => ({ s, y: Y(s.y[n - 1]), want: Y(s.y[n - 1]) })).sort((a, b) => a.y - b.y);
  for (let pass = 0; pass < 40; pass++) {
    let moved = false;
    for (let i = 1; i < labs.length; i++) { const d = labs[i].y - labs[i - 1].y; if (d < gap) { const push = (gap - d) / 2; labs[i - 1].y -= push; labs[i].y += push; moved = true; } }
    const top = m.t + 6, bot = m.t + ph + 6;
    if (labs[0].y < top) { labs[0].y = top; moved = true; } if (labs[labs.length - 1].y > bot) { labs[labs.length - 1].y = bot; moved = true; }
    if (!moved) break;
  }
  for (const { s, y, want } of labs) {
    const x = m.l + pw + 6;
    svg.append(el("line", { x1: x - 3, x2: x + 9, y1: want, y2: y, stroke: colour(s), class: "xch-leader" }));
    const t = el("text", { x: x + 13, y: y + 4, class: "xch-label" });
    t.append(el("tspan", {}, phone ? s.short || s.label : s.label));
    if (at != null && !phone) t.append(el("tspan", { class: "xch-val", dx: 6 }, s.y[at].toFixed(2)));
    svg.append(t);
  }
  // the layer pointed at
  if (at != null) {
    svg.append(el("line", { x1: X(at), x2: X(at), y1: m.t, y2: m.t + ph, class: "xch-rule" }));
    for (const s of series) svg.append(el("circle", { cx: X(at), cy: Y(s.y[at]), r: 3.4, fill: colour(s), class: "xch-dot" }));
  }
  svg.append(el("text", { x: 13, y: m.t + ph / 2, class: "xch-axis", "text-anchor": "middle", transform: `rotate(-90 13 ${m.t + ph / 2})` }, spec.ylabel));
  const hit = el("rect", { x: m.l - 10, y: m.t, width: pw + 20, height: ph + 20, fill: "transparent" });
  const pick = e => { const b = svg.getBoundingClientRect(), i = Math.max(0, Math.min(n - 1, Math.round((e.clientX - b.left - m.l) / pw * (n - 1)))); if (i !== state.at) { state.at = i; draw(host, spec, state); } };
  hit.addEventListener("pointermove", pick); hit.addEventListener("pointerdown", pick);
  hit.addEventListener("pointerleave", e => { if (e.pointerType === "mouse") { state.at = null; draw(host, spec, state); } });
  svg.append(hit);
  host.replaceChildren(svg);
  state.note.textContent = at != null ? `Values at ${spec.xlabel.toLowerCase()} ${spec.x[at]}` : phone ? "Tap a layer to read the values there" : "Point at a layer to read the values there";
  // on a phone the values go in a list under the plot: the end labels have no room for them
  state.vals.textContent = "";
  if (phone && at != null) for (const s of series) { const c = document.createElement("span"), i = document.createElement("i"); i.style.background = colour(s); c.append(i, `${s.short || s.label} ${s.y[at].toFixed(2)}`); state.vals.append(c); }
}

export async function mount(fig) {
  if (fig.__chart) return; fig.__chart = true;
  try {
    const [url, key] = fig.dataset.chart.split("#"), r = await fetch(rel(url, document.baseURI));
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    const spec = key.split(".").reduce((o, k) => (o == null ? o : o[k]), await r.json());
    const host = document.createElement("div"), bar = document.createElement("div"), note = document.createElement("span"), vals = document.createElement("div");
    host.className = "xch"; bar.className = "xch-bar"; note.className = "xch-note"; vals.className = "xch-vals";
    const state = { extra: false, pairs: false, at: null, note, vals };
    const toggle = (key, text) => {
      const lab = document.createElement("label"), cb = document.createElement("input");
      cb.type = "checkbox"; cb.addEventListener("change", () => { state[key] = cb.checked; draw(host, spec, state); });
      lab.append(cb, " " + text); lab.className = "xch-toggle"; bar.append(lab);
    };
    if (spec.pairsLabel) toggle("pairs", spec.pairsLabel);
    if (spec.extra?.length) toggle("extra", spec.extraLabel || "Show more");
    bar.append(note);
    const cap = fig.querySelector(":scope > figcaption");
    fig.insertBefore(bar, cap); fig.insertBefore(host, cap); fig.insertBefore(vals, cap);
    draw(host, spec, state);
    new ResizeObserver(() => draw(host, spec, state)).observe(fig);
  } catch (e) { console.error("x-chart:", e); }
}
