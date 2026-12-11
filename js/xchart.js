// Line chart for the Experiments story pages (figure.x-chart[data-chart="assets/x/<id>.json#<key>"]).
// Spec: { x: [..], xlabel, ylabel, yrange: [lo, hi], yticks: [..], floor?: { y, label },
//         series: [{ label, short, set, y: [..], pairs?: [[..], ..], dash?, width?, thin? }], extra?: [...], extraLabel? }
// Optional: ylog (log axis), ytickFmt / valueFmt ("×{v}"), xKeep (tick indices always labelled on a phone), xRotate (slanted
// word ticks on a phone); a null in y is a stage the series has not reached.
// Thick line = the series' y; thin lines = its single pairs. Lines are labelled at their right-hand end; pointing at
// (or tapping) a layer adds each line's value there to its label.
// Optional, for a chart whose chosen layer drives another figure: labelAt (labels sit at that x's heights, each with a sample
// of its stroke; the layer starts chosen and a click, tap or arrow key chooses another: mount() resolves to { setAt, onCommit }),
// labelGroups ([[i, j]]: series that share one label block), series[].id (adds the class xch-s-<id> and the colour
// --x-set-<id>), series[].display (preformatted value strings, used instead of rounding here). Elements in the figure
// with data-xch-val="<series id>" are filled with that series' value at the layer shown; an element with the class
// xch-after stays below the plot.
const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs = {}, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) if (attrs[k] != null) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; };
const rel = (file, base) => new URL(file, base).href;

function draw(host, spec, state) {
  const W = host.clientWidth; if (!W) return;
  const phone = W < 520;
  const series = [...spec.series, ...(state.extra ? spec.extra || [] : [])];
  // on a phone the label column is only as wide as the longest short label, and tick labels may take two lines ("a\nb")
  const tick = i => String(phone && spec.xShort ? spec.xShort[i] : spec.xTick ? spec.xTick[i] : spec.x[i]), two0 = spec.x.some((v, i) => tick(i).includes("\n"));
  // long line labels take two lines: on a phone split at the last space, on a wide chart at the space nearest the middle
  const wrap = s => { const w = phone ? s.short || s.label : s.label, sp = [...w].flatMap((c, i) => c === " " ? [i] : []), k = phone ? sp[sp.length - 1] : sp.sort((a, b) => Math.abs(a - w.length / 2) - Math.abs(b - w.length / 2))[0]; return w.length > (phone ? 14 : 30) && k > 0 ? [w.slice(0, k), w.slice(k + 1)] : [w]; }, longest = Math.max(...series.flatMap(s => wrap(s).map(w => w.length)));
  const la = spec.labelAt, cm = state.commit != null, sid = s => s.id ? " xch-s-" + s.id : "";
  const mr = la != null ? (phone ? 26 : Math.min(300, Math.max(216, Math.round(84 + 7 * Math.max(...series.map(s => (s.short || s.label).length)))))) : phone ? Math.min(118, Math.round(32 + 6.6 * longest)) : 216;
  // word ticks are slanted when the page asks for it and the ticks are too close for them to sit side by side
  const rot = !!spec.xRotate && (W - 62 - mr) / Math.max(1, spec.x.length - 1) < 44, two = !rot && two0, H = phone ? (rot ? 300 : 250) : Math.min(360, Math.max(rot ? 320 : 280, W * 0.36));
  const m = { l: 62, r: mr, t: 12, b: rot ? 84 : two ? 54 : 40 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
  const big = state.pairs && spec.pairsRange, [y0, y1] = big ? big.yrange : spec.yrange, yticks = big ? big.yticks : spec.yticks, n = spec.x.length;
  const ins = spec.inset ?? 0, X = i => m.l + pw * (n === 1 ? 0.5 : ins + (1 - 2 * ins) * i / (n - 1)), sc = spec.ylog ? Math.log : v => v, Y = v => m.t + ph * (1 - (sc(v) - sc(y0)) / (sc(y1) - sc(y0)));
  const fmtT = v => (spec.ytickFmt || "{v}").replace("{v}", v), fmtV = v => (spec.valueFmt || "{v}").replace("{v}", v.toFixed(spec.valueFmt && v >= 10 ? 1 : 2)), val = (s, i) => s.display ? s.display[i] : fmtV(s.y[i]);
  const at = state.at ?? state.commit ?? null, name = i => isNaN(+spec.x[i]) ? String(spec.x[i]) : `layer ${spec.x[i]}`;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": `${spec.ylabel} by ${spec.xlabel.toLowerCase()}` });
  // grid and axes
  for (const t of yticks) {
    svg.append(el("line", { x1: m.l, x2: m.l + pw, y1: Y(t), y2: Y(t), class: "xch-grid" }));
    svg.append(el("text", { x: m.l - 8, y: Y(t) + 4, class: "xch-tick", "text-anchor": "end" }, fmtT(t)));
  }
  const sparse = phone && n > 12, keep = spec.xKeep || [];   // a long axis on a phone: label every fourth tick, the last, and any in xKeep
  spec.x.forEach((v, i) => {
    // a short axis whose page names the ticks a phone has room for; one that would still run into the next named tick is left out
    if (phone && !sparse && spec.xKeep) { const j = keep.find(k => k > i); if (!keep.includes(i) || (j != null && 3.3 * (tick(i).length + tick(j).length) + 5 > X(j) - X(i))) return; }
    if (sparse && !keep.includes(i) && i !== n - 1 && (i % 4 || i >= n - 2 || keep.includes(i + 1))) return;
    const word = isNaN(+v), slant = rot && word;
    const t = el("text", { x: X(i), y: m.t + ph + 16, class: cm && i === state.commit ? "xch-tick xch-chosen" : "xch-tick", "text-anchor": slant ? "start" : !word || n > 3 ? "middle" : i === 0 ? "start" : i === n - 1 ? "end" : "middle", transform: slant ? `rotate(40 ${X(i) - 3} ${m.t + ph + 10})` : null });
    if (slant) { t.setAttribute("x", X(i) - 3); t.setAttribute("y", m.t + ph + 16); t.textContent = tick(i).replace("\n", " "); svg.append(t); return; }
    tick(i).split("\n").forEach((line, k) => t.append(el("tspan", { x: X(i), dy: k ? 13 : 0 }, line)));
    svg.append(t);
  });
  const ends = spec.ends ?? ["first", "last"];   // words under the two end ticks; [] for an axis that is not a sequence
  if (ends[0]) svg.append(el("text", { x: X(0), y: m.t + ph + 32, class: "xch-end", "text-anchor": "middle" }, ends[0]));
  if (ends[1]) svg.append(el("text", { x: X(n - 1), y: m.t + ph + 32, class: "xch-end", "text-anchor": "middle" }, ends[1]));
  svg.append(el("text", { x: m.l + pw / 2, y: m.t + ph + (rot ? 78 : two ? 46 : 32), class: "xch-axis", "text-anchor": "middle" }, spec.xlabel));
  if (spec.floor) svg.append(el("text", { x: m.l + pw - 4, y: Y(Math.max(y0, spec.floor.y)) - 5, class: "xch-end", "text-anchor": "end" }, spec.floor.label));
  const path = ys => ys.map((v, i) => v == null ? "" : `${i && ys[i - 1] != null ? "L" : "M"}${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join("");
  const colour = s => `var(--x-set-${s.set ?? s.id}, var(--fg))`;
  // thin single-pair lines first, then the thick means
  if (state.pairs) for (const s of series) if (s.pairs && s.thin !== false) for (const p of s.pairs) svg.append(el("path", { d: path(p), class: "xch-thin", stroke: colour(s) }));
  for (const s of series) svg.append(el("path", { d: path(s.y), class: "xch-line" + sid(s), stroke: colour(s), "stroke-width": s.width || 2, "stroke-dasharray": s.dash === "dot" ? "1.5 4" : s.dash ? "6 4" : null, "stroke-linecap": s.dash === "dot" ? "round" : null }));
  // direct labels at the right end, pushed apart
  const gap = phone ? 13 : 15;
  if (la != null && !phone) {
    // labels at the heights the lines have at x = labelAt, each with a sample of its stroke; grouped series share one block
    const groups = spec.labelGroups || [], seen = new Set(), blocks = [];
    series.forEach((s, i) => { if (seen.has(i)) return; const g = groups.find(q => q.includes(i)) || [i]; g.forEach(j => seen.add(j)); const ss = g.map(j => series[j]).filter(Boolean), y = ss.reduce((a, q) => a + Y(q.y[la]), 0) / ss.length; blocks.push({ ss, y }); });
    blocks.sort((a, b) => a.y - b.y);
    for (let pass = 0; pass < 40; pass++) {
      let moved = false;
      for (let i = 1; i < blocks.length; i++) { const d = blocks[i].y - blocks[i - 1].y, need = gap * (blocks[i].ss.length + blocks[i - 1].ss.length) / 2 + 3; if (d < need) { const push = (need - d) / 2; blocks[i - 1].y -= push; blocks[i].y += push; moved = true; } }
      const top = m.t + 6 + (cm ? gap : 0), bot = m.t + ph + 2, last = blocks[blocks.length - 1];
      if (blocks[0].y - (blocks[0].ss.length - 1) * gap / 2 < top) { blocks[0].y = top + (blocks[0].ss.length - 1) * gap / 2; moved = true; }
      if (last.y + (last.ss.length - 1) * gap / 2 > bot) { last.y = bot - (last.ss.length - 1) * gap / 2; moved = true; }
      if (!moved) break;
    }
    const x = m.l + pw + 12;
    // the values beside the labels are read at one layer, not at the line ends: say which
    if (cm && at != null && blocks.length) svg.append(el("text", { x, y: blocks[0].y - (blocks[0].ss.length - 1) * gap / 2 - gap + 3, class: "xch-readhead" }, `At ${name(at)}`));
    for (const b of blocks) {
      if (b.ss.length > 1) svg.append(el("path", { d: `M${x + 3},${b.y - (b.ss.length - 1) * gap / 2 - 5}h-3v${(b.ss.length - 1) * gap + 10}h3`, class: "xch-brace" }));
      b.ss.forEach((s, k) => {
        const y = b.y + (k - (b.ss.length - 1) / 2) * gap, x0 = x + (b.ss.length > 1 ? 7 : 0);
        svg.append(el("line", { x1: x0, x2: x0 + 22, y1: y, y2: y, class: "xch-line xch-sample" + sid(s), stroke: colour(s), "stroke-width": s.width || 2 }));
        const t = el("text", { x: x0 + 28, y: y + 4, class: "xch-label" }, s.short || s.label);
        if (at != null && s.y[at] != null) t.append(el("tspan", { class: "xch-val", dx: 6 }, val(s, at)));
        svg.append(t);
      });
    }
  }
  const labs = la != null ? [] : series.map(s => ({ s, y: Y(s.y[n - 1]), want: Y(s.y[n - 1]), lines: wrap(s) })).sort((a, b) => a.y - b.y);
  for (let pass = 0; pass < 40; pass++) {
    let moved = false;
    for (let i = 1; i < labs.length; i++) { const d = labs[i].y - labs[i - 1].y, need = gap * (labs[i].lines.length + labs[i - 1].lines.length) / 2; if (d < need) { const push = (need - d) / 2; labs[i - 1].y -= push; labs[i].y += push; moved = true; } }
    const top = m.t + 6, bot = m.t + ph + 6;
    if (!labs.length) break;
    if (labs[0].y < top) { labs[0].y = top; moved = true; } if (labs[labs.length - 1].y > bot) { labs[labs.length - 1].y = bot; moved = true; }
    if (!moved) break;
  }
  for (const { s, y, want, lines } of labs) {
    const x = m.l + pw + 6;
    svg.append(el("line", { x1: x - 3, x2: x + 9, y1: want, y2: y, stroke: colour(s), class: "xch-leader" }));
    const t = el("text", { x: x + 13, y: y + 4 - (lines.length - 1) * gap / 2, class: "xch-label" });
    lines.forEach((w, k) => t.append(el("tspan", { x: k ? x + 13 : null, dy: k ? gap : null }, w)));
    if (at != null && !phone && !spec.valueList && s.y[at] != null) t.append(el("tspan", { class: "xch-val", dx: 6 }, val(s, at)));
    svg.append(t);
  }
  // the layer pointed at
  if (cm && at !== state.commit) svg.append(el("line", { x1: X(state.commit), x2: X(state.commit), y1: m.t, y2: m.t + ph, class: "xch-rule xch-rule-chosen" }));
  if (at != null) {
    svg.append(el("line", { x1: X(at), x2: X(at), y1: m.t, y2: m.t + ph, class: cm && at === state.commit ? "xch-rule xch-rule-chosen" : "xch-rule" }));
    for (const s of series) if (s.y[at] != null) svg.append(el("circle", { cx: X(at), cy: Y(s.y[at]), r: 3.4, fill: colour(s), class: "xch-dot" }));
  }
  svg.append(el("text", { x: 13, y: m.t + ph / 2, class: "xch-axis", "text-anchor": "middle", transform: `rotate(-90 13 ${m.t + ph / 2})` }, spec.ylabel));
  const hit = el("rect", { x: m.l - 10, y: m.t, width: pw + 20, height: ph + 20, fill: "transparent" });
  const pick = e => {
    const b = svg.getBoundingClientRect(), i = Math.max(0, Math.min(n - 1, Math.round((e.clientX - b.left - m.l) / pw * (n - 1))));
    // with a chosen layer, a mouse previews and a click or tap chooses (see build); a finger resting or scrolling on the plot changes nothing
    if (cm && e.pointerType !== "mouse") return;
    if (i !== state.at) { state.at = i; draw(host, spec, state); }
  };
  state.geo = { l: m.l, pw, n };
  hit.addEventListener("pointermove", pick); hit.addEventListener("pointerdown", pick);
  hit.addEventListener("pointerleave", e => { if (e.pointerType === "mouse") { state.at = null; draw(host, spec, state); } });
  svg.append(hit);
  host.replaceChildren(svg);
  state.fig?.classList.toggle("xch-narrow", phone);
  if (cm) state.note.textContent = at === state.commit ? `${name(at)[0].toUpperCase() + name(at).slice(1)} chosen · ${phone ? "tap" : "point at"} another layer to ${phone ? "choose it" : "read it, click to choose it"}` : `Reading ${name(at)} · click to choose it`;
  else state.note.textContent = at != null ? `${spec.atText || `Values at ${spec.xlabel.toLowerCase()}`} ${spec.x[at]}` : spec.idleText ? (phone ? "Tap" : "Point at") + spec.idleText.replace(/^(Tap|Point at)/, "") : phone ? "Tap a layer to read the values there" : "Point at a layer to read the values there";
  if (big && spec.pairsRange.note && at == null) state.note.textContent += " · " + spec.pairsRange.note;
  // on a phone the values go in a list under the plot: the end labels have no room for them
  state.vals.textContent = "";
  for (const e of state.heads || []) e.textContent = at != null ? `At ${name(at)}` : "";
  if (state.slots?.length && state.sr) { const t = at == null ? "" : `${name(at)[0].toUpperCase() + name(at).slice(1)}: ` + series.filter(s => s.y[at] != null).map(s => `${s.short || s.label} ${val(s, at)}`).join("; "); if (state.sr.textContent !== t) state.sr.textContent = t; }
  for (const e of state.slots || []) { const s = series.find((q, i) => q.id === e.dataset.xchVal || String(i) === e.dataset.xchVal); e.textContent = s && at != null && s.y[at] != null ? val(s, at) : ""; }
  if ((phone || spec.valueList || state.kb) && at != null && !state.slots?.length) for (const s of series) { if (s.y[at] == null) continue; const c = document.createElement("span"), i = document.createElement("i"); i.style.background = colour(s); c.append(i, `${s.short || s.label} ${val(s, at)}`); state.vals.append(c); }
}

export function mount(fig) { return fig.__chart ||= build(fig); }      // resolves to { setAt(i), onCommit } (or undefined on failure)
async function build(fig) {
  try {
    const [url, key] = fig.dataset.chart.split("#"), r = await fetch(rel(url, document.baseURI));
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    const spec = key.split(".").reduce((o, k) => (o == null ? o : o[k]), await r.json());
    const host = document.createElement("div"), bar = document.createElement("div"), note = document.createElement("span"), vals = document.createElement("div"), sr = document.createElement("div");
    host.className = "xch"; bar.className = "xch-bar"; note.className = "xch-note"; vals.className = "xch-vals"; sr.className = "xch-sr"; sr.setAttribute("aria-live", "polite");
    const state = { extra: false, pairs: false, at: null, note, vals, fig, commit: spec.labelAt ?? null, slots: [...fig.querySelectorAll("[data-xch-val]")], heads: [...fig.querySelectorAll("[data-xch-head]")], sr };
    const cm = state.commit != null;
    const toggle = (key, text) => {
      const lab = document.createElement("label"), cb = document.createElement("input");
      cb.type = "checkbox"; cb.addEventListener("change", () => { state[key] = cb.checked; draw(host, spec, state); });
      lab.append(cb, " " + text); lab.className = "xch-toggle"; bar.append(lab);
    };
    if (spec.pairsLabel) toggle("pairs", spec.pairsLabel);
    if (spec.extra?.length) toggle("extra", spec.extraLabel || "Show more");
    bar.append(note);
    const cap = fig.querySelector(":scope > .xch-after") || fig.querySelector(":scope > figcaption");
    fig.insertBefore(bar, cap); fig.insertBefore(host, cap); fig.insertBefore(vals, cap); fig.insertBefore(sr, cap);
    // the plot is redrawn while the pointer is over it, so leaving is watched on the host, which stays
    host.addEventListener("pointerleave", e => { if (e.pointerType === "mouse" && state.at != null) { state.at = null; draw(host, spec, state); } });
    // keyboard: arrow keys step through the x axis and list the values under the plot; Escape clears
    host.tabIndex = 0; host.setAttribute("role", "group"); note.setAttribute("aria-live", "polite"); vals.setAttribute("aria-live", "polite");
    host.setAttribute("aria-label", `${fig.querySelector(".x-figtitle")?.textContent || "Chart"}. Use the left and right arrow keys to ${cm ? "choose a layer" : "read the values"}.`);
    host.addEventListener("keydown", e => {
      const n = spec.x.length, k = e.key;
      if (k === "Escape") { state.at = null; state.kb = false; }
      else if (cm && (k === "ArrowRight" || k === "ArrowLeft")) { const i = Math.max(0, Math.min(n - 1, state.commit + (k === "ArrowRight" ? 1 : -1))); e.preventDefault(); if (i === state.commit && state.at == null) return; state.commit = i; state.at = null; draw(host, spec, state); state.onCommit?.(i); return; }
      else if (k === "ArrowRight" || k === "ArrowLeft") { state.kb = true; state.at = Math.max(0, Math.min(n - 1, (state.at ?? (k === "ArrowRight" ? -1 : n)) + (k === "ArrowRight" ? 1 : -1))); }
      else return;
      e.preventDefault(); draw(host, spec, state);
    });
    if (cm) host.addEventListener("click", e => {
      const g = state.geo, x = e.clientX - host.querySelector("svg").getBoundingClientRect().left - g.l;
      if (x < -10 || x > g.pw + 10) return;
      const i = Math.max(0, Math.min(g.n - 1, Math.round(x / g.pw * (g.n - 1))));
      state.commit = i; if (e.pointerType && e.pointerType !== "mouse") state.at = null;
      draw(host, spec, state); state.onCommit?.(i);
    });
    draw(host, spec, state);
    new ResizeObserver(() => draw(host, spec, state)).observe(fig);
    // for the figure that owns the chosen layer: setAt redraws without calling back; onCommit is called when the reader chooses
    return { setAt(i) { if (cm && i !== state.commit) { state.commit = i; draw(host, spec, state); } }, set onCommit(f) { state.onCommit = f; }, get at() { return state.commit; } };
  } catch (e) { console.error("x-chart:", e); }
}
