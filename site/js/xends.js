// Figures for the "ends only" page (figure.x-ends[data-ends="assets/x/ends.json#<key>"]).
// key "maps": one network's stem and logits maps, a choice of map (full / ends only / each end alone), and one image's
//   15 nearest neighbours in the full map, marked kept or lost in the chosen map.
//   Spec: { sites[2], siteLabels[2], chains: [{ id, label }], classes[10], labels (base64 uint8 [N]),
//           nn: { site: base64 uint16 LE [N][15] }  (the full map's neighbours, nearest first),
//           xy: { chain: { site: base64 int16 LE [N][2] } }  (display only: the full map's top two principal axes, ±32767),
//           kept: { chain: { site: base64 uint16 LE [N] } }  (bit r set: the full map's r-th neighbour is also a neighbour here),
//           share, purity: { chain: { site: "39%" } }, start, sprites: { probe, cols, size } }
// any other key: a dot strip. Spec: { sites[2], arches: [{ id, label }], rows: [{ id, label, short, ref,
//           points: [site][{ net, label, arch, v (0–100), text }], mean: [site], meanText: [site] }] }
// Words come from the figure's data-* attributes, with [n], [k], [site], [share] and [class] filled in.
const h = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const rel = file => new URL(file, document.baseURI).href;
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const u16 = s => { const b = bytes(s); return new Uint16Array(b.buffer, b.byteOffset, b.length / 2); };
const i16 = s => { const b = bytes(s); return new Int16Array(b.buffer, b.byteOffset, b.length / 2); };
const cssv = (v, d) => getComputedStyle(document.documentElement).getPropertyValue(v).trim() || d;
const fill = (t, o) => (t || "").replace(/\[(\w+)\]/g, (m, k) => (k in o ? o[k] : m));
const K = 15;
// the page's own figure title, lead and caption stay where they are; the figure goes before the caption
const put = (fig, ...nodes) => { const cap = fig.querySelector(":scope > figcaption"); if (cap) cap.before(...nodes); else fig.append(...nodes); };

export async function mount(fig) {
  if (fig.__ends) return; fig.__ends = true;
  try {
    const [url, key] = fig.dataset.ends.split("#"), r = await fetch(rel(url));
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    const spec = (await r.json())[key];
    if (!spec) throw new Error(`${url}: no key ${key}`);
    if (key === "maps") maps(fig, spec); else strip(fig, spec);
  } catch (e) { console.error("x-ends:", e); fig.append(h("p", "x-err", "This figure could not be loaded.")); }
}

// ------------------------------------------------------------------------------------------------ the maps explorer
function maps(fig, spec) {
  const T = fig.dataset, labels = bytes(spec.labels), N = labels.length, sp = spec.sprites;
  const nn = Object.fromEntries(Object.entries(spec.nn).map(([s, v]) => [s, u16(v)]));
  const xy = Object.fromEntries(Object.entries(spec.xy).map(([c, o]) => [c, Object.fromEntries(Object.entries(o).map(([s, v]) => [s, i16(v)]))]));
  const kept = Object.fromEntries(Object.entries(spec.kept).map(([c, o]) => [c, Object.fromEntries(Object.entries(o).map(([s, v]) => [s, u16(v)]))]));
  const st = { chain: T.start || "ends", img: spec.start };
  const tile = (i, px, alt) => {
    const e = h("i", "xe-tile"); e.style.cssText = `--px:${px}px;--cols:${sp.cols};--c:${i % sp.cols};--r:${Math.floor(i / sp.cols)};background-image:url("${rel(sp.probe)}")`;
    if (alt) { e.setAttribute("role", "img"); e.setAttribute("aria-label", alt); } else e.setAttribute("aria-hidden", "true");
    return e;
  };

  // controls: which map, and the chosen image
  const ctl = h("div", "xe-ctl"), seg = h("div", "xe-seg"); seg.setAttribute("role", "group"); seg.setAttribute("aria-label", T.mapLabel || "Map shown");
  const segB = spec.chains.map(c => { const b = h("button", null, c.label); b.type = "button"; b.dataset.c = c.id; b.addEventListener("click", () => { st.chain = c.id; update(); }); seg.append(b); return b; });
  const pick = h("div", "xe-pick"), pic = h("span", "xe-pic"), who = h("div", "xe-who"), again = h("button", "xe-again", T.another || "Another image");
  again.type = "button"; who.setAttribute("aria-live", "polite");
  again.addEventListener("click", () => { let i; do i = Math.floor(Math.random() * N); while (i === st.img); st.img = i; update(); });
  pick.append(pic, who, again); ctl.append(seg, pick);

  const body = h("div", "xe-body"), ckey = h("div", "xe-ckey");
  ckey.setAttribute("aria-hidden", "true");
  spec.classes.forEach((c, i) => { const s = h("span"), sw = h("i"); sw.style.background = `var(--c-class-${i})`; s.append(sw, c); ckey.append(s); });
  put(fig, ctl, ckey, body);
  const panels = spec.sites.map((site, si) => {
    const p = h("div", "xe-panel"), head = h("div", "xe-ph"), name = h("b", null, spec.siteLabels[si]), badge = h("span", "xe-badge");
    head.append(name, badge);
    const box = h("div", "xe-cvbox"), cv = h("canvas", "xe-cv"); box.append(cv);
    cv.setAttribute("role", "img");
    const nbT = h("div", "xe-nbt"), nbs = h("div", "xe-nbrs");
    p.append(head, box, nbT, nbs); body.append(p);
    cv.addEventListener("pointermove", e => { if (e.pointerType === "mouse") hit(e, site, cv, false); });
    cv.addEventListener("click", e => hit(e, site, cv, true));
    return { site, cv, badge, nbT, nbs };
  });

  let col = [], ink = {};
  const colours = () => { col = [...Array(10).keys()].map(i => cssv(`--c-class-${i}`, "#888")); ink = { fg: cssv("--fg", "#111"), mute: cssv("--mute", "#777"), accent: cssv("--accent", "#c2410c"), surface: cssv("--surface", "#fff") }; };
  colours();
  const pos = (A, i, W) => [W / 2 + A[2 * i] / 32767 * W * 0.46, W / 2 - A[2 * i + 1] / 32767 * W * 0.46];

  function hit(e, site, cv, commit) {
    const rc = cv.getBoundingClientRect(), x = e.clientX - rc.left, y = e.clientY - rc.top, W = rc.width, A = xy[st.chain][site];
    let best = -1, bd = (commit ? 18 : 10) ** 2;
    for (let i = 0; i < N; i++) { const [X, Y] = pos(A, i, W), d = (X - x) ** 2 + (Y - y) ** 2; if (d < bd) { bd = d; best = i; } }
    if (best >= 0 && best !== st.img) { st.img = best; update(); }
  }

  function draw(p) {
    const cv = p.cv, dpr = Math.min(window.devicePixelRatio || 1, 2), W = cv.clientWidth; if (!W) return;
    cv.width = cv.height = Math.round(W * dpr);
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, W);
    const A = xy[st.chain][p.site], r = W < 360 ? 1.5 : 1.9;
    g.globalAlpha = 0.5;
    for (let c = 0; c < 10; c++) {
      g.fillStyle = col[c]; g.beginPath();
      for (let i = 0; i < N; i++) { if (labels[i] !== c) continue; const [X, Y] = pos(A, i, W); g.moveTo(X + r, Y); g.arc(X, Y, r, 0, 6.2832); }
      g.fill();
    }
    g.globalAlpha = 1;
    const list = nn[p.site], mask = kept[st.chain][p.site][st.img];
    for (let k = K - 1; k >= 0; k--) {
      const j = list[st.img * K + k], [X, Y] = pos(A, j, W), on = (mask >> k) & 1;
      g.beginPath(); g.arc(X, Y, 4.2, 0, 6.2832); g.fillStyle = col[labels[j]]; g.fill();
      g.lineWidth = on ? 1.8 : 1.2; g.strokeStyle = on ? ink.fg : ink.mute; g.setLineDash(on ? [] : [2, 2]); g.stroke(); g.setLineDash([]);
    }
    const [X, Y] = pos(A, st.img, W);
    g.beginPath(); g.arc(X, Y, 7, 0, 6.2832); g.lineWidth = 3; g.strokeStyle = ink.surface; g.stroke();
    g.beginPath(); g.arc(X, Y, 7, 0, 6.2832); g.lineWidth = 2; g.strokeStyle = ink.accent; g.stroke();
  }

  function update() {
    const cls = spec.classes[labels[st.img]];
    segB.forEach(b => b.setAttribute("aria-pressed", String(b.dataset.c === st.chain)));
    pic.textContent = ""; pic.append(tile(st.img, 44, fill(T.imgAlt || "The chosen image: a [class]", { class: cls })));
    who.textContent = "";
    who.append(h("b", null, fill(T.chosen || "Chosen image: a [class]", { class: cls })), h("span", null, T.how || ""));
    for (const p of panels) {
      const mask = kept[st.chain][p.site][st.img], list = nn[p.site];
      let n = 0; for (let k = 0; k < K; k++) n += (mask >> k) & 1;
      const ref = st.chain === "full";
      p.badge.textContent = ref ? (T.refBadge || "the reference")
        : fill(T.badge || "keeps [share] of neighbours", { share: spec.share[st.chain][p.site] });
      p.badge.classList.toggle("xe-ref", ref);
      p.nbT.textContent = ref ? fill(T.nbRef || "Its [k] nearest images in the full map", { k: K })
        : fill(T.nb || "Its [k] nearest in the full map: [n] still among its nearest here", { k: K, n });
      p.nbs.textContent = "";
      for (let k = 0; k < K; k++) {
        const j = list[st.img * K + k], on = (mask >> k) & 1, c = spec.classes[labels[j]];
        const t = tile(j, 30, `${c}, ${on ? (T.keptWord || "kept") : (T.lostWord || "lost")}`); t.classList.add(on ? "xe-on" : "xe-off");
        p.nbs.append(t);
      }
      p.cv.setAttribute("aria-label", fill(T.cvAlt || "[site]: the 2,000 images as dots coloured by class; the chosen image is ringed", { site: spec.siteLabels[spec.sites.indexOf(p.site)] }));
      draw(p);
    }
  }
  update();
  window.addEventListener("themechange", () => { colours(); panels.forEach(draw); });
  new ResizeObserver(() => panels.forEach(draw)).observe(body);
}

// ------------------------------------------------------------------------------------------------ the dot strip
function strip(fig, spec) {
  const T = fig.dataset, grid = h("div", "xe-strip");
  grid.setAttribute("role", "table"); grid.setAttribute("aria-label", T.tableLabel || "Neighbours shared with the full map, per network");
  const head = h("div", "xe-sr xe-shead"); head.setAttribute("role", "row");
  head.append(h("span", "xe-sl"));
  spec.sites.forEach(s => {
    const c = h("div", "xe-st"); c.setAttribute("role", "columnheader");
    c.append(h("b", null, s));
    const ax = h("span", "xe-ax"); ax.setAttribute("aria-hidden", "true");
    for (const t of [0, 25, 50, 75, 100]) { const a = h("i", null, t + (t === 100 ? "%" : "")); a.style.left = t + "%"; ax.append(a); }
    c.append(ax); head.append(c);
  });
  grid.append(head);
  for (const row of spec.rows) {
    const r = h("div", "xe-sr" + (row.ref ? " xe-sref" : "")); r.setAttribute("role", "row");
    const lab = h("span", "xe-sl", row.label); lab.setAttribute("role", "rowheader"); r.append(lab);
    row.points.forEach((pts, si) => {
      const cell = h("div", "xe-track"); cell.setAttribute("role", "cell");
      cell.setAttribute("aria-label", `${spec.sites[si]}: mean ${row.meanText[si]}; ` + pts.map(p => `${p.label} ${p.text}`).join(", "));
      for (const t of [0, 25, 50, 75, 100]) { const g = h("i", "xe-grid"); g.style.left = t + "%"; cell.append(g); }
      const m = h("span", "xe-mean"); m.style.left = row.mean[si] + "%"; m.append(h("b", null, row.meanText[si])); cell.append(m);
      pts.forEach((p, k) => { const d = h("i", `xe-dot xe-${p.arch}`); d.style.left = p.v + "%"; d.style.top = `calc(50% + ${((k - (pts.length - 1) / 2) * (pts.length > 3 ? 3.2 : 4)).toFixed(1)}px)`; d.title = `${p.label}: ${p.text}`; cell.append(d); });
      r.append(cell);
    });
    grid.append(r);
  }
  const key = h("div", "xe-key"); key.setAttribute("aria-hidden", "true");
  for (const a of spec.arches) { const k = h("span"); k.append(h("i", `xe-dot xe-${a.id}`), document.createTextNode(a.label)); key.append(k); }
  const mk = h("span"); mk.append(h("i", "xe-meank"), document.createTextNode(T.meanWord || "mean")); key.append(mk);
  put(fig, key, grid);
}
