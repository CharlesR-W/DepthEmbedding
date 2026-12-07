// Explorer for the "run the map backwards" page (figure.x-back[data-back="assets/x/<id>.json#<key>"]).
// One test image at one layer: its nearest map images, and for four ways of rebuilding that layer whether the network
// keeps its answer at each layer. This module owns the chosen layer and image; the line chart in the same slide
// (js/xchart.js) reports a layer chosen there through onCommit and is told of one chosen here through setAt.
// Spec: { layers[11], classes[10], sample: { test_id, label, pred }, probe_pred (base64 uint8), nn (base64 uint16 LE,
//         [sample][layer][rank]), kept: { f, a, d, c } (strings of "0"/"1" per layer), cls: { a, d, c } (base64 uint8
//         [sample][layer]), cos_a, len_a ([sample][layer] strings), n_agree, picks[10], start,
//         sprites: { probe, probe_cols, sample, sample_cols, size } }
// The words come from the figure's data-* attributes (written by the page), with [label], [class], [n], [cos], [ratio] filled in.
import { mount as chartMount } from "./xchart.js";
const h = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const rel = file => new URL(file, document.baseURI).href;
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const ROWS = ["f", "a", "d", "c"], KEY = "x-inv-back-layer";

export async function mount(fig) {
  if (fig.__back) return; fig.__back = true;
  try {
    const [url, key] = fig.dataset.back.split("#"), r = await fetch(rel(url));
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    const spec = key.split(".").reduce((o, k) => (o == null ? o : o[k]), await r.json()), T = fig.dataset;
    const L = spec.layers.length, K = 15, n = spec.sample.test_id.length, sp = spec.sprites;
    const probePred = bytes(spec.probe_pred), nnb = bytes(spec.nn), cls = Object.fromEntries(Object.entries(spec.cls).map(([k, v]) => [k, bytes(v)]));
    const nn = (i, l, k) => { const o = 2 * ((i * L + l) * K + k); return nnb[o] | (nnb[o + 1] << 8); };
    const lname = l => isNaN(+spec.layers[l]) ? spec.layers[l] : `layer ${spec.layers[l]}`;
    // a sprite tile as a background image; its size (--px) is set in the stylesheet
    const tile = (kind, i, alt) => {
      const cols = sp[kind + "_cols"], e = h("i", "xb-tile"); e.style.cssText = `--cols:${cols};--c:${i % cols};--r:${Math.floor(i / cols)};background-image:url("${rel(sp[kind])}")`;
      if (alt) { e.setAttribute("role", "img"); e.setAttribute("aria-label", alt); }
      return e;
    };
    let layer = Math.min(4, L - 1), chart = null;
    try { const s = sessionStorage.getItem(KEY); if (s != null && +s >= 0 && +s < L) layer = +s; } catch (e) { /* no storage: the layer lasts this visit */ }
    const st = { image: spec.start, sel: "start" };          // sel: "start", a class index, or null after "Another image"

    const root = h("div", "xb");
    root.setAttribute("role", "group"); root.setAttribute("aria-label", "One image, layer by layer. Use the left and right arrow keys to change the layer.");

    // ---- controls: which image
    const ctl = h("div", "xb-ctl"), chips = h("div", "xb-chips"); chips.setAttribute("role", "group"); chips.setAttribute("aria-label", "Example image");
    const opts = [["start", T.start || "Starting example", spec.start], ...spec.picks.map((p, c) => [c, spec.classes[c], p])];
    const btns = opts.map(([id, text, i]) => {
      const b = h("button", "xb-chip"); b.type = "button"; b.append(tile("sample", i), h("span", null, text));
      b.addEventListener("click", () => choose(id, i)); chips.append(b); return b;
    });
    const selWrap = h("label", "xb-select"), sel = h("select"); selWrap.append(h("span", null, "Example image"), sel);
    sel.append(...opts.map(([id, text]) => { const o = h("option", null, text); o.value = String(id); return o; }));
    const other = h("option", null, T.another || "Another image"); other.value = ""; other.hidden = true; sel.append(other);
    sel.addEventListener("change", () => { const o = opts.find(q => String(q[0]) === sel.value); if (o) choose(o[0], o[2]); });
    const again = h("button", "xb-chip xb-again", T.another || "Another image"); again.type = "button";
    again.addEventListener("click", () => { let i; do i = Math.floor(Math.random() * n); while (n > 1 && i === st.image); choose(null, i); });
    ctl.append(chips, selWrap, again);
    fig.append(ctl, root);                    // the caption (which explains the chips) is first in the figure and shown under them

    // ---- the image and its neighbours | the four rows
    const body = h("div", "xb-body"), left = h("div", "xb-left"), right = h("div", "xb-right"); root.append(body); body.append(left, right);
    const head = h("div", "xb-head"), pic = h("span", "xb-pic"), meta = h("div", "xb-meta"), startNote = h("p", "xb-start", T.startNote || "");
    head.append(pic, meta); meta.setAttribute("aria-live", "polite");
    const nbT = h("div", "xb-nbt"), nb = h("div", "xb-nbrs"), nbK = h("div", "xb-nbk");
    nbK.append(h("span", "xb-k-ul", T.keyUnder || ""), h("span", "xb-k-one", (T.keyOne || "").replace(/^1 (?==)/, "")));
    left.append(head, startNote, nbT, nb, nbK);

    const step = h("div", "xb-step"), prev = h("button", null, "‹"), next = h("button", null, "›"), stepL = h("b");
    step.setAttribute("role", "group"); step.setAttribute("aria-label", "Layer that was rebuilt");
    prev.type = next.type = "button"; prev.setAttribute("aria-label", "Previous layer"); next.setAttribute("aria-label", "Next layer"); stepL.setAttribute("aria-live", "polite");
    prev.addEventListener("click", () => setLayer(layer - 1)); next.addEventListener("click", () => setLayer(layer + 1));
    step.append(prev, stepL, next);
    const grid = h("div", "xb-rows"), axis = h("div", "xb-axis"); axis.setAttribute("aria-hidden", "true");
    spec.layers.forEach((s, l) => { const a = h("span", null, s); a.dataset.l = l; axis.append(a); });
    grid.append(h("span", "xb-rl xb-none"), axis, h("span", "xb-rs xb-none"));
    const rows = ROWS.map((id, k) => {
      const lab = h("span", "xb-rl", (T.rows || "").split("|")[k] || id), strip = h("span", `xb-strip xb-${id}`), status = h("span", "xb-rs");
      for (const e of [lab, strip, status]) e.style.setProperty("--k", k + 1);       // on a narrow figure the status moves up beside the label
      strip.setAttribute("role", "img");
      const cells = spec.layers.map((_, l) => { const c = h("i"); c.dataset.l = l; strip.append(c); return c; });
      grid.append(lab, strip, status); return { id, lab, strip, status, cells };
    });
    grid.addEventListener("click", e => { const l = e.target.closest("[data-l]")?.dataset.l; if (l != null) setLayer(+l); });
    const under = h("div", "xb-under"), cosL = h("div"), lenL = h("div"); under.append(cosL, lenL); under.setAttribute("aria-live", "polite");
    const ck = h("div", "xb-ck"); ck.setAttribute("aria-hidden", "true");          // the cells, explained where they are seen (the strips carry the same in words)
    (T.cells || "").split("|").forEach((text, k) => { const w = h("span"), c = h("i", ["xb-kept", "xb-lost", "xb-kept xb-on"][k] || "", k === 1 ? "×" : ""); w.append(c, text.replace(/^× = /, "= ").replace(/^(filled|outlined) = /, "= ")); ck.append(w); });
    right.append(step, grid, ck, under);

    function render() {
      const i = st.image, pred = spec.sample.pred[i], cname = c => spec.classes[c];
      btns.forEach((b, k) => b.setAttribute("aria-pressed", String(opts[k][0] === st.sel)));
      sel.value = st.sel == null ? "" : String(st.sel);
      pic.replaceChildren(tile("sample", i, `CIFAR-10 test image ${spec.sample.test_id[i]}`));
      meta.replaceChildren(h("b", null, T.this || "this image"), h("span", null, (T.label || "true label: [label]").replace("[label]", cname(spec.sample.label[i]))), h("span", null, (T.answer || "network’s answer: [class]").replace("[class]", cname(pred))));
      startNote.style.visibility = st.sel === "start" ? "" : "hidden";          // its room is kept, so nothing below it moves
      nbT.textContent = (T.nbrs || "").replace("at layer [n]", `at ${isNaN(+spec.layers[layer]) ? `the ${spec.layers[layer]} layer` : lname(layer)}`);
      nb.replaceChildren(...Array.from({ length: K }, (_, k) => {
        const p = nn(i, layer, k), same = probePred[p] === pred, w = h("span", "xb-nb" + (same ? " xb-same" : ""));
        w.append(tile("probe", p, `Map image ${k + 1}: the network says ${cname(probePred[p])}${same ? ", this image’s answer" : ""}`));
        if (!k) w.append(h("em", null, "1"));
        return w;
      }));
      stepL.textContent = lname(layer); prev.disabled = layer === 0; next.disabled = layer === L - 1;
      axis.querySelectorAll("span").forEach((a, l) => a.classList.toggle("xb-on", l === layer));
      for (const row of rows) {
        const kept = spec.kept[row.id][i], to = l => row.id === "f" ? probePred[nn(i, l, 0)] : cls[row.id][i * L + l];
        row.cells.forEach((c, l) => { const ok = kept[l] === "1"; c.className = (ok ? "xb-kept" : "xb-lost") + (l === layer ? " xb-on" : ""); c.textContent = ok ? "" : "×"; });
        const ok = kept[layer] === "1";
        row.status.textContent = (ok ? T.keeps || "keeps the answer ([class])" : T.changes || "changes it to [class]").replace("[class]", cname(to(layer)));
        row.status.classList.toggle("xb-changed", !ok);
        row.strip.setAttribute("aria-label", `${row.lab.textContent}: keeps the answer at ${[...kept].filter(c => c === "1").length} of ${L} layers; at ${lname(layer)} it ${row.status.textContent}`);
      }
      cosL.textContent = (T.cos || "direction match [cos]").replace("[cos]", spec.cos_a[i][layer]);
      lenL.textContent = (T.len || "length of the average as it comes: [ratio] × this image’s").replace("[ratio]", spec.len_a[i][layer]);
    }
    function choose(sel, i) { st.sel = sel; st.image = i; render(); }
    function setLayer(l, tell = true) {
      l = Math.max(0, Math.min(L - 1, l)); if (l === layer) return;
      layer = l; try { sessionStorage.setItem(KEY, String(l)); } catch (e) { /* as above */ }
      render(); if (tell) chart?.setAt(l);
    }
    fig.addEventListener("keydown", e => {
      if (e.target.closest("select") || (e.key !== "ArrowLeft" && e.key !== "ArrowRight")) return;
      e.preventDefault(); setLayer(layer + (e.key === "ArrowRight" ? 1 : -1));
    });
    // below 800 px the image and its neighbours sit above the rows; below 640 px each row's label sits above its strip; below 360 px the chips give way to a select
    const fit = () => { fig.classList.toggle("xb-tiny", root.clientWidth < 360); fig.classList.toggle("xb-narrow", root.clientWidth < 640); fig.classList.toggle("xb-stack", root.clientWidth < 800); }; fit(); new ResizeObserver(fit).observe(root);
    render();

    // the chart above: it tells this figure of a layer chosen there, and is told of one chosen here
    const cf = fig.closest(".x-slide")?.querySelector("figure.x-chart");
    if (cf) { cf.dataset.rendered = "1"; chart = await chartMount(cf); if (chart) { chart.onCommit = l => setLayer(l, false); if (chart.at != null && chart.at !== layer) setLayer(chart.at, false); } }   // a layer already chosen on the chart wins
  } catch (e) { console.error("x-back:", e); }
}
