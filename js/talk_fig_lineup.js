// Talk tab: slide t-lineup. "lineup-resid": per-layer residual of each network against the reference (ResNet-20),
// drawn under the player on the same slide. Numbers: assets/primer/views/depth-modes.json, written by
// site/primer/export_views.py from the embedding viewer: nets[].dis[a] is the residual restricted to reference site a
// (same loop as nets[].resid, site/js/embedding.js "disagreement with the reference"). The x axis is aligned with the
// player's slider ticks; a cursor follows the player's layer through its opt-in "pf-depth" event (data-emit-depth).
// The module also decorates the player's panel titles (primer.js draws them; it is not edited here): each network gets
// its colour (underline at its name, its line in the chart) and a small network glyph from talk_fig_common.js stream().

import { s, stream } from "./talk_fig_common.js";
const tx = (x, y, cls, str, anchor = "start") => s("text", { x, y, class: cls, "text-anchor": anchor }, str);
// one colour per network; the blocks of the glyph stay grey. Reference: the foreground colour (it has no line).
const NETS = {
  r20s0: { name: "ResNet-20", blocks: 9, res: true, col: "var(--fg)" },
  r32s0: { name: "ResNet-32", blocks: 15, res: true, col: "var(--lu-net-1)" },
  r56s0: { name: "ResNet-56", blocks: 27, res: true, col: "var(--lu-net-2)" },
  v16s0: { name: "VGG-16 (no skip connections)", blocks: 13, res: false, col: "var(--lu-net-3)" },
};
const SITE = n => n === "stem" || n === "pool" || n === "logits" ? n : n.replace(/^b/, "");

// the glyph of network `id`: a residual stream with grey blocks, or for VGG the blocks in series with no bypass
function glyph(id) {
  const n = NETS[id], VW = 300, VH = 46, svg = s("svg", { viewBox: `0 0 ${VW} ${VH}`, class: "lu-glyph", "aria-hidden": "true" });
  const mid = `lu-ar-${id}`, w = VW - 14, gap = w / (n.blocks + 1);
  svg.append(s("defs", {}, s("marker", { id: mid, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 5, markerHeight: 5, orient: "auto-start-reverse" }, s("path", { d: "M0,0 L10,5 L0,10 z", fill: n.col }))));
  const r = stream(svg, { x: 2, y: n.res ? 38 : 24, w, blocks: n.blocks, bw: Math.min(gap * 0.6, 18), bh: n.res ? 17 : 22, id: mid, residual: n.res });
  r.g.querySelector(".tg-stream").style.stroke = n.col;
  return svg;
}

// panel titles: name with a colour underline, the glyph, and "residual stream" / "no residual stream"
function decorate(player, meta) {
  const body = player.querySelector(".pfig-body");
  const put = () => body.querySelectorAll(".pf-panel").forEach((p, k) => {
    const h = p.querySelector(".pf-ptitle"), id = meta.nets[k]?.id, n = NETS[id];
    if (!h || !n || h.dataset.lu) return;
    h.dataset.lu = "1";
    const b = h.querySelector("b"), res = h.querySelector(".pf-psub");
    if (b) { b.textContent = n.name; b.classList.add("lu-name"); b.style.setProperty("--lu-col", n.col); const gw = document.createElement("span"); gw.className = "lu-gwrap"; gw.append(glyph(id)); b.after(gw); }
    if (res) { res.textContent = (n.res ? "residual stream" : "no residual stream") + (id === meta.ref ? " · reference" : ""); res.classList.add("lu-kind"); }
  });
  new MutationObserver(put).observe(body, { childList: true, subtree: true }); put();
}

async function lineupResid(body, figure) {
  const meta = await fetch("assets/primer/views/depth-modes.json").then(r => r.json());
  const ref = meta.nets.find(n => n.id === meta.ref), others = meta.nets.filter(n => n.id !== meta.ref && n.dis.length);
  const La = meta.sites.length, sec = figure.closest("section"), player = sec?.querySelector('.pfig[data-fig="player"]');
  let depth = La - 3, geo = null;
  if (player) decorate(player, meta);
  const col = n => NETS[n.id]?.col ?? "var(--fg)", short = n => n.id === "v16s0" ? "VGG-16" : NETS[n.id]?.name ?? n.label.split(" ·")[0];
  const svg = s("svg", { class: "lr-svg", role: "img",
    "aria-label": `Line plot of the residual against ${ref.label} at each of its ${La} layers: ` +
      others.map(n => `${n.label}, overall ${n.resid.toFixed(2)}`).join("; ") + "." });
  body.replaceChildren(svg);
  const H = 190, top = 28, bot = 136;
  const ymax = Math.ceil(Math.max(...others.flatMap(n => n.dis)) * 10) / 10;
  const Y = v => bot - (bot - top) * v / ymax;
  function draw() {
    const W = body.clientWidth; if (!W) return;
    // x of reference site a: the player's tick positions if the player is drawn, else a plain layout
    const ticks = player?.querySelector(".pf-ticks"), r0 = body.getBoundingClientRect();
    let x0 = 112, x1 = W - 20;
    if (ticks && ticks.clientWidth) { const r = ticks.getBoundingClientRect(); x0 = r.left - r0.left; x1 = r.right - r0.left; }
    const X = a => x0 + (x1 - x0) * a / (La - 1);
    geo = { X };
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("width", W); svg.setAttribute("height", H);
    svg.replaceChildren();
    for (let v = 0; v <= ymax + 1e-9; v += 0.2) {
      svg.append(s("line", { x1: x0, x2: x1, y1: Y(v), y2: Y(v), class: v ? "lr-grid" : "lr-zero" }),
        tx(x0 - 10, Y(v) + 6, "lr-tick", v.toFixed(1), "end"));
    }
    svg.append(tx(10, 18, "lr-axt", "difference from ResNet-20  (0 = identical)"));
    meta.sites.forEach((n, a) => svg.append(s("line", { x1: X(a), x2: X(a), y1: bot, y2: bot + 6, class: "lr-grid" })));
    svg.append(s("line", { x1, x2: x1, y1: bot, y2: bot, class: "lr-zero" }), tx((x0 + x1) / 2, bot + 36, "lr-axt", "depth: input → output", "middle"));
    // lines, labelled at the right end, labels spread so they do not overlap
    const ends = others.map((n, j) => ({ n, j, actualY: Y(n.dis[La - 1]), y: Y(n.dis[La - 1]) })).sort((p, q) => p.y - q.y);
    for (let k = 1; k < ends.length; k++) ends[k].y = Math.max(ends[k].y, ends[k - 1].y + 27);
    others.forEach((n, j) => {
      svg.append(s("path", { d: n.dis.map((v, a) => `${a ? "L" : "M"}${X(a).toFixed(1)},${Y(v).toFixed(1)}`).join(""), class: "lr-line", style: `stroke: ${col(n)}` }));
    });
    for (const e of ends) {
      if (Math.abs(e.y - e.actualY) > 4) svg.append(s("line", { x1: x1 + 1, x2: x1 + 7, y1: e.actualY, y2: e.y, class: "lr-leader", style: `stroke: ${col(e.n)}` }));
      const lab = tx(x1 + 10, e.y + 7, "lr-lab", short(e.n)); lab.style.fill = col(e.n);
      svg.append(lab);
    }
    svg.append(s("g", { class: "lr-cur" }));
    cursor();
  }
  function cursor() {
    const g = svg.querySelector(".lr-cur"); if (!g || !geo) return;
    const a = Math.max(0, Math.min(La - 1, depth)), i = Math.min(La - 2, Math.floor(a)), t = a - i, x = geo.X(a);
    g.replaceChildren(s("line", { x1: x, x2: x, y1: top - 6, y2: bot, class: "lr-cline" }),
      ...others.map((n, j) => s("circle", { cx: x, cy: Y(n.dis[i] + (n.dis[i + 1] - n.dis[i]) * t), r: 6, class: "lr-dot", style: `fill: ${col(n)}` })));
  }
  if (player) {
    player.addEventListener("pf-depth", e => { depth = e.detail.depth; cursor(); });
    const rng = player.querySelector(".pf-range"); if (rng) depth = +rng.value;
    new ResizeObserver(draw).observe(player);
  }
  new ResizeObserver(draw).observe(body);
  draw();
}

export const LINEUP = { "lineup-resid": lineupResid };
