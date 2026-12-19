// Talk tab: slide t-graph (supra-Laplacian). Left: three consecutive layer graphs drawn as planes, joined by links
// from each image to itself at the next layer (one graph on (image, layer) pairs). Right: a paired animation over
// the layers, (a) the k-NN graph at layer l on fixed node positions (edge shade = weight), (b) the same images at
// their supra-Laplacian embedding coordinates 1 and 2 at layer l, with the paths of three images.
// Data: assets/talk/supra-anim.json (site/primer/supra_anim.py): ResNet-20 seed 0, 150 of the 2,000 CIFAR-10 probe
// images (5 classes x 30), real activations; embedding coordinates from the primer view depth-modes.
import { s, tx, stream, cls } from "./talk_fig_common.js";

const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const NAME = { stem: "stem", pool: "pool", logits: "logits" };
const siteName = x => NAME[x] ?? x.replace(/^b(\d+)$/, "block $1");
const smooth = f => f * f * (3 - 2 * f);
const SEG = 0.95, HOLD = 1.8;                         // seconds per layer step, pause at the last layer

async function supraAnim(body, figure) {
  const D = await fetch("assets/talk/supra-anim.json").then(r => { if (!r.ok) throw new Error(`supra-anim.json: HTTP ${r.status}`); return r.json(); });
  const L = D.sites.length, n = D.n, E = D.edges, tracked = new Set(D.track);
  const W = 1488, H = 492;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "tsu-svg", role: "img",
    "aria-label": "Left: three layer graphs on the same images, joined by links from each image to itself at the next layer. Right: an animation over the layers of ResNet-20: the nearest-neighbour graph at each layer on fixed node positions, and the same images at their embedding coordinates 1 and 2." });
  body.replaceChildren(svg);

  // ---------------------------------------------------------------- left: the layers as one graph
  const show = ["b7", "b8", "b9"].map(x => D.sites.indexOf(x)), pw = 420, ph = 104, sk = 96, px0 = 8;
  const planeY = [382, 236, 90];                                                   // bottom = earlier layer
  const at = (u, v, y0) => [px0 + u * pw + (1 - v) * sk, y0 + v * ph];
  svg.append(s("line", { x1: 8, y1: 18, x2: 40, y2: 18, class: "tsu-e-key" }), tx(50, 25, "tsu-lab", "within a layer: nearest-neighbour graph"));
  svg.append(s("line", { x1: 24, y1: 36, x2: 24, y2: 58, class: "tsu-link" }), tx(50, 55, "tsu-lab tsu-acc", "between layers: the same image"));
  const linkImgs = [];                                                            // a few images per class get their links drawn
  for (const c of D.classes) { const m = [...Array(n).keys()].filter(i => D.lab[i] === c); for (let q = 0; q < 3; q++) linkImgs.push(m[Math.floor((q + 0.5) * m.length / 3)]); }
  show.forEach((a, p) => {
    const y0 = planeY[p];
    if (p > 0) {                                                                   // links from the plane below
      const g = s("g", { class: "tsu-links" });
      for (const i of linkImgs) { const [x1, y1] = at(D.xy[i][0], D.xy[i][1], planeY[p - 1]), [x2, y2] = at(D.xy[i][0], D.xy[i][1], y0); g.append(s("line", { x1, y1, x2, y2, class: "tsu-link" })); }
      svg.append(g);
    }
    const c = [at(0, 0, y0), at(1, 0, y0), at(1, 1, y0), at(0, 1, y0)];
    svg.append(s("path", { d: `M${c.map(q => q.join(",")).join(" L")} Z`, class: "tsu-plane" }));
    const g = s("g", {});
    E.forEach(([i, j], e) => { const w = D.w[a][e]; if (!w) return; const [x1, y1] = at(...D.xy[i], y0), [x2, y2] = at(...D.xy[j], y0); g.append(s("line", { x1, y1, x2, y2, class: "tsu-pe", "stroke-opacity": (0.25 + 0.6 * w / 100).toFixed(2) })); });
    for (let i = 0; i < n; i++) { const [x, y] = at(...D.xy[i], y0); g.append(s("circle", { cx: x, cy: y, r: linkImgs.includes(i) ? 3.6 : 2.6, fill: cls(D.lab[i]), class: linkImgs.includes(i) ? "tsu-pdot tsu-pk" : "tsu-pdot" })); }
    svg.append(g, tx(px0 + pw + sk + 12, y0 + ph / 2 + 8, "tsu-lab", siteName(D.sites[a])));
  });

  // ---------------------------------------------------------------- right: the network and the current layer
  const R = 356, gap = 44, pb = W - R, pa = pb - gap - R, R0 = pa - 26, top = 134, sy = 40;
  const net = stream(svg, { x: pa + 30, y: sy, w: 2 * R + gap - 40, blocks: 9, bh: 22, id: "tsu-ar" });
  const siteX = a => a <= 9 ? net.site(a) : net.site(9) + (a - 9) * 0.22 * (net.site(1) - net.site(0));
  const cur = s("circle", { cx: siteX(0), cy: sy, r: 8, class: "tg-read" }), curLab = tx(siteX(0), sy + 34, "tsu-cur", "", "middle");
  svg.append(cur, curLab);
  // play / pause
  const btn = s("g", { class: "tsu-btn", role: "button", tabindex: 0, "aria-label": "Play or pause" });
  const icon = s("path", { d: "", class: "tsu-icon" });
  btn.append(s("circle", { cx: R0 - 6, cy: sy, r: 20, class: "tsu-btn-c" }), icon);
  svg.append(btn);
  const setIcon = on => icon.setAttribute("d", on ? `M${R0 - 13},${sy - 9} h5 v18 h-5 Z M${R0 - 3},${sy - 9} h5 v18 h-5 Z` : `M${R0 - 12},${sy - 10} L${R0 + 4},${sy} L${R0 - 12},${sy + 10} Z`);

  // panel heads
  svg.append(tx(pa, top - 34, "tsu-h", "(a) graph at layer ℓ"), tx(pa, top - 10, "tsu-sub", `${n} of 2,000 images (colour = class)`));
  svg.append(tx(pb, top - 34, "tsu-h", "(b) embedding at layer ℓ"), tx(pb, top - 10, "tsu-sub", "axes: coordinates φ⁽¹⁾, φ⁽²⁾"));
  for (const x of [pa, pb]) svg.append(s("rect", { x, y: top, width: R, height: R, rx: 6, class: "tsu-box" }));

  // (a): fixed nodes, edges fade in and out with their weight
  const ax = i => pa + D.xy[i][0] * R, ay = i => top + D.xy[i][1] * R;
  const eg = s("g", {}), hg = s("g", {}), ng = s("g", {});
  const lines = E.map(([i, j]) => {
    const hot = tracked.has(i) || tracked.has(j), l = s("line", { x1: ax(i), y1: ay(i), x2: ax(j), y2: ay(j), class: hot ? "tsu-he" : "tsu-ae" });
    (hot ? hg : eg).append(l); return l;
  });
  for (let i = 0; i < n; i++) ng.append(s("circle", { cx: ax(i), cy: ay(i), r: tracked.has(i) ? 6 : 4.4, fill: cls(D.lab[i]), class: tracked.has(i) ? "tsu-dot tsu-ring" : "tsu-dot" }));
  svg.append(eg, hg, ng, tx(pa + 10, top + R - 10, "tsu-note", "edge shade = edge weight"));

  // (b): moving dots, three paths
  const bc = [pb + R / 2, top + R / 2], sc = R / 2 * 0.9;
  const clip = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const bx = v => clip(bc[0] + v * sc, pb + 6, pb + R - 6), by = v => clip(bc[1] - v * sc, top + 6, top + R - 6);
  svg.append(s("path", { d: `M${pb},${bc[1]} h${R} M${bc[0]},${top} v${R}`, class: "tsu-axis" }), tx(pb + R - 8, bc[1] - 8, "tsu-ax", "φ⁽¹⁾", "end"), tx(bc[0] + 8, top + 24, "tsu-ax", "φ⁽²⁾"));
  const trails = D.track.map(() => { const p = s("polyline", { points: "", class: "tsu-trail" }); svg.append(p); return p; });
  const dg = s("g", {}), dots = [];
  for (let i = 0; i < n; i++) if (!tracked.has(i)) { const c = s("circle", { r: 4.4, fill: cls(D.lab[i]), class: "tsu-dot" }); dg.append(c); dots[i] = c; }
  for (const i of D.track) { const c = s("circle", { r: 6, fill: cls(D.lab[i]), class: "tsu-dot tsu-ring" }); dg.append(c); dots[i] = c; }
  svg.append(dg);

  const pos = (i, d) => { const a = Math.min(L - 2, Math.floor(d)), f = d - a, p = D.emb[a][i], q = D.emb[a + 1][i]; return [p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f]; };
  let shown = -1;
  function draw(d) {
    const a = Math.min(L - 2, Math.floor(d)), f = d - a;
    lines.forEach((l, e) => { const w = (D.w[a][e] + (D.w[a + 1][e] - D.w[a][e]) * f) / 100; l.style.display = w < 0.02 ? "none" : ""; if (w >= 0.02) l.setAttribute("stroke-opacity", (0.08 + 0.62 * w).toFixed(3)); });
    for (let i = 0; i < n; i++) { const [x, y] = pos(i, d); dots[i].setAttribute("cx", bx(x).toFixed(1)); dots[i].setAttribute("cy", by(y).toFixed(1)); }
    D.track.forEach((i, t) => { const pts = []; for (let b = 0; b <= Math.floor(d); b++) pts.push(D.emb[b][i]); if (d % 1) pts.push(pos(i, d)); trails[t].setAttribute("points", pts.map(p => `${bx(p[0]).toFixed(1)},${by(p[1]).toFixed(1)}`).join(" ")); });
    const x = siteX(a) + (siteX(a + 1) - siteX(a)) * f;
    cur.setAttribute("cx", x); curLab.setAttribute("x", Math.min(x, pb + R - 40));
    const near = Math.round(d); if (near !== shown) { shown = near; curLab.textContent = siteName(D.sites[near]); }
  }

  // playback: eased steps between layers, a pause at the last layer, loop; plays while the figure is on screen
  let t = 0, playing = false, raf = 0, last = 0, userPaused = false, visible = false;
  const tEnd = (L - 1) * SEG, depthAt = t => { const u = Math.max(0, Math.min(t, tEnd)) / SEG, a = Math.floor(u); return Math.min(L - 1, a + smooth(u - a)); };
  const step = now => { if (!playing) return; const dt = Math.max(0, Math.min(0.1, (now - last) / 1000)); last = now; t += dt; if (t > tEnd + HOLD) t = 0; draw(depthAt(t)); raf = requestAnimationFrame(step); };
  const play = on => { if (on === playing) return; playing = on; setIcon(on); cancelAnimationFrame(raf); if (on) { last = performance.now(); raf = requestAnimationFrame(step); } };
  const toggle = () => { userPaused = playing; if (!playing && t >= tEnd) t = 0; play(!playing); };
  btn.addEventListener("click", toggle);
  btn.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); e.stopPropagation(); toggle(); } });
  new IntersectionObserver(es => { for (const e of es) { visible = e.isIntersecting; if (!visible) play(false); else if (!userPaused && !reduced()) play(true); } }, { threshold: 0.15 }).observe(figure);
  setIcon(false);
  if (reduced()) t = tEnd;
  draw(depthAt(t));
  figure.__supra = { set: d => { play(false); userPaused = true; draw(d); }, play: () => { userPaused = false; play(true); } };
}

export const SUPRA = { "supra-anim": supraAnim };
