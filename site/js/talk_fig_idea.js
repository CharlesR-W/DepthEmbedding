// Talk tab: the two idea figures. Network glyph on top, the activation point cloud of every probe image hanging under
// three layers (2-D PCA of ResNet-20 seed 0, assets/primer/views/depth-pca), image i ringed in accent and joined to its
// nearest neighbours. Neighbour lists and counts are the real ones (assets/talk/idea-nbrs.json: 15 nearest neighbours
// by cosine distance of centred activations in the full activation space, ResNet-20s on CIFAR-10, seeds 0 and 1).
// Network B's cloud is network A's PCA cloud turned and mirrored (no PCA of seed 1 is exported); its links and the
// shared counts are seed 1's real neighbour lists.

import { s, tx, stream, cls, marker } from "./talk_fig_common.js";

const QUERY = 305;                         // white dog on grass: grass-coloured birds and deer at the stem, dogs at block 9
const TAPS = [{ key: "stem", k: 0, name: "stem" }, { key: "b6", k: 6, name: "block 6" }, { key: "b9", k: 9, name: "block 9" }];
const W = 1520;

let data = null;
const load = () => data ??= (async () => {
  const gunzip = async url => { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); return new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer(); };
  const json = url => fetch(url).then(r => { if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); return r.json(); });
  const [d, vm, vb, lab, sprite] = await Promise.all([
    json("assets/talk/idea-nbrs.json"), json("assets/primer/views/depth-pca.json"), gunzip("assets/primer/views/depth-pca.bin.gz"),
    fetch("d/labels.bin").then(r => { if (!r.ok) throw new Error(`d/labels.bin: HTTP ${r.status}`); return r.arrayBuffer(); }),
    new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = () => rej(new Error("d/sprite.webp")); im.src = "d/sprite.webp"; }),
  ]);
  const N = vm.n, La = vm.sites.length, P = new Int16Array(vb), labels = new Uint8Array(lab);
  // 2-D positions of all images at a site of r20s0 (net 0), scaled so the 98th-percentile radius is 1
  const cloud = key => {
    const a = vm.sites.indexOf(key), o = a * N * 2, xy = new Float32Array(N * 2), r = [];
    for (let i = 0; i < N * 2; i++) xy[i] = P[o + i];
    for (let i = 0; i < N; i++) r.push(Math.hypot(xy[2 * i], xy[2 * i + 1]));
    r.sort((x, y) => x - y); const R = r[Math.floor(0.98 * (N - 1))] || 1;
    for (let i = 0; i < N * 2; i++) xy[i] /= R;
    return xy;
  };
  const c = sprite.naturalWidth / d.sprite_cols, cv = document.createElement("canvas"), g = cv.getContext("2d"), urls = new Map();
  cv.width = cv.height = c;
  const url = i => { if (!urls.has(i)) { g.clearRect(0, 0, c, c); g.drawImage(sprite, (i % d.sprite_cols) * c, Math.floor(i / d.sprite_cols) * c, c, c, 0, 0, c, c); urls.set(i, cv.toDataURL()); } return urls.get(i); };
  return { d, cloud, labels, N, url };
})();

const thumb = (D, i, x, y, S) => s("image", { href: D.url(i), x, y, width: S, height: S, class: "ti-px" });
function fail(body, err) { console.error("talk figure:", err); body.textContent = `figure failed to load: ${err.message}`; }

// One square panel of side P centred at (cx, top+P/2): every image as a faint dot (colour = class), image i ringed in
// accent, lines from i to each neighbour in `nbrs` (accent if hot(j), else muted), neighbour dots drawn full size.
// rot = [angle, mirror] turns the layout (network B); zoom > 1 magnifies about image i.
let clipN = 0;
function panel(svg, D, xy, cx, top, P, nbrs, hot, rot = [0, 1], zoom = 1) {
  const [th, mir] = rot, C = Math.cos(th), S = Math.sin(th), half = (P / 2 - 10) * zoom, cy = top + P / 2;
  const ox = zoom > 1 ? xy[2 * QUERY] : 0, oy = zoom > 1 ? xy[2 * QUERY + 1] : 0;
  const pos = i => { const x = (xy[2 * i] - ox) * mir, y = -(xy[2 * i + 1] - oy); return [cx + (C * x - S * y) * half, cy + (S * x + C * y) * half]; };
  const id = `ti-clip-${clipN++}`;
  svg.append(s("defs", {}, s("clipPath", { id }, s("rect", { x: cx - P / 2, y: top, width: P, height: P }))));
  const g = s("g", { "clip-path": `url(#${id})` });
  g.append(s("rect", { x: cx - P / 2, y: top, width: P, height: P, rx: 6, class: "ti-panel" }));
  const r0 = zoom > 1 ? 2.1 : P > 260 ? 2.1 : 1.7;
  for (let i = 0; i < D.N; i++) { const [x, y] = pos(i); g.append(s("circle", { cx: x.toFixed(1), cy: y.toFixed(1), r: r0, fill: cls(D.labels[i]), class: "ti-dot" })); }
  const [qx, qy] = pos(QUERY);
  nbrs.forEach(j => { const [x, y] = pos(j); g.append(s("path", { d: `M${qx},${qy} L${x},${y}`, class: hot(j) ? "ti-link ti-hot" : "ti-link" })); });
  nbrs.forEach(j => { const [x, y] = pos(j); g.append(s("circle", { cx: x, cy: y, r: P > 260 ? 6.5 : 5.5, fill: cls(D.labels[j]), class: "ti-nb" })); });
  g.append(s("circle", { cx: qx, cy: qy, r: 6, fill: cls(D.labels[QUERY]), class: "ti-nb" }), s("circle", { cx: qx, cy: qy, r: 12, class: "ti-q" }));
  svg.append(g);
}
// a light accent funnel from the read dot (x0, y0) to the panel edge at height y1
const cone = (svg, x0, y0, cx, y1, P) => svg.append(s("path", { d: `M${x0},${y0} L${cx - P / 2},${y1} L${cx + P / 2},${y1} Z`, class: "ti-cone" }));
const plural = (n, one, many) => n === 1 ? `1 ${one}` : `${n} ${many}`;

// ------------------------------------------------------------------ slide: idea 1, one network
async function ideaReal(body) {
  let D; try { D = await load(); } catch (e) { return fail(body, e); }
  const { d } = D, q = d.candidates[String(QUERY)], cname = q.class, k = d.classes.indexOf(cname);
  const P = 318, PY = 222, cols = [320, 880, 1350], H = 724;
  const counts = TAPS.map(t => q.sites[t.key].s0.labels.filter(l => l === k).length);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "ti-svg", role: "img", "aria-label": `A CIFAR-10 image i of a ${cname}, the activations of all probe images in a ResNet-20 at the ${TAPS.map(t => t.name).join(", ")}, and i's nearest neighbours: ${counts.join(", ")} of 15 are ${cname}s.` });

  // network: image i enters a residual stream with 9 blocks; read at the stem, block 6 and block 9
  const QS = 132, sy = 104;
  const net = stream(svg, { x: 8 + QS + 6, y: sy, w: 1340, blocks: 9, bh: 30, read: TAPS.map(t => t.k), id: "ti-ar1" });
  svg.append(thumb(D, QUERY, 8, sy - QS / 2, QS), s("rect", { x: 8, y: sy - QS / 2, width: QS, height: QS, class: "ti-qbox" }));
  const lab = tx(8, sy + QS / 2 + 34, "ti-h", "image i ", "start"); lab.append(s("tspan", { fill: cls(k) }, `(${cname})`)); svg.append(lab);

  TAPS.forEach((t, c) => {
    const nb = q.sites[t.key].s0, cx = cols[c];
    cone(svg, net.site(t.k), sy + 9, cx, PY, P);
    svg.append(tx(cx, PY - 14, "ti-h ti-acc", t.name, "middle"));
    panel(svg, D, D.cloud(t.key), cx, PY, P, nb.ids, () => false);
    const n = counts[c], e = tx(cx, PY + P + 36, "ti-n", "", "middle");
    e.append(s("tspan", { class: "ti-b" }, `${n} of its 15 neighbours`), ` ${n === 1 ? "is a" : "are"} `, s("tspan", { fill: cls(k), class: "ti-b" }, n === 1 ? cname : `${cname}s`));
    svg.append(e);
    const T = 56, G = 9, x0 = cx - (5 * T + 4 * G) / 2, ty = PY + P + 56;
    nb.ids.slice(0, 5).forEach((i, j) => {
      svg.append(thumb(D, i, x0 + j * (T + G), ty, T), s("rect", { x: x0 + j * (T + G), y: ty + T + 3, width: T, height: 5, rx: 2, fill: cls(nb.labels[j]) }));
    });
  });
  svg.append(tx(cols[0] - P / 2, H - 4, "ti-t", "Dots: all 2,000 test images at that layer, 2-D PCA (colour = class). Lines: image i to its nearest neighbours in activation space. Below: the 5 nearest.", "start"));
  body.replaceChildren(svg);
}

// ------------------------------------------------------------------ slide: idea 2, two networks on the same images
async function twoNetsReal(body) {
  let D; try { D = await load(); } catch (e) { return fail(body, e); }
  const { d } = D, q = d.candidates[String(QUERY)];
  const P = 214, cols = [330, 870, 1300], H = 776, yA = 78, yB = 676, PA = yA + 54, PB = yB - 54 - P;
  const ROT = [[2.3, -1], [3.6, -1], [1.2, -1]], ZOOM = 2.2;
  const shared = TAPS.map(t => q.sites[t.key].shared_ids.length);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "ti-svg", role: "img", "aria-label": `The same image i in two ResNet-20s trained from different seeds, A and B, at the ${TAPS.map(t => t.name).join(", ")}; ${shared.join(", ")} of i's 15 nearest neighbours are the same in both networks.` });

  const netA = stream(svg, { x: 206, y: yA, w: 1150, blocks: 9, bh: 28, read: TAPS.map(t => t.k), id: "ti-ar2" });
  // network B: the same glyph mirrored, blocks below the stream
  const gB = s("g", { transform: `translate(0 ${2 * yB}) scale(1 -1)` }); svg.append(gB);
  const netB = stream(gB, { x: 206, y: yB, w: 1150, blocks: 9, bh: 28, read: TAPS.map(t => t.k), id: "ti-ar3" });
  svg.append(tx(196, yA - 14, "ti-h", "network A", "end"), tx(196, yB + 32, "ti-h", "network B", "end"));

  const QS = 128, qy = (yA + yB) / 2 - QS / 2;
  svg.append(thumb(D, QUERY, 8, qy, QS), s("rect", { x: 8, y: qy, width: QS, height: QS, class: "ti-qbox" }));
  svg.append(tx(8 + QS / 2, qy + QS + 32, "ti-h", "image i", "middle"));
  svg.append(s("path", { d: `M${8 + QS / 2},${qy - 8} V${yA} H${200}`, class: "ti-ptr" }), s("path", { d: `M${8 + QS / 2},${qy + QS + 44} V${yB} H${200}`, class: "ti-ptr" }));

  TAPS.forEach((t, c) => {
    const st = q.sites[t.key], sh = new Set(st.shared_ids), cx = cols[c], xy = D.cloud(t.key);
    cone(svg, netA.site(t.k), yA + 9, cx, PA, P);
    cone(svg, netB.site(t.k), yB - 9, cx, PB + P, P);
    panel(svg, D, xy, cx, PA, P, st.s0.ids, j => sh.has(j), [0, 1], ZOOM);
    panel(svg, D, xy, cx, PB, P, st.s1.ids, j => sh.has(j), ROT[c], ZOOM);
    svg.append(tx(cx, PA - 12, "ti-h ti-acc", t.name, "middle"));
    const e = tx(cx, (PA + P + PB) / 2 + 9, "ti-n", "", "middle");
    e.append(s("tspan", { class: "ti-b ti-acc" }, `${shared[c]} of 15`), " neighbours in both");
    svg.append(e);
  });
  svg.append(tx(cols[0] - P / 2, H - 4, "ti-t", "Two ResNet-20s trained from different random seeds. Each panel: the neighbourhood of image i (colour = class). Orange lines: neighbours of i in both networks.", "start"));
  body.replaceChildren(svg);
}

export const IDEA = { "idea-real": ideaReal, "two-nets-real": twoNetsReal };
