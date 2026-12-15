s = open('cx/mock/d.html').read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (a[:60], s.count(a)); s = s.replace(a, b)
def cut(a, b, new):
    """replace from marker a (inclusive) to marker b (exclusive)"""
    global s
    i = s.index(a); j = s.index(b, i); s = s[:i] + new + s[j:]

# ---- css
rep(".wrap{width:1480px;", ".wrap{width:1520px;")
rep(".row1{display:grid;grid-template-columns:462px 626px 364px;", ".row1{display:grid;grid-template-columns:642px 1fr;")
rep(".row2{display:grid;grid-template-columns:574px 430px 448px;", ".row2{display:grid;grid-template-columns:626px 456px 1fr;")
rep("#sc{display:block;width:440px;height:440px;cursor:crosshair}", "#sc{display:block;width:620px;height:620px;cursor:crosshair}")
rep("#list{max-height:560px;overflow-y:auto;padding-right:4px}", "#list{padding-right:2px}")
rep(".thumbs{display:grid;grid-template-columns:repeat(8,38px);gap:3px}", ".thumbs{display:grid;gap:3px}.t8{grid-template-columns:repeat(8,46px)}.t14{grid-template-columns:repeat(10,72px)}")
rep(".thumbs div{width:38px;height:38px;border-radius:2px;", ".thumbs div{border-radius:2px;")
rep("margin-top:5px;width:326px}", "margin-top:5px;width:100%}")
rep("#err{", """.row3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px;margin-top:14px}
.slot{border:1.5px dashed var(--faint);border-radius:8px;padding:12px 14px;min-height:84px;color:var(--mute);font-size:12.5px}
.slot b{color:var(--fg);font-weight:600;display:block;margin-bottom:3px;font-size:13.5px}
.cgctl{display:flex;align-items:center;gap:9px;margin:2px 0 8px;color:var(--mute);font-size:12.5px}
.cgctl input{flex:1;accent-color:var(--accent)}
.cgctl button{background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:6px;height:26px;padding:0 9px;cursor:pointer;font:inherit}
.cgctl b{color:var(--fg);font-weight:600}
.cards{display:grid;grid-template-columns:1fr 1fr;gap:0 16px}
.cards .crow:nth-child(2){border-top:0}
.big .hd{display:flex;align-items:center;gap:8px;margin-bottom:2px}
.big .chip{width:14px;height:14px;border-radius:3px}
.big .nm{font-weight:600;font-size:15px}
.big .ct{color:var(--mute)}
.big .x{margin-left:auto;background:none;border:1px solid var(--line);color:var(--mute);border-radius:6px;cursor:pointer;padding:2px 8px;font:inherit;font-size:12px}
.big .t14{margin-top:8px}
.others{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.mini{display:flex;align-items:center;gap:6px;border:1px solid var(--line);border-radius:6px;padding:3px 8px 3px 4px;cursor:pointer;font-size:12px;color:var(--mute)}
.mini .thumbs{grid-template-columns:repeat(3,26px);gap:2px}
.mini i{width:9px;height:9px;border-radius:2px;display:inline-block}
#err{""")

# ---- html
rep("Each dot is one probe image at one layer. A cluster is a group of dots that the random walk rarely leaves.",
    "Coarse-graining: describe 2,000 images by a few clusters, then ask whether the network can tell the difference.")
rep("""      <div><span class="lab">Information:</span><span class="seg" id="info"><button data-v="chi2">χ²</button><button data-v="shannon">Shannon</button></span></div>\n""", "")
cut('  <div class="row1">', '  <div id="err">', """  <div class="row1">
    <div class="panel">
      <h3>The embedding, coarse-grained</h3>
      <p class="cap" id="capSc"></p>
      <div class="cgctl"><button id="cgplay">▶ coarse-grain</button><b>every image</b><input type="range" id="cgr" min="0" max="1" step="0.01"><b>clusters only</b></div>
      <canvas id="sc"></canvas>
      <div class="legend" id="clsLegend"></div>
    </div>
    <div class="panel">
      <h3 id="listTitle">Clusters at this layer</h3>
      <p class="cap" id="listCap" style="min-height:0"></p>
      <div id="list"></div>
      <div class="legend" id="clsLegend2"></div>
    </div>
  </div>

  <div class="row2">
    <div class="panel">
      <h3>Through depth</h3>
      <p class="cap">Top: the network's 12 layers. Below, one column per layer, split into its clusters. A ribbon is the images going from a cluster at one layer to a cluster at the next. Straight ribbons: the group stays together. Fanning ribbons: it is split up or regrouped.</p>
      <svg id="flow" width="604" height="470"></svg>
    </div>
    <div class="panel">
      <h3>Does the network care?</h3>
      <p class="cap">The test of a coarse-graining: replace each image's activation by the mean of its cluster and run the rest of the network. If the clusters are the right description, the prediction survives.</p>
      <svg id="cgc" width="434" height="318"></svg>
      <p class="note">Lower = the output moves less. Separate experiment with 32 clusters; median over images, mean of 2 seeds × 2 splits; stem, pool and logits not run. Up to b3 no grouping beats random groups; SLaTE clusters do no better than the others. The Coherent Modes line averages the walks of a layer and the two before it, not all 12.</p>
    </div>
    <div class="panel">
      <h3>How much detail?</h3>
      <p class="cap">Clusters that are merged first cost the least information. Slide the cut to choose how coarse the description is. Early / late in a name: the half of the network where the cluster has its images.</p>
      <svg id="dendro" width="372" height="340"></svg>
    </div>
  </div>

  <div class="row3">
    <div class="slot"><b>Information kept against number of clusters</b>χ² plot: being revised, goes here.</div>
    <div class="slot"><b>Information kept at each layer</b>χ² plot: being revised, goes here.</div>
    <div class="slot"><b>Planned, not run: patching with the clusters shown here</b>The same test for these 12 clusters, at every Detail setting and for each cluster alone; and patching the update F(h) in place of the activation h.</div>
  </div>
""")

# ---- js: state
rep("const S = { layer: 3, m: 12, src: 'slate', colour: 'cluster', info: 'chi2', pin: null, theme: null };",
    "const S = { layer: 3, m: 12, src: 'slate', colour: 'cluster', cg: 0, pin: null, theme: null };")
rep("  if (['chi2', 'shannon'].includes(h.get('info'))) S.info = h.get('info');\n", "  if (h.has('cg')) S.cg = Math.max(0, Math.min(1, +h.get('cg') || 0));\n")
rep("&colour=${S.colour}&info=${S.info}&pin=", "&colour=${S.colour}&cg=${S.cg}&pin=")
rep("const t = S.theme || (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark');", "const t = S.theme || 'dark';")
rep("seg('src', 'src'); seg('colour', 'colour'); seg('info', 'info');", "seg('src', 'src'); seg('colour', 'colour');")

# ---- js: scatter with cluster nodes
cut("// ---------- scatter", "// ---------- through depth", r"""// ---------- network glyph: one column of small nodes per layer
const NN = s => s === 'stem' ? 3 : s === 'pool' || s === 'logits' ? 2 : +s.slice(1) <= 3 ? 3 : +s.slice(1) <= 6 ? 4 : 5;
function netGlyph(parent, X, gy, hi) {
  const g = el('g', { 'pointer-events': 'none' }, parent);
  D.sites.forEach((s, l) => { if (l < L - 1) el('line', { x1: X(l) + 4, y1: gy, x2: X(l + 1) - 4, y2: gy, stroke: C.faint, 'stroke-width': 1 }, g); });
  D.sites.forEach((s, l) => { const n = NN(s), on = l === hi;
    for (let k = 0; k < n; k++) el('circle', { cx: X(l), cy: gy + (k - (n - 1) / 2) * 5.2, r: 1.9, fill: on ? C.accent : C.surface, stroke: on ? C.accent : C.mute, 'stroke-width': 1.1 }, g); });
}

// ---------- the embedding, with its clusters drawn as nodes; gDisp slides every image onto its cluster
const sc = $('sc'), SW = 620; let tDisp = S.layer, anim = null, pts = new Float32Array(N * 2), base = new Float32Array(N * 2), nodes = [], gDisp = 0;
const sprite = new Image(); sprite.src = '../../site/assets/talk/sets/sprite.png'; sprite.onload = () => drawScatter();
function animFrom(a, b) {
  const t0 = performance.now(), from = tDisp, dur = Math.min(700, 260 + 90 * Math.abs(b - from));
  anim = { from, to: b, t0, dur };
  const step = now => { if (!anim) return; const u = Math.min(1, (now - anim.t0) / anim.dur), e = u < .5 ? 2 * u * u : 1 - 2 * (1 - u) * (1 - u);
    tDisp = anim.from + (anim.to - anim.from) * e; drawScatter(); if (u < 1) requestAnimationFrame(step); else { anim = null; tDisp = b; drawScatter(); } };
  requestAnimationFrame(step);
}
function animCG(to) {
  const from = gDisp, t0 = performance.now(), dur = 300 + 1300 * Math.abs(to - from);
  const step = now => { const u = Math.min(1, (now - t0) / dur), e = u < .5 ? 2 * u * u : 1 - 2 * (1 - u) * (1 - u);
    gDisp = from + (to - from) * e; $('cgr').value = gDisp; drawScatter(); if (u < 1) requestAnimationFrame(step); else { S.cg = to; update(); } };
  requestAnimationFrame(step);
}
$('cgr').oninput = e => { S.cg = gDisp = +e.target.value; drawScatter(); writeHash(); $('cgplay').textContent = S.cg > .5 ? '◀ back to images' : '▶ coarse-grain'; };
$('cgplay').onclick = () => animCG(gDisp > .5 ? 0 : 1);
function drawScatter() {
  const dpr = devicePixelRatio || 1; if (sc.width !== SW * dpr) { sc.width = sc.height = SW * dpr; }
  const c = sc.getContext('2d'); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, SW, SW);
  c.strokeStyle = C.line; c.lineWidth = 1; c.strokeRect(0.5, 0.5, SW - 1, SW - 1);
  const a = Math.floor(tDisp), b = Math.min(L - 1, a + 1), f = tDisp - a, Rz = (1 - f) * R[a] + f * R[b], Sz = SW / 2 - 8, cx = SW / 2, cy = SW / 2;
  const cl = (v, lo, hi) => Math.max(lo, Math.min(hi, v)), A_ = assign(), l = S.layer, F = focus(), g_ = gDisp;
  // where each image sits in the embedding, and the middle of each cluster
  const sx = new Float64Array(12), sy = new Float64Array(12), cn = new Int32Array(12);
  for (let i = 0; i < N; i++) {
    const px = cl(cx + Sz * ((1 - f) * xy(a, i, 0) + f * xy(b, i, 0)) / Rz, 4, SW - 4), py = cl(cy - Sz * ((1 - f) * xy(a, i, 1) + f * xy(b, i, 1)) / Rz, 4, SW - 4);
    base[2 * i] = px; base[2 * i + 1] = py; const g = A_[l * N + i]; sx[g] += px; sy[g] += py; cn[g]++;
  }
  nodes = []; const nodeOf = {};
  for (let g = 0; g < 12; g++) if (cn[g]) { const n = { g, n: cn[g], x0: sx[g] / cn[g], y0: sy[g] / cn[g], r: 15 + 36 * Math.sqrt(cn[g] / N), rep: [], rd: [] }; n.x = n.x0; n.y = n.y0; nodes.push(n); nodeOf[g] = n; }
  // nodes pushed apart until they do not overlap (used at the coarse end of the slider)
  for (let it = 0; it < 80; it++) for (let p = 0; p < nodes.length; p++) for (let q = p + 1; q < nodes.length; q++) {
    const P = nodes[p], Q = nodes[q]; let dx = Q.x - P.x, dy = Q.y - P.y, d = Math.hypot(dx, dy) || .01; const need = P.r + Q.r + 34;
    if (d < need) { const s = (need - d) / 2 / d; P.x -= dx * s; P.y -= dy * s; Q.x += dx * s; Q.y += dy * s; }
    [P, Q].forEach(n => { n.x = cl(n.x, n.r + 5, SW - n.r - 5); n.y = cl(n.y, n.r + 5, SW - n.r - 18); });
  }
  nodes.forEach(n => { n.cx = n.x0 + (n.x - n.x0) * g_; n.cy = n.y0 + (n.y - n.y0) * g_; });
  // the four images nearest the middle of each cluster
  for (let i = 0; i < N; i++) { const n = nodeOf[A_[l * N + i]], d = (base[2 * i] - n.x0) ** 2 + (base[2 * i + 1] - n.y0) ** 2;
    let k = n.rd.length; while (k > 0 && n.rd[k - 1] > d) k--; if (k < 4) { n.rd.splice(k, 0, d); n.rep.splice(k, 0, i); if (n.rd.length > 4) { n.rd.pop(); n.rep.pop(); } } }
  // lines between clusters: how often one random-walk step crosses from one to the other
  if (g_ > 0.02) { const lp = lev().lump[S.src][l], ix = {}; lp.ids.forEach((id, k) => ix[id] = k); c.lineCap = 'round';
    for (let p = 0; p < nodes.length; p++) for (let q = p + 1; q < nodes.length; q++) {
      const P = nodes[p], Q = nodes[q], ka = ix[P.g], kb = ix[Q.g]; if (ka == null || kb == null) continue;
      const w = (lp.p[ka][kb] + lp.p[kb][ka]) / 2; if (w < 0.05) continue;
      const on = F == null || P.g === F || Q.g === F;
      c.globalAlpha = g_ * (on ? (F == null ? .45 : .9) : .08); c.strokeStyle = on && F != null ? C.accent : C.mute; c.lineWidth = 1 + 26 * w;
      c.beginPath(); c.moveTo(P.cx, P.cy); c.lineTo(Q.cx, Q.cy); c.stroke();
    } }
  // the images
  const rad = 2.9 - 1.2 * g_, paths = Array.from({ length: 13 }, () => new Path2D()), hi = Array.from({ length: 13 }, () => new Path2D());
  for (let i = 0; i < N; i++) { const g = A_[l * N + i], n = nodeOf[g], px = base[2 * i] + (n.cx - base[2 * i]) * g_, py = base[2 * i + 1] + (n.cy - base[2 * i + 1]) * g_;
    pts[2 * i] = px; pts[2 * i + 1] = py; const k = S.colour === 'class' ? CLS[i] : g, p = (F != null && g === F ? hi : paths)[k];
    p.moveTo(px + rad, py); p.arc(px, py, rad, 0, 6.2832); }
  const pal = S.colour === 'class' ? C.c : C.k, fade = 1 - .8 * g_;
  c.lineWidth = 1.4; c.globalAlpha = (F != null ? 0.13 : 0.85) * fade;
  paths.forEach((p, k) => { if (k < 12) { c.strokeStyle = pal[k] || C.mute; c.stroke(p); } });
  if (F != null) { c.globalAlpha = 0.95 * fade; c.lineWidth = 1.6; hi.forEach((p, k) => { if (k < 12) { c.strokeStyle = pal[k] || C.mute; c.stroke(p); } }); }
  // the clusters: a ring at the middle of each; it fills with the cluster's images as the slider moves
  nodes.forEach(n => { const on = F == null || n.g === F, al = on ? 1 : .3;
    if (g_ > 0.02) { c.globalAlpha = al * g_; c.fillStyle = C.surface; c.beginPath(); c.arc(n.cx, n.cy, n.r, 0, 6.2832); c.fill();
      if (sprite.complete && sprite.naturalWidth) { c.save(); c.beginPath(); c.arc(n.cx, n.cy, n.r - 2, 0, 6.2832); c.clip(); const t = n.r - 2;
        n.rep.forEach((im, q) => c.drawImage(sprite, (im % 50) * 32, Math.floor(im / 50) * 32, 32, 32, n.cx - t + (q % 2) * t, n.cy - t + Math.floor(q / 2) * t, t, t)); c.restore(); } }
    c.beginPath(); c.arc(n.cx, n.cy, n.r, 0, 6.2832); c.globalAlpha = al * .55 * (1 - g_); c.strokeStyle = C.surface; c.lineWidth = 7; c.stroke();
    c.globalAlpha = al * (.85 + .15 * g_); c.strokeStyle = C.k[n.g]; c.lineWidth = n.g === F ? 4.5 : 3; c.stroke();
    if (g_ > .5) { c.globalAlpha = al * (g_ - .5) * 2; c.fillStyle = n.g === F ? C.fg : C.mute; c.font = '11px system-ui,sans-serif'; c.textAlign = 'center'; c.fillText(n.n + ' images', n.cx, n.cy + n.r + 13); } });
  // the selected cluster: share of its random-walk steps that go to each other cluster
  if (F != null && nodeOf[F] && g_ > .6) { const lp = lev().lump[S.src][l], k = lp.ids.indexOf(F), P = nodeOf[F]; c.font = '600 11.5px system-ui,sans-serif'; c.textAlign = 'center';
    if (k >= 0) nodes.forEach(Q => { const kb = lp.ids.indexOf(Q.g); if (kb < 0) return; const p = lp.p[k][kb]; if (Q !== P && p < 0.05) return;
      const tx = Q === P ? P.cx : P.cx + (Q.cx - P.cx) * .62, ty = Q === P ? P.cy + P.r + 28 : P.cy + (Q.cy - P.cy) * .62, s = (Q === P ? 'stays ' : '') + Math.round(100 * p) + '%', w = c.measureText(s).width + 8;
      c.globalAlpha = .9; c.fillStyle = C.surface; c.fillRect(tx - w / 2, ty - 11, w, 15); c.globalAlpha = 1; c.fillStyle = C.accent; c.fillText(s, tx, ty); }); }
  c.globalAlpha = 1;
}
const tip = $('tip');
sc.onmousemove = e => {
  const r = sc.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; let g = null, best = -1, bd = 64;
  if (gDisp > .25) nodes.forEach(n => { if (Math.hypot(x - n.cx, y - n.cy) < n.r) g = n.g; });
  if (g == null && gDisp < .8) { for (let i = 0; i < N; i++) { const d = (pts[2 * i] - x) ** 2 + (pts[2 * i + 1] - y) ** 2; if (d < bd) { bd = d; best = i; } } if (best >= 0) g = assign()[S.layer * N + best]; }
  if (g == null) { tip.style.display = 'none'; if (hover != null) { hover = null; refreshFocus(); } return; }
  const mem = layerClusters(S.layer).get(g);
  tip.innerHTML = (best >= 0 ? `<div class="im" style="background-position:${-(best % 50) * 64}px ${-Math.floor(best / 50) * 64}px"></div><div>${D.classes[CLS[best]]}</div>` : '') + `<div style="color:${C.k[g]}">${nameOf(g, mem)}</div><div>${mem.length} images</div>`;
  tip.style.display = 'block'; tip.style.left = (e.clientX + 14) + 'px'; tip.style.top = (e.clientY + 10) + 'px';
  if (hover !== g) { hover = g; refreshFocus(); }
};
sc.onmouseleave = () => { tip.style.display = 'none'; if (hover != null) { hover = null; refreshFocus(); } };
sc.onclick = () => { if (hover != null) togglePin(hover); };

""")

# ---- js: river glyph
cut("  // network glyph: a stream with one marker per site", "  // cursor", """  const gy = 26; netGlyph(flow, X, gy, S.layer);
  D.sites.forEach((s, l) => { const on = l === S.layer, g = el('g', { style: 'cursor:pointer' }, flow); g.onclick = () => setLayer(l);
    el('rect', { x: X(l) - FDX / 2, y: 0, width: FDX, height: 64, fill: 'transparent' }, g);
    txt(g, X(l), 56, s, { 'text-anchor': 'middle', style: on ? `fill:${C.accent};font-weight:600` : '' }); });
""")

# ---- js: images
cut("// ---------- clusters at this layer", "function refreshList()", r"""// ---------- images: a few per cluster, or many for the selected cluster
let listKey = '';
const thumb = (i, px) => { const d = document.createElement('div'); d.style.cssText = `width:${px}px;height:${px}px;background-size:${px * 50}px auto;background-position:${-(i % 50) * px}px ${-Math.floor(i / 50) * px}px`; d.title = D.classes[CLS[i]]; return d; };
function nearOrder(l, ms) { let mx = 0, my = 0; ms.forEach(i => { mx += xy(l, i, 0); my += xy(l, i, 1); }); mx /= ms.length; my /= ms.length;
  return [...ms].sort((p, q) => ((xy(l, p, 0) - mx) ** 2 + (xy(l, p, 1) - my) ** 2) - ((xy(l, q, 0) - mx) ** 2 + (xy(l, q, 1) - my) ** 2)); }
function classBar(ms) { const cnt = new Array(10).fill(0); ms.forEach(i => cnt[CLS[i]]++); const bar = document.createElement('div'); bar.className = 'cbar';
  bar.title = cnt.map((c, k) => [c, k]).filter(x => x[0]).sort((p, q) => q[0] - p[0]).map(([c, k]) => `${D.classes[k]} ${Math.round(100 * c / ms.length)}%`).join(', ');
  cnt.forEach((c, k) => { if (c) { const s = document.createElement('div'); s.style.cssText = `width:${100 * c / ms.length}%;background:${C.c[k]}`; bar.append(s); } }); return bar; }
function drawList() {
  const key = [S.layer, S.m, S.src, S.pin, document.documentElement.dataset.theme].join();
  if (key === listKey) { refreshList(); return; } listKey = key;
  const l = S.layer, mem = layerClusters(l), list = $('list'); list.replaceChildren();
  const sorted = [...mem].sort((p, q) => q[1].length - p[1].length), pinned = S.pin != null && mem.has(S.pin), MAXI = 40;
  if (pinned) {
    const ms = mem.get(S.pin), near = nearOrder(l, ms), nm = nameOf(S.pin, ms);
    $('listTitle').textContent = `Selected cluster at layer ${D.sites[l]}`;
    $('listCap').textContent = 'Images nearest the middle of the cluster first. Thin bar: share of each class.';
    const big = document.createElement('div'); big.className = 'big';
    big.innerHTML = `<div class="hd"><span class="chip" style="background:${C.k[S.pin]}"></span><span class="nm">${nm}</span><span class="ct">${ms.length} images${ms.length > MAXI ? `, ${MAXI} shown` : ''}</span><button class="x">show all clusters</button></div>`;
    big.querySelector('.x').onclick = () => togglePin(S.pin);
    const grid = document.createElement('div'); grid.className = 'thumbs t14'; near.slice(0, MAXI).forEach(i => grid.append(thumb(i, 72)));
    big.append(classBar(ms), grid); list.append(big);
    const others = document.createElement('div'); others.className = 'others';
    sorted.filter(([g]) => g !== S.pin).forEach(([g, m2]) => { const d = document.createElement('div'); d.className = 'mini'; d.dataset.g = g;
      const th = document.createElement('div'); th.className = 'thumbs'; nearOrder(l, m2).slice(0, 3).forEach(i => th.append(thumb(i, 26)));
      d.innerHTML = `<i style="background:${C.k[g]}"></i>`; d.append(th); d.insertAdjacentHTML('beforeend', `<span>${nameOf(g, m2)} · ${m2.length}</span>`);
      d.onclick = () => togglePin(g); others.append(d); });
    list.append(others);
  } else {
    $('listTitle').textContent = `Clusters at layer ${D.sites[l]}`;
    $('listCap').textContent = (S.pin != null ? 'The selected cluster has no images at this layer. ' : '') + 'The images nearest the middle of each cluster; thin bar: share of each class. Click a cluster to see more of its images.';
    const cards = document.createElement('div'); cards.className = 'cards';
    sorted.forEach(([g, ms]) => { const row = document.createElement('div'); row.className = 'crow'; row.dataset.g = g; const nm = nameOf(g, ms);
      row.innerHTML = `<div class="hd"><span class="chip" style="background:${C.k[g]}"></span><span class="nm" title="${nm}">${nm}</span><span class="ct">${ms.length} images</span></div>`;
      const th = document.createElement('div'); th.className = 'thumbs t8'; nearOrder(l, ms).slice(0, 8).forEach(i => th.append(thumb(i, 46)));
      row.append(th, classBar(ms)); row.onclick = () => togglePin(g);
      row.onmouseenter = () => { hover = g; refreshFocus(true); }; row.onmouseleave = () => { if (hover != null) { hover = null; refreshFocus(true); } };
      cards.append(row); });
    list.append(cards);
  }
  refreshList();
}
""")
rep("$('list').querySelectorAll('.crow').forEach(r => { r.classList.toggle('dim', F != null && +r.dataset.g !== F);", "$('list').querySelectorAll('.crow').forEach(r => { r.classList.toggle('dim', F != null && +r.dataset.g !== F && S.pin == null || false);")
rep("'information lost by the merge (log)'", "'χ² information lost by the merge (log)'")

# ---- js: drop the chi-squared charts, new patching panel
cut("// small chart: share kept against number of clusters", "// ---------- update everything", r"""// ---------- does the network care? (centroid patching, separate experiment)
function drawCG() {
  const s = $('cgc'); s.replaceChildren();
  const ls = G.layers, dx = 23, x0 = 58, x1 = x0 + dx * (ls.length - 1), y0 = 92, y1 = 262, X = k => x0 + dx * k, LO = Math.log10(.01), HI = Math.log10(40), Y = v => y1 - (y1 - y0) * (Math.log10(Math.max(.01, Math.min(40, v))) - LO) / (HI - LO);
  // the network; the selected layer's activation is replaced by the mean of its cluster
  const sx = l => x0 + dx * (l - 1), gy = 52, px = sx(S.layer), k = ls.indexOf(D.sites[S.layer]);
  netGlyph(s, sx, gy, S.layer);
  txt(s, Math.max(104, Math.min(300, px)), 12, 'activation → mean of its cluster', { 'text-anchor': 'middle', style: `fill:${C.accent};font-weight:600;font-size:11.5px` });
  el('path', { d: `M${px},18 V${gy - 19} m-3.5,-5 l3.5,5 l3.5,-5`, fill: 'none', stroke: C.accent, 'stroke-width': 1.3 }, s);
  txt(s, sx(L - 1) + 12, gy + 4, '→ output moves?', { style: `fill:${C.fg};font-size:11.5px` });
  el('line', { x1: x0, y1, x2: x1, y2: y1, class: 'ax' }, s); el('line', { x1: x0, y1: y0, x2: x0, y2: y1, class: 'ax' }, s);
  [.01, .1, 1, 10].forEach(v => { el('line', { x1: x0, y1: Y(v), x2: x1, y2: Y(v), stroke: C.line, 'stroke-dasharray': '2 3' }, s); txt(s, x0 - 5, Y(v) + 4, v === .01 ? '≤0.01' : v, { 'text-anchor': 'end' }); });
  ls.forEach((n, j) => txt(s, X(j), y1 + 14, n, { 'text-anchor': 'middle', style: n === D.sites[S.layer] ? `fill:${C.accent};font-weight:600` : '' }));
  txt(s, 0, 0, 'KL(original ‖ patched) at the logits, nats', { 'text-anchor': 'middle', transform: `translate(11,${(y0 + y1) / 2}) rotate(-90)` });
  if (k >= 0) el('line', { x1: X(k), y1: gy + 16, x2: X(k), y2: y1, stroke: C.accent, 'stroke-opacity': .5, 'stroke-width': 1.5 }, s);
  const ser = [['td_pairs', C.accent, 'SLaTE clusters', 2.4, ''], ['persite', C.alt, 'random-walk clusters of', 1.6, '', 'that layer alone'],
    ['avgwalk', '#c084fc', 'Coherent Modes clusters', 1.6, ''], ['sph', C.mute, 'raw-activation k-means', 1.6, ''], ['rand', C.faint, 'random groups', 1.6, '4 3']];
  const labs = [];
  ser.forEach(([key, col, name, w, dash, name2]) => {
    const v = G.methods[key].map(o => o.kl.mean);
    el('polyline', { points: v.map((y, j) => `${X(j)},${Y(y)}`).join(' '), fill: 'none', stroke: col, 'stroke-width': w, 'stroke-dasharray': dash }, s);
    if (k >= 0) el('circle', { cx: X(k), cy: Y(v[k]), r: 3.2, fill: col }, s);
    labs.push({ y: Y(v.at(-1)), col, name, name2 });
  });
  labs.sort((p, q) => p.y - q.y); let prev = -1e9;
  labs.forEach(l => { const h = l.name2 ? 26 : 14; l.ly = Math.max(l.y - 4, prev); prev = l.ly + h; });
  const over = prev - (y1 + 6); if (over > 0) labs.forEach(l => l.ly -= over);
  labs.forEach(l => { el('path', { d: `M${x1 + 2},${l.y} L${x1 + 12},${l.ly + 4} L${x1 + 16},${l.ly + 4}`, fill: 'none', stroke: l.col, 'stroke-width': 1 }, s);
    txt(s, x1 + 19, l.ly + 8, l.name, { style: `fill:${l.col === C.faint ? C.mute : l.col};font-weight:600` });
    if (l.name2) txt(s, x1 + 19, l.ly + 21, l.name2, { style: `fill:${l.col};font-weight:600` }); });
  const kl = key => { const v = G.methods[key][k].kl.mean; return v < .01 ? 'under 0.01' : v >= 10 ? v.toFixed(0) : v.toPrecision(2); };
  txt(s, x0 - 44, y1 + 40, k >= 0 ? `Patched at ${D.sites[S.layer]}: KL ${kl('td_pairs')} nats with SLaTE clusters, ${kl('rand')} with random groups.` : `Layer ${D.sites[S.layer]} was not run.`, { style: `fill:${C.fg};font-size:12.5px` });
}

""")

# ---- js: update
rep("  $('info').querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.v === S.info));\n", "")
rep("`${S.m} clusters over all layers · ${layerClusters(S.layer).size} at ${D.sites[S.layer]}`", "`${S.m} clusters in all · ${layerClusters(S.layer).size} at ${D.sites[S.layer]}`; gDisp = S.cg; $('cgr').value = S.cg; $('cgplay').textContent = S.cg > .5 ? '◀ back to images' : '▶ coarse-grain'")
rep("$('capSc').textContent = `The SLaTE embedding at layer ${D.sites[S.layer]}: the same picture as in the talk. Colour = ${S.colour === 'class' ? 'the class of each image' : S.src === 'slate' ? 'the cluster each image is in' : 'the raw-activation cluster each image is in'}.`;",
    "$('capSc').textContent = `The SLaTE embedding at layer ${D.sites[S.layer]}, as in the talk: one dot per image, a ring at the middle of each ${{ slate: '', raw: 'raw-activation ', cm: 'Coherent Modes ' }[S.src]}cluster.${S.src === 'cm' ? ' Coherent Modes: one grouping of the images from the walks of all 12 layers averaged, the same at every layer.' : ''} Slide to replace every image by its cluster. A line between two clusters: how often one random-walk step crosses between them.${focus() != null ? ' Orange numbers: where one step from the selected cluster lands.' : ''}`;")
rep("drawDendro(); drawKept(); drawInfo(); drawCG();", "drawDendro(); drawCG();")

# ---- third cluster source: Coherent Modes (one partition of the images for all layers)
def rall(a, b, n):
    global s
    assert s.count(a) == n, (a[:60], s.count(a), n); s = s.replace(a, b)
if '<button data-v="cm">' not in s:
    rep('<button data-v="raw">raw activations</button></span>', '<button data-v="raw">raw activations</button><button data-v="cm">Coherent Modes</button></span>')
rep("if (['slate', 'raw'].includes(h.get('src')))", "if (['slate', 'raw', 'cm'].includes(h.get('src')))")
rep("const leafPos = []; D.leaf.forEach((t, p) => leafPos[t] = p);",
    "const CM = dec(D.cm.lab), T = () => S.src === 'cm' ? D.cm : D, gmap = () => S.src === 'cm' ? lev().cmmap : lev().map;\n"
    "const LP = o => { const a = []; o.leaf.forEach((t, p) => a[t] = p); return a; }, LPs = [LP(D), LP(D.cm)], leafPos = () => LPs[+(S.src === 'cm')];")
rep("if (S.src === 'slate') for (let j = 0; j < L * N; j++) A[j] = mp[SL[j]]; else A.set(raw(li()));",
    "if (S.src === 'slate') for (let j = 0; j < L * N; j++) A[j] = mp[SL[j]]; else if (S.src === 'cm') for (let j = 0; j < L * N; j++) A[j] = mp[CM[j % N]]; else A.set(raw(li()));")
rall("leafPos[t]", "leafPos()[t]", 1)
rall("lev().map", "gmap()", s.count("lev().map"))
rall("D.names", "T().names", s.count("D.names"))
rall("D.merges", "T().merges", s.count("D.merges"))
rall("D.leaf", "T().leaf", s.count("D.leaf"))
rep("DDY = 23.5, LO = 0.015, HI = 0.3;", "DDY = 23.5, dB = () => { const v = T().merges.map(q => q.loss); return [Math.min(...v) * .62, Math.max(...v) * 1.4]; };")
rep("const dX = v => DX0 + (DX1 - DX0) * Math.log(Math.max(v, LO) / LO) / Math.log(HI / LO);", "const dX = v => { const [LO, HI] = dB(); return DX0 + (DX1 - DX0) * Math.log(Math.max(v, LO) / LO) / Math.log(HI / LO); };")
rep("[0.02, 0.05, 0.1, 0.2].forEach(v => { const x = dX(v);", "[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2].filter(v => v >= dB()[0] && v <= dB()[1]).forEach(v => { const x = dX(v);")
rep("'χ² information lost by the merge (log)'", "S.src === 'cm' ? 'χ² lost by the merge, averaged walk (log)' : 'χ² information lost by the merge (log)'")
open('cx/mock/e.html', 'w').write(s)
