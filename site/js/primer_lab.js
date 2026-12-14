// The Primer's technical-note interactives. All are toys, labelled as such on the page. Three are computed in the
// browser from seeded points (coarse-graining, bending a strip, the projector distance); two read
// assets/primer/lab.json, written by site/primer/make_lab.py (the six kernels; the eigenvalue crossing that defines t*).
// primer.js passes its drawing helpers to labKinds() and merges the result into its figure registry.

// ------------------------------------------------------------------ numerics (pure; checked by site/primer/lab_check.mjs)
export function rng(seed) {                       // mulberry32, with a normal draw
  let a = seed >>> 0;
  const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  u.normal = () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(6.283185307 * u());
  return u;
}
// eigen-decomposition of a symmetric n x n matrix (row-major Float64Array, overwritten): cyclic Jacobi.
// Returns eigenvalues in descending order and the matching unit eigenvectors as rows.
export function jacobi(A, n) {
  const V = new Float64Array(n * n); for (let i = 0; i < n; i++) V[i * n + i] = 1;
  for (let sweep = 0; sweep < 40; sweep++) {
    let off = 0; for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p * n + q] ** 2;
    if (off < 1e-20) break;
    for (let p = 0; p < n - 1; p++) for (let q = p + 1; q < n; q++) {
      const apq = A[p * n + q]; if (Math.abs(apq) < 1e-14) continue;
      const th = (A[q * n + q] - A[p * n + p]) / (2 * apq), t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let r = 0; r < n; r++) { const x = A[r * n + p], y = A[r * n + q]; A[r * n + p] = c * x - s * y; A[r * n + q] = s * x + c * y; }
      for (let r = 0; r < n; r++) { const x = A[p * n + r], y = A[q * n + r]; A[p * n + r] = c * x - s * y; A[q * n + r] = s * x + c * y; }
      for (let r = 0; r < n; r++) { const x = V[r * n + p], y = V[r * n + q]; V[r * n + p] = c * x - s * y; V[r * n + q] = s * x + c * y; }
    }
  }
  const idx = Array.from({ length: n }, (_, i) => i).sort((i, j) => A[j * n + j] - A[i * n + i]);
  return { vals: idx.map(i => A[i * n + i]), vecs: idx.map(i => Float64Array.from({ length: n }, (_, r) => V[r * n + i])) };
}
// the walk: a Gaussian kernel of width w (self-weight kept), scaled by symmetric Sinkhorn to a symmetric matrix with
// unit row sums. w = 0 is no noise: the identity.
export function walk(d2, n, w) {
  const W = new Float64Array(n * n);
  if (w <= 0) { for (let i = 0; i < n; i++) W[i * n + i] = 1; return W; }
  for (let i = 0; i < n * n; i++) W[i] = Math.exp(-d2[i] / (w * w));
  const v = new Float64Array(n).fill(1), s = new Float64Array(n);
  for (let it = 0; it < 500; it++) {
    let err = 0;
    for (let i = 0; i < n; i++) { let a = 0; for (let j = 0; j < n; j++) a += W[i * n + j] * v[j]; s[i] = a; err = Math.max(err, Math.abs(v[i] * a - 1)); }
    if (err < 1e-11) break;
    for (let i = 0; i < n; i++) v[i] = Math.sqrt(v[i] / s[i]);
  }
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) W[i * n + j] *= v[i] * v[j];
  return W;
}
// chi-square information between the block of a uniformly drawn point and one step of the walk from it:
// sum_b (1/n_b) sum_y (sum_{i in b} W_iy)^2 - 1. With every point its own block this is ||W||_F^2 - 1.
export function kept(W, n, part, k) {
  const S = new Float64Array(k * n), cnt = new Float64Array(k);
  for (let i = 0; i < n; i++) { const b = part[i]; cnt[b]++; for (let y = 0; y < n; y++) S[b * n + y] += W[i * n + y]; }
  let tot = 0; for (let b = 0; b < k; b++) { if (!cnt[b]) continue; let a = 0; for (let y = 0; y < n; y++) a += S[b * n + y] ** 2; tot += a / cnt[b]; }
  return tot - 1;
}
const centre = X => { const n = X.length, m = X[0].map((_, c) => X.reduce((a, r) => a + r[c], 0) / n); return X.map(r => r.map((x, c) => x - m[c])); };
const cross = (X, Y) => X[0].map((_, a) => Y[0].map((_, b) => X.reduce((s, r, i) => s + r[a] * Y[i][b], 0)));     // X^T Y
const fro2 = M => M.reduce((s, r) => s + r.reduce((t, x) => t + x * x, 0), 0);
export function cka(X, Y) { X = centre(X); Y = centre(Y); return fro2(cross(X, Y)) / Math.sqrt(fro2(cross(X, X)) * fro2(cross(Y, Y))); }
// D = ||P_A - P_B||_F^2 / (||P_A||_F^2 + ||P_B||_F^2), P = Phi Phi^T with Phi centred and scaled to unit Frobenius norm
export function projDist(X, Y) {
  const unit = M => { const c = centre(M), s = Math.sqrt(fro2(c)); return c.map(r => r.map(x => x / s)); };
  X = unit(X); Y = unit(Y);
  const ab = fro2(cross(X, Y)), aa = fro2(cross(X, X)), bb = fro2(cross(Y, Y));
  return { D: 1 - 2 * ab / (aa + bb), cka: ab / Math.sqrt(aa * bb) };
}
// overlap of the true projectors onto the two column spaces: tr(Pi_A Pi_B) / K, for two columns
export function spanOverlap(X, Y) {
  const orth = M => { const c = centre(M), col = j => c.map(r => r[j]), dotp = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
    let a = col(0), b = col(1); const na = Math.sqrt(dotp(a, a)); a = a.map(x => x / na); const p = dotp(a, b); b = b.map((x, i) => x - p * a[i]); const nb = Math.sqrt(dotp(b, b)); b = b.map(x => x / nb);
    return a.map((x, i) => [x, b[i]]); };
  return fro2(cross(orth(X), orth(Y))) / 2;
}
export function knnLists(P, k) {
  const n = P.length;
  return P.map((p, i) => { const d = P.map((q, j) => [j === i ? Infinity : (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2, j]); d.sort((a, b) => a[0] - b[0]); return new Set(d.slice(0, k).map(x => x[1])); });
}
export const overlap = (A, B, k) => A.reduce((s, a, i) => { let c = 0; for (const j of a) if (B[i].has(j)) c++; return s + c / k; }, 0) / A.length;
// a strip of length 2 bent, without stretching its midline, into an arc of total angle th (radians)
export const bend = (uv, th) => uv.map(([u, v]) => { if (th < 1e-6) return [u, v]; const R = 2 / th, a = u * th / 2; return [(R - v) * Math.sin(a), R - (R - v) * Math.cos(a) - R * (1 - Math.sin(th / 2) / (th / 2))]; });
export function stripPoints(n = 150, seed = 11) { const r = rng(seed); return Array.from({ length: n }, () => [2 * r() - 1, 0.26 * (r() - 0.5)]).sort((a, b) => a[0] - b[0]); }
export function blobs(per, seed, sd = 0.15, rad = 0.58) {
  const r = rng(seed), x = [], grp = [];
  for (let g = 0; g < 3; g++) { const a = Math.PI / 2 + g * 2.0944; for (let i = 0; i < per; i++) { x.push([rad * Math.cos(a) + sd * r.normal(), rad * Math.sin(a) + sd * r.normal()]); grp.push(g); } }
  return { x: centre(x), grp };
}

// ------------------------------------------------------------------ figures
export function labKinds(h) {
  const { el, clamp, rgba, mix, theme, Cv, dot, text, button, segmented, keyRow, nearest, fit, getJson, once, Fig } = h;
  const lab = () => once("lab", () => getJson("assets/primer/lab.json"));
  const slider = (parent, label, min, max, step, val, on) => {
    const w = el("label", "pl-ctl"), l = el("span", "pl-ctll", label), r = el("input", "pf-range");
    r.type = "range"; r.min = min; r.max = max; r.step = step; r.value = val; r.addEventListener("input", () => on(+r.value));
    w.append(l, r); parent.append(w); return { input: r, label: l };
  };
  const panel = (root, title, aspect) => { const p = el("div", "pf-panel"); const t = el("div", "pf-ptitle"), sp = el("span"); sp.innerHTML = title; t.append(sp); p.append(t); const cv = new Cv(p, "pf-cv", aspect); root.append(p); return cv; };
  // a horizontal gauge from 0 to max, with an optional tick
  const gauge = (g, th, x, y, w, hh, v, max, col, tick) => {
    g.fillStyle = rgba(th.fg, 0.08); g.fillRect(x, y, w, hh);
    g.fillStyle = rgba(col); g.fillRect(x, y, w * clamp(v / max, 0, 1), hh);
    if (tick != null) { const tx = x + w * clamp(tick / max, 0, 1); g.strokeStyle = rgba(th.fg); g.lineWidth = 2; g.beginPath(); g.moveTo(tx, y - 3); g.lineTo(tx, y + hh + 3); g.stroke(); }
  };

  // ---------------------------------------------------------------- coarse-graining: the same points lumped three ways
  class Coarse extends Fig {
    async init() {
      const N = this.N = 60, k = this.k = 3, B = blobs(20, 7); this.x = B.x;
      this.d2 = new Float64Array(N * N); for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) this.d2[i * N + j] = (B.x[i][0] - B.x[j][0]) ** 2 + (B.x[i][1] - B.x[j][1]) ** 2;
      // across: three sectors whose edges run through the middles of the groups, so each block takes half of two groups
      const across = B.x.map(p => Math.floor((((Math.atan2(p[1], p[0]) - Math.PI / 2) % 6.2832) + 6.2832) % 6.2832 / 2.0944) % 3);
      this.rand = rng(3); this.parts = [B.grp, across, this.shuffle(B.grp)];
      this.widths = [0, ...Array.from({ length: 40 }, (_, i) => 0.04 * Math.pow(1.5 / 0.04, i / 39))]; this.wi = 20; this.cache = new Map(); this.hover = -1;
      const ctl = el("div", "pl-ctls");
      this.sl = slider(ctl, "", 0, 40, 1, 20, v => { this.wi = v; this.draw(); });
      const b = button(ctl, "New random blocks"); b.addEventListener("click", () => { this.parts[2] = this.shuffle(B.grp); this.draw(); });
      const root = el("div", "pl-grid3");
      this.cols = ["Blocks <b>along</b> the groups", "Blocks <b>across</b> the groups", "<b>Random</b> blocks"].map((t, c) => {
        const cv = panel(root, t), o = { cv };
        const pick = e => { cv.measure(); const [mx, my] = cv.at(e), w = cv.w; let i = -1;
          if (my < w) i = nearest(this.x, mx, my, this.map1(w)); else if (this.cur.phi && my < 2 * w + 8) i = nearest(this.cur.phi, mx, my, this.map2(w));
          if (i !== this.hover) { this.hover = i; this.draw(); } };
        cv.el.addEventListener("pointermove", pick); cv.el.addEventListener("click", pick);
        cv.el.addEventListener("pointerleave", () => { if (this.hover >= 0) { this.hover = -1; this.draw(); } });
        return o;
      });
      this.out = el("div", "pf-readout");
      this.body.replaceChildren(el("div", "pf-hint", "Sixty points in three groups, cut into three blocks in three ways. Slide the noise from zero; point at a dot to see where one step of the walk sends it."), ctl, root, this.out);
      keyRow(this.body, [{ col: rgba(theme().set[0]), label: "colour = block" }, { kind: "ring", label: "block mean of Φ" }, { kind: "edge", label: "spoke = distance from the block mean: the loss" }]);
      this.body.classList.add("pf-plain"); this.ready = true; this.draw();
    }
    shuffle(g) { const a = g.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(this.rand() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
    map1(w) { return p => [w / 2 + p[0] * w * 0.5, w / 2 - p[1] * w * 0.5]; }
    map2(w) { return p => [w / 2 + p[0] * w * 0.27, w + 8 + w / 2 - p[1] * w * 0.27]; }
    solve(i) {
      if (this.cache.has(i)) return this.cache.get(i);
      const N = this.N, w = this.widths[i], W = walk(this.d2, N, w), r = { W, w, total: kept(W, N, Array.from({ length: N }, (_, j) => j), N) };
      if (w > 0) {
        const { vals, vecs } = jacobi(Float64Array.from(W), N); r.ceil = vals[1] ** 2 + vals[2] ** 2;
        // Phi's two leading coordinates (mean square of each eigenvector = 1), turned to lie like the points above:
        // a rotation or reflection of Phi changes no distance between its points
        let P = centre(this.x.map((_, j) => [Math.sqrt(N) * vals[1] * vecs[1][j], Math.sqrt(N) * vals[2] * vecs[2][j]]));
        const M = cross(P, this.x), s1 = Math.hypot(M[0][0] + M[1][1], M[1][0] - M[0][1]), s2 = Math.hypot(M[0][0] - M[1][1], -M[1][0] - M[0][1]);
        if (s2 > s1) { P = P.map(p => [p[0], -p[1]]); M[1][0] *= -1; M[1][1] *= -1; }
        const a = Math.atan2(M[1][0] - M[0][1], M[0][0] + M[1][1]), c = Math.cos(a), s = Math.sin(a);
        r.phi = P.map(p => [c * p[0] + s * p[1], -s * p[0] + c * p[1]]);
      } else r.ceil = this.k - 1;
      this.cache.set(i, r); return r;
    }
    draw() {
      const th = theme(), R = this.cur = this.solve(this.wi), N = this.N, k = this.k, H = this.hover;
      this.sl.label.textContent = R.w ? `Noise: walk width ${R.w.toFixed(2)}` : "Noise: none";
      let wmax = 0; if (H >= 0) for (let j = 0; j < N; j++) wmax = Math.max(wmax, R.W[H * N + j]);
      this.cols.forEach((o, c) => {
        const cw = o.cv.el.clientWidth; o.cv.el.style.height = `${Math.round(2 * cw + 62)}px`;
        const g = o.cv.size(), w = o.cv.w, part = this.parts[c], r = clamp(w / 52, 2.2, 4.4), m1 = this.map1(w), m2 = this.map2(w);
        g.strokeStyle = rgba(th.line); g.lineWidth = 1; for (const y of [w + 4, 2 * w + 12]) { g.beginPath(); g.moveTo(0, y + 0.5); g.lineTo(w, y + 0.5); g.stroke(); }
        if (H >= 0) for (let j = 0; j < N; j++) { const [x, y] = m1(this.x[j]); g.fillStyle = rgba(th.fg, 0.2); g.beginPath(); dot(g, x, y, 2 + 0.055 * w * Math.sqrt(R.W[H * N + j] / wmax)); g.fill(); }
        for (let j = 0; j < N; j++) { const [x, y] = m1(this.x[j]); g.fillStyle = rgba(th.set[part[j]]); g.beginPath(); dot(g, x, y, r); g.fill(); }
        text(g, w < 190 ? "Φ" : "Φ: where each point goes", 8, w + 24, rgba(th.mute), { size: 11.5 });
        if (R.phi) {
          const mean = Array.from({ length: k }, () => [0, 0, 0]); for (let j = 0; j < N; j++) { const b = mean[part[j]]; b[0] += R.phi[j][0]; b[1] += R.phi[j][1]; b[2]++; }
          mean.forEach(b => { b[0] /= b[2] || 1; b[1] /= b[2] || 1; });
          g.lineWidth = 1;
          for (let j = 0; j < N; j++) { const [x, y] = m2(R.phi[j]), [bx, by] = m2(mean[part[j]]); g.strokeStyle = rgba(th.set[part[j]], 0.45); g.beginPath(); g.moveTo(x, y); g.lineTo(bx, by); g.stroke(); }
          for (let j = 0; j < N; j++) { const [x, y] = m2(R.phi[j]); g.fillStyle = rgba(th.set[part[j]]); g.beginPath(); dot(g, x, y, r * 0.8); g.fill(); }
          mean.forEach((b, i) => { if (!b[2]) return; const [x, y] = m2(b); g.fillStyle = rgba(th.surface); g.strokeStyle = rgba(th.set[i]); g.lineWidth = 2.4; g.beginPath(); dot(g, x, y, r + 2.5); g.fill(); g.stroke(); });
          if (H >= 0) { const [x, y] = m2(R.phi[H]); g.strokeStyle = rgba(th.fg); g.lineWidth = 2; g.beginPath(); dot(g, x, y, r + 3); g.stroke(); }
        } else (w < 190 ? ["No noise:", "each point goes", "its own way."] : ["No noise: each point goes", "somewhere of its own."]).forEach((t, i) => text(g, t, w / 2, 1.5 * w + 16 * i, rgba(th.mute), { size: 12, align: "center" }));
        if (H >= 0) { const [x, y] = m1(this.x[H]); g.strokeStyle = rgba(th.fg); g.lineWidth = 2; g.beginPath(); dot(g, x, y, r + 3); g.stroke(); }
        const v = kept(R.W, N, part, k), y0 = 2 * w + 22;
        text(g, `kept ${v.toFixed(2)}`, 8, y0 + 10, rgba(th.fg), { size: 13, weight: 650 });
        if (w >= 190) text(g, `lost ${(R.total - v).toFixed(1)}`, w - 8, y0 + 10, rgba(th.mute), { size: 11.5, align: "right" });
        gauge(g, th, 8, y0 + 18, w - 16, 11, v, k - 1, th.accent, R.ceil);
      });
      this.out.textContent = R.w
        ? `The points carry ${R.total.toFixed(1)} units of χ² information about the next step of the walk. No three blocks can keep more than ${R.ceil.toFixed(2)}.`
        : `No noise: the points carry ${N - 1} units (N − 1), and any three blocks keep exactly ${k - 1} (k − 1). All ways of lumping tie.`;
    }
  }

  // ---------------------------------------------------------------- six kernels on one cloud of uneven density
  const KERNELS = [["gauss", "Gaussian, one width"], ["self", "Self-tuning"], ["knn", "Nearest neighbours"], ["gauss_ds", "Gaussian + Sinkhorn"], ["knn_ds", "Neighbours + Sinkhorn"], ["sne", "SNEkhorn"]];
  class Kernel extends Fig {
    async init() {
      const D = this.D = (await lab()).kernel; this.kind = 0;
      this.rank = new Array(D.n); D.order.forEach((p, r) => { this.rank[p] = r; });
      this.sel = D.order[Math.round(D.n * 0.72)];
      const bar = el("div", "pf-bar"); segmented(bar, KERNELS.map(k => k[1]), i => { this.kind = i; this.draw(); }, 0, "Kernel");
      const root = el("div", "pl-grid2");
      this.cv = panel(root, "<b>One step of the walk from A</b>", 1.25);
      this.ch = panel(root, "<b>Every point</b>, densest surroundings (left) to sparsest", 1.25);
      const ay = Math.max(...D.x.map(p => Math.abs(p[1]))); this.ay = Math.max(ay, 0.3);
      const pick = e => { this.cv.measure(); const [mx, my] = this.cv.at(e), i = nearest(D.x, mx, my, fit(this.cv, 1, this.ay, 12), 40); if (i >= 0 && i !== this.sel) { this.sel = i; this.draw(); } };
      this.cv.el.addEventListener("click", pick); this.cv.el.addEventListener("pointermove", e => { if (e.pointerType === "mouse") pick(e); });
      this.out = el("div", "pf-readout");
      this.body.replaceChildren(el("div", "pf-hint", `${D.n} points: a tight group and a loose one. Pick a kernel; point at or tap a dot to make it A.`), bar, root, this.out);
      const th = theme();
      keyRow(this.body, [{ kind: "a", label: "A" }, { col: rgba(th.accent), label: "weight of the walk's step from A (line width, dot size)" }, { col: rgba(th.cls[0]), label: "tight group" }, { col: rgba(th.cls[1]), label: "loose group" }]);
      this.body.classList.add("pf-plain"); this.ready = true; this.draw();
    }
    draw() {
      const D = this.D, th = theme(), K = D.kernels[KERNELS[this.kind][0]], A = this.sel;
      let g = this.cv.size(); const map = fit(this.cv, 1, this.ay, 12), r = clamp(this.cv.w / 120, 2.2, 3.8);
      for (let i = 0; i < D.n; i++) { const [x, y] = map(D.x[i]); g.fillStyle = rgba(th.cls[D.group[i]], 0.5); g.beginPath(); dot(g, x, y, r); g.fill(); }
      const row = K.rows[A], wm = Math.max(...row.map(e => e[1]), 1e-9), [ax, ay] = map(D.x[A]);
      for (const [j, w] of row) { if (j === A) continue; const [x, y] = map(D.x[j]); g.strokeStyle = rgba(th.accent, 0.25 + 0.6 * w / wm); g.lineWidth = 0.6 + 2.6 * w / wm; g.beginPath(); g.moveTo(ax, ay); g.lineTo(x, y); g.stroke(); }
      for (const [j, w] of row) { if (j === A) continue; const [x, y] = map(D.x[j]); g.fillStyle = rgba(th.accent); g.beginPath(); dot(g, x, y, r + 2.4 * Math.sqrt(w / wm)); g.fill(); }
      g.fillStyle = rgba(th.fg); g.beginPath(); dot(g, ax, ay, r + 3); g.fill();
      text(g, "A", ax + 9, ay - 8, rgba(th.fg), { size: 14, weight: 700 });
      // two strips: the walk's long-run share of time at each point, and each point's effective number of neighbours
      g = this.ch.size(); const w = this.ch.w, hh = this.ch.h, L = 40, Rm = 10, top = 22, gap = 34, ph = (hh - top - gap - 20) / 2;
      const strip = (y0, title, vals, toY, ticks, ref, refLab) => {
        text(g, title, L, y0 - 7, rgba(th.fg), { size: 12, weight: 600 });
        g.strokeStyle = rgba(th.line); g.lineWidth = 1; g.strokeRect(L + 0.5, y0 + 0.5, w - L - Rm, ph);
        for (const [v, s] of ticks) { const y = y0 + ph * (1 - toY(v)); text(g, s, L - 6, y, rgba(th.mute), { size: 11, align: "right", base: "middle" }); }
        const yr = y0 + ph * (1 - toY(ref)); g.setLineDash([5, 4]); g.strokeStyle = rgba(th.fg, 0.6); g.beginPath(); g.moveTo(L, yr); g.lineTo(w - Rm, yr); g.stroke(); g.setLineDash([]);
        text(g, refLab, w - Rm - 4, yr - 5, rgba(th.mute), { size: 11, align: "right" });
        const X = i => L + 6 + (w - L - Rm - 12) * this.rank[i] / (D.n - 1);
        for (let i = 0; i < D.n; i++) { g.fillStyle = rgba(th.cls[D.group[i]], 0.9); g.beginPath(); dot(g, X(i), y0 + ph * (1 - clamp(toY(vals[i]), 0, 1)), 2.6); g.fill(); }
        g.strokeStyle = rgba(th.fg); g.lineWidth = 2; g.beginPath(); dot(g, X(A), y0 + ph * (1 - clamp(toY(vals[A]), 0, 1)), 5.5); g.stroke();
      };
      const lg = v => Math.log(v) / Math.log(64);
      strip(top, "Share of the walk's time (1 = every point equal)", K.mass, v => v / 2.6, [[0, "0"], [1, "1"], [2, "2"]], 1, "equal");
      strip(top + ph + gap, "Effective number of neighbours", K.neff, lg, [[1, "1"], [4, "4"], [16, "16"], [64, "64"]], D.k, `${D.k}`);
      const mm = a => `${Math.min(...a).toFixed(2)} to ${Math.max(...a).toFixed(2)}`, m1 = a => `${Math.min(...a).toFixed(1)} to ${Math.max(...a).toFixed(1)}`;
      this.out.textContent = `${KERNELS[this.kind][1]}: share of time ${mm(K.mass)}; effective neighbours ${m1(K.neff)}.`;
    }
  }

  // ---------------------------------------------------------------- bend a strip: CKA moves, the neighbours do not
  class Bend extends Fig {
    async init() {
      this.uv = stripPoints(); this.k = 15; this.nn0 = knnLists(this.uv, this.k); this.deg = 300;
      const ctl = el("div", "pl-ctls"); this.sl = slider(ctl, "", 0, 345, 5, this.deg, v => { this.deg = v; this.draw(); });
      const root = el("div", "pl-grid2");
      this.ca = panel(root, "<b>Flat</b>", 1.5); this.cb = panel(root, "<b>Bent</b>", 1.5);
      this.cg = new Cv(el("div"), "pf-cv pl-gauges"); const gw = el("div", "pl-gwrap"); gw.append(this.cg.el);
      this.body.replaceChildren(el("div", "pf-hint", `${this.uv.length} points on a strip, and the same points with the strip bent. Both scores compare the bent strip with the flat one.`), ctl, root, gw);
      this.body.classList.add("pf-plain"); this.ready = true; this.draw();
    }
    draw() {
      const th = theme(), Y = bend(this.uv, this.deg * Math.PI / 180), n = this.uv.length;
      this.sl.label.textContent = `Bend: ${this.deg}°`;
      const col = i => rgba(mix(th.cls[0], th.cls[1], (this.uv[i][0] + 1) / 2));
      const one = (cv, P) => { const g = cv.size(), c = centre(P), map = fit(cv, 1.05, 0.7, 10), r = clamp(cv.w / 130, 2, 3.4); for (let i = 0; i < n; i++) { const [x, y] = map(c[i]); g.fillStyle = col(i); g.beginPath(); dot(g, x, y, r); g.fill(); } };
      one(this.ca, this.uv); one(this.cb, Y);
      const c = cka(this.uv, Y), o = overlap(this.nn0, knnLists(Y, this.k), this.k), g = this.cg.size(), w = this.cg.w, L = Math.min(250, w * 0.48), chance = this.k / (n - 1);
      [["Linear CKA", c, null], [`Shared ${this.k} nearest neighbours`, o, chance]].forEach(([s, v, tick], i) => {
        const y = 8 + i * 30; text(g, s, 0, y + 12, rgba(th.fg), { size: 13 });
        gauge(g, th, L, y, w - L - 52, 14, v, 1, i ? th.accent : th.mute, tick); text(g, v.toFixed(2), w, y + 12, rgba(th.fg), { size: 13, weight: 650, align: "right" });
      });
      text(g, `Tick: the neighbours two unrelated layouts would share on average, ${this.k}/${n - 1}.`, 0, 78, rgba(th.mute), { size: 11.5 });
    }
  }

  // ---------------------------------------------------------------- the projector distance: turn, stretch, shuffle
  class Proj extends Fig {
    async init() {
      const B = blobs(40, 5, 0.17, 0.6); this.A = B.x.map(p => [p[0] * 1.25, p[1] * 0.85]); this.grp = B.grp; this.N = this.A.length;
      const r = rng(9); this.perm = Array.from({ length: this.N }, (_, i) => i); for (let i = this.N - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [this.perm[i], this.perm[j]] = [this.perm[j], this.perm[i]]; }
      this.rot = 0; this.str = 1; this.shuf = 0;
      const ctl = el("div", "pl-ctls");
      this.s1 = slider(ctl, "", 0, 360, 5, 0, v => { this.rot = v; this.draw(); });
      this.s2 = slider(ctl, "", 1, 4, 0.1, 1, v => { this.str = v; this.draw(); });
      this.s3 = slider(ctl, "", 0, 100, 5, 0, v => { this.shuf = v; this.draw(); });
      const root = el("div", "pl-grid2");
      this.ca = panel(root, "<b>Network A</b>: two coordinates of each image", 1.3); this.cb = panel(root, "<b>Network B</b>: the same images, coloured as in A", 1.3);
      this.cg = new Cv(el("div"), "pf-cv pl-gauges pl-g3"); const gw = el("div", "pl-gwrap"); gw.append(this.cg.el);
      this.body.replaceChildren(el("div", "pf-hint", `${this.N} images in three groups. B starts as a copy of A; change it three ways.`), ctl, root, gw);
      this.body.classList.add("pf-plain"); this.ready = true; this.draw();
    }
    draw() {
      const th = theme(), N = this.N, a = this.rot * Math.PI / 180, c = Math.cos(a), s = Math.sin(a), m = Math.round(this.shuf / 100 * N);
      this.s1.label.textContent = `Turn B's axes: ${this.rot}°`; this.s2.label.textContent = `Stretch B's first coordinate: ×${this.str.toFixed(1)}`; this.s3.label.textContent = `Shuffle: ${m} of ${N} images swapped at random`;
      // the first m images of a fixed random order trade places in a cycle
      const src = Array.from({ length: N }, (_, i) => i); for (let i = 0; i < m && m > 1; i++) src[this.perm[i]] = this.perm[(i + 1) % m];
      const Bm = src.map(j => { const p = this.A[j], x = p[0] * this.str; return [c * x - s * p[1], s * x + c * p[1]]; });
      const lim = 1.3 * Math.max(1, this.str * 0.62);
      const one = (cv, P, sc) => { const g = cv.size(), map = fit(cv, sc, sc / 1.3, 10), r = clamp(cv.w / 120, 2.2, 3.8); for (let i = 0; i < N; i++) { const [x, y] = map(P[i]); g.fillStyle = rgba(th.cls[this.grp[i]], 0.9); g.beginPath(); dot(g, x, y, r); g.fill(); } };
      one(this.ca, this.A, 1.3); one(this.cb, Bm, lim);
      const d = projDist(this.A, Bm), sp = spanOverlap(this.A, Bm), g = this.cg.size(), w = this.cg.w, L = Math.min(290, w * 0.52);
      [["Spectral projector distance D", d.D, th.accent], ["1 − linear CKA of the coordinates", 1 - d.cka, th.mute], ["1 − overlap of the spaces spanned", 1 - sp, th.mute]].forEach(([t, v, col], i) => {
        const y = 8 + i * 30; text(g, t, 0, y + 12, rgba(th.fg), { size: 13, weight: i ? 400 : 650 });
        gauge(g, th, L, y, w - L - 52, 14, v, 1, col); text(g, Math.abs(v) < 5e-4 ? "0.00" : v.toFixed(2), w, y + 12, rgba(th.fg), { size: 13, weight: 650, align: "right" });
      });
    }
  }

  // ---------------------------------------------------------------- the crossing that defines t*
  class Cross extends Fig {
    async init() {
      this.D = (await lab()).cross; this.hover = -1;
      const p = el("div", "pf-panel"); this.cv = new Cv(p, "pf-cv", 2.1);
      const mv = e => { this.cv.measure(); const [mx] = this.cv.at(e), n = this.D.f.length, i = clamp(Math.round((mx - 56) / (this.cv.w - 56 - 16) * (n - 1)), 0, n - 1); if (i !== this.hover) { this.hover = i; this.draw(); } };
      this.cv.el.addEventListener("pointermove", mv); this.cv.el.addEventListener("click", mv);
      this.out = el("div", "pf-readout");
      this.body.replaceChildren(p, this.out);
      const th = theme();
      keyRow(this.body, [{ col: rgba(th.accent), label: "cheapest function that varies across images, λ₁(t)" }, { col: rgba(th.mute), label: "cheapest function that varies only with depth, 4t sin²(π/2L)" }, { kind: "ring", label: "the three settings of the control above" }]);
      this.body.classList.add("pf-plain"); this.ready = true; this.draw();
    }
    draw() {
      const D = this.D, th = theme(), g = this.cv.size(), w = this.cv.w, hh = this.cv.h, L = 56, R = 16, T = 14, Bm = 40, n = D.f.length;
      const lo = Math.log(Math.min(...D.lam, ...D.depth)), hi = Math.log(Math.max(...D.lam, ...D.depth)), fx0 = Math.log(D.f[0]), fx1 = Math.log(D.f[n - 1]);
      const X = f => L + (w - L - R) * (Math.log(f) - fx0) / (fx1 - fx0), Y = v => T + (hh - T - Bm) * (1 - (Math.log(v) - lo) / (hi - lo));
      g.strokeStyle = rgba(th.line); g.lineWidth = 1; g.strokeRect(L + 0.5, T + 0.5, w - L - R, hh - T - Bm);
      for (const f of [1 / 64, 1 / 16, 1 / 4, 1, 4, 16, 64]) { const x = X(f); g.strokeStyle = rgba(th.line, 0.6); g.beginPath(); g.moveTo(x, T); g.lineTo(x, hh - Bm); g.stroke(); text(g, f < 1 ? `t*/${Math.round(1 / f)}` : f === 1 ? "t*" : `${f} t*`, x, hh - Bm + 16, rgba(f === 1 ? th.fg : th.mute), { size: 11.5, align: "center", weight: f === 1 ? 700 : 400 }); }
      for (let e = Math.ceil(lo / Math.LN10); e <= Math.floor(hi / Math.LN10); e++) { const y = Y(10 ** e); text(g, e >= 0 ? String(10 ** e) : (10 ** e).toFixed(-e), L - 7, y, rgba(th.mute), { size: 11, align: "right", base: "middle" }); }
      text(g, "coupling strength t (log scale)", L + (w - L - R) / 2, hh - 6, rgba(th.mute), { size: 11.5, align: "center" });
      g.save(); g.translate(13, T + (hh - T - Bm) / 2); g.rotate(-Math.PI / 2); text(g, "cost (eigenvalue, log scale)", 0, 0, rgba(th.mute), { size: 11.5, align: "center" }); g.restore();
      const line = (v, col, lw) => { g.strokeStyle = rgba(col); g.lineWidth = lw; g.beginPath(); v.forEach((y, i) => { const px = X(D.f[i]), py = Y(y); if (i) g.lineTo(px, py); else g.moveTo(px, py); }); g.stroke(); };
      line(D.depth, th.mute, 2); line(D.lam, th.accent, 2.6);
      const at = f => { let b = 0; D.f.forEach((x, i) => { if (Math.abs(Math.log(x / f)) < Math.abs(Math.log(D.f[b] / f))) b = i; }); return b; };
      for (const f of D.factors) { const i = at(f); g.fillStyle = rgba(th.surface); g.strokeStyle = rgba(th.fg); g.lineWidth = 2; g.beginPath(); dot(g, X(D.f[i]), Y(D.lam[i]), f === 1 ? 6 : 4.5); g.fill(); g.stroke(); }
      const narrow = w < 520;
      if (!narrow) { text(g, "← layers nearly independent", L + 10, T + 18, rgba(th.mute), { size: 11.5 }); text(g, "every image held still →", w - R - 10, hh - Bm - 10, rgba(th.mute), { size: 11.5, align: "right" }); }
      const i = this.hover >= 0 ? this.hover : at(1), f = D.f[i];
      if (this.hover >= 0) { const x = X(f); g.strokeStyle = rgba(th.fg, 0.5); g.lineWidth = 1; g.beginPath(); g.moveTo(x, T); g.lineTo(x, hh - Bm); g.stroke(); }
      const name = Math.abs(f - 1) < 1e-6 ? "t = t*" : f < 1 ? `t = t*/${(1 / f).toFixed(1).replace(/\.0$/, "")}` : `t = ${f.toFixed(1).replace(/\.0$/, "")} t*`;
      this.out.textContent = `${name}: varying across images costs ${D.lam[i].toFixed(3)}, varying only with depth costs ${D.depth[i].toFixed(3)}.`;
    }
  }

  return { "lab-coarse": Coarse, "lab-kernel": Kernel, "lab-bend": Bend, "lab-proj": Proj, "lab-cross": Cross };
}
