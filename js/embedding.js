// "Viewer" tab (embedding_tab.html): the probe images' rows in the low space of each network's through-depth operator
// (SPEC_SPACETIME.md), site by site, for any set of networks in one shared space (one plot) or side by side.
// Data: build_site.py spacetime() (d/st, ResNet-20 seed 0) and stnets() (d/stn/<net>, the other networks), same format:
//   <root>/<step>_<variant>.bin.gz  i8 unit slices (C, K, L, N) scaled to max |u| = 127, then u4 set labels
//   <root>/<step>.json.gz           per variant: t, vals, weight (C, K, L) = share of each mode's squared norm per site, ...
// Rows: G_l[i, k] = sqrt(weight[k][l]) * u_kl(i) / |u_kl|, optionally divided by |G_l|_F ("per site").
// Diffusion wavelets (build_site.py wavelets(), d/stw/<net>; wavelets/SPEC_DW.md "Viewer"): scaling functions of the
// reference operator at one heat time per scale, raw values (q * scale[l][s]); three chosen functions are the axes.
// Across networks, nothing is shared by construction; two post-hoc fits put them in one space:
//   depth matching onto the reference (★): DTW on the subspace distance 1 - |Q_A^T Q_B|_F^2 / K (default; smoothed for
//   the animation only) or fractional (site l of L at l / (L - 1));
//   coordinates: one orthogonal K x K rotation per network: generalised Procrustes onto the networks' mean (default),
//   expressed in the reference's own modes, or Procrustes onto the reference. All K modes rotate together.
import * as D from "./data.js";

const $ = id => document.getElementById(id);
const SEBA_R = [2, 3, 4, 5, 6, 8, 10, 12, 14, 16];     // offered r (at most 16 sets: 8 palette colours + 8 darker)
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim() || ({ "--surface": "#fff", "--fg": "#16161a", "--mute": "#6b6b70", "--line": "#e4e3de", "--accent": "#c2410c" })[v];
function hexRgb(h) { h = h.replace("#", ""); return [0, 2, 4].map(o => parseInt(h.slice(o, o + 2), 16)); }
const rgba = ([r, g, b], a) => `rgba(${r | 0},${g | 0},${b | 0},${a})`;
function hsl2rgb(h, s, l) {
  const f = n => { const k = (n + h * 12) % 12, a = s * Math.min(l, 1 - l); return l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)); };
  return [255 * f(0), 255 * f(8), 255 * f(4)];
}
const fmt = x => x == null || !isFinite(x) ? "–" : Math.abs(x) >= 100 ? x.toFixed(0) : Math.abs(x) >= 1 ? x.toPrecision(3) : x.toPrecision(2);
const fmtFactor = f => f >= 1 ? String(f) : `1/${Math.round(1 / f)}`;

// one marker shape per network in the overlay (path only; the caller fills or strokes)
export function mark(g, k, x, y, r) {
  g.beginPath();
  switch (k % 7) {
    case 0: g.arc(x, y, r, 0, 7); break;
    case 1: g.rect(x - r * .9, y - r * .9, r * 1.8, r * 1.8); break;
    case 2: g.moveTo(x, y - r * 1.15); g.lineTo(x + r, y + r * .7); g.lineTo(x - r, y + r * .7); g.closePath(); break;
    case 3: g.moveTo(x, y - r * 1.2); g.lineTo(x + r * 1.05, y); g.lineTo(x, y + r * 1.2); g.lineTo(x - r * 1.05, y); g.closePath(); break;
    case 4: g.moveTo(x, y + r * 1.15); g.lineTo(x + r, y - r * .7); g.lineTo(x - r, y - r * .7); g.closePath(); break;
    case 5: { const a = r * .38; g.rect(x - r, y - a, 2 * r, 2 * a); g.rect(x - a, y - r, 2 * a, 2 * r); break; }
    default: for (let t = 0; t < 10; t++) { const rr = t % 2 ? r * .5 : r * 1.2, an = -Math.PI / 2 + t * Math.PI / 5; t ? g.lineTo(x + rr * Math.cos(an), y + rr * Math.sin(an)) : g.moveTo(x + rr * Math.cos(an), y + rr * Math.sin(an)); } g.closePath();
  }
}

// ------------------------------------------------------------------ small dense linear algebra
// symmetric eigendecomposition (cyclic Jacobi), descending; V row-major, columns = eigenvectors (sign: largest entry > 0)
export function eigSym(Ain, n) {
  const A = Float64Array.from(Ain), V = new Float64Array(n * n);
  for (let i = 0; i < n; i++) V[i * n + i] = 1;
  for (let sweep = 0; sweep < 80; sweep++) {
    let off = 0; for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p * n + q] ** 2;
    if (off < 1e-28) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      const apq = A[p * n + q]; if (Math.abs(apq) < 1e-300) continue;
      const th = (A[q * n + q] - A[p * n + p]) / (2 * apq), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let r = 0; r < n; r++) { const x = A[r * n + p], y = A[r * n + q]; A[r * n + p] = c * x - s * y; A[r * n + q] = s * x + c * y; }
      for (let r = 0; r < n; r++) { const x = A[p * n + r], y = A[q * n + r]; A[p * n + r] = c * x - s * y; A[q * n + r] = s * x + c * y; }
      for (let r = 0; r < n; r++) { const x = V[r * n + p], y = V[r * n + q]; V[r * n + p] = c * x - s * y; V[r * n + q] = s * x + c * y; }
    }
  }
  const idx = [...Array(n).keys()].sort((a, b) => A[b * n + b] - A[a * n + a]), W = new Float64Array(n * n);
  idx.forEach((j, c) => {
    let big = 0; for (let r = 0; r < n; r++) if (Math.abs(V[r * n + j]) > Math.abs(big)) big = V[r * n + j];
    const sg = big < 0 ? -1 : 1; for (let r = 0; r < n; r++) W[r * n + c] = sg * V[r * n + j];
  });
  return { vals: idx.map(j => A[j * n + j]), V: W };
}
// A^T B for row-major (N x K) arrays -> K x K
export function crossTN(A, B, N, K) {
  const C = new Float64Array(K * K);
  for (let i = 0; i < N; i++) { const o = i * K; for (let a = 0; a < K; a++) { const x = A[o + a]; if (!x) continue; for (let b = 0; b < K; b++) C[a * K + b] += x * B[o + b]; } }
  return C;
}
// orthogonal polar factor of M (K x K): the R minimising |X_B R - X_A| when M = X_B^T X_A. Returns {R, sv}
export function polar(M, K) {
  const MtM = new Float64Array(K * K);
  for (let a = 0; a < K; a++) for (let b = 0; b < K; b++) { let s = 0; for (let r = 0; r < K; r++) s += M[r * K + a] * M[r * K + b]; MtM[a * K + b] = s; }
  const { vals, V } = eigSym(MtM, K), sv = vals.map(v => Math.sqrt(Math.max(v, 0)));
  const tol = 1e-10 * (sv[0] || 1), R = new Float64Array(K * K);
  // R = U V^T with U = M V S^{-1} on the nonzero singular values; columns of U for ~0 singular values are completed
  // to an orthonormal basis (Gram-Schmidt on the standard basis), so R is always orthogonal (rank deficiency: sv)
  const U = new Float64Array(K * K), ok = sv.map(x => x > tol);
  for (let r = 0; r < K; r++) for (let c = 0; c < K; c++) { if (!ok[c]) continue; let s = 0; for (let k = 0; k < K; k++) s += M[r * K + k] * V[k * K + c]; U[r * K + c] = s / sv[c]; }
  let e = 0;
  for (let c = 0; c < K; c++) {
    if (ok[c]) continue;
    for (; e < K; e++) {
      const u = new Float64Array(K); u[e] = 1;
      for (let c2 = 0; c2 < K; c2++) { if (c2 === c || (!ok[c2] && c2 > c)) continue; let d = 0; for (let r = 0; r < K; r++) d += U[r * K + c2] * u[r]; for (let r = 0; r < K; r++) u[r] -= d * U[r * K + c2]; }
      const nr = Math.hypot(...u); if (nr > 1e-6) { for (let r = 0; r < K; r++) U[r * K + c] = u[r] / nr; e++; break; }
    }
  }
  for (let r = 0; r < K; r++) for (let c = 0; c < K; c++) { let s = 0; for (let k = 0; k < K; k++) s += U[r * K + k] * V[c * K + k]; R[r * K + c] = s; }
  return { R, sv };
}
// orthonormal basis of the column space of X (N x K): Q = X V S^-1 over the nonzero part; returns {Q, r}
function colBasis(X, N, K) {
  const { vals, V } = eigSym(crossTN(X, X, N, K), K), tol = 1e-10 * (vals[0] || 1), keep = vals.map(v => v > tol);
  const r = keep.filter(Boolean).length, Q = new Float64Array(N * r);
  let c2 = 0;
  for (let c = 0; c < K; c++) {
    if (!keep[c]) continue;
    const s = 1 / Math.sqrt(vals[c]);
    for (let i = 0; i < N; i++) { let z = 0; for (let k = 0; k < K; k++) z += X[i * K + k] * V[k * K + c]; Q[i * r + c2] = z * s; }
    c2++;
  }
  return { Q, r };
}
// DTW with both ends fixed; cost (La x Lb) row-major. Returns for each a, the mean matched b
export function dtwMap(cost, La, Lb) {
  const Dm = new Float64Array(La * Lb).fill(Infinity);
  for (let a = 0; a < La; a++) for (let b = 0; b < Lb; b++) {
    const c = cost[a * Lb + b];
    if (!a && !b) { Dm[0] = c; continue; }
    const best = Math.min(a ? Dm[(a - 1) * Lb + b] : Infinity, b ? Dm[a * Lb + b - 1] : Infinity, a && b ? Dm[(a - 1) * Lb + b - 1] : Infinity);
    Dm[a * Lb + b] = c + best;
  }
  const sum = new Float64Array(La), cnt = new Float64Array(La);
  let a = La - 1, b = Lb - 1;
  for (;;) {
    sum[a] += b; cnt[a]++;
    if (!a && !b) break;
    const opts = [];
    if (a && b) opts.push([Dm[(a - 1) * Lb + b - 1], a - 1, b - 1]);
    if (a) opts.push([Dm[(a - 1) * Lb + b], a - 1, b]);
    if (b) opts.push([Dm[a * Lb + b - 1], a, b - 1]);
    opts.sort((x, y) => x[0] - y[0]); [, a, b] = opts[0];
  }
  const out = Array.from(sum, (s, i) => s / cnt[i]);
  out[0] = 0; out[La - 1] = Lb - 1;     // both ends fixed: the first and last sites match (averaging would move them)
  return out;
}

// SEBA (Froyland, Rock & Sakellariou 2019, Algorithm 3.1; as explore/cifar_coherent/seba.py) on an orthonormal
// V (p x r, row-major). Returns {S (p x r, reliability order, clipped at 0, max 1), iters} or {error}
export function sebaCore(V, p, r, maxIter = 5000, tol = 1e-12) {
  const mu = 0.99 / Math.sqrt(p), S = new Float64Array(p * r);
  let R = new Float64Array(r * r); for (let a = 0; a < r; a++) R[a * r + a] = 1;
  let it = 0;
  const thresh = () => {
    S.fill(0); const nrm = new Float64Array(r);
    for (let j = 0; j < p; j++) for (let c = 0; c < r; c++) {
      let z = 0; for (let k = 0; k < r; k++) z += V[j * r + k] * R[k * r + c];
      const a = Math.abs(z) - mu; if (a > 0) { const x = Math.sign(z) * a; S[j * r + c] = x; nrm[c] += x * x; }
    }
    if (nrm.some(x => x === 0)) return false;
    for (let j = 0; j < p; j++) for (let c = 0; c < r; c++) S[j * r + c] /= Math.sqrt(nrm[c]);
    return true;
  };
  let converged = false;
  for (; it < maxIter; it++) {          // as seba.py: keep the rotation that produced the last thresholded S
    if (!thresh()) return { error: `the threshold emptied a vector at r = ${r}` };
    const { R: Rn } = polar(crossTN(V, S, p, r), r);
    let dn = 0; for (let k = 0; k < r * r; k++) dn += (Rn[k] - R[k]) ** 2;
    if (Math.sqrt(dn) <= tol) { converged = true; break; }
    if (it !== maxIter - 1) R = Rn;
  }
  it = Math.min(it, maxIter - 1);
  // sign by sum, max scaling, reliability order (decreasing minimum), clip at 0
  const mins = new Float64Array(r);
  for (let c = 0; c < r; c++) {
    let sum = 0; for (let j = 0; j < p; j++) sum += S[j * r + c];
    const sg = sum < 0 ? -1 : 1; let mx = -Infinity, mn = Infinity;
    for (let j = 0; j < p; j++) { S[j * r + c] *= sg; if (S[j * r + c] > mx) mx = S[j * r + c]; }
    for (let j = 0; j < p; j++) { S[j * r + c] /= mx; if (S[j * r + c] < mn) mn = S[j * r + c]; }
    mins[c] = mn;
  }
  const perm = [...Array(r).keys()].sort((a, b) => mins[b] - mins[a] || a - b), out = new Float64Array(p * r);
  for (let j = 0; j < p; j++) for (let c = 0; c < r; c++) out[j * r + c] = Math.max(0, S[j * r + perm[c]]);
  return { S: out, iters: it + 1, converged };
}

// SEBA runs in a Web Worker (built from the functions above) so a slow solve never blocks the page
let sebaWorkerURL = null;
function runSebaWorker(V, p, r) {
  sebaWorkerURL ??= URL.createObjectURL(new Blob([[eigSym, crossTN, polar, sebaCore].map(f => f.toString()).join("\n") +
    "\nonmessage = e => { const { V, p, r } = e.data; postMessage(sebaCore(V, p, r)); };"], { type: "text/javascript" }));
  return new Promise((res, rej) => {
    const w = new Worker(sebaWorkerURL);
    w.onmessage = e => { w.terminate(); res(e.data); };
    w.onerror = e => { w.terminate(); rej(new Error(e.message || "SEBA worker failed")); };
    w.postMessage({ V, p, r }, [V.buffer]);
  });
}

// DTW costs between a reference and one other network run in Web Workers (one per network, in parallel), so a cold
// comparison never freezes the page: subspace distance 1 - |Q_A^T Q_B|_F^2 / max(r_A, r_B) between site bases
export function dtwCost(GA, GB, N, K) {
  const QA = GA.map(g => colBasis(g, N, K)), QB = GB.map(g => colBasis(g, N, K)), La = QA.length, Lb = QB.length, cost = new Float64Array(La * Lb);
  const off = [], W = QB.reduce((w, B) => { off.push(w); return w + B.r; }, 0), S = new Float64Array(N * W);
  QB.forEach((B, b) => { for (let i = 0; i < N; i++) for (let q = 0; q < B.r; q++) S[i * W + off[b] + q] = B.Q[i * B.r + q]; });
  for (let a = 0; a < La; a++) {
    const A = QA[a], C = new Float64Array(A.r * W);
    for (let i = 0; i < N; i++) { const si = i * W; for (let p = 0; p < A.r; p++) { const x = A.Q[i * A.r + p]; if (!x) continue; const cp = p * W; for (let j = 0; j < W; j++) C[cp + j] += x * S[si + j]; } }
    for (let b = 0; b < Lb; b++) {
      const B = QB[b];
      if (!A.r || !B.r) { cost[a * Lb + b] = 1; continue; }
      let s2 = 0; for (let p = 0; p < A.r; p++) for (let q = 0; q < B.r; q++) s2 += C[p * W + off[b] + q] ** 2;
      cost[a * Lb + b] = 1 - s2 / Math.max(A.r, B.r);
    }
  }
  return cost;
}
let dtwWorkerURL = null;
function runDtwWorker(GA, GB, N, K) {
  dtwWorkerURL ??= URL.createObjectURL(new Blob([[eigSym, crossTN, colBasis, dtwCost].map(f => f.toString()).join("\n") +
    "\nonmessage = e => { const { GA, GB, N, K } = e.data; postMessage(dtwCost(GA, GB, N, K)); };"], { type: "text/javascript" }));
  return new Promise((res, rej) => {
    const w = new Worker(dtwWorkerURL);
    w.onmessage = e => { w.terminate(); res(e.data); };
    w.onerror = e => { w.terminate(); rej(new Error(e.message || "DTW worker failed")); };
    w.postMessage({ GA, GB, N, K });
  });
}

// ------------------------------------------------------------------ data
async function gunzip(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}
const cache = new Map();
function once(key, fn) { if (!cache.has(key)) { const p = fn().catch(e => { cache.delete(key); throw e; }); cache.set(key, p); } return cache.get(key); }
function loadUnit(m, net, step, variant) {
  return once(`u:${net.root}/${step}_${variant}`, async () => {
    const V = net.variants.find(v => v.id === variant), C = V.C, K = net.K, L = net.sites.length, N = m.n, half = (N + 1) >> 1;
    const nsets = net.nsets ?? 4, nv = C * K * L * N, nl = nsets * C * L;
    const b = await gunzip(`${net.root}/${step}_${variant}.bin.gz`);
    if (b.byteLength !== nv + nl * half) throw new Error(`${net.root}/${step}_${variant}: ${b.byteLength} bytes, expected ${nv + nl * half}`);
    const u8 = new Uint8Array(b, nv, nl * half), lab = new Int8Array(nl * N);
    for (let p = 0; p < nl; p++) for (let i = 0; i < N; i++) { const byte = u8[p * half + (i >> 1)]; lab[p * N + i] = ((i & 1) ? byte >> 4 : byte & 15) - 1; }
    return { C, K, L, vecs: new Int8Array(b, 0, nv), lab };
  });
}
// per-site baseline coordinates (build_site.py stnets()): {L, k, q: Int8Array (L, k, N), scale: (L, k), rec}
function loadBase(m, net, step, kind) {
  return once(`b:${net.base.root}/${step}_${kind}`, async () => {
    const rec = JSON.parse(new TextDecoder().decode(await gunzip(`${net.base.root}/${step}_base.json.gz`)));
    const b = await gunzip(`${net.base.root}/${step}_${kind}.bin.gz`), sc = rec[`scale_${kind}`], L = sc.length, k = sc[0].length;
    if (b.byteLength !== L * k * m.n) throw new Error(`${net.base.root}/${step}_${kind}: ${b.byteLength} bytes, expected ${L * k * m.n}`);
    return { L, k, q: new Int8Array(b), scale: sc, rec };
  });
}
// diffusion wavelets: the step's level table (ids, seeds, profiles, per-(site, function) scales) and one level's values
const loadDwRec = net => once(`w:${net.dw.root}/${net.dw.step}`, async () => JSON.parse(new TextDecoder().decode(await gunzip(`${net.dw.root}/${net.dw.step}_dw.json.gz`))));
function loadDwLevel(m, net, j) {
  return once(`wl:${net.dw.root}/${net.dw.step}_j${j}`, async () => {
    const rec = await loadDwRec(net), lv = rec.levels.find(x => x.j === j);
    if (!lv) throw new Error(`${net.dw.root}: no scale ${j}`);
    const b = await gunzip(`${net.dw.root}/${net.dw.step}_j${j}.bin.gz`), L = lv.scale.length, S = lv.shipped;
    if (b.byteLength !== L * S * m.n) throw new Error(`${net.dw.root}/${net.dw.step}_j${j}: ${b.byteLength} bytes, expected ${L * S * m.n}`);
    return { j, lv, L, S, q: new Int8Array(b) };
  });
}
const loadSummary = (net, step) => once(`s:${net.root}/${step}`, async () => JSON.parse(new TextDecoder().decode(await gunzip(`${net.root}/${step}.json.gz`))));

// groups of extra networks, shipped with their final checkpoint and the modes only (no baselines, one variant)
const GROUPS = {
  x1: { title: "Trained on other data (X1) · final checkpoint only", score: "Test accuracy on its own task" },
  ae: { title: "Trained to reconstruct (autoencoders) · final checkpoint only", score: "Test reconstruction PSNR (pixels in 0 to 1)" },
  pre: { title: "Pretrained at 224 px · published weights (and two untrained controls)", score: "ImageNet-1k top-1, not accuracy on these images",
         note: "Published ImageNet-scale networks (pre/SPEC.md). They saw these 32 px probe images upsampled to 224 px; the dots and thumbnails show the 32 px originals. The score in brackets is ImageNet-1k top-1: measured here on a 256 px mirror of the validation set where a classifier or the authors' linear head was loaded, otherwise the published linear-probe figure. It is not accuracy on these images." },
};
const scoreTxt = n => n.score ? `${n.score.value.toFixed(1)}%` : n.acc != null ? `${(100 * n.acc).toFixed(1)}%` : n.psnr != null ? `${n.psnr.toFixed(1)} dB` : "";
// the full label of a published network's ImageNet score: kind and source (pre/SPEC.md "Site and viewer")
const scoreLong = n => !n.score ? "no ImageNet score" : `ImageNet-1k top-1 ${n.score.value.toFixed(1)}%, ${n.score.kind}, ${n.score.source}` +
  (n.score.source !== "published" && n.score.published != null ? ` (published: ${(+n.score.published).toFixed(1)}%)` : "");
// the same, short enough for a panel caption (the full label is in its tooltip and above the plots)
const scoreShort = n => !n.score ? "no ImageNet score" : `ImageNet-1k top-1 ${n.score.value.toFixed(1)}% · ${n.score.kind === "authors' linear head" ? "linear head" : n.score.kind} · ${n.score.source === "published" ? "published" : "256 px mirror"}`;
const ckptTxt = (n, step) => n.ckpt || `training step ${step.toLocaleString("en")}`;

// the networks this build ships: ResNet-20 seed 0 from meta.spacetime, the rest from meta.stnets.nets
export function netList(m) {
  const S = m.spacetime, out = [];
  if (S) out.push({ id: "r20s0", label: "ResNet-20 seed 0", short: "R20 s0", root: "d/st", sites: m.sites, steps: S.steps, variants: S.variants, K: S.K, fidx: S.factors.map((_, i) => i),
                    acc: m.val_acc?.[m.val_acc.length - 1] ?? null, sets: S.sets });
  for (const n of m.stnets?.nets || []) out.push({ ...n, sets: n.nsets === 0 ? [] : n.sets ?? S?.sets });
  for (const n of out) { n.base = m.stnets?.base?.[n.id] || null; n.dw = m.wavelets?.nets?.[n.id] || null; }
  return out;
}


// ------------------------------------------------------------------ the network catalogue (picker rows and presets)
// facets of a network for the picker: section (resolution), architecture, training (data or objective), seed
const ARCH_ORDER = ["ResNet-20", "ResNet-32", "ResNet-56", "VGG-16-BN", "ResNet-18", "ResNet-50", "ResNet-101", "ConvNeXt-T", "ConvNeXt-B", "ViT-S", "ViT-B", "ViT-L"];
export function facets(n) {
  const L = n.label || n.id, parts = L.split(" · ");
  if (n.group === "pre") {
    const arch = parts[0], m = arch.match(/^(.*)\/(\d+)$/), base = m ? m[1] : arch;
    let train = parts.slice(1).join(" · ") || L;
    if (m && base.startsWith("ViT") && m[2] !== "16") train += ` · patch ${m[2]}`;
    return { sec: "ImageNet-scale · 224 px", arch: base, train, seed: null };
  }
  const tail = parts.length > 1 ? parts[1] : parts[0], mm = tail.match(/^(.*) seed (\d+)$/);
  const arch = mm ? mm[1] : tail, seed = mm ? +mm[2] : null;
  let train = parts.length > 1 ? parts[0] : "CIFAR-10";
  if (n.group === "ae") train = train.replace(/^Autoencoder, (\d+)-d code$/, "Autoencoder, $1-d");
  return { sec: "CIFAR · 32 px", arch, train, seed };
}
const SEC_ORDER = ["CIFAR · 32 px", "ImageNet-scale · 224 px"];
export const PRESETS = [
  { id: "depth", name: "CIFAR depths", ids: ["r20s0", "r32s0", "r56s0", "v16s0"] },
  { id: "seeds", name: "ResNet-20 seeds", ids: ["r20s0", "r20s1", "c10x-s0"] },
  { id: "data", name: "Training data", ids: ["r20s0", "c100-s0", "c100c-s0", "svhn-s0", "in32-s0", "anim-s0", "veh-s0"] },
  { id: "labels", name: "Real vs shuffled labels", ids: ["c10x-s0", "rand-s0"] },
  { id: "ae", name: "Classify vs reconstruct", ids: ["c10x-s0", "ae10-s0", "ae64-s0"] },
  { id: "r50", name: "ResNet-50 objectives", ids: ["r50-sup-tv1", "r50-sup-a1", "r50-dino", "r50-swav", "r50-vicreg"] },
  { id: "vitb", name: "ViT-B objectives", ids: ["vitb-sup-deit", "vitb-sup-augreg", "vitb-dino", "vitb-mae", "vitb-clip", "vitb-dinov2"] },
  { id: "init", name: "Trained vs untrained", ids: ["r50-sup-tv1", "r50-init", "vitb-sup-deit", "vitb-init"] },
  { id: "cnn", name: "Convnet sizes", ids: ["r18-sup-tv1", "r50-sup-tv1", "r101-sup-tv1", "cnxt-t-sup", "cnxt-b-sup"] },
  { id: "vits", name: "ViT sizes (DINOv2)", ids: ["vits-dinov2", "vitb-dinov2", "vitl-dinov2"] },
  { id: "res", name: "32 px vs 224 px", ids: ["r20s0", "r56s0", "r50-sup-tv1", "vitb-sup-deit"] },
];
const DEFAULT_PRESET = "depth";

// ------------------------------------------------------------------ smooth motion (animation only)
// monotone cubic Hermite (Fritsch–Carlson, harmonic-mean slopes) between samples y0 -> y1 at t in [0, 1], with the
// neighbouring samples ym (before y0) and yp (after y1); no overshoot, passes through every sample
export function herm(ym, y0, y1, yp, t) {
  const d0 = y1 - y0, dm = ym === undefined ? d0 : y0 - ym, dp = yp === undefined ? d0 : yp - y1;
  const s0 = dm * d0 <= 0 ? 0 : 2 * dm * d0 / (dm + d0), s1 = d0 * dp <= 0 ? 0 : 2 * d0 * dp / (d0 + dp);
  const t2 = t * t, t3 = t2 * t;
  return (2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * s0 + (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * s1;
}
// value of samples y (at integer knots) at fractional x, by herm()
export function hermAt(y, x) {
  const n = y.length; if (n === 1) return y[0];
  const l = Math.max(0, Math.min(n - 2, Math.floor(x))), t = Math.max(0, Math.min(1, x - l));
  return herm(l > 0 ? y[l - 1] : undefined, y[l], y[l + 1], l + 2 < n ? y[l + 2] : undefined, t);
}
// the animation-only depth map: two passes of a [1, 2, 1] / 4 filter with both ends fixed (monotone in, monotone out)
export function smoothMap(m) {
  let a = m.slice();
  if (a.length < 3) return a;
  for (let pass = 0; pass < 2; pass++) { const b = a.slice(); for (let i = 1; i < a.length - 1; i++) b[i] = (a[i - 1] + 2 * a[i] + a[i + 1]) / 4; a = b; }
  return a;
}
// generalised Procrustes on precomputed cross-products M[d][e] = sum_a X_d(a)^T X_e(a) (K x K, row-major; M[e][d] =
// M[d][e]^T). Each R_d maximises tr(R_d^T sum_{e != d} M[d][e] R_e) in turn (block coordinate ascent of the total
// agreement, which never decreases); start: R_ref = I, others onto the reference. Gauge: every R_d is then multiplied
// by R_ref^T, so the reference is exactly in its own coordinates. Returns {R, sv (min/max singular value ratio per d),
// iters, obj}
export function gpa(M, n, K, refIdx, maxIter = 200, tol = 1e-10) {
  const I = new Float64Array(K * K); for (let i = 0; i < K; i++) I[i * K + i] = 1;
  const mul = (A, B) => { const C = new Float64Array(K * K); for (let i = 0; i < K; i++) for (let k = 0; k < K; k++) { const a = A[i * K + k]; if (!a) continue; for (let j = 0; j < K; j++) C[i * K + j] += a * B[k * K + j]; } return C; };
  const tr = (A, B) => { let s = 0; for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) s += A[i * K + j] * B[i * K + j]; return s; };   // tr(A^T B)
  const R = Array.from({ length: n }, (_, d) => d === refIdx ? I.slice() : polar(M[d][refIdx], K).R);
  const sv = new Array(n).fill(1);
  const total = () => { let s = 0; for (let d = 0; d < n; d++) for (let e = 0; e < n; e++) if (e !== d) s += tr(R[d], mul(M[d][e], R[e])); return s; };
  let prev = total(), it = 0;
  if (n > 2) for (; it < maxIter; it++) {
    for (let d = 0; d < n; d++) {
      const A = new Float64Array(K * K);
      for (let e = 0; e < n; e++) if (e !== d) { const B = mul(M[d][e], R[e]); for (let j = 0; j < A.length; j++) A[j] += B[j]; }
      R[d] = polar(A, K).R;
    }
    const obj = total();
    if (Math.abs(obj - prev) <= tol * Math.abs(obj)) { prev = obj; it++; break; }
    prev = obj;
  }
  for (let d = 0; d < n; d++) {      // fit strength: singular values of the final cross-covariance with all the others
    const A = new Float64Array(K * K);
    for (let e = 0; e < n; e++) if (e !== d) { const B = mul(M[d][e], R[e]); for (let j = 0; j < A.length; j++) A[j] += B[j]; }
    const s = polar(A, K).sv; sv[d] = s[K - 1] / (s[0] || 1);
  }
  const Rt = new Float64Array(K * K), Rr = R[refIdx]; for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) Rt[i * K + j] = Rr[j * K + i];
  return { R: R.map(x => mul(x, Rt)), sv, iters: it, obj: prev };
}

// ------------------------------------------------------------------ the view
const DEFAULTS = { method: "modes", nets: [], ref: null, step: null, variant: "own", c: 3, K: 8, norm: "site", dmode: "dtw", align: "gpa",
  basis: "modes", ax: [0, 1, 2], wl: 0, wax: [0, 1, 2], three: false, color: "class", r: 6, layout: "overlay", ocol: "net", anchor: 0, fix: true, depth: 0 };
const ALIGN_TXT = { gpa: "all networks rotated jointly onto their mean (generalised Procrustes), shown in the reference's own modes", ref: "each network rotated onto the reference (Procrustes)", none: "no rotation: each network in its own coordinates, not comparable across networks" };

export class DepthEmbedding {
  constructor(root) {
    this.root = root;
    this.st = structuredClone(DEFAULTS);
    this.sel = null; this.nSel = 0; this.hidden = new Set(); this.hiddenNets = new Set(); this.rot = { yaw: 0.6, pitch: 0.35 }; this.playing = false;
    this.panels = []; this.lastHash = null; this.fitCache = new Map();
    this.ready = this.init();
  }

  async init() {
    this.m = await D.meta();
    this.nets = netList(this.m);
    if (!this.nets.length) { $("emb-status").textContent = "This build has no through-depth data."; return; }
    for (const n of this.nets) {      // plain names everywhere (legend, captions, GIF): architecture · training, seed
      n.f = facets(n);
      n.short = `${n.f.arch} · ${n.group === "pre" ? n.f.train.replace(/ \([^)]*\)/g, "") : n.f.train}${n.f.seed != null ? `, seed ${n.f.seed}` : ""}`;
    }
    this.N = this.m.n; this.sel = new Uint8Array(this.N);
    this.byId = Object.fromEntries(this.nets.map(n => [n.id, n]));
    this.presets = PRESETS.map(p => ({ ...p, ids: p.ids.filter(id => this.byId[id]) })).filter(p => p.ids.length >= 2);
    this.resetState();
    [this.labels] = await Promise.all([D.labels()]);
    D.sprite().then(im => { this.sprite = im; this.syncDw(); });
    this.pal = this.themePal();
    // a theme switch recolours everything drawn from the palette (dots, legend, charts, the plot surface)
    window.addEventListener("themechange", () => { this.pal = this.themePal(); if (!this.refD) return; this.buildColours(); this.drawAll(); });
    this.buildControls();
    this.bind();
  }
  // the state a fresh visit (or a link) starts from
  resetState() {
    const st = this.st = structuredClone(DEFAULTS), p = this.presets.find(x => x.id === DEFAULT_PRESET) || this.presets[0];
    st.nets = p ? p.ids.slice() : [this.nets[0].id]; st.ref = st.nets[0];
    st.step = this.byId[st.ref].steps.at(-1);
  }

  // ------------------------------------------------ the network picker: sections (resolution) > architecture > training > seed
  buildControls() {
    const box = $("emb-nets"); box.replaceChildren();
    const secs = new Map();
    for (const n of this.nets) {
      const { sec, arch, train } = n.f;
      if (!secs.has(sec)) secs.set(sec, new Map());
      const A = secs.get(sec); if (!A.has(arch)) A.set(arch, new Map());
      const T = A.get(arch); if (!T.has(train)) T.set(train, []);
      T.get(train).push(n);
    }
    const ord = (list, key) => [...list].sort((a, b) => { const i = key.indexOf(a), j = key.indexOf(b); return (i < 0 ? 99 : i) - (j < 0 ? 99 : j); });
    const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
    const tip = n => [n.label, n.training, n.score !== undefined ? scoreLong(n) : this.accuracy(n), n.note].filter(Boolean).join(" · ");
    for (const sec of ord(secs.keys(), SEC_ORDER)) {
      const s = el("details", "emb-sec"); s.open = true;
      const sum = el("summary", "emb-sechead", sec); s.append(sum);
      if (sec.includes("224")) { const p = el("p", "emb-hint emb-groupnote", "They saw the probe images upsampled to 224 px. Scores: ImageNet-1k top-1, not accuracy on these images."); p.title = GROUPS.pre.note; s.append(p); }
      const A = secs.get(sec);
      for (const arch of ord(A.keys(), ARCH_ORDER)) {
        const a = el("div", "emb-arch"); a.append(el("div", "emb-archname", arch));
        const rows = el("div", "emb-rows");
        for (const [train, list] of A.get(arch)) {
          if (list.length === 1 && list[0].f.seed == null) {      // one published checkpoint: the row is the toggle
            const n = list[0], b = el("button", "emb-netrow emb-single"); b.type = "button"; b.dataset.net = n.id; b.title = tip(n);
            b.append(Object.assign(el("span", "emb-train", train), { title: train }), el("span", "emb-score", scoreTxt(n)));
            rows.append(b); continue;
          }
          const r = el("div", "emb-netrow"); r.append(Object.assign(el("span", "emb-train", train), { title: train }));
          const chips = el("span", "emb-chips");
          for (const n of list) {
            const b = el("button", "emb-chip", n.f.seed != null ? `seed ${n.f.seed}` : "●"); b.type = "button"; b.dataset.net = n.id; b.title = tip(n);
            chips.append(b);
          }
          r.append(chips); rows.append(r);
        }
        a.append(rows); s.append(a);
      }
      box.append(s);
    }
    const pr = $("emb-presets"); pr.replaceChildren();
    for (const p of this.presets) { const b = el("button", "emb-preset", p.name); b.type = "button"; b.dataset.preset = p.id; b.title = p.ids.map(id => this.byId[id].label).join(", "); pr.append(b); }
  }
  ref() { return this.byId[this.st.ref]; }
  // the current theme's colours (tokens.css, built from palette.json), falling back to the build's light palette
  themePal() {
    const m = this.m.palette, v = (k, d) => css(k) || d;
    return { ...m, classes: m.classes.map((c, i) => v(`--c-class-${i}`, c)), sets: m.sets.map((c, i) => v(`--c-set-${i}`, c)), unassigned: v("--unassigned", m.unassigned) };
  }
  stepFor(n) {
    const { step } = this.st, ref = this.ref();
    // a network with one fixed set of weights (no training steps) pairs only with another such network or with a
    // reference at its final checkpoint; under such a reference every other network is shown at its final checkpoint
    if (ref.fixed) return n.steps.at(-1);
    if (n.fixed) return step === ref.steps.at(-1) ? n.steps.at(-1) : null;
    return n.steps.includes(step) ? step : step === ref.steps.at(-1) ? n.steps.at(-1) : null;
  }
  noSetPlanes() {
    return this.st.method === "modes" && this.shown().some(n => n.nsets === 0 && this.stepFor(n) !== null && n.variants.some(v => v.id === this.st.variant));
  }
  shown() { const s = this.st.nets.filter(id => this.byId[id]); if (!s.includes(this.st.ref)) s.unshift(this.st.ref); return s.map(id => this.byId[id]); }
  // the options under "More options", and whether any differs from its default (then the section says so)
  advancedChanged() {
    const st = this.st, ref = this.ref(), D0 = DEFAULTS;
    if (st.method !== "modes") return true;
    return st.variant !== ref.variants[0].id || st.c !== D0.c || st.K !== D0.K || st.norm !== D0.norm || st.basis !== D0.basis || st.ax.some((a, d) => a !== d) ||
      !st.fix || st.align !== D0.align || st.dmode !== D0.dmode || st.color !== "class" || st.step !== ref.steps.at(-1);
  }
  colourName() {
    const c = this.st.color;
    return c === "class" ? "class" : c === "pos" ? "position" : c === "seba" ? "SEBA sets" : "k-means sets";
  }
  syncControls() {
    const st = this.st, ref = this.ref(), shown = this.shown(), multi = shown.length > 1, dw = st.method === "dw";
    // picker
    const pos = new Map(shown.map((n, k) => [n.id, k]));
    this.root.querySelectorAll("#emb-nets [data-net]").forEach(b => {
      const id = b.dataset.net, on = pos.has(id), k = pos.get(id);
      b.setAttribute("aria-pressed", String(on)); b.classList.toggle("on", on); b.classList.toggle("ref", id === st.ref);
      b.style.setProperty("--net", on ? rgba(this.netColour(k), 1) : "");
      b.disabled = dw && id !== st.ref;
    });
    this.root.querySelectorAll("#emb-presets [data-preset]").forEach(b => {
      const p = this.presets.find(x => x.id === b.dataset.preset), same = p.ids.length === shown.length && p.ids.every(id => pos.has(id));
      b.classList.toggle("on", same); b.setAttribute("aria-pressed", String(same)); b.disabled = dw;
    });
    $("emb-count").textContent = `${shown.length} selected`;
    $("emb-one").disabled = dw || !multi;
    $("emb-nets-dw").hidden = !dw;
    // bar above the plot
    this.root.querySelectorAll("input[name=emb-layout]").forEach(r => { r.checked = r.value === st.layout; r.disabled = !multi; });
    this.root.querySelectorAll("input[name=emb-ocol]").forEach(r => { r.checked = r.value === st.ocol; });
    this.root.querySelector("input[name=emb-ocol][value=plot] + span").textContent = `Colour: ${this.colourName()}`;
    $("emb-ocol-seg").hidden = !(multi && st.layout === "overlay");
    const can3 = st.method !== "umap" && !(dw && this.dwShipped() < 3);
    this.root.querySelectorAll("input[name=emb-dims]").forEach(r => { r.checked = (r.value === "3") === st.three; r.disabled = r.value === "3" && !can3; });
    // step, variant, coupling, K, scale, axes
    $("emb-step").replaceChildren(...ref.steps.map(s => new Option(ref.ckpt || s.toLocaleString("en") + (s === ref.steps.at(-1) ? " (final)" : ""), s))); $("emb-step").value = st.step;
    $("emb-step").disabled = dw || ref.steps.length < 2;
    $("emb-variant").replaceChildren(...ref.variants.map(v => new Option(v.label + (v.id === ref.variants[0].id ? " (default)" : ""), v.id))); $("emb-variant").value = st.variant;
    const V = ref.variants.find(v => v.id === st.variant), base = st.method !== "modes";
    $("emb-coup").max = this.m.spacetime.factors.length - 1; $("emb-coup").value = st.c;
    $("emb-K").value = st.K; $("emb-norm").value = st.norm; $("emb-dmode").value = st.dmode; $("emb-align").value = st.align;
    $("emb-basis").value = st.basis; $("emb-color").value = st.color;
    for (const id of ["emb-anchor", "emb-anchor2"]) { $(id).replaceChildren(...ref.sites.map((s, l) => new Option(s, l))); $(id).value = st.anchor; }
    $("emb-fix").checked = st.fix;
    $("emb-depth").max = ref.sites.length - 1; $("emb-depth").value = st.depth;
    for (let d = 0; d < 3; d++) {
      const s = $("emb-ax" + d);
      s.replaceChildren(...Array.from({ length: st.K }, (_, k) => new Option(st.basis === "modes" ? `mode ${k + 1}` : `PC${k + 1}`, k)));
      if (st.method === "umap") { s.value = Math.min(d, 1); s.disabled = true; continue; }
      s.disabled = false; st.ax[d] = Math.min(st.ax[d], st.K - 1); s.value = st.ax[d];
    }
    $("emb-ax2").disabled = !st.three || st.method === "umap";
    document.body.classList.toggle("emb-rot", st.three);
    $("emb-reset3d").disabled = !st.three;
    $("emb-mousehint").textContent = st.three ? "Drag to rotate · hover a dot to see its image · ← → step a layer · Space plays."
      : "Hover a dot to see its image · drag a box to highlight images · ← → step a layer · Space plays.";
    const withBase = shown.some(n => n.base);
    this.root.querySelectorAll("input[name=emb-method]").forEach(r => {
      r.checked = r.value === st.method;
      r.disabled = (r.value === "pca" || r.value === "umap") && !withBase || r.value === "dw" && !this.nets.some(n => n.dw);
      const lab = r.closest("label");
      lab.title = r.value === "dw" ? "Built for ResNet-20 seed 0 only; choosing it shows that network alone" : (r.value === "pca" || r.value === "umap") && !withBase ? "Baselines are shipped for the original CIFAR networks only: select one of them" : "";
    });
    $("emb-variant").disabled = base; $("emb-coup").disabled = base || V.C === 1; $("emb-K").disabled = st.method === "umap" || dw;
    $("emb-dw").hidden = !dw; $("emb-more-dw").hidden = !dw;
    for (const id of ["emb-variant", "emb-coup", "emb-K", "emb-norm", "emb-basis", "emb-align", "emb-dmode"]) $(id).closest(".emb-field").hidden = dw;
    $("emb-ax0").closest(".emb-axes").hidden = dw;
    for (const id of ["emb-norm", "emb-basis", "emb-anchor2", "emb-fix"]) $(id).disabled = dw;
    if (dw) { $("emb-fix").checked = true; $("emb-norm").value = "raw"; }
    this.syncDw();
    const noSets = this.noSetPlanes();
    [...$("emb-color").options].forEach(o => { o.disabled = o.value === "seba" ? base : noSets || base ? o.value.startsWith("set") : false; });
    $("emb-r-row").hidden = st.color !== "seba"; $("emb-r").value = st.r;
    $("emb-anchor-row").hidden = st.color !== "pos"; $("emb-anchor2-row").hidden = dw || st.basis !== "anchor";
    $("emb-color-hint").textContent = ({
      class: "The class labels colour the dots only; they are not used to build anything.",
      pos: "Hue = direction and depth of colour = distance from the centre in the x/y axes, at the chosen site. Watch which colours stay together.",
      seba: "A post-hoc readout: SEBA run once on the stacked modes. Each network runs its own; colours are matched to the reference by overlap.",
    })[st.color] || (st.color.startsWith("set") ? "A post-hoc readout: k-means sets of the rank-8 readout, computed per network and per site." : "");
    if (base) $("emb-color-hint").textContent += " (The set colourings need the through-depth modes.)";
    if (noSets) $("emb-color-hint").textContent += " K-means sets were computed for the original CIFAR networks only; SEBA works for every network.";
    if (multi && st.layout === "overlay" && st.ocol === "net") $("emb-color-hint").textContent += " In one plot this applies when the bar above the plot is set to colour by class.";
    const adv = this.advancedChanged();
    $("emb-more-note").textContent = adv ? "· changed" : "";
  }
  // the scale's level record from meta (always present) and, once loaded, its function list (ids, seeds, profiles)
  dwLevelMeta() { const r = this.ref(); return r.dw ? r.dw.levels.find(x => x.j === this.st.wl) || r.dw.levels[0] : null; }
  dwShipped() { return this.dwLevelMeta()?.shipped ?? 0; }
  // label of one scaling function: id, QR seed (image and site), where its squared mass lies
  dwLabel(f, sites, short = false) {
    const cls = this.m.classes[this.labels[f.seed_image]], top = f.profile.indexOf(Math.max(...f.profile));
    if (short === "option") return `${f.id} · ${cls} #${f.seed_image}, ${sites[f.seed_site]}`;
    return short ? `${f.id} (seed: ${cls} ${f.seed_image}, ${sites[f.seed_site]})`
      : `${f.id} · seed ${cls} #${f.seed_image} at ${sites[f.seed_site]} · ${Math.round(100 * f.profile[top])}% of mass at ${sites[top]}`;
  }
  // the caption of the wavelet view (key above the plot, GIF header): what the functions are, on which space, and
  // whether the plotted ones are the whole band; from the drawn data d, never from a pending state
  dwCaption(d, W, k, html) {
    const sub = html ? (a, b) => `${a}<sub>${b}</sub>` : (a, b) => `${a}_${b}`, tj = sub("t", "j"), n = this.dwShown(d).length;
    const whole = n === W.rank ? `the ${n} plotted function${n > 1 ? "s are" : " is"} the whole band, so together they are such a rotation`
      : `the ${n} plotted function${n > 1 ? "s are" : " is"} not (${W.shipped < W.rank ? `${W.shipped} of ${W.rank} are shipped` : `${n} of ${W.rank}`})`;
    return (html ? `Operator L_t (relative site units, depth coupling t* = ${fmt(this.m.wavelets.tstar)}), on slice-mean-zero functions. Each axis function starts`
      : `Scaling functions of the through-depth operator (L_t, relative site units, depth coupling t* = ${fmt(this.m.wavelets.tstar)}; slice-mean-zero functions), ` +
      `scale ${k} of ${d.net.dw.levels.length}, rank ${W.rank}: each starts`) + ` as a heat bump at time ${tj} = ${fmt(W.t)} from one (image, site) seed, truncated to the ${W.rank} slowest slice-mean-zero modes (those keeping at least half their amplitude); ` +
      `pivoted QR then orthonormalises the bumps in seed order, so each function after the first is its bump with the earlier ones projected out. ` +
      `The ${W.rank} functions of the band are together a rotation of its ${W.rank} unit-norm eigenmodes (not the per-site normalised display of the modes view); ${whole}. Raw values; axes fixed through depth`;
  }
  syncDw() {
    const st = this.st, ref = this.ref(), lvm = this.dwLevelMeta();
    if (st.method !== "dw" || !lvm) return;
    const sel = $("emb-dwl");
    sel.replaceChildren(...ref.dw.levels.map((lv, k) => Object.assign(new Option(`${k + 1}. rank ${lv.rank} · t_j = ${fmt(lv.t)}`, lv.j),
      { title: `scale ${k + 1} of ${ref.dw.levels.length}: the ${lv.rank} slowest modes (cut-off μ_c = ${fmt(lv.mu_c)}), heat time t_j = ln 2 / μ_c = ${fmt(lv.t)}` })));
    sel.value = lvm.j;
    const drawn = this.refD?.dw && this.refD.dw.j === lvm.j ? this.refD : null, plotted = drawn ? this.dwShown(drawn).length : "–";
    $("emb-dwcount").innerHTML = `<div title="functions in the band (its dimension)"><b>${lvm.rank}</b><span>rank</span></div><div title="functions shipped in this build"><b>${lvm.shipped}</b><span>shipped</span></div><div title="functions plotted as axes"><b>${plotted}</b><span>plotted</span></div>`;
    const rec = this.dwRec, lv = rec?.levels.find(x => x.j === lvm.j), sites = ref.sites;
    for (let a = 0; a < 3; a++) {
      const s = $("emb-dwax" + a), th = $("emb-dwth" + a), used = a < Math.min(lvm.shipped, st.three ? 3 : 2);
      s.replaceChildren(...(lv ? lv.functions.map((f, k) => Object.assign(new Option(this.dwLabel(f, sites, "option"), k), { title: this.dwLabel(f, sites) })) : [new Option("loading…", st.wax[a])]));
      s.title = lv && used ? this.dwLabel(lv.functions[st.wax[a]], sites) : "";
      s.value = st.wax[a]; s.disabled = !used || !lv;
      th.classList.toggle("off", !used || !lv);
      const g = th.getContext("2d"); g.clearRect(0, 0, 32, 32);
      if (used && lv && this.sprite) { const f = lv.functions[st.wax[a]], c = this.m.sprite_cols; g.drawImage(this.sprite, (f.seed_image % c) * 32, Math.floor(f.seed_image / c) * 32, 32, 32, 0, 0, 32, 32); th.title = `seed image ${f.seed_image} (${this.m.classes[this.labels[f.seed_image]]})`; }
    }
    $("emb-dwz").textContent = lvm.shipped < 3 ? "(this scale has fewer than three functions)" : st.three ? "" : "(turn on 3D under More options)";
    const part = lvm.shipped < lvm.rank ? ` Only the first ${lvm.shipped} of the ${lvm.rank} are shipped (pivot order, i.e. greedy coverage of the band); together they are not the whole band.` : ` All ${lvm.rank} are shipped.`;
    $("emb-dwnote").innerHTML = `Each function starts as a heat bump of this operator at time t<sub>j</sub> = ${fmt(lvm.t)} from one (image, site) seed, truncated to the ${lvm.rank} slowest slice-mean-zero modes (those that keep at least half their amplitude at t<sub>j</sub>); pivoted QR orthonormalises the bumps in seed order, so each after the first has the earlier ones projected out. The thumbnail is the seed image. An axis can show each function once: choosing one already on another axis swaps the two.${part}`;
  }
  bind() {
    const st = this.st, on = (id, ev, f) => $(id).addEventListener(ev, f);
    // while a load is pending, controls only change the state: the load recomputes with the latest state when it lands
    const re = (f, reload = true) => async () => { f(); this.clamp(); this.syncControls(); this.saveHash(); if (reload) await this.load(); else if (!this.loading && this.data) { await this.refit(); await this.refreshSeba(); } };
    // picker: a chip toggles its network; the reference (★) can be removed only when another network is selected
    $("emb-nets").addEventListener("click", e => {
      const b = e.target.closest("[data-net]"); if (!b || b.disabled) return;
      re(() => this.toggleNet(b.dataset.net))();
    });
    $("emb-presets").addEventListener("click", e => {
      const b = e.target.closest("[data-preset]"); if (!b) return;
      const p = this.presets.find(x => x.id === b.dataset.preset);
      re(() => { this.st.nets = p.ids.slice(); this.st.ref = p.ids[0]; this.hiddenNets.clear(); })();
    });
    on("emb-one", "click", re(() => { this.st.nets = [this.st.ref]; this.hiddenNets.clear(); }));
    on("emb-step", "change", re(() => { this.st.step = +$("emb-step").value; }));
    this.root.querySelectorAll("input[name=emb-method]").forEach(r => r.addEventListener("change", re(() => this.setMethod(r.value))));
    on("emb-variant", "change", re(() => { this.st.variant = $("emb-variant").value; }));
    on("emb-dwl", "change", re(() => { this.st.wl = +$("emb-dwl").value; this.st.wax = [0, 1, 2]; }));      // a new scale: axes reset
    for (let a = 0; a < 3; a++) on("emb-dwax" + a, "change", re(() => {
      const st = this.st, v = +$("emb-dwax" + a).value, b = st.wax.indexOf(v); if (b >= 0 && b !== a) st.wax[b] = st.wax[a]; st.wax[a] = v;      // no repeated axis: swap
    }, false));
    on("emb-coup", "input", re(() => { this.st.c = +$("emb-coup").value; }));
    on("emb-K", "change", re(() => { this.st.K = +$("emb-K").value; }, false));
    on("emb-norm", "change", re(() => { this.st.norm = $("emb-norm").value; }, false));
    on("emb-dmode", "change", re(() => { this.st.dmode = $("emb-dmode").value; }, false));
    on("emb-align", "change", re(() => { this.st.align = $("emb-align").value; }, false));
    const redraw = f => () => { f(); this.syncControls(); this.saveHash(); if (this.refD) { this.renderPanels(); this.legend(); this.drawAll(); } };
    this.root.querySelectorAll("input[name=emb-layout]").forEach(r => r.addEventListener("change", redraw(() => { this.st.layout = r.value; })));
    this.root.querySelectorAll("input[name=emb-ocol]").forEach(r => r.addEventListener("change", redraw(() => { this.st.ocol = r.value; })));
    this.root.querySelectorAll("input[name=emb-dims]").forEach(r => r.addEventListener("change", re(() => { this.st.three = r.value === "3"; }, false)));
    on("emb-basis", "change", re(() => { this.st.basis = $("emb-basis").value; }, false));
    for (let d = 0; d < 3; d++) on("emb-ax" + d, "change", re(() => { this.st.ax[d] = +$("emb-ax" + d).value; }, false));
    on("emb-reset3d", "click", () => this.resetRotation());
    on("emb-anchor", "change", re(() => { this.st.anchor = +$("emb-anchor").value; }, false));
    on("emb-anchor2", "change", re(() => { this.st.anchor = +$("emb-anchor2").value; }, false));
    on("emb-color", "change", async () => { this.st.color = $("emb-color").value; if (this.shown().length > 1) this.st.ocol = "plot"; this.hidden.clear(); this.syncControls(); this.saveHash(); if (this.loading || !this.refD) return; this.buildColours(); this.drawAll(); await this.refreshSeba(); });
    on("emb-r", "change", async () => { this.st.r = +$("emb-r").value; this.hidden.clear(); this.saveHash(); if (this.loading || !this.refD) return; this.buildColours(); this.drawAll(); await this.refreshSeba(); });
    on("emb-fix", "change", () => { this.st.fix = $("emb-fix").checked; this.syncControls(); this.saveHash(); this.drawAll(); });
    on("emb-depth", "input", () => { this.stop(); const prev = Math.round(this.st.depth); this.st.depth = +$("emb-depth").value; this.draw(); if (Math.round(this.st.depth) !== prev) this.legend(); });
    on("emb-depth", "change", () => this.saveHash());
    on("emb-gif", "click", () => { if (this.exporting) this.exportCancel = true; else this.exportGif(); });
    on("emb-link", "click", async () => {
      this.saveHash(); const url = location.href.split("#")[0] + this.lastHash;
      try { await navigator.clipboard.writeText(url); $("emb-gifinfo").textContent = "Link copied."; }
      catch { $("emb-gifinfo").textContent = url; }
    });
    $("emb-dis-card").addEventListener("toggle", () => this.drawDis());
    // while a GIF is being rendered, nothing that changes the drawing may run: the frames must match the header the
    // export wrote at its start. Form controls are disabled (lockForExport); this catches the rest (legend, strip,
    // plots, keys), in the capture phase so no handler below sees the event
    for (const ev of ["click", "pointerdown", "keydown", "change", "input"]) this.root.addEventListener(ev, e => {
      if (!this.exporting || e.target.closest?.("#emb-gif, #emb-jump, #emb-back")) return;      // Cancel, and moving around the page
      if (ev === "keydown" && !["Enter", " ", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End", "PageUp", "PageDown", "r", "R", "0"].includes(e.key)) return;
      if (ev === "click" && e.target.closest?.("summary, a")) return;      // opening a section or following a link changes nothing drawn
      e.preventDefault(); e.stopPropagation();
    }, true);
    on("emb-clear", "click", () => { this.sel.fill(0); this.selChanged(); });
    on("emb-rand", "click", () => { this.sel.fill(0); for (let k = 0; k < 60; k++) this.sel[(Math.random() * this.N) | 0] = 1; this.selChanged(); });
    on("emb-play", "click", () => this.togglePlay());
    on("emb-jump", "click", () => { const c = $("emb-controls"); c.scrollIntoView({ block: "start" }); c.focus({ preventScroll: true }); });
    on("emb-back", "click", () => { this.root.querySelector(".emb-stage").scrollIntoView({ block: "start" }); $("emb-play").focus({ preventScroll: true }); });
    // touch only: whether a swipe on a plot scrolls the page (default) or draws a selection box / rotates the 3D view
    this.root.querySelectorAll("input[name=emb-touch]").forEach(r => r.addEventListener("change", () => {
      this.touchSel = r.value === "select" && r.checked; this.root.classList.toggle("touch-sel", this.touchSel);
    }));
    // keyboard: arrows step one site, space plays or pauses (only when focus is not in a form control)
    document.addEventListener("keydown", e => {
      if (document.body.dataset.tab !== "embedding" || !this.refD || this.exporting || e.ctrlKey || e.metaKey || e.altKey) return;
      const t = e.target instanceof Element ? e.target : document.body;
      if (t.closest("select, textarea, [contenteditable], input[type=radio], input[type=text], input[type=number], input[type=range]:not(#emb-depth)")) return;
      if (e.key === " ") { if (t.closest("input, button, summary, a")) return; e.preventDefault(); this.togglePlay(); }
      else if (e.key === "ArrowRight" || e.key === "ArrowLeft") { e.preventDefault(); this.stepSite(e.key === "ArrowRight" ? 1 : -1); }
    });
    window.addEventListener("scroll", () => { $("emb-tip").style.display = "none"; }, { passive: true });
    let rz; window.addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(() => this.layout(), 120); });
  }
  // add or remove one network; removing the reference hands the star to the first remaining network (picker order)
  toggleNet(id) {
    const st = this.st, cur = this.shown().map(n => n.id);
    if (cur.includes(id)) {
      if (cur.length === 1) return;
      st.nets = cur.filter(x => x !== id); this.hiddenNets.delete(id);
      if (st.ref === id) st.ref = st.nets[0];
    } else st.nets = [...cur, id];
  }
  setRef(id) { const st = this.st; if (!st.nets.includes(id)) st.nets.push(id); st.ref = id; }
  // a method change keeps the selection, except diffusion wavelets (one network); the reference must have the
  // method's data, so the first selected network that has it becomes the reference
  setMethod(m) {
    const st = this.st;
    if (m === "dw") { if (st.method !== "dw") this.prevSel = { nets: st.nets.slice(), ref: st.ref }; const n = this.nets.find(x => x.dw); st.nets = [n.id]; st.ref = n.id; }
    else if (st.method === "dw" && this.prevSel) { st.nets = this.prevSel.nets; st.ref = this.prevSel.ref; this.prevSel = null; }
    st.method = m;
    if (m !== "modes" && (st.color.startsWith("set") || st.color === "seba")) { st.color = "class"; this.hidden.clear(); }
    this.pickRef();
  }
  // the reference must be able to carry the view: under PCA/UMAP it needs a baseline (else the first selected network
  // that has one, else the method falls back to the modes)
  pickRef() {
    const st = this.st, shown = this.shown();
    if (st.method === "pca" || st.method === "umap") {
      if (!this.ref().base) { const n = shown.find(x => x.base); if (n) { st.ref = n.id; st.step = n.steps.at(-1); } else st.method = "modes"; }
    }
  }
  togglePlay() {
    const st = this.st;
    if (this.playing) return this.stop();
    if (st.depth >= this.ref().sites.length - 1) st.depth = 0;
    this.playing = true; this.lastT = 0; $("emb-play").textContent = "❚❚ Pause"; $("emb-play").setAttribute("aria-label", "Pause"); requestAnimationFrame(t => this.tick(t));
  }
  stepSite(dir) {
    this.stop(); const L = this.ref().sites.length, s = this.st.depth;
    this.st.depth = Math.max(0, Math.min(L - 1, dir > 0 ? Math.floor(s + 1e-6) + 1 : Math.ceil(s - 1e-6) - 1));
    $("emb-depth").value = this.st.depth; this.legend(); this.draw(); this.saveHash();
  }
  clamp() {
    const st = this.st;
    st.nets = st.nets.filter((id, k, a) => this.byId[id] && a.indexOf(id) === k);
    if (!this.byId[st.ref]) st.ref = st.nets[0] || this.nets[0].id;
    if (!st.nets.includes(st.ref)) st.nets.unshift(st.ref);
    if (st.method === "dw" && !this.ref().dw) { const n = this.nets.find(x => x.dw); if (n) { st.ref = n.id; st.nets = [n.id]; } else st.method = "modes"; }
    this.pickRef();
    const ref = this.ref();
    if (this.clampedRef !== undefined && this.clampedRef !== st.ref) st.step = ref.steps.at(-1);      // a new reference starts at its final weights
    this.clampedRef = st.ref;
    if (st.method === "dw") {        // one network at its one solved checkpoint; axes are functions of the chosen scale
      st.nets = [st.ref]; st.step = ref.dw.step;
      if (!ref.dw.levels.some(x => x.j === st.wl)) st.wl = ref.dw.levels[0].j;
      const S = this.dwShipped();
      st.wax = [0, 1, 2].map(a => Number.isInteger(st.wax[a]) && st.wax[a] >= 0 && st.wax[a] < S ? st.wax[a] : Math.min(a, S - 1));
      for (let a = 1; a < Math.min(3, S); a++) if (st.wax.slice(0, a).includes(st.wax[a])) st.wax[a] = [...Array(S).keys()].find(k => !st.wax.slice(0, a).includes(k));   // no repeated axis
      if (S < 3) st.three = false;
    }
    if (!ref.steps.includes(st.step)) st.step = ref.steps.at(-1);
    if (!ref.variants.some(v => v.id === st.variant)) st.variant = ref.variants[0].id;
    const base = st.method !== "modes";
    if (st.color === "seba" ? base : st.color.startsWith("set") && (base || this.noSetPlanes())) { st.color = "class"; this.hidden.clear(); }
    st.c = Math.max(0, Math.min(st.c, this.m.spacetime.factors.length - 1));
    if (ref.fidx && !ref.fidx.includes(st.c)) st.c = ref.fidx.reduce((b, x) => Math.abs(x - st.c) < Math.abs(b - st.c) ? x : b, ref.fidx[0]);
    st.anchor = Math.max(0, st.anchor | 0); st.depth = Math.max(0, +st.depth || 0);
    st.ax = [0, 1, 2].map(d => Number.isInteger(st.ax[d]) && st.ax[d] >= 0 ? st.ax[d] : d);
    if (!["pooled", "anchor", "modes"].includes(st.basis)) st.basis = DEFAULTS.basis;
    if (!["site", "raw"].includes(st.norm)) st.norm = DEFAULTS.norm;
    if (!["frac", "dtw", "dtwsub"].includes(st.dmode)) st.dmode = DEFAULTS.dmode;
    if (!["gpa", "ref", "none"].includes(st.align)) st.align = DEFAULTS.align;
    if (!["grid", "overlay"].includes(st.layout)) st.layout = DEFAULTS.layout;
    if (!["net", "plot"].includes(st.ocol)) st.ocol = DEFAULTS.ocol;
    st.anchor = Math.min(st.anchor, ref.sites.length - 1); st.depth = Math.min(st.depth, ref.sites.length - 1);
    if (st.method !== "dw") st.K = Math.min(st.K, ...this.shown().map(n => st.method === "modes" ? n.K : n.base?.K ?? n.K));
    if (st.method === "umap") { st.K = 2; st.three = false; } else if (st.K < 4) st.K = 8;
  }

  // ------------------------------------------------ hash state (#embedding?...)
  saveHash() {
    const st = this.st, h = new URLSearchParams({ m: st.method, nets: this.shown().map(n => n.id).join("."), ref: st.ref, lay: st.layout, oc: st.ocol, d3: +st.three, color: st.color });
    if (st.method === "dw") { h.set("wl", st.wl); h.set("wax", st.wax.join(".")); }
    else {      // the rest only when it differs from the defaults, so links stay short
      const ref = this.ref(), add = (k, v, d) => { if (v !== d) h.set(k, v); };
      add("step", st.step, ref.steps.at(-1)); add("v", st.variant, ref.variants[0].id); add("c", st.c, DEFAULTS.c); add("K", st.K, DEFAULTS.K);
      add("norm", st.norm, DEFAULTS.norm); add("dm", st.dmode, DEFAULTS.dmode); add("al", st.align, DEFAULTS.align); add("basis", st.basis, DEFAULTS.basis);
      add("ax", st.ax.join("."), "0.1.2"); add("fix", +st.fix, 1); if (st.color === "seba") h.set("r", st.r);
    }
    if (st.color === "pos" || (st.method !== "dw" && st.basis === "anchor")) h.set("anchor", st.anchor);
    h.set("depth", (+st.depth).toFixed(2));
    this.lastHash = "#embedding?" + h.toString();
    if (document.body.dataset.tab === "embedding") history.replaceState(history.state, "", this.lastHash);
  }
  // a link is applied to a fresh default state, so it shows the same view whether opened cold or mid-session.
  // Older links still work: al=1 / al=0 mean "onto the reference" / "none"; removed options (paths, links, samples,
  // centroids) are ignored
  async applyParams(h) {
    await this.ready; if (!this.nets?.length) return;
    // a link opened mid-export waits for the export to end; then only the newest waiting request proceeds, with the
    // hash current at that moment
    if (this.exporting) {
      const tok = this.queuedTok = (this.queuedTok || 0) + 1;
      await this.exportDone;
      if (tok !== this.queuedTok || document.body.dataset.tab !== "embedding" || location.hash === this.lastHash) return;
      const raw = decodeURIComponent(location.hash.slice(1)), qi = raw.indexOf("?");
      if (raw.slice(0, qi < 0 ? raw.length : qi) !== "embedding" || qi < 0) return;
      h = new URLSearchParams(raw.slice(qi + 1));
    }
    if (location.hash === this.lastHash && this.data) return;
    this.resetState(); this.hidden.clear(); this.hiddenNets.clear(); this.clampedRef = undefined;
    const st = this.st, num = (k, d) => h.has(k) && isFinite(+h.get(k)) ? +h.get(k) : d;
    if (["modes", "pca", "umap", "dw"].includes(h.get("m"))) st.method = h.get("m");
    if (h.has("wl") && Number.isInteger(+h.get("wl"))) st.wl = +h.get("wl");
    if (h.get("wax")) st.wax = h.get("wax").split(".").map(Number).slice(0, 3);
    if (SEBA_R.includes(+h.get("r"))) st.r = +h.get("r");
    if (h.get("lay")) st.layout = h.get("lay");
    if (h.get("oc")) st.ocol = h.get("oc");
    if (h.get("nets")) { const ids = h.get("nets").split(".").filter(id => this.byId[id]); if (ids.length) st.nets = ids; }
    if (h.get("ref") && this.byId[h.get("ref")]) st.ref = h.get("ref"); else if (h.get("nets")) st.ref = st.nets[0];
    if (st.method === "dw" && !h.get("ref")) { const n = this.nets.find(x => x.dw); if (n) { st.ref = n.id; st.nets = [n.id]; } }
    st.step = num("step", this.ref().steps.at(-1)); st.variant = h.get("v") || st.variant; st.c = num("c", st.c); st.K = num("K", st.K);
    st.norm = h.get("norm") || st.norm; st.dmode = h.get("dm") || st.dmode;
    if (h.has("al")) st.align = ({ 1: "ref", 0: "none" })[h.get("al")] || h.get("al");
    st.basis = h.get("basis") || st.basis; st.three = h.get("d3") === "1"; if (h.has("fix")) st.fix = h.get("fix") !== "0";
    if (h.get("ax")) st.ax = h.get("ax").split(".").map(Number).slice(0, 3);
    st.color = h.get("color") || st.color; st.anchor = num("anchor", st.anchor); st.depth = num("depth", st.depth);
    if (st.color !== "class" && !h.get("oc") && st.nets.length > 1) st.ocol = "plot";
    this.clamp(); this.syncControls(); await this.load(); this.lastHash = location.hash;
  }
  async layout() {      // called by the router when the tab is shown (canvases have no size while hidden)
    await this.ready; if (!this.nets?.length) return;
    if (!this.data) { this.clamp(); this.syncControls(); await this.load(); this.saveHash(); return; }
    this.drawTicks(); this.drawAll();
  }

  // ------------------------------------------------ loading and geometry
  async load() {
    const st = this.st, nets = this.shown(), token = this.loadToken = (this.loadToken || 0) + 1;
    this.loading = true;
    $("emb-status").textContent = `loading ${nets.length} network${nets.length > 1 ? "s" : ""}…`;
    const got = await Promise.all(nets.map(async n => {
      const step = this.stepFor(n);
      if (step === null) return { net: n, missing: true, reason: "only its final checkpoint is available; choose the reference's final step" };
      if (st.method === "dw") {
        const j = st.wl;
        if (!n.dw || n.dw.step !== step) return { net: n, missing: true, reason: "no diffusion-wavelet data" };
        try { const [rec, lvl] = await Promise.all([loadDwRec(n), loadDwLevel(this.m, n, j)]); return { net: n, step, dw: lvl, dwRec: rec }; }
        catch (e) { console.error(e); return { net: n, missing: true, error: e.message }; }
      }
      if (st.method !== "modes") {
        if (!n.base || !n.base.steps.includes(step)) return { net: n, missing: true, reason: "no PCA or UMAP baseline is shipped for it" };
        const kind = st.method;
        try { return { net: n, step, kind, base: await loadBase(this.m, n, step, kind) }; }
        catch (e) { console.error(e); return { net: n, missing: true, error: e.message }; }
      }
      if (!n.variants.some(v => v.id === st.variant)) return { net: n, missing: true, reason: "only the relative-site-units variant is shipped for it" };
      try { const [unit, summ] = await Promise.all([loadUnit(this.m, n, step, st.variant), loadSummary(n, step)]); return { net: n, step, unit, summ }; }
      catch (e) { console.error(e); return { net: n, missing: true, error: e.message }; }
    }));
    if (token !== this.loadToken) return;      // superseded by a newer request
    this.loading = false;
    this.data = got;
    const dwd = got.find(d => d.dw);
    if (dwd) { this.dwRec = dwd.dwRec; this.syncDw(); }
    await this.refit();
    if (token !== this.loadToken) return;
    await this.refreshSeba();
  }
  cIdx(d) {
    if (d.unit.C === 1) return 0;
    const f = d.net.fidx || [...Array(d.unit.C).keys()], i = f.indexOf(this.st.c);
    return i >= 0 ? i : f.reduce((b, x, j) => Math.abs(x - this.st.c) < Math.abs(f[b] - this.st.c) ? j : b, 0);
  }
  buildG(d) {
    if (d.base) return this.buildBaseG(d);
    if (d.dw) return this.buildDwG(d);
    const { st, N } = this, K = st.K, KK = d.unit.K, L = d.unit.L, c = this.cIdx(d), w = d.summ.variants[st.variant].weight[c], v = d.unit.vecs, G = [];
    for (let l = 0; l < L; l++) {
      const g = new Float64Array(N * K);
      for (let k = 0; k < K; k++) {
        const off = ((c * KK + k) * L + l) * N;
        let nrm = 0; for (let i = 0; i < N; i++) nrm += v[off + i] * v[off + i];
        const s = Math.sqrt(Math.max(w[k][l], 0)) / (Math.sqrt(nrm) || 1);
        for (let i = 0; i < N; i++) g[i * K + k] = v[off + i] * s;
      }
      if (st.norm === "site") { let f = 0; for (let j = 0; j < g.length; j++) f += g[j] * g[j]; f = Math.sqrt(f) || 1; for (let j = 0; j < g.length; j++) g[j] /= f; }
      G.push(g);
    }
    return G;
  }
  // baselines: per-site coordinates (centred), per-site scale as chosen, then chained along depth by Procrustes
  // (site l rotated onto the already rotated site l - 1): the usual way to show an independent embedding per site
  buildBaseG(d) {
    const { st, N } = this, B = d.base, K = d.kind === "umap" ? 2 : Math.min(st.K, B.k), G = [];
    for (let l = 0; l < B.L; l++) {
      const g = new Float64Array(N * K);
      for (let k = 0; k < K; k++) { const off = (l * B.k + k) * N, sc = B.scale[l][k]; let mu = 0; for (let i = 0; i < N; i++) mu += B.q[off + i]; mu /= N; for (let i = 0; i < N; i++) g[i * K + k] = (B.q[off + i] - mu) * sc; }
      if (st.norm === "site") { let f = 0; for (let j = 0; j < g.length; j++) f += g[j] * g[j]; f = Math.sqrt(f) || 1; for (let j = 0; j < g.length; j++) g[j] /= f; }
      if (l) {
        const { R } = polar(crossTN(g, G[l - 1], N, K), K), y = new Float64Array(N * K);
        for (let i = 0; i < N; i++) for (let c = 0; c < K; c++) { let s = 0; for (let k = 0; k < K; k++) s += g[i * K + k] * R[k * K + c]; y[i * K + c] = s; }
        G.push(y);
      } else G.push(g);
    }
    return G;
  }
  // diffusion wavelets: three columns = the chosen scaling functions' raw values at each site (no per-site rescaling,
  // no rotation); an axis beyond the scale's functions stays 0 (a rank-1 or rank-2 band is drawn with fewer axes)
  buildDwG(d) {
    const { N } = this, W = d.dw, ax = this.dwAxes(d), G = [];
    d.dwAx = ax; d.dwPlot = this.dwPlotted(d);      // labels, hover and bars read these, never the live state
    for (let l = 0; l < W.L; l++) {
      const g = new Float64Array(N * 3);
      ax.forEach((s, c) => { if (s < 0) return; const off = (l * W.S + s) * N, sc = W.lv.scale[l][s]; for (let i = 0; i < N; i++) g[i * 3 + c] = W.q[off + i] * sc; });
      G.push(g);
    }
    return G;
  }
  // the functions on the axes of loaded wavelet data d (-1 = no such axis): the state's choice, limited to what d holds
  dwAxes(d) { const S = d.dw.S, n = Math.min(S, 3); return [0, 1, 2].map(a => a < n ? Math.min(this.st.wax[a], S - 1) : -1); }
  dwFns(d) { return d.dwRec.levels.find(x => x.j === d.dw.j).functions; }
  dwShown(d) { return [...new Set(d.dwAx.slice(0, d.dwPlot))]; }      // distinct functions on the drawn axes
  dwPlotted(d) { return Math.min(d.dw.S, this.st.three ? 3 : 2); }
  // the method of the data on screen (labels follow the drawing, not a state whose load is still pending)
  th() { return this.refD && this.drawnThree != null ? this.drawnThree : this.st.three; }      // 3D as drawn
  kD() { return this.refD ? this.drawnK ?? this.st.K : this.st.K; }      // the K of the drawing
  dm() { const d = this.refD; return d ? (d.dw ? "dw" : d.base ? d.kind : "modes") : this.st.method; }
  fixOn() { return this.st.fix || this.st.method === "dw" || !!this.refD?.dw; }
  // rows of network d at fractional site b (linear interpolation between neighbouring sites; used by the fits)
  rowsAt(G, b) {
    const L = G.length, l0 = Math.max(0, Math.min(L - 2, Math.floor(b))), a = Math.max(0, Math.min(1, b - l0));
    if (L === 1) return G[0];
    if (a === 0) return G[l0];
    const out = new Float64Array(G[0].length), g0 = G[l0], g1 = G[l0 + 1];
    for (let j = 0; j < out.length; j++) out[j] = (1 - a) * g0[j] + a * g1[j];
    return out;
  }
  // key of the rows G of loaded network d under the current state (everything buildG reads)
  gKey(d) { const st = this.st; return `${d.net.id}|${d.step}|${d.kind || "modes"}|${d.dw ? d.dw.j : ""}|${st.variant}|${d.unit ? this.cIdx(d) : ""}|${st.norm}|${d.dw ? "" : st.K}`; }
  // the per-site column bases of G (for DTW), cached by gKey
  qOf(d, K) {
    const k = "Q:" + this.gKey(d);
    if (!this.fitCache.has(k)) this.fitCache.set(k, d.G.map(g => colBasis(g, this.N, K)));
    return this.fitCache.get(k);
  }
  dtwKey(refD, d) { return `DTW:${this.gKey(refD)}>${this.gKey(d)}`; }
  dtwOf(refD, d, K) {
    const k = this.dtwKey(refD, d);
    if (!this.fitCache.has(k)) this.storeDtw(k, dtwCost(refD.G, d.G, this.N, K), refD.G.length, d.G.length);      // fallback: on the main thread
    return this.fitCache.get(k);
  }
  storeDtw(k, cost, La, Lb) {
    this.fitCache.set(k, { cost, map: dtwMap(cost, La, Lb) });
    if (this.fitCache.size > 400) this.fitCache.delete(this.fitCache.keys().next().value);
  }
  // compute in workers whatever DTW matches the current state needs, then fit and draw; a newer call supersedes it
  async refit() {
    if (!this.data) return;
    this.fitting = false;
    const tok = this.refitTok = (this.refitTok || 0) + 1, st = this.st, ok = this.data.filter(d => !d.missing), refD = ok.find(d => d.net.id === st.ref);
    if (refD && (st.dmode === "dtwsub" || (st.dmode === "dtw" && st.align === "none")) && !refD.dw && ok.length > 1) {
      const K = st.K, todo = [];
      refD.G = this.buildG(refD);
      for (const d of ok) { if (d === refD) continue; d.G = this.buildG(d); const k = this.dtwKey(refD, d); if (!this.fitCache.has(k)) todo.push({ d, k }); }
      if (todo.length) {
        $("emb-status").textContent = `matching depths for ${todo.length} network${todo.length > 1 ? "s" : ""}…`;
        this.fitting = true;
        try {
          const costs = await Promise.all(todo.map(({ d }) => runDtwWorker(refD.G, d.G, this.N, K)));
          if (tok !== this.refitTok) return;
          todo.forEach(({ d, k }, j) => this.storeDtw(k, costs[j], refD.G.length, d.G.length));
        } catch (e) { console.error(e); if (tok !== this.refitTok) return; }      // the synchronous fallback runs in recompute
        finally { if (tok === this.refitTok) this.fitting = false; }
      }
    }
    if (tok !== this.refitTok) return;
    this.recompute();
  }
  rotRows(g, R, K) { if (!R) return g; const N = this.N, y = new Float64Array(N * K); for (let i = 0; i < N; i++) for (let c = 0; c < K; c++) { let s = 0; for (let k = 0; k < K; k++) s += g[i * K + k] * R[k * K + c]; y[i * K + c] = s; } return y; }
  // the rotations for the current maps: generalised Procrustes (default) or each onto the reference; sets d.R, d.svMin
  fitRot(ok, refD, K, La) {
    const st = this.st, N = this.N, n = ok.length, ri = ok.indexOf(refD);
    for (const d of ok) { d.R = null; d.svMin = null; }
    if (n < 2 || st.align === "none" || refD.dw) return;
    const X = ok.map(d => d === refD ? d.G : Array.from({ length: La }, (_, a) => this.rowsAt(d.G, d.map[a])));
    const M = Array.from({ length: n }, () => new Array(n));
    const need = st.align === "gpa" ? (d, e) => e > d : (d, e) => e === ri && d !== ri;
    for (let d = 0; d < n; d++) for (let e = 0; e < n; e++) {
      if (!need(d, e) || M[d][e]) continue;
      const S = new Float64Array(K * K);
      for (let a = 0; a < La; a++) { const C = crossTN(X[d][a], X[e][a], N, K); for (let j = 0; j < S.length; j++) S[j] += C[j]; }
      const T = new Float64Array(K * K); for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) T[j * K + i] = S[i * K + j];
      M[d][e] = S; M[e][d] = T;
    }
    if (st.align === "gpa") {
      const g = gpa(M, n, K, ri);
      ok.forEach((d, j) => { d.R = j === ri ? null : g.R[j]; d.svMin = g.sv[j]; });
      this.fitInfo = { iters: g.iters };
    } else ok.forEach((d, j) => { if (j === ri) return; const p = polar(M[j][ri], K); d.R = p.R; d.svMin = p.sv[K - 1] / (p.sv[0] || 1); });
  }
  recompute() {
    const { st, N } = this, ok = this.data.filter(d => !d.missing), K = ok.some(d => d.dw) ? 3 : st.K;
    $("emb-tip").style.display = "none";      // a tooltip describes the drawing it was opened on
    const refD = ok.find(d => d.net.id === st.ref);
    if (!refD) {
      const bad = this.data.find(d => d.net.id === st.ref);
      $("emb-status").textContent = bad?.error ? `${bad.net.label} failed to load: ${bad.error}` : `${bad?.net.label || "The reference"}: ${bad?.reason || "no data for this view"}. Make another selected network the reference (★), or choose another view.`;
      $("emb-what").textContent = "";
      this.refD = null; this.panels = []; this.renderPanels(); this.legend();
      for (const id of ["emb-seba-card", "emb-dis-card", "emb-strip-card"]) $(id).hidden = true;
      this.syncDw(); return;
    }
    for (const d of ok) d.G = this.buildG(d);
    const La = refD.G.length;
    // depth matching (map[a] = fractional site of d matched to reference site a; the fits use it) and coordinates (one
    // K x K rotation per network, identity for the reference). Default DTW matches on the aligned positions themselves:
    // start from fractional depth, fit the rotations, warp each network's sites onto the reference's by DTW on the
    // relative residual |Y_ref(a) - Y_d(b)|^2 / |Y_ref(a)|^2, refit, and repeat once. "dtwsub" is the older DTW on
    // subspace distance (which ignores where points sit inside the K-dim space, and can misplace a whole network, e.g.
    // VGG-16 against ResNets); with no rotation, DTW falls back to it. mapDisp = the map smoothed, for the animation only
    const n = ok.length, ri = ok.indexOf(refD);
    const fracMap = d => d === refD ? Array.from({ length: La }, (_, a) => a) : Array.from({ length: La }, (_, a) => La === 1 ? 0 : a * (d.G.length - 1) / (La - 1));
    const aligned = st.dmode === "dtw" && st.align !== "none" && n > 1 && !refD.dw;
    const subDtw = !refD.dw && (st.dmode === "dtwsub" || (st.dmode === "dtw" && !aligned));
    for (const d of ok) { d.R = null; d.svMin = null; d.cost = null; }
    this.fitInfo = null;
    const fitKey = `FIT:${st.align}|${st.dmode}|${ok.map(d => this.gKey(d)).join(">")}|ref ${refD.net.id}`;
    const cached = this.fitCache.get(fitKey);
    if (cached) ok.forEach((d, j) => { d.map = cached.map[j]; d.R = cached.R[j]; d.svMin = cached.sv[j]; this.fitInfo = cached.info; });
    else {
      for (const d of ok) { if (subDtw && d !== refD) { const r = this.dtwOf(refD, d, K); d.cost = r.cost; d.map = r.map; } else d.map = fracMap(d); }
      this.fitRot(ok, refD, K, La);
      if (aligned) for (let round = 0; round < 2; round++) {
        let refNorm = refD.G.map(g => { let m = 0; for (const v of g) m += v * v; return m || 1; });
        for (const d of ok) {
          if (d === refD) continue;
          const Lb = d.G.length, Yb = d.G.map(g => this.rotRows(g, d.R, K)), cost = new Float64Array(La * Lb);
          for (let a0 = 0; a0 < La; a0++) for (let b0 = 0; b0 < Lb; b0++) { const x = refD.G[a0], y = Yb[b0]; let s2 = 0; for (let j = 0; j < x.length; j++) s2 += (x[j] - y[j]) ** 2; cost[a0 * Lb + b0] = s2 / refNorm[a0]; }
          d.cost = cost; d.map = dtwMap(cost, La, Lb);
        }
        this.fitRot(ok, refD, K, La);
      }
      this.fitCache.set(fitKey, { map: ok.map(d => d.map), R: ok.map(d => d.R), sv: ok.map(d => d.svMin), info: this.fitInfo });
    }
    for (const d of ok) d.mapDisp = st.dmode !== "frac" && d !== refD && !refD.dw ? smoothMap(d.map) : d.map;
    for (const d of ok) {
      const R = d.R;
      d.Y = R ? d.G.map(g => this.rotRows(g, R, K)) : d.G;
    }
    // disagreement with the reference per reference site, and overall
    for (const d of ok) {
      if (d === refD) continue;
      let num = 0, den = 0; d.dis = [];
      for (let a = 0; a < La; a++) {
        const y = this.rowsAt(d.Y, d.map[a]), x = refD.Y[a]; let n1 = 0, d1 = 0;
        for (let j = 0; j < x.length; j++) { n1 += (y[j] - x[j]) ** 2; d1 += x[j] * x[j]; }
        d.dis.push(d1 > 0 ? n1 / d1 : null); num += n1; den += d1;
      }
      d.resid = den > 0 ? num / den : null;
    }
    // axes: the reference's own modes (default), or PCA of the shared space (all shown networks, at their matched rows)
    let V; this.evals = null;
    this.flatPooled = st.method === "modes" && st.norm === "raw" && st.basis === "pooled" && n === 1;
    if (refD.dw || st.basis === "modes" || this.flatPooled) { V = new Float64Array(K * K); for (let i = 0; i < K; i++) V[i * K + i] = 1; }
    else {
      const R = new Float64Array(K * K), sites = st.basis === "pooled" ? [...Array(La).keys()] : [st.anchor];
      for (const d of ok) for (const a of sites) { const y = d === refD ? d.Y[a] : this.rowsAt(d.Y, d.map[a]), C = crossTN(y, y, N, K); for (let j = 0; j < R.length; j++) R[j] += C[j]; }
      const e = eigSym(R, K); V = e.V; this.evals = e.vals;
    }
    const ax = refD.dw ? [0, 1, 2] : refD.kind === "umap" ? [0, 1, 1] : st.ax.map(a => Math.max(0, Math.min(a, K - 1))), dims = refD.dw ? refD.dwPlot : st.three ? 3 : 2;
    const q995 = arr => { const s = Float32Array.from(arr).sort(); return s[Math.floor(0.995 * (s.length - 1))] || 1e-9; };
    for (const d of ok) {
      d.P = d.Y.map(y => { const p = new Float32Array(N * 3); for (let i = 0; i < N; i++) for (let t = 0; t < 3; t++) { let z = 0; for (let k = 0; k < K; k++) z += y[i * K + k] * V[k * K + ax[t]]; p[i * 3 + t] = z; } return p; });
      d.rowNorm = d.Y.map(y => { const r = new Float32Array(N); for (let i = 0; i < N; i++) { let s = 0; for (let k = 0; k < K; k++) s += y[i * K + k] ** 2; r[i] = Math.sqrt(s); } return r; });
      d.scaleBySite = d.P.map(p => { const r = new Float32Array(N); for (let i = 0; i < N; i++) { let s = 0; for (let t = 0; t < dims; t++) s += p[i * 3 + t] ** 2; r[i] = Math.sqrt(s); } return q995(r); });
    }
    this.scaleAll = Math.max(...ok.flatMap(d => d.scaleBySite));
    this.refD = refD; this.drawnK = K; this.drawnAx = ax.slice(); this.drawnBasis = st.basis; this.drawnThree = refD.dw ? refD.dwPlot === 3 : refD.kind !== "umap" && st.three;
    this.drawnAlign = st.align; this.drawnDmode = st.dmode;
    this.panels = this.data;
    if (refD.dw) this.syncDw();
    this.buildColours();
    this.renderPanels();
    this.drawAll();
  }

  // ------------------------------------------------ colours
  setPal(j) { const s = this.pal.sets; if (j < s.length) return hexRgb(s[j]); const [r, g, b] = hexRgb(s[j % s.length]); return [r * .55, g * .55, b * .55]; }
  plane() { if (this.st.method !== "modes") return -1; const mm = this.st.color.match(/^set(5|10)([as])$/); if (!mm) return -1; return (this.ref().sets || []).findIndex(s => s.k === +mm[1] && s.readout === mm[2]); }
  setLabel(d, p, l, i) { return d.unit.lab[((p * d.unit.C + this.cIdx(d)) * d.unit.L + l) * this.N + i]; }
  isSeba() { return this.st.method === "modes" && this.st.color === "seba"; }
  labelled() { return this.isSeba() || this.plane() >= 0; }
  labelOf(d, l, i) { return this.isSeba() ? (this.sebaReady(d) ? d.seba.lab[l * this.N + i] : -1) : this.setLabel(d, this.plane(), l, i); }
  sebaKey(d) { return `${this.st.r}|${this.st.variant}|${this.cIdx(d)}`; }
  sebaReady(d) { return !!(d.seba && d.seba.lab && d.seba.key === this.sebaKey(d)); }
  // compute (in a worker) whatever SEBA results the current state needs, then recolour; superseded runs are dropped
  async refreshSeba() {
    if (!this.isSeba() || !this.data) return;
    const ds = this.data.filter(d => !d.missing && d.unit), todo = ds.filter(d => !this.sebaReady(d));
    if (!todo.length) return;
    const token = this.sebaToken = (this.sebaToken || 0) + 1, data = this.data;
    $("emb-status").textContent = `computing SEBA sets (r = ${this.st.r}) for ${todo.length} network(s)…`;
    const res = await Promise.all(todo.map(d => this.sebaOf(d)));
    if (token !== this.sebaToken || data !== this.data) return;
    todo.forEach((d, j) => { d.seba = res[j]; });
    this.buildColours(); this.drawAll();
  }

  // ------------------------------------------------ SEBA on the stacked modes (one sparse basis over (site, image))
  // V = [constant, mode 1, ..., mode r-1] as vectors of length L*N (each mode's raw slices sqrt(w_kl) u_kl stacked by
  // site), re-orthonormalised (Gram-Schmidt; int8 rounding); then Froyland, Rock & Sakellariou's Algorithm 3.1 exactly
  // as seba.py (threshold 0.99/sqrt(p), polar update, sign by sum, max scaling, reliability order, clip at 0).
  sebaOf(d) {
    const r = this.st.r, key = this.sebaKey(d);
    d.sebaCache ??= {};
    if (d.sebaCache[key]) return d.sebaCache[key];
    const { N } = this, L = d.unit.L, KK = d.unit.K, c = this.cIdx(d), variant = this.st.variant, w = d.summ.variants[variant].weight[c], v = d.unit.vecs, p = L * N;
    if (r - 1 > KK) return (d.sebaCache[key] = Promise.resolve({ key, error: `r - 1 = ${r - 1} exceeds the ${KK} modes shipped` }));
    const V = new Float64Array(p * r);
    // the constant eigenfunction in the coordinates of the shipped slices: flat for the identity-link variants; for the
    // paper's matrix the slices are of g = B^{1/2} f (B = diag(1, 2, ..., 2, 1)), where the constant is B^{1/2} 1
    const cw = Array.from({ length: L }, (_, l) => variant === "paper" && l > 0 && l < L - 1 ? Math.SQRT2 : 1);
    const cn = Math.sqrt(N * cw.reduce((a, x) => a + x * x, 0));
    for (let l = 0; l < L; l++) for (let i = 0; i < N; i++) V[(l * N + i) * r] = cw[l] / cn;
    for (let k = 0; k < r - 1; k++) for (let l = 0; l < L; l++) {
      const off = ((c * KK + k) * L + l) * N; let nrm = 0; for (let i = 0; i < N; i++) nrm += v[off + i] * v[off + i];
      const sc = Math.sqrt(Math.max(w[k][l], 0)) / (Math.sqrt(nrm) || 1);
      for (let i = 0; i < N; i++) V[(l * N + i) * r + k + 1] = v[off + i] * sc;
    }
    for (let a = 0; a < r; a++) {      // modified Gram-Schmidt (int8 rounding of the shipped slices)
      for (let b = 0; b < a; b++) { let s = 0; for (let j = 0; j < p; j++) s += V[j * r + a] * V[j * r + b]; for (let j = 0; j < p; j++) V[j * r + a] -= s * V[j * r + b]; }
      let n = 0; for (let j = 0; j < p; j++) n += V[j * r + a] ** 2; n = Math.sqrt(n) || 1; for (let j = 0; j < p; j++) V[j * r + a] /= n;
    }
    const pr = runSebaWorker(V, p, r).then(res => {
      if (res.error) return { key, error: res.error };
      const S = res.S, lab = new Int8Array(p), count = Array.from({ length: r + 1 }, () => new Int32Array(L));
      for (let l = 0; l < L; l++) for (let i = 0; i < N; i++) {
        const j0 = l * N + i; let best = -1, bv = 0;
        for (let j = 0; j < r; j++) { const x = S[j0 * r + j]; if (x > bv) { bv = x; best = j; } }
        lab[j0] = best; count[best < 0 ? r : best][l]++;
      }
      return { key, lab, count, iters: res.iters, converged: res.converged, r };
    }).catch(e => { delete d.sebaCache[key]; return { key, error: e.message }; });
    return (d.sebaCache[key] = pr);
  }
  // colours across networks: each network's sets matched to the reference's greedily by overlap at matched sites
  matchSeba() {
    const refS = this.sebaReady(this.refD) ? this.refD.seba : null; if (!refS) return;
    refS.colour = Array.from({ length: refS.r }, (_, j) => j);
    for (const d of this.data) {
      if (d.missing || d === this.refD || !this.sebaReady(d)) continue;
      const r = d.seba.r, ov = Array.from({ length: r }, () => new Float64Array(refS.r)), La = this.refD.G.length;
      for (let a = 0; a < La; a++) { const b = Math.round(d.map[a]); for (let i = 0; i < this.N; i++) { const x = d.seba.lab[b * this.N + i], y = refS.lab[a * this.N + i]; if (x >= 0 && y >= 0) ov[x][y]++; } }
      const pairs = []; for (let x = 0; x < r; x++) for (let y = 0; y < refS.r; y++) pairs.push([ov[x][y], x, y]);
      pairs.sort((u, v) => v[0] - u[0]);
      const col = new Array(r).fill(-1), used = new Set();
      for (const [n, x, y] of pairs) { if (n <= 0 || col[x] >= 0 || used.has(y)) continue; col[x] = y; used.add(y); }
      let next = refS.r; for (let x = 0; x < r; x++) if (col[x] < 0) col[x] = next++;
      d.seba.colour = col;
    }
  }
  buildColours() {
    const { st, N } = this, grey = hexRgb(this.pal.unassigned), p = this.plane(), refD = this.refD, seba = this.isSeba();
    if (seba) this.matchSeba();
    let posCols = null;
    if (st.color !== "class" && p < 0 && !seba) {
      const P = refD.P[st.anchor], sc = refD.scaleBySite[st.anchor]; posCols = new Array(N);
      for (let i = 0; i < N; i++) { const x = P[i * 3] / sc, y = P[i * 3 + 1] / sc, r = Math.min(1, Math.hypot(x, y)), h = (Math.atan2(y, x) / (2 * Math.PI) + 1) % 1; posCols[i] = hsl2rgb(h, 0.25 + 0.7 * r, 0.62 - 0.17 * r); }
    }
    for (const d of this.data) {
      if (d.missing) continue;
      d.colCache = [];
      for (let l = 0; l < d.G.length; l++) {
        const cols = new Array(N), grp = new Int16Array(N);
        for (let i = 0; i < N; i++) {
          if (st.color === "class") { grp[i] = this.labels[i]; cols[i] = hexRgb(this.pal.classes[this.labels[i]]); }
          else if (seba) {     // grp = the displayed (matched) colour id, so legend clicks act on what is shown
            const g = this.sebaReady(d) ? d.seba.lab[l * N + i] : -1, cid = g < 0 ? -1 : d.seba.colour ? d.seba.colour[g] : g;
            grp[i] = cid; cols[i] = cid < 0 ? grey : this.setPal(cid);
          }
          else if (p >= 0) { const g = this.setLabel(d, p, l, i); grp[i] = g; cols[i] = g < 0 ? grey : this.setPal(g); }
          else { grp[i] = -2; cols[i] = posCols[i]; }
        }
        d.colCache.push({ cols, grp });
      }
    }
    this.legend();
  }
  // the legend is rebuilt on every change (depth, colouring, toggles); keyboard focus is carried across by item key
  legend() {
    const el = $("emb-legend"), a = document.activeElement, fk = a && el.contains(a) ? a.dataset.key : null;
    this.buildLegend();
    if (fk) (el.querySelector(`[data-key="${CSS.escape(fk)}"]`) || el.querySelector("button"))?.focus({ preventScroll: true });
  }
  buildLegend() {
    const el = $("emb-legend"); el.innerHTML = ""; if (!this.refD) return;
    const item = (sw, text, pressedOff, title, key) => {
      const b = document.createElement("button"); b.type = "button"; b.className = "emb-leg"; b.title = title; b.dataset.key = key;
      b.append(sw, text); if (pressedOff) b.classList.add("off"); el.append(b); return b;
    };
    const showHidden = () => {
      if (!this.hidden.size) return;
      const b = document.createElement("button"); b.type = "button"; b.className = "emb-leg emb-showhidden"; b.dataset.key = "showhidden";
      b.textContent = `${this.hidden.size} colour group${this.hidden.size > 1 ? "s" : ""} hidden · show all`;
      b.onclick = () => { this.hidden.clear(); this.legend(); this.drawAll(); };
      el.append(b);
    };
    const dot = c => { const i = document.createElement("i"); i.style.background = c; return i; };
    const mute = t => Object.assign(document.createElement("span"), { textContent: t, className: "emb-legnote" });
    const multi = this.panels.filter(d => !d.missing).length > 1;
    if (multi) {      // networks: colour (when colouring by network) and shape; click hides or shows, ★ = reference
      const row = document.createElement("div"); row.className = "emb-netleg"; el.append(row);
      const byNet = this.overlayOn() && this.st.ocol === "net";
      this.panels.forEach((d, k) => {
        if (d.missing) return;
        const cv = document.createElement("canvas"); cv.width = cv.height = 28; cv.style.width = cv.style.height = "14px";
        const g = cv.getContext("2d"); g.scale(2, 2);
        g.fillStyle = byNet || !this.overlayOn() ? rgba(this.netColour(k), 1) : css("--mute"); mark(g, k, 7, 7, 5); g.fill();
        const isRef = d === this.refD;
        const b = item(cv, ` ${d.net.short || d.net.label}${isRef ? " ★" : ""}`, this.hiddenNets.has(d.net.id),
          `${d.net.label}${isRef ? " (reference: sets the depth clock and the axes)" : ""}. Click: hide or show it in the plot.`, `net:${d.net.id}`);
        b.setAttribute("aria-pressed", String(!this.hiddenNets.has(d.net.id)));
        b.onclick = () => { this.hiddenNets.has(d.net.id) ? this.hiddenNets.delete(d.net.id) : this.hiddenNets.add(d.net.id); this.legend(); this.draw(); };
        const pair = document.createElement("span"); pair.className = "emb-legpair"; pair.append(b);
        if (!isRef) {
          const s = document.createElement("button"); s.type = "button"; s.className = "emb-leg emb-mkref"; s.textContent = "☆"; s.dataset.key = `ref:${d.net.id}`;
          s.title = `Make ${d.net.label} the reference (depth clock and axes)`; s.setAttribute("aria-label", s.title);
          s.onclick = async () => { this.setRef(d.net.id); this.clamp(); this.syncControls(); this.saveHash(); await this.load(); };
          pair.append(s);
        }
        row.append(pair);
      });
      el.append(mute("Click a network to hide or show it. ★ is the reference: its layers set the timeline and its modes the axes; click ☆ to make another network the reference."));
      if (byNet) return;
    }
    const p = this.plane(), refD = this.refD;
    let items = [];
    if (this.st.color === "class") items = this.m.classes.map((n, j) => ({ j, n, c: this.pal.classes[j] }));
    else if (this.isSeba()) {
      const S = this.sebaReady(refD) ? refD.seba : null, l = Math.round(this.st.depth);
      if (!S) { el.append(mute(refD.seba?.error && refD.seba.key === this.sebaKey(refD) ? `SEBA: ${refD.seba.error}` : "computing SEBA sets…")); return; }
      const seen = new Map(); for (let i = 0; i < this.N; i++) { const g = S.lab[l * this.N + i]; seen.set(g, (seen.get(g) || 0) + 1); }
      items = [...seen.keys()].sort((a, b) => a - b).map(j => ({ j, n: j < 0 ? `unassigned (${seen.get(j)})` : `set ${j + 1} (${seen.get(j)})`, c: j < 0 ? this.pal.unassigned : `rgb(${this.setPal(j).join(",")})` }));
      el.append(mute(`SEBA sets (r = ${S.r}, ${S.iters} iterations${S.converged ? "" : ", NOT converged"}) of ${refD.net.short || refD.net.label} at ${refD.net.sites[l]}${this.otherLoaded().length ? "; other networks' sets matched to these by overlap" : ""}:`));
    }
    else if (p >= 0) {
      const l = Math.round(this.st.depth), seen = new Map();
      for (let i = 0; i < this.N; i++) { const g = this.setLabel(refD, p, l, i); seen.set(g, (seen.get(g) || 0) + 1); }
      items = [...seen.keys()].sort((a, b) => a - b).map(j => ({ j, n: j < 0 ? `no label (${seen.get(j)})` : `set ${j + 1} (${seen.get(j)})`, c: j < 0 ? this.pal.unassigned : `rgb(${this.setPal(j).join(",")})` }));
      el.append(mute(`post-hoc k-means sets of the rank-8 readout, ${refD.net.short || refD.net.label} at ${refD.net.sites[l]}; set numbers are per network and per site:`));
    } else {
      const sw = document.createElement("i"); sw.className = "emb-wheel";
      const s = document.createElement("span"); s.className = "emb-leg static";
      s.append(sw, `colour = direction and distance from the centre in ${refD.net.label} at ${refD.net.sites[this.st.anchor]}, in the x/y axes`);
      el.append(s); showHidden(); return;
    }
    const grpRow = document.createElement("div"); grpRow.className = "emb-grpleg"; el.append(grpRow);
    for (const it of items) {
      const b = item(dot(it.c), it.n, this.hidden.has(it.j), "click: highlight these images (Shift adds); Alt-click: hide or show", `grp:${it.j}`);
      grpRow.append(b);
      const toggleHide = () => { this.hidden.has(it.j) ? this.hidden.delete(it.j) : this.hidden.add(it.j); this.legend(); this.drawAll(); };
      b.onkeydown = e => { if (e.altKey && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); toggleHide(); } };
      b.onclick = e => {
        if (e.altKey) { toggleHide(); return; }
        const grp = refD.colCache[Math.round(this.st.depth)].grp;
        if (!e.shiftKey) this.sel.fill(0);
        for (let k = 0; k < this.N; k++) if (grp[k] === it.j) this.sel[k] = 1;
        this.selChanged();
      };
    }
    showHidden();
  }
  // ------------------------------------------------ panels
  overlayOn() { return this.st.layout === "overlay" && this.panels.filter(d => !d.missing).length > 1; }
  renderPanels() {
    const wrap = $("emb-plots"), n = this.panels.length;
    wrap.innerHTML = ""; wrap.dataset.n = n; this.ov = null; delete wrap.dataset.ov;
    const missing = this.panels.filter(d => d.missing);
    if (this.overlayOn()) {
      const fig = document.createElement("figure"); fig.className = "emb-panel";
      const cap = document.createElement("figcaption"), cv = document.createElement("canvas");
      fig.append(cap, cv); wrap.append(fig); wrap.dataset.n = 1; wrap.dataset.ov = 1;
      this.ov = { overlay: true, fig, cap, cv };
      this.bindPlot(this.ov);
    } else for (const d of this.panels) {
      const fig = document.createElement("figure"); fig.className = "emb-panel";
      const cap = document.createElement("figcaption"), cv = document.createElement("canvas");
      fig.append(cap, cv); wrap.append(fig); d.fig = fig; d.cap = cap; d.cv = cv; d.capHtml = null;
      if (d.missing) { cv.hidden = true; fig.classList.add("emb-missing"); cap.textContent = `${d.net.label}: ${d.error ? "failed to load" : d.reason || "no data for this view"}`; continue; }
      this.bindPlot(d);
    }
    if (this.ov && missing.length) {
      const p = document.createElement("p"); p.className = "emb-hint emb-missnote";
      p.textContent = `Not shown: ${missing.map(d => `${d.net.short || d.net.label} (${d.error ? "failed to load" : d.reason || "no data"})`).join("; ")}.`;
      wrap.append(p);
    }
    const single = n === 1;
    $("emb-strip-card").hidden = !single; $("emb-dis-card").hidden = !this.otherLoaded().length;
    if (single) this.drawStripInit();
    this.drawTicks();
  }
  // site names under the depth slider (the reference's sites), as many as fit
  drawTicks() {
    const el = $("emb-ticks"); el.replaceChildren(); if (!this.refD) return;
    const sites = this.refD.net.sites, L = sites.length, every = Math.ceil(L / Math.max(2, Math.min(14, Math.floor((el.clientWidth || 600) / 46))));
    sites.forEach((s, l) => {
      if (l % every && l !== L - 1) return;
      if (l !== L - 1 && L - 1 - l < every && l) return;
      const t = document.createElement("span"); t.textContent = s; t.style.left = `${100 * l / Math.max(1, L - 1)}%`; t.dataset.l = l;
      if (l === 0) t.classList.add("first"); if (l === L - 1) t.classList.add("last");
      el.append(t);
    });
  }
  posOf(d) {          // fractional site of d at the current depth (smoothed map: animation only)
    return d.mapDisp.length === 1 ? d.mapDisp[0] : Math.max(0, Math.min(d.P.length - 1, hermAt(d.mapDisp, this.st.depth)));
  }
  // positions at fractional site b: monotone cubic between neighbouring sites (passes through every site, no overshoot)
  frame(d) {
    const b = this.posOf(d), P = d.P, L = P.length, l0 = Math.max(0, Math.min(L - 2, Math.floor(b))), a = Math.max(0, Math.min(1, b - l0)), N = this.N;
    if (L === 1) return { pts: P[0], b, scale: this.fixOn() ? this.scaleAll : d.scaleBySite[0] };
    const out = new Float32Array(N * 3), pm = l0 > 0 ? P[l0 - 1] : null, p0 = P[l0], p1 = P[l0 + 1], pp = l0 + 2 < L ? P[l0 + 2] : null;
    if (a < 1e-6) out.set(p0); else if (a > 1 - 1e-6) out.set(p1);
    else for (let j = 0; j < out.length; j++) out[j] = herm(pm ? pm[j] : undefined, p0[j], p1[j], pp ? pp[j] : undefined, a);
    return { pts: out, b, scale: this.fixOn() ? this.scaleAll : (1 - a) * d.scaleBySite[l0] + a * d.scaleBySite[l0 + 1] };
  }
  projector(w, h, scale, three = this.th()) {      // as the drawn data were built
    const R = Math.min(w, h) * 0.46 / scale, cx = w / 2, cy = h / 2;
    if (!three) return (x, y) => [cx + R * x, cy - R * y, 0];
    const { yaw, pitch } = this.rot, cyw = Math.cos(yaw), syw = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    return (x, y, z) => { const x1 = cyw * x + syw * z, z1 = -syw * x + cyw * z, y2 = cp * y - sp * z1, z2 = sp * y + cp * z1; return [cx + R * x1, cy - R * y2, z2 / scale]; };
  }
  fit(cv) {
    const dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
    const g = cv.getContext("2d", { willReadFrequently: cv.id === "emb-occ" }); g.setTransform(dpr, 0, 0, dpr, 0, 0); return { g, w, h };
  }
  axisNames() {
    const st = this.st, tot = this.evals ? this.evals.reduce((x, y) => x + Math.max(y, 0), 0) : 0;
    if (this.refD?.dw) { const d = this.refD, fs = this.dwFns(d); return d.dwAx.map((s, a) => s < 0 || a >= d.dwPlot ? "" : this.dwLabel(fs[s], d.net.sites, true)); }
    if (this.dm() === "umap") return ["UMAP axis 1 (after rotation)", "UMAP axis 2 (after rotation)", ""];
    const axD = this.refD && this.drawnAx ? this.drawnAx : st.ax, basis = this.refD && this.drawnBasis ? this.drawnBasis : st.basis;      // as drawn
    return axD.map(a => basis === "modes" || this.flatPooled ? `mode ${a + 1}` : `PC${a + 1}${this.evals ? ` (${(100 * this.evals[a] / tot).toFixed(0)}%)` : ""}`);
  }
  drawAll() { this.draw(); if (this.panels.length === 1) this.drawStrip(); else this.drawDis(); this.drawSeba(); this.status(); }
  drawSeba() {
    const card = $("emb-seba-card"), S = this.refD && this.sebaReady(this.refD) ? this.refD.seba : null, on = this.isSeba() && !!S;
    card.hidden = !on; if (!on || document.body.dataset.tab !== "embedding") return;
    const cv = $("emb-seba"), { g, w, h } = this.fit(cv), sites = this.refD.net.sites, L = sites.length, N = this.N;
    const padL = 34, padR = 90, padT = 8, padB = 18, X = l => padL + (w - padL - padR) * l / Math.max(1, L - 1), Y = v => padT + (h - padT - padB) * (1 - v);
    g.fillStyle = css("--surface"); g.fillRect(0, 0, w, h); g.strokeStyle = css("--line"); g.fillStyle = css("--mute"); g.font = "10px system-ui, sans-serif"; g.lineWidth = 1;
    for (const v of [0, 0.5, 1]) { g.beginPath(); g.moveTo(padL, Y(v)); g.lineTo(w - padR, Y(v)); g.stroke(); g.textAlign = "right"; g.fillText(`${v * 100}%`, padL - 4, Y(v) + 3); }
    g.textAlign = "center"; const every = Math.ceil(L / Math.max(1, Math.floor((w - padL - padR) / 34)));
    sites.forEach((s, l) => { if (l % every === 0 || l === L - 1) g.fillText(s, X(l), h - 4); });
    g.textAlign = "left";
    for (let j = 0; j <= S.r; j++) {
      const un = j === S.r, c = un ? hexRgb(this.pal.unassigned) : this.setPal(j);
      g.strokeStyle = rgba(c, 1); g.lineWidth = un ? 1.2 : 1.8; g.setLineDash(un ? [4, 3] : []); g.beginPath();
      for (let l = 0; l < L; l++) { const v = S.count[j][l] / N; l ? g.lineTo(X(l), Y(v)) : g.moveTo(X(l), Y(v)); }
      g.stroke(); g.setLineDash([]);
      g.fillStyle = rgba(c, 1); g.fillText(un ? "unassigned" : `set ${j + 1}`, w - padR + 8, padT + 10 + 12 * j);
    }
    const x = X(this.st.depth); g.strokeStyle = css("--accent"); g.lineWidth = 1.5; g.beginPath(); g.moveTo(x, padT); g.lineTo(x, h - padB); g.stroke();
  }
  draw() {
    if (!this.refD || document.body.dataset.tab !== "embedding") return;
    if (this.ov) this.drawOverlay();
    else for (const d of this.panels) { if (d.fig) d.fig.hidden = this.hiddenNets.has(d.net.id) && this.panels.length > 1; if (!d.missing && !d.fig?.hidden) this.drawPanel(d); }
    const ref = this.refD.net, lc = Math.round(this.st.depth), s = this.st.depth;
    const near = Math.abs(s - lc) < 0.02, L = ref.sites.length;
    $("emb-sitehead").textContent = near ? ref.sites[lc] : `${ref.sites[Math.floor(s)]} → ${ref.sites[Math.min(L - 1, Math.floor(s) + 1)]}`;
    $("emb-sitesub").textContent = `layer ${near ? lc + 1 : (s + 1).toFixed(1)} of ${L}${this.panels.length > 1 ? ` of ${ref.short || ref.label} ★` : ""}`;
    $("emb-depth").setAttribute("aria-valuetext", `${near ? ref.sites[lc] : $("emb-sitehead").textContent}, site ${lc + 1} of ${L}`);
    if (this.panels.length === 1) [...$("emb-strip").children].forEach((f, l) => f.classList.toggle("on", l === lc));
    [...$("emb-ticks").children].forEach(t => t.classList.toggle("on", +t.dataset.l === lc && near));
    this.drawDisCursor(); if (this.isSeba()) this.drawSeba();
  }
  axes(g, proj, scale, names, w, small) {
    g.strokeStyle = css("--line"); g.lineWidth = 1; g.fillStyle = css("--mute"); g.font = "11px system-ui, sans-serif";
    const ends = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].slice(0, this.refD.dw ? this.refD.dwPlot : this.th() ? 3 : 2);
    ends.forEach((e, k) => { const a = proj(-e[0] * scale, -e[1] * scale, -e[2] * scale), z = proj(e[0] * scale, e[1] * scale, e[2] * scale); g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(z[0], z[1]); g.stroke(); if (!small || k < 2) { const tw = g.measureText(names[k]).width; g.fillText(names[k], Math.min(z[0] + 4, w - tw - 2), Math.max(12, z[1] - 4)); } });
  }
  drawPanel(d) {
    const { N } = this, { g, w, h } = this.fit(d.cv);
    g.fillStyle = css("--surface"); g.fillRect(0, 0, w, h);
    const { pts, b, scale } = this.frame(d), proj = this.projector(w, h, scale);
    this.axes(g, proj, scale, this.axisNames().map(n => d.dw && w < 560 ? n.split(" (")[0] : n), w, this.panels.length >= 4);
    const lc = Math.max(0, Math.min(d.P.length - 1, Math.round(b))), { cols, grp } = d.colCache[lc];
    const sc = new Float32Array(N * 2), zz = new Float32Array(N), order = [...Array(N).keys()];
    for (let i = 0; i < N; i++) { const s = proj(pts[i * 3], pts[i * 3 + 1], pts[i * 3 + 2]); sc[i * 2] = s[0]; sc[i * 2 + 1] = s[1]; zz[i] = s[2]; }
    d.screen = sc;
    const sel = this.sel, nSel = this.nSel;
    if (this.th()) order.sort((x, y) => zz[x] - zz[y]); else order.sort((x, y) => sel[x] - sel[y] || ((x * 7919) % N) - ((y * 7919) % N));
    const r = Math.max(1.3, Math.min(3.2, w / 330));
    for (const i of order) {
      if (this.hidden.has(grp[i])) continue;
      const a = nSel && !sel[i] ? 0.12 : this.th() ? 0.45 + 0.5 * Math.max(0, Math.min(1, (zz[i] + 1) / 2)) : 0.85;
      g.fillStyle = rgba(cols[i], a); g.beginPath(); g.arc(sc[i * 2], sc[i * 2 + 1], nSel && sel[i] ? r + 0.8 : r, 0, 7); g.fill();
      if (nSel && sel[i]) { g.strokeStyle = css("--fg"); g.lineWidth = 0.6; g.stroke(); g.lineWidth = 1; }
    }
    this.drawBox(g, d);
    // caption: network, matched site, score, fit quality
    const site = this.siteName(d), multi = this.panels.length > 1;
    const extra = d === this.refD ? (multi ? " · reference ★" : "") : d.resid != null ? ` · residual vs reference ${d.resid.toFixed(2)}${this.drawnAlign === "none" ? " (no rotation)" : ""}${d.svMin != null && d.svMin < 0.05 ? " (weak fit)" : ""}` : "";
    const acc = this.accuracy(d.net), step = this.panelStep(d), capAcc = d.net.score !== undefined ? scoreShort(d.net) : acc;
    const note = d.net.note ? `<br><span class="emb-hint emb-netnote">class token: no direct loss in pretraining</span>` : "";
    const sw = multi ? `<i class="emb-capsw" style="background:${rgba(this.netColour(this.panels.indexOf(d)), 1)}"></i>` : "";
    const cap = `${sw}<b>${d.net.label}</b> · ${site}${step}<br><span class="emb-hint">${capAcc}${extra}</span>${note}`;
    d.cap.title = `${d.net.label} · ${site}${step} · ${acc}${extra}${d.net.training ? ` · ${d.net.training}` : ""}${d.net.note ? ` · ${d.net.note}` : ""}`;
    if (d.capHtml !== cap) { d.cap.innerHTML = cap; d.capHtml = cap; }
  }
  drawBox(g, d) { if (d.box) { g.strokeStyle = css("--accent"); g.setLineDash([4, 3]); g.strokeRect(Math.min(d.box.x0, d.box.x1), Math.min(d.box.y0, d.box.y1), Math.abs(d.box.x1 - d.box.x0), Math.abs(d.box.y1 - d.box.y0)); g.setLineDash([]); } }
  siteName(d) {
    const b = this.posOf(d), L = d.P.length, near = Math.abs(b - Math.round(b)) < 0.02;
    return near ? d.net.sites[Math.round(b)] : `${d.net.sites[Math.floor(b)]} → ${d.net.sites[Math.min(L - 1, Math.floor(b) + 1)]}`;
  }
  // ---- all networks in one plot: each network at its matched site, in the reference's (rotated) coordinates
  // ---- all networks in one plot: each network at its matched site, in the shared (rotated) coordinates
  ovMembers() { return this.panels.map((d, k) => ({ d, k })).filter(({ d }) => !d.missing && !this.hiddenNets.has(d.net.id)); }
  drawOverlay() {
    const { st, N } = this, ov = this.ov, { g, w, h } = this.fit(ov.cv), mem = this.ovMembers();
    g.fillStyle = css("--surface"); g.fillRect(0, 0, w, h);
    const frames = mem.map(({ d }) => this.frame(d));
    const scale = st.fix ? this.scaleAll : Math.max(...frames.map(f => f.scale), 1e-9);
    const proj = this.projector(w, h, scale);
    this.axes(g, proj, scale, this.axisNames(), w, false);
    const sel = this.sel, nSel = this.nSel, many = mem.length > 6, r = Math.max(1.3, Math.min(3.2, w / 320)) * (many ? 0.8 : 1);
    ov.screens = [];
    const byNet = st.ocol === "net";
    const lcs = mem.map(({ d }) => Math.max(0, Math.min(d.P.length - 1, Math.round(this.posOf(d)))));
    const netCol = mem.map(m => this.netColour(m.k));
    mem.forEach((m, j) => { const sc = new Float32Array(N * 2), zz = new Float32Array(N), p = frames[j].pts; for (let i = 0; i < N; i++) { const q = proj(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]); sc[i * 2] = q[0]; sc[i * 2 + 1] = q[1]; zz[i] = q[2]; } ov.screens.push({ d: m.d, k: m.k, sc, zz, lc: lcs[j] }); });
    const visible = (j, i) => !this.hidden.has(mem[j].d.colCache[lcs[j]].grp[i]);
    // interleave networks image by image (fixed pseudo-random order), so no network is always painted on top
    const order = [...Array(N).keys()].sort((x, y) => sel[x] - sel[y] || ((x * 7919) % N) - ((y * 7919) % N));
    const base = nSel ? 0.08 : Math.max(0.35, 0.7 - 0.04 * mem.length);
    for (const i of order) {
      ov.screens.forEach((s, j) => {
        if (!visible(j, i)) return;
        const a = nSel && sel[i] ? 0.95 : this.th() ? base * (0.6 + 0.4 * Math.max(0, Math.min(1, (s.zz[i] + 1) / 2))) : base;
        g.fillStyle = rgba(byNet ? netCol[j] : mem[j].d.colCache[lcs[j]].cols[i], a);
        mark(g, s.k, s.sc[i * 2], s.sc[i * 2 + 1], nSel && sel[i] ? r + 0.8 : r); g.fill();
      });
    }
    this.drawBox(g, ov);
    const sites = mem.map(({ d }) => `${d.net.short || d.net.label} ${this.siteName(d)}${this.panelStep(d)}`).join(" · ");
    ov.cap.title = sites;
    const cap = `<span class="emb-hint">${sites}</span>`;
    if (ov.capHtml !== cap) { ov.cap.innerHTML = cap; ov.capHtml = cap; }
  }
  rotateBy(dyaw, dpitch) {
    this.rot.yaw += dyaw; this.rot.pitch = Math.max(-1.5, Math.min(1.5, this.rot.pitch + dpitch));
    this.draw(); if (this.panels.length === 1) this.drawStrip();
  }
  resetRotation() { this.rot = { yaw: 0.6, pitch: 0.35 }; this.draw(); if (this.panels.length === 1) this.drawStrip(); }
  bindPlot(d) {
    const cv = d.cv;
    // focusable, so the 3D view can be rotated from the keyboard; the keys act only while the plot has focus, and only
    // in 3D (in 2D the arrows keep stepping through depth)
    cv.tabIndex = 0;
    cv.setAttribute("aria-label", `${d.overlay ? "All shown networks in one plot" : d.net.label}: scatter plot of the probe images. In 3D, arrow keys rotate the view and R resets it.`);
    cv.addEventListener("keydown", e => {
      if (!this.th() || e.ctrlKey || e.metaKey || e.altKey) return;
      const step = e.shiftKey ? 0.35 : 0.12, k = e.key;
      if (k === "ArrowLeft") this.rotateBy(-step, 0); else if (k === "ArrowRight") this.rotateBy(step, 0);
      else if (k === "ArrowUp") this.rotateBy(0, -step); else if (k === "ArrowDown") this.rotateBy(0, step);
      else if (k === "r" || k === "R" || k === "0" || k === "Home") this.resetRotation();
      else return;
      e.preventDefault(); e.stopPropagation();
    });
    cv.addEventListener("pointerdown", e => {
      $("emb-tip").style.display = "none";
      // touch, unless "Swipe on plot: Select / rotate" is on: the page scrolls (CSS touch-action), a tap shows an image
      if (e.pointerType === "touch" && !this.touchSel) { this.drag = { d, x: e.clientX, y: e.clientY, scroll: true, moved: false }; return; }
      const r = cv.getBoundingClientRect(); cv.setPointerCapture(e.pointerId);
      this.drag = { d, x: e.clientX, y: e.clientY, yaw: this.rot.yaw, pitch: this.rot.pitch, shift: e.shiftKey, moved: false };
      if (!this.th()) d.box = { x0: e.clientX - r.left, y0: e.clientY - r.top, x1: e.clientX - r.left, y1: e.clientY - r.top };
    });
    cv.addEventListener("pointermove", e => {
      const dr = this.drag; if (!dr) return this.hover(d, e);
      if (dr.scroll) { if (Math.abs(e.clientX - dr.x) + Math.abs(e.clientY - dr.y) > 8) dr.moved = true; return; }
      const r = cv.getBoundingClientRect();
      if (Math.abs(e.clientX - dr.x) + Math.abs(e.clientY - dr.y) > 3) dr.moved = true;
      if (this.th()) { this.rot.yaw = dr.yaw + (e.clientX - dr.x) * 0.01; this.rot.pitch = Math.max(-1.5, Math.min(1.5, dr.pitch + (e.clientY - dr.y) * 0.01)); this.draw(); }
      else { d.box.x1 = e.clientX - r.left; d.box.y1 = e.clientY - r.top; d.overlay ? this.drawOverlay() : this.drawPanel(d); }
    });
    const up = e => {
      const dr = this.drag; if (!dr) return; this.drag = null;
      if (dr.scroll) { if (!dr.moved && e.type === "pointerup") this.hover(d, e); return; }
      // a tap (touch or pen, no drag) shows the nearest image, as hovering does with a mouse
      if (!dr.moved && e.type === "pointerup" && e.pointerType !== "mouse" && !this.th()) { d.box = null; this.draw(); this.hover(d, e); return; }
      if (!this.th() && d.box && dr.moved) {
        const b = d.box, [x0, x1] = [Math.min(b.x0, b.x1), Math.max(b.x0, b.x1)], [y0, y1] = [Math.min(b.y0, b.y1), Math.max(b.y0, b.y1)];
        if (!dr.shift) this.sel.fill(0);
        const srcs = d.overlay ? d.screens.map(s => ({ sc: s.sc, grp: s.d.colCache[s.lc].grp })) : [{ sc: d.screen, grp: d.colCache[Math.max(0, Math.min(d.P.length - 1, Math.round(this.posOf(d))))].grp }];
        for (const { sc, grp } of srcs) for (let i = 0; i < this.N; i++) { const x = sc[i * 2], y = sc[i * 2 + 1]; if (x >= x0 && x <= x1 && y >= y0 && y <= y1 && !this.hidden.has(grp[i])) this.sel[i] = 1; }
        d.box = null; this.selChanged(); return;
      }
      d.box = null; if (this.th() && dr.moved && this.panels.length === 1) this.drawStrip(); this.draw();
    };
    cv.addEventListener("pointerup", up); cv.addEventListener("pointercancel", up);
    cv.addEventListener("pointerleave", e => { if (e.pointerType === "mouse") $("emb-tip").style.display = "none"; });
  }
  hover(d0, e) {
    const tip = $("emb-tip"), r = d0.cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    if (d0.overlay && (!d0.screens || this.st.show === "centroids")) { tip.style.display = "none"; return; }
    const srcs = d0.overlay ? d0.screens.map(s => ({ d: s.d, sc: s.sc, lc: s.lc })) : d0.screen ? [{ d: d0, sc: d0.screen, lc: Math.max(0, Math.min(d0.P.length - 1, Math.round(this.posOf(d0)))) }] : [];
    let best = -1, bd = 64, d = null, lc = 0;
    for (const s of srcs) { const grp = s.d.colCache[s.lc].grp; for (let i = 0; i < this.N; i++) { if (this.hidden.has(grp[i])) continue; const q = (s.sc[i * 2] - x) ** 2 + (s.sc[i * 2 + 1] - y) ** 2; if (q < bd) { bd = q; best = i; d = s.d; lc = s.lc; } } }
    if (best < 0) { tip.style.display = "none"; return; }
    const cv = document.createElement("canvas"); cv.width = cv.height = 32;
    if (this.sprite) { const c = this.m.sprite_cols; cv.getContext("2d").drawImage(this.sprite, (best % c) * 32, Math.floor(best / c) * 32, 32, 32, 0, 0, 32, 32); }
    const txt = document.createElement("div");
    const setTxt = this.labelled() ? (() => { const g = this.labelOf(d, lc, best); return g < 0 ? (this.isSeba() ? "unassigned" : "no label") : `set ${g + 1}`; })() : null;
    const dwTxt = d.dw ? d.dwAx.slice(0, d.dwPlot).map((s, a) => `${"xyz"[a]} = ${this.dwFns(d)[s].id}: ${(d.dw.q[(lc * d.dw.S + s) * this.N + best] * d.dw.lv.scale[lc][s]).toExponential(2)}`).join("<br>") : null;
    const between = Math.abs(this.posOf(d) - lc) > 1e-9;
    txt.innerHTML = `<b>${this.m.classes[this.labels[best]]}</b> · image ${best}<br>${d.net.label}, ${d.net.sites[lc]}: ` + (dwTxt ? `raw values${between ? " at this nearest site (the dot is between sites)" : ""}<br>${dwTxt}` : `row norm ${fmt(d.rowNorm[lc][best])}`) + (setTxt ? `<br>${setTxt}` : "");
    tip.replaceChildren(cv, txt); tip.style.display = "flex";
    const host = $("emb-tip").offsetParent?.getBoundingClientRect() || { left: 0, top: 0, width: innerWidth };
    tip.style.left = Math.max(4, Math.min(host.width - 240, e.clientX - host.left + 14)) + "px"; tip.style.top = (e.clientY - host.top + 14) + "px";
  }
  selChanged() { this.nSel = this.sel.reduce((a, b) => a + b, 0); this.drawAll(); }

  // ------------------------------------------------ strip (one network), occupancy, disagreement chart, status
  drawStripInit() {
    const strip = $("emb-strip"), d = this.panels[0]; strip.innerHTML = ""; if (d.missing) return;
    strip.style.setProperty("--n", d.net.sites.length);
    d.net.sites.forEach((s, l) => {
      const f = document.createElement("figure"), cv = document.createElement("canvas"), cap = document.createElement("figcaption");
      cap.textContent = s; f.append(cv, cap); strip.append(f);
      f.onclick = () => { this.stop(); this.st.depth = l; $("emb-depth").value = l; this.legend(); this.draw(); this.saveHash(); };
    });
  }
  drawStrip() {
    const d = this.panels[0]; if (!d || d.missing || document.body.dataset.tab !== "embedding") return;
    [...$("emb-strip").children].forEach((f, l) => {
      const { g, w, h } = this.fit(f.querySelector("canvas"));
      g.fillStyle = css("--surface"); g.fillRect(0, 0, w, h);
      const proj = this.projector(w, h, this.fixOn() ? this.scaleAll : d.scaleBySite[l]), p = d.P[l], { cols, grp } = d.colCache[l];
      for (let pass = 0; pass < 2; pass++) for (let i = 0; i < this.N; i++) {
        if (this.hidden.has(grp[i]) || (pass === 0) === !!(this.nSel && this.sel[i])) continue;
        const s = proj(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]); g.fillStyle = rgba(cols[i], this.nSel && !this.sel[i] ? 0.1 : 0.8); g.fillRect(s[0] - 0.9, s[1] - 0.9, 1.8, 1.8);
      }
    });
  }
  netColour(j) { return this.setPal(j); }
  drawDis() {
    const card = $("emb-dis-card"), others = this.otherLoaded();
    if (!others.length || document.body.dataset.tab !== "embedding") return;
    $("emb-dis-sum").textContent = "";
    $("emb-dis-what").innerHTML = `How far each network's images sit from where the reference (★) puts them, after the alignment, at each layer
      of the reference: 0 = the same positions; 1 = as far off as the reference's points are from the centre. Lower means the
      networks represent the images more alike. In detail: relative residual Σ|Y<sub>B</sub> − Y<sub>ref</sub>|² / Σ|Y<sub>ref</sub>|² at each site of the reference, over all ${this.kD()} dimensions, ` +
      `after the rotation (${ALIGN_TXT[this.drawnAlign]}).` +
      (this.fitInfo ? ` Generalised Procrustes: ${this.fitInfo.iters} sweeps.` : "") +
      (others.some(d => d.svMin != null && d.svMin < 0.05) ? " A weak fit (smallest/largest singular value of the cross-covariance under 0.05) means some rotation directions are barely constrained." : "");
    if (!card.open) { this.disBase = null; return; }
    const cv = $("emb-dis"), { g, w, h } = this.fit(cv), sites = this.refD.net.sites, L = sites.length;
    const padL = 34, padR = Math.min(260, Math.max(120, w * 0.36)), padT = 8, padB = 18;
    const ymax = Math.max(0.5, ...others.flatMap(d => d.dis.filter(v => v != null)));
    g.fillStyle = css("--surface"); g.fillRect(0, 0, w, h);
    const X = l => padL + (w - padL - padR) * l / Math.max(1, L - 1), Y = v => padT + (h - padT - padB) * (1 - v / ymax);
    g.strokeStyle = css("--line"); g.fillStyle = css("--mute"); g.font = "10px system-ui, sans-serif"; g.lineWidth = 1;
    for (const v of [0, ymax / 2, ymax]) { g.beginPath(); g.moveTo(padL, Y(v)); g.lineTo(w - padR, Y(v)); g.stroke(); g.textAlign = "right"; g.fillText(v.toFixed(2), padL - 4, Y(v) + 3); }
    g.textAlign = "center"; const every = Math.ceil(L / Math.max(1, Math.floor((w - padL - padR) / 34)));
    sites.forEach((s, l) => { if (l % every === 0 || l === L - 1) g.fillText(s, X(l), h - 4); });
    g.textAlign = "left";
    others.forEach((d, j) => {
      const c = this.netColour(this.panels.indexOf(d)); g.strokeStyle = rgba(c, 0.95); g.lineWidth = 1.8; g.beginPath();
      d.dis.forEach((v, l) => { if (v == null) return; l ? g.lineTo(X(l), Y(v)) : g.moveTo(X(l), Y(v)); }); g.stroke();
      g.fillStyle = rgba(c, 1); g.fillText(`${d.net.short || d.net.label} (${fmt(d.resid)})`, w - padR + 8, padT + 10 + 14 * j);
    });
    this.disBase = g.getImageData(0, 0, cv.width, cv.height); this.disGeom = { X }; this.drawDisCursor();
  }
  drawDisCursor() {
    if (!this.disBase || !this.otherLoaded().length || !$("emb-dis-card").open) return;
    const cv = $("emb-dis"), g = cv.getContext("2d"); g.putImageData(this.disBase, 0, 0);
    const x = this.disGeom.X(this.st.depth); g.strokeStyle = css("--accent"); g.lineWidth = 1.5; g.beginPath(); g.moveTo(x, 6); g.lineTo(x, cv.clientHeight - 16); g.stroke();
  }
  // one plain-text description of the view, used by the line above the plots and the GIF header, so both name the
  // same fits (every post-hoc step in use)
  describe() {
    const st = this.st, d = this.refD, refS = d.net.short || d.net.label;
    const others = this.otherLoaded(), multi = others.length > 0;
    const missing = this.panels.filter(x => x.missing).map(x => x.net.short || x.net.label);
    const dmm = this.dm(), base = dmm === "pca" || dmm === "umap", bname = dmm === "pca" ? "PCA" : "UMAP";
    const mixedSteps = others.some(x => x.step !== d.step);
    const checkpoint = d.net.fixed || d.step === d.net.steps.at(-1) ? "final weights" : `${refS} at step ${d.step.toLocaleString("en")}${mixedSteps ? ", others final" : ""}`;
    const W = d.dw ? d.dwRec.levels.find(x => x.j === d.dw.j) : null, Wk = W ? d.net.dw.levels.findIndex(x => x.j === W.j) + 1 : 0;
    const kind = W ? this.dwCaption(d, W, Wk, false) + "."
      : base ? `${bname} baseline: each site separately, chained along depth by Procrustes` : `Through-depth modes, K = ${this.kD()}`;
    const axes = W ? "" : this.drawnBasis === "modes" ? `axes: the first modes of ${refS}` : `axes: PCA of the shared space${this.drawnBasis === "anchor" ? ` at ${d.net.sites[st.anchor]}` : ""}`;
    const dm = this.drawnDmode === "dtw" ? (this.drawnAlign === "none" ? "DTW on subspace distance (no rotation to match positions with)" : "DTW on the aligned positions") + " (smoothed for the animation)" : this.drawnDmode === "dtwsub" ? "DTW on subspace distance (smoothed for the animation)" : "fractional depth";
    const fits = !multi ? null : `depths matched to ${refS} ★ by ${dm}; ${ALIGN_TXT[this.drawnAlign]}`;
    const colour = this.overlayOn() && st.ocol === "net" ? "network" : st.color === "class" ? "CIFAR class" : st.color === "pos" ? `position in ${refS} at ${d.net.sites[st.anchor]}`
      : st.color === "seba" ? `SEBA sets, r = ${st.r} (post-hoc)` : "k-means sets (post-hoc, per network and site)";
    return { kind, axes, fits, checkpoint, mixedSteps, missing, colour };
  }
  panelStep(d) {
    if (d.net.fixed) return "";
    return d.step !== d.net.steps.at(-1) ? ` · step ${d.step.toLocaleString("en")}` : "";
  }
  accuracy(n) { return n.score !== undefined ? scoreLong(n) : !scoreTxt(n) ? "" : `${GROUPS[n.group] ? GROUPS[n.group].score + ":" : "final acc"} ${scoreTxt(n)}`; }
  // visible under "what is plotted" whenever a published 224 px network is drawn
  preNote() {
    const pre = this.panels.filter(x => x.net.group === "pre");
    if (!pre.length) return "";
    const notes = pre.filter(x => x.net.note).map(x => `${x.net.short}: class token gets no direct loss in pretraining`).join("; ");
    return `<div title="${pre.map(x => `${x.net.short}: ${scoreLong(x.net)}`).join("; ")}">${"<span class=\"emb-badge\">224 px</span>"} These networks saw the probe images upsampled from 32 to 224 px; dots show the 32 px originals. Their scores are ImageNet-1k top-1, not accuracy on these images${notes ? `. ${notes}` : ""}.</div>`;
  }
  otherLoaded() { return this.refD ? this.panels.filter(x => !x.missing && x !== this.refD) : []; }
  // what is plotted (one line above the plot, every post-hoc fit named) and the details line under it
  status() {
    if (!this.refD) return;
    const d = this.refD, D = this.describe(), badge = (t, cls = "") => `<span class="emb-badge ${cls}">${t}</span>`;
    $("emb-selinfo").textContent = this.nSel ? `${this.nSel} highlighted` : "";
    const parts = [`${badge(d.dw ? "Diffusion wavelets" : d.base ? "Baseline" : "Modes", d.base ? "base" : "")} ${D.kind}${D.axes ? ` · ${D.axes}` : ""} · ${D.checkpoint}`];
    if (D.fits) parts.push(`${badge("Post-hoc fits", "fit")} ${D.fits}`);
    $("emb-what").innerHTML = parts.map(p => `<div>${p}</div>`).join("") + this.preNote();
    if (d.dw) {
      const W = d.dwRec.levels.find(x => x.j === d.dw.j), p4 = x => (+x).toPrecision(4);
      $("emb-status").textContent = `Diffusion wavelets · rank ${W.rank} · shipped ${W.shipped} · plotted ${this.dwShown(d).length} · t_j = ${p4(W.t)} · depth coupling t* = ${fmt(this.m.wavelets.tstar)}`;
      $("emb-tlabel").textContent = `(fixed at t* = ${fmt(this.m.wavelets.tstar)} in the wavelet view)`;
      return;
    }
    if (d.base) {
      $("emb-tlabel").textContent = "(not used by the baselines)";
      $("emb-status").textContent = d.kind === "pca" ? `PCA: first ${this.kD()} principal coordinates of the centred cosine activations, at each site independently.` : "UMAP (15 neighbours, min_dist 0.1) on the cosine distance, at each site independently.";
      return;
    }
    const st = this.st, rec = d.summ.variants[st.variant], c = this.cIdx(d), S = this.m.spacetime, t = rec.t ? rec.t[c] : null;
    const paper = st.variant === "paper", fi = d.net.fidx ? d.net.fidx[c] : c;
    $("emb-tlabel").textContent = paper ? "(not used by this variant)" : `t/t* = ${fmtFactor(S.factors[fi])} (${d.net.short || d.net.label}: t = ${fmt(t)})`;
    const off = this.panels.filter(x => !x.missing && x.unit && x.net.fidx && x.net.fidx[this.cIdx(x)] !== st.c && !paper).map(x => x.net.short || x.net.label);
    $("emb-status").textContent = off.length ? `${off.join(", ")}: only t/t* = 1 is shipped, shown instead.` : "";
  }
  lockForExport(on) {
    this.root.classList.toggle("exporting", on);
    for (const el of this.root.querySelectorAll("input, select, button")) {
      if (el.id === "emb-gif" || el.id === "emb-jump" || el.id === "emb-back") continue;
      if (on) { el.dataset.preLock = el.disabled ? "1" : "0"; el.disabled = true; }
      else if (el.dataset.preLock != null) { el.disabled = el.dataset.preLock === "1"; delete el.dataset.preLock; }
    }
    $("emb-gif").textContent = on ? "Cancel" : "Save GIF";
    $("emb-exportnote").hidden = !on;
  }
  // ---- GIF export: the current view played from the first site to the last. Fixed width (900 px); a header (title,
  // the fits in use, colours, a depth track) with the plot below it. Encoded in the browser with gifenc
  // (vendor/gifenc, MIT), one frame at a time (palette from three sampled frames), so memory stays small.
  async exportGif() {
    if (this.exporting || !this.refD) return;
    const info = $("emb-gifinfo");
    if (this.loading || this.fitting || (this.isSeba() && this.data.some(d => !d.missing && d.unit && !this.sebaReady(d)))) { info.textContent = "Still loading or computing; try again in a moment."; return; }
    this.exporting = true; this.exportCancel = false; this.stop();
    let done; this.exportDone = new Promise(r => { done = r; });
    const btn = $("emb-gif"), st = this.st, saved = st.depth;
    this.lockForExport(true);
    const progress = t => { info.textContent = t; $("emb-exportnote").textContent = `Saving GIF: ${t} Controls are locked until it is saved (the button above the plot cancels).`; };
    const check = () => { if (this.exportCancel) throw new Error("cancelled"); if (document.body.dataset.tab !== "embedding") throw new Error("cancelled: the viewer was hidden"); };
    try {
      const { GIFEncoder, quantize, applyPalette } = await import("../vendor/gifenc/gifenc.esm.js");
      const W = 900, L = this.refD.net.sites.length, D = this.describe(), gap = 12;
      const perSite = Math.max(4, Math.min(10, Math.floor(160 / Math.max(1, L - 1)))), delay = Math.round(900 / perSite);
      const cvs = this.ov ? [{ cv: this.ov.cv }] : this.panels.filter(d => !d.missing && !d.fig?.hidden).map(d => ({ cv: d.cv, d }));
      const out = document.createElement("canvas"), g = out.getContext("2d", { willReadFrequently: true });
      const wrap = (font, text, maxW) => {
        g.font = font; const res = []; let line = "";
        for (const w of text.split(" ")) { const t = line ? `${line} ${w}` : w; if (line && g.measureText(t).width > maxW) { res.push(line); line = w; } else line = t; }
        if (line) res.push(line); return res;
      };
      const small = "12px system-ui, sans-serif", tw = W - 2 * gap;
      const notes = [...wrap(small, `${D.kind}${D.axes ? `; ${D.axes}` : ""}; ${D.checkpoint}.`, tw), ...(D.fits ? wrap(small, `Post-hoc fits: ${D.fits}.`, tw) : []), ...wrap(small, `Colour: ${D.colour}.`, tw)];
      const legend = this.gifLegend();
      g.font = small; let lrows = legend.length ? 1 : 0, lx = gap;
      for (const it of legend) { const iw = g.measureText(it.n).width + 30; if (lx + iw > W - gap) { lrows++; lx = gap; } lx += iw; }
      const cols = cvs.length === 1 ? 1 : cvs.length <= 4 ? 2 : 3, cellW = Math.floor((W - gap * (cols + 1)) / cols);
      const ar = cvs.length === 1 ? Math.min(1, cvs[0].cv.height / cvs[0].cv.width) : 1, cellH = Math.round(cellW * ar), capH = cvs.length > 1 ? 18 : 0, rows = Math.ceil(cvs.length / cols);
      const titleY = 24, notesY = titleY + 10, legY = notesY + 16 * notes.length + 8, trackY = legY + 22 * lrows + 14, headH = trackY + 26;
      const H = headH + rows * (cellH + capH + gap) + gap;
      out.width = W; out.height = H;
      const C = { bg: css("--surface"), fg: css("--fg"), mute: css("--mute"), line: css("--line"), accent: css("--accent") };
      const render = depth => {
        st.depth = depth; $("emb-depth").value = depth; this.draw();
        const ref = this.refD.net, lc = Math.round(depth);
        g.fillStyle = C.bg; g.fillRect(0, 0, W, H); g.textAlign = "left";
        g.fillStyle = C.fg; g.font = "600 17px system-ui, sans-serif";
        g.fillText(`${ref.sites[lc]}  ·  layer ${lc + 1} of ${L}${cvs.length > 1 || this.ov ? ` of ${ref.short || ref.label} ★` : ` · ${ref.label}`}`, gap, titleY, tw);
        g.font = small; g.fillStyle = C.mute; notes.forEach((t, k) => g.fillText(t, gap, notesY + 16 * (k + 1) - 4));
        let x = gap, y = legY + 14;
        for (const it of legend) {
          const iw = g.measureText(it.n).width + 30; if (x + iw > W - gap) { x = gap; y += 22; }
          g.fillStyle = it.c; if (it.k != null) { mark(g, it.k, x + 6, y - 4, 5.5); g.fill(); } else { g.beginPath(); g.arc(x + 6, y - 4, 5, 0, 7); g.fill(); }
          g.fillStyle = C.fg; g.fillText(it.n, x + 16, y); x += iw;
        }
        const x0 = gap + 4, x1 = W - gap - 4; g.strokeStyle = C.line; g.lineWidth = 2; g.beginPath(); g.moveTo(x0, trackY); g.lineTo(x1, trackY); g.stroke();
        g.font = "10px system-ui, sans-serif";
        const every = Math.ceil(L / Math.max(1, Math.floor((x1 - x0) / 40)));
        ref.sites.forEach((s2, l) => { const xx = x0 + (x1 - x0) * l / Math.max(1, L - 1); g.fillStyle = Math.abs(l - depth) < 0.5 ? C.accent : C.mute; g.beginPath(); g.arc(xx, trackY, 3, 0, 7); g.fill(); if (l % every === 0 || l === L - 1) { g.textAlign = l === 0 ? "left" : l === L - 1 ? "right" : "center"; g.fillText(s2, l === 0 ? x0 - 4 : l === L - 1 ? x1 + 4 : xx, trackY + 13); } });
        const xc = x0 + (x1 - x0) * depth / Math.max(1, L - 1); g.strokeStyle = C.accent; g.beginPath(); g.arc(xc, trackY, 6, 0, 7); g.stroke();
        g.textAlign = "left";
        cvs.forEach((c, j) => {
          const cx = gap + (j % cols) * (cellW + gap), cy = headH + Math.floor(j / cols) * (cellH + capH + gap);
          if (capH) { g.fillStyle = C.fg; g.font = "600 12px system-ui, sans-serif"; g.fillText(`${c.d.net.short || c.d.net.label}${c.d === this.refD ? " ★" : ""} · ${this.siteName(c.d)}`, cx, cy + 12, cellW); }
          const sw = c.cv.width, sh = c.cv.height, s = Math.min(cellW / sw, cellH / sh), dw = sw * s, dh = sh * s;
          g.drawImage(c.cv, cx + (cellW - dw) / 2, cy + capH + (cellH - dh) / 2, dw, dh);
        });
        return g.getImageData(0, 0, W, H).data;
      };
      const n = (L - 1) * perSite + 1, depthOf = k => Math.min(L - 1, k / perSite);
      progress("choosing colours…"); await new Promise(r => setTimeout(r, 0)); check();
      const sample = [];
      for (const k of [0, Math.floor(n / 2), n - 1]) { const f = render(depthOf(k)); for (let i = 0; i < f.length; i += 4 * 5) sample.push(f[i], f[i + 1], f[i + 2], f[i + 3]); }
      const palette = quantize(new Uint8Array(sample), 256), gif = GIFEncoder();
      for (let k = 0; k < n; k++) {
        check(); progress(`frame ${k + 1} of ${n}…`);
        const f = render(depthOf(k));
        gif.writeFrame(applyPalette(f, palette), W, H, { palette: k ? undefined : palette, delay: k === 0 ? 1000 : k === n - 1 ? 2500 : delay });
        await new Promise(r => setTimeout(r, 0));
      }
      check(); gif.finish();
      const blob = new Blob([gif.bytes()], { type: "image/gif" }), a = document.createElement("a");
      const who = this.shown().map(x => x.id).slice(0, 6).join("+");
      a.href = URL.createObjectURL(blob); a.download = `depth-embedding_${this.dm()}_${who}${this.ov ? "" : "_grid"}.gif`;
      document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 60000);
      info.textContent = `Saved ${a.download} (${W}×${H}, ${(blob.size / 1e6).toFixed(1)} MB, ${n} frames).`;
    } catch (e) { if (e.message.startsWith("cancelled")) info.textContent = `GIF export ${e.message}.`; else { console.error(e); info.textContent = "GIF export failed: " + e.message; } }
    finally { st.depth = saved; $("emb-depth").value = saved; this.exporting = false; this.lockForExport(false); this.syncControls(); this.draw(); btn.focus({ preventScroll: true }); done(); }
  }
  gifLegend() {
    const multi = this.panels.filter(d => !d.missing).length > 1, byNet = this.overlayOn() && this.st.ocol === "net";
    const nets = multi ? this.panels.map((d, k) => d.missing || this.hiddenNets.has(d.net.id) ? null : { n: `${d.net.short || d.net.label}${d === this.refD ? " ★" : ""}`, c: byNet || !this.overlayOn() ? rgba(this.netColour(k), 1) : css("--mute"), k }).filter(Boolean) : [];
    if (byNet) return nets;
    if (this.st.color === "class") return [...nets, ...this.m.classes.map((n, j) => this.hidden.has(j) ? null : { n, c: this.pal.classes[j] }).filter(Boolean)];
    return nets;
  }
  stop() { const was = this.playing; this.playing = false; $("emb-play").textContent = "▶ Play"; $("emb-play").setAttribute("aria-label", "Play through depth"); if (was) this.saveHash(); }
  // play at a steady pace: 0.75 s per site, at most 14 s for the whole network
  tick(t) {
    if (!this.playing) return;
    const dt = this.lastT ? Math.min(0.1, (t - this.lastT) / 1000) : 0; this.lastT = t;
    const L = this.ref().sites.length, prev = Math.round(this.st.depth), rate = Math.max(1 / 0.75, (L - 1) / 14);
    this.st.depth = Math.min(L - 1, this.st.depth + dt * rate);
    $("emb-depth").value = this.st.depth; this.draw(); if (Math.round(this.st.depth) !== prev) this.legend();
    if (this.st.depth >= L - 1) { this.stop(); this.saveHash(); return; }
    requestAnimationFrame(t2 => this.tick(t2));
  }
}
