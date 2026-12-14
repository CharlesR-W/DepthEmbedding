// Checks of the Primer's browser-side toy numerics (site/js/primer_lab.js) against what the page says about them.
//   node site/primer/lab_check.mjs
import { rng, jacobi, walk, kept, cka, projDist, spanOverlap, knnLists, overlap, bend, stripPoints, blobs } from "../js/primer_lab.js";
import assert from "node:assert/strict";

const near = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg}: ${a} vs ${b}`);

// --- coarse-graining lab
const N = 60, k = 3, B = blobs(20, 7);
const d2 = new Float64Array(N * N); for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) d2[i * N + j] = (B.x[i][0] - B.x[j][0]) ** 2 + (B.x[i][1] - B.x[j][1]) ** 2;
const across = B.x.map(p => Math.floor((((Math.atan2(p[1], p[0]) - Math.PI / 2) % 6.2832) + 6.2832) % 6.2832 / 2.0944) % 3);
const r = rng(3), rand = B.grp.slice(); for (let i = N - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [rand[i], rand[j]] = [rand[j], rand[i]]; }
const each = Array.from({ length: N }, (_, j) => j);
console.log("across block sizes", [0, 1, 2].map(b => across.filter(x => x === b).length).join(" "));
// no noise: every partition into k blocks keeps exactly k - 1, and the points carry N - 1
const I = walk(d2, N, 0);
for (const p of [B.grp, across, rand]) near(kept(I, N, p, k), k - 1, 1e-12, "no noise keeps k-1");
near(kept(I, N, each, N), N - 1, 1e-12, "no noise total");
console.log("width  total  ceiling  along  across  random   (theorem check: loss = within-block spread of Phi)");
for (const w of [0.04, 0.1, 0.2, 0.4, 0.8, 1.5]) {
  const W = walk(d2, N, w);
  for (let i = 0; i < N; i++) { let s = 0; for (let j = 0; j < N; j++) { s += W[i * N + j]; near(W[i * N + j], W[j * N + i], 1e-9, "symmetric"); } near(s, 1, 1e-8, "row sum"); }
  const { vals, vecs } = jacobi(Float64Array.from(W), N), total = kept(W, N, each, N), ceil = vals[1] ** 2 + vals[2] ** 2;
  near(vals[0], 1, 1e-8, "top eigenvalue"); near(vals.slice(1).reduce((s, v) => s + v * v, 0), total, 1e-7, "total = sum of squared eigenvalues");
  const got = [B.grp, across, rand].map(p => {
    const v = kept(W, N, p, k); assert.ok(v <= ceil + 1e-9, "kept exceeds the ceiling");
    // the theorem, with the full Phi(i) = (sqrt(N) lambda_r v_r(i))_r and uniform pi
    let spread = 0;
    // q = 0 included: a constant has no spread, and near-equal eigenvalues may mix it in
    for (let q = 0; q < N; q++) { const m = new Float64Array(k), c = new Float64Array(k); for (let i = 0; i < N; i++) { m[p[i]] += vecs[q][i]; c[p[i]]++; }
      for (let i = 0; i < N; i++) spread += (vals[q] ** 2) * (vecs[q][i] - m[p[i]] / c[p[i]]) ** 2; }
    near(total - v, spread, 1e-7, "loss = spread"); return v;
  });
  console.log(w.toFixed(2).padStart(5), total.toFixed(2).padStart(6), ceil.toFixed(3).padStart(8), ...got.map(v => v.toFixed(3).padStart(7)));
  if (w >= 0.1 && w <= 0.8) assert.ok(got[0] > got[1] && got[1] > got[2], "along > across > random");
}

// --- bend a strip
const uv = stripPoints(), nn0 = knnLists(uv, 15);
console.log("bend°   CKA   shared-15NN");
let last = 1;
for (const deg of [0, 60, 120, 180, 240, 300, 330]) {
  const Y = bend(uv, deg * Math.PI / 180), c = cka(uv, Y), o = overlap(nn0, knnLists(Y, 15), 15);
  console.log(String(deg).padStart(5), c.toFixed(3), o.toFixed(3));
  if (deg === 0) { near(c, 1, 1e-12, "flat CKA"); near(o, 1, 1e-12, "flat overlap"); }
  assert.ok(c <= last + 1e-9, "CKA falls with the bend"); last = c; assert.ok(o > 0.8, "neighbours survive the bend");
}

// --- projector distance
const P = blobs(40, 5, 0.17, 0.6), A = P.x.map(p => [p[0] * 1.25, p[1] * 0.85]), n = A.length;
const rot = a => A.map(p => [Math.cos(a) * p[0] - Math.sin(a) * p[1], Math.sin(a) * p[0] + Math.cos(a) * p[1]]);
for (const a of [0.3, 1.7, 3.1]) { const d = projDist(A, rot(a)); near(d.D, 0, 1e-12, "rotation leaves D at 0"); near(spanOverlap(A, rot(a)), 1, 1e-12, "rotation keeps the span"); }
const st = A.map(p => [3 * p[0], p[1]]), ds = projDist(A, st);
assert.ok(ds.D > 1 - ds.cka - 1e-12 && ds.D > 0.01, "stretch: D >= 1 - CKA, D > 0"); near(spanOverlap(A, st), 1, 1e-12, "stretch keeps the span");
const rr = rng(9), perm = Array.from({ length: n }, (_, i) => i); for (let i = n - 1; i > 0; i--) { const j = Math.floor(rr() * (i + 1)); [perm[i], perm[j]] = [perm[j], perm[i]]; }
const src = perm.map((_, i) => i); for (let i = 0; i < n; i++) src[perm[i]] = perm[(i + 1) % n];
const sh = projDist(A, src.map(j => A[j]));
console.log(`projector toy: stretch x3 D ${ds.D.toFixed(3)}, 1-CKA ${(1 - ds.cka).toFixed(3)}; full shuffle D ${sh.D.toFixed(3)}, span overlap ${spanOverlap(A, src.map(j => A[j])).toFixed(3)} (chance ${(2 / (n - 1)).toFixed(3)})`);
assert.ok(sh.D > 0.9, "shuffle sends D near 1");
console.log("ok");
