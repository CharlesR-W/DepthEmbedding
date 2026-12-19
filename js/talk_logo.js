// Talk tab: the SLaTE logo, as inline SVG markup drawn in currentColor (so it follows the theme).
//   logo(variant, { word, cls, title })  returns an <svg> string.
//     variant "a": a redraw of Charles's GPT logo: a heavy rounded triangle, a thin curve entering at the lower-left
//                  corner (growing out of the stroke) and ending in a node inside.
//     variant "b": a thin triangle read as the Laplacian's Δ; the curve is a trajectory through four nodes (layers).
//     variant "c": a solid rounded slate with the trajectory and its nodes cut out of it (reads best when tiny).
//     variants "d"–"h": round-8 options after Newton's prism (beam in, a fan of trajectories out); see MARKS below.
//     word: add the "SLaTE" wordmark beneath the mark.
// Pure strings, no DOM, so `node` can write the same pictures to site/assets/talk/ (see the bottom of this file).
let uid = 0;
const f = v => +v.toFixed(2);
const bez = (p, t) => { const u = 1 - t; return [0, 1].map(i => u * u * u * p[0][i] + 3 * u * u * t * p[1][i] + 3 * u * t * t * p[2][i] + t * t * t * p[3][i]); };
const cub = p => `M${p[0]} C${p[1]} ${p[2]} ${p[3]}`;
const TRI = "50,9 93,84 7,84";

const MARKS = {
  a() {
    const c = [[9, 82], [30, 74], [46, 70], [61, 51]];
    return `<polygon points="${TRI}" fill="none" stroke="currentColor" stroke-width="9.5" stroke-linejoin="round"/>` +
      `<path d="${cub(c)}" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round"/>` +
      `<circle cx="${c[3][0]}" cy="${c[3][1]}" r="4" fill="currentColor"/>`;
  },
  b() {
    const c = [[16, 76], [36, 52], [46, 78], [72, 58]], d = cub(c);
    const nodes = [0, 0.36, 0.68, 1].map(t => bez(c, t));
    return `<polygon points="${TRI}" fill="none" stroke="currentColor" stroke-width="4.2" stroke-linejoin="round"/>` +
      `<path d="${d}" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/>` +
      nodes.map(([x, y], i) => `<circle cx="${f(x)}" cy="${f(y)}" r="${i === 3 ? 4.6 : 3.4}" fill="currentColor"/>`).join("");
  },
  c(id) {
    const c = [[4, 84], [30, 56], [40, 80], [64, 52]], d = cub(c);
    const nodes = [0.36, 0.68, 1].map(t => bez(c, t));
    return `<defs><mask id="${id}" maskUnits="userSpaceOnUse" x="-10" y="-10" width="120" height="120"><rect x="-10" y="-10" width="120" height="120" fill="#fff"/>` +
      `<path d="${d}" fill="none" stroke="#000" stroke-width="4" stroke-linecap="round"/>` +
      nodes.map(([x, y], i) => `<circle cx="${f(x)}" cy="${f(y)}" r="${i === 2 ? 6.2 : 4.8}" fill="#000"/>`).join("") + `</mask></defs>` +
      `<polygon points="${TRI}" fill="currentColor" stroke="currentColor" stroke-width="9" stroke-linejoin="round" mask="url(#${id})"/>`;
  },
  // d–h: Newton's prism. A smaller Δ sits left of centre; one beam enters its left face and leaves the right face as a
  // fan, where the fan is not colours but trajectories (inputs processed alike travel together).
  d() {   // literal prism: thin beam in, refracted inside, five rays out, each ending in a node
    const rays = fan(PE, 5, -16, 44, 32);
    return prism(3.4) + line(PIN, PS, 2.6) + line(PS, PE, 2.6) +
      rays.map(p => line(PE, p, 2)).join("") + rays.map(p => dot(p, 3.3)).join("");
  },
  e() {   // dispersion: the beam widens inside the Δ and leaves the right face as three separate rays, each to a cluster
    const ex = [.44, .56, .68].map(s => [PA[0] + s * (PBR[0] - PA[0]), PA[1] + s * (PBR[1] - PA[1])]);
    const ang = [-16, 10, 36], ends = ex.map((p, i) => polar(p, ang[i], 21));
    const clus = ends.map((p, i) => [0, 120, 240].map(a => dot(polar(polar(p, ang[i], 3), a + ang[i], 3.4), 2.4)).join(""));
    return prism(3.4) + line(PIN, PS, 2.6) + ex.map(p => line(PS, p, 1.8)).join("") +
      ex.map((p, i) => line(p, ends[i], 2.2)).join("") + clus.join("");
  },
  i() {   // chosen 10 Dec: E, but three trajectories come in apart, run close together inside the Δ, leave apart, each to one point
    const S = [.49, .55, .61], on = (q, t) => [PA[0] + t * (q[0] - PA[0]), PA[1] + t * (q[1] - PA[1])];
    const en = S.map(t => on(PBL, t)), ex = S.map(t => on(PBR, t)), start = [[1, 45], [1, 60], [1, 75]];
    const ang = [-18, 9, 36], ends = ex.map((q, k) => polar(q, ang[k], 22));
    return prism(3.4) + start.map((q, k) => line(q, en[k], 2.2)).join("") + en.map((q, k) => line(q, ex[k], 1.7)).join("") +
      ex.map((q, k) => line(q, ends[k], 2.2)).join("") + ends.map(q => dot(q, 3.6)).join("");
  },
  f() {   // layers: the beam passes through two nodes inside the Δ, then splits into three trajectories through layers
    const ins = [[34, 48.5], [50, 48.5]];
    const tr = [-20, 6, 32].map(dy => [PE, [72, 48.5], [78, 48.5 + dy * .55], [92, 48.5 + dy]]);
    return prism(3.4) + line(PIN, PS, 2.4) + line(PS, PE, 2.4) + ins.map(p => dot(p, 3.4)).join("") +
      tr.map(c => `<path d="${cub(c)}" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/>`).join("") +
      tr.map(c => dot(bez(c, .5), 3.2) + dot(c[3], 4.2)).join("");
  },
  g(id) { // solid prism: the beam's path is cut out of a filled Δ; three heavy rays out to large nodes (best tiny)
    const rays = fan(PE, 3, -12, 44, 30);
    return `<defs><mask id="${id}" maskUnits="userSpaceOnUse" x="-10" y="-10" width="120" height="120"><rect x="-10" y="-10" width="120" height="120" fill="#fff"/>` +
      `<line x1="${PS[0] - 6}" y1="${PS[1]}" x2="${PE[0] - 3}" y2="${PE[1]}" stroke="#000" stroke-width="3.4" stroke-linecap="round"/></mask></defs>` +
      `<polygon points="${PTRI}" fill="currentColor" stroke="currentColor" stroke-width="5" stroke-linejoin="round" mask="url(#${id})"/>` +
      line(PIN, PS, 3.4) + rays.map(p => line(PE, p, 3.2)).join("") + rays.map(p => dot(p, 5.2)).join("");
  },
  h() {   // the full-size Δ of a–c: the beam enters the left face and fans out inside it, nodes on the right face
    const E = [30, 56], hits = [.22, .4, .58, .76].map(s => [50 + 43 * s, 9 + 75 * s]);
    return `<polygon points="${TRI}" fill="none" stroke="currentColor" stroke-width="5" stroke-linejoin="round"/>` +
      line([0, 63], E, 2.6) + hits.map(p => line(E, p, 2)).join("") +
      hits.map(p => dot(p, 4.2)).join("") + dot(E, 3.4);
  },
};

// shared prism geometry for d–h: apex A, entry point PS on the left face, exit PE on the right face, beam from PIN
const PA = [44, 10], PBL = [10, 80], PBR = [78, 80], PTRI = [PA, PBR, PBL].join(" ");
const PS = [PA[0] + .55 * (PBL[0] - PA[0]), PA[1] + .55 * (PBL[1] - PA[1])];
const PE = [PA[0] + .55 * (PBR[0] - PA[0]), PA[1] + .55 * (PBR[1] - PA[1])];
const PIN = [0, 60];
function prism(w) { return `<polygon points="${PTRI}" fill="none" stroke="currentColor" stroke-width="${w}" stroke-linejoin="round"/>`; }
function line(p, q, w, o = 1) { return `<line x1="${f(p[0])}" y1="${f(p[1])}" x2="${f(q[0])}" y2="${f(q[1])}" stroke="currentColor" stroke-width="${w}" stroke-linecap="round"${o < 1 ? ` opacity="${o}"` : ""}/>`; }
function dot(p, r) { return `<circle cx="${f(p[0])}" cy="${f(p[1])}" r="${r}" fill="currentColor"/>`; }
function polar(p, deg, r) { const a = deg * Math.PI / 180; return [p[0] + r * Math.cos(a), p[1] + r * Math.sin(a)]; }
function fan(p, n, a0, a1, r) { return Array.from({ length: n }, (_, i) => polar(p, a0 + (a1 - a0) * i / (n - 1), r)); }

export const LOGO_VARIANTS = Object.keys(MARKS);
export function logo(variant = "a", { word = false, cls = "", title = "SLaTE", font = "var(--sans, Inter, Helvetica, Arial, sans-serif)" } = {}) {
  const id = `slate-logo-${variant}-${++uid}`, H = word ? 126 : 92;
  const wm = word ? `<text x="50" y="121" text-anchor="middle" textLength="90" lengthAdjust="spacingAndGlyphs" fill="currentColor" style="font: 600 30px ${font}; letter-spacing: .04em">SLaTE</text>` : "";
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 ${H}" class="slate-logo slate-logo-${variant} ${cls}" role="img" aria-label="${title}"><title>${title}</title>${MARKS[variant](id)}${wm}</svg>`;
}

// node site/js/talk_logo.js  writes site/assets/talk/slate-logo-{a,b,c}[-mark].svg
if (typeof process !== "undefined" && process.argv?.[1]?.endsWith("talk_logo.js")) {
  const { writeFileSync } = await import("node:fs");
  const dir = new URL("../assets/talk/", import.meta.url);
  for (const v of LOGO_VARIANTS) {
    writeFileSync(new URL(`slate-logo-${v}.svg`, dir), logo(v, { word: true, font: "Inter, Helvetica, Arial, sans-serif" }) + "\n");
    writeFileSync(new URL(`slate-logo-${v}-mark.svg`, dir), logo(v) + "\n");
  }
}
