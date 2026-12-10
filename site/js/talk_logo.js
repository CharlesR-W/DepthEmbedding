// Talk tab: the SLaTE logo, as inline SVG markup drawn in currentColor (so it follows the theme).
//   logo(variant, { word, cls, title })  returns an <svg> string.
//     variant "a": a redraw of Charles's GPT logo: a heavy rounded triangle, a thin curve entering at the lower-left
//                  corner (growing out of the stroke) and ending in a node inside.
//     variant "b": a thin triangle read as the Laplacian's Δ; the curve is a trajectory through four nodes (layers).
//     variant "c": a solid rounded slate with the trajectory and its nodes cut out of it (reads best when tiny).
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
};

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
