// Shared by the round-6 frame mock-ups: the site's colour tokens scoped to .th-dark / .th-light panels, so both
// themes can sit side by side on one page, and the deck's own stylesheets. Uses the r6_frame build for tokens.
const BUILD = "../../build/r6_frame/css/", SRC = "../../site/css/";
const block = (css, sel) => { const i = css.indexOf(sel + " {"); if (i < 0) return ""; return css.slice(css.indexOf("{", i) + 1, css.indexOf("}", i)); };
export async function themes() {
  const [tok, site] = await Promise.all(["tokens.css", "site.css"].map(f => fetch(BUILD + f).then(r => r.text())));
  const light = block(tok, ":root") + block(site, ":root"), dark = block(tok, ':root[data-theme="dark"]') + block(site, ':root[data-theme="dark"]');
  const st = document.createElement("style");
  st.textContent = `.th-light{${block(site, ":root")}${light}} .th-dark{${block(site, ":root")}${dark}} .th-light,.th-dark{background:var(--bg);color:var(--fg);font-family:var(--sans)}`;
  document.head.append(st);
  for (const f of ["site.css", "talk.css", "talk_v2_common.css", "talk_v2_frame.css"]) {
    const l = document.createElement("link"); l.rel = "stylesheet"; l.href = (f === "site.css" ? BUILD : SRC) + f; document.head.append(l);
  }
  document.documentElement.dataset.theme = "dark";
}
