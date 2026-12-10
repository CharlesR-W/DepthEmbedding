// Mock-up helper: show one slide of the r6_frame build in a scaled 1600x900 frame, with an option applied by URL.
export function frame(host, { slide, opt = "", logo = "", title, scale = 0.62 }) {
  const box = document.createElement("section"); box.className = "mk";
  const h = document.createElement("h2"); h.textContent = title; box.append(h);
  const wrap = document.createElement("div"); wrap.className = "mk-wrap"; wrap.style.width = `${1600 * scale}px`; wrap.style.height = `${900 * scale}px`;
  const f = document.createElement("iframe"); f.width = 1600; f.height = 900; f.style.transform = `scale(${scale})`;
  const q = new URLSearchParams(); if (opt) q.set("talkopt", opt); if (logo) q.set("logo", logo);
  f.src = `../../build/r6_frame/index.html${q.size ? "?" + q : ""}#talk/${slide}`;
  wrap.append(f); box.append(wrap); host.append(box);
}
export const CSS = `body{margin:0;padding:24px 32px;background:#0e1117;color:#e6e8ee;font:15px/1.45 Inter,system-ui,sans-serif}
h1{font-size:22px;margin:0 0 4px} p.what{color:#9aa3b2;margin:0 0 18px;max-width:70em}
.mk{margin:0 0 28px} .mk h2{font-size:15px;font-weight:650;margin:0 0 8px;color:#c4cad6}
.mk-wrap{overflow:hidden;border:1px solid #333a46;border-radius:8px} .mk-wrap iframe{border:0;transform-origin:0 0;display:block}`;
