// Talk tab: motivation slide (t-motivation). Round 6: terms instead of sentences, and the talk's route foreshadowed.
//   motivation   (default, Choice 1 option a) three columns of HTML boxes joined by SVG arrows: the two faces of the
//                problem (neutral) -> what I am thinking about (blue, --c-set-0) -> this talk, drawn as a vertical
//                route of stations (coarse-graining, activation cells as a small stop, SLaTE in the accent box), the
//                same station glyph as the section dividers. Round 7: one box for discrete computational states;
//                no part numbers on the route.
//   motivation-b (Choice 1 option b, mock-up only) the slide laid out along the divider's horizontal rail: one
//                column per part of the talk, face of the problem on top, what I think about it below, its station
//                on the rail at the bottom.

const NS = "http://www.w3.org/2000/svg";
const s = (tag, attrs = {}) => { const e = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); return e; };
const div = (cls, html) => { const e = document.createElement("div"); e.className = cls; if (html != null) e.innerHTML = html; return e; };

function arrowSvg(root) {
  const svg = s("svg", { class: "tm-arrows", "aria-hidden": "true" });
  const defs = s("defs");
  for (const k of ["c2", "c3"]) {
    const m = s("marker", { id: `tm-m-${k}`, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" });
    m.append(s("path", { d: "M0,0 L10,5 L0,10 z", class: `tm-head-${k}` })); defs.append(m);
  }
  svg.append(defs);
  root.prepend(svg);
  return svg;
}

// ------------------------------------------------------------------ option a (default)
function motivation(body) {
  const root = div("tm-root");
  const head = (txt, c, cls) => { const h = div(`tm-head ${cls}`, txt); h.style.gridColumn = c; h.style.gridRow = 1; root.append(h); };
  const put = (id, html, c, rows, cls) => { const b = div(`tm-box ${cls}`, html); b.dataset.id = id; b.style.gridColumn = c; b.style.gridRow = rows; root.append(b); return b; };
  head("Two faces of the problem", 1, "tm-c1");
  head("What I am thinking about", 2, "tm-c2");
  head("This talk", 3, "tm-c3h");
  put("cg", "Coarse-graining", 1, "2 / 4", "tm-c1 tm-term");
  put("sim", `Comparing networks<small>across architectures</small>`, 1, "4", "tm-c1 tm-term");
  put("states", "Discrete computational states?", 2, "2 / 4", "tm-c2 tm-term");
  put("same", "How similarly are inputs processed?", 2, "4", "tm-c2 tm-q");
  // the route: three stations on a vertical rail, in talk order; activation cells a small stop, SLaTE the main one
  const st = (id, name, row, cls = "") => {
    const b = div(`tm-st ${cls}`, `<span class="tm-dot"></span><span class="tm-stn">${name}</span>`);
    b.dataset.id = id; b.style.gridColumn = 3; b.style.gridRow = row; root.append(b); return b;
  };
  st("s1", "Coarse-graining", "2", "tm-now");
  st("s2", "Activation cells", "3", "tm-minor");
  st("s3", `SLaTE<small>Supra-Laplacian Trajectory Embedding</small>`, "4", "tm-slate");
  const svg = arrowSvg(root);
  body.append(root);

  const EDGES = [["cg", "states", "c2"], ["sim", "same", "c2"], ["states", "s1", "c3", -0.22], ["states", "s2", "c3", 0.22], ["same", "s3", "c3"]];
  const q = id => root.querySelector(`[data-id="${id}"]`);
  const draw = () => {
    for (const p of svg.querySelectorAll(".tm-edge, .tm-rail")) p.remove();
    const R = root.getBoundingClientRect();
    svg.setAttribute("viewBox", `0 0 ${R.width} ${R.height}`);
    const dot = id => { const D = q(id).querySelector(".tm-dot").getBoundingClientRect(); return [D.left + D.width / 2 - R.left, D.top + D.height / 2 - R.top, D.width / 2]; };
    const [rx, y1] = dot("s1"), [, y3] = dot("s3");
    svg.append(s("line", { x1: rx, y1, x2: rx, y2: y3, class: "tm-rail" }));
    for (const [a, b, k, off = 0] of EDGES) {
      const A = q(a).getBoundingClientRect();
      const x1 = A.right - R.left + 6, ya = A.top + A.height * (0.5 + off) - R.top;
      let x2, yb;
      if (/^s\d$/.test(b)) { const [dx, dy, dr] = dot(b); yb = dy; x2 = q(b).classList.contains("tm-slate") ? q(b).getBoundingClientRect().left - R.left - 8 : dx - dr - 9; }
      else { const B = q(b).getBoundingClientRect(); x2 = B.left - R.left - 8; yb = B.top + B.height / 2 - R.top; }
      const mx = (x1 + x2) / 2;
      svg.append(s("path", { class: `tm-edge tm-e-${k}`, d: `M${x1},${ya} C${mx},${ya} ${mx},${yb} ${x2},${yb}`, "marker-end": `url(#tm-m-${k})` }));
    }
  };
  requestAnimationFrame(draw);
  new ResizeObserver(draw).observe(root);
}

// ------------------------------------------------------------------ option b (mock-up): along the divider rail
function motivationB(body) {
  const root = div("tm-root tm-b");
  const cell = (html, col, row, cls, id) => { const e = div(cls, html); e.style.gridColumn = col; e.style.gridRow = row; if (id) e.dataset.id = id; root.append(e); return e; };
  cell("Two faces of the problem", 1, 1, "tm-rowh");
  cell("What I am thinking about", 1, 2, "tm-rowh tm-c2");
  cell("This talk", 1, 3, "tm-rowh tm-c3h");
  cell("Coarse-graining", "2 / 4", 1, "tm-box tm-c1 tm-term", "f1");
  cell(`Comparing networks<small>across architectures</small>`, "4", 1, "tm-box tm-c1 tm-term", "f2");
  cell("Computational states", 2, 2, "tm-box tm-c2 tm-term", "t1");
  cell("Discrete states?", 3, 2, "tm-box tm-c2 tm-q", "t2");
  cell("How similarly are inputs processed?", 4, 2, "tm-box tm-c2 tm-q", "t3");
  const ST = [["Coarse-graining", "next", "tm-now"], ["Activation cells", "Part 2", ""], ["SLaTE", "Part 3", "tm-slate"], ["Results", "Part 4", "tm-later"], ["Sets", "Part 5", "tm-later"], ["Agenda", "Part 6", "tm-later"]];
  ST.forEach(([n, t, c], k) => cell(`<span class="tm-dot"></span><span class="tm-stn">${n}</span><span class="tm-tag">${t}</span>`, k + 2, 3, `tm-st tm-hst ${c}`, `s${k + 1}`));
  const svg = arrowSvg(root);
  body.append(root);
  const EDGES = [["f1", "t1"], ["f1", "t2"], ["f2", "t3"], ["t1", "s1"], ["t2", "s2"], ["t3", "s3"]];
  const q = id => root.querySelector(`[data-id="${id}"]`);
  const draw = () => {
    for (const p of svg.querySelectorAll(".tm-edge, .tm-rail")) p.remove();
    const R = root.getBoundingClientRect();
    svg.setAttribute("viewBox", `0 0 ${R.width} ${R.height}`);
    const dot = id => { const D = q(id).querySelector(".tm-dot").getBoundingClientRect(); return [D.left + D.width / 2 - R.left, D.top + D.height / 2 - R.top, D.height / 2]; };
    const [xa, y] = dot("s1"), [xb] = dot("s6");
    svg.append(s("line", { x1: xa, y1: y, x2: xb, y2: y, class: "tm-rail" }));
    for (const [a, b] of EDGES) {
      const A = q(a).getBoundingClientRect(), k = /^s\d$/.test(b) ? "c3" : "c2";
      let x2, y2;
      if (k === "c3") { const [dx, dy, dr] = dot(b); x2 = dx; y2 = dy - dr - 9; }
      else { const B = q(b).getBoundingClientRect(); x2 = B.left + B.width / 2 - R.left; y2 = B.top - R.top - 8; }
      const x1 = a === "f1" ? x2 : A.left + A.width / 2 - R.left, y1 = A.bottom - R.top + 6;
      svg.append(s("path", { class: `tm-edge tm-e-${k}`, d: `M${x1},${y1} L${x2},${y2}`, "marker-end": `url(#tm-m-${k})` }));
    }
  };
  requestAnimationFrame(draw);
  new ResizeObserver(draw).observe(root);
}

export const MOTIV = { motivation, "motivation-b": motivationB };
