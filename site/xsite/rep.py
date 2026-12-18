"""Report kit for the four Experiments reports (settings, training-choices, clusters, inversion).

One generator per report (`gen_rep_<id>.py`) imports this module and gets:

  Facts            copy records from an old `*.facts.json` under a namespace (checked against the source) or register new ones
  strip, summary, panel, verdict, schematic, plot, table, details, report
                   the HTML of a report, in the fixed anatomy of the design spec
  lineplot, scatter, rowplot
                   static SVG plots with direct labels and on-plot references (rowplot = the dot plot)
  ax_layer, ax_K, ax_t, ax_lin
                   the x axes that are drawn the same way on every report
  reword           asserted text substitution, for reusing a `round_schem` schematic with standard names
  fill             replace `<!-- gen:name -->` blocks in a hand-written fragment

Colours are CSS tokens only (both themes).  The fixed assignments are in `COL`, `KERNEL_COLOUR`, `NET_COLOUR`.
Everything here is static HTML/SVG: nothing needs JavaScript and nothing is mounted lazily.
"""
from __future__ import annotations

import html as H
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round_schem as RS  # noqa: E402
from round_schem import C, L, T, arrow, f1, formula, picto, svg  # noqa: E402,F401  (re-exported)


def sub(s):
    """Subscript inside SVG text. The baseline reset rides on a zero-width space: Chromium ignores a dy on an empty tspan
    (round_schem's version), which leaves everything after the subscript 3 px low."""
    return f'<tspan dy="3" style="font-size:.72em">{s}</tspan><tspan dy="-3">\u200b</tspan>'


def sup(s):
    return f'<tspan dy="-5" style="font-size:.72em">{s}</tspan><tspan dy="5">\u200b</tspan>'
import gen_round as GR  # noqa: E402
from gen_round import rnd  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[2]
X = ROOT / "site/assets/x"
STEPS = ["Probe", "Graph", "Embed", "Couple", "Cluster", "Compare"]     # the six steps, in method order
PROBE, GRAPH, EMBED, COUPLE, CLUSTER, COMPARE = range(6)

# ---------------------------------------------------------------- fixed colours (the same thing has the same colour on every report)
COL = {
    "default": "var(--accent)",      # the default method / the reference network
    "seed": "var(--fg)",             # a second seed, or any ceiling
    "null": "var(--mute)",           # nulls and baselines: grey, dashed
    "other": "var(--mute)",          # de-emphasised series: thin grey
    "held": "var(--x-set-in32)", "mixed": "var(--x-set-c100c)", "against": "var(--x-set-svhn)",
}
# affinity kernels, by family.  The default's family takes the default colour; the round page's green and blue are kept.
KERNEL_FAMILY = {"knn10": "knn", "knn15": "knn", "knn30": "knn", "ea100": "gauss", "sea15": "gauss", "sea50": "gauss",
                 "sea150": "gauss", "vmf5": "dense", "vmf20": "dense", "angular": "dense", "linear": "dense"}
FAMILY_COLOUR = {"knn": "var(--accent)", "gauss": "var(--x-set-in32)", "dense": "var(--x-set-c100)"}
FAMILY_NAME = {"knn": "k-NN graph", "gauss": "Gaussian, bandwidth set by perplexity", "dense": "dense kernel (every pair weighted)"}
KERNEL_COLOUR = {k: FAMILY_COLOUR[f] for k, f in KERNEL_FAMILY.items()}
KERNEL_LABEL = {"knn10": "10-NN", "knn15": "15-NN (default)", "knn30": "30-NN", "ea100": "entropic, perplexity 100",
                "sea15": "SNEkhorn, perplexity 15", "sea50": "SNEkhorn, perplexity 50", "sea150": "SNEkhorn, perplexity 150",
                "vmf5": "vMF, κ = 5", "vmf20": "vMF, κ = 20", "angular": "1 − arccos(c)/π", "linear": "1 + cos"}
# networks compared with the reference ResNet-20 (CIFAR-10, seed 0); colours as on the round page and in the talk
NET_LABEL = {"c10_s0": "ResNet-20, seed 0", "c10_s1": "second seed", "r56s0": "ResNet-56", "v16s0": "VGG-16",
             "c100_s0": "CIFAR-100", "svhn_s0": "SVHN", "rand_s0": "shuffled labels", "init_s0": "untrained"}
NET_COLOUR = {"c10_s0": COL["default"], "c10_s1": COL["seed"], "r56s0": "var(--x-set-anim)", "v16s0": "var(--x-set-veh)",
              "c100_s0": "var(--x-set-c100)", "svhn_s0": "var(--c-set-7)", "rand_s0": COL["null"], "init_s0": COL["null"]}
NET_DASH = {"rand_s0": "5 3", "init_s0": "2 3"}


# ---------------------------------------------------------------- facts
class Facts:
    """The numbers of one report.

    F = Facts("settings"); F.source("rob", "robustness")        # an old entry's facts file, audited
    v = F.cp("rob", "coupling.seed.t1.overlap")                 # copied as `rob.coupling.seed.t1.overlap`; returns the value
    F.new("k.half", 32, "32", "largest K with ...")             # a number derived here: value, text, source
    F.tok("rob.coupling.seed.t1.overlap")                       # the `{{fact:x.settings....}}` token for page HTML
    F.t(key)                                                    # the text, for use inside an SVG or a card
    Copies are re-read from disk and compared in `dumps()`, so a page can never drift from its source."""

    def __init__(self, entry: str):
        self.entry, self.out, self.src, self.copies = entry, {}, {}, {}

    def source(self, ns: str, entry: str):
        p = X / f"{entry}.facts.json"
        self.src[ns] = (p, json.loads(p.read_text()))

    def has(self, ns: str, key: str) -> bool:
        return key in self.src[ns][1]

    def raw(self, ns: str, key: str):
        """A source value without registering it (plot coordinates). Text shown on the page must go through cp()."""
        return self.src[ns][1][key]["value"]

    def cp(self, ns: str, key: str, as_: str | None = None):
        p, src = self.src[ns]
        assert key in src, f"{p.name}: no fact {key}"
        f = src[key]
        new = as_ or f"{ns}.{key}"
        rec = {"value": f["value"], "text": f["text"], "tier": f.get("tier", "P"), "source": f"{p.name}:{key} ← {f['source']}"}
        assert self.out.get(new, rec) == rec, f"{new} registered twice with different content"
        self.out[new] = rec
        self.copies[new] = (ns, key)
        return f["value"]

    def new(self, key: str, value, text: str, source: str, tier: str = "P"):
        rec = {"value": value, "text": text, "tier": tier, "source": source}
        assert key not in self.copies and self.out.get(key, rec) == rec, f"{key} registered twice with different content"
        self.out[key] = rec
        return value

    def v(self, key: str):
        return self.out[key]["value"]

    def t(self, key: str) -> str:
        return self.out[key]["text"]

    def tok(self, key: str) -> str:
        assert key in self.out, f"unregistered fact {key}"
        return "{{fact:x.%s.%s}}" % (self.entry, key)

    def verify(self):
        """Re-read every source file and assert each copied record still equals it."""
        fresh = {ns: json.loads(p.read_text()) for ns, (p, _) in self.src.items()}
        for new, (ns, key) in self.copies.items():
            f = fresh[ns][key]
            assert (f["value"], f["text"]) == (self.out[new]["value"], self.out[new]["text"]), f"{new} differs from {self.src[ns][0].name}:{key}"

    def dumps(self) -> str:
        self.verify()
        return json.dumps(dict(sorted(self.out.items())), indent=1, ensure_ascii=False) + "\n"

    def tokens_ok(self, page: str):
        used = set(re.findall(r"\{\{fact:x\.%s\.([^}]+)\}\}" % re.escape(self.entry), page))
        missing = sorted(used - set(self.out))
        assert not missing, f"tokens without a fact: {missing}"
        other = [t for t in re.findall(r"\{\{([^}]*)\}\}", page) if not t.startswith(f"fact:x.{self.entry}.")]
        assert not other, f"tokens from another entry or unknown kind: {other[:5]}"
        return used


def write_or_check(path: Path, text: str, check: bool) -> bool:
    """Write `text`, or with check=True report whether the file on disk already equals it."""
    if check:
        same = path.exists() and path.read_text() == text
        print(("ok       " if same else "DIFFERS  ") + str(path.relative_to(ROOT)))
        return same
    path.write_text(text)
    print("wrote    " + str(path.relative_to(ROOT)))
    return True


def fill(page: str, blocks: dict) -> str:
    """Replace the body of each `<!-- gen:name -->…<!-- /gen:name -->` block."""
    for name, body in blocks.items():
        pat = re.compile(r"(<!-- gen:%s -->\n).*?(<!-- /gen:%s -->)" % (re.escape(name), re.escape(name)), re.S)
        assert pat.search(page), f"no block gen:{name}"
        page = pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), page)
    return page


def reword(s: str, pairs, *, drop_note: bool = False, aria: str | None = None) -> str:
    """Reuse a `round_schem` schematic under standard names.

    pairs: [(old, new)] raw substrings of the SVG; every old string must be present, so a change upstream is noticed.
    drop_note: remove the schematic's own note paragraph (then append `note(...)`);  aria: replace the aria-label."""
    for old, new in pairs:
        assert old in s, f"reword: {old!r} not found"
        s = s.replace(old, new)
    if aria is not None:
        s, n = re.subn(r'aria-label="[^"]*"', 'aria-label="%s"' % H.escape(aria), s, count=1)
        assert n == 1, "reword: no aria-label"
    if drop_note:
        s, n = re.subn(r'\n?<p class="r10-note">.*?</p>', "", s, flags=re.S)
        assert n == 1, "reword: no note to drop"
    return s.replace('class="r10-note"', 'class="rp-note"')


def note(*lines: str) -> str:
    """Lines under a schematic, as HTML so they wrap. `X_y` becomes a subscript."""
    fix = lambda t: re.sub(r"([A-Za-zΔΦμ])_([A-Za-zℓ0-9*]+)", r"\1<sub>\2</sub>", H.escape(t))
    return '\n<p class="rp-note">' + "<br>".join(fix(t) for t in lines) + "</p>"


# ---------------------------------------------------------------- report HTML
# Tones were a held / mixed / against tag with its own colour on cards and verdict lines.  Readers found that most panels are
# measurements, not tests, so the tag is no longer drawn: `tone` is still accepted, and only "none" (not run) changes the markup.
TONES = {"held": "held", "mixed": "mixed", "against": "against", "none": "not run"}
PHI_LINE = ("Φ: the K = 16 lowest eigenvectors of the graph Laplacian of the probe images’ activations, "
            'all layers coupled into one graph (<a href="#primer">primer</a>).')


def strip(lit) -> str:
    """The six steps of the method; `lit` = the steps this report varies. Same place on every report."""
    lit = set(lit)
    li = []
    for i, name in enumerate(STEPS):
        pic = picto(i, 30) if i in lit else picto(i, 30).replace('class="fr-pic lit"', 'class="fr-pic dim"')
        li.append(f'<li class="{"lit" if i in lit else "dim"}">{pic}<span>{name}</span></li>')
    names = ", ".join(STEPS[i] for i in sorted(lit))
    return (f'<ol class="rp-strip" aria-label="The six steps of the method. Varied on this page: {names}.">'
            + "".join(li) + "</ol>")


def card(tone: str, varied: str, number: str, stat: str, href: str | None = None, extra: str = "") -> str:
    """One verdict card of the summary: what was varied, the statistic's value, its name. Arguments are HTML."""
    assert tone in TONES, tone
    tag, attr = ("a", f' href="#experiments/{href}"') if href else ("div", "")
    ex = f'<span class="rp-card-x">{extra}</span>' if extra else ""
    cls, mark = ("rp-card none", f'<span class="rp-card-t">{TONES[tone]}</span>') if tone == "none" else ("rp-card", "")
    return (f'<{tag} class="{cls}"{attr}><span class="rp-card-v">{varied}</span>'
            f'<b class="rp-card-n">{number}</b><span class="rp-card-s">{stat}</span>{ex}{mark}</{tag}>')


def summary(cols, caption: str, id_: str) -> str:
    """The summary figure as method steps with cards. cols: [(step index, [card html, …])]; caption is HTML (the setup line)."""
    out = []
    for step, cards in cols:
        out.append(f'<div class="rp-sumcol"><div class="rp-sumhead">{picto(step, 26)}<span>{STEPS[step]}</span></div>'
                   + "".join(cards) + "</div>")
    return (f'<figure class="rp-summary" id="{id_}" style="--n:{len(cols)}"><div class="rp-sumgrid">' + "".join(out) + "</div>"
            f'<figcaption class="x-scope">{caption}</figcaption></figure>')


def schematic(svg_html: str, head: str = "What is varied and how it is scored") -> str:
    """A sketch, in the framed style that data plots never use. `head` is HTML."""
    return (f'<figure class="rp-sch"><figcaption><b>{head}</b><span class="rp-kind">schematic</span></figcaption>'
            f"\n{svg_html}\n</figure>")


def plot(svg_html: str, mark: str = "", head: str = "What came back") -> str:
    """A data plot. `mark` defines the plotted mark in a few words ("one dot = one affinity kernel"); HTML."""
    m = f'<span class="rp-mark">{mark}</span>' if mark else ""
    return f'<figure class="rp-plot"><figcaption><b>{head}</b>{m}</figcaption>\n{svg_html}\n</figure>'


def verdict(tone: str, html: str) -> str:
    """The one-line reading under a panel's figures. `tone` is accepted and not drawn (see TONES)."""
    assert tone in TONES, tone
    return f'<p class="rp-verdict">{html}</p>'


def details(summary_: str, body: str, id_: str | None = None, cls: str = "") -> str:
    i = f' id="{id_}"' if id_ else ""
    return f'<details class="rp-more {cls}"{i}><summary>{summary_}</summary>\n<div class="rp-more-body">\n{body}\n</div></details>'


def panel(id_: str, step: int | None, title: str, figures, verdict_: str = "", more: str = "", small: bool = False,
          tag: str | None = None) -> str:
    """One panel: step tag, h3 (the finding), a row of figures left to right, the verdict line, optional Details.

    figures: list of `schematic(...)` / `plot(...)` strings (two or three); verdict_: `verdict(...)`; more: Details body HTML."""
    tag = tag or (f"Step {step + 1} · {STEPS[step]}" if step is not None else "")
    row = f'<div class="rp-row rp-n{len(figures)}">' + "\n".join(figures) + "</div>"
    det = details("Details", more) if more else ""
    return (f'<div class="rp-panel{" rp-small" if small else ""}" id="{id_}">\n<span class="rp-tag">{tag}</span>\n<h3>{title}</h3>\n'
            f"{row}\n{verdict_}\n{det}\n</div>")


def table(head, rows, cls: str = "") -> str:
    """A numbers table. head: column names (HTML); rows: lists of cells (HTML), first cell is the row header."""
    th = "".join(f"<th>{h}</th>" for h in head)
    tr = "".join("<tr><th>" + r[0] + "</th>" + "".join(f"<td>{c}</td>" for c in r[1:]) + "</tr>" for r in rows)
    return f'<div class="x-tablewrap"><table class="x-mini rp-table {cls}"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def report(entry: str, title: str, answer: str, lit, summary_: str, panels, numbers: str, definitions: str, links: str,
           prefix: str, phi: str | None = None) -> str:
    """The whole fragment, in the fixed anatomy. All arguments are HTML except entry/title/prefix.
    `phi` replaces the Φ line for a report whose data or K differ from the image networks' (default: PHI_LINE)."""
    return "\n".join([
        f'<section class="experiment x-report" id="x-{entry}">',
        strip(lit),
        f'<p class="rp-phi">{phi or PHI_LINE}</p>',
        f"<h2>{H.escape(title)}</h2>",
        f'<p class="x-answer">{answer}</p>',
        summary_,
        *panels,
        '<div class="rp-foot">',
        details("All numbers", numbers, f"{prefix}-numbers", "rp-all"),
        details("Definitions", definitions, f"{prefix}-defs", "rp-defs"),
        f'<p class="x-links">{links}</p>',
        "</div>",
        "</section>",
    ]) + "\n"


def visible_words(fragment: str) -> int:
    """Words of prose a reader sees without opening anything: outside figures, details and headings."""
    s = re.sub(r"<(figure|details|svg)\b.*?</\1>", " ", fragment, flags=re.S)
    s = re.sub(r"<(h2|h3|ol)\b.*?</\1>", " ", s, flags=re.S)
    s = re.sub(r'<span class="rp-(tag|tone)">.*?</span>', " ", s, flags=re.S)
    s = re.sub(r'<p class="rp-phi">.*?</p>', " ", s, flags=re.S)      # the fixed line every report carries
    s = re.sub(r'<p class="x-links">.*?</p>', " ", s, flags=re.S)
    s = re.sub(r"\{\{[^}]*\}\}", "0", s)
    return len(re.sub(r"<[^>]+>", " ", s).split())


def check_limits(fragment: str) -> list[str]:
    """The word limits of the design spec. Returns the problems found (print them; fix the text, not the limit)."""
    words = lambda t: len(re.sub(r"<[^>]+>", " ", re.sub(r"\{\{[^}]*\}\}", "0", t)).split())
    out = []
    for pat, lim, what in [(r"<h2>(.*?)</h2>", 10, "h2"), (r'<p class="x-answer">(.*?)</p>', 25, "answer"), (r"<h3>(.*?)</h3>", 12, "h3"),
                           (r'<p class="rp-verdict[^"]*">(?:<span class="rp-tone">.*?</span>)?(.*?)</p>', 20, "verdict")]:
        for m in re.finditer(pat, fragment, re.S):
            if words(m.group(1)) > lim:
                out.append(f"{what} has {words(m.group(1))} words (limit {lim}): {re.sub('<[^>]+>', '', m.group(1))[:70]}")
    if visible_words(fragment) >= 150:
        out.append(f"{visible_words(fragment)} visible words outside figures (limit 150)")
    n = len(re.findall(r'<div class="rp-panel(?! rp-small)', fragment))
    if not 3 <= n <= 6:
        out.append(f"{n} panels (the spec asks for three to six, plus an optional small one)")
    return out


# ---------------------------------------------------------------- axes drawn the same way everywhere
def ax_lin(lo, hi, ticks, label, fmt="{:g}"):
    return {"pos": lambda v: (v - lo) / (hi - lo), "ticks": [(t, fmt.format(t), False) for t in ticks], "label": label}


def ax_K(ks=(4, 8, 16, 32, 64, 128, 256), default=16, label="K, number of eigenvectors (log scale)"):
    a, b = math.log2(ks[0]), math.log2(ks[-1])
    return {"pos": lambda k: (math.log2(k) - a) / (b - a), "ticks": [(k, str(k), k == default) for k in ks], "label": label}


def ax_t(ts, labels, default=1, zero: str | None = None, tail: str | None = None,
         label="inter-layer coupling t / t*  (log scale; t* = default)"):
    """x = t/t*. `zero`, `tail`: labels of detached slots left and right of the log axis (plot them at x = 0 and x = "tail")."""
    a, b = math.log(ts[0]), math.log(ts[-1])
    l, r = (.16 if zero else 0), (.18 if tail else 0)

    def pos(v):
        if zero and v == 0:
            return .04
        if tail and v == "tail":
            return .95
        return l + (1 - l - r) * (math.log(v) - a) / (b - a)

    ticks = [(t, s, t == default) for t, s in zip(ts, labels)]
    if zero:
        ticks.insert(0, (0, zero, False))
    if tail:
        ticks.append(("tail", tail, False))
    return {"pos": pos, "ticks": ticks, "label": label, "span": (l, 1 - r), "breaks": ([.04 + (l - .04) / 2] if zero else []) + ([.95 - (r - .05) / 2] if tail else [])}


def ax_layer(n=10, tail=("pooled", "logits"), label="layer ℓ", blocks="residual blocks 1–9"):
    """x = layer: 1 (stem), 2…n (residual blocks), then the tail sites; a small strip of the network is drawn under the ticks.
    Plot a point at x = 1…n, or n+1, n+2 for the tail."""
    step, wide = 1.0, 1.9
    xs = [i * step for i in range(n)] + [(n - 1) * step + (j + 1) * wide for j in range(len(tail))]
    span = xs[-1]
    return {"pos": lambda i: xs[int(i) - 1] / span, "ticks": [(i + 1, str(i + 1), False) for i in range(n)] +
            [(n + 1 + j, t, False) for j, t in enumerate(tail)], "label": label, "strip": (n, blocks)}


def _tw(s, px=12.0, bold=False):
    """Rough width in px of a label in the sans face (tags stripped): enough to place and to warn."""
    return len(re.sub(r"<[^>]+>", "", H.unescape(str(s)))) * px * (.58 if bold else .54)


def _fits(s, room, px, bold, what):
    if _tw(s, px, bold) > room:
        print(f"rep: {what} may not fit ({_tw(s, px, bold):.0f} px estimated, {room:.0f} px available): {re.sub('<[^>]+>', '', str(s))!r}",
              file=sys.stderr)


def _clamped(x, y, s, lo, hi, cls="xch-end", style=""):
    """Text centred on x, moved sideways so it stays inside [lo, hi]."""
    w = _tw(s, 11.5, "font-weight:6" in style)
    cx = min(max(x, lo + w / 2), max(hi - w / 2, lo + w / 2))
    return T(cx, y, s, cls, "middle", style)


def _frame(xax, yax, W, Ht, left, right, top, ytitle=True):
    """Grid, ticks and axis titles. Returns (body, X, Y, bottom)."""
    b = []
    x0, x1 = left, W - right
    strip_ = xax.get("strip")
    bot = Ht - (62 if strip_ else 40)
    X = lambda v: x0 + xax["pos"](v) * (x1 - x0)
    Y = lambda v: bot - (v - yax["lo"]) / (yax["hi"] - yax["lo"]) * (bot - top)
    if ytitle and yax.get("label"):
        b.append(T(0, 12, yax["label"], "xch-label"))
        if yax.get("sub"):
            b.append(T(0, 27, yax["sub"], "xch-end"))
    for t in yax["ticks"]:
        b.append(f'<line x1="{f1(x0)}" y1="{f1(Y(t))}" x2="{f1(x1)}" y2="{f1(Y(t))}" class="xch-grid"/>')
        b.append(T(x0 - 6, Y(t) + 4, yax.get("fmt", "{:g}").format(t), "xch-tick", "end"))
    for v, s, bold in xax["ticks"]:
        st = "font-weight:700;fill:var(--fg)" if bold else ""
        b.append(f'<line x1="{f1(X(v))}" y1="{f1(bot)}" x2="{f1(X(v))}" y2="{f1(bot + 4)}" class="xch-grid"/>')
        b.append(T(X(v), bot + 16, s, "xch-tick", "middle", st))
    for br in xax.get("breaks", []):
        xb = x0 + br * (x1 - x0)
        b.append(f'<rect x="{f1(xb - 5)}" y="{f1(top - 2)}" width="10" height="{f1(bot - top + 4)}" style="fill:var(--bg)"/>')
        for d in (-2.5, 2.5):
            b.append(L(xb + d - 2.5, bot + 5, xb + d + 2.5, bot - 5, "stroke:var(--mute);stroke-width:1.2"))
    if strip_:
        n, blocks = strip_
        ys = bot + 25
        b.append(f'<rect x="{f1(X(1) - 7)}" y="{ys}" width="14" height="7" rx="2" style="fill:var(--mute);opacity:.55"/>')
        b.append(f'<rect x="{f1(X(2) - 7)}" y="{ys}" width="{f1(X(n) - X(2) + 14)}" height="7" rx="2" style="fill:var(--mute);opacity:.3"/>')
        for i in range(3, n + 1):
            b.append(L(X(i) - (X(2) - X(1)) / 2, ys, X(i) - (X(2) - X(1)) / 2, ys + 7, "stroke:var(--bg);stroke-width:1.5"))
        b.append(T(X(1) - 7, ys + 20, "stem", "xch-end"))
        b.append(T((X(2) + X(n)) / 2, ys + 20, blocks, "xch-end", "middle"))
        b.append(T(x1, ys + 20, xax["label"], "xch-axis", "end"))
    else:
        b.append(T((x0 + x1) / 2, bot + 32, xax["label"], "xch-axis", "middle"))
    return b, X, Y, bot


def _spread(items, gap, lo, hi):
    """Move label y positions apart (items: [y, …] lists, modified in place), keeping them inside [lo, hi]."""
    items.sort(key=lambda it: it[0])
    for i in range(1, len(items)):
        items[i][0] = max(items[i][0], items[i - 1][0] + gap)
    over = items[-1][0] - hi if items else 0
    if over > 0:
        items[-1][0] -= over
        for i in range(len(items) - 2, -1, -1):
            items[i][0] = min(items[i][0], items[i + 1][0] - gap)
    return items


def _dot(x, y, colour, r=3.6, ring=False, hollow=False, title=None):
    t = f"<title>{H.escape(title)}</title>" if title else ""
    fill_ = "var(--bg)" if hollow else colour
    s = f'<circle cx="{f1(x)}" cy="{f1(y)}" r="{r}" style="fill:{fill_};stroke:{colour};stroke-width:1.6">{t}</circle>'
    if ring:
        s = f'<circle cx="{f1(x)}" cy="{f1(y)}" r="{r + 3.2}" style="fill:none;stroke:{colour};stroke-width:1.5"/>' + s
    return s


def _refs(b, hrefs, X, Y, x0, x1):
    """Horizontal references drawn and labelled on the plot: (y, text[, opts]); opts: side 'left'|'right', dy, colour, x0v, x1v."""
    for h in hrefs:
        y, text_ = h[0], h[1]
        o = h[2] if len(h) > 2 else {}
        col = o.get("colour", COL["null"])
        xa = X(o["x0v"]) if "x0v" in o else x0
        xb = X(o["x1v"]) if "x1v" in o else x1
        b.append(L(xa, Y(y), xb, Y(y), f"stroke:{col};stroke-width:1.3;stroke-dasharray:5 3"))
        if text_:
            side = o.get("side", "left")
            b.append(T(xa + 4 if side == "left" else xb - 4, Y(y) + o.get("dy", -5), text_, "xch-end",
                       "start" if side == "left" else "end", f"fill:{col if col != COL['null'] else 'var(--ink-2)'}"))


def lineplot(series, xax, yax, *, label, hrefs=(), marks=(), notes=(), W=440, Ht=250, left=34, right=104, top=None, maxw=620,
             gap=13, leaders=False, under=None):
    """Static line chart with direct labels at the line ends.

    series: dicts {pts: [(x, y)], colour, label=None, width=2, dash=None, dots=False, ring=None (x value to ring),
                   title=None (tooltip), end='right'|'left'|None}
    xax: ax_layer() / ax_K() / ax_t() / ax_lin();  yax: {lo, hi, ticks, label, sub=None, fmt='{:g}'}  (label = the statistic's name)
    hrefs: [(y, text, {side, dy, colour, x0v, x1v})]  horizontal references, labelled on the plot
    marks: [{x, y, colour, label, ring, hollow, dx, dy, anchor}]  single points with a label
    notes: [(x, y, text, anchor, style)] free text in data coordinates;  label: the aria-label (say what the chart shows).
    leaders=True: a thin leader joins a line's end to its label where the label had to move away from it (near-tied ends).
    under: callable (X, Y) -> [svg strings], drawn under the lines (X, Y map data to pixels): arrows, bands, brackets."""
    top = top if top is not None else (40 if yax.get("sub") else 26)
    b, X_, Y_, bot = _frame(xax, yax, W, Ht, left, right, top)
    x0, x1 = left, W - right
    _refs(b, hrefs, X_, Y_, x0, x1)
    if under:
        b.extend(under(X_, Y_))
    ends = []
    for s in sorted(series, key=lambda s: s.get("width", 2)):
        pts = [(X_(x), Y_(y)) for x, y in s["pts"]]
        dash = f"stroke-dasharray:{s['dash']};" if s.get("dash") else ""
        tt = f"<title>{H.escape(s['title'])}</title>" if s.get("title") else ""
        b.append(f'<path d="M{"L".join(f"{f1(x)},{f1(y)}" for x, y in pts)}" style="fill:none;stroke:{s["colour"]};'
                 f'stroke-width:{s.get("width", 2)};stroke-linejoin:round;stroke-linecap:round;{dash}">{tt}</path>')
        if s.get("dots"):
            for (xv, yv), (px, py) in zip(s["pts"], pts):
                b.append(_dot(px, py, s["colour"], 3.2, ring=(s.get("ring") == xv), title=f"{s.get('label') or ''} {rnd(yv, 3)}".strip()))
        if s.get("label") and s.get("end", "right"):
            ye = pts[-1][1] if s.get("end", "right") == "right" else pts[0][1]
            ends.append([ye, s, ye])
    _spread(ends, gap, top + 4, bot)
    for y, s, ye in ends:
        left_ = s.get("end") == "left"
        if leaders and abs(y - ye) > 3:
            xe = x0 if left_ else x1
            b.append(L(xe + (-1 if left_ else 1), ye, xe + (-5 if left_ else 5), y, f"stroke:{s['colour']};stroke-width:1;opacity:.75"))
        _fits(s["label"], (left if left_ else right) - 8, 11.5, s.get("width", 2) >= 2, "lineplot end label (raise `right`)")
        b.append(T(x0 - 6 if left_ else x1 + 7, y + 4, s["label"], "xch-end", "end" if left_ else "start",
                   f"fill:{s['colour'] if s['colour'] != COL['null'] else 'var(--ink-2)'};font-weight:{650 if s.get('width', 2) >= 2 else 500}"))
    for m in marks:
        px, py = X_(m["x"]), Y_(m["y"])
        b.append(_dot(px, py, m["colour"], m.get("r", 3.6), ring=m.get("ring", False), hollow=m.get("hollow", False), title=m.get("title")))
        if m.get("label"):
            for j, ln in enumerate(m["label"] if isinstance(m["label"], list) else [m["label"]]):
                b.append(T(px + m.get("dx", 8), py + m.get("dy", 4) + j * 13, ln, "xch-end", m.get("anchor", "start"),
                           f"fill:{m.get('ink', 'var(--ink-2)')}"))
    for n in notes:
        x, y, s = n[0], n[1], n[2]
        b.append(T(X_(x), Y_(y), s, "xch-end", n[3] if len(n) > 3 else "start", n[4] if len(n) > 4 else "fill:var(--ink-2)"))
    return svg(W, Ht, label, maxw, [x for x in b if x])


def scatter(points, xax, yax, *, label, hrefs=(), vrefs=(), notes=(), W=440, Ht=300, left=34, right=20, top=None, maxw=620,
            under=None):
    """Static scatter with a direct label on every point.

    points: dicts {x, y, colour, label, ring=False, hollow=False, r=4, dx=7, dy=4, anchor='start', title, ink=None (label colour)}
    vrefs: [(x, text)] vertical references; hrefs/notes as in lineplot.
    under: callable (X, Y) -> [svg strings], drawn under the points (X, Y map data to pixels): arrows, bands."""
    top = top if top is not None else (40 if yax.get("sub") else 26)
    b, X_, Y_, bot = _frame(xax, yax, W, Ht, left, right, top)
    x0, x1 = left, W - right
    _refs(b, hrefs, X_, Y_, x0, x1)
    if under:
        b.extend(under(X_, Y_))
    for v, text_ in vrefs:
        b.append(L(X_(v), top, X_(v), bot, f"stroke:{COL['null']};stroke-width:1.3;stroke-dasharray:5 3"))
        b.append(T(X_(v) + 4, top + 10, text_, "xch-end", "start", "fill:var(--ink-2)"))
    for p in points:
        px, py = X_(p["x"]), Y_(p["y"])
        b.append(_dot(px, py, p["colour"], p.get("r", 4), ring=p.get("ring", False), hollow=p.get("hollow", False), title=p.get("title")))
    for p in points:
        if p.get("label"):
            px, py = X_(p["x"]), Y_(p["y"])
            for j, ln in enumerate(p["label"] if isinstance(p["label"], list) else [p["label"]]):
                b.append(T(px + p.get("dx", 7), py + p.get("dy", 4) + j * 13, ln, "xch-end", p.get("anchor", "start"),
                           f"fill:{p.get('ink') or p['colour']};font-weight:{650 if p.get('ring') or p.get('bold') else 500}"))
    for n in notes:
        b.append(T(X_(n[0]), Y_(n[1]), n[2], "xch-end", n[3] if len(n) > 3 else "start", n[4] if len(n) > 4 else "fill:var(--ink-2)"))
    return svg(W, Ht, label, maxw, [x for x in b if x])


def rowplot(rows, cols, *, label, W=460, lw=150, rh=30, maxw=620, row_sub=None, row_colour=None, default=None, breaks=(),
            gapx=24):
    """Rows of dots on one value axis per column: the dot plot of every report.

    rows: [(key, label html)];  row_sub: {key: small second line};  row_colour: key -> colour of the row's label and dots
    default: key of the default row (shaded, ringed);  breaks: row indices before which a dashed separator is drawn
    cols: dicts {title: str or [lines], sub=None, lo, hi, ticks,
                 get: key -> value|None                      one dot per row, in the row's colour;  or
                 series: [{label, colour, get, ring=False, hollow=False}]  several dots per row, each labelled once above its first dot
                 values=True      print each value beside its dot (False: tooltip only)
                 null: key -> value|None, null_label: str    a dashed grey tick per row (a permutation null, a baseline)
                 null_values=False  print each null value under its tick (needs rh >= 34)
                 refs: [(value, text)]                       a dashed grey line down the column, labelled under the axis
                 fmt: value -> str}
    label: the aria-label (say what the chart shows, with its main numbers)."""
    n = len(cols)
    cw = (W - lw - 12 - gapx * (n - 1)) / n
    lines = lambda c: c["title"] if isinstance(c["title"], list) else [c["title"]]
    tl = max(len(lines(c)) for c in cols)
    has_sub = any(c.get("sub") for c in cols)
    over = any(len(c.get("series", [0])) > 1 or c.get("null_label") for c in cols)
    top = 4 + tl * 14 + (14 if has_sub else 0) + (17 if over else 0) + 8
    brk = sorted(breaks)
    ky = lambda k: top + (k + .7 * sum(1 for b_ in brk if b_ <= k)) * rh + rh / 2
    bot = top + (len(rows) + .7 * len(brk)) * rh
    has_refs = any(c.get("refs") for c in cols)
    rc = row_colour or (lambda key: COL["default"])
    fmt0 = lambda v: rnd(v, 3)
    b = []
    for k, (key, _) in enumerate(rows):
        if key == default:
            b.append(f'<rect x="0" y="{f1(ky(k) - rh / 2)}" width="{W}" height="{rh}" style="fill:var(--fg);opacity:.07"/>')
    for i, c in enumerate(cols):
        x0 = lw + i * (cw + gapx)
        Xc = lambda v, x0=x0, c=c: x0 + (v - c["lo"]) / (c["hi"] - c["lo"]) * cw
        for j, t in enumerate(lines(c)):
            _fits(t, cw + gapx - 6, 12.5, True, "rowplot column title")
            b.append(T(x0, 12 + j * 14, t, "xch-label"))
        if c.get("sub"):
            _fits(c["sub"], cw + gapx - 6, 11.5, False, "rowplot column sub-title")
            b.append(T(x0, 12 + tl * 14, c["sub"], "xch-end"))
        for t in c["ticks"]:
            b.append(f'<line x1="{f1(Xc(t))}" y1="{top - 4}" x2="{f1(Xc(t))}" y2="{f1(bot)}" class="xch-grid"/>')
            b.append(T(Xc(t), bot + 14, f"{t:g}", "xch-tick", "middle"))
        for v, t in c.get("refs", []):
            b.append(L(Xc(v), top - 4, Xc(v), bot, f"stroke:{COL['null']};stroke-width:1.3;stroke-dasharray:4 3"))
            if t:
                b.append(_clamped(Xc(v), bot + 28, t, x0 - 8, x0 + cw + 10, "xch-end", "fill:var(--ink-2)"))
        fmt = c.get("fmt", fmt0)
        series = c.get("series") or [{"get": c["get"]}]
        labelled = set()
        for k, (key, _) in enumerate(rows):
            y = ky(k)
            if c.get("null"):
                nv = c["null"](key)
                if nv is not None:
                    lift = 4 if c.get("null_values") else 0
                    b.append(L(Xc(nv), y - 9 - lift, Xc(nv), y + 9 - lift, f"stroke:{COL['null']};stroke-width:2;stroke-dasharray:3 2"))
                    if c.get("null_values"):
                        b.append(_clamped(Xc(nv), y + 16, c.get("fmt", fmt0)(nv), x0 - 8, x0 + cw + 10, "xch-tick", "font-size:11px"))
                    if c.get("null_label") and "null" not in labelled:
                        labelled.add("null")
                        b.append(_clamped(Xc(nv), y - rh / 2 - 3, c["null_label"], x0 - 8, x0 + cw + 10, "xch-end", "fill:var(--ink-2)"))
            vals = [(s_, s_["get"](key)) for s_ in series]
            vals = [(s_, v) for s_, v in vals if v is not None]
            if len(vals) > 1:
                xs = [Xc(v) for _, v in vals]
                b.append(L(min(xs), y, max(xs), y, "stroke:var(--line);stroke-width:2"))
            for s_, v in vals:
                col = s_.get("colour") or rc(key)
                tip = " ".join(x for x in (re.sub(r"<[^>]+>", "", " ".join(lines(c))), s_.get("label", ""), fmt(v)) if x)
                b.append(_dot(Xc(v), y, col, 4.0, ring=s_.get("ring", False) or key == default, hollow=s_.get("hollow", False), title=tip))
                if c.get("values", True):
                    lo_, hi_ = min(u for _, u in vals), max(u for _, u in vals)
                    left_ = (v == lo_ and len(vals) > 1 and v != hi_) or (len(vals) == 1 and Xc(v) + 12 + _tw(fmt(v), 11.5, True) > x0 + cw + gapx / 2)
                    b.append(T(Xc(v) + (-9 if left_ else 9), y + 4, fmt(v), "xch-end", "end" if left_ else "start", f"fill:{col};font-weight:600"))
                if len(series) > 1 and s_.get("label") and id(s_) not in labelled:
                    labelled.add(id(s_))
                    b.append(_clamped(Xc(v), y - rh / 2 - 3, s_["label"], x0 - 8, x0 + cw + 10, "xch-end", f"fill:{col};font-weight:650"))
    for k, (key, lab) in enumerate(rows):
        y = ky(k)
        subl = (row_sub or {}).get(key)
        _fits(lab, lw - 12, 11.5, True, "rowplot row label")
        colr = rc(key) if row_colour else "var(--fg)"
        b.append(T(lw - 12, y + (-1 if subl else 4), lab, "xch-end", "end", f"fill:{colr};font-weight:{650 if key == default or not row_colour else 500}"))
        if subl:
            b.append(T(lw - 12, y + 12, subl, "xch-tick", "end", "font-size:11px"))
        if k in brk:
            b.append(L(0, y - rh / 2 - .35 * rh, W, y - rh / 2 - .35 * rh, f"stroke:{COL['null']};stroke-width:1;stroke-dasharray:2 3"))
        elif k and rh >= 26:
            b.append(L(0, y - rh / 2, W, y - rh / 2, "stroke:var(--line);stroke-width:.6"))
    return svg(W, bot + (34 if has_refs else 20), label, maxw, b)
