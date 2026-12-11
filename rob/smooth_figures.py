"""Follow-up blocks for site/content/experiments/robustness.html: every validated weighting on several
measures, and the SNEkhorn (symmetric entropic) solver validation.

Called by rob/figures.py, which owns the page, the fact file and the --check/--merge workflow. Reads only:

    rob/smooth_measurements.json   (rob/smooth_report.py; table rows, ranks, literal-PCA reference)
    rob/smooth_figure_facts.json   (its printed numbers, keys "smooth.<probe>.<arm>.<metric>")
    rob/sne_validation.json        (rob/sne_summary.py; per-site and pilot solver receipts)
    rob/sne_figure_facts.json      (its printed numbers, keys "sne.*")
    rob/sne_retry.py               (source text only: the acceptance gates, so the page cannot drift from them)

Facts added here ("smooth.fig.*") are derived from those files only, each with the path it came from.
Arms appear in the table as soon as smooth_report.py admits them (rerun with --sea ...); nothing here lists
which SEA arms passed. Sentences that depend on who leads are generated; hand-written prose relies only on
claims about the eight conventional weightings, asserted in check_claims().
"""

from __future__ import annotations

import json
import math
import re
from decimal import ROUND_HALF_UP, Decimal
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEAS = ROOT / "rob/smooth_measurements.json"
SFACTS = ROOT / "rob/smooth_figure_facts.json"
SNE = ROOT / "rob/sne_validation.json"
SNEFACTS = ROOT / "rob/sne_figure_facts.json"
SOLVER = ROOT / "rob/sne_retry.py"
GH = "https://github.com/CharlesR-W/DepthEmbedding/blob/talk-tab/rob/"

CONVENTIONAL = ("knn10", "knn15", "knn30", "ea100", "vmf5", "vmf20", "angular", "linear")
SEA = ("sea15", "sea50", "sea150")
ORDER = ("knn10", "knn15", "knn30", "ea100", "sea15", "sea50", "sea150", "vmf20", "vmf5", "angular", "linear")
LABEL = {
    "knn10": "kNN, 10",
    "knn15": "kNN, 15 (shipped)",
    "knn30": "kNN, 30",
    "ea100": "entropic, P 100",
    "sea15": "SNEkhorn, P 15",
    "sea50": "SNEkhorn, P 50",
    "sea150": "SNEkhorn, P 150",
    "vmf5": "cos kernel, κ 5",
    "vmf20": "cos kernel, κ 20",
    "angular": "angular kernel",
    "linear": "linear cosine walk",
}
SHORT = {"knn10": "kNN 10", "knn15": "kNN 15", "knn30": "kNN 30", "ea100": "entropic P 100", "sea15": "SNEkhorn P 15",
         "sea50": "SNEkhorn P 50", "sea150": "SNEkhorn P 150", "vmf5": "κ 5", "vmf20": "κ 20", "angular": "angular",
         "linear": "linear walk"}
# Families share a colour: neighbour graphs, entropic widths, exponential cosine kernels, near-linear kernels.
FAMILY = {"knn10": "var(--fg)", "knn15": "var(--fg)", "knn30": "var(--fg)",
          "ea100": "var(--x-set-in32)", "sea15": "var(--x-set-in32)", "sea50": "var(--x-set-in32)",
          "sea150": "var(--x-set-in32)", "vmf5": "var(--accent)", "vmf20": "var(--accent)",
          "angular": "var(--x-set-c100)", "linear": "var(--x-set-c100)"}
FAMILY_KEY = [("var(--fg)", "nearest-neighbour graphs"), ("var(--x-set-in32)", "entropic widths (P = perplexity)"),
              ("var(--accent)", "cosine kernels e^{κ(cos−1)}"), ("var(--x-set-c100)", "angular kernel and linear walk")]
PROBE_WORD = {"fresh": "fresh images", "dev": "development images"}

# Main table: (metric, header, subheader, group, ranked). Unranked columns are descriptors, not scores.
COLS = [
    ("effective_neighbors", "width", "eff. neighbours", "", False),
    ("split16", "halves", "raw overlap", "original score", True),
    ("seed_calibrated", "seeds", "calibrated", "original score", True),
    ("original_score", "score", "mean of both", "original score", True),
    ("pca_unit_independent", "PCA", "per layer", "nearness of the map to", False),
    ("map_knn15", "kNN 15", "all layers", "nearness of the map to", False),
    ("recall15", "neighbours", "kept of 15", "activations", True),
    ("split_ari_calibrated", "halves", "ARI, calibrated", "12 clusters", True),
    ("seed_ari_calibrated", "seeds", "ARI, calibrated", "12 clusters", True),
    ("chi2_frac", "χ² kept", "÷ bound", "12 clusters", True),
]
EXTRA = [
    ("seed_observed", "seeds, raw cosine"), ("seed_threshold95", "95% of shuffles"),
    ("split_ari", "halves ARI, raw"), ("split_ari_threshold95", "95% within-class"),
    ("seed_ari", "seeds ARI, raw"), ("seed_ari_threshold95", "95% within-class"),
    ("pca_raw_independent", "PCA of raw activations, per layer"), ("pca_unit_joint", "PCA, through-depth slice"),
    ("pca_raw_joint", "raw PCA, through-depth slice"), ("site_knn15", "kNN 15, mean of single layers"),
]
MEASURE_WORD = {
    "original_score": "original score",
    "split16": "split-half reproducibility",
    "seed_calibrated": "seed similarity",
    "recall15": "activation neighbours kept",
    "split_ari_calibrated": "cluster agreement between halves",
    "seed_ari_calibrated": "cluster agreement between seeds",
    "chi2_frac": "χ² kept by the clusters",
}
SITE_WORD = {0: "layer 1", 1: "layer 2", 10: "pooled", 11: "scores"}
METHODS = [("torchdr64", "TorchDR"), ("authors64", "authors’ code"), ("dual64", "direct dual solve"),
           ("ea-dual64", "direct, EA start")]
# Acceptance gates as stated on the page; check_claims() finds each literal in rob/sne_retry.py.
GATES = {'raw["row_sum_error"] > 2e-5': "row mass within 2 × 10⁻⁵ of 1",
         'd["active_entropy_error"] <= 5e-4': "entropy of every active row within 5 × 10⁻⁴ nats of log P",
         'd["entropy_shortfall"] <= 2e-4': "no row more than 2 × 10⁻⁴ nats below it",
         'd["complementarity"] <= 2e-4': "complementary slackness within 2 × 10⁻⁴",
         "stationarity > 2e-3": "the matrix rebuilt from the returned dual variables within 2 × 10⁻³ (row L1)",
         "abs(primal - dual_bound) > 5e-4 * max(1.0, abs(primal))": "primal and dual objectives within 5 × 10⁻⁴ (relative)",
         'diag["replay_l1_max"] > 2e-3': "training rows replayed as held-out rows within 2 × 10⁻³ (row L1)"}

D: dict = {}      # smooth_measurements.json
S: dict = {}      # sne_validation.json


def _load():
    if not D:
        D.update(json.loads(MEAS.read_text()))
        S.update(json.loads(SNE.read_text()))


# ---------------------------------------------------------------- derived facts

def _round(x, places):
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def _sig(x, n=2):
    """Two significant figures, halves up; scientific with a real minus and superscripts below 10⁻³."""
    x = float(x)
    if x == 0:
        return "0"
    e = math.floor(math.log10(abs(x)))
    m = Decimal(repr(x)).scaleb(-e).quantize(Decimal(1).scaleb(1 - n), rounding=ROUND_HALF_UP)
    if abs(m) >= 10:
        m, e = m / 10, e + 1
    if -3 <= e < 3:
        return _round(x, max(0, n - 1 - e))
    sup = str(e).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{m} × 10{sup}"


def _fact(value, text, source):
    return {"value": value, "text": text, "tier": "P", "source": source}


def _spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return cov / math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))


def _m(probe, arm, key):
    return D["probes"][probe]["rows"][arm]["metrics"][key]


def _pilot_cases():
    """One entry per pilot case; the later stage's attempt replaces an earlier one with the same method."""
    cases = {}
    for i, item in enumerate(S["pilot"]):
        key = (item["probe"], item["aff"], item["net"], item["bank"], item["site"])
        case = cases.setdefault(key, {"item": item, "attempts": {}})
        for j, a in enumerate(item["attempts"]):
            case["attempts"][a["method"]] = (a, f"pilot[{i}].attempts[{j}]")
    return cases


def _case_id(key):
    probe, aff, net, bank, site = key
    return f"{probe}.{aff}.{net}.{bank}.s{site}"


def derived():
    """smooth.fig.* facts, each from smooth_measurements.json or sne_validation.json only."""
    _load()
    out = {}
    src = "smooth_measurements.json / "
    for probe in D["probes"]:
        conv = [a for a in CONVENTIONAL if a in D["probes"][probe]["rows"]]
        allarms = [a for a in D["arms"]]
        for name, arms in (("conv", conv), ("all", allarms)):
            for other in ("pca_unit_independent", "recall15", "map_knn15"):
                r = _spearman([_m(probe, a, "split16") for a in arms], [_m(probe, a, other) for a in arms])
                out[f"smooth.fig.{probe}.rho_{name}.split16.{other}"] = _fact(
                    r, _round(r, 2), src + f"probes.{probe}.rows.<{','.join(arms)}>.metrics.split16 vs {other}"
                    " / Spearman rank correlation, ties averaged")
            out[f"smooth.fig.{probe}.n_{name}"] = _fact(len(arms), str(len(arms)), src + f"probes.{probe}.rows (count)")
        six = [k for k, *_ in COLS if k != "effective_neighbors"][:6]
        diffs = [abs(_m(probe, "linear", k) - _m(probe, "angular", k)) for k in six]
        out[f"smooth.fig.{probe}.linear_angular.maxdiff6"] = _fact(
            max(diffs), _round(max(diffs), 3),
            src + f"probes.{probe}.rows.<linear,angular>.metrics.<{','.join(six)}> / max |difference|")
        d = _m(probe, "vmf5", "original_score") - _m(probe, "linear", "original_score")
        out[f"smooth.fig.{probe}.vmf5_minus_linear.original_score"] = _fact(
            d, _round(d, 3), src + f"probes.{probe}.rows.<vmf5 − linear>.metrics.original_score")
        for a in allarms:
            w = _m(probe, a, "effective_neighbors")
            out[f"smooth.fig.{probe}.{a}.width"] = _fact(w, _round(w, 0), src + f"probes.{probe}.rows.{a}.metrics.effective_neighbors")
        if all("effective_neighbors" in D["probes"][probe]["rows"][a]["metrics"] for a in allarms):
            for name, arms in (("conv", conv), ("all", allarms)):
                w = [_m(probe, a, "effective_neighbors") for a in arms]
                for other in ("split16", "recall15", "pca_unit_independent", "seed_calibrated"):
                    r = _spearman(w, [_m(probe, a, other) for a in arms])
                    out[f"smooth.fig.{probe}.rho_{name}.width.{other}"] = _fact(
                        r, _round(r, 2), src + f"probes.{probe}.rows.<{','.join(arms)}>.metrics.effective_neighbors"
                        f" vs {other} / Spearman rank correlation, ties averaged")
    # Solver: pilot diagnostics per case and method, production counts per arm and probe.
    s = "sne_validation.json / "
    for key, case in _pilot_cases().items():
        cid = _case_id(key)
        for method, (a, path) in case["attempts"].items():
            p = f"smooth.fig.sne.pilot.{cid}.{method}"
            for k in ("row_sum_error", "active_entropy_error", "complementarity"):
                if k in a["checks"]:
                    out[f"{p}.{k}"] = _fact(a["checks"][k], _sig(a["checks"][k]), s + f"{path}.checks.{k}")
            if a["worst_rows"] and not a["passed"]:
                i, w = max(enumerate(a["worst_rows"]), key=lambda t: abs(t[1]["row_mass"] - 1))
                out[f"{p}.worst.cifar_id"] = _fact(w["cifar_id"], str(w["cifar_id"]), s + f"{path}.worst_rows[{i}].cifar_id")
                out[f"{p}.worst.row_mass"] = _fact(w["row_mass"], _round(w["row_mass"], 4), s + f"{path}.worst_rows[{i}].row_mass")
                out[f"{p}.worst.entropy"] = _fact(w["entropy"], _round(w["entropy"], 3), s + f"{path}.worst_rows[{i}].entropy")
                out[f"{p}.entropy_target"] = _fact(a["entropy_target"], _round(a["entropy_target"], 3), s + f"{path}.entropy_target")
    for m, st in S["pilot_by_method"].items():
        out[f"smooth.fig.sne.pilot.{m.replace('-', '_')}.failed"] = _fact(
            st["tried"] - st["passed"], str(st["tried"] - st["passed"]), s + f"pilot_by_method.{m}.tried − passed")
    for aff in SEA:
        for probe in ("dev", "fresh"):
            rows = [x for x in S["sites"] if x["aff"] == aff and x["probe"] == probe]
            for k, v in (("measured", len(rows)), ("valid", sum(x["valid"] for x in rows))):
                out[f"smooth.fig.sne.{aff}.{probe}.{k}"] = _fact(
                    v, str(v), s + f"sites[aff={aff}, probe={probe}]" + (" (count)" if k == "measured" else ".valid (count)"))
    return out


def facts():
    """Everything the follow-up blocks print: the report's facts, the solver summary's, and the derived ones."""
    out = {}
    for path in (SFACTS, SNEFACTS):
        out.update(json.loads(path.read_text()))
    for k, v in out.items():   # the solver summary prints "6.9e-08"; the page prints 6.9 × 10⁻⁸ (same value)
        if k.startswith("sne.") and isinstance(v["value"], float) and "e-" in v["text"]:
            out[k] = dict(v, text=_sig(v["value"]))
    out.update(derived())
    return out


# ---------------------------------------------------------------- shared helpers

def _arms(probe=None):
    _load()
    arms = [a for a in ORDER if a in D["arms"]]
    missing = set(D["arms"]) - set(arms)
    if missing:
        raise SystemExit(f"no label/order for arms {sorted(missing)}")
    return arms


def _leaders(probe, key):
    return [a for a in _arms() if D["probes"][probe]["ranks"][key][a] == 1]


def _pending():
    _load()
    return [a for a in SEA if a not in D["arms"]]


def _join(xs, conj="and"):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + f" {conj} " + xs[-1]


def _held_out(F):
    """Arms whose fresh scores were measured once the original choice was frozen (original fact file)."""
    return [a for a in _arms() if f"affinity.fresh.{a}.split" in F]


def _width_ready():
    return all("effective_neighbors" in D["probes"][p]["rows"][a]["metrics"] for p in D["probes"] for a in _arms())


# ---------------------------------------------------------------- tables

STICKY = "position:sticky;left:0;background:var(--bg);z-index:1"
LEAD = "font-weight:700;color:var(--accent)"


def table_main(T, V, F, probe):
    arms = _arms()
    held = set(_held_out(F))
    groups = []
    for _, _, _, g, _ in COLS:
        if groups and groups[-1][0] == g:
            groups[-1][1] += 1
        else:
            groups.append([g, 1])
    h1 = f'<th style="{STICKY}"></th>' + "".join(
        f'<th colspan="{n}" style="text-align:center;border-bottom:1px solid var(--line)">{escape(g)}</th>' for g, n in groups)
    h2 = f'<th style="{STICKY}">weighting</th>' + "".join(
        f'<th>{escape(h)}<br><span style="font-weight:400">{escape(s)}</span></th>' for _, h, s, _, _ in COLS)
    rows = []
    for a in arms:
        mark = "*" if a in held else ""
        cells = [f'<th style="{STICKY};color:{FAMILY[a]}">{escape(LABEL[a])}{mark}</th>']
        for key, _, _, _, ranked in COLS:
            tok = T(f"smooth.fig.{probe}.{a}.width" if key == "effective_neighbors" else f"smooth.{probe}.{a}.{key}")
            lead = ranked and V(f"smooth.{probe}.{a}.rank.{key}") == 1
            cells.append(f'<td style="{LEAD}">{tok}</td>' if lead else f"<td>{tok}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    lit = f"smooth.{probe}.literal."
    ref = {"split16": T(lit + "pca_unit_split_overlap"), "seed_calibrated": "≤ 1",
           "original_score": "≤ " + T(lit + "pca_unit_original_score_upper_bound"), "recall15": T(lit + "pca_unit_recall15")}
    rows.append(f'<tr style="border-top:2px solid var(--line)"><th style="{STICKY};font-style:italic">literal PCA, no walk</th>'
                + "".join(f'<td style="font-style:italic">{ref.get(k, "–")}</td>' for k, *_ in COLS) + "</tr>")
    return ('<div class="x-tablewrap"><table class="x-mini" style="font-size:12.5px;white-space:nowrap">'
            f"<thead><tr>{h1}</tr><tr>{h2}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>")


def table_extra(T, probe):
    head = f'<th style="{STICKY}">{PROBE_WORD[probe]}</th>' + "".join(f"<th>{escape(h)}</th>" for _, h in EXTRA)
    rows = ["<tr>" + f'<th style="{STICKY}">{escape(LABEL[a])}</th>'
            + "".join(f"<td>{T(f'smooth.{probe}.{a}.{k}')}</td>" for k, _ in EXTRA) + "</tr>" for a in _arms()]
    return ('<div class="x-tablewrap"><table class="x-mini" style="font-size:12.5px;white-space:nowrap">'
            f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>")


def table_leaders(T):
    rows = []
    for key, word in MEASURE_WORD.items():
        cells = [escape(word)]
        for probe in ("fresh", "dev"):
            lead = _leaders(probe, key)
            cells.append(" = ".join(escape(SHORT[a]) for a in lead) + " · " + T(f"smooth.{probe}.{lead[0]}.{key}"))
        rows.append("<tr><th>" + cells[0] + "</th>" + "".join(f"<td>{c}</td>" for c in cells[1:]) + "</tr>")
    return ('<div class="x-tablewrap"><table class="x-mini"><thead><tr><th>highest on</th><th>fresh images</th>'
            f"<th>development</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>")


# ---------------------------------------------------------------- figure

def _f1(x):
    return f"{x:.1f}".rstrip("0").rstrip(".")


def _text(x, y, s, cls="xch-tick", anchor="start", style=""):
    st = f' style="{style}"' if style else ""
    return f'<text x="{_f1(x)}" y="{_f1(y)}" class="{cls}" text-anchor="{anchor}"{st}>{s}</text>'


def _ticks(lo, hi):
    span = hi - lo
    step = next(s for s in (0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 20, 50, 100) if span / s <= 5)
    t = math.ceil(lo / step - 1e-9) * step
    out = []
    while t <= hi + 1e-9:
        out.append(round(t, 6))
        t += step
    return out


def _range(vals, pad=0.04):
    lo, hi = min(vals), max(vals)
    span = max(hi - lo, 0.05)
    return lo - pad * span, hi + pad * span


def _place(cands, boxes, x0, x1, y0, y1):
    for c in cands:
        bx = c[3]
        if bx[0] < x0 + 2 or bx[2] > x1 + 40 or bx[1] < y0 - 12 or bx[3] > y1 + 2:
            continue
        if not any(bx[0] < b[2] and b[0] < bx[2] and bx[1] < b[3] and b[1] < bx[3] for b in boxes):
            return c
    return cands[0]


def fig_panels(V, T):
    """Small multiples sharing one x axis; fresh dots, a tail back to each arm's development position."""
    arms = _arms()
    width = _width_ready()
    if width:
        xkey, xlab, logx = "effective_neighbors", "measured width: effective neighbours per image (log scale)", True
        panels = [("split16", "Split-half reproducibility", "raw overlap of 16 modes", "pca_unit_split_overlap"),
                  ("recall15", "Activation neighbours kept", "share of each image’s 15", "pca_unit_recall15"),
                  ("pca_unit_independent", "Nearness of each layer’s modes to activation PCA", "chance-adjusted", None)]
    else:
        xkey, xlab, logx = "split16", "split-half reproducibility (raw overlap of 16 modes)", False
        panels = [("recall15", "Activation neighbours kept", "share of each image’s 15 nearest", "pca_unit_recall15"),
                  ("pca_unit_independent", "Nearness of each layer’s modes to activation PCA", "chance-adjusted overlap", None)]
    W, x0, x1, ph = 420, 40, 318, 190
    xs = [_m(p, a, xkey) for p in ("fresh", "dev") for a in arms]
    tx = (lambda v: math.log10(v)) if logx else (lambda v: v)
    xlo, xhi = _range([tx(v) for v in xs])
    X = lambda v: x0 + (tx(v) - xlo) / (xhi - xlo) * (x1 - x0)
    b, y = [], 0
    # key
    b.append(f'<circle cx="{x0 + 4}" cy="8" r="4.4" style="fill:var(--fg)"/>')
    b.append(_text(x0 + 12, 12, "fresh images", "xch-end"))
    b.append(f'<circle cx="{x0 + 104}" cy="8" r="2.6" style="fill:var(--bg);stroke:var(--mute);stroke-width:1.2"/>')
    b.append(_text(x0 + 110, 12, "development images, joined", "xch-end"))
    b.append(f'<line x1="{x0 + 262}" y1="8" x2="{x0 + 282}" y2="8" style="stroke:var(--x-set-c100);stroke-width:1.4;stroke-dasharray:5 3"/>')
    b.append(_text(x0 + 286, 12, "literal PCA", "xch-end"))
    y, spans = 34, []
    for key, title, sub, lit in panels:
        b.append(_text(4, y, escape(title), "xch-label"))
        b.append(_text(4, y + 14, escape(sub), "xch-end"))
        top, bot = y + 26, y + 26 + ph
        spans.append((top, bot))
        ys = [_m(p, a, key) for p in ("fresh", "dev") for a in arms]
        if lit:
            ys += [D["probes"][p]["literal_pca"]["metrics"][lit] for p in ("fresh",)]
        ylo, yhi = _range(ys, 0.08)
        Y = lambda v, top=top, bot=bot, ylo=ylo, yhi=yhi: bot - (v - ylo) / (yhi - ylo) * (bot - top)
        for t in _ticks(ylo, yhi):
            b.append(f'<line x1="{x0}" y1="{_f1(Y(t))}" x2="{x1}" y2="{_f1(Y(t))}" class="xch-grid"/>')
            b.append(_text(x0 - 5, Y(t) + 4, f"{t:g}", anchor="end"))
        if lit:
            ly = Y(D["probes"]["fresh"]["literal_pca"]["metrics"][lit])
            b.append(f'<line x1="{x0}" y1="{_f1(ly)}" x2="{x1}" y2="{_f1(ly)}" '
                     'style="stroke:var(--x-set-c100);stroke-width:1.4;stroke-dasharray:5 3"/>')
            b.append(_text(x0 + 2, ly - 4, "literal PCA", "xch-end", style="fill:var(--x-set-c100)"))
        pts = {a: (X(_m("fresh", a, xkey)), Y(_m("fresh", a, key))) for a in arms}
        for a in arms:
            dx, dy = X(_m("dev", a, xkey)), Y(_m("dev", a, key))
            fx, fy = pts[a]
            b.append(f'<line x1="{_f1(dx)}" y1="{_f1(dy)}" x2="{_f1(fx)}" y2="{_f1(fy)}" style="stroke:{FAMILY[a]};stroke-width:1;opacity:.55"/>')
            b.append(f'<circle cx="{_f1(dx)}" cy="{_f1(dy)}" r="2.6" style="fill:var(--bg);stroke:{FAMILY[a]};stroke-width:1.2"/>')
        boxes = [(x - 5, y_ - 5, x + 5, y_ + 5) for x, y_ in pts.values()]
        for a in sorted(arms, key=lambda a: -pts[a][1]):
            fx, fy = pts[a]
            s = SHORT[a]
            w = 5.9 * len(s)
            cands = []
            for d in (7, 16, 26, 36):
                for dy in (0, -1, 1, -2, 2):
                    for side in (1, -1):
                        lx_ = fx + side * d
                        ly0 = fy + 4 + dy * 11
                        x_a, x_b = (lx_, lx_ + w) if side > 0 else (lx_ - w, lx_)
                        cands.append((lx_, ly0, "start" if side > 0 else "end", (x_a, ly0 - 10, x_b, ly0 + 1)))
            lx, ly_, anc, box = _place(cands, boxes, x0, x1, top, bot)
            boxes.append(box)
            if abs(lx - fx) > 8 or abs(ly_ - fy - 4) > 1:
                ex = box[0] if anc == "start" else box[2]
                b.append(f'<line x1="{_f1(fx)}" y1="{_f1(fy)}" x2="{_f1(ex)}" y2="{_f1(ly_ - 4)}" '
                         f'style="stroke:{FAMILY[a]};stroke-width:.6;opacity:.6"/>')
            b.append(_text(lx, ly_, escape(s), "xch-end", anc, f"fill:{FAMILY[a]}"))
        for a in arms:
            fx, fy = pts[a]
            b.append(f'<circle cx="{_f1(fx)}" cy="{_f1(fy)}" r="4.4" class="xch-dot" style="fill:{FAMILY[a]}"/>')
        y = bot + 18
    xt = ([v for v in (1, 3, 10, 30, 100, 300, 1000, 3000, 10000) if xlo <= math.log10(v) <= xhi] if logx
          else _ticks(xlo, xhi))
    for v in xt:
        for top_, bot_ in spans:
            b.append(f'<line x1="{_f1(X(v))}" y1="{_f1(top_)}" x2="{_f1(X(v))}" y2="{_f1(bot_)}" class="xch-grid"/>')
        b.append(_text(X(v), y - 4, f"{v:,}" if logx else f"{v:g}", anchor="middle"))
    b.append(_text((x0 + x1) / 2, y + 12, escape(xlab), "xch-axis", "middle"))
    H = y + 20
    label = ("Small multiples with one dot per weighting on fresh images and a thin tail to its development position. "
             f"Horizontal axis: {xlab}. Panels: " + "; ".join(t for _, t, _, _ in panels)
             + ". The dashed line marks literal PCA where it has a value.")
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{escape(label)}" '
            f'style="width:100%;max-width:560px;height:auto;display:block;font-family:var(--sans)">\n'
            + "\n".join(b) + "\n</svg>")


def fig_key():
    out = ['<div class="xm-key">']
    for col, lab in FAMILY_KEY:
        out.append(f'<span class="xm-chip"><i style="background:{col}"></i>{escape(lab)}</span>')
    out.append("</div>")
    return "".join(out)


# ---------------------------------------------------------------- generated sentences

def answer(T, V, F):
    """Appended to the page's answer: what the follow-up found about the original recommendation."""
    n = len(_arms())
    top = _leaders("fresh", "original_score")
    knn = [a for a in ("knn10", "knn15", "knn30") if a in _arms()]
    fewer = all(V(f"smooth.fresh.vmf5.recall15") < V(f"smooth.fresh.{a}.recall15") for a in knn)
    s = (f' A <a href="#experiments/rb-followup">follow-up</a> scored {n} weightings on fresh images and on more measures; '
         "no weighting is highest on all of them. ")
    if top == ["vmf5"]:
        s += "κ 5 still has the highest original score"
    else:
        s += _join(escape(SHORT[a]) for a in top) + " now has the highest original score"
    if fewer:
        s += (", while keeping fewer of each image’s 15 nearest activation neighbours than any kNN graph ("
              + T("smooth.fresh.vmf5.recall15") + " against " + T("smooth.fresh.knn15.recall15") + " for kNN 15)")
    s += "."
    if _pending():
        s += " " + status_sentence(T)
    return s


def _fitted(aff):
    return f"sne.{aff}.valid" in _F and _F[f"sne.{aff}.valid"]["value"] == _F[f"sne.{aff}.expected"]["value"]


def status_sentence(T):
    """Where each SNEkhorn perplexity stands: solver checks first, then scoring."""
    pend = _pending()
    if not pend:
        return (f"All {T('sne.valid')} of the {T('sne.expected')} layer fits passed every check, "
                "so all three perplexities are scored in the table above.")
    fitted = [a for a in pend if _fitted(a)]
    unfit = [a for a in pend if not _fitted(a)]
    s = []
    if fitted:
        s.append("SNEkhorn at " + _join("P " + a[3:] for a in fitted) + " passed every solver check on all of "
                 + ("its" if len(fitted) == 1 else "their") + " layer fits; "
                 + ("its scores are" if len(fitted) == 1 else "their scores are") + " still being computed")
    if unfit:
        s.append("SNEkhorn at " + _join("P " + a[3:] for a in unfit) + " is still being fitted")
    return "; ".join(s) + ", so the leaders here may change."


def leaders_sentence(T):
    """Which weighting is highest on each fresh measure, grouped by weighting."""
    by = {}
    for key, word in MEASURE_WORD.items():
        for a in _leaders("fresh", key):
            by.setdefault(a, []).append(word)
    parts = [f"{escape(SHORT[a])} on {_join(ws)}" for a, ws in by.items()]
    s = f"On fresh images the highest of the {len(_arms())} measured weightings is " + "; ".join(parts) + "."
    if _pending():
        s += " These are not final: " + status_sentence(T)
    return s


def width_sentence(T):
    if not _width_ready():
        return "A measured width per weighting (effective neighbours per image) is being added."
    p, q = "smooth.fig.fresh.rho_all.width.", "smooth.fig.dev.rho_all.width."
    both = lambda k: f"{T(p + k)} ({T(q + k)} on development)"
    return (f"Across all {len(_arms())} weightings, wider ones (more effective neighbours per image) reproduce better "
            f"across halves, rank correlation {both('split16')}, sit nearer PCA, {both('pca_unit_independent')}, "
            f"and keep fewer activation neighbours, {both('recall15')}; width says little about seed similarity, "
            f"{both('seed_calibrated')}.")


# ---------------------------------------------------------------- solver section

def _cell(T, cid, method, att):
    if att is None:
        return "–"
    a, _ = att
    if a["passed"]:
        return "passes"
    p = f"smooth.fig.sne.pilot.{cid}.{method}"
    if f"{p}.row_sum_error" in _F:
        return (f"fails<br><span style=\"color:var(--mute)\">mass {T(p + '.row_sum_error')}<br>"
                f"entropy {T(p + '.active_entropy_error')}</span>")
    err = a["error"] or ""
    return "fails<br><span style=\"color:var(--mute)\">" + ("non-finite duals" if "NaN" in err else escape(err.split(":")[0])) + "</span>"


_F: dict = {}


def table_pilot(T, F):
    cases = _pilot_cases()
    used = [m for m, _ in METHODS if any(m in c["attempts"] for c in cases.values())]
    head = "<th>perplexity</th><th>test layer</th>" + "".join(f"<th>{lab}</th>" for m, lab in METHODS if m in used)
    rows = []
    for key in sorted(cases, key=lambda k: (int(k[1][3:]), k[3] != "full")):
        c = cases[key]
        probe, aff, net, bank, site = key
        where = ("all 2,000 images" if bank == "full" else "1,000-image half") + ", " + SITE_WORD.get(site, f"layer {site + 1}")
        cid = _case_id(key)
        rows.append(f"<tr><th>P {aff[3:]}</th><td>{escape(where)}</td>"
                    + "".join(f"<td>{_cell(T, cid, m, c['attempts'].get(m))}</td>" for m in used) + "</tr>")
    return ('<div class="x-tablewrap"><table class="x-mini" style="font-size:12.5px">'
            f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>")


def worst_rows(T, F):
    items = []
    for key, c in sorted(_pilot_cases().items(), key=lambda kv: (int(kv[0][1][3:]), kv[0][3] != "full")):
        cid = _case_id(key)
        for m, lab in METHODS:
            p = f"smooth.fig.sne.pilot.{cid}.{m}"
            if f"{p}.worst.cifar_id" in F:
                where = ("full" if key[3] == "full" else "half") + ", " + SITE_WORD.get(key[4], f"layer {key[4] + 1}")
                items.append(f"<li>P {key[1][3:]}, {where}, {lab}: CIFAR-10 test image {T(p + '.worst.cifar_id')}, "
                             f"row mass {T(p + '.worst.row_mass')}, entropy {T(p + '.worst.entropy')} "
                             f"against log P = {T(p + '.entropy_target')} nats</li>")
    return '<ul style="font-size:13.5px;margin:4px 0 12px">' + "".join(items) + "</ul>"


def table_production(T):
    _load()
    head = ("<th>perplexity</th><th>layer fits passed</th><th>TorchDR</th><th>direct</th><th>direct, EA start</th>"
            "<th>worst row mass</th><th>worst replay</th><th>worst rebuild</th><th>in the score table</th>")
    rows = []
    for aff in SEA:
        p = f"sne.{aff}."
        per = [f"{T(f'smooth.fig.sne.{aff}.{pr}.valid')} of {T(f'smooth.fig.sne.{aff}.{pr}.measured')} {pr}"
               for pr in ("dev", "fresh") if S and any(x["aff"] == aff and x["probe"] == pr for x in S["sites"])]
        passed = (f"{T(p + 'valid')} of {T(p + 'expected')}" + (f" ({'; '.join(per)})" if per else "")) if per else \
            f"0 of {T(p + 'expected')} so far"
        diag = [T(p + k) if (p + k) in _F else "–" for k in ("max_row_sum_error", "max_replay_l1_max", "max_stationarity_row_l1")]
        rows.append(f"<tr><th>P {aff[3:]}</th><td>{passed}</td><td>{T(p + 'torchdr64')}</td><td>{T(p + 'dual64')}</td>"
                    f"<td>{T(p + 'ea_dual64')}</td>" + "".join(f"<td>{d}</td>" for d in diag)
                    + f"<td>{'yes' if aff in D['arms'] else 'not yet'}</td></tr>")
    return ('<div class="x-tablewrap"><table class="x-mini" style="font-size:12.5px;white-space:nowrap">'
            f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>")


def gates():
    return "; ".join(GATES.values())


# ---------------------------------------------------------------- claims behind hand-written prose

def check_claims(V, F):
    _load()
    src = SOLVER.read_text()
    for lit in GATES:
        assert lit in src, f"gate {lit!r} no longer in {SOLVER.name}: update GATES and the page"
    for probe in ("fresh", "dev"):
        conv = [a for a in CONVENTIONAL if a in D["arms"]]
        assert len(conv) == 8, conv
        m = lambda a, k: _m(probe, a, k)
        # split-half order follows PCA nearness among the eight conventional weightings, not neighbours kept
        assert V(f"smooth.fig.{probe}.rho_conv.split16.pca_unit_independent") >= 0.85
        assert V(f"smooth.fig.{probe}.rho_conv.split16.recall15") <= 0.0
        # the three highest on split-half are the three nearest to PCA (κ 5, angular, linear)
        top3 = sorted(conv, key=lambda a: -m(a, "split16"))[:3]
        near3 = sorted(conv, key=lambda a: -m(a, "pca_unit_independent"))[:3]
        assert set(top3) == set(near3) == {"vmf5", "angular", "linear"}, (top3, near3)
        # those three are farther from kNN 15 than every kNN graph and the entropic width
        assert max(m(a, "map_knn15") for a in top3) < min(m(a, "map_knn15") for a in ("knn10", "knn30", "ea100"))
        # and keep fewer activation neighbours than every kNN graph
        assert max(m(a, "recall15") for a in top3) < min(m(a, "recall15") for a in ("knn10", "knn15", "knn30"))
        # literal PCA keeps more neighbours than any conventional walk
        lit = D["probes"][probe]["literal_pca"]["metrics"]
        assert lit["pca_unit_recall15"] > max(m(a, "recall15") for a in conv)
        assert lit["pca_raw_recall15"] > max(m(a, "recall15") for a in conv)
        # even with a perfect seed score, literal PCA's original score stays below κ 5's
        assert lit["pca_unit_original_score_upper_bound"] < m("vmf5", "original_score")
        assert lit["pca_raw_original_score_upper_bound"] < m("vmf5", "original_score")
        # linear and angular nearly coincide on the score and geometry columns; κ 5 above linear on the score
        assert V(f"smooth.fig.{probe}.linear_angular.maxdiff6") < 0.01
        assert V(f"smooth.fig.{probe}.vmf5_minus_linear.original_score") > 0
        # κ 20: concentrated kernel, lowest split-half and farthest from PCA among conventional
        assert min(conv, key=lambda a: m(a, "split16")) == "vmf20"
        assert min(conv, key=lambda a: m(a, "pca_unit_independent")) == "vmf20"
        # no conventional weighting is highest on every ranked column
        conv_lead = {k: max(conv, key=lambda a: m(a, k)) for k in MEASURE_WORD}
        assert len(set(conv_lead.values())) > 1, conv_lead
        # κ 5 leads raw cluster agreement for halves and seeds among the conventional eight
        assert max(conv, key=lambda a: m(a, "split_ari")) == "vmf5" and max(conv, key=lambda a: m(a, "seed_ari")) == "vmf5"
    # width sentence: its directions and "says little" hold on both probes across every arm in the table
    if _width_ready():
        for probe in ("fresh", "dev"):
            w = lambda k: V(f"smooth.fig.{probe}.rho_all.width.{k}")
            assert w("split16") >= 0.5 and w("pca_unit_independent") >= 0.5 and w("recall15") <= -0.5, probe
            assert abs(w("seed_calibrated")) < 0.3, probe
    # interpretation box: across all weightings in the table, the original score co-varies with PCA nearness
    for probe in ("fresh", "dev"):
        arms = _arms()
        assert _spearman([_m(probe, a, "original_score") for a in arms],
                         [_m(probe, a, "pca_unit_independent") for a in arms]) >= 0.8, probe
    # held-out arms: exactly the two compared after the original freeze
    assert _held_out(F) == ["knn15", "vmf5"], _held_out(F)
    # solver pilot: the direct solve passed every case it ran; TorchDR and the authors' code each failed at least one,
    # and every pilot case where TorchDR failed was then passed by the direct solve
    cases = _pilot_cases()
    for key, c in cases.items():
        at = c["attempts"]
        if "dual64" in at:
            assert at["dual64"][0]["passed"], key
        if "torchdr64" in at and not at["torchdr64"][0]["passed"]:
            assert "dual64" in at and at["dual64"][0]["passed"], key
        if "authors64" in at:
            assert not at["authors64"][0]["passed"], key
    assert any(not c["attempts"]["torchdr64"][0]["passed"] for c in cases.values() if "torchdr64" in c["attempts"])
    assert {k[1] for k in cases} == set(SEA)
    # every admitted SEA arm has all its layer fits validated
    for aff in D["arms"]:
        if aff in SEA:
            assert V(f"sne.{aff}.valid") == V(f"sne.{aff}.expected"), aff


# ---------------------------------------------------------------- blocks for figures.py

def blocks(T, V, F):
    global _F
    _F = F    # figures.py fills F after this call; keep the reference, not a copy
    return {
        "smooth-answer": lambda: answer(T, V, F),
        "smooth-fig": lambda: fig_panels(V, T) + "\n" + fig_key(),
        "smooth-leaders": lambda: leaders_sentence(T),
        "smooth-table-fresh": lambda: table_main(T, V, F, "fresh"),
        "smooth-table-dev": lambda: table_main(T, V, F, "dev"),
        "smooth-extra-fresh": lambda: table_extra(T, "fresh"),
        "smooth-extra-dev": lambda: table_extra(T, "dev"),
        "smooth-width": lambda: width_sentence(T),
        "sne-status": lambda: status_sentence(T),
        "sne-pilot": lambda: table_pilot(T, F),
        "sne-worst": lambda: worst_rows(T, F),
        "sne-production": lambda: table_production(T),
        "sne-gates": gates,
    }
