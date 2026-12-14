"""Report `planted` (DRAFT, one seed): does SLaTE recover a planted hierarchy?

The Random Hierarchy Model (Cagnetta et al., arXiv:2307.02129) generates inputs from a known tree.  One CNN is trained on it;
SLaTE's clusters of a nested probe set are scored against the tree's groups, through training and across SLaTE's settings,
beside k-means on activations and linear CKA.  Every number is read from `rhm/results/main_page.json`, the extract that
`rhm/aggregate.py main` writes from the Modal run's outputs; nothing is typed here and nothing is recomputed.

    uv run python site/xsite/gen_rep_planted.py            # writes the fragment, the facts and the payload
    uv run python site/xsite/gen_rep_planted.py --check    # exit 1 if any of the three is out of date
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rep  # noqa: E402
from rep import COL, L, T, arrow, f1, rnd, sub, sup  # noqa: E402

ROOT = rep.ROOT
ENTRY, PRE = "planted", "rpl"
TITLE = "Does SLaTE recover a planted hierarchy?"
PAGE = ROOT / f"site/content/experiments/{ENTRY}.html"
OUT_FACTS = ROOT / f"site/assets/x/{ENTRY}.facts.json"
OUT_CARD = ROOT / f"site/assets/x/{ENTRY}.json"
GH = "https://github.com/CharlesR-W/DepthEmbedding/blob/talk-tab/"
SRC = ROOT / "rhm/results/main_page.json"
SRCN = "main_page.json"

D = json.loads(SRC.read_text())
F = rep.Facts(ENTRY)
HEAD, MAIN = D["head"], D["main"]          # 'K24_k32', 'knn15_c1_own_hidden'
E, TM = D["end"], D["time"]
RUN = TM["run"]
CURVE = {c["step"]: c for c in D["runs"][RUN]["curve"]}
LAST = E["step"]

# ---------------------------------------------------------------- names, colours
SK = ["l1", "l2", "l3", "lg"]                                   # the four sites SLaTE is run on
SN = {"in": "input", "l1": "layer 1", "l2": "layer 2", "l3": "layer 3", "lg": "logits"}
LN = ["class", "depth 1", "depth 2"]                            # planted levels, depth 0, 1, 2
LAYC = {"l1": "var(--x-set-in32)", "l2": "var(--x-set-c100c)", "l3": "var(--x-set-veh)", "lg": "var(--x-set-anim)"}
LEVC = ["var(--fg)", "var(--accent)", "var(--x-set-c100)"]
INK = "fill:var(--ink-2)"
FG = "fill:var(--fg)"
# settings of the end-of-training sweep: page key -> (tag in the run, label)
SETS = {"def": (MAIN, "default: 15-NN, t = t*"), "c001": ("knn15_c0.01_own_hidden", "t = 0.01 t*"), "c01": ("knn15_c0.1_own_hidden", "t = 0.1 t*"),
        "c10": ("knn15_c10_own_hidden", "t = 10 t*"), "c100": ("knn15_c100_own_hidden", "t = 100 t*"),
        "knn5": ("knn5_c1_own_hidden", "5-NN"), "knn30": ("knn30_c1_own_hidden", "30-NN"), "knn60": ("knn60_c1_own_hidden", "60-NN"),
        "ea15": ("ea15_c1_own_hidden", "Gaussian, perplexity 15"), "ea50": ("ea50_c1_own_hidden", "Gaussian, perplexity 50"),
        "noscale": ("knn15_c1_none_hidden", "no per-layer scale"), "nologits": ("knn15_c1_own_layers", "without the logits"),
        "withinput": ("knn15_c1_own_all", "with the input layer"), "perm": ("control_permuted", "layers shuffled, own t*"),
        "permt": ("control_permuted_t", "layers shuffled (control)")}
PROBES = {"resh": ("n4416~1", "main probe, reshuffled"), "n2264": ("n2264", "probe 2 × 2 × 64"), "n8804": ("n8804", "probe 8 × 8 × 4"),
          "iid": ("iid", "random (iid) probe")}
FINALS = {name: r for name, r in D["runs"].items() if r["cfg"]["role"] == "final"}
KS, KGRID = (8, 24, 64, 192), (8, 16, 32, 64, 128, 256)

mean = lambda xs: sum(xs) / len(xs)


def fmt(v, places=2):
    t = rnd(v, places)
    return t[1:] if t.startswith("-") and float(t) == 0 else t


def reg(key, value, src, places=2):
    F.new(key, value, fmt(value, places), f"{SRCN}:{src}")
    return value


def regi(key, value, src):
    F.new(key, value, f"{value:,}", f"{SRCN}:{src}")
    return value


def regm(prefix, mat, src, sites=SK):
    """A site × level matrix of scores."""
    for i, s in enumerate(sites):
        for d, v in enumerate(mat[i]):
            reg(f"{prefix}.{s}.d{d}", v, f"{src}[{i}][{d}]")


def tok(key):
    return F.tok(key)


def has(key):
    return key in F.out


def cells(prefix, sites=SK, levels=3):
    """Twelve table cells, level by level, a dash where a value does not exist."""
    return [tok(f"{prefix}.{s}.d{d}") if has(f"{prefix}.{s}.d{d}") else "–" for d in range(levels) for s in sites]


def data_facts():
    cfg = D["runs"][RUN]["cfg"]
    for k in ("v", "m", "nc", "L", "s", "width", "seed"):
        regi(f"rhm.{k}", cfg[k], f"runs.{RUN}.cfg.{k}")
    regi("rhm.P", D["runs"][RUN]["P"], f"runs.{RUN}.P: training inputs of the network analysed through training")
    regi("rhm.P0", D["runs"][RUN]["P0"], f"runs.{RUN}.P0 = n_c m^L")
    reg("rhm.ratio", D["runs"][RUN]["P"] / D["runs"][RUN]["P0"], "P / P0 of that network", 0)
    reg("rhm.chance", 1 - 1 / cfg["nc"], "1 − 1/n_c, test error of a constant guess", 3)
    regi("probe.n", E["n"], "end.n: probe inputs")
    for d, g in enumerate(E["ngroups"]):
        regi(f"probe.g.d{d}", g, f"end.ngroups[{d}]: planted groups at depth {d}")
        regi(f"probe.size.d{d}", E["n"] // g, f"end.n / end.ngroups[{d}]: probe inputs per planted group")
        regi(f"probe.b.d{d}", g // (E["ngroups"][d - 1] if d else 1), f"end.ngroups[{d}] / end.ngroups[{d - 1}]: children per parent" if d else "end.ngroups[0]: classes")
    regi("probe.intrain", E["probe_in_train"], "end.probe_in_train: probe inputs that are also training inputs")
    reg("probe.ties", E["base"]["ties15"][0], "end.base.ties15[0]: fraction of inputs with a tie at the 15th neighbour, input layer", 2)
    regi("end.step", LAST, "end.step: last training step")
    # networks: test error at the end of training
    for name, r in D["runs"].items():
        c = r["curve"][-1]
        tag = f"L{r['cfg']['L']}.P{r['P']}"
        reg(f"net.{tag}.err", c["test_err"], f"runs.{name}.curve[-1].test_err")
        reg(f"net.{tag}.trainerr", c["train_err"], f"runs.{name}.curve[-1].train_err")
        regi(f"net.{tag}.step", c["step"], f"runs.{name}.curve[-1].step")
        regi(f"net.{tag}.P", r["P"], f"runs.{name}.P")
        reg(f"net.{tag}.ratio", r["P"] / r["P0"], f"runs.{name}.P / P0", 3)
    # the network at the end: invariance 1 − S per site and exchanged depth
    for i, s in enumerate(["in"] + SK):
        for d in range(3):
            reg(f"end.inv.{s}.d{d}", 1 - CURVE[LAST]["sens"][i][d], f"runs.{RUN}.curve[-1].sens[{i}][{d}], as 1 − S")
    b = E["base"]
    regm("end.act", b["act"], "end.base.act (k-means on activations, k = planted number of groups)", ["in"] + SK)
    regm("end.actk32", b["act_k"]["k32"], "end.base.act_k.k32 (k-means on activations, k = 32)", ["in"] + SK)
    regm("cka.act", b["cka_act"], "end.base.cka_act (linear CKA, activations × planted indicators)", ["in"] + SK)
    regm("cka.actres", b["cka_act_res"], "end.base.cka_act_res (parent means removed)", ["in"] + SK)
    # SLaTE settings at the end of training, headline readout
    for key, (tag, _) in SETS.items():
        s = E["slate"][tag]
        idx = s["site_index"]
        sites = [(["in"] + SK)[i] for i in idx]
        p = s["pairs"][HEAD]
        regm(f"set.{key}", p["child"], f"end.slate.{tag}.pairs.{HEAD}.child", sites)
        for i, st in enumerate(sites):
            regi(f"set.{key}.ncl.{st}", p["ncl"][i], f"end.slate.{tag}.pairs.{HEAD}.ncl[{i}]: clusters realised at this site")
        for i, v in enumerate(p["churn"]):
            reg(f"set.{key}.churn.{sites[i]}", v, f"end.slate.{tag}.pairs.{HEAD}.churn[{i}]: fraction of inputs whose cluster differs from the next site")
        if s["tstar"] == s["tstar"]:
            reg(f"set.{key}.tstar", s["tstar"], f"end.slate.{tag}.tstar", 2)
        reg(f"set.{key}.t", s["t"], f"end.slate.{tag}.t", 2)
    dm = E["slate"][MAIN]
    for d in range(3):
        reg(f"end.slm.d{d}", mean([F.v(f"set.def.{s}.d{d}") for s in SK]), f"end.slate.{MAIN}.pairs.{HEAD}.child[:][{d}], mean over the four sites")
    regm("end.slice", dm["slice"]["K24"], f"end.slate.{MAIN}.slice.K24 (k-means on one site's coordinates, k = planted)")
    regm("end.own", dm["own"]["K24"], f"end.slate.{MAIN}.own.K24 (k-means on the site's own 24 walk modes, k = planted)")
    regm("end.s0", dm["pairs"]["K24_s0_k32"]["child"], f"end.slate.{MAIN}.pairs.K24_s0_k32.child (heat s = 0)")
    for K in KS:
        for k in KGRID:
            ch = dm["pairs"][f"K{K}_k{k}"]["child"]
            for d in range(3):
                reg(f"kk.K{K}.k{k}.d{d}", mean([ch[i][d] for i in range(4)]), f"end.slate.{MAIN}.pairs.K{K}_k{k}.child[:][{d}], mean over the four sites")
    regm("kk.K64.k128", dm["pairs"]["K64_k128"]["child"], f"end.slate.{MAIN}.pairs.K64_k128.child")
    regm("kk.K192.k128", dm["pairs"]["K192_k128"]["child"], f"end.slate.{MAIN}.pairs.K192_k128.child")
    best = max(KGRID, key=lambda k: F.v(f"kk.K24.k{k}.d0"))
    regi("kk.K24.d0.argk", best, f"k with the highest class score at K = 24 (end.slate.{MAIN}.pairs)")
    regm("cka.sl24", dm["cka"]["K24"], f"end.slate.{MAIN}.cka.K24 (linear CKA, one site's 24 coordinates × planted indicators)")
    regm("cka.sl24res", dm["cka_res"]["K24"], f"end.slate.{MAIN}.cka_res.K24 (parent means removed)")
    regm("cka.sl192", dm["cka"]["K192"], f"end.slate.{MAIN}.cka.K192")
    for d in (1, 2):
        reg(f"cka.ceil.d{d}", math.sqrt(24 / (E["ngroups"][d] - 1)), f"sqrt(K / (G − 1)), K = 24, G = end.ngroups[{d}]: largest linear CKA of 24 coordinates with G balanced groups")
    # through training
    for i, st in enumerate(TM["steps"]):
        c = CURVE[st]
        reg(f"t.{st}.err", c["test_err"], f"runs.{RUN}.curve[step {st}].test_err")
        for d in range(3):
            reg(f"t.{st}.sl.d{d}", mean([TM["slate"][i][j][d] for j in range(4)]), f"time.slate[{i}][:][{d}], step {st}, mean over the four sites")
        for d, j in ((0, 3), (1, 2), (2, 1)):
            reg(f"t.{st}.act.d{d}", TM["act"][i][j][d], f"time.act[{i}][{j}][{d}], step {st}, {SN[SK[j]]}")
            reg(f"t.{st}.inv.d{d}", 1 - c["sens"][j + 1][d], f"runs.{RUN}.curve[step {st}].sens[{j + 1}][{d}], as 1 − S, {SN[SK[j]]}")
    hi = [s for s in TM["steps"] if F.v(f"t.{s}.err") > .8]
    lo = [s for s in TM["steps"] if F.v(f"t.{s}.err") < .1]
    regi("fall.start", max(hi), "last saved step with test error above 0.8")
    regi("fall.end", min(lo), "first saved step with test error below 0.1")
    pk = max(TM["steps"], key=lambda s: F.v(f"t.{s}.sl.d2"))
    regi("peak.d2.step", pk, "step with the highest depth-2 score of the default clusters (time.slate, mean over sites)")
    # untrained network, other probe sets, undertrained networks
    regm("start.sl", D["start"]["slate"][MAIN]["pairs"][HEAD]["child"], f"start.slate.{MAIN}.pairs.{HEAD}.child")
    regm("start.act", D["start"]["base"]["act"], "start.base.act", ["in"] + SK)
    for key, (p, _) in PROBES.items():
        for st, part in D["probes"][p].items():
            w = "end" if int(st) == LAST else "start"
            sl = part["slate"][MAIN]
            regm(f"probe.{key}.{w}.sl", sl["pairs"][HEAD]["child"], f"probes.{p}.{st}.slate.{MAIN}.pairs.{HEAD}.child")
            regm(f"probe.{key}.{w}.act", part["base"]["act"], f"probes.{p}.{st}.base.act", ["in"] + SK)
            if w == "end":
                for d, g in enumerate(part["ngroups"]):
                    regi(f"probe.{key}.g.d{d}", g, f"probes.{p}.{st}.ngroups[{d}]")
                bad = sorted(t for t, s in part["slate"].items() if "error" in s)
                regi(f"probe.{key}.failed", len(bad), f"probes.{p}.{st}.slate: settings that returned an error ({', '.join(bad) or 'none'})")
    for name, r in FINALS.items():
        part = D["finals"][name]
        regm(f"fin.P{r['P']}.sl", part["slate"][MAIN]["pairs"][HEAD]["child"], f"finals.{name}.slate.{MAIN}.pairs.{HEAD}.child")
        regm(f"fin.P{r['P']}.act", part["base"]["act"], f"finals.{name}.base.act", ["in"] + SK)
    # claims made in headings and verdicts, checked against the data
    amax = lambda p, d, sites: max(sites, key=lambda s: F.v(f"{p}.{s}.d{d}"))
    assert [amax("end.act", d, SK) for d in range(3)] == ["lg", "l3", "l2"]
    assert [amax("cka.act", d, ["in"] + SK) for d in range(3)] == ["lg", "l3", "l2"]
    rng = lambda p, d: max(F.v(f"{p}.{s}.d{d}") for s in SK[1:]) - min(F.v(f"{p}.{s}.d{d}") for s in SK[1:])
    reg("cka.sl24.spread", max(rng("cka.sl24", d) for d in range(3)), f"end.slate.{MAIN}.cka.K24: largest range over layer 2, layer 3 and logits, over the three levels")
    reg("cka.act.spread", min(rng("cka.act", d) for d in range(3)), "end.base.cka_act: smallest range over layer 2, layer 3 and logits, over the three levels")
    assert F.v("cka.sl24.spread") < .05 < F.v("cka.act.spread")
    assert all(F.t(f"set.c10.{s}.d{d}") == F.t(f"set.c100.{s}.d{d}") for s in SK for d in range(3))
    assert F.v("kk.K24.d0.argk") != E["ngroups"][0]


# ---------------------------------------------------------------- small drawing helpers
def box(x, y, w, h, colour="var(--line)", fill="var(--surface)", sw=1.2, rx=6):
    return f'<rect x="{f1(x)}" y="{f1(y)}" width="{f1(w)}" height="{f1(h)}" rx="{rx}" style="fill:{fill};stroke:{colour};stroke-width:{sw}"/>'


def chip(colour, text):
    return f'<span style="color:{colour};font-weight:650">● {text}</span>'


def ax_step(last, first=16, ticks=(16, 64, 256, 1024)):
    """Training step: a detached slot for the untrained network (step 0), then a log axis from `first`."""
    a, b, l = math.log(first), math.log(last), .12
    pos = lambda v: .03 if v == 0 else l + (1 - l) * (math.log(v) - a) / (b - a)
    return {"pos": pos, "ticks": [(0, "0", False)] + [(t, f"{t:,}", False) for t in ticks] + [(last, f"{last:,}", True)],
            "label": "training step (log scale; 0 = untrained)", "breaks": [.075]}


def ax_sites(keys, label="layer ℓ"):
    n = len(keys)
    return {"pos": lambda i: i / (n - 1), "ticks": [(i, SN[k], False) for i, k in enumerate(keys)], "label": label}


STEPS16 = [s for s in TM["steps"] if s >= 16]


def band(X, Y, top=1.0):
    a, b = F.v("fall.start"), F.v("fall.end")
    return [f'<rect x="{f1(X(a))}" y="{f1(Y(top))}" width="{f1(X(b) - X(a))}" height="{f1(Y(0) - Y(top))}" style="fill:var(--fg);opacity:.08"/>',
            T((X(a) + X(b)) / 2, Y(top) - 4, f"test error {F.t(f't.{a}.err')} → {F.t(f't.{b}.err')}", "xch-end", "middle", INK)]


def grid(x, y, title, subt, prefix, colour, cw=44, ch=27, rowlab=True, collab=True):
    """A layer × planted-level grid of one statistic; the value is printed in every cell."""
    b = [T(x, y, title, "xch-label"), T(x, y + 14, subt, "xch-end")]
    gy = y + 22
    for d in range(3):
        if rowlab:
            b.append(T(x - 7, gy + d * ch + ch / 2 + 3, LN[d], "xch-end", "end", FG + ";font-weight:650"))
        for i, s in enumerate(SK):
            key = f"{prefix}.{s}.d{d}"
            op = .05 + .62 * min(max(F.v(key), 0), 1)
            b.append(f'<rect x="{f1(x + i * cw)}" y="{f1(gy + d * ch)}" width="{cw - 2}" height="{ch - 2}" rx="3" style="fill:{colour};fill-opacity:{op:.2f}">'
                     f"<title>{LN[d]}, {SN[s]}: {F.t(key)}</title></rect>")
            b.append(T(x + i * cw + (cw - 2) / 2, gy + d * ch + ch / 2 + 3, F.t(key), "xch-end", "middle", FG + ";font-weight:600"))
    if collab:
        for i, s in enumerate(SK):
            b.append(T(x + i * cw + (cw - 2) / 2, gy + 3 * ch + 11, ["1", "2", "3", "logits"][i], "xch-tick", "middle"))
    return b


GRIDS = [("network: invariance 1 − S", "to synonyms inside the group", "end.inv", "var(--fg)"),
         ("k-means on activations", "within-parent AMI · k = planted", "end.act", "var(--accent)"),
         ("SLaTE clusters, default", "within-parent AMI · t = t*", "set.def", "var(--accent)"),
         ("SLaTE, weaker coupling", "within-parent AMI · t = 0.1 t*", "set.c01", "var(--accent)")]


# ---------------------------------------------------------------- summary
def fig_tree():
    W, b = 400, []
    ys = [34, 88, 142, 196]
    xs = [[24 + i * 30 for i in range(8)]]
    for _ in range(3):
        xs.append([(xs[-1][2 * i] + xs[-1][2 * i + 1]) / 2 for i in range(len(xs[-1]) // 2)])
    xs = xs[::-1]                                              # class, depth 1, depth 2, input
    cols = LEVC + ["var(--mute)"]
    for lv in range(3):
        for i, x in enumerate(xs[lv]):
            for j in (0, 1):
                b.append(L(x, ys[lv] + 9, xs[lv + 1][2 * i + j], ys[lv + 1] - 9, "stroke:var(--mute);stroke-width:1.2"))
    for lv in range(4):
        for x in xs[lv]:
            r = 9 if lv < 3 else 7
            b.append(f'<rect x="{f1(x - r)}" y="{f1(ys[lv] - r)}" width="{2 * r}" height="{2 * r}" rx="3" style="fill:var(--surface);stroke:{cols[lv]};stroke-width:{2 if lv < 3 else 1.4}"/>')
    lab = [("class", f"{F.t('probe.g.d0')} planted groups of {F.t('probe.size.d0')}"),
           ("depth 1 · 2 symbols", f"{F.t('probe.g.d1')} planted groups of {F.t('probe.size.d1')}"),
           ("depth 2 · 4 symbols", f"{F.t('probe.g.d2')} planted groups of {F.t('probe.size.d2')}"),
           ("input · 8 symbols", f"{F.t('probe.n')} probe inputs")]
    for lv, (a, c) in enumerate(lab):
        b.append(T(256, ys[lv] - 2, a, "xch-label", "start", f"fill:{cols[lv] if lv < 3 else 'var(--fg)'}"))
        b.append(T(256, ys[lv] + 13, c, "xch-end", "start", INK))
    b.append(T(W / 2, 232, f"every symbol expands into one of m = {F.t('rhm.m')} synonymous pairs", "xch-end", "middle", FG + ";font-weight:650"))
    s = rep.svg(W, 240, f"Schematic of the grammar tree: a class expands into 2 depth-1 symbols, those into 4 depth-2 symbols, those into 8 input "
                f"symbols; every symbol has {F.t('rhm.m')} synonymous expansions. The probe set has {F.t('probe.g.d0')} class groups, "
                f"{F.t('probe.g.d1')} depth-1 groups and {F.t('probe.g.d2')} depth-2 groups.", 520, b)
    return s + rep.note("planted group at depth d = the probe inputs that share their depth-d string",
                        f"probe set: {F.t('probe.b.d0')} classes × {F.t('probe.b.d1')} depth-1 strings × {F.t('probe.b.d2')} depth-2 strings × "
                        f"{F.t('probe.size.d2')} inputs; the CNN has one layer per level of the tree")


def fig_grids():
    W, b = 452, []
    x = [60, 270]
    for g, (title, subt, prefix, colour) in enumerate(GRIDS):
        b += grid(x[g % 2], 12 + (g // 2) * 142, title, subt, prefix, colour, rowlab=g % 2 == 0)
    b.append(T(W / 2 + 26, 300, "layer ℓ: hidden layers 1–3, then the logits", "xch-axis", "middle"))
    label = ("Four grids of layer by planted level at the end of training. "
             + " ".join(f"{title}: " + "; ".join(f"{LN[d]} " + ", ".join(F.t(f"{prefix}.{s}.d{d}") for s in SK) for d in range(3)) + "."
                        for title, _, prefix, _ in GRIDS) + " Values are for layers 1, 2, 3 and the logits.")
    return rep.svg(W, 306, label, 620, b)


def fig_card():
    b = grid(52, 12, "k-means on activations", "layer × planted level", "end.act", "var(--accent)", cw=32, ch=24)
    b += grid(196, 12, "SLaTE clusters", "default settings", "set.def", "var(--accent)", cw=32, ch=24, rowlab=False)
    label = ("Within-parent AMI at the end of training, layers 1, 2, 3 and logits. "
             + " ".join(f"{n}: " + "; ".join(f"{LN[d]} " + ", ".join(F.t(f"{p}.{s}.d{d}") for s in SK) for d in range(3)) + "."
                        for n, p in (("k-means on activations", "end.act"), ("SLaTE default clusters", "set.def"))))
    return rep.svg(326, 124, label, 420, b)


# ---------------------------------------------------------------- read first: the two quantities
def fig_exchange():
    W, b = 400, []
    b.append(box(120, 8, 160, 34, LEVC[1], sw=1.8))
    b.append(T(200, 30, "depth-d string (kept)", "xch-label", "middle"))
    b.append(arrow(160, 44, 100, 74))
    b.append(arrow(240, 44, 300, 74))
    b.append(box(20, 76, 160, 40))
    b.append(T(100, 93, "input x", "xch-label", "middle"))
    b.append(T(100, 108, "its own expansions", "xch-end", "middle", INK))
    b.append(box(220, 76, 160, 40))
    b.append(T(300, 93, "input x′", "xch-label", "middle"))
    b.append(T(300, 108, "every symbol: a synonym", "xch-end", "middle", INK))
    b.append(rep.formula(W / 2, 148, f"S{sub('ℓ,d')} = ⟨‖f{sub('ℓ')}(x) − f{sub('ℓ')}(x′)‖²⟩ / ⟨‖f{sub('ℓ')}(x) − f{sub('ℓ')}(y)‖²⟩", "middle", 13))
    s = rep.svg(W, 166, "Schematic: two inputs x and x prime share their depth-d string; in x prime every depth-d symbol is expanded with a "
                "different synonymous production. The sensitivity S at layer l and depth d is the mean squared distance between their "
                "activations divided by the mean squared distance between the activations of two unrelated inputs.", 520, b)
    return s + rep.note("f_ℓ: activations at layer ℓ · y: any other input (mean over all pairs)",
                        "1 − S = 1: layer ℓ does not distinguish the inputs of a depth-d group; 1 − S = 0: it separates them like unrelated inputs")


def fig_score():
    W, b = 400, []
    x0, dx = 34, 21
    clu = [0, 0, 0, 0, 1, 1, 1, 0, 2, 2, 2, 2, 3, 3, 1, 3]
    b.append(T(W / 2, 14, "one parent: a planted group at depth d − 1", "xch-label", "middle"))
    b.append(box(x0 - 14, 22, 16 * dx + 16, 44, "var(--fg)", sw=1.6))
    for i, c in enumerate(clu):
        b.append(f'<circle cx="{x0 + i * dx}" cy="44" r="7" style="fill:var(--c-class-{[1, 3, 6, 8][c]})"/>')
    for g in range(4):
        xa, xb = x0 + g * 4 * dx - 8, x0 + (g * 4 + 3) * dx + 8
        b.append(L(xa, 78, xb, 78, f"stroke:{LEVC[1]};stroke-width:2.4;stroke-linecap:round"))
    b.append(T(W / 2, 96, "its children: the planted groups at depth d", "xch-end", "middle", f"fill:{LEVC[1]};font-weight:650"))
    b.append(rep.formula(W / 2, 128, f"score{sub('d')} = mean over parents of AMI( clusters , children )", "middle", 15))
    s = rep.svg(W, 140, "Schematic: the sixteen probe inputs of one parent group, coloured by the cluster a method gave them, above brackets "
                "marking the parent's four child groups. The score at depth d is the adjusted mutual information between clusters and "
                "children inside one parent, averaged over parents.", 520, b)
    return s + rep.note("dot = one probe input · colour = its cluster · bracket = one child group",
                        "AMI: adjusted mutual information; 1 = clusters equal the children, 0 = as expected by chance",
                        "depth 0 (class) has no parent: ordinary AMI over all probe inputs")


# ---------------------------------------------------------------- 1 · the network
def fig_P():
    nets = sorted(D["runs"].values(), key=lambda r: (r["cfg"]["L"], r["P"]))
    a, b_ = math.log2(1 / 8), math.log2(4)
    xax = {"pos": lambda v: (math.log2(v) - a) / (b_ - a), "ticks": [(1 / 8, "1/8", False), (1 / 4, "1/4", False), (1 / 2, "1/2", False), (1, "1", False), (2, "2", False), (4, "4", False)],
           "label": f"training-set size P / P₀, with P₀ = n{sub('c')} m{sup('L')} (log scale)"}
    pts = []
    for r in nets:
        tag = f"L{r['cfg']['L']}.P{r['P']}"
        l4 = r["cfg"]["L"] == 4
        pts.append({"x": r["P"] / r["P0"], "y": F.v(f"net.{tag}.err"), "colour": COL["null"] if l4 else COL["default"], "hollow": l4, "r": 4.6,
                    "label": [F.t(f"net.{tag}.err")] + (["L = 4"] if l4 else []), "dy": -9 if not l4 else -22, "dx": 0, "anchor": "middle", "ink": "var(--fg)", "bold": True,
                    "title": f"L = {r['cfg']['L']}, P = {r['P']:,}"})
    yax = {"lo": 0, "hi": 1, "ticks": [0, .25, .5, .75, 1], "label": "test error at the end of training", "sub": "one network per point · one seed"}
    label = ("Scatter: test error at the end of training against training-set size divided by P zero. "
             + "; ".join(f"L = {r['cfg']['L']}, P over P zero {r['P'] / r['P0']:g}: {F.t('net.L%d.P%d.err' % (r['cfg']['L'], r['P']))}" for r in nets)
             + f". Chance {F.t('rhm.chance')}.")
    return rep.scatter(pts, xax, yax, label=label, W=400, Ht=290, right=22,
                       hrefs=[(F.v("rhm.chance"), f"chance {F.t('rhm.chance')}", {"side": "right", "dy": -5})],
                       notes=[(1 / 8, .12, "the paper’s P* needs a grid of P", "start"), (1 / 8, .05, "and several seeds: not run", "start")])


def fig_train():
    ser = [{"pts": [(s, c["test_err"]) for s, c in sorted(CURVE.items()) if s >= 16], "colour": "var(--mute)", "dash": "5 3", "width": 2,
            "label": f"test error {F.t(f't.{LAST}.err')}"}]
    marks = [{"x": 0, "y": CURVE[0]["test_err"], "colour": "var(--mute)", "r": 2.6}]
    for d, s in ((2, "l2"), (1, "l3"), (0, "lg")):
        ser.append({"pts": [(st, F.v(f"t.{st}.inv.d{d}")) for st in STEPS16], "colour": LEVC[d], "width": 2.4,
                    "label": f"{LN[d]}, {SN[s]} {F.t(f't.{LAST}.inv.d{d}')}"})
        marks.append({"x": 0, "y": F.v(f"t.0.inv.d{d}"), "colour": LEVC[d], "r": 2.6})
    yax = {"lo": -.05, "hi": 1, "ticks": [0, .25, .5, .75, 1], "label": "invariance 1 − S (solid) and test error (dashed)",
           "sub": f"P = {F.t('rhm.ratio')} P₀ = {F.t('rhm.P')} training inputs"}
    label = (f"Line chart against training step, network trained on {F.t('rhm.P')} inputs: test error falls from {F.t('t.0.err')} to "
             f"{F.t(f't.{LAST}.err')}; invariance 1 minus S ends at " + "; ".join(f"{F.t(f't.{LAST}.inv.d{d}')} for {LN[d]} synonyms at {SN[s]}" for d, s in ((2, "l2"), (1, "l3"), (0, "lg"))) + ".")
    return rep.lineplot(ser, ax_step(LAST), yax, label=label, W=500, Ht=290, right=150, marks=marks,
                        hrefs=[(F.v("rhm.chance"), f"chance {F.t('rhm.chance')}", {"dy": -5})])


# ---------------------------------------------------------------- 2 · through training
def fig_time(kind):
    best = {0: "lg", 1: "l3", 2: "l2"}
    ser, marks = [], []
    for d in range(3):
        lab = LN[d] if kind == "sl" else f"{LN[d]}, {SN[best[d]]}"
        ser.append({"pts": [(st, F.v(f"t.{st}.{kind}.d{d}")) for st in STEPS16], "colour": LEVC[d], "width": 2.4,
                    "label": f"{lab} {F.t(f't.{LAST}.{kind}.d{d}')}"})
        marks.append({"x": 0, "y": F.v(f"t.0.{kind}.d{d}"), "colour": LEVC[d], "r": 2.6})
    name = "SLaTE clusters, default settings" if kind == "sl" else "k-means on activations, k = planted"
    yax = {"lo": 0, "hi": 1.06, "ticks": [0, .25, .5, .75, 1], "label": "within-parent AMI with each planted level",
           "sub": name + (" · mean over the four layers" if kind == "sl" else " · the layer where it ends highest")}
    label = (f"Line chart against training step: within-parent AMI of {name} with the three planted levels. "
             + "; ".join(f"{LN[d]}: {F.t(f't.0.{kind}.d{d}')} untrained, {F.t(f't.{LAST}.{kind}.d{d}')} at the end" for d in range(3)) + ".")
    return rep.lineplot(ser, ax_step(LAST), yax, label=label, W=440, Ht=290, right=92 if kind == "sl" else 152, marks=marks, under=band)


# ---------------------------------------------------------------- 3 · coupling
def fig_couple(d):
    spec = [("c001", "t = 0.01 t*", "var(--x-set-anim)", None, 2), ("c01", "t = 0.1 t*", "var(--x-set-c100)", None, 2.2),
            ("c10", "t = 10, 100 t*", "var(--fg)", "2 3", 2), ("def", "t = t*", COL["default"], None, 3)]
    ser = [{"pts": [(i, F.v(f"end.actk32.{s}.d{d}")) for i, s in enumerate(SK)], "colour": COL["null"], "dash": "5 3", "width": 2,
            "label": f"activations {F.t(f'end.actk32.lg.d{d}')}"}]
    for key, lab, colr, dash, w in spec:
        ser.append({"pts": [(i, F.v(f"set.{key}.{s}.d{d}")) for i, s in enumerate(SK)], "colour": colr, "dash": dash, "width": w, "dots": key != "c10",
                    "label": f"{lab} {F.t(f'set.{key}.lg.d{d}')}"})
    yax = {"lo": 0, "hi": 1, "ticks": [0, .25, .5, .75, 1], "label": f"within-parent AMI with {LN[d]}", "sub": "K = 24 eigenvectors · k = 32 clusters"}
    label = (f"Line chart: within-parent AMI with the planted {LN[d]} level at layers 1, 2, 3 and the logits, one line per coupling strength. "
             + "; ".join(f"{lab}: " + ", ".join(F.t(f"set.{key}.{s}.d{d}") for s in SK) for key, lab, *_ in spec)
             + "; k-means on activations with 32 clusters: " + ", ".join(F.t(f"end.actk32.{s}.d{d}") for s in SK) + ".")
    return rep.lineplot(ser, ax_sites(SK), yax, label=label, W=440, Ht=290, right=136, leaders=True)


# ---------------------------------------------------------------- 4 · number of clusters
def fig_k(K):
    ser = [{"pts": [(k, F.v(f"kk.K{K}.k{k}.d{d}")) for k in KGRID], "colour": LEVC[d], "width": 2.4, "dots": True,
            "label": f"{LN[d]} {F.t(f'kk.K{K}.k256.d{d}')}"} for d in range(3)]

    def refs(X, Y):
        out = []
        for d, g in enumerate(E["ngroups"]):
            out.append(L(X(g), Y(0), X(g), Y(1.02), f"stroke:{LEVC[d]};stroke-width:1.3;stroke-dasharray:4 3"))
            out.append(T(X(g) + 4, Y(1.02) + 9, f"{F.t(f'probe.g.d{d}')} {['classes', 'depth-1 groups', 'depth-2 groups'][d]}", "xch-end", "start", f"fill:{LEVC[d]}"))
        return out
    yax = {"lo": 0, "hi": 1.06, "ticks": [0, .25, .5, .75, 1], "label": "within-parent AMI with each planted level",
           "sub": f"K = {K} eigenvectors{' (default)' if K == 24 else ''} · mean over the four layers"}
    label = (f"Line chart: within-parent AMI against the number of clusters k, with K = {K} eigenvectors. "
             + "; ".join(f"{LN[d]}: " + ", ".join(f"{F.t(f'kk.K{K}.k{k}.d{d}')} at k = {k}" for k in KGRID) for d in range(3))
             + f". Planted group counts: {', '.join(str(g) for g in E['ngroups'])}.")
    return rep.lineplot(ser, rep.ax_K(ks=KGRID, default=32, label="k, number of clusters asked for (log scale)"), yax, label=label,
                        W=440, Ht=290, right=92, under=refs)


# ---------------------------------------------------------------- 5 · graph, sites, probe set
ROWS5 = ([("set.def", SETS["def"][1])] + [(f"set.{k}", SETS[k][1]) for k in ("knn5", "knn30", "knn60", "ea15", "ea50", "noscale", "nologits", "withinput")]
         + [(f"probe.{k}.end.sl", PROBES[k][1]) for k in PROBES] + [("set.permt", SETS["permt"][1])])


def fig_choices():
    get = lambda s, d: (lambda key: F.v(f"{key}.{s}.d{d}") if has(f"{key}.{s}.d{d}") else None)
    cols = [{"title": LN[d], "lo": -.04, "hi": 1.04, "ticks": [0, .5, 1], "values": False,
             "series": [{"colour": LAYC[s], "get": get(s, d)} for s in SK]} for d in range(3)]
    subs = {"probe.resh.end.sl": "default settings", "probe.n2264.end.sl": "default settings", "probe.n8804.end.sl": "default settings",
            "probe.iid.end.sl": "depth 2 not defined", "set.permt": "same t as the default"}
    label = ("Dot plot: within-parent AMI of SLaTE clusters with class, depth 1 and depth 2, four dots per row for layers 1, 2, 3 and the logits. "
             + "; ".join(f"{lab}: " + " / ".join(", ".join(F.t(f"{key}.{s}.d{d}") for s in SK if has(f"{key}.{s}.d{d}")) or "none" for d in range(3))
                         for key, lab in ROWS5) + ".")
    return rep.rowplot(ROWS5, cols, label=label, W=570, lw=186, rh=30, row_sub=subs, default="set.def", breaks=(1, 9, 13), gapx=22)


def fig_choices_sch():
    W, b = 400, []
    rows = [("Graph", "k nearest neighbours: 5, 15, 30, 60", "or Gaussian weights, perplexity 15, 50"),
            ("Scale", "each layer’s graph rescaled to a common", "spectral scale (default), or not"),
            ("Sites", "layers 1–3 and logits (default);", "without the logits; with the input layer"),
            ("Probe", "8 × 4 × 4 × 16 nested (default);", "2 × 2 × 64, 8 × 8 × 4, or random inputs"),
            ("Control", "probe inputs shuffled independently", "at every layer: no layer-to-layer match")]
    for i, (a, l1, l2) in enumerate(rows):
        y = 8 + i * 46
        b.append(box(4, y, W - 8, 38, "var(--mute)" if a == "Control" else "var(--line)"))
        b.append(T(14, y + 23, a, "xch-label"))
        b.append(T(86, y + 16, l1, "xch-end", "start", INK))
        b.append(T(86, y + 30, l2, "xch-end", "start", INK))
    s = rep.svg(W, 8 + 5 * 46, "Schematic: what is varied, one at a time around the default. The neighbour graph (5, 15, 30 or 60 nearest "
                "neighbours, or Gaussian weights at perplexity 15 or 50); the per-layer scale; the set of sites; the probe set; and a control "
                "in which the probe inputs are shuffled independently at every layer.", 520, b)
    return s + rep.note("one change at a time; everything else at the default (15-NN, t = t*, K = 24, k = 32)")


# ---------------------------------------------------------------- 6 · CKA
def fig_cka(kind):
    if kind == "act":
        keys = ["in"] + SK
        ser = [{"pts": [(i, F.v(f"cka.act.{s}.d{d}")) for i, s in enumerate(keys)], "colour": LEVC[d], "width": 2.4, "dots": True,
                "label": f"{LN[d]} {F.t(f'cka.act.lg.d{d}')}"} for d in range(3)]
        hrefs, notes, sub_ = [], [], "activations (centred, normalised)"
        label = ("Line chart: linear CKA of activations with the planted indicator matrices at the input, layers 1 to 3 and the logits. "
                 + "; ".join(f"{LN[d]}: " + ", ".join(F.t(f"cka.act.{s}.d{d}") for s in keys) for d in range(3)) + ".")
    else:
        keys = SK
        ser = [{"pts": [(i, F.v(f"cka.sl24.{s}.d{d}")) for i, s in enumerate(keys)], "colour": LEVC[d], "width": 2.4, "dots": True,
                "label": f"{LN[d]} {F.t(f'cka.sl24.lg.d{d}')}"} for d in range(3)]
        ser.append({"pts": [(i, F.v(f"cka.sl192.{s}.d2")) for i, s in enumerate(keys)], "colour": LEVC[2], "width": 1.6, "dash": "2 3", "dots": True,
                    "label": f"depth 2, K = 192 {F.t('cka.sl192.lg.d2')}"})
        hrefs = [(F.v(f"cka.ceil.d{d}"), "", {"colour": LEVC[d]}) for d in (1, 2)]
        notes = [(3, F.v("cka.ceil.d1") + .03, f"rank ceiling, depth 1: {F.t('cka.ceil.d1')}", "end", f"fill:{LEVC[1]}"),
                 (1.5, F.v("cka.ceil.d2") + .045, f"rank ceiling, depth 2: {F.t('cka.ceil.d2')}", "middle", f"fill:{LEVC[2]}")]
        sub_ = "SLaTE coordinates of one layer, K = 24 (default)"
        label = ("Line chart: linear CKA of one layer's 24 SLaTE coordinates with the planted indicator matrices at layers 1 to 3 and the logits. "
                 + "; ".join(f"{LN[d]}: " + ", ".join(F.t(f"cka.sl24.{s}.d{d}") for s in keys) for d in range(3))
                 + f"; depth 2 with 192 coordinates: " + ", ".join(F.t(f"cka.sl192.{s}.d2") for s in keys)
                 + f". Rank ceilings: {F.t('cka.ceil.d1')} for depth 1 and {F.t('cka.ceil.d2')} for depth 2.")
    yax = {"lo": 0, "hi": 1, "ticks": [0, .25, .5, .75, 1], "label": "linear CKA with the planted indicator matrix", "sub": sub_}
    return rep.lineplot(ser, ax_sites(keys), yax, label=label, hrefs=hrefs, notes=notes, leaders=kind != "act", W=440, Ht=290, right=92 if kind == "act" else 146)


# ---------------------------------------------------------------- page
def summary():
    legend = "one cell = one layer × one planted level, end of training · 1 − S: 1 = invariant · AMI: 1 = the planted groups exactly, 0 = chance"
    return (f'<div class="rp-row" id="{PRE}-summary">\n'
            + rep.schematic(fig_tree(), "What is planted")
            + "\n" + rep.plot(fig_grids(), legend, "What came back")
            + "\n</div>\n"
            + f'<p class="x-scope">One network, one seed, {tok("probe.n")} probe inputs. Further seeds and the P* grid: not run.</p>')


def panels():
    out = []
    pk, fa, fb = F.v("peak.d2.step"), F.v("fall.start"), F.v("fall.end")
    out.append(rep.panel(
        f"{PRE}-read", None, "Two quantities: the network’s invariance, and a clustering’s score", tag="Read first",
        figures=[rep.schematic(fig_exchange(), "Invariance 1 − S, from the paper"), rep.schematic(fig_score(), "Within-parent AMI")],
        small=True))
    out.append(rep.panel(
        f"{PRE}-network", None, f"With 4 P₀ training inputs the network learns the grammar", tag="Replication · the planted structure is learned",
        figures=[rep.plot(fig_P(), "one dot = one trained network · hollow: the L = 4 grammar", "Test error against training-set size"),
                 rep.plot(fig_train(), "solid = 1 − S for one level’s synonyms at one layer · dashed = test error", "Through training")],
        verdict_=rep.verdict("mixed", f"Test error <b>{tok('net.L3.P16384.err')}</b> at P&nbsp;=&nbsp;4&nbsp;P₀, {tok('net.L3.P4096.err')} at P₀, "
                                      f"{tok('net.L3.P512.err')} at P₀/8; chance {tok('rhm.chance')}."),
        more=f"<p>Grammar: {tok('rhm.nc')} classes, {tok('rhm.v')} symbols per level, m = {tok('rhm.m')} synonymous productions per symbol, "
             f"L = {tok('rhm.L')} levels, s = {tok('rhm.s')} symbols per production, so P₀ = n<sub>c</sub> m<sup>L</sup> = {tok('rhm.P0')}. The network is "
             f"the authors’ CNN at width {tok('rhm.width')}, one layer per level. The network analysed through training saw {tok('rhm.P')} inputs and "
             f"stopped at step {tok('end.step')} (train error {tok('net.L3.P16384.trainerr')}). The two smaller training sets fit their training "
             f"inputs (train error {tok('net.L3.P4096.trainerr')} and {tok('net.L3.P512.trainerr')}) without generalising. An L = 4 grammar at "
             f"P = {tok('net.L4.P65536.P')} ({tok('net.L4.P65536.ratio')} P₀) reaches test error {tok('net.L4.P65536.err')}; it was not analysed with "
             f"SLaTE.</p><p>Not run: the grid of training-set sizes that gives the paper’s P* (error below a tenth of chance) and its scaling with "
             f"n<sub>c</sub> m<sup>L</sup>; sensitivity against P (paper Fig. 6); two further seeds. Invariance 1 − S at the end, at every layer, "
             f"is in All numbers: synonyms at depth d stop being distinguished one layer above the layer that reads them "
             f"(depth 2: {tok('end.inv.l1.d2')} at layer 1, {tok('end.inv.l2.d2')} at layer 2).</p>"))
    out.append(rep.panel(
        f"{PRE}-time", None, "Recovery rises as test error falls; depth 2 then drops", tag="Through training · default settings",
        figures=[rep.plot(fig_time("sl"), "one line = one planted level · shaded: the steps where test error falls", "SLaTE clusters"),
                 rep.plot(fig_time("act"), "one line = one planted level, at one layer · same shading", "k-means on activations")],
        verdict_=rep.verdict("mixed", f"SLaTE at the end: class <b>{tok('end.slm.d0')}</b>, depth 1 <b>{tok('end.slm.d1')}</b>, depth 2 "
                                      f"<b>{tok('end.slm.d2')}</b> (peak {tok(f't.{pk}.sl.d2')} at step {tok('peak.d2.step')})."),
        more=f"<p>SLaTE is run at {len(TM['steps'])} saved steps with the default settings (15-NN graph, t = t*, K = 24 eigenvectors, k = 32 clusters "
             f"over all layers together); the left plot averages its score over the four layers, which agree to within "
             f"{fmt(max(max(TM['slate'][-1][j][d] for j in range(4)) - min(TM['slate'][-1][j][d] for j in range(4)) for d in range(3)), 2)} at the end. "
             f"The right plot gives k-means the planted number of groups and shows each level at the layer where it ends highest "
             f"(class at the logits, depth 1 at layer 3, depth 2 at layer 2); SLaTE is not given the planted count. Test error goes from "
             f"{tok(f't.{fa}.err')} at step {tok('fall.start')} to "
             f"{tok(f't.{fb}.err')} at step {tok('fall.end')}. "
             f"With k = 32 clusters and {tok('probe.g.d1')} depth-1 groups, the drop of the depth-2 score after step {tok('peak.d2.step')} is the "
             f"clusters moving from depth-2 groups to depth-1 groups; panel 4 varies k. Untrained network: SLaTE {tok('t.0.sl.d0')}, "
             f"{tok('t.0.sl.d1')}, {tok('t.0.sl.d2')} for the three levels.</p>"))
    out.append(rep.panel(
        f"{PRE}-coupling", rep.COUPLE, "From t* up, all layers share one clustering; below, layers differ",
        figures=[rep.plot(fig_couple(1), "one line = one coupling strength t · dashed grey = k-means on that layer’s activations, k = 32", "Depth 1, per layer"),
                 rep.plot(fig_couple(0), "same lines", "Class, per layer")],
        verdict_=rep.verdict("mixed", f"Depth 1 at t*: <b>{tok('set.def.l1.d1')}–{tok('set.def.lg.d1')}</b> at every layer. At 0.1&nbsp;t*: "
                                      f"<b>{tok('set.c01.l1.d1')}</b> at layer 1, <b>{tok('set.c01.lg.d1')}</b> at the logits."),
        more=f"<p>t* is the default coupling ({tok('set.def.tstar')} here). Fraction of probe inputs whose cluster differs between adjacent "
             f"layers (layer 1→2, 2→3, 3→logits): {tok('set.def.churn.l1')}, {tok('set.def.churn.l2')}, {tok('set.def.churn.l3')} at t*; "
             f"{tok('set.c01.churn.l1')}, {tok('set.c01.churn.l2')}, {tok('set.c01.churn.l3')} at 0.1 t*; {tok('set.c10.churn.l1')}, "
             f"{tok('set.c10.churn.l2')}, {tok('set.c10.churn.l3')} at 10 t*. At weak coupling fewer of the 32 clusters fall on each layer "
             f"({tok('set.c01.ncl.l1')}, {tok('set.c01.ncl.l2')}, {tok('set.c01.ncl.l3')}, {tok('set.c01.ncl.lg')} at 0.1 t*; "
             f"{tok('set.def.ncl.l1')} on every layer at t*), so the comparison with k-means at k = 32 is not at an equal number of clusters "
             f"per layer. Depth 2 and all couplings are in All numbers.</p>"))
    out.append(rep.panel(
        f"{PRE}-k", rep.CLUSTER, "The finest level needs more clusters and more eigenvectors",
        figures=[rep.plot(fig_k(24), "one line = one planted level · dashed verticals = the planted group counts", "K = 24 eigenvectors"),
                 rep.plot(fig_k(192), "same lines", "K = 192 eigenvectors")],
        verdict_=rep.verdict("mixed", f"Depth 2: <b>{tok('kk.K24.k32.d2')}</b> at K&nbsp;=&nbsp;24, k&nbsp;=&nbsp;32; <b>{tok('kk.K192.k128.d2')}</b> at "
                                      f"K&nbsp;=&nbsp;192, k&nbsp;=&nbsp;128. Class is highest at k&nbsp;=&nbsp;{tok('kk.K24.d0.argk')}, not {tok('probe.g.d0')}."),
        more=f"<p>k-means is run once on all (input, layer) pairs, so k clusters are shared by the four layers. Values are means over layers. "
             f"At K = 24 the layers agree; with more eigenvectors they do not: depth 2 at K = 64, k = 128 is {tok('kk.K64.k128.l1.d2')}, "
             f"{tok('kk.K64.k128.l2.d2')}, {tok('kk.K64.k128.l3.d2')}, {tok('kk.K64.k128.lg.d2')} from layer 1 to the logits, and at K = 192, "
             f"k = 128 it is {tok('kk.K192.k128.l1.d2')}, {tok('kk.K192.k128.l2.d2')}, {tok('kk.K192.k128.l3.d2')}, {tok('kk.K192.k128.lg.d2')}. "
             f"K = 8 and K = 64 are in All numbers.</p>"))
    out.append(rep.panel(
        f"{PRE}-choices", rep.GRAPH, "Neighbourhood size, the logits and the probe set change the layer pattern",
        figures=[rep.schematic(fig_choices_sch(), "What is varied"),
                 rep.plot(fig_choices(), "one dot = one layer: " + " ".join(chip(LAYC[s], SN[s]) for s in SK) + " · line = their range", "Within-parent AMI of the clusters")],
        verdict_=rep.verdict("mixed", f"Depth 2 at layer 3: default <b>{tok('set.def.l3.d2')}</b>, 30-NN <b>{tok('set.knn30.l3.d2')}</b>, without logits "
                                      f"<b>{tok('set.nologits.l3.d2')}</b>. Shuffled-layers control: {tok('set.permt.l3.d2')}."),
        more=f"<p>Wider graphs (30-NN, 60-NN, Gaussian) give different clusters at different layers at their own t*, and lose depth 2 at layer 3 and "
             f"the logits ({tok('set.knn30.l3.d2')} and {tok('set.knn30.lg.d2')} for 30-NN). Leaving out the logits raises depth 2 to "
             f"{tok('set.nologits.l1.d2')}–{tok('set.nologits.l3.d2')} and lowers class to {tok('set.nologits.l1.d0')}–{tok('set.nologits.l3.d0')}. "
             f"Reshuffling the probe inputs (ties among neighbours are broken by order; {tok('probe.ties')} of inputs have a tie at the input layer) "
             f"changes the default scores by at most a few hundredths. On the other probe sets the default clusters do differ between layers "
             f"(8 × 8 × 4: depth 2 {tok('probe.n8804.end.sl.l1.d2')}, {tok('probe.n8804.end.sl.l2.d2')}, {tok('probe.n8804.end.sl.l3.d2')}, "
             f"{tok('probe.n8804.end.sl.lg.d2')}; random probe: depth 1 {tok('probe.iid.end.sl.l1.d1')}, {tok('probe.iid.end.sl.l2.d1')}, "
             f"{tok('probe.iid.end.sl.l3.d1')}, {tok('probe.iid.end.sl.lg.d1')}), so “every layer the same” is a property of the main probe set at "
             f"the default, not of the method. On the 2 × 2 × 64 probe the two Gaussian graphs failed "
             f"({tok('probe.n2264.failed')} settings: a site without a spectral scale, and a disconnected walk). The control keeps each layer’s "
             f"graph and destroys the correspondence between layers; it is solved at the default’s t. Each of these is one run.</p>"))
    out.append(rep.panel(
        f"{PRE}-cka", rep.COMPARE, "Activation CKA places each level at a layer; SLaTE coordinates mostly don’t",
        figures=[rep.plot(fig_cka("act"), "one line = one planted level", "Activations"),
                 rep.plot(fig_cka("sl"), "solid: K = 24 · dotted: depth 2 with K = 192 · dashed horizontals: the largest value 24 coordinates can reach", "SLaTE coordinates")],
        verdict_=rep.verdict("mixed", f"Depth-2 CKA peaks at layer 2 for activations ({tok('cka.act.l2.d2')}) and SLaTE at K = 192 "
                                     f"({tok('cka.sl192.l2.d2')}); K = 24 flat."),
        more=f"<p>The planted indicator matrix of a level has one column per group. Linear CKA of K coordinates with G balanced groups cannot "
             f"exceed √(K / (G − 1)): {tok('cka.ceil.d1')} for depth 1 and {tok('cka.ceil.d2')} for depth 2 at K = 24, so the depth-2 line "
             f"({tok('cka.sl24.l2.d2')}–{tok('cka.sl24.lg.d2')} from layer 2 on) is at its ceiling and cannot show a peak. With K = 192 the "
             f"depth-2 value is {tok('cka.sl192.l1.d2')}, {tok('cka.sl192.l2.d2')}, {tok('cka.sl192.l3.d2')}, {tok('cka.sl192.lg.d2')}: it peaks at "
             f"layer 2, as the activations do. k-means on activations places the levels the same way as activation CKA (summary figure). "
             f"Values with the parent’s mean removed are in All numbers.</p>"))
    return out


HEAD12 = [f"{LN[d]} · {['1', '2', '3', 'logits'][i]}" for d in range(3) for i in range(4)]


def numbers():
    t1 = rep.table(["end of training, main probe"] + HEAD12, [
        ["network: invariance 1 − S"] + cells("end.inv"),
        ["k-means on activations, k = planted"] + cells("end.act"),
        ["k-means on activations, k = 32"] + cells("end.actk32"),
        ["k-means on the layer’s own 24 walk modes, k = planted"] + cells("end.own"),
        ["k-means on the layer’s 24 SLaTE coordinates, k = planted"] + cells("end.slice"),
        ["SLaTE clusters, default (K = 24, k = 32)"] + cells("set.def"),
        ["SLaTE clusters, heat s = 0"] + cells("end.s0"),
        ["untrained network: SLaTE clusters, default"] + cells("start.sl"),
        ["untrained network: k-means on activations"] + cells("start.act")])
    t2 = rep.table(["SLaTE setting (K = 24, k = 32)"] + HEAD12, [[lab] + cells(f"set.{k}") for k, (_, lab) in SETS.items()])
    t2b = rep.table(["SLaTE setting", "t*", "clusters at layer 1", "2", "3", "logits"],
                    [[lab, tok(f"set.{k}.tstar") if has(f"set.{k}.tstar") else "–"] + [tok(f"set.{k}.ncl.{s}") if has(f"set.{k}.ncl.{s}") else "–" for s in SK]
                     for k, (_, lab) in SETS.items()])
    t3 = rep.table(["probe set, end of training"] + HEAD12,
                   [r for k, (_, lab) in PROBES.items() for r in ([f"{lab}: SLaTE default"] + cells(f"probe.{k}.end.sl"),
                                                                  [f"{lab}: k-means on activations"] + cells(f"probe.{k}.end.act"),
                                                                  [f"{lab}: SLaTE default, untrained network"] + cells(f"probe.{k}.start.sl"))])
    t4 = rep.table(["undertrained networks"] + HEAD12,
                   [r for name, rr in FINALS.items() for r in (
                       [f"P = {rr['P']:,} (test error {tok('net.L3.P%d.err' % rr['P'])}): SLaTE default"] + cells(f"fin.P{rr['P']}.sl"),
                       [f"P = {rr['P']:,}: k-means on activations"] + cells(f"fin.P{rr['P']}.act"))])
    t5 = rep.table(["eigenvectors K, level"] + [f"k = {k}" for k in KGRID],
                   [[f"K = {K}, {LN[d]}"] + [tok(f"kk.K{K}.k{k}.d{d}") for k in KGRID] for K in KS for d in range(3)])
    h15 = [f"{LN[d]} · {n}" for d in range(3) for n in ("input", "1", "2", "3", "logits")]
    t6 = rep.table(["linear CKA with planted indicators"] + h15, [
        ["activations"] + cells("cka.act", ["in"] + SK), ["activations, parent means removed"] + cells("cka.actres", ["in"] + SK),
        ["SLaTE coordinates, K = 24"] + cells("cka.sl24", ["in"] + SK), ["SLaTE coordinates, K = 24, parent means removed"] + cells("cka.sl24res", ["in"] + SK),
        ["SLaTE coordinates, K = 192"] + cells("cka.sl192", ["in"] + SK)])
    t7 = rep.table(["step", "test error", "SLaTE: class", "depth 1", "depth 2", "k-means: class, logits", "depth 1, layer 3", "depth 2, layer 2",
                    "1 − S: class, logits", "depth 1, layer 3", "depth 2, layer 2"],
                   [[f"{st:,}", tok(f"t.{st}.err")] + [tok(f"t.{st}.{k}.d{d}") for k in ("sl", "act", "inv") for d in range(3)] for st in TM["steps"]])
    return "\n".join([
        "<p>One network and one seed throughout; no value on this page has a spread over seeds. Scores are within-parent AMI unless stated. "
        "Columns: planted level · layer.</p>",
        "<h4>End of training: the network, per-layer baselines and SLaTE</h4>", t1,
        "<h4>SLaTE settings, one change at a time</h4>", t2, t2b,
        "<h4>Other probe sets (depth-2 groups do not exist for random inputs)</h4>", t3,
        f"<p>Planted group counts: 2 × 2 × 64 probe {tok('probe.n2264.g.d0')}, {tok('probe.n2264.g.d1')}, {tok('probe.n2264.g.d2')}; 8 × 8 × 4 probe "
        f"{tok('probe.n8804.g.d0')}, {tok('probe.n8804.g.d1')}, {tok('probe.n8804.g.d2')}; random probe {tok('probe.iid.g.d0')}, {tok('probe.iid.g.d1')}. "
        f"{tok('probe.intrain')} of the main probe’s {tok('probe.n')} inputs are also training inputs.</p>",
        "<h4>Networks trained on too few inputs to generalise</h4>", t4,
        "<h4>Default graph and coupling: eigenvectors K against clusters k, mean over the four layers</h4>", t5,
        "<h4>Linear CKA</h4>", t6,
        "<h4>Through training (SLaTE: mean over the four layers; k-means and 1 − S: at the layer named)</h4>", t7,
    ])


def definitions():
    return f"""<dl class="rp-dl">
<dt>Random Hierarchy Model</dt><dd>A class label expands into s = {tok('rhm.s')} symbols, each of which expands again, L = {tok('rhm.L')} times, down to $s^L$ input symbols. Every symbol has m = {tok('rhm.m')} productions chosen at random and without ambiguity; two productions of one symbol are synonyms. Here $n_c = v = m = {tok('rhm.nc')}$ and $P_0 = n_c m^L$ = {tok('rhm.P0')}. Sampler and CNN are the authors’ code.</dd>
<dt>Probe set and planted groups</dt><dd>A balanced subtree of derivations: {tok('probe.b.d0')} classes × {tok('probe.b.d1')} depth-1 strings × {tok('probe.b.d2')} depth-2 strings × {tok('probe.size.d2')} inputs = {tok('probe.n')} inputs. The planted group at depth d is the set of probe inputs that share their depth-d string ({tok('probe.g.d0')}, {tok('probe.g.d1')} and {tok('probe.g.d2')} groups).</dd>
<dt>Invariance 1 − S</dt><dd>$S_{{\\ell,d}} = \\langle \\lVert f_\\ell(x) - f_\\ell(x')\\rVert^2\\rangle \\,/\\, \\langle \\lVert f_\\ell(x) - f_\\ell(y)\\rVert^2\\rangle$ (the paper’s Eq. 8), where $x'$ is $x$ with every depth-d symbol expanded by another of its productions and $y$ ranges over all inputs. It is a property of the network and does not involve SLaTE.</dd>
<dt>Within-parent AMI</dt><dd>For a partition C of the probe inputs and depth d: $\\frac{{1}}{{|\\mathcal P|}}\\sum_{{p \\in \\mathcal P}} \\mathrm{{AMI}}(C|_p,\\, \\mathrm{{children}}(p))$, with $\\mathcal P$ the planted groups at depth d − 1 and $C|_p$ the partition restricted to the inputs of p. For d = 0 it is the ordinary AMI with the classes. Ordinary AMI at one depth credits a partition for the levels above it; this score does not.</dd>
<dt>SLaTE clusters, default</dt><dd>At each of the four sites (layers 1–3 and the logits) a union 15-NN graph on the activations, Sinkhorn-normalised; sites coupled with strength t = t* into one supra-Laplacian; K = 24 lowest non-constant eigenvectors, heat weight s = 1; k-means with k = 32 on all (input, site) pairs together. The clusters at a site are the labels of that site’s pairs. K and k were fixed before the run.</dd>
<dt>k-means on activations</dt><dd>k-means on one layer’s centred, normalised activations, with k equal to the planted number of groups of the level scored (or k = 32 where stated). It knows the planted count; the SLaTE clusters do not.</dd>
<dt>Linear CKA with planted indicators</dt><dd>$\\mathrm{{CKA}}(X, Y) = \\lVert Y^\\top X\\rVert_F^2 / (\\lVert X^\\top X\\rVert_F \\lVert Y^\\top Y\\rVert_F)$ with centred columns, X the activations (or one site’s SLaTE coordinates) and Y the one-hot matrix of a level’s groups. With K coordinates and G balanced groups it is at most $\\sqrt{{K/(G-1)}}$.</dd>
</dl>"""


def links():
    code = " · ".join(f'<a href="{GH}{p}">{p.split("/")[-1]}</a>' for p in
                      ["rhm/rhm.py", "rhm/analyse.py", "rhm/modal_rhm.py", "rhm/aggregate.py", "site/xsite/gen_rep_planted.py"])
    return (f'Specification: <a href="{GH}rhm/SPEC.md">rhm/SPEC.md</a>. Code: {code}. Paper: Cagnetta et al., '
            '<a href="https://arxiv.org/abs/2307.02129">How deep neural networks learn compositional data: the Random Hierarchy Model</a> '
            '(arXiv:2307.02129).')


def answer():
    return ("<strong>Draft, one seed: it recovers which groupings exist, once the network has learned them; at default coupling it does not "
            "say which layer forms them.</strong>")


def card():
    c = {"answer": re.sub(r"<[^>]+>", "", answer()),
         "numbers": [
             f"default SLaTE clusters at the end of training, within-parent AMI: class {tok('end.slm.d0')}, depth 1 {tok('end.slm.d1')}, depth 2 {tok('end.slm.d2')}, the same at every layer",
             f"k-means on activations: depth 2 {tok('end.act.l2.d2')} at layer 2, depth 1 {tok('end.act.l3.d1')} at layer 3, class {tok('end.act.lg.d0')} at the logits",
             f"at a tenth of the default coupling, depth 1 goes from {tok('set.c01.l1.d1')} at layer 1 to {tok('set.c01.lg.d1')} at the logits",
             f"one network, one seed; test error {tok('net.L3.P16384.err')}",
         ],
         "figure": fig_card()}
    return {"card": c, "pins": {str(SRC.relative_to(ROOT)): hashlib.sha256(SRC.read_bytes()).hexdigest()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    data_facts()
    page = rep.report(ENTRY, TITLE, answer(), [rep.GRAPH, rep.COUPLE, rep.CLUSTER, rep.COMPARE], summary(), panels(), numbers(), definitions(),
                      links(), PRE)
    cardj = json.dumps(card(), indent=1, ensure_ascii=False) + "\n"
    used = F.tokens_ok(page + cardj)
    words = rep.visible_words(page)
    for problem in rep.check_limits(page):
        print("LIMIT:", problem, file=sys.stderr)
    ok = all([rep.write_or_check(PAGE, page, a.check), rep.write_or_check(OUT_FACTS, F.dumps(), a.check),
              rep.write_or_check(OUT_CARD, cardj, a.check)])
    print(f"{len(F.out)} facts, {len(used)} used on the page; {words} visible words outside figures")
    if not ok:
        sys.exit("out of date")


if __name__ == "__main__":
    main()
