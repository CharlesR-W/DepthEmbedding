"""Report `planted`: does SLaTE recover a planted hierarchy?

The Random Hierarchy Model (Cagnetta et al., arXiv:2307.02129) generates inputs from a known tree.  A CNN is trained on it
(three seeds); SLaTE's clusters of a nested probe set are scored against the tree's groups, through training and across
SLaTE's settings, beside k-means on activations and linear CKA.  A grid of six grammars × eight training-set sizes × three
seeds replicates the paper's sample complexity.  Every number is read from `rhm/results/main_page.json`, the extract that
`rhm/aggregate.py main` writes from the Modal runs' outputs; nothing is typed here.  Means and ranges over seeds and over
layers are computed here from that extract and registered with their source.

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
SEEDS = sorted(D["end"], key=int)          # seeds of the time-axis network with an end-of-training analysis
S0 = SEEDS[0]
TM, E, ST = D["time"], D["end"], D["start"]
RUN = {s: TM[s]["run"] for s in SEEDS}
CURVE = {s: {c["step"]: c for c in D["runs"][RUN[s]]["curve"]} for s in SEEDS}
LAST = E[S0]["step"]
assert all(E[s]["step"] == LAST for s in SEEDS), "seeds end at different steps"
NG = E[S0]["ngroups"]
assert all(E[s]["ngroups"] == NG and E[s]["n"] == E[S0]["n"] for s in SEEDS)
COMMON = sorted(set.intersection(*(set(TM[s]["steps"]) for s in SEEDS)))       # analysed steps every seed has
CCOMMON = sorted(set.intersection(*(set(CURVE[s]) for s in SEEDS)))            # training-curve steps every seed has
GR, GFIT = D["grid"]["grammars"], D["grid"]["fit"]
PSEED = D.get("probe_seed", S0)

# ---------------------------------------------------------------- names, colours
SK = ["l1", "l2", "l3", "lg"]                                   # the four sites SLaTE is run on
SN = {"in": "input", "l1": "layer 1", "l2": "layer 2", "l3": "layer 3", "lg": "logits"}
LN = ["class", "depth 1", "depth 2"]                            # planted levels, depth 0, 1, 2
LAYC = {"l1": "var(--x-set-in32)", "l2": "var(--x-set-c100c)", "l3": "var(--x-set-veh)", "lg": "var(--x-set-anim)"}
LEVC = ["var(--fg)", "var(--accent)", "var(--x-set-c100)"]
INK = "fill:var(--ink-2)"
FG = "fill:var(--fg)"
GCOL = {"v8m8nc8L3": "var(--accent)", "v8m8nc8L2": "var(--fg)", "v4m4nc4L3": "var(--x-set-in32)", "v6m6nc6L3": "var(--x-set-c100)",
        "v8m4nc8L3": "var(--x-set-anim)", "v8m6nc8L3": "var(--x-set-veh)"}
GORDER = sorted(GR, key=lambda g: (GR[g]["P0"], GR[g]["L"], GR[g]["m"]))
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
FINALS = {name: r for name, r in D["runs"].items() if r["cfg"]["role"] == "final" and name in D["finals"]}
FINAL_P = sorted({r["P"] for r in FINALS.values() if r["cfg"]["L"] == 3})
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


def regs(key, vals, src, places=2, integer=False):
    """One quantity measured per seed. vals: {seed: value}; src: source with '{s}' for the seed.
    Registers key.s<seed> for each seed, and key (mean), key.lo, key.hi over the seeds given."""
    put = (lambda k, v, s: F.new(k, v, f"{round(v):,}", f"{SRCN}:{s}")) if integer else (lambda k, v, s: reg(k, v, s, places))
    for s, v in vals.items():
        put(f"{key}.s{s}", v, src.format(s=s))
    xs, who = list(vals.values()), ", ".join(vals)
    put(key, mean(xs), f"mean over seeds {who} of " + src.format(s="<seed>"))
    put(f"{key}.lo", min(xs), f"smallest over seeds {who} of " + src.format(s="<seed>"))
    put(f"{key}.hi", max(xs), f"largest over seeds {who} of " + src.format(s="<seed>"))
    return mean(xs)


def regms(prefix, mats, src, sites=SK):
    """A site × level matrix of scores per seed. mats: {seed: matrix}; src with '{s}'."""
    for i, st in enumerate(sites):
        for d in range(len(next(iter(mats.values()))[i])):
            regs(f"{prefix}.{st}.d{d}", {s: m[i][d] for s, m in mats.items()}, f"{src}[{i}][{d}]")


def tok(key):
    return F.tok(key)


def has(key):
    return key in F.out


def rng(key, bold=False):
    """'lo–hi' over seeds, as tokens; a single value when every seed prints the same."""
    if F.t(f"{key}.lo") == F.t(f"{key}.hi"):
        return f"<b>{tok(key + '.lo')}</b>" if bold else tok(key + ".lo")
    s = f"{tok(key + '.lo')}–{tok(key + '.hi')}"
    return f"<b>{s}</b>" if bold else s


def srng(key):
    """The same range as plain text, for SVG and aria labels."""
    return F.t(key + ".lo") if F.t(key + ".lo") == F.t(key + ".hi") else f"{F.t(key + '.lo')}–{F.t(key + '.hi')}"


def cells(prefix, sites=SK, levels=3, suffix=""):
    """Twelve table cells, level by level, a dash where a value does not exist."""
    return [tok(f"{prefix}.{s}.d{d}{suffix}") if has(f"{prefix}.{s}.d{d}{suffix}") else "–" for d in range(levels) for s in sites]


def ok(slate, tag):
    return tag in slate and "error" not in slate[tag]


def data_facts():
    cfg = D["runs"][RUN[S0]]["cfg"]
    for k in ("v", "m", "nc", "L", "s", "width"):
        regi(f"rhm.{k}", cfg[k], f"runs.{RUN[S0]}.cfg.{k}")
    regi("rhm.nseeds", len(SEEDS), "number of keys of end: seeds of the time-axis network analysed at the end of training")
    regi("rhm.P", D["runs"][RUN[S0]]["P"], f"runs.{RUN[S0]}.P: training inputs of the network analysed through training")
    regi("rhm.P0", D["runs"][RUN[S0]]["P0"], f"runs.{RUN[S0]}.P0 = n_c m^L")
    reg("rhm.ratio", D["runs"][RUN[S0]]["P"] / D["runs"][RUN[S0]]["P0"], "P / P0 of that network", 0)
    reg("rhm.chance", 1 - 1 / cfg["nc"], "1 − 1/n_c, test error of a constant guess", 3)
    for s in SEEDS:
        regi(f"rhm.nsteps.s{s}", len(TM[s]["steps"]), f"len(time.{s}.steps): analysed checkpoints of seed {s}")
    regi("rhm.ncommon", len(COMMON), "analysed checkpoints that every seed has")
    regi("probe.n", E[S0]["n"], f"end.{S0}.n: probe inputs")
    for d, g in enumerate(NG):
        regi(f"probe.g.d{d}", g, f"end.{S0}.ngroups[{d}]: planted groups at depth {d}")
        regi(f"probe.size.d{d}", E[S0]["n"] // g, f"end.n / end.ngroups[{d}]: probe inputs per planted group")
        regi(f"probe.b.d{d}", g // (NG[d - 1] if d else 1), f"end.ngroups[{d}] / end.ngroups[{d - 1}]: children per parent" if d else "end.ngroups[0]: classes")
    regs("probe.intrain", {s: E[s]["probe_in_train"] for s in SEEDS}, "end.{s}.probe_in_train: probe inputs that are also training inputs", integer=True)
    regs("probe.ties", {s: E[s]["base"]["ties15"][0] for s in SEEDS}, "end.{s}.base.ties15[0]: fraction of inputs with a tie at the 15th neighbour, input layer")
    regi("end.step", LAST, "end.<seed>.step: last training step, the same for every seed")
    # networks analysed (time and final roles): test error at the end of training
    nets = {}
    for name, r in D["runs"].items():
        if r["cfg"]["role"] in ("time", "final") or r["cfg"]["L"] == 4:     # the L = 4 network is a curve run outside the grid
            nets.setdefault(f"L{r['cfg']['L']}.P{r['P']}", {})[str(r["cfg"]["seed"])] = name
    for tag, by in nets.items():
        r0 = D["runs"][next(iter(by.values()))]
        regs(f"net.{tag}.err", {s: D["runs"][n]["curve"][-1]["test_err"] for s, n in by.items()}, f"runs.<run of seed {{s}}, {tag}>.curve[-1].test_err")
        regs(f"net.{tag}.trainerr", {s: D["runs"][n]["curve"][-1]["train_err"] for s, n in by.items()}, f"runs.<run of seed {{s}}, {tag}>.curve[-1].train_err")
        regs(f"net.{tag}.step", {s: D["runs"][n]["curve"][-1]["step"] for s, n in by.items()}, f"runs.<run of seed {{s}}, {tag}>.curve[-1].step", integer=True)
        regi(f"net.{tag}.P", r0["P"], f"runs.<{tag}>.P")
        regi(f"net.{tag}.n", len(by), f"number of seeds of the {tag} network")
        reg(f"net.{tag}.ratio", r0["P"] / r0["P0"], f"runs.<{tag}>.P / P0", 0 if r0["P"] % r0["P0"] == 0 else 3)
        regi(f"net.{tag}.P0", r0["P0"], f"runs.<{tag}>.P0 = n_c m^L")
        regi(f"net.{tag}.saved", len(r0["saved_steps"]), f"runs.<{tag}>.saved_steps: checkpoints saved (0: no SLaTE analysis possible)")
    # the network at the end: invariance 1 − S per site and exchanged depth
    for i, st in enumerate(["in"] + SK):
        for d in range(3):
            regs(f"end.inv.{st}.d{d}", {s: 1 - CURVE[s][LAST]["sens"][i][d] for s in SEEDS}, f"runs.<time run of seed {{s}}>.curve[-1].sens[{i}][{d}], as 1 − S")
    regms("end.act", {s: E[s]["base"]["act"] for s in SEEDS}, "end.{s}.base.act (k-means on activations, k = planted number of groups)", ["in"] + SK)
    regms("end.actk32", {s: E[s]["base"]["act_k"]["k32"] for s in SEEDS}, "end.{s}.base.act_k.k32 (k-means on activations, k = 32)", ["in"] + SK)
    regms("cka.act", {s: E[s]["base"]["cka_act"] for s in SEEDS}, "end.{s}.base.cka_act (linear CKA, activations × planted indicators)", ["in"] + SK)
    regms("cka.actres", {s: E[s]["base"]["cka_act_res"] for s in SEEDS}, "end.{s}.base.cka_act_res (parent means removed)", ["in"] + SK)
    # SLaTE settings at the end of training, headline readout
    for key, (tag, _) in SETS.items():
        have = [s for s in SEEDS if ok(E[s]["slate"], tag)]
        regi(f"set.{key}.n", len(have), f"seeds with end.<seed>.slate.{tag} solved")
        if not have:
            continue
        idx = E[have[0]]["slate"][tag]["site_index"]
        sites = [(["in"] + SK)[i] for i in idx]
        regms(f"set.{key}", {s: E[s]["slate"][tag]["pairs"][HEAD]["child"] for s in have}, f"end.{{s}}.slate.{tag}.pairs.{HEAD}.child", sites)
        for i, st in enumerate(sites):
            regs(f"set.{key}.ncl.{st}", {s: E[s]["slate"][tag]["pairs"][HEAD]["ncl"][i] for s in have},
                 f"end.{{s}}.slate.{tag}.pairs.{HEAD}.ncl[{i}]: clusters realised at this site", integer=True)
        for i in range(len(sites) - 1):
            regs(f"set.{key}.churn.{sites[i]}", {s: E[s]["slate"][tag]["pairs"][HEAD]["churn"][i] for s in have},
                 f"end.{{s}}.slate.{tag}.pairs.{HEAD}.churn[{i}]: fraction of inputs whose cluster differs from the next site")
        ts = {s: E[s]["slate"][tag]["tstar"] for s in have if E[s]["slate"][tag].get("tstar") == E[s]["slate"][tag].get("tstar") is not None}
        if ts:
            regs(f"set.{key}.tstar", ts, f"end.{{s}}.slate.{tag}.tstar")
    for d in range(3):
        regs(f"end.slm.d{d}", {s: mean([F.v(f"set.def.{st}.d{d}.s{s}") for st in SK]) for s in SEEDS},
             f"end.{{s}}.slate.{MAIN}.pairs.{HEAD}.child[:][{d}], mean over the four sites")
        regs(f"end.slspread.d{d}", {s: max(F.v(f"set.def.{st}.d{d}.s{s}") for st in SK) - min(F.v(f"set.def.{st}.d{d}.s{s}") for st in SK) for s in SEEDS},
             f"end.{{s}}.slate.{MAIN}.pairs.{HEAD}.child[:][{d}], largest minus smallest over the four sites")
    dm = {s: E[s]["slate"][MAIN] for s in SEEDS}
    regms("end.slice", {s: dm[s]["slice"]["K24"] for s in SEEDS}, f"end.{{s}}.slate.{MAIN}.slice.K24 (k-means on one site's coordinates, k = planted)")
    regms("end.own", {s: dm[s]["own"]["K24"] for s in SEEDS}, f"end.{{s}}.slate.{MAIN}.own.K24 (k-means on the site's own 24 walk modes, k = planted)")
    regms("end.s0", {s: dm[s]["pairs"]["K24_s0_k32"]["child"] for s in SEEDS}, f"end.{{s}}.slate.{MAIN}.pairs.K24_s0_k32.child (heat s = 0)")
    for K in KS:
        for k in KGRID:
            for d in range(3):
                regs(f"kk.K{K}.k{k}.d{d}", {s: mean([dm[s]["pairs"][f"K{K}_k{k}"]["child"][i][d] for i in range(4)]) for s in SEEDS},
                     f"end.{{s}}.slate.{MAIN}.pairs.K{K}_k{k}.child[:][{d}], mean over the four sites")
    for K, k in ((64, 128), (192, 128), (24, 128), (64, 64), (24, 32)):
        regms(f"kk.K{K}.k{k}", {s: dm[s]["pairs"][f"K{K}_k{k}"]["child"] for s in SEEDS}, f"end.{{s}}.slate.{MAIN}.pairs.K{K}_k{k}.child")
    for s in SEEDS:
        regi(f"kk.K24.d0.argk.s{s}", max(KGRID, key=lambda k: F.v(f"kk.K24.k{k}.d0.s{s}")), f"k with the highest class score at K = 24, seed {s}")
    regms("cka.sl24", {s: dm[s]["cka"]["K24"] for s in SEEDS}, f"end.{{s}}.slate.{MAIN}.cka.K24 (linear CKA, one site's 24 coordinates × planted indicators)")
    regms("cka.sl24res", {s: dm[s]["cka_res"]["K24"] for s in SEEDS}, f"end.{{s}}.slate.{MAIN}.cka_res.K24 (parent means removed)")
    regms("cka.sl192", {s: dm[s]["cka"]["K192"] for s in SEEDS}, f"end.{{s}}.slate.{MAIN}.cka.K192")
    for d in (1, 2):
        reg(f"cka.ceil.d{d}", math.sqrt(24 / (NG[d] - 1)), f"sqrt(K / (G − 1)), K = 24, G = end.ngroups[{d}]: largest linear CKA of 24 coordinates with G balanced groups")
    # through training: every analysed step of every seed, and the mean over seeds at the steps they share
    for s in SEEDS:
        for i, st in enumerate(TM[s]["steps"]):
            for d in range(3):
                reg(f"t.s{s}.{st}.sl.d{d}", mean([TM[s]["slate"][i][j][d] for j in range(4)]), f"time.{s}.slate[{i}][:][{d}], step {st}, mean over the four sites")
            for d, j in ((0, 3), (1, 2), (2, 1)):
                reg(f"t.s{s}.{st}.act.d{d}", TM[s]["act"][i][j][d], f"time.{s}.act[{i}][{j}][{d}], step {st}, {SN[SK[j]]}")
        for st, c in CURVE[s].items():
            reg(f"c.s{s}.{st}.err", c["test_err"], f"runs.<time run of seed {s}>.curve[step {st}].test_err")
            for d, j in ((0, 3), (1, 2), (2, 1)):
                reg(f"c.s{s}.{st}.inv.d{d}", 1 - c["sens"][j + 1][d], f"runs.<time run of seed {s}>.curve[step {st}].sens[{j + 1}][{d}], as 1 − S, {SN[SK[j]]}")
    for st in COMMON:
        for d in range(3):
            for kind in ("sl", "act"):
                regs(f"t.{st}.{kind}.d{d}", {s: F.v(f"t.s{s}.{st}.{kind}.d{d}") for s in SEEDS}, f"t.s{{s}}.{st}.{kind}.d{d} (this file)")
    for st in CCOMMON:
        regs(f"c.{st}.err", {s: F.v(f"c.s{s}.{st}.err") for s in SEEDS}, f"c.s{{s}}.{st}.err (this file)")
        for d in range(3):
            regs(f"c.{st}.inv.d{d}", {s: F.v(f"c.s{s}.{st}.inv.d{d}") for s in SEEDS}, f"c.s{{s}}.{st}.inv.d{d} (this file)")
    reg("fall.hi", .8, "test error that marks the start of the fall (a choice of this page, not a result)", 1)
    reg("fall.lo", .1, "test error that marks the end of the fall (a choice of this page, not a result)", 1)
    regs("fall.start", {s: max(st for st, c in CURVE[s].items() if c["test_err"] > F.v("fall.hi")) for s in SEEDS},
         "last recorded step of seed {s} with test error above fall.hi", integer=True)
    regs("fall.end", {s: min(st for st, c in CURVE[s].items() if c["test_err"] < F.v("fall.lo")) for s in SEEDS},
         "first recorded step of seed {s} with test error below fall.lo", integer=True)
    pk = {s: max(TM[s]["steps"], key=lambda st: F.v(f"t.s{s}.{st}.sl.d2")) for s in SEEDS}
    regs("peak.d2.step", pk, "analysed step of seed {s} with the highest depth-2 score of the default clusters (mean over sites)", integer=True)
    regs("peak.d2", {s: F.v(f"t.s{s}.{pk[s]}.sl.d2") for s in SEEDS}, "t.s{s}.<peak step>.sl.d2: that highest score")
    regs("peak.d2.drop", {s: F.v(f"t.s{s}.{pk[s]}.sl.d2") - F.v(f"t.s{s}.{LAST}.sl.d2") for s in SEEDS}, "peak.d2 minus the score at the last step, seed {s}")
    # untrained network
    regms("start.sl", {s: ST[s]["slate"][MAIN]["pairs"][HEAD]["child"] for s in SEEDS}, f"start.{{s}}.slate.{MAIN}.pairs.{HEAD}.child")
    regms("start.act", {s: ST[s]["base"]["act"] for s in SEEDS}, "start.{s}.base.act", ["in"] + SK)
    # other probe sets: one seed
    regi("probe.seed", int(PSEED), "probe_seed: the seed whose network was analysed on the other probe sets")
    for key, (p, _) in PROBES.items():
        for st, part in D["probes"][p].items():
            w = "end" if int(st) == LAST else "start"
            sl = part["slate"][MAIN]
            regms(f"probe.{key}.{w}.sl", {PSEED: sl["pairs"][HEAD]["child"]}, f"probes.{p}.{st}.slate.{MAIN}.pairs.{HEAD}.child")
            regms(f"probe.{key}.{w}.act", {PSEED: part["base"]["act"]}, f"probes.{p}.{st}.base.act", ["in"] + SK)
            if w == "end":
                for d, g in enumerate(part["ngroups"]):
                    regi(f"probe.{key}.g.d{d}", g, f"probes.{p}.{st}.ngroups[{d}]")
                bad = sorted(t for t, s in part["slate"].items() if "error" in s)
                regi(f"probe.{key}.failed", len(bad), f"probes.{p}.{st}.slate: settings that returned an error ({', '.join(bad) or 'none'})")
    # networks trained on fewer inputs (end of training)
    for P in FINAL_P:
        by = {str(r["cfg"]["seed"]): n for n, r in FINALS.items() if r["P"] == P and r["cfg"]["L"] == 3}
        regms(f"fin.P{P}.sl", {s: D["finals"][n]["slate"][MAIN]["pairs"][HEAD]["child"] for s, n in by.items()}, f"finals.<P = {P}, seed {{s}}>.slate.{MAIN}.pairs.{HEAD}.child")
        regms(f"fin.P{P}.act", {s: D["finals"][n]["base"]["act"] for s, n in by.items()}, f"finals.<P = {P}, seed {{s}}>.base.act", ["in"] + SK)
    grid_facts()


def grid_facts():
    """The replication grid: test error by grammar, P and seed; P* per seed; the fit over grammars."""
    nstop = {}
    for g, e in GR.items():
        for k in ("v", "m", "nc", "L", "P0"):
            regi(f"g.{g}.{k}", e[k], f"grid.grammars.{g}.{k}")
        reg(f"g.{g}.chance", e["chance"], f"grid.grammars.{g}.chance = 1 − 1/n_c", 3)
        reg(f"g.{g}.thr", e["thr"], f"grid.grammars.{g}.thr = 0.1 × chance", 4)
        regi(f"g.{g}.nP", len(e["Ps"]), f"len(grid.grammars.{g}.Ps)")
        reg(f"g.{g}.rmax", e["Ps"][-1] / e["P0"], f"largest P / P0 in the grid of {g}", 0)
        regi(f"g.{g}.pmax", e["pmax"], f"grid.grammars.{g}.pmax: number of distinct inputs of the grammar")
        for P in e["Ps"]:
            pts = {str(p["seed"]): p for p in e["pts"] if p["P"] == P}
            regs(f"g.{g}.P{P}.err", {s: p["err"] for s, p in pts.items()}, f"grid.grammars.{g}.pts[P = {P}, seed {{s}}].err")
            regs(f"g.{g}.P{P}.rel", {s: p["err"] / e["chance"] for s, p in pts.items()}, f"grid.grammars.{g}.pts[P = {P}, seed {{s}}].err / chance")
            for p in pts.values():
                nstop[p["stop"]] = nstop.get(p["stop"], 0) + 1
        crossed = {s: v["value"] for s, v in e["pstar"].items() if v["status"] == "crossed"}
        regi(f"g.{g}.ncrossed", len(crossed), f"grid.grammars.{g}.pstar: seeds whose error crosses 0.1 × chance inside the grid")
        if crossed:
            regs(f"g.{g}.pstar", crossed, f"grid.grammars.{g}.pstar.{{s}}.value (linear in log P between grid points)", integer=True)
            regs(f"g.{g}.pratio", {s: v / e["P0"] for s, v in crossed.items()}, f"grid.grammars.{g}.pstar.{{s}}.value / P0", 1)
        if e["pstar_gmean"]:
            regi(f"g.{g}.pgm", round(e["pstar_gmean"]), f"grid.grammars.{g}.pstar_gmean: geometric mean over seeds")
            F.out[f"g.{g}.pgm"]["value"] = e["pstar_gmean"]
            reg(f"g.{g}.pgmratio", e["pstar_gmean"] / e["P0"], f"grid.grammars.{g}.pstar_gmean / P0", 1)
    for k, n in sorted(nstop.items()):
        regi(f"grid.stop.{k}", n, f"grid.grammars.*.pts: networks whose training stopped by '{k}'")
    regi("grid.n", sum(nstop.values()), "grid.grammars.*.pts: networks in the replication grid")
    regi("grid.ng", len(GR), "grid.grammars: grammars")
    regi("grid.ncrossed", GFIT["n_crossed"], "grid.fit.n_crossed: (grammar, seed) pairs with a crossing inside the grid")
    reg("grid.const", GFIT["const"], "grid.fit.const: geometric mean of P*/P0 over every crossing", 1)
    reg("grid.rmin", GFIT["ratio_min"], "grid.fit.ratio_min: smallest P*/P0", 1)
    reg("grid.rmax", GFIT["ratio_max"], "grid.fit.ratio_max: largest P*/P0", 1)
    reg("grid.slope", GFIT["slope"], "grid.fit.slope: least-squares slope of log P* (geometric mean over seeds) on log P0, over grammars")
    p0s = [GR[g]["P0"] for g in GR]
    reg("grid.p0span", max(p0s) / min(p0s), "largest over smallest P0 among the grammars", 0)


# ---------------------------------------------------------------- small drawing helpers
def box(x, y, w, h, colour="var(--line)", fill="var(--surface)", sw=1.2, rx=6):
    return f'<rect x="{f1(x)}" y="{f1(y)}" width="{f1(w)}" height="{f1(h)}" rx="{rx}" style="fill:{fill};stroke:{colour};stroke-width:{sw}"/>'


def chip(colour, text):
    return f'<span style="color:{colour};font-weight:650">● {text}</span>'


def dot(x, y, colour, r=2.2, op=.75, title=None):
    t = f"<title>{title}</title>" if title else ""
    return f'<circle cx="{f1(x)}" cy="{f1(y)}" r="{r}" style="fill:{colour};opacity:{op}">{t}</circle>'


def seed_dots(xy_by_key, colour, r=2.3):
    """`under` callback drawing one small dot per seed: xy_by_key = [(x, fact key without the .s<seed> suffix)]."""
    def draw(X, Y):
        return [dot(X(x), Y(F.v(f"{key}.s{s}")), colour, r, title=f"seed {s}: {F.t(f'{key}.s{s}')}") for x, key in xy_by_key for s in SEEDS
                if has(f"{key}.s{s}")]
    return draw


def under_all(*fs):
    return lambda X, Y: [x for f in fs if f for x in f(X, Y)]


def ax_step(last, first=16, ticks=(16, 64, 256, 1024)):
    """Training step: a detached slot for the untrained network (step 0), then a log axis from `first`."""
    a, b, l = math.log(first), math.log(last), .12
    pos = lambda v: .03 if v == 0 else l + (1 - l) * (math.log(v) - a) / (b - a)
    return {"pos": pos, "ticks": [(0, "0", False)] + [(t, f"{t:,}", False) for t in ticks] + [(last, f"{last:,}", True)],
            "label": "training step (log scale; 0 = untrained)", "breaks": [.075]}


def ax_sites(keys, label="layer ℓ"):
    n = len(keys)
    return {"pos": lambda i: i / (n - 1), "ticks": [(i, SN[k], False) for i, k in enumerate(keys)], "label": label}


def ax_log2(lo, hi, ticks, label, fmt_=None):
    a, b = math.log2(lo), math.log2(hi)
    fmt_ = fmt_ or (lambda v: f"{v:,g}")
    return {"pos": lambda v: (math.log2(v) - a) / (b - a), "ticks": [(t, fmt_(t), False) for t in ticks], "label": label}


def band(X, Y, top=1.0):
    a, b = F.v("fall.start.lo"), F.v("fall.end.hi")
    return [f'<rect x="{f1(X(a))}" y="{f1(Y(top))}" width="{f1(X(b) - X(a))}" height="{f1(Y(0) - Y(top))}" style="fill:var(--fg);opacity:.08"/>',
            T((X(a) + X(b)) / 2, Y(top) - 4, f"test error {F.t('fall.hi')} → {F.t('fall.lo')}, {len(SEEDS)} seeds", "xch-end", "middle", INK)]


def seedlines(key_of, steps_of, colour, width=1):
    """One thin line per seed: key_of(s, step) -> fact key; steps_of(s) -> steps >= 16 to draw."""
    return [{"pts": [(st, F.v(key_of(s, st))) for st in steps_of(s)], "colour": colour, "width": width, "title": f"seed {s}"} for s in SEEDS]


def grid(x, y, title, subt, prefix, colour, cw=54, ch=34, rowlab=True, collab=True):
    """A layer × planted-level grid of one statistic: the mean over seeds, and under it the range over seeds."""
    b = [T(x, y, title, "xch-label"), T(x, y + 14, subt, "xch-end")]
    gy = y + 22
    for d in range(3):
        if rowlab:
            b.append(T(x - 7, gy + d * ch + ch / 2 + 3, LN[d], "xch-end", "end", FG + ";font-weight:650"))
        for i, s in enumerate(SK):
            key = f"{prefix}.{s}.d{d}"
            op = .05 + .62 * min(max(F.v(key), 0), 1)
            seeds = ", ".join(F.t(f"{key}.s{q}") for q in SEEDS)
            b.append(f'<rect x="{f1(x + i * cw)}" y="{f1(gy + d * ch)}" width="{cw - 2}" height="{ch - 2}" rx="3" style="fill:{colour};fill-opacity:{op:.2f}">'
                     f"<title>{LN[d]}, {SN[s]}: mean {F.t(key)}; seeds {seeds}</title></rect>")
            b.append(T(x + i * cw + (cw - 2) / 2, gy + d * ch + 15, F.t(key), "xch-end", "middle", FG + ";font-weight:650"))
            if len(SEEDS) > 1:
                b.append(T(x + i * cw + (cw - 2) / 2, gy + d * ch + 27, srng(key), "xch-tick", "middle", "font-size:9px;fill:var(--fg);opacity:.8"))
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
    W, b = 508, []
    x = [60, 290]
    gh = 3 * 34 + 52
    for g, (title, subt, prefix, colour) in enumerate(GRIDS):
        b += grid(x[g % 2], 12 + (g // 2) * gh, title, subt, prefix, colour, rowlab=g % 2 == 0)
    b.append(T(W / 2 + 26, 12 + 2 * gh + 6, "layer ℓ: hidden layers 1–3, then the logits", "xch-axis", "middle"))
    label = (f"Four grids of layer by planted level at the end of training, mean over {len(SEEDS)} seeds. "
             + " ".join(f"{title}: " + "; ".join(f"{LN[d]} " + ", ".join(F.t(f"{prefix}.{s}.d{d}") for s in SK) for d in range(3)) + "."
                        for title, _, prefix, _ in GRIDS) + " Values are for layers 1, 2, 3 and the logits.")
    return rep.svg(W, 12 + 2 * gh + 12, label, 620, b)


def fig_card():
    b = grid(52, 12, "k-means on activations", "layer × planted level", "end.act", "var(--accent)", cw=32, ch=24)
    b += grid(196, 12, "SLaTE clusters", "default settings", "set.def", "var(--accent)", cw=32, ch=24, rowlab=False)
    b = [x for x in b if "font-size:9px" not in x]                       # the card is too small for the ranges
    label = (f"Within-parent AMI at the end of training, mean over {len(SEEDS)} seeds, layers 1, 2, 3 and logits. "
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


# ---------------------------------------------------------------- 1 · replication
def glabel(g):
    return f"L={F.t(f'g.{g}.L')}, m={F.t(f'g.{g}.m')}, n{sub('c')}={F.t(f'g.{g}.nc')}"


def fig_grid_err(W=352, Ht=300):
    ratio = lambda g, P: P / GR[g]["P0"]
    ser = [{"pts": [(ratio(g, P), F.v(f"g.{g}.P{P}.rel")) for P in GR[g]["Ps"]], "colour": GCOL.get(g, "var(--fg)"), "width": 2.2,
            "title": glabel(g).replace(sub("c"), "_c")} for g in GORDER]
    dots = [(ratio(g, P), f"g.{g}.P{P}.rel", GCOL.get(g, "var(--fg)")) for g in GORDER for P in GR[g]["Ps"]]

    def under(X, Y):
        out = [dot(X(x), Y(F.v(f"{k}.s{s}")), c, 2.1, .7, f"seed {s}: {F.t(f'{k}.s{s}')}") for x, k, c in dots for s in SEEDS if has(f"{k}.s{s}")]
        xa, y0, dy = X(1.6), Y(.93), 13.5                               # legend in the empty upper right
        for j, g in enumerate(GORDER):
            y = y0 + j * dy
            out.append(L(xa, y - 4, xa + 14, y - 4, f"stroke:{GCOL.get(g, 'var(--fg)')};stroke-width:2.4"))
            out.append(T(xa + 18, y, glabel(g), "xch-end", "start", f"fill:{GCOL.get(g, 'var(--fg)')};font-weight:650"))
        return out
    lo, hi = 1 / 16, 8
    xax = ax_log2(lo, hi, [1 / 16, 1 / 4, 1, 4], f"P / P₀, with P₀ = n{sub('c')} m{sup('L')} (log scale)",
                  lambda v: {1 / 16: "1/16", 1 / 4: "1/4", 1: "1", 4: "4"}[v])
    yax = {"lo": 0, "hi": 1.08, "ticks": [0, .25, .5, .75, 1], "label": "test error ε / chance error (1 − 1/n" + sub("c") + ")",
           "sub": f"v = n{sub('c')} in every grammar"}
    label = ("Line chart: test error divided by chance error against P over P zero, one line per grammar, mean of the seeds. "
             + "; ".join(f"{glabel(g).replace(sub('c'), '_c')}: " + ", ".join(f"{F.t(f'g.{g}.P{P}.rel')} at {P / GR[g]['P0']:g}" for P in GR[g]["Ps"]) for g in GORDER)
             + ". References: chance at 1, the paper's threshold at 0.1.")
    return rep.lineplot(ser, xax, yax, label=label, W=W, Ht=Ht, right=16, under=under,
                        hrefs=[(1, "chance", {"dy": -5}), (.1, "0.1 × chance: defines P*", {"dy": -5})])


def fig_pstar(W=352, Ht=300):
    lo, hi = 2 ** 7.5, 2 ** 12.5
    ylo, yhi = 2 ** 9, 2 ** 13.5
    xax = ax_log2(lo, hi, [256, 512, 1024, 2048, 4096], f"P₀ = n{sub('c')} m{sup('L')} (log scale)")
    yax = {"lo": 0, "hi": 1, "ticks": [], "label": "P*: first P with ε < 0.1 × chance",
           "sub": "small dot = one seed · ring = geometric mean"}
    ly = lambda v: (math.log2(v) - math.log2(ylo)) / (math.log2(yhi) - math.log2(ylo))
    yt = [1024, 2048, 4096, 8192]
    pts = []
    for g in GORDER:
        if not has(f"g.{g}.pgm"):
            continue
        right = g == "v8m8nc8L2"
        pts.append({"x": GR[g]["P0"], "y": ly(F.v(f"g.{g}.pgm")), "colour": GCOL.get(g, "var(--fg)"), "r": 4.6, "hollow": True,
                    "label": f"{F.t(f'g.{g}.pgmratio')} P₀", "dx": -8 if not right else 8, "dy": 4, "anchor": "end" if not right else "start",
                    "title": f"{glabel(g).replace(sub('c'), '_c')}: P* = {F.t(f'g.{g}.pgm')}"})

    def under(X, Y):
        out = []
        for t in yt:
            out.append(f'<line x1="{f1(X(lo))}" y1="{f1(Y(ly(t)))}" x2="{f1(X(hi))}" y2="{f1(Y(ly(t)))}" class="xch-grid"/>')
            out.append(T(X(lo) - 6, Y(ly(t)) + 4, f"{t:,}", "xch-tick", "end"))
        c = F.v("grid.const")
        xa, xb = max(lo, ylo / c), min(hi, yhi / c)
        out.append(L(X(xa), Y(ly(c * xa)), X(xb), Y(ly(c * xb)), f"stroke:{COL['null']};stroke-width:1.4;stroke-dasharray:5 3"))
        xm = max(xa, 300)
        out.append(T(X(xm) + 6, Y(ly(c * xm)) + 4, f"P* = {F.t('grid.const')} P₀", "xch-end", "start", INK))
        xa1, xb1 = max(lo, ylo), min(hi, yhi)
        out.append(L(X(xa1), Y(ly(xa1)), X(xb1), Y(ly(xb1)), f"stroke:{COL['null']};stroke-width:1;stroke-dasharray:2 3"))
        out.append(T(X(xb1) - 2, Y(ly(xb1)) + 14, "P* = P₀", "xch-end", "end", INK))
        for g in GORDER:
            for s in SEEDS:
                if has(f"g.{g}.pstar.s{s}"):
                    out.append(dot(X(GR[g]["P0"]), Y(ly(F.v(f"g.{g}.pstar.s{s}"))), GCOL.get(g, "var(--fg)"), 2.3, .8,
                                   f"{glabel(g).replace(sub('c'), '_c')}, seed {s}: P* = {F.t(f'g.{g}.pstar.s{s}')}"))
        return out
    label = ("Scatter on log axes: measured P* against P zero, one ring per grammar (geometric mean over seeds) and a small dot per seed. "
             + "; ".join(f"{glabel(g).replace(sub('c'), '_c')}: P zero {F.t(f'g.{g}.P0')}, P* {F.t(f'g.{g}.pgm')} ({F.t(f'g.{g}.pgmratio')} P zero)"
                         for g in GORDER if has(f"g.{g}.pgm"))
             + f". Dashed reference: P* = {F.t('grid.const')} P zero, the geometric mean ratio; dotted: P* = P zero. "
             f"Least-squares slope of log P* on log P zero: {F.t('grid.slope')}.")
    return rep.scatter(pts, xax, yax, label=label, W=W, Ht=Ht, left=44, right=14, under=under)


def fig_train(W=352, Ht=300):
    cs = {s: [st for st in sorted(CURVE[s]) if st >= 16] for s in SEEDS}
    cm = [st for st in CCOMMON if st >= 16]
    ser = []
    for s in SEEDS:
        ser.append({"pts": [(st, F.v(f"c.s{s}.{st}.err")) for st in cs[s]], "colour": "var(--mute)", "dash": "4 3", "width": 1, "title": f"test error, seed {s}"})
    ser.append({"pts": [(st, F.v(f"c.{st}.err")) for st in cm], "colour": "var(--mute)", "dash": "5 3", "width": 2.2,
                "label": f"test error {F.t(f'c.{LAST}.err')}"})
    marks = [{"x": 0, "y": F.v("c.0.err"), "colour": "var(--mute)", "r": 2.6}]
    for d, st_ in ((2, "l2"), (1, "l3"), (0, "lg")):
        for s in SEEDS:
            ser.append({"pts": [(st, F.v(f"c.s{s}.{st}.inv.d{d}")) for st in cs[s]], "colour": LEVC[d], "width": .9, "title": f"{LN[d]}, seed {s}"})
        ser.append({"pts": [(st, F.v(f"c.{st}.inv.d{d}")) for st in cm], "colour": LEVC[d], "width": 2.4,
                    "label": f"{LN[d]} {F.t(f'c.{LAST}.inv.d{d}')}"})
        marks.append({"x": 0, "y": F.v(f"c.0.inv.d{d}"), "colour": LEVC[d], "r": 2.6})
    yax = {"lo": -.05, "hi": 1, "ticks": [0, .25, .5, .75, 1], "label": "invariance 1 − S; test error (dashed)",
           "sub": "depth 2 at layer 2 · depth 1 at layer 3 · class at the logits"}
    label = (f"Line chart against training step, network trained on {F.t('rhm.P')} inputs, {len(SEEDS)} seeds and their mean: test error falls from "
             f"{F.t('c.0.err')} to {F.t(f'c.{LAST}.err')}; invariance 1 minus S ends at "
             + "; ".join(f"{F.t(f'c.{LAST}.inv.d{d}')} for {LN[d]} synonyms at {SN[s]}" for d, s in ((2, "l2"), (1, "l3"), (0, "lg"))) + ".")
    return rep.lineplot(ser, ax_step(LAST, ticks=(16, 128, 1024)), yax, label=label, W=W, Ht=Ht, right=100, marks=marks,
                        hrefs=[(F.v("rhm.chance"), f"chance {F.t('rhm.chance')}", {"dy": -5})])


# ---------------------------------------------------------------- 2 · through training
def fig_time(kind, W):
    best = {0: "lg", 1: "l3", 2: "l2"}
    ser, marks = [], []
    cm = [st for st in COMMON if st >= 16]
    for d in range(3):
        ser += seedlines(lambda s, st, d=d: f"t.s{s}.{st}.{kind}.d{d}", lambda s: [st for st in TM[s]["steps"] if st >= 16], LEVC[d], .9)
        lab = LN[d] if kind == "sl" else f"{LN[d]}, {SN[best[d]]}"
        ser.append({"pts": [(st, F.v(f"t.{st}.{kind}.d{d}")) for st in cm], "colour": LEVC[d], "width": 2.4,
                    "label": f"{lab} {F.t(f't.{LAST}.{kind}.d{d}')}"})
        marks.append({"x": 0, "y": F.v(f"t.0.{kind}.d{d}"), "colour": LEVC[d], "r": 2.6})
    name = "SLaTE clusters, default settings" if kind == "sl" else "k-means on activations, k = planted"
    yax = {"lo": 0, "hi": 1.06, "ticks": [0, .25, .5, .75, 1], "label": "within-parent AMI with each planted level",
           "sub": name + (" · mean over the four layers" if kind == "sl" else " · the layer where it ends highest")}
    label = (f"Line chart against training step: within-parent AMI of {name} with the three planted levels, one thin line per seed and "
             f"the mean of {len(SEEDS)} seeds. "
             + "; ".join(f"{LN[d]}: {F.t(f't.0.{kind}.d{d}')} untrained, {F.t(f't.{LAST}.{kind}.d{d}')} at the end (seeds {srng(f't.{LAST}.{kind}.d{d}')})" for d in range(3)) + ".")
    return rep.lineplot(ser, ax_step(LAST), yax, label=label, W=W, Ht=300, right=92 if kind == "sl" else 132, marks=marks, under=band)


# ---------------------------------------------------------------- 3 · coupling
def fig_couple(d, W):
    spec = [("c001", "t = 0.01 t*", "var(--x-set-anim)", None, 2), ("c01", "t = 0.1 t*", "var(--x-set-c100)", None, 2.2),
            ("c10", "t = 10, 100 t*", "var(--fg)", "2 3", 2), ("def", "t = t*", COL["default"], None, 3)]
    ser = [{"pts": [(i, F.v(f"end.actk32.{s}.d{d}")) for i, s in enumerate(SK)], "colour": COL["null"], "dash": "5 3", "width": 2,
            "label": f"activations {F.t(f'end.actk32.lg.d{d}')}"}]
    under = []
    for key, lab, colr, dash, w in spec:
        ser.append({"pts": [(i, F.v(f"set.{key}.{s}.d{d}")) for i, s in enumerate(SK)], "colour": colr, "dash": dash, "width": w,
                    "label": f"{lab} {F.t(f'set.{key}.lg.d{d}')}"})
        if key != "c10":
            under.append(seed_dots([(i, f"set.{key}.{s}.d{d}") for i, s in enumerate(SK)], colr))
    yax = {"lo": 0, "hi": 1, "ticks": [0, .25, .5, .75, 1], "label": f"within-parent AMI with {LN[d]}",
           "sub": "K = 24 · k = 32 · line = seed mean · dot = one seed"}
    label = (f"Line chart: within-parent AMI with the planted {LN[d]} level at layers 1, 2, 3 and the logits, one line per coupling strength, "
             f"mean of {len(SEEDS)} seeds. "
             + "; ".join(f"{lab}: " + ", ".join(F.t(f"set.{key}.{s}.d{d}") for s in SK) for key, lab, *_ in spec)
             + "; k-means on activations with 32 clusters: " + ", ".join(F.t(f"end.actk32.{s}.d{d}") for s in SK) + ".")
    return rep.lineplot(ser, ax_sites(SK), yax, label=label, W=W, Ht=300, right=128, leaders=True, under=under_all(*under))


# ---------------------------------------------------------------- 4 · number of clusters
def fig_k(K, W):
    ser = [{"pts": [(k, F.v(f"kk.K{K}.k{k}.d{d}")) for k in KGRID], "colour": LEVC[d], "width": 2.4,
            "label": f"{LN[d]} {F.t(f'kk.K{K}.k256.d{d}')}"} for d in range(3)]

    def refs(X, Y):
        out = []
        for d, g in enumerate(NG):
            out.append(L(X(g), Y(0), X(g), Y(1.02), f"stroke:{LEVC[d]};stroke-width:1.3;stroke-dasharray:4 3"))
            out.append(T(X(g) + 4, Y(1.02) + 9, f"{F.t(f'probe.g.d{d}')} {['classes', 'depth-1 groups', 'depth-2 groups'][d]}", "xch-end", "start", f"fill:{LEVC[d]}"))
        return out
    dots_ = [seed_dots([(k, f"kk.K{K}.k{k}.d{d}") for k in KGRID], LEVC[d]) for d in range(3)]
    yax = {"lo": 0, "hi": 1.06, "ticks": [0, .25, .5, .75, 1], "label": "within-parent AMI with each planted level",
           "sub": f"K = {K} · mean over the four layers · line = seed mean · dot = one seed"}
    label = (f"Line chart: within-parent AMI against the number of clusters k, with K = {K} eigenvectors, mean of {len(SEEDS)} seeds. "
             + "; ".join(f"{LN[d]}: " + ", ".join(f"{F.t(f'kk.K{K}.k{k}.d{d}')} at k = {k}" for k in KGRID) for d in range(3))
             + f". Planted group counts: {', '.join(str(g) for g in NG)}.")
    return rep.lineplot(ser, rep.ax_K(ks=KGRID, default=32, label="k, number of clusters asked for (log scale)"), yax, label=label,
                        W=W, Ht=300, right=92, under=under_all(refs, *dots_))


# ---------------------------------------------------------------- 5 · graph, sites, probe set
ROWS5 = ([("set.def", SETS["def"][1])] + [(f"set.{k}", SETS[k][1]) for k in ("knn5", "knn30", "knn60", "ea15", "ea50", "noscale", "nologits", "withinput")]
         + [(f"probe.{k}.end.sl", PROBES[k][1]) for k in PROBES] + [("set.permt", SETS["permt"][1])])


def fig_choices(W=600):
    """Rows of settings × three columns (planted levels). In each cell one short line per layer, offset vertically: a large
    dot at the mean over seeds and a small dot per seed."""
    lw, rh, gapx, top = 196, 36, 22, 36
    brk = (1, 9, 13)
    n = 3
    cw = (W - lw - 12 - gapx * (n - 1)) / n
    ky = lambda k: top + (k + .5 * sum(1 for b_ in brk if b_ <= k)) * rh + rh / 2
    bot = top + (len(ROWS5) + .5 * len(brk)) * rh
    b = [f'<rect x="0" y="{f1(ky(0) - rh / 2)}" width="{W}" height="{rh}" style="fill:var(--fg);opacity:.07"/>']
    for d in range(n):
        x0 = lw + d * (cw + gapx)
        Xc = lambda v, x0=x0: x0 + (v + .04) / 1.08 * cw
        b.append(T(x0, 14, LN[d], "xch-label"))
        b.append(T(x0, 28, "within-parent AMI", "xch-end"))
        for t in (0, .5, 1):
            b.append(f'<line x1="{f1(Xc(t))}" y1="{top - 4}" x2="{f1(Xc(t))}" y2="{f1(bot)}" class="xch-grid"/>')
            b.append(T(Xc(t), bot + 14, f"{t:g}", "xch-tick", "middle"))
        for k, (key, _) in enumerate(ROWS5):
            for j, s in enumerate(SK):
                kk = f"{key}.{s}.d{d}"
                if not has(kk):
                    continue
                y = ky(k) + (j - 1.5) * 6.5
                for q in SEEDS:
                    if has(f"{kk}.s{q}"):
                        b.append(dot(Xc(F.v(f"{kk}.s{q}")), y, LAYC[s], 1.9, .85, f"{LN[d]}, {SN[s]}, seed {q}: {F.t(f'{kk}.s{q}')}"))
                b.append(f'<circle cx="{f1(Xc(F.v(kk)))}" cy="{f1(y)}" r="3.4" style="fill:{LAYC[s]};stroke:var(--bg);stroke-width:.8">'
                         f"<title>{LN[d]}, {SN[s]}: mean {F.t(kk)}</title></circle>")
    for k, (key, lab) in enumerate(ROWS5):
        y = ky(k)
        nseed = F.v(f"set.{key.split('.')[1]}.n") if key.startswith("set.") else 1
        subl = {"probe.iid.end.sl": "one seed · depth 2 not defined", "set.permt": f"same t as the default · {nseed} seeds"}.get(
            key, "one seed" if nseed == 1 else f"{nseed} seeds")
        b.append(T(lw - 12, y - 1, lab, "xch-end", "end", f"fill:var(--fg);font-weight:{650 if k == 0 else 500}"))
        b.append(T(lw - 12, y + 12, subl, "xch-tick", "end", "font-size:11px"))
        if k in brk:
            b.append(L(0, y - rh / 2 - .25 * rh, W, y - rh / 2 - .25 * rh, f"stroke:{COL['null']};stroke-width:1;stroke-dasharray:2 3"))
        elif k:
            b.append(L(0, y - rh / 2, W, y - rh / 2, "stroke:var(--line);stroke-width:.6"))
    label = ("Dot plot: within-parent AMI of SLaTE clusters with class, depth 1 and depth 2; in each row one short line per layer "
             "(layers 1, 2, 3, logits from top to bottom) with a large dot at the mean over seeds and a small dot per seed. Means: "
             + "; ".join(f"{lab}: " + " / ".join(", ".join(F.t(f"{key}.{s}.d{d}") for s in SK if has(f"{key}.{s}.d{d}")) or "none" for d in range(3))
                         for key, lab in ROWS5) + ".")
    return rep.svg(W, bot + 22, label, 640, b)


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
    return s + rep.note("one change at a time; everything else at the default (15-NN, t = t*, K = 24, k = 32)",
                        f"probe sets other than the default: seed {F.t('probe.seed')} only")


# ---------------------------------------------------------------- 6 · CKA
def fig_cka(kind, W):
    if kind == "act":
        keys = ["in"] + SK
        ser = [{"pts": [(i, F.v(f"cka.act.{s}.d{d}")) for i, s in enumerate(keys)], "colour": LEVC[d], "width": 2.4,
                "label": f"{LN[d]} {F.t(f'cka.act.lg.d{d}')}"} for d in range(3)]
        dots_ = [seed_dots([(i, f"cka.act.{s}.d{d}") for i, s in enumerate(keys)], LEVC[d]) for d in range(3)]
        hrefs, notes, sub_ = [], [], "activations, centred · line = seed mean · dot = one seed"
        label = (f"Line chart: linear CKA of activations with the planted indicator matrices at the input, layers 1 to 3 and the logits, mean of {len(SEEDS)} seeds. "
                 + "; ".join(f"{LN[d]}: " + ", ".join(F.t(f"cka.act.{s}.d{d}") for s in keys) for d in range(3)) + ".")
    else:
        keys = SK
        ser = [{"pts": [(i, F.v(f"cka.sl24.{s}.d{d}")) for i, s in enumerate(keys)], "colour": LEVC[d], "width": 2.4,
                "label": f"{LN[d]} {F.t(f'cka.sl24.lg.d{d}')}"} for d in range(3)]
        ser.append({"pts": [(i, F.v(f"cka.sl192.{s}.d2")) for i, s in enumerate(keys)], "colour": LEVC[2], "width": 1.6, "dash": "2 3",
                    "label": f"depth 2, K = 192 {F.t('cka.sl192.lg.d2')}"})
        dots_ = [seed_dots([(i, f"cka.sl24.{s}.d{d}") for i, s in enumerate(keys)], LEVC[d]) for d in range(3)]
        dots_.append(seed_dots([(i, f"cka.sl192.{s}.d2") for i, s in enumerate(keys)], LEVC[2]))
        hrefs = [(F.v(f"cka.ceil.d{d}"), "", {"colour": LEVC[d]}) for d in (1, 2)]
        notes = [(3, F.v("cka.ceil.d1") + .03, f"rank ceiling, depth 1: {F.t('cka.ceil.d1')}", "end", f"fill:{LEVC[1]}"),
                 (1.5, F.v("cka.ceil.d2") + .045, f"rank ceiling, depth 2: {F.t('cka.ceil.d2')}", "middle", f"fill:{LEVC[2]}")]
        sub_ = "one layer’s SLaTE coordinates · line = seed mean · dot = one seed"
        label = (f"Line chart: linear CKA of one layer's 24 SLaTE coordinates with the planted indicator matrices at layers 1 to 3 and the logits, mean of {len(SEEDS)} seeds. "
                 + "; ".join(f"{LN[d]}: " + ", ".join(F.t(f"cka.sl24.{s}.d{d}") for s in keys) for d in range(3))
                 + f"; depth 2 with 192 coordinates: " + ", ".join(F.t(f"cka.sl192.{s}.d2") for s in keys)
                 + f". Rank ceilings: {F.t('cka.ceil.d1')} for depth 1 and {F.t('cka.ceil.d2')} for depth 2.")
    yax = {"lo": 0, "hi": 1, "ticks": [0, .25, .5, .75, 1], "label": "linear CKA with the planted indicator matrix", "sub": sub_}
    return rep.lineplot(ser, ax_sites(keys), yax, label=label, hrefs=hrefs, notes=notes, leaders=kind != "act", W=W, Ht=300,
                        right=92 if kind == "act" else 140, under=under_all(*dots_))


# ---------------------------------------------------------------- page
W2L, W2R = 400, 500        # two plots side by side: the kit's row is 1fr / 1.25fr, so equal text size needs W in that ratio
W3 = (340, 370, 370)       # three figures: .92fr / 1fr / 1fr


def summary():
    legend = (f"one cell = one layer × one planted level, end of training · large: mean of {len(SEEDS)} seeds, small: lowest–highest seed · "
              "1 − S: 1 = invariant · AMI: 1 = the planted groups exactly, 0 = chance")
    return (f'<div class="rp-row" id="{PRE}-summary">\n'
            + rep.schematic(fig_tree(), "What is planted")
            + "\n" + rep.plot(fig_grids(), legend, "What came back")
            + "\n</div>\n"
            + f'<p class="x-scope">{tok("rhm.nseeds")} seeds (grammar, initialisation and data each), {tok("probe.n")} probe inputs.</p>')


def panels():
    out = []
    out.append(rep.panel(
        f"{PRE}-read", None, "Two quantities: the network’s invariance, and a clustering’s score", tag="Read first",
        figures=[rep.schematic(fig_exchange(), "Invariance 1 − S, from the paper"), rep.schematic(fig_score(), "Within-parent AMI")],
        small=True))
    out.append(rep.panel(
        f"{PRE}-network", None, VERD["net_h"], tag="Replication · the planted structure is learned",
        figures=[rep.plot(fig_grid_err(W3[0]), "line = seed mean · dot = one seed", "Test error against P"),
                 rep.plot(fig_pstar(W3[1]), "ring = one grammar · dot = one seed", "P* against n<sub>c</sub> m<sup>L</sup>"),
                 rep.plot(fig_train(W3[2]), "thin = one seed · thick = mean", f"Through training, P = {F.t('rhm.ratio')} P₀")],
        verdict_=rep.verdict(*VERD["net"]), more=VERD["net_more"]))
    out.append(rep.panel(
        f"{PRE}-time", None, VERD["time_h"], tag="Through training · default settings",
        figures=[rep.plot(fig_time("sl", W2L), "thin = one seed · thick = mean · shaded: error falls", "SLaTE clusters"),
                 rep.plot(fig_time("act", W2R), "same lines and shading", "k-means on activations")],
        verdict_=rep.verdict(*VERD["time"]), more=VERD["time_more"]))
    out.append(rep.panel(
        f"{PRE}-coupling", rep.COUPLE, VERD["couple_h"],
        figures=[rep.plot(fig_couple(1, W2L), "line = one coupling t · grey = k-means, k = 32", "Depth 1, per layer"),
                 rep.plot(fig_couple(0, W2R), "same lines", "Class, per layer")],
        verdict_=rep.verdict(*VERD["couple"]), more=VERD["couple_more"]))
    out.append(rep.panel(
        f"{PRE}-k", rep.CLUSTER, VERD["k_h"],
        figures=[rep.plot(fig_k(24, W2L), "verticals = planted group counts", "K = 24 eigenvectors"),
                 rep.plot(fig_k(192, W2R), "same lines", "K = 192 eigenvectors")],
        verdict_=rep.verdict(*VERD["k"]), more=VERD["k_more"]))
    out.append(rep.panel(
        f"{PRE}-choices", rep.GRAPH, VERD["choices_h"],
        figures=[rep.schematic(fig_choices_sch(), "What is varied"),
                 rep.plot(fig_choices(), "per row, one dot per layer, top to bottom: " + " ".join(chip(LAYC[s], SN[s]) for s in SK)
                          + " · large dot = mean of the seeds · small = one seed", "Within-parent AMI of the clusters")],
        verdict_=rep.verdict(*VERD["choices"]), more=VERD["choices_more"]))
    out.append(rep.panel(
        f"{PRE}-cka", rep.COMPARE, VERD["cka_h"],
        figures=[rep.plot(fig_cka("act", W2L), "line = one planted level", "Activations"),
                 rep.plot(fig_cka("sl", W2R), "solid: K = 24 · dotted: K = 192 · dashed: rank ceiling", "SLaTE coordinates")],
        verdict_=rep.verdict(*VERD["cka"]), more=VERD["cka_more"]))
    return out


HEAD12 = [f"{LN[d]} · {['1', '2', '3', 'logits'][i]}" for d in range(3) for i in range(4)]


def seedrows(label, prefix, sites=SK):
    """Table rows: the mean over seeds, then one row per seed."""
    rows = [[f"{label}, mean"] + cells(prefix, sites)]
    if len(SEEDS) > 1:
        rows += [[f"&nbsp;&nbsp;seed {s}"] + cells(prefix, sites, suffix=f".s{s}") for s in SEEDS]
    return rows


def numbers():
    t1 = rep.table(["end of training, main probe"] + HEAD12, [
        *seedrows("network: invariance 1 − S", "end.inv"),
        *seedrows("k-means on activations, k = planted", "end.act"),
        *seedrows("k-means on activations, k = 32", "end.actk32"),
        *seedrows("k-means on the layer’s own 24 walk modes, k = planted", "end.own"),
        *seedrows("k-means on the layer’s 24 SLaTE coordinates, k = planted", "end.slice"),
        *seedrows("SLaTE clusters, default (K = 24, k = 32)", "set.def"),
        *seedrows("SLaTE clusters, heat s = 0", "end.s0"),
        *seedrows("untrained network: SLaTE clusters, default", "start.sl"),
        *seedrows("untrained network: k-means on activations", "start.act")])
    t2 = rep.table(["SLaTE setting (K = 24, k = 32), mean of the seeds; range over seeds in the second table"] + HEAD12,
                   [[f"{lab} ({tok(f'set.{k}.n')} seeds)"] + cells(f"set.{k}") for k, (_, lab) in SETS.items() if has(f"set.{k}.n") and F.v(f"set.{k}.n")])
    t2r = rep.table(["SLaTE setting, lowest–highest seed"] + HEAD12,
                    [[lab] + [f"{tok(f'set.{k}.{s}.d{d}.lo')}–{tok(f'set.{k}.{s}.d{d}.hi')}" if has(f"set.{k}.{s}.d{d}.lo") else "–" for d in range(3) for s in SK]
                     for k, (_, lab) in SETS.items() if has(f"set.{k}.n") and F.v(f"set.{k}.n")])
    t2b = rep.table(["SLaTE setting", "t*, per seed", "clusters at layer 1", "2", "3", "logits"],
                    [[lab, ", ".join(tok(f"set.{k}.tstar.s{s}") for s in SEEDS if has(f"set.{k}.tstar.s{s}")) or "–"]
                     + [", ".join(tok(f"set.{k}.ncl.{st}.s{s}") for s in SEEDS if has(f"set.{k}.ncl.{st}.s{s}")) or "–" for st in SK]
                     for k, (_, lab) in SETS.items()])
    t3 = rep.table([f"probe set, end of training, seed {tok('probe.seed')} only"] + HEAD12,
                   [r for k, (_, lab) in PROBES.items() for r in ([f"{lab}: SLaTE default"] + cells(f"probe.{k}.end.sl"),
                                                                  [f"{lab}: k-means on activations"] + cells(f"probe.{k}.end.act"),
                                                                  [f"{lab}: SLaTE default, untrained network"] + cells(f"probe.{k}.start.sl"))])
    t4 = rep.table(["networks trained on fewer inputs"] + HEAD12,
                   [r for P in FINAL_P for r in (
                       *seedrows(f"P = {F.t(f'net.L3.P{P}.P')} (test error {rng(f'net.L3.P{P}.err')}): SLaTE default", f"fin.P{P}.sl"),
                       *seedrows(f"P = {F.t(f'net.L3.P{P}.P')}: k-means on activations", f"fin.P{P}.act"))])
    t5 = rep.table(["eigenvectors K, level"] + [f"k = {k}" for k in KGRID],
                   [[f"K = {K}, {LN[d]}"] + [f"{tok(f'kk.K{K}.k{k}.d{d}')} <small>({tok(f'kk.K{K}.k{k}.d{d}.lo')}–{tok(f'kk.K{K}.k{k}.d{d}.hi')})</small>" for k in KGRID]
                    for K in KS for d in range(3)])
    h15 = [f"{LN[d]} · {n}" for d in range(3) for n in ("input", "1", "2", "3", "logits")]
    t6 = rep.table(["linear CKA with planted indicators"] + h15, [
        *seedrows("activations", "cka.act", ["in"] + SK), *seedrows("activations, parent means removed", "cka.actres", ["in"] + SK),
        *seedrows("SLaTE coordinates, K = 24", "cka.sl24", ["in"] + SK), *seedrows("SLaTE coordinates, K = 24, parent means removed", "cka.sl24res", ["in"] + SK),
        *seedrows("SLaTE coordinates, K = 192", "cka.sl192", ["in"] + SK)])
    t7 = rep.table(["step", "seed", "test error", "SLaTE: class", "depth 1", "depth 2", "k-means: class, logits", "depth 1, layer 3", "depth 2, layer 2"],
                   [[f"{st:,}", f"{s}", tok(f"c.s{s}.{st}.err")] + [tok(f"t.s{s}.{st}.{k}.d{d}") for k in ("sl", "act") for d in range(3)]
                    for st in COMMON for s in SEEDS])
    t8 = rep.table(["grammar", "P₀", "P / P₀ in the grid", "P*, per seed", "P* / P₀, per seed"],
                   [[glabel(g), tok(f"g.{g}.P0"), f"1/16 … {tok(f'g.{g}.rmax')}",
                     ", ".join(tok(f"g.{g}.pstar.s{s}") for s in SEEDS if has(f"g.{g}.pstar.s{s}")) or "no crossing",
                     ", ".join(tok(f"g.{g}.pratio.s{s}") for s in SEEDS if has(f"g.{g}.pratio.s{s}")) or "–"] for g in GORDER])
    t9 = rep.table(["grammar · P / P₀"] + [f"test error, seed {s}" for s in SEEDS],
                   [[f"{glabel(g)} · {P / GR[g]['P0']:g}"] + [tok(f"g.{g}.P{P}.err.s{s}") if has(f"g.{g}.P{P}.err.s{s}") else "–" for s in SEEDS]
                    for g in GORDER for P in GR[g]["Ps"]])
    return "\n".join([
        f"<p>Scores are within-parent AMI unless stated. Columns: planted level · layer. “Mean” is over the {tok('rhm.nseeds')} seeds; "
        f"the other probe sets and the extra checkpoints of seed {tok('probe.seed')} are one seed.</p>",
        "<h4>Replication: P* per grammar and seed</h4>", t8,
        "<h4>End of training: the network, per-layer baselines and SLaTE</h4>", t1,
        "<h4>SLaTE settings, one change at a time</h4>", t2, t2r, t2b,
        "<h4>Other probe sets (depth-2 groups do not exist for random inputs)</h4>", t3,
        f"<p>Planted group counts: 2 × 2 × 64 probe {tok('probe.n2264.g.d0')}, {tok('probe.n2264.g.d1')}, {tok('probe.n2264.g.d2')}; 8 × 8 × 4 probe "
        f"{tok('probe.n8804.g.d0')}, {tok('probe.n8804.g.d1')}, {tok('probe.n8804.g.d2')}; random probe {tok('probe.iid.g.d0')}, {tok('probe.iid.g.d1')}. "
        f"{', '.join(tok(f'probe.intrain.s{s}') for s in SEEDS)} of the main probe’s {tok('probe.n')} inputs are also training inputs (seeds {', '.join(SEEDS)}).</p>",
        "<h4>Networks trained on too few inputs to generalise</h4>", t4,
        "<h4>Default graph and coupling: eigenvectors K against clusters k, mean over the four layers (lowest–highest seed)</h4>", t5,
        "<h4>Linear CKA</h4>", t6,
        "<h4>Through training, at the checkpoints every seed has (SLaTE: mean over the four layers; k-means: at the layer named)</h4>", t7,
        "<h4>Replication grid: final test error of every network</h4>", t9,
    ])


def definitions():
    return f"""<dl class="rp-dl">
<dt>Random Hierarchy Model</dt><dd>A class label expands into s = {tok('rhm.s')} symbols, each of which expands again, L = {tok('rhm.L')} times, down to $s^L$ input symbols. Every symbol has m = {tok('rhm.m')} productions chosen at random and without ambiguity; two productions of one symbol are synonyms. Here $n_c = v = m = {tok('rhm.nc')}$ and $P_0 = n_c m^L$ = {tok('rhm.P0')}. Sampler and CNN are the authors’ code.</dd>
<dt>Seed</dt><dd>One integer sets the grammar’s production rules, the network’s initialisation, the training and test sample, the order of SGD batches and the probe set; three seeds are three different grammars of the same size, each with its own network.</dd>
<dt>P*</dt><dd>The paper’s sample complexity (Eq. 7): the training-set size at which test error first falls below a tenth of chance error, 0.1 (1 − 1/n<sub>c</sub>). Measured per seed on a grid of P doubling from P₀/16, as the crossing interpolated linearly in log P between the last grid point above and the first below.</dd>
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


VERD = {}


def span(name, keys, what):
    """Smallest and largest of several registered facts (layers × seeds), registered as name.lo / name.hi."""
    vs = [F.v(k) for k in keys]
    reg(f"{name}.lo", min(vs), f"smallest of {what} (this file: {keys[0]} …)")
    reg(f"{name}.hi", max(vs), f"largest of {what} (this file: {keys[0]} …)")
    return min(vs), max(vs)


def lohi(name):
    return rng(name)


def texts():
    """Headings, verdicts, Details and the answer. Written against the numbers; the asserts check the claims they make."""
    n = len(SEEDS)
    allk = lambda pre, d, sites=SK: [f"{pre}.{st}.d{d}.s{s}" for st in sites for s in SEEDS]
    # ---------------- replication
    stops = ", ".join(f"{tok(f'grid.stop.{k}')} by {k}" for k in ("loss", "plateau", "cap") if has(f"grid.stop.{k}"))
    nocross = [g for g in GORDER if F.v(f"g.{g}.ncrossed") < n]
    L4 = "net.L4.P65536"
    l4 = (f"<p><b>L = 4, one seed.</b> One network on an L = 4 grammar (P₀ = {tok(L4 + '.P0')}), trained on "
          f"P = {tok(L4 + '.P')} = {tok(L4 + '.ratio')} P₀ inputs, reaches test error {tok(L4 + '.err')} at step {tok(L4 + '.step')}. "
          f"It saved {tok(L4 + '.saved')} checkpoints, so SLaTE was not run on it.</p>") if has(L4 + ".err") else ""
    others = [g for g in GORDER if g != "v8m8nc8L3"]
    olo, ohi = (f(others, key=lambda g: F.v(f"g.{g}.pgmratio")) for f in (min, max))
    assert all(F.v(f"g.{g}.pgmratio") > F.v("g.v8m8nc8L3.pgmratio") for g in others)
    assert all(F.v(f"g.{g}.rmax") == F.v("g.v8m8nc8L3.rmax") for g in others if GR[g]["L"] == 3)
    VERD["net_h"] = f"Error drops below a tenth of chance at P* ≈ {tok('grid.rmin')}–{tok('grid.rmax')} P₀"
    VERD["net"] = ("mixed", f"P*/P₀ <b>{tok('grid.rmin')}–{tok('grid.rmax')}</b> over {tok('grid.ng')} grammars × {tok('rhm.nseeds')} seeds; "
                            f"log–log slope <b>{tok('grid.slope')}</b>, not 1.")
    VERD["net_more"] = (
        f"<p>{tok('grid.ng')} grammars (v = n<sub>c</sub>; m and L as labelled), each trained at P from P₀/16 doubling up to "
        f"{tok('g.v8m8nc8L3.rmax')} P₀, {tok('rhm.nseeds')} seeds each: {tok('grid.n')} networks. The L = 2 grammar stops at "
        f"{tok('g.v8m8nc8L2.rmax')} P₀: it has only {tok('g.v8m8nc8L2.pmax')} distinct inputs and a fifth are held out for testing. "
        f"Training stops when the loss is below 10⁻³ (“loss”), when the training set is fitted and the loss has stopped "
        f"falling (“plateau”), or at 150 epochs (“cap”): {stops}. "
        + (f"Every grammar and seed crosses 0.1 × chance inside its grid ({tok('grid.ncrossed')} crossings). " if not nocross else
           "Not every seed crosses inside its grid: " + ", ".join(glabel(g) for g in nocross) + ". ")
        + f"A least-squares line through log P* (geometric mean over seeds) against log P₀ has slope {tok('grid.slope')}: P* grows with "
        f"n<sub>c</sub> m<sup>L</sup> over a {tok('grid.p0span')}-fold range of P₀, more slowly than in proportion; the largest grammar "
        f"(L = 3, m = n<sub>c</sub> = 8) crosses at {tok('g.v8m8nc8L3.pgmratio')} P₀, the others at {tok(f'g.{olo}.pgmratio')}–{tok(f'g.{ohi}.pgmratio')} P₀. "
        f"Per-seed values are in All numbers.</p>"
        f"<p>The network analysed in the rest of this page is the L = 3, m = n<sub>c</sub> = 8 grammar at P = {tok('rhm.P')} = {tok('rhm.ratio')} P₀, "
        f"the authors’ CNN at width {tok('rhm.width')}, one layer per level of the tree. Its test error at the end is "
        f"{rng('net.L3.P16384.err')} (seeds {', '.join(SEEDS)}), train error {rng('net.L3.P16384.trainerr')}; all seeds stop at step {tok('end.step')}. "
        f"Two smaller training sets, P = {tok('net.L3.P4096.P')} (P₀) and {tok('net.L3.P512.P')} (P₀/8), fit their training inputs "
        f"(train error {rng('net.L3.P4096.trainerr')} and {rng('net.L3.P512.trainerr')}) with test error {rng('net.L3.P4096.err')} and "
        f"{rng('net.L3.P512.err')}. In the through-training plot, synonyms at depth d stop being distinguished one layer above the layer that "
        f"reads them (depth 2: 1 − S = {rng('end.inv.l1.d2')} at layer 1, {rng('end.inv.l2.d2')} at layer 2).</p>"
        f"<p>Seed: one integer sets the grammar’s production rules, the network’s initialisation, the training and test sample, the order of "
        f"SGD batches and the probe set, so the {tok('rhm.nseeds')} seeds are {tok('rhm.nseeds')} different grammars of the same size.</p>"
        + l4
        + "<p>Not run: sensitivity against P (the paper’s Fig. 6).</p>")
    # ---------------- through training
    for d in range(3):
        span(f"tend.sl.d{d}", [f"t.s{s}.{LAST}.sl.d{d}" for s in SEEDS], f"the default clusters' score at depth {d}, last step, over seeds")
    drop_all = F.v("peak.d2.drop.lo") > .1 and F.v("peak.d2.step.hi") < LAST
    VERD["time_h"] = ("Recovery rises as test error falls; depth 2 then drops" if drop_all else
                      "Recovery rises as test error falls")
    VERD["time"] = ("mixed", f"End, {n} seeds: class <b>{rng('end.slm.d0')}</b>, depth 1 <b>{rng('end.slm.d1')}</b>, depth 2 "
                             f"<b>{rng('end.slm.d2')}</b>, down from <b>{rng('peak.d2')}</b> mid-training.")
    VERD["time_more"] = (
        f"<p>SLaTE is run with the default settings (15-NN graph, t = t*, K = 24 eigenvectors, k = 32 clusters over all layers together) at "
        f"{tok('rhm.nsteps.s0')} saved steps of seed 0 and {', '.join(tok(f'rhm.nsteps.s{s}') for s in SEEDS[1:])} of seeds {', '.join(SEEDS[1:])}; "
        f"the thick line joins the means at the {tok('rhm.ncommon')} steps every seed has. The left plot averages the score over the four layers, "
        f"which at the end agree to within {rng('end.slspread.d0')} (class), {rng('end.slspread.d1')} (depth 1) and {rng('end.slspread.d2')} (depth 2). "
        f"The right plot gives k-means the planted number of groups and shows each level at the layer where it ends highest; SLaTE is not given "
        f"the planted count. The shaded band runs from the earliest step with test error above {tok('fall.hi')} (steps "
        f"{', '.join(tok(f'fall.start.s{s}') for s in SEEDS)}) to the latest first step below {tok('fall.lo')} ({', '.join(tok(f'fall.end.s{s}') for s in SEEDS)}). "
        f"The depth-2 score peaks at step {', '.join(tok(f'peak.d2.step.s{s}') for s in SEEDS)} (seeds {', '.join(SEEDS)}) at "
        f"{', '.join(tok(f'peak.d2.s{s}') for s in SEEDS)}, and falls by {rng('peak.d2.drop')} by the end. With k = 32 clusters and "
        f"{tok('probe.g.d1')} depth-1 groups, as many as there are depth-1 groups, depth 1 rises while depth 2 falls; the Cluster panel below varies k. "
        f"Untrained network: {rng('t.0.sl.d0')}, {rng('t.0.sl.d1')}, {rng('t.0.sl.d2')} for the three levels.</p>")
    # ---------------- coupling
    for d in range(3):
        span(f"def.all.d{d}", allk("set.def", d), f"the default clusters' score at depth {d} over layers and seeds")
    span("c01.l1.d1", [f"set.c01.l1.d1.s{s}" for s in SEEDS], "depth 1 at layer 1, t = 0.1 t*, over seeds")
    span("c01.lg.d1", [f"set.c01.lg.d1.s{s}" for s in SEEDS], "depth 1 at the logits, t = 0.1 t*, over seeds")
    span("c10.all.d1", allk("set.c10", 1), "depth 1 at t = 10 t*, over layers and seeds")
    # within each seed the four layers agree (spread over layers, not over seeds)
    flat = max(F.v(f"end.slspread.d{d}.hi") for d in range(3)) < .05
    VERD["couple_h"] = ("With 15-NN at t ≥ t*, all layers share one clustering" if flat else
                        "Weaker coupling separates the layers; at t* they differ less")
    VERD["couple"] = ("mixed", f"Depth 1 at t*: <b>{lohi('def.all.d1')}</b> at every layer and seed. At 0.1&nbsp;t*: <b>{lohi('c01.l1.d1')}</b> "
                               f"at layer 1, <b>{lohi('c01.lg.d1')}</b> at the logits.")
    churn = lambda k: ", ".join(rng(f"set.{k}.churn.{st}") for st in SK[:3])
    VERD["couple_more"] = (
        f"<p>t* is the default coupling ({rng('set.def.tstar')} over seeds). Fraction of probe inputs whose cluster differs between adjacent "
        f"layers (layer 1→2, 2→3, 3→logits): {churn('def')} at t*; {churn('c01')} at 0.1 t*; {churn('c10')} at 10 t*. At weak coupling fewer of "
        f"the 32 clusters fall on each layer ({', '.join(rng(f'set.c01.ncl.{st}') for st in SK)} at 0.1 t*, layer 1 to logits; "
        f"{', '.join(rng(f'set.def.ncl.{st}') for st in SK)} at t*), so the comparison with k-means at k = 32 is not at an equal number of clusters "
        f"per layer. “Every layer the same” holds for the main probe set with the 15-NN graph; with other graphs and probe sets it does not "
        f"(Graph panel below). Ranges are over seeds; depth 2 and every coupling are in All numbers.</p>")
    # ---------------- K and k
    best = max(((K, k) for K in KS for k in KGRID), key=lambda c: F.v(f"kk.K{c[0]}.k{c[1]}.d2"))
    regi("kk.best.K", best[0], "K of the highest depth-2 score (mean over layers and seeds) in the K × k grid")
    regi("kk.best.k", best[1], "k of the highest depth-2 score (mean over layers and seeds) in the K × k grid")
    hi2 = F.v(f"kk.K{best[0]}.k{best[1]}.d2")
    reg("kk.near", .1, "margin below the best depth-2 score that counts as near it (a choice of this page)", 1)
    near = [(K, k) for K in KS for k in KGRID if F.v(f"kk.K{K}.k{k}.d2") >= hi2 - .1]
    nK, nk = min(K for K, _ in near), min(k for _, k in near)
    regi("kk.need.K", nK, "smallest K among the K × k cells whose depth-2 score is within kk.near of the best")
    regi("kk.need.k", nk, "smallest k among the K × k cells whose depth-2 score is within kk.near of the best")
    needs = nK > 24 and nk > 32
    VERD["k_h"] = (f"Depth 2 needs k ≥ {tok('kk.need.k')} clusters and K ≥ {tok('kk.need.K')} eigenvectors" if needs else
                   "The finest level needs more clusters and more eigenvectors")
    VERD["k"] = ("mixed", f"Depth 2: <b>{rng('kk.K24.k32.d2')}</b> at K&nbsp;=&nbsp;24, k&nbsp;=&nbsp;32; <b>{rng(f'kk.K{best[0]}.k{best[1]}.d2')}</b> at "
                          f"K&nbsp;=&nbsp;{tok('kk.best.K')}, k&nbsp;=&nbsp;{tok('kk.best.k')}; ranges over seeds.")
    VERD["k_more"] = (
        f"<p>k-means is run once on all (input, layer) pairs, so k clusters are shared by the four layers. Values are means over layers and seeds. "
        f"The depth-2 score is within {tok('kk.near')} of its best ({tok(f'kk.K{best[0]}.k{best[1]}.d2')}) at "
        + ", ".join(f"K = {K}, k = {k}" for K, k in near)
        + f", and nowhere else in the grid of K ∈ {{8, 24, 64, 192}} and k ∈ {{8, …, 256}}. Class is highest at k = "
        f"{', '.join(tok(f'kk.K24.d0.argk.s{s}') for s in SEEDS)} (seeds {', '.join(SEEDS)}) at K = 24, not at {tok('probe.g.d0')}. "
        f"At K = 24 the layers agree; with more eigenvectors they do not: depth 2 at K = 64, k = 128 is "
        f"{', '.join(tok(f'kk.K64.k128.{st}.d2') for st in SK)} from layer 1 to the logits, and at K = 192, k = 128 "
        f"{', '.join(tok(f'kk.K192.k128.{st}.d2') for st in SK)}. The full grid with ranges over seeds is in All numbers.</p>")
    # ---------------- graph, sites, probe set
    VERD["choices_h"] = "Neighbourhood size, the logits and the probe set change the layer pattern"
    VERD["choices"] = ("mixed", f"Depth 2 at layer 3: default <b>{rng('set.def.l3.d2')}</b>, 30-NN <b>{rng('set.knn30.l3.d2')}</b>, without logits "
                                f"<b>{rng('set.nologits.l3.d2')}</b>; control {rng('set.permt.l3.d2')}.")
    VERD["choices_more"] = (
        f"<p>Graph, scale and site changes have {tok('set.knn30.n')} seeds; ranges are over seeds. Wider graphs (30-NN, 60-NN, Gaussian) give "
        f"different clusters at different layers at their own t*, and lose depth 2 at layer 3 and the logits ({rng('set.knn30.l3.d2')} and "
        f"{rng('set.knn30.lg.d2')} for 30-NN). Leaving out the logits raises depth 2 at layers 1–3 to {rng('set.nologits.l1.d2')}, "
        f"{rng('set.nologits.l2.d2')}, {rng('set.nologits.l3.d2')} and lowers class to {rng('set.nologits.l1.d0')}, {rng('set.nologits.l2.d0')}, "
        f"{rng('set.nologits.l3.d0')}.</p>"
        f"<p>Probe sets, <b>one seed</b> (seed {tok('probe.seed')}): reshuffling the main probe’s inputs (ties among neighbours are broken by order; "
        f"{rng('probe.ties')} of inputs have a tie at the input layer) changes the default scores by at most a few hundredths. On the other probe "
        f"sets the default clusters differ between layers (8 × 8 × 4: depth 2 {', '.join(tok(f'probe.n8804.end.sl.{st}.d2') for st in SK)}; "
        f"random probe: depth 1 {', '.join(tok(f'probe.iid.end.sl.{st}.d1') for st in SK)}, layer 1 to logits). On the 2 × 2 × 64 probe "
        f"{tok('probe.n2264.failed')} settings failed (the two Gaussian graphs: a site without a spectral scale, and a disconnected walk). "
        f"The control keeps each layer’s graph and destroys the correspondence between layers; it is solved at the default’s t.</p>")
    # ---------------- CKA
    peak = lambda pre, d, sites: {s: max(sites, key=lambda st: F.v(f"{pre}.{st}.d{d}.s{s}")) for s in SEEDS}
    pa = {d: peak("cka.act", d, ["in"] + SK) for d in range(3)}
    p192 = peak("cka.sl192", 2, SK)
    place = all(pa[2][s] == "l2" and pa[1][s] == "l3" and pa[0][s] == "lg" for s in SEEDS)
    VERD["cka_h"] = ("Activation CKA places each level at a layer; default SLaTE coordinates don’t" if place else
                     "Activation CKA and SLaTE coordinates place the levels differently")
    VERD["cka"] = ("mixed", f"Depth-2 CKA peaks at layer 2: activations <b>{rng('cka.act.l2.d2')}</b>, K&nbsp;=&nbsp;192 "
                            f"<b>{rng('cka.sl192.l2.d2')}</b>; K&nbsp;=&nbsp;24 is at its ceiling from layer 2.")
    VERD["cka_more"] = (
        f"<p>Peak layer per seed (seeds {', '.join(SEEDS)}), activations: depth 2 at {', '.join(SN[pa[2][s]] for s in SEEDS)}; depth 1 at "
        f"{', '.join(SN[pa[1][s]] for s in SEEDS)}; class at {', '.join(SN[pa[0][s]] for s in SEEDS)}. SLaTE coordinates at K = 192, depth 2: "
        f"{', '.join(SN[p192[s]] for s in SEEDS)}.</p>"
        f"<p>The planted indicator matrix of a level has one column per group. Linear CKA of K coordinates with G balanced groups cannot exceed "
        f"√(K / (G − 1)): {tok('cka.ceil.d1')} for depth 1 and {tok('cka.ceil.d2')} for depth 2 at K = 24, so the depth-2 line "
        f"({', '.join(rng(f'cka.sl24.{st}.d2') for st in SK)} from layer 1 to the logits) is at its ceiling from layer 2 on and cannot show a peak there. "
        f"With K = 192 it is {', '.join(rng(f'cka.sl192.{st}.d2') for st in SK)}. k-means on activations places the levels the same way as "
        f"activation CKA (summary figure). Values with the parent’s mean removed are in All numbers.</p>")
    # ---------------- claims the text makes
    assert flat and needs and drop_all and place, (flat, needs, drop_all, place)
    for s in SEEDS:   # K = 24 depth-2 CKA at its ceiling from layer 2 on, below it at layer 1
        assert all(F.v(f"cka.sl24.{st}.d2.s{s}") >= F.v("cka.ceil.d2") - .01 for st in SK[1:]), s
        assert pa[2][s] == "l2" and p192[s] == "l2", s
    assert F.v("set.knn30.l3.d2.hi") < F.v("set.def.l3.d2.lo") and F.v("set.nologits.l3.d2.lo") > F.v("set.def.l3.d2.hi")
    assert F.v("c01.l1.d1.hi") < F.v("c01.lg.d1.lo")
    for s in SEEDS:   # depth 1 rises while depth 2 falls after its peak
        pk = round(F.v(f"peak.d2.step.s{s}"))
        assert F.v(f"t.s{s}.{pk}.sl.d1") + .1 < F.v(f"t.s{s}.{LAST}.sl.d1"), s
    # ---------------- answer and card
    VERD["answer"] = ANSWER()
    VERD["card_numbers"] = [
        f"default SLaTE clusters at the end of training, within-parent AMI, mean of {tok('rhm.nseeds')} seeds: class {tok('end.slm.d0')}, depth 1 {tok('end.slm.d1')}, depth 2 {tok('end.slm.d2')}",
        f"k-means on activations: depth 2 {tok('end.act.l2.d2')} at layer 2, depth 1 {tok('end.act.l3.d1')} at layer 3, class {tok('end.act.lg.d0')} at the logits",
        f"at a tenth of the default coupling, depth 1 goes from {tok('set.c01.l1.d1')} at layer 1 to {tok('set.c01.lg.d1')} at the logits",
        f"P* = {tok('grid.rmin')}–{tok('grid.rmax')} P₀ over {tok('grid.ng')} grammars and {tok('rhm.nseeds')} seeds; test error {tok('net.L3.P16384.err')} at P = 4 P₀",
    ]


def ANSWER():
    return (f"<strong>All {tok('rhm.nseeds')} seeds: SLaTE recovers planted groups once learned (depth 2 only with more clusters), "
            f"but at default coupling not which layer forms them.</strong>")


def card():
    c = {"answer": re.sub(r"<[^>]+>", "", VERD["answer"]),
         "numbers": VERD["card_numbers"],
         "figure": fig_card()}
    return {"card": c, "pins": {str(SRC.relative_to(ROOT)): hashlib.sha256(SRC.read_bytes()).hexdigest()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    data_facts()
    texts()
    page = rep.report(ENTRY, TITLE, VERD["answer"], [rep.GRAPH, rep.COUPLE, rep.CLUSTER, rep.COMPARE], summary(), panels(), numbers(), definitions(),
                      links(), PRE)
    cardj = json.dumps(card(), indent=1, ensure_ascii=False) + "\n"
    used = F.tokens_ok(page + cardj)
    words = rep.visible_words(page)
    for problem in rep.check_limits(page):
        print("LIMIT:", problem, file=sys.stderr)
    ok_ = all([rep.write_or_check(PAGE, page, a.check), rep.write_or_check(OUT_FACTS, F.dumps(), a.check),
               rep.write_or_check(OUT_CARD, cardj, a.check)])
    print(f"{len(F.out)} facts, {len(used)} used on the page; {words} visible words outside figures")
    if not ok_:
        sys.exit("out of date")


if __name__ == "__main__":
    main()
