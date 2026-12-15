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
SRC2 = ROOT / "rhm/results/fcn_page.json"           # the fully-connected network: `rhm/aggregate.py fcn`
SRCN = "main_page.json"                             # source label of the facts being registered (fcn_facts switches it)

D = json.loads(SRC.read_text())
D2 = json.loads(SRC2.read_text())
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
FSK = ["l1", "l2", "l3", "l4", "l5", "l6", "lg"]               # the fully-connected network's sites
SN = {"in": "input", "lg": "logits", **{f"l{i}": f"layer {i}" for i in range(1, 7)}}
LN = ["class", "depth 1", "depth 2"]                            # planted levels, depth 0, 1, 2
LAYC = {"l1": "var(--x-set-in32)", "l2": "var(--x-set-c100c)", "l3": "var(--x-set-c100)", "lg": "var(--fg)"}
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


def _fcn_end():
    """Fully-connected network, end of training per seed: the analysed step that equals the run's last training step
    (seed 0's time axis in `end`, seeds 1 and 2 in `finals`).  {seed: (run, part, source path)}"""
    out = {}
    for name, r in D2["runs"].items():
        s, last = str(r["cfg"]["seed"]), r["curve"][-1]["step"]
        if s in D2["end"] and D2["end"][s]["step"] == last:
            out[s] = (name, D2["end"][s], f"end.{s}")
        elif name in D2["finals"] and D2["finals"][name]["step"] == last:
            out[s] = (name, D2["finals"][name], f"finals.{name}")
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


FEND = _fcn_end()
FSEEDS = list(FEND)

mean = lambda xs: sum(xs) / len(xs)
tsc = lambda t, n: 4 * t * math.sin(math.pi / (2 * n)) ** 2       # t* rescaled by path length: the cheapest layer-only mode's cost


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
            regs(f"set.{key}.tsc", {s: tsc(v, len(sites)) for s, v in ts.items()},
                 f"4 t* sin²(π / 2n) with t* = end.{{s}}.slate.{tag}.tstar and n = {len(sites)} sites: the cost of the cheapest layer-only mode at t*")
        if key in ("def", "c01"):
            regs(f"set.{key}.nt", {s: E[s]["slate"][tag]["n_temporal"] for s in have},
                 f"end.{{s}}.slate.{tag}.n_temporal: layer-constant modes kept beside the K = 24 within-layer ones", integer=True)
    reg("cap.c32", 2 * math.log(8) / (math.log(8) + math.log(32)),
        "2 log 8 / (log 8 + log 32): AMI of 32 equal clusters nested exactly in 8 equal classes (the chance term is negligible at "
        "n = 4416; checked with sklearn: 0.748)")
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
    for K, k in ((64, 128), (192, 128), (24, 128), (64, 64), (24, 32), (24, 256)):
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
        for d in range(3):
            regs(f"fin.P{P}.av.d{d}", {s: D["avg"][n][str(D["finals"][n]["step"])]["all"]["pairs"][HEAD][d] for s, n in by.items()},
                 f"avg.<P = {P}, seed {{s}}>.<last step>.all.pairs.{HEAD}[{d}]")
    grid_facts()
    avg_facts()
    fcn_facts()


AVK = {"k32": HEAD, "k128": "K64_k128"}        # readouts of the averaged operator on the page: page key -> 'K<K>_k<k>'


def avg_block(A, kk, sites, src, where):
    """[all, pair 0, pair 1, ...] rows of one averaged-operator part; checks the pairs are the adjacent default sites."""
    assert A["all"]["sites"] == list(range(len(sites))), (where, A["all"]["sites"])
    assert [w["sites"] for w in A["win2"]] == [[i, i + 1] for i in range(len(sites) - 1)], where
    return [A["all"]["pairs"][kk]] + [w["pairs"][kk] for w in A["win2"]]


def avg_facts():
    """The averaged operator (mean over layers of the 15-NN random walks, then its eigenvectors and k-means) on the CNN:
    all four sites at once ('all') and each adjacent pair ('w<i>' = sites i, i + 1), at the end and through training."""
    AV = D["avg"]
    for rk, kk in AVK.items():
        regms(f"av.{rk}", {s: avg_block(AV[RUN[s]][str(LAST)], kk, SK, "", s) for s in SEEDS},
              f"avg.<time run of seed {{s}}>.{LAST}.[all, win2[0], win2[1], win2[2]].pairs.{kk}", ["all", "w0", "w1", "w2"])
    for s in SEEDS:
        for st in TM[s]["steps"]:
            for d in range(3):
                reg(f"t.s{s}.{st}.av.d{d}", AV[RUN[s]][str(st)]["all"]["pairs"][HEAD][d], f"avg.<time run of seed {s}>.{st}.all.pairs.{HEAD}[{d}]")
    for st in COMMON:
        for d in range(3):
            regs(f"t.{st}.av.d{d}", {s: F.v(f"t.s{s}.{st}.av.d{d}") for s in SEEDS}, f"t.s{{s}}.{st}.av.d{d} (this file)")
    reg("band.thr", .5, "invariance 1 − S above which a layer counts as merging a level's synonyms (a choice of this page, not a result)", 1)
    pk = {s: max(TM[s]["steps"], key=lambda st: F.v(f"t.s{s}.{st}.av.d2")) for s in SEEDS}
    regs("avpeak.d2.drop", {s: F.v(f"t.s{s}.{pk[s]}.av.d2") - F.v(f"t.s{s}.{LAST}.av.d2") for s in SEEDS},
         "highest depth-2 score of the averaged operator (all sites) through training minus its score at the last step, seed {s}")


def fcn_facts():
    """The fully-connected network (the paper's untailored architecture), from fcn_page.json."""
    global SRCN
    SRCN = "fcn_page.json"
    src = lambda what: f"<end of training, seed {{s}}: end.<seed> or finals.<run>>.{what}"
    run0 = D2["runs"][FEND[FSEEDS[0]][0]]
    for k in ("depth", "width"):
        regi(f"f.{k}", run0["cfg"][k], f"runs.<fully connected>.cfg.{k}")
    regi("f.P", run0["P"], "runs.<fully connected>.P")
    reg("f.ratio", run0["P"] / run0["P0"], "runs.<fully connected>.P / P0", 0)
    regi("f.n", len(FSEEDS), "seeds of the fully-connected network analysed at their last training step")
    regi("f.nruns", len(D2["runs"]), "runs: fully-connected networks trained")
    regi("f.nsites", len(FEND[FSEEDS[0]][1]["slate"][MAIN]["site_index"]), f"<end>.slate.{MAIN}.site_index: sites SLaTE is run on (hidden layers and logits)")
    regi("f.L", run0["cfg"]["L"], "runs.<fully connected>.cfg.L")
    regi("f.m", run0["cfg"]["m"], "runs.<fully connected>.cfg.m")
    for s, (name, part, _) in FEND.items():
        assert D2["runs"][name]["cfg"]["depth"] == run0["cfg"]["depth"] and part["step"] == D2["runs"][name]["curve"][-1]["step"]
    regs("f.err", {s: D2["runs"][n]["curve"][-1]["test_err"] for s, (n, _, _) in FEND.items()}, "runs.<run of seed {s}>.curve[-1].test_err")
    regs("f.step", {s: D2["runs"][n]["curve"][-1]["step"] for s, (n, _, _) in FEND.items()}, "runs.<run of seed {s}>.curve[-1].step", integer=True)
    for i, st in enumerate(["in"] + FSK):
        for d in range(3):
            regs(f"f.inv.{st}.d{d}", {s: 1 - D2["runs"][n]["curve"][-1]["sens"][i][d] for s, (n, _, _) in FEND.items()},
                 f"runs.<run of seed {{s}}>.curve[-1].sens[{i}][{d}], as 1 − S")
    P = {s: p for s, (_, p, _) in FEND.items()}
    regms("f.act", {s: p["base"]["act"] for s, p in P.items()}, src("base.act"), ["in"] + FSK)
    regms("f.actk32", {s: p["base"]["act_k"]["k32"] for s, p in P.items()}, src("base.act_k.k32"), ["in"] + FSK)
    for key in ("def", "c01", "c10"):
        tag = SETS[key][0]
        assert all(p["slate"][tag]["site_index"] == list(range(1, len(FSK) + 1)) for p in P.values())
        regms(f"f.set.{key}", {s: p["slate"][tag]["pairs"][HEAD]["child"] for s, p in P.items()}, src(f"slate.{tag}.pairs.{HEAD}.child"), FSK)
        regs(f"f.set.{key}.tstar", {s: p["slate"][tag]["tstar"] for s, p in P.items()}, src(f"slate.{tag}.tstar"))
        regs(f"f.set.{key}.tsc", {s: tsc(p["slate"][tag]["tstar"], len(FSK)) for s, p in P.items()},
             f"4 t* sin²(π / 2n), n = {len(FSK)} sites, t* = " + src(f"slate.{tag}.tstar"))
        regs(f"f.set.{key}.nt", {s: p["slate"][tag]["n_temporal"] for s, p in P.items()}, src(f"slate.{tag}.n_temporal"), integer=True)
    for i, st in enumerate(FSK):
        regs(f"f.set.def.ncl.{st}", {s: p["slate"][MAIN]["pairs"][HEAD]["ncl"][i] for s, p in P.items()}, src(f"slate.{MAIN}.pairs.{HEAD}.ncl[{i}]"), integer=True)
    regms("f.set.big", {s: p["slate"][MAIN]["pairs"]["K64_k128"]["child"] for s, p in P.items()}, src(f"slate.{MAIN}.pairs.K64_k128.child"), FSK)
    for key in ("def", "big"):
        for d in range(3):
            regs(f"f.set.{key}.m.d{d}", {s: mean([F.v(f"f.set.{key}.{st}.d{d}.s{s}") for st in FSK]) for s in FSEEDS},
                 f"f.set.{key}.<site>.d{d}.s{{s}} (this file), mean over the seven sites")
    for rk, kk in AVK.items():
        regms(f"f.av.{rk}", {s: avg_block(D2["avg"][n][str(p["step"])], kk, FSK, "", s) for s, (n, p, _) in FEND.items()},
              f"avg.<run of seed {{s}}>.<last step>.[all, win2[0..5]].pairs.{kk}", ["all"] + [f"w{i}" for i in range(len(FSK) - 1)])
    # pilot: test error against P, one network per P
    pl = D2["pilot"]
    reg("fp.chance", pl["chance"], "pilot.chance = 1 − 1/n_c", 3)
    reg("fp.thr", pl["thr"], "pilot.thr = 0.1 × chance", 4)
    regi("fp.n", len({r["seed"] for r in pl["rows"]}), "pilot.rows: seeds")
    regi("fp.P0", pl["rows"][0]["P0"], "pilot.rows[0].P0 = n_c m^L")
    for r in pl["rows"]:
        regs(f"fp.P{r['P']}.err", {str(r["seed"]): r["err"]}, f"pilot.rows[P = {r['P']}, seed {{s}}].err")
        regs(f"fp.P{r['P']}.rel", {str(r["seed"]): r["err"] / pl["chance"]}, f"pilot.rows[P = {r['P']}, seed {{s}}].err / chance")
        reg(f"fp.P{r['P']}.ratio", r["P"] / r["P0"], f"pilot.rows[P = {r['P']}].P / P0", 0)
    cr = {s: v["value"] for s, v in pl["pstar"].items() if v["status"] == "crossed"}
    assert cr, pl["pstar"]
    regs("fp.pstar", cr, "pilot.pstar.{s}.value (linear in log P between grid points)", integer=True)
    regs("fp.pratio", {s: v / pl["rows"][0]["P0"] for s, v in cr.items()}, "pilot.pstar.{s}.value / P0", 1)
    SRCN = "main_page.json"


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
    fitg = [g for g in GR if GR[g]["pstar_gmean"]]

    def lsq(gs):
        xs, ys = [math.log(GR[g]["P0"]) for g in gs], [math.log(GR[g]["pstar_gmean"]) for g in gs]
        mx, my = mean(xs), mean(ys)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        return b, my - b * mx
    b, a = lsq(fitg)
    assert abs(b - GFIT["slope"]) < 1e-9, (b, GFIT["slope"])
    reg("grid.icpt", a, "intercept of that least-squares line, natural log of P* at P0 = 1 (this file, from grid.grammars.*.pstar_gmean)")
    big = max(fitg, key=lambda g: GR[g]["P0"])
    reg("grid.slope.nobig", lsq([g for g in fitg if g != big])[0],
        f"least-squares slope of log P* on log P0 over the grammars other than the largest ({big}) (this file)")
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


def lay_cols(sites):
    """Grid columns, one per layer: (position in cell widths, site key, column label, name)."""
    return [(i, st, "logits" if st == "lg" else st[1:], SN[st]) for i, st in enumerate(sites)]


def pair_cols(sites):
    """Grid columns of the averaged operator: one per adjacent pair of layers, centred between the two layers' columns,
    then 'all' (every layer at once) after a gap."""
    lab = lambda st: "logits" if st == "lg" else st[1:]
    return ([(i + .5, f"w{i}", f"{lab(a)}–{lab(b)}", f"{SN[a]} with {SN[b]}") for i, (a, b) in enumerate(zip(sites, sites[1:]))]
            + [(len(sites) - .35, "all", "all", "all layers at once")])


def grid(x, y, title, subt, prefix, colour, cw=54, ch=34, rowlab=True, collab=True, cols=None, seeds=None):
    """A layer × planted-level grid of one statistic: the mean over seeds, and under it the range over seeds."""
    cols, seeds = cols or lay_cols(SK), seeds or SEEDS
    b = [T(x, y, title, "xch-label"), T(x, y + 14, subt, "xch-end")]
    gy = y + 22
    for d in range(3):
        if rowlab:
            b.append(T(x - 7, gy + d * ch + ch / 2 + 3, LN[d], "xch-end", "end", FG + ";font-weight:650"))
        for pos, s, _, name in cols:
            key, cx = f"{prefix}.{s}.d{d}", x + pos * cw
            op = .05 + .62 * min(max(F.v(key), 0), 1)
            per = ", ".join(F.t(f"{key}.s{q}") for q in seeds)
            b.append(f'<rect x="{f1(cx)}" y="{f1(gy + d * ch)}" width="{cw - 2}" height="{ch - 2}" rx="3" style="fill:{colour};fill-opacity:{op:.2f}">'
                     f"<title>{LN[d]}, {name}: mean {F.t(key)}; seeds {per}</title></rect>")
            b.append(T(cx + (cw - 2) / 2, gy + d * ch + 15, F.t(key), "xch-end", "middle", FG + ";font-weight:650"))
            if len(seeds) > 1:
                b.append(T(cx + (cw - 2) / 2, gy + d * ch + 27, srng(key), "xch-tick", "middle", "font-size:9px;fill:var(--fg);opacity:.8"))
    if collab:
        for pos, _, lab, _ in cols:
            b.append(T(x + pos * cw + (cw - 2) / 2, gy + 3 * ch + 11, lab, "xch-tick", "middle"))
    return b


GRIDS = [("network: invariance 1 − S", "to synonyms inside the group", "end.inv", "var(--fg)", None),
         ("k-means on activations", "within-parent AMI · k = planted", "end.act", "var(--accent)", None),
         ("SLaTE clusters, default", "within-parent AMI · t = t*", "set.def", "var(--accent)", None),
         ("averaged graph Laplacian", "adjacent layer pairs; all · K = 24, k = 32", "av.k32", "var(--x-set-anim)", pair_cols(SK))]
FGRIDS = [(*g[:2], "f." + g[2].replace("end.", ""), g[3], pair_cols(FSK) if g[4] else None) for g in GRIDS]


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


def grid_label(grids, sites, seeds):
    out = []
    for title, _, prefix, _, cols in grids:
        cols = cols or lay_cols(sites)
        out.append(f"{title}: " + "; ".join(f"{LN[d]} " + ", ".join(f"{F.t(f'{prefix}.{k}.d{d}')} ({nm})" for _, k, _, nm in cols)
                                            for d in range(3)) + ".")
    return f"mean over {len(seeds)} seeds. " + " ".join(out)


LAYCAP = "layer ℓ: hidden layers {}, then the logits"
PAIRCAP = "adjacent pairs of layers, then all at once"


def scroll(svg_html, w=460):
    """A grid figure that keeps a readable size on a phone: the kit's table wrapper scrolls it sideways below `w` px."""
    return f'<div class="x-tablewrap"><div style="min-width:{w}px">{svg_html}</div></div>'


def fig_grids():
    """The CNN: four grids, two by two; the network's invariance above SLaTE (left), k-means above the averaged operator (right)."""
    cw = 54
    W, b = 290 + int(4.65 * cw) + 6, []
    x = [60, 290]
    gh = 3 * 34 + 52
    order = [GRIDS[0], GRIDS[1], GRIDS[2], GRIDS[3]]                     # row-major: inv | k-means ; SLaTE | averaged
    for g, (title, subt, prefix, colour, cols) in enumerate(order):
        b += grid(x[g % 2], 12 + (g // 2) * gh, title, subt, prefix, colour, cw=cw, rowlab=g % 2 == 0, cols=cols)
    b.append(T(60 + 2 * cw - 1, 12 + 2 * gh + 6, LAYCAP.format("1–3"), "xch-axis", "middle"))
    b.append(T(290 + 2.3 * cw, 12 + 2 * gh + 6, PAIRCAP, "xch-axis", "middle"))
    label = "CNN, four grids of layer by planted level at the end of training, " + grid_label(GRIDS, SK, SEEDS)
    return scroll(rep.svg(W, 12 + 2 * gh + 12, label, 620, b))


def fig_fgrids(half):
    """The fully-connected network: two grids stacked; half 0 = the network's invariance above SLaTE, half 1 = k-means above
    the averaged operator, so each column reads like the CNN's."""
    cw, x = 52, 60
    gs = [FGRIDS[0], FGRIDS[2]] if half == 0 else [FGRIDS[1], FGRIDS[3]]
    W0 = x + len(FSK) * cw + 6
    W = W0 if half == 0 else round(1.25 * W0)                             # the row is 1fr : 1.25fr, so text sizes match
    x += (W - W0 - int(.65 * cw * half)) // 2
    gh = 3 * 34 + 68                                                  # room for a caption under the upper grid
    b = []
    for g, (title, subt, prefix, colour, cols) in enumerate(gs):
        b += grid(x, 12 + g * gh, title, subt, prefix, colour, cw=cw, cols=cols or lay_cols(FSK), seeds=FSEEDS)
        if g == 0:                                                     # a caption under each grid: the halves line up
            b.append(T(x + len(FSK) * cw / 2, 12 + gh - 17, LAYCAP.format("1–6"), "xch-axis", "middle"))
    b.append(T(x + len(FSK) * cw / 2 + (.3 * cw if half else 0), 12 + 2 * gh - 17, PAIRCAP if half else LAYCAP.format("1–6"), "xch-axis", "middle"))
    label = "Fully connected network, grids of layer by planted level at the end of training, " + grid_label(gs, FSK, FSEEDS)
    return scroll(rep.svg(W, 12 + 2 * gh - 10, label, 620, b))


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
    FPS = [r["P"] for r in D2["pilot"]["rows"]]
    ser.append({"pts": [(P / F.v("fp.P0"), F.v(f"fp.P{P}.rel")) for P in FPS], "colour": GCOL["v8m8nc8L3"], "width": 1.8, "dash": "5 3",
                "dots": True, "title": "fully connected, 6 layers, one seed"})

    def under(X, Y):
        out = [dot(X(x), Y(F.v(f"{k}.s{s}")), c, 2.1, .7, f"seed {s}: {F.t(f'{k}.s{s}')}") for x, k, c in dots for s in SEEDS if has(f"{k}.s{s}")]
        xa, y0, dy = X(6), Y(.95), 13.5                                 # legend in the empty upper right
        for j, g in enumerate(GORDER):
            y = y0 + j * dy
            out.append(L(xa, y - 4, xa + 14, y - 4, f"stroke:{GCOL.get(g, 'var(--fg)')};stroke-width:2.4"))
            out.append(T(xa + 18, y, glabel(g), "xch-end", "start", f"fill:{GCOL.get(g, 'var(--fg)')};font-weight:650"))
        y = y0 + len(GORDER) * dy
        out.append(L(xa, y - 4, xa + 14, y - 4, f"stroke:{GCOL['v8m8nc8L3']};stroke-width:1.8;stroke-dasharray:5 3"))
        for j, w in enumerate(("fully connected,", "one seed")):          # two lines: one is wider than the plot's margin
            out.append(T(xa + 18, y + j * dy, w, "xch-end", "start", f"fill:{GCOL['v8m8nc8L3']};font-weight:650"))
        return out
    lo, hi = 1 / 16, 64
    xax = ax_log2(lo, hi, [1 / 16, 1 / 4, 1, 4, 16, 64], f"P / P₀, with P₀ = n{sub('c')} m{sup('L')} (log scale)",
                  lambda v: {1 / 16: "1/16", 1 / 4: "1/4"}.get(v, f"{v:g}"))
    yax = {"lo": 0, "hi": 1.08, "ticks": [0, .25, .5, .75, 1], "label": "test error ε / chance error (1 − 1/n" + sub("c") + ")",
           "sub": f"v = n{sub('c')} in every grammar"}
    label = ("Line chart: test error divided by chance error against P over P zero, one line per grammar, mean of the seeds. "
             + "; ".join(f"{glabel(g).replace(sub('c'), '_c')}: " + ", ".join(f"{F.t(f'g.{g}.P{P}.rel')} at {P / GR[g]['P0']:g}" for P in GR[g]["Ps"]) for g in GORDER)
             + "; fully connected network, one seed, dashed: " + ", ".join(f"{F.t(f'fp.P{P}.rel')} at {P / F.v('fp.P0'):g}" for P in FPS)
             + ". References: chance at 1, the paper's threshold at 0.1.")
    return rep.lineplot(ser, xax, yax, label=label, W=W, Ht=Ht, right=16, under=under,
                        hrefs=[(1, "chance", {"dy": -5}), (.1, "0.1 × chance: defines P*", {"dy": -5})])


def fig_pstar(W=352, Ht=300):
    lo, hi = 2 ** 7.5, 2 ** 12.5
    ylo, yhi = 2 ** 9.3, 2 ** 15.3
    xax = ax_log2(lo, hi, [256, 512, 1024, 2048, 4096], f"P₀ = n{sub('c')} m{sup('L')} (log scale)")
    yax = {"lo": 0, "hi": 1, "ticks": [], "label": "P*: training set size at which ε < 0.1 × chance",
           "sub": "log scale · small dot = one seed · ring = geometric mean"}
    ly = lambda v: (math.log2(v) - math.log2(ylo)) / (math.log2(yhi) - math.log2(ylo))
    yt = [1024, 4096, 16384]
    pts = [{"x": F.v("fp.P0"), "y": ly(F.v("fp.pstar")), "colour": GCOL["v8m8nc8L3"], "r": 4.2, "label": [f"fully connected,", f"one seed: {F.t('fp.pratio')} P₀"],
            "dx": -8, "dy": -9, "anchor": "end", "title": f"fully connected, 6 layers, seed {', '.join(D2['pilot']['pstar'])}: P* = {F.t('fp.pstar')}"}]
    place = {"v8m8nc8L2": (8, 12, "start"), "v8m4nc8L3": (-8, 4, "end")}      # the two grammars at P0 = 512: one label each side
    for g in GORDER:
        if not has(f"g.{g}.pgm"):
            continue
        dx, dy, anc = place.get(g, (-8, 4, "end") if GR[g]["P0"] > 300 else (8, 14, "start"))
        pts.append({"x": GR[g]["P0"], "y": ly(F.v(f"g.{g}.pgm")), "colour": GCOL.get(g, "var(--fg)"), "r": 4.6, "hollow": True,
                    "label": f"{F.t(f'g.{g}.pgmratio')} P₀", "dx": dx, "dy": dy, "anchor": anc,
                    "title": f"{glabel(g).replace(sub('c'), '_c')}: P* = {F.t(f'g.{g}.pgm')}"})
    fit = lambda x: math.exp(F.v("grid.icpt")) * x ** F.v("grid.slope")

    def under(X, Y):
        out = []
        for t in yt:
            out.append(f'<line x1="{f1(X(lo))}" y1="{f1(Y(ly(t)))}" x2="{f1(X(hi))}" y2="{f1(Y(ly(t)))}" class="xch-grid"/>')
            out.append(T(X(lo) - 6, Y(ly(t)) + 4, f"{t:,}", "xch-tick", "end"))
        out.append(L(X(lo), Y(ly(fit(lo))), X(hi), Y(ly(fit(hi))), f"stroke:var(--fg);stroke-width:1.4;stroke-dasharray:5 3"))
        xl = 2400
        out.append(T(X(xl) - 4, Y(ly(fit(xl))) - 22, f"least-squares fit,", "xch-end", "end", INK))
        out.append(T(X(xl) - 4, Y(ly(fit(xl))) - 9, f"slope {F.t('grid.slope')}", "xch-end", "end", INK))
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
             + f"; fully connected network, one seed: P* {F.t('fp.pstar')} ({F.t('fp.pratio')} P zero)"
             + f". Dashed: the least-squares line of log P* on log P zero, slope {F.t('grid.slope')} "
             f"({F.t('grid.slope.nobig')} without the largest grammar); dotted: P* = P zero.")
    return rep.scatter(pts, xax, yax, label=label, W=W, Ht=Ht, left=52, right=14, under=under)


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
    return rep.lineplot(ser, ax_step(LAST, ticks=(16, 128, 1024)), yax, label=label, W=W, Ht=Ht, right=110, marks=marks,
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
    name = "CNN · SLaTE clusters, default settings" if kind == "sl" else "CNN · k-means on activations, k = planted"
    yax = {"lo": 0, "hi": 1.06, "ticks": [0, .25, .5, .75, 1], "label": "within-parent AMI with each planted level",
           "sub": name + (" · mean over the four layers" if kind == "sl" else " · the layer where it ends highest")}
    label = (f"Line chart against training step: within-parent AMI of {name} with the three planted levels, one thin line per seed and "
             f"the mean of {len(SEEDS)} seeds. "
             + "; ".join(f"{LN[d]}: {F.t(f't.0.{kind}.d{d}')} untrained, {F.t(f't.{LAST}.{kind}.d{d}')} at the end (seeds {srng(f't.{LAST}.{kind}.d{d}')})" for d in range(3)) + ".")
    hrefs = [(F.v("cap.c32"), f"32 equal nested clusters: {F.t('cap.c32')}", {"dy": -5})] if kind == "sl" else []
    if kind == "sl":
        label += f" Reference: {F.t('cap.c32')}, the class score of 32 equal clusters nested in the classes."
    return rep.lineplot(ser, ax_step(LAST), yax, label=label, W=W, Ht=300, right=92 if kind == "sl" else 150, marks=marks, under=band,
                        hrefs=hrefs)


# ---------------------------------------------------------------- 3 · coupling
NETK = {"cnn": dict(sites=SK, set="set", act="end.actk32", av="av.k32", inv="end.inv", seeds=SEEDS, name="CNN"),
        "fcn": dict(sites=FSK, set="f.set", act="f.actk32", av="f.av.k32", inv="f.inv", seeds=FSEEDS, name="fully connected network")}


def formed(net, d):
    """Indices of the layers where the network's invariance to depth-d synonyms exceeds band.thr while its invariance to
    depth-(d − 1) synonyms does not (seed means): the layers that merge level d's children but not level d − 1's."""
    k, thr = NETK[net], F.v("band.thr")
    return [i for i, st in enumerate(k["sites"]) if F.v(f"{k['inv']}.{st}.d{d}") > thr and (d == 0 or F.v(f"{k['inv']}.{st}.d{d - 1}") <= thr)]


def fig_couple(net, d, W):
    k = NETK[net]
    sites, n = k["sites"], len(k["sites"])
    act, set_, av = k["act"], k["set"], k["av"]
    spec = [("c01", "SLaTE, t = 0.1 t*", "var(--x-set-c100)", None, 2.2), ("def", "SLaTE, t = t*", COL["default"], None, 3)]
    ser = [{"pts": [(i, F.v(f"{act}.{s}.d{d}")) for i, s in enumerate(sites)], "colour": COL["null"], "dash": "5 3", "width": 2,
            "label": f"k-means, k = 32 {F.t(f'{act}.lg.d{d}')}"}]
    under = []
    for key, lab, colr, dash, w in spec:
        ser.append({"pts": [(i, F.v(f"{set_}.{key}.{s}.d{d}")) for i, s in enumerate(sites)], "colour": colr, "dash": dash, "width": w,
                    "label": f"{lab} {F.t(f'{set_}.{key}.lg.d{d}')}"})
        under.append(seed_dots([(i, f"{set_}.{key}.{s}.d{d}") for i, s in enumerate(sites)], colr))
    ser.append({"pts": [(i + .5, F.v(f"{av}.w{i}.d{d}")) for i in range(n - 1)], "colour": "var(--x-set-anim)", "width": 2.4, "dots": True,
                "label": f"averaged pairs {F.t(f'{av}.w{n - 2}.d{d}')}"})
    under.append(seed_dots([(i + .5, f"{av}.w{i}.d{d}") for i in range(n - 1)], "var(--x-set-anim)"))
    band_ = formed(net, d)

    def shade(X, Y):
        return [f'<rect x="{f1(X(max(i - .5, 0)))}" y="{f1(Y(1))}" width="{f1(X(min(i + .5, n - 1)) - X(max(i - .5, 0)))}" '
                f'height="{f1(Y(0) - Y(1))}" style="fill:var(--fg);opacity:.08"/>' for i in band_]
    yax = {"lo": 0, "hi": 1, "ticks": [0, .25, .5, .75, 1], "label": f"within-parent AMI with {LN[d]}",
           "sub": f"{'CNN' if net == 'cnn' else 'fully connected'} · K = 24 · k = 32 · line = seed mean · dot = one seed"}
    label = (f"Line chart, {k['name']}: within-parent AMI with the planted {LN[d]} level at each layer, mean of {len(k['seeds'])} seeds. "
             + "; ".join(f"{lab}: " + ", ".join(F.t(f"{set_}.{key}.{s}.d{d}") for s in sites) for key, lab, *_ in spec)
             + "; averaged graph Laplacian on adjacent pairs of layers, drawn between them: " + ", ".join(F.t(f"{av}.w{i}.d{d}") for i in range(n - 1))
             + "; k-means on activations with 32 clusters: " + ", ".join(F.t(f"{act}.{s}.d{d}") for s in sites)
             + ". Shaded: " + (", ".join(SN[sites[i]] for i in band_) or "no layer")
             + f", where the network's invariance 1 − S exceeds {F.t('band.thr')} for {LN[d]}" + (f" but not for {LN[d - 1]}." if d else "."))
    xax = ax_sites(sites, "layer ℓ" if n <= 4 else "hidden layer ℓ, then the logits")
    if n > 4:                                                            # seven sites: bare numbers fit, "layer 1" does not
        xax["ticks"] = [(i, SN[s].replace("layer ", ""), False) for i, s in enumerate(sites)]
    return rep.lineplot(ser, xax, yax, label=label, W=W, Ht=300, right=160, leaders=True, under=under_all(shade, *under))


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
           "sub": f"CNN · K = {K} · mean over layers · line = seed mean · dot = one seed"}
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
    lw, rh, gapx, top = 196, 40, 22, 50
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
            b.append(T(Xc(t), top - 8, f"{t:g}", "xch-tick", "middle"))
        for k, (key, _) in enumerate(ROWS5):
            for j, s in enumerate(SK):
                kk = f"{key}.{s}.d{d}"
                if not has(kk):
                    continue
                y = ky(k) + (j - 1.5) * 7.5
                for q in SEEDS:
                    if has(f"{kk}.s{q}"):
                        b.append(dot(Xc(F.v(f"{kk}.s{q}")), y, LAYC[s], 1.4, .45, f"{LN[d]}, {SN[s]}, seed {q}: {F.t(f'{kk}.s{q}')}"))
                b.append(f'<circle cx="{f1(Xc(F.v(kk)))}" cy="{f1(y)}" r="4.2" style="fill:{LAYC[s]};stroke:var(--bg);stroke-width:1">'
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


AVC = "var(--x-set-anim)"                                       # the averaged operator's colour
AVROWS = [("cnn", "k32", "kk.K24.k32", "av.k32.all", "K = 24, k = 32"), ("cnn", "k128", "kk.K64.k128", "av.k128.all", "K = 64, k = 128"),
          ("fcn", "k32", "f.set.def.m", "f.av.k32.all", "K = 24, k = 32"), ("fcn", "k128", "f.set.big.m", "f.av.k128.all", "K = 64, k = 128")]


def fig_avdots(W=370):
    """SLaTE (mean over layers) against the averaged operator (all layers at once), per network and readout: rows × planted levels."""
    lw, rh, gapx, top = 104, 40, 12, 24
    cw = (W - lw - 8 - gapx * 2) / 3
    ky = lambda r: top + r * rh + (10 if r >= 2 else 0) + rh / 2
    bot = ky(len(AVROWS) - 1) + rh / 2
    b = []
    for d in range(3):
        x0 = lw + d * (cw + gapx)
        Xc = lambda v, x0=x0: x0 + (v + .04) / 1.08 * cw
        b.append(T(x0 + cw / 2, 14, LN[d], "xch-label", "middle"))
        for t in (0, .5, 1):
            b.append(f'<line x1="{f1(Xc(t))}" y1="{top - 2}" x2="{f1(Xc(t))}" y2="{f1(bot)}" class="xch-grid"/>')
            b.append(T(Xc(t), bot + 13, f"{t:g}", "xch-tick", "middle"))
        for r, (net, _, ks, ka, _) in enumerate(AVROWS):
            for off, key, colr, nm in ((-6, ks, COL["default"], "SLaTE, mean over layers"), (6, ka, AVC, "averaged, all layers")):
                kk, y = f"{key}.d{d}", ky(r) + off
                for q in NETK[net]["seeds"]:
                    b.append(dot(Xc(F.v(f"{kk}.s{q}")), y, colr, 2, .8, f"{nm}, seed {q}: {F.t(f'{kk}.s{q}')}"))
                b.append(f'<circle cx="{f1(Xc(F.v(kk)))}" cy="{f1(y)}" r="3.8" style="fill:{colr};stroke:var(--bg);stroke-width:.8">'
                         f"<title>{nm}, {LN[d]}: mean {F.t(kk)}</title></circle>")
    for r, (net, _, _, _, lab) in enumerate(AVROWS):
        y = ky(r)
        if r % 2 == 0:
            b.append(T(lw - 10, y - 1, "CNN" if net == "cnn" else "fully connected", "xch-end", "end", FG + ";font-weight:650"))
        b.append(T(lw - 10, y + (12 if r % 2 == 0 else 4), lab, "xch-tick", "end", "font-size:11px"))
        if r == 2:
            b.append(L(0, y - rh / 2 - 5, W, y - rh / 2 - 5, f"stroke:{COL['null']};stroke-width:1;stroke-dasharray:2 3"))
    b.append(T(lw + 1.5 * cw + gapx, bot + 28, "within-parent AMI with each planted level", "xch-axis", "middle"))
    label = ("Dot plot: within-parent AMI of SLaTE's clusters (mean over layers) and of the averaged graph Laplacian's clusters (one clustering "
             "of all layers), with class, depth 1 and depth 2, at two readouts, for the CNN and the fully connected network. "
             + "; ".join(f"{NETK[net]['name']}, {lab}: SLaTE " + ", ".join(F.t(f"{ks}.d{d}") for d in range(3)) + "; averaged "
                         + ", ".join(F.t(f"{ka}.d{d}") for d in range(3)) for net, _, ks, ka, lab in AVROWS) + ".")
    return rep.svg(W, bot + 36, label, 520, b)


def fig_avtime(W=370):
    """Depth 2 through training: SLaTE (mean over layers) and the averaged operator (all layers), CNN."""
    ser, marks = [], []
    cm = [st for st in COMMON if st >= 16]
    for kind, colr, nm in (("sl", COL["default"], "SLaTE"), ("av", AVC, "averaged")):
        ser += seedlines(lambda s, st, kind=kind: f"t.s{s}.{st}.{kind}.d2", lambda s: [st for st in TM[s]["steps"] if st >= 16], colr, .9)
        ser.append({"pts": [(st, F.v(f"t.{st}.{kind}.d2")) for st in cm], "colour": colr, "width": 2.6, "label": f"{nm} {F.t(f't.{LAST}.{kind}.d2')}"})
        marks.append({"x": 0, "y": F.v(f"t.0.{kind}.d2"), "colour": colr, "r": 2.6})
    yax = {"lo": 0, "hi": 1.06, "ticks": [0, .25, .5, .75, 1], "label": "within-parent AMI with depth 2",
           "sub": "CNN · K = 24, k = 32 · all layers"}
    label = (f"Line chart against training step, CNN: within-parent AMI with depth 2 of SLaTE's clusters (mean over layers) and of the averaged "
             f"graph Laplacian's clusters (all layers at once), one thin line per seed and the mean of {len(SEEDS)} seeds. SLaTE: "
             f"{F.t('t.0.sl.d2')} untrained, {F.t(f't.{LAST}.sl.d2')} at the end; averaged: {F.t('t.0.av.d2')} untrained, {F.t(f't.{LAST}.av.d2')} at the end.")
    return rep.lineplot(ser, ax_step(LAST, ticks=(16, 128, 1024)), yax, label=label, W=W, Ht=300, right=96, marks=marks, under=band)


# ---------------------------------------------------------------- page
W2L, W2R = 400, 500        # two plots side by side: the kit's row is 1fr / 1.25fr, so equal text size needs W in that ratio
W3 = (340, 370, 370)       # three figures: .92fr / 1fr / 1fr


def summary():
    legend = ("one cell = one layer × one planted level, end of training · large: seed mean, small: lowest–highest seed · "
              "1 − S: 1 = invariant · within-parent AMI: 1 = the children exactly within each parent, 0 = chance · k-means is given the planted k")
    return (f'<div class="rp-row" id="{PRE}-summary">\n'
            + rep.schematic(fig_tree(), "What is planted")
            + "\n" + rep.plot(fig_grids(), legend, f"CNN: one layer per tree level · {F.t('rhm.nseeds')} seeds")
            + "\n</div>\n"
            + f'<div class="rp-row" id="{PRE}-summary-fcn">\n'
            + rep.plot(fig_fgrids(0), f"same cells as the CNN · {F.t('f.n')} seeds", "Fully connected: network and SLaTE")
            + "\n" + rep.plot(fig_fgrids(1), "same cells", "Fully connected: k-means, averaged Laplacian")
            + "\n</div>\n"
            + f'<p class="x-scope">Seeds set grammar, initialisation and data; {tok("probe.n")} probe inputs. t*: the coupling at which variation from layer to layer costs as much as variation across inputs.</p>')


def panels():
    out = []
    out.append(rep.panel(
        f"{PRE}-read", None, "Two quantities: the network’s invariance, and a clustering’s score", tag="Read first",
        figures=[rep.schematic(fig_exchange(), "Invariance 1 − S, from the paper"), rep.schematic(fig_score(), "Within-parent AMI")],
        small=True))
    out.append(rep.panel(
        f"{PRE}-network", None, VERD["net_h"], tag="Replication · the planted structure is learned",
        figures=[rep.plot(fig_grid_err(W3[0]), "line = seed mean · dot = one seed", "CNN: test error against P"),
                 rep.plot(fig_pstar(W3[1]), "ring = one grammar, coloured as on the left", "CNN: P* against n<sub>c</sub> m<sup>L</sup>"),
                 rep.plot(fig_train(W3[2]), "thin = one seed · thick = mean", f"CNN through training, P = {F.t('rhm.ratio')} P₀")],
        verdict_=rep.verdict(*VERD["net"]), more=VERD["net_more"]))
    out.append(rep.panel(
        f"{PRE}-time", None, VERD["time_h"], tag="Through training · default settings",
        figures=[rep.plot(fig_time("sl", W2L), "thin = one seed · thick = mean · shaded: error falls", "CNN: SLaTE clusters"),
                 rep.plot(fig_time("act", W2R), "same lines and shading", "CNN: k-means on activations, k = planted")],
        verdict_=rep.verdict(*VERD["time"]), more=VERD["time_more"]))
    out.append(rep.panel(
        f"{PRE}-choices", rep.GRAPH, VERD["choices_h"],
        figures=[rep.schematic(fig_choices_sch(), "What is varied"),
                 rep.plot(fig_choices(), "per row, one dot per layer, top to bottom: " + " ".join(chip(LAYC[s], SN[s]) for s in SK)
                          + " · large dot = mean of the seeds · small = one seed", "CNN: within-parent AMI of SLaTE clusters")],
        verdict_=rep.verdict(*VERD["choices"]), more=VERD["choices_more"]))
    shaded = lambda d: f"shaded: the network merges {LN[d]}, not {LN[d - 1]}"
    out.append(rep.panel(
        f"{PRE}-coupling", rep.COUPLE, VERD["couple_h"],
        figures=[rep.plot(fig_couple("cnn", 2, W3[0]), shaded(2), "CNN, depth 2"),
                 rep.plot(fig_couple("fcn", 2, W3[1]), shaded(2), "Fully connected, depth 2"),
                 rep.plot(fig_couple("fcn", 1, W3[2]), shaded(1), "Fully connected, depth 1")],
        verdict_=rep.verdict(*VERD["couple"]), more=VERD["couple_more"]))
    out.append(rep.panel(
        f"{PRE}-k", rep.CLUSTER, VERD["k_h"],
        figures=[rep.plot(fig_k(24, W2L), "verticals = planted group counts", "CNN: K = 24 eigenvectors"),
                 rep.plot(fig_k(192, W2R), "same lines", "CNN: K = 192 eigenvectors")],
        verdict_=rep.verdict(*VERD["k"]), more=VERD["k_more"]))
    out.append(rep.panel(
        f"{PRE}-cka", rep.COMPARE, VERD["cka_h"],
        figures=[rep.plot(fig_avdots(W2L), f"{chip(COL['default'], 'SLaTE, mean over layers')} {chip(AVC, 'averaged, all layers')} · "
                          "large = seed mean · small = one seed", "Both networks: SLaTE against the averaged Laplacian"),
                 rep.plot(fig_avtime(W2R), "thin = one seed · thick = mean · shaded: error falls", "CNN: depth 2 through training")],
        verdict_=rep.verdict(*VERD["cka"]), more=VERD["cka_more"]))
    return out


HEAD12 = [f"{LN[d]} · {['1', '2', '3', 'logits'][i]}" for d in range(3) for i in range(4)]


def seedrows(label, prefix, sites=SK, seeds=None):
    """Table rows: the mean over seeds, then one row per seed."""
    seeds = seeds or SEEDS
    rows = [[f"{label}, mean"] + cells(prefix, sites)]
    if len(seeds) > 1:
        rows += [[f"&nbsp;&nbsp;seed {s}"] + cells(prefix, sites, suffix=f".s{s}") for s in seeds]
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
    hav = [f"{LN[d]} · {n}" for d in range(3) for n in ("all", "1–2", "2–3", "3–logits")]
    tav = rep.table(["averaged graph Laplacian, CNN, end of training"] + hav, [
        *seedrows("K = 24, k = 32", "av.k32", ["all", "w0", "w1", "w2"]), *seedrows("K = 64, k = 128", "av.k128", ["all", "w0", "w1", "w2"]),
        *[[f"P = {F.t(f'net.L3.P{P}.P')}, all layers, K = 24, k = 32: lowest–highest seed"]
          + [c for d in range(3) for c in (rng(f"fin.P{P}.av.d{d}"), "", "", "")] for P in FINAL_P]])
    fl = ["in"] + FSK
    hf = [f"{LN[d]} · {SN[st].replace('layer ', '')}" for d in range(3) for st in fl]
    fw = ["all"] + [f"w{i}" for i in range(len(FSK) - 1)]
    hw = [f"{LN[d]} · {'all' if w == 'all' else (lambda i: f'{i + 1}–' + ('logits' if i + 1 == len(FSK) - 1 else str(i + 2)))(int(w[1:]))}" for d in range(3) for w in fw]
    tf = rep.table([f"fully connected network, end of training, seeds {', '.join(FSEEDS)}"] + hf, [
        *seedrows("network: invariance 1 − S", "f.inv", fl, FSEEDS), *seedrows("k-means on activations, k = planted", "f.act", fl, FSEEDS),
        *seedrows("k-means on activations, k = 32", "f.actk32", fl, FSEEDS), *seedrows("SLaTE, t = t* (K = 24, k = 32)", "f.set.def", fl, FSEEDS),
        *seedrows("SLaTE, t = 0.1 t*", "f.set.c01", fl, FSEEDS), *seedrows("SLaTE, t = 10 t*", "f.set.c10", fl, FSEEDS),
        *seedrows("SLaTE, t = t*, K = 64, k = 128", "f.set.big", fl, FSEEDS)])
    tfa = rep.table(["fully connected network: averaged graph Laplacian"] + hw, [
        *seedrows("K = 24, k = 32", "f.av.k32", fw, FSEEDS), *seedrows("K = 64, k = 128", "f.av.k128", fw, FSEEDS)])
    tfp = rep.table(["fully connected network, one seed: P / P₀", "test error", "test error / chance"],
                    [[tok(f"fp.P{r['P']}.ratio"), tok(f"fp.P{r['P']}.err"), tok(f"fp.P{r['P']}.rel")] for r in D2["pilot"]["rows"]])
    return "\n".join([
        f"<p>Scores are within-parent AMI unless stated. Columns: planted level · layer. “Mean” is over the seeds: CNN seeds {', '.join(SEEDS)}, "
        f"fully connected seeds {', '.join(FSEEDS)}; the other probe sets, the extra checkpoints of seed {tok('probe.seed')} and the fully "
        f"connected network’s P* are one seed.</p>",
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
        "<h4>Averaged graph Laplacian, CNN (all layers; adjacent pairs)</h4>", tav,
        "<h4>Fully connected network (“–” where a statistic is not defined at the input)</h4>", tf, tfa, tfp,
    ])


def definitions():
    return f"""<dl class="rp-dl">
<dt>Random Hierarchy Model</dt><dd>A class label expands into s = {tok('rhm.s')} symbols, each of which expands again, L = {tok('rhm.L')} times, down to $s^L$ input symbols. Every symbol has m = {tok('rhm.m')} productions chosen at random and without ambiguity; two productions of one symbol are synonyms. Here $n_c = v = m = {tok('rhm.nc')}$ and $P_0 = n_c m^L$ = {tok('rhm.P0')}. Sampler and both networks are the authors’ code.</dd>
<dt>CNN and fully connected network</dt><dd>The CNN is tailored to the tree: patch = stride = s, L = {tok('rhm.L')} layers, so layer ℓ can merge level ℓ of the tree; it is the paper’s main architecture. The fully connected network has {tok('f.depth')} hidden layers of width {tok('f.width')} and no patches, so nothing ties a layer to a level; the paper uses it as the untailored alternative.</dd>
<dt>Seed</dt><dd>One integer sets the grammar’s production rules, the network’s initialisation, the training and test sample, the order of SGD batches and the probe set; three seeds are three different grammars of the same size, each with its own network.</dd>
<dt>P*</dt><dd>The paper’s sample complexity (Eq. 7): the training-set size at which test error first falls below a tenth of chance error, 0.1 (1 − 1/n<sub>c</sub>). Measured per seed on a grid of P doubling from P₀/16, as the crossing interpolated linearly in log P between the last grid point above and the first below.</dd>
<dt>Probe set and planted groups</dt><dd>A balanced subtree of derivations: {tok('probe.b.d0')} classes × {tok('probe.b.d1')} depth-1 strings × {tok('probe.b.d2')} depth-2 strings × {tok('probe.size.d2')} inputs = {tok('probe.n')} inputs. The planted group at depth d is the set of probe inputs that share their depth-d string ({tok('probe.g.d0')}, {tok('probe.g.d1')} and {tok('probe.g.d2')} groups).</dd>
<dt>Invariance 1 − S</dt><dd>$S_{{\\ell,d}} = \\langle \\lVert f_\\ell(x) - f_\\ell(x')\\rVert^2\\rangle \\,/\\, \\langle \\lVert f_\\ell(x) - f_\\ell(y)\\rVert^2\\rangle$ (the paper’s Eq. 8), where $x'$ is $x$ with every depth-d symbol expanded by another of its productions and $y$ ranges over all inputs. It is a property of the network and does not involve SLaTE.</dd>
<dt>Within-parent AMI</dt><dd>For a partition C of the probe inputs and depth d: $\\frac{{1}}{{|\\mathcal P|}}\\sum_{{p \\in \\mathcal P}} \\mathrm{{AMI}}(C|_p,\\, \\mathrm{{children}}(p))$, with $\\mathcal P$ the planted groups at depth d − 1 and $C|_p$ the partition restricted to the inputs of p. For d = 0 it is the ordinary AMI with the classes. Ordinary AMI at one depth credits a partition for the levels above it; this score does not.</dd>
<dt>SLaTE clusters, default</dt><dd>At each site (the hidden layers and the logits) a union 15-NN graph on the activations, Sinkhorn-normalised; sites coupled with strength t = t* into one supra-Laplacian; the K = 24 lowest eigenvectors that vary within layers, heat weight s = 1; k-means with k = 32 on all (input, site) pairs together. K counts the eigenvectors that vary within layers; the layer-constant modes cheaper than the last of them are added ({rng('set.def.nt')} at t*, {rng('set.c01.nt')} at 0.1 t*). The clusters at a site are the labels of that site’s pairs. K and k were fixed before the run.</dd>
<dt>t* and rescaled t*</dt><dd>t* is the coupling at which the cheapest mode that varies only from layer to layer costs as much as the cheapest mode that varies across inputs (the balance rule of Froyland, Kalia and Koltai; <a href="#primer">primer</a>). With n coupled sites the cheapest layer-to-layer mode costs 4 t sin²(π/2n); at t* this rescaled value is {rng('set.def.tsc')} for the CNN (n = 4) and {rng('f.set.def.tsc')} for the fully connected network (n = {tok('f.nsites')}).</dd>
<dt>Averaged graph Laplacian</dt><dd>With $P_\\ell$ the random walk on layer ℓ’s 15-NN graph and $M_\\ell = (I + P_\\ell)/2$, the averaged operator is $\\bar M = \\frac{{1}}{{|B|}}\\sum_{{\\ell \\in B}} M_\\ell$ over a block B of layers; $I - \\bar M$ is the averaged normalised graph Laplacian (Froyland’s dynamic Laplacian; Banisch and Koltai for the diffusion-map form). Its K lowest non-trivial eigenvectors are clustered with k-means into k clusters: one clustering of the inputs for the block. Blocks: all sites at once, or each adjacent pair. CoherentModes uses SEBA instead of k-means.</dd>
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
PHI = ("Φ: the K = 24 lowest within-layer eigenvectors (plus any layer-constant ones below them) of the graph Laplacian of the probe inputs’ "
       'activations, all layers coupled into one graph (<a href="#primer">primer</a>).')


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
    fs, fw = FSK, [f"w{i}" for i in range(len(FSK) - 1)]
    TSTAR = ("t* is the coupling at which the cheapest mode that varies only from layer to layer costs as much as the cheapest mode "
             "that varies across inputs (primer)")
    # ---------------- answer: best layer (block) of each method, per network and level
    win = {"cnn": ("end.act", "set.def", "av.k32", SK, ["all", "w0", "w1", "w2"]), "fcn": ("f.act", "f.set.def", "f.av.k32", FSK, ["all"] + fw)}
    for net, (kp, sp, ap, sites, blocks) in win.items():
        for d in range(3):
            for m, pre, keys in (("km", kp, sites), ("sl", sp, sites), ("av", ap, blocks)):
                b_ = max(keys, key=lambda st: F.v(f"{pre}.{st}.d{d}"))
                reg(f"ans.{net}.{m}.d{d}", F.v(f"{pre}.{b_}.d{d}"), f"highest seed mean over layers (blocks) of {pre}.<layer>.d{d}: {b_}")
    cellz = [(net, d) for net in win for d in range(3)]
    km_wins = all(F.v(f"ans.{net}.km.d{d}") > F.v(f"ans.{net}.sl.d{d}") for net, d in cellz)
    av_lose = [(net, d) for net, d in cellz if F.v(f"ans.{net}.av.d{d}") < F.v(f"ans.{net}.sl.d{d}")]
    sl_no_d2 = all(F.v(f"ans.{net}.sl.d2") < .5 for net in win) and all(F.v(f"ans.{net}.sl.d{d}") > .6 for net in win for d in (0, 1))
    assert km_wins and av_lose == [("fcn", 0)] and sl_no_d2, (km_wins, av_lose, sl_no_d2)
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
    assert F.v("grid.slope") < F.v("grid.slope.nobig") < 1
    VERD["net_h"] = f"P* rises with n<sub>c</sub>m<sup>L</sup>, at {tok('grid.rmin')}–{tok('grid.rmax')} P₀"
    VERD["net"] = ("mixed", f"Over {tok('grid.ng')} grammars, least-squares slope <b>{tok('grid.slope')}</b>, {tok('grid.slope.nobig')} without the largest grammar; "
                            f"fully connected, one seed: <b>{tok('fp.pratio')}</b>&nbsp;P₀.")
    fpr = ", ".join(tok(f"fp.P{r['P']}.ratio") for r in D2["pilot"]["rows"])
    VERD["net_more"] = (
        f"<p>{tok('grid.ng')} grammars (v = n<sub>c</sub>; m and L as labelled), each trained at P from P₀/16 doubling up to "
        f"{tok('g.v8m8nc8L3.rmax')} P₀, {tok('rhm.nseeds')} seeds each: {tok('grid.n')} networks. The L = 2 grammar stops at "
        f"{tok('g.v8m8nc8L2.rmax')} P₀: it has only {tok('g.v8m8nc8L2.pmax')} distinct inputs and a fifth are held out for testing. "
        f"Training stops when the loss is below 10⁻³ (“loss”), when the training set is fitted and the loss has stopped "
        f"falling (“plateau”), or at 150 epochs (“cap”): {stops}. "
        + (f"Every grammar and seed crosses 0.1 × chance inside its grid ({tok('grid.ncrossed')} crossings). " if not nocross else
           "Not every seed crosses inside its grid: " + ", ".join(glabel(g) for g in nocross) + ". ")
        + f"The paper predicts P* ∝ n<sub>c</sub> m<sup>L</sup>. A least-squares line through log P* (geometric mean over seeds) against log P₀ "
        f"has slope {tok('grid.slope')} ({tok('grid.slope.nobig')} without the largest grammar); with {tok('grid.ng')} points over a "
        f"{tok('grid.p0span')}-fold range of P₀ this is a description, not a test. The largest grammar "
        f"(L = 3, m = n<sub>c</sub> = 8) crosses at {tok('g.v8m8nc8L3.pgmratio')} P₀, the others at {tok(f'g.{olo}.pgmratio')}–{tok(f'g.{ohi}.pgmratio')} P₀. "
        f"Per-seed values are in All numbers.</p>"
        f"<p>The CNN analysed in the rest of this page is the L = 3, m = n<sub>c</sub> = 8 grammar at P = {tok('rhm.P')} = {tok('rhm.ratio')} P₀, "
        f"the authors’ CNN at width {tok('rhm.width')}. It is tailored to the tree, as in the paper: patch = stride = s = {tok('rhm.s')}, one layer per "
        f"level, so each layer can merge one level. Its test error at the end is "
        f"{rng('net.L3.P16384.err')} (seeds {', '.join(SEEDS)}), train error {rng('net.L3.P16384.trainerr')}; all seeds stop at step {tok('end.step')}. "
        f"Two smaller training sets, P = {tok('net.L3.P4096.P')} (P₀) and {tok('net.L3.P512.P')} (P₀/8), fit their training inputs "
        f"(train error {rng('net.L3.P4096.trainerr')} and {rng('net.L3.P512.trainerr')}) with test error {rng('net.L3.P4096.err')} and "
        f"{rng('net.L3.P512.err')}. In the through-training plot, synonyms at depth d stop being distinguished one layer above the layer that "
        f"reads them (depth 2: 1 − S = {rng('end.inv.l1.d2')} at layer 1, {rng('end.inv.l2.d2')} at layer 2).</p>"
        f"<p>Seed: one integer sets the grammar’s production rules, the network’s initialisation, the training and test sample, the order of "
        f"SGD batches and the probe set, so the {tok('rhm.nseeds')} seeds are {tok('rhm.nseeds')} different grammars of the same size.</p>"
        + l4
        + f"<p><b>Fully connected network.</b> The paper’s untailored alternative (its appendix): {tok('f.depth')} hidden layers of width "
        f"{tok('f.width')}, more layers than the tree has levels and no patches, on the same grammar size (L = {tok('f.L')}, m = n<sub>c</sub> = {tok('f.m')}). It needs more "
        f"data: one seed trained at P = {fpr} P₀ (dashed line) crosses 0.1 × chance at P* = {tok('fp.pstar')} = {tok('fp.pratio')} P₀, "
        f"against {tok('g.v8m8nc8L3.pgmratio')} P₀ for the CNN; P* of the fully connected network is one seed. The analysed networks are trained at "
        f"P = {tok('f.P')} = {tok('f.ratio')} P₀ and reach test error {rng('f.err')} at step {rng('f.step')} (seeds {', '.join(FSEEDS)})."
        + ("" if "0" in FSEEDS else " Seed 0’s analysis at its last step is not in the extract, so it is left out.")
        + (" Seed 0 also has a through-training axis, not shown here." if "0" in FSEEDS else "")
        + "</p><p>Not run: sensitivity against P (the paper’s Fig. 6).</p>")
    # ---------------- through training
    for d in range(3):
        span(f"tend.sl.d{d}", [f"t.s{s}.{LAST}.sl.d{d}" for s in SEEDS], f"the default clusters' score at depth {d}, last step, over seeds")
    drop_all = F.v("peak.d2.drop.lo") > .1 and F.v("peak.d2.step.hi") < LAST
    assert drop_all and F.v(f"t.{LAST}.act.d2.lo") >= .9
    VERD["time_h"] = "CNN: SLaTE’s recovery rises as test error falls; its depth&nbsp;2 then drops"
    VERD["time"] = ("mixed", f"SLaTE, end: class <b>{rng('end.slm.d0')}</b>, depth&nbsp;1 <b>{rng('end.slm.d1')}</b>, depth&nbsp;2 "
                             f"<b>{rng('end.slm.d2')}</b>, down from <b>{rng('peak.d2')}</b>. k-means, depth&nbsp;2: <b>{rng(f't.{LAST}.act.d2')}</b>.")
    VERD["time_more"] = (
        f"<p>SLaTE is run with the default settings (15-NN graph, t = t*, K = 24 eigenvectors, k = 32 clusters over all layers together) at "
        f"{tok('rhm.nsteps.s0')} saved steps of seed 0 and {', '.join(tok(f'rhm.nsteps.s{s}') for s in SEEDS[1:])} of seeds {', '.join(SEEDS[1:])}; "
        f"the thick line joins the means at the {tok('rhm.ncommon')} steps every seed has. {TSTAR}. The left plot averages the score over the four layers, "
        f"which at the end agree to within {rng('end.slspread.d0')} (class), {rng('end.slspread.d1')} (depth 1) and {rng('end.slspread.d2')} (depth 2). "
        f"The right plot gives k-means the planted number of groups and shows each level at the layer where it ends highest; SLaTE is not given "
        f"the planted count. The shaded band spans every seed’s fall: it starts at the earliest of the seeds’ last steps with test error above "
        f"{tok('fall.hi')} (steps {', '.join(tok(f'fall.start.s{s}') for s in SEEDS)}) and ends at the latest of their first steps below "
        f"{tok('fall.lo')} ({', '.join(tok(f'fall.end.s{s}') for s in SEEDS)}). "
        f"The depth-2 score peaks at step {', '.join(tok(f'peak.d2.step.s{s}') for s in SEEDS)} (seeds {', '.join(SEEDS)}) at "
        f"{', '.join(tok(f'peak.d2.s{s}') for s in SEEDS)}, and falls by {rng('peak.d2.drop')} by the end. With k = 32 clusters and "
        f"{tok('probe.g.d1')} depth-1 groups, as many as there are depth-1 groups, depth 1 rises while depth 2 falls; the Cluster panel below varies k. "
        f"The dashed reference on the left: k = 32 equal clusters nested exactly in the {tok('probe.g.d0')} classes score "
        f"{tok('cap.c32')} against the classes, so with k = 32 a class score near it is close to the best such a clustering can show "
        f"(unequal clusters can exceed it). Untrained network: {rng('t.0.sl.d0')}, {rng('t.0.sl.d1')}, {rng('t.0.sl.d2')} for the three levels.</p>")
    # ---------------- graph, sites, probe set
    assert F.v("set.nologits.l1.d2.lo") > F.v("set.def.l1.d2.hi") + .5 and F.v("set.nologits.l3.d2.lo") > F.v("set.def.l3.d2.hi") + .5
    assert F.v("set.permt.l2.d2.lo") > F.v("set.def.l2.d2.hi") + .5 and F.v("set.permt.l3.d2") > F.v("set.def.l3.d2") + .2
    VERD["choices_h"] = "CNN: coupling the layers at t* lowers depth-2 recovery"
    VERD["choices"] = ("mixed", f"Depth&nbsp;2 at layer&nbsp;2: default <b>{rng('set.def.l2.d2')}</b>, without logits <b>{rng('set.nologits.l2.d2')}</b>, "
                                f"layers shuffled <b>{rng('set.permt.l2.d2')}</b>.")
    VERD["choices_more"] = (
        f"<p>The two largest effects. Without the logits, depth 2 at layers 1–3 rises to {rng('set.nologits.l1.d2')}, "
        f"{rng('set.nologits.l2.d2')}, {rng('set.nologits.l3.d2')} (default {rng('set.def.l1.d2')} at every layer) and class falls to "
        f"{rng('set.nologits.l1.d0')}, {rng('set.nologits.l2.d0')}, {rng('set.nologits.l3.d0')}. The shuffled-layers control keeps each layer’s graph "
        f"and destroys the correspondence of inputs between layers, at the default’s t: depth 2 rises to {rng('set.permt.l2.d2')} at layer 2 and "
        f"{rng('set.permt.l3.d2')} at layer 3. Both remove part of what the coupling ties together, and both raise depth 2: at t*, coupling the "
        f"CNN’s layers lowers it.</p>"
        f"<p>Graph, scale and site changes have {tok('set.knn30.n')} seeds; ranges are over seeds. Wider graphs (30-NN, 60-NN, Gaussian) give "
        f"different clusters at different layers at their own t*: 30-NN depth 2 runs from {rng('set.knn30.l1.d2')} at layer 1 to "
        f"{rng('set.knn30.lg.d2')} at the logits.</p>"
        f"<p>Probe sets, <b>one seed</b> (seed {tok('probe.seed')}): reshuffling the main probe’s inputs (ties among neighbours are broken by order; "
        f"{rng('probe.ties')} of inputs have a tie at the input layer) changes the default scores by at most a few hundredths. On the other probe "
        f"sets the default clusters differ between layers (8 × 8 × 4: depth 2 {', '.join(tok(f'probe.n8804.end.sl.{st}.d2') for st in SK)}; "
        f"random probe: depth 1 {', '.join(tok(f'probe.iid.end.sl.{st}.d1') for st in SK)}, layer 1 to logits). On the 2 × 2 × 64 probe "
        f"{tok('probe.n2264.failed')} settings failed (the two Gaussian graphs: a site without a spectral scale, and a disconnected walk).</p>")
    # ---------------- coupling: an observation at default settings, two networks that differ in more than architecture
    for d in range(3):
        span(f"def.all.d{d}", allk("set.def", d), f"the default clusters' score at depth {d} over layers and seeds")
    flat = max(F.v(f"end.slspread.d{d}.hi") for d in range(3)) < .05            # CNN: within each seed the four layers agree
    fb2, fb1 = [FSK[i] for i in formed("fcn", 2)], [FSK[i] for i in formed("fcn", 1)]
    cb2 = [SK[i] for i in formed("cnn", 2)]

    def peaks(keys, seeds):
        return {s: max(keys, key=lambda k: F.v(f"{k}.s{s}")) for s in seeds}
    fpk = {"sl": peaks([f"f.set.def.{st}.d2" for st in fs], FSEEDS), "av": peaks([f"f.av.k32.{w}.d2" for w in fw], FSEEDS),
           "km": peaks([f"f.actk32.{st}.d2" for st in fs], FSEEDS)}
    nb = [j for i in formed("fcn", 2) for j in (i - 1, i, i + 1) if 0 <= j < len(FSK)]          # shaded layers and their neighbours
    okk = {f".{FSK[j]}." for j in nb} | {f".w{j}." for j in nb if j < len(FSK) - 1 and j + 1 in nb}
    near = lambda k: any(t in k for t in okk)
    fcn_follows = (all(near(k) for p_ in fpk.values() for k in p_.values())
                   and all(F.v(f"f.set.def.l2.d2.s{s}") - F.v(f"f.set.def.lg.d2.s{s}") > .3 and F.v(f"f.av.k32.w0.d2.s{s}") - F.v(f"f.av.k32.{fw[-1]}.d2.s{s}") > .3
                           and F.v(f"f.actk32.l2.d2.s{s}") - F.v(f"f.actk32.lg.d2.s{s}") > .3 for s in FSEEDS)
                   and all(F.v(f"f.set.def.{st}.d1.s{s}") > F.v(f"f.set.def.l1.d1.s{s}") + .2 for st in fb1 for s in FSEEDS))
    assert all(fpk["sl"][s] == "f.set.def.l2.d2" and fpk["av"][s] == "f.av.k32.w0.d2" for s in FSEEDS), fpk
    assert cb2 == ["l2"] and fb2 == ["l2", "l3"], (cb2, fb2)
    # SLaTE's fully-connected depth-2 peak is below k-means (k = 32) and the averaged pairs at their peaks
    assert F.v("f.set.def.l2.d2") + .3 < min(F.v("f.actk32.l2.d2"), F.v("f.av.k32.w0.d2"))
    # the CNN gains a layer gradient at 0.1 t* and with 30-NN; the fully connected network keeps one at 10 t*
    grad = lambda pre: F.v(f"{pre}.l1.d2") - F.v(f"{pre}.lg.d2")
    assert grad("set.c01") > .2 and grad("set.knn30") > .5 and grad("f.set.c10") > .5 and F.v("set.def.tsc.hi") < F.v("f.set.def.tsc.lo")
    VERD["couple_h"] = "Default SLaTE’s clusters change across fully connected layers, not CNN layers"
    VERD["couple"] = ("mixed", f"Fully connected, depth&nbsp;2 peak: averaged pairs <b>{tok('f.av.k32.w0.d2')}</b>, k-means&nbsp;(k&nbsp;=&nbsp;32) "
                               f"<b>{tok('f.actk32.l2.d2')}</b>, SLaTE <b>{tok('f.set.def.l2.d2')}</b>. CNN SLaTE: <b>{lohi('def.all.d2')}</b>, every layer.")
    churn = lambda k: ", ".join(rng(f"set.{k}.churn.{st}") for st in SK[:3])
    fl = lambda pre: ", ".join(tok(f"{pre}.{st}.d2") for st in fs)
    VERD["couple_more"] = (
        f"<p><b>Not an architecture comparison.</b> The two networks differ in more than architecture: SLaTE couples {tok('f.nsites')} sites in "
        f"the fully connected network and four in the CNN; the training sets are {tok('f.ratio')} P₀ and {tok('rhm.ratio')} P₀; t* differs "
        f"({rng('f.set.def.tstar')} against {rng('set.def.tstar')}), and so does t* rescaled by the number of sites n, 4 t* sin²(π/2n), the cost "
        f"of the cheapest layer-to-layer mode ({rng('f.set.def.tsc')} against {rng('set.def.tsc')}). Seeds are {len(FSEEDS)} and {n}. "
        f"Away from the default the CNN gains a depth-2 gradient from layer 1 to the logits: {rng('set.c01.l1.d2')} → {rng('set.c01.lg.d2')} at "
        f"0.1 t*, {rng('set.knn30.l1.d2')} → {rng('set.knn30.lg.d2')} with the 30-NN graph; the fully connected network keeps one at 10 t* "
        f"({rng('f.set.c10.l1.d2')} → {rng('f.set.c10.lg.d2')}).</p>"
        f"<p><b>Shading.</b> A layer is shaded for depth d where the network’s invariance 1 − S to depth-d synonyms exceeds {tok('band.thr')} "
        f"(a choice of this page) and its invariance to depth-(d − 1) synonyms does not: there, inputs that differ only below a depth-d symbol "
        f"look alike, while their parents are still told apart. CNN, depth 2: {', '.join(SN[x] for x in cb2)} (1 − S = {rng('end.inv.l2.d2')} for depth 2, "
        f"{rng('end.inv.l2.d1')} for depth 1). Fully connected, depth 2: {', '.join(SN[x] for x in fb2)}; depth 1: {', '.join(SN[x] for x in fb1)}; "
        f"class reaches 1 − S = {rng('f.inv.lg.d0')} only at the logits. Lines are means; ranges and the other levels are in All numbers.</p>"
        f"<p><b>Fully connected network</b> (seeds {', '.join(FSEEDS)}, t* = {', '.join(tok(f'f.set.def.tstar.s{s}') for s in FSEEDS)}). Depth 2 from layer 1 "
        f"to the logits: SLaTE at t* {fl('f.set.def')}; at 0.1 t* {fl('f.set.c01')}; at 10 t* {fl('f.set.c10')}; k-means, k = 32, {fl('f.actk32')}. "
        f"SLaTE’s 32 clusters fall {', '.join(rng(f'f.set.def.ncl.{st}') for st in fs)} on the {tok('f.nsites')} sites. Its depth-2 peak ({rng('f.set.def.l2.d2')}) is below "
        f"k-means at the same k ({rng('f.actk32.l2.d2')}) and the averaged pair of layers 1–2 ({rng('f.av.k32.w0.d2')}). Depth 1 at t* rises from "
        f"{rng('f.set.def.l1.d1')} at layer 1 to {rng('f.set.def.l5.d1')} at layer 5.</p>"
        f"<p><b>CNN</b> (seeds {', '.join(SEEDS)}). Fraction of probe inputs whose cluster differs between adjacent "
        f"layers (1→2, 2→3, 3→logits): {churn('def')} at t*; {churn('c01')} at 0.1 t*; {churn('c10')} at 10 t*. At 0.1 t* fewer of the 32 clusters "
        f"fall on each layer ({', '.join(rng(f'set.c01.ncl.{st}') for st in SK)}, layer 1 to logits; {', '.join(rng(f'set.def.ncl.{st}') for st in SK)} at t*).</p>"
        f"<p><b>Averaged pairs</b>: the averaged graph Laplacian of two adjacent layers, one clustering of both, drawn between them (Definitions).</p>")
    # ---------------- K and k
    best = max(((K, k) for K in KS for k in KGRID), key=lambda c: F.v(f"kk.K{c[0]}.k{c[1]}.d2"))
    regi("kk.best.K", best[0], "K of the highest depth-2 score (mean over layers and seeds) in the K × k grid")
    regi("kk.best.k", best[1], "k of the highest depth-2 score (mean over layers and seeds) in the K × k grid")
    hi2 = F.v(f"kk.K{best[0]}.k{best[1]}.d2")
    reg("kk.near", .1, "margin below the best depth-2 score that counts as near it (a choice of this page)", 1)
    near = [(K, k) for K in KS for k in KGRID if F.v(f"kk.K{K}.k{k}.d2") >= hi2 - .1]
    assert best == (KS[-1], KGRID[-1]), best
    assert all(F.v(f"kk.K{K}.k{k}.d{d}") < F.v(f"kk.K24.k{k}.d{d}") for K in KS if K > 24 for k in KGRID for d in (0, 1))
    k24flat = max(F.v(f"kk.K24.k32.{st}.d2") for st in SK) - min(F.v(f"kk.K24.k32.{st}.d2") for st in SK) < .05
    k24256 = max(F.v(f"kk.K24.k256.{st}.d2") for st in SK) - min(F.v(f"kk.K24.k256.{st}.d2") for st in SK) > .3
    assert k24flat and k24256
    VERD["k_h"] = f"CNN: depth&nbsp;2 is best, {tok(f'kk.K{best[0]}.k{best[1]}.d2')}, at the most eigenvectors and clusters tried"
    VERD["k"] = ("mixed", f"Depth&nbsp;2: <b>{rng('kk.K24.k32.d2')}</b> at K&nbsp;=&nbsp;24, k&nbsp;=&nbsp;32; <b>{rng(f'kk.K{best[0]}.k{best[1]}.d2')}</b> at "
                          f"K&nbsp;=&nbsp;{tok('kk.best.K')}, k&nbsp;=&nbsp;{tok('kk.best.k')}. Larger K lowers class and depth&nbsp;1.")
    VERD["k_more"] = (
        f"<p>k-means is run once on all (input, layer) pairs, so k clusters are shared by the four layers. Values are means over layers and seeds. "
        f"The best depth-2 score ({tok(f'kk.K{best[0]}.k{best[1]}.d2')}) is at a corner of the grid of K ∈ {{8, 24, 64, 192}} and k ∈ {{8, …, 256}}; "
        f"it is within {tok('kk.near')} of that at "
        + ", ".join(f"K = {K}, k = {k}" for K, k in near if (K, k) != best)
        + f", and nowhere else. Class and depth 1 are lower at K = 64 and K = 192 than at K = 24, at every k. Class is highest at k = "
        f"{', '.join(tok(f'kk.K24.d0.argk.s{s}') for s in SEEDS)} (seeds {', '.join(SEEDS)}) at K = 24, not at {tok('probe.g.d0')}. "
        f"At K = 24, k = 32 the layers agree (depth 2 {', '.join(tok(f'kk.K24.k32.{st}.d2') for st in SK)}, layer 1 to the logits); with more clusters "
        f"or eigenvectors they do not: depth 2 is {', '.join(tok(f'kk.K24.k256.{st}.d2') for st in SK)} at K = 24, k = 256, "
        f"{', '.join(tok(f'kk.K64.k128.{st}.d2') for st in SK)} at K = 64, k = 128, and "
        f"{', '.join(tok(f'kk.K192.k128.{st}.d2') for st in SK)} at K = 192, k = 128. The full grid with ranges over seeds is in All numbers.</p>")
    # ---------------- compare: CKA and the averaged operator
    peak = lambda pre, d, sites: {s: max(sites, key=lambda st: F.v(f"{pre}.{st}.d{d}.s{s}")) for s in SEEDS}
    pa = {d: peak("cka.act", d, ["in"] + SK) for d in range(3)}
    p192 = peak("cka.sl192", 2, SK)
    place = all(pa[2][s] == "l2" and pa[1][s] == "l3" and pa[0][s] == "lg" for s in SEEDS)
    rows_ = {f"{net}.{r}": (ks, ka) for net, r, ks, ka, _ in AVROWS}
    for key in ("cnn.k32", "cnn.k128"):          # CNN: averaged higher on depth 2 in every seed, by > 0.2; lower on class and depth 1
        ks, ka = rows_[key]
        assert F.v(f"{ka}.d2.lo") > F.v(f"{ks}.d2.hi") + .2 and all(F.v(f"{ka}.d{d}") < F.v(f"{ks}.d{d}") for d in (0, 1)), key
    ks, ka = rows_["fcn.k128"]
    assert F.v(f"{ka}.d2.lo") > F.v(f"{ks}.d2.hi") and F.v(f"{ka}.d1") < F.v(f"{ks}.d1")
    ks, ka = rows_["fcn.k32"]
    rev = [F.v(f"{ka}.d2.s{s}") > F.v(f"{ks}.d2.s{s}") for s in FSEEDS]
    assert F.v(f"{ka}.d2") < F.v(f"{ks}.d2") and any(rev) and not all(rev) and F.v(f"{ka}.d1.lo") > F.v(f"{ks}.d1.hi")
    VERD["cka_h"] = "CNN: the averaged Laplacian wins depth&nbsp;2, SLaTE class and depth&nbsp;1"
    pr = lambda key: f"<b>{tok(rows_[key][1] + '.d2')}</b>/{tok(rows_[key][0] + '.d2')}"
    VERD["cka"] = ("mixed", f"Depth&nbsp;2, averaged/SLaTE at K&nbsp;=&nbsp;24 and&nbsp;64: CNN {pr('cnn.k32')}, {pr('cnn.k128')}; "
                            f"fully&nbsp;connected {pr('fcn.k32')}, {pr('fcn.k128')}.")
    rowtxt = lambda ks, ka: "; ".join(f"{LN[d]} {rng(f'{ka}.d{d}')} against {rng(f'{ks}.d{d}')}" for d in range(3))
    ks, ka = rows_["fcn.k32"]
    assert F.v("avpeak.d2.drop.hi") == 0          # "its highest in every seed"
    VERD["cka_more"] = (
        f"<p><b>Averaged graph Laplacian.</b> The mean of the layers’ 15-NN random walks, its lowest eigenvectors and k-means: one clustering of the "
        f"probe inputs for the whole block of layers (Definitions). CoherentModes clusters these eigenvectors with SEBA; k-means is used here so that "
        f"the comparison with SLaTE has the same K and k. The two methods still differ: SLaTE weights its eigenvectors by heat (s = 1), rescales each "
        f"site’s graph and clusters (input, site) pairs; the averaged Laplacian has neither weighting nor scale and clusters inputs. Adjacent pairs "
        f"average two sites. SLaTE’s score is its mean over layers. Averaged against SLaTE, ranges over seeds: "
        + " ".join(f"{NETK[net]['name'][0].upper() + NETK[net]['name'][1:]}, {lab}: {rowtxt(ks_, ka_)}." for net, _, ks_, ka_, lab in AVROWS)
        + f"</p><p>SLaTE is ahead on CNN class and depth 1 at both readouts. On the fully connected network the averaged Laplacian is ahead on depth 1 "
        f"at K = 24, k = 32 and behind at K = 64, k = 128; on depth 2 it is ahead at K = 64, k = 128, and at K = 24, k = 32 the order depends on "
        f"the seed (averaged/SLaTE: " + ", ".join(f"{tok(f'{ka}.d2.s{s}')}/{tok(f'{ks}.d2.s{s}')}" for s in FSEEDS) + f", seeds {', '.join(FSEEDS)}): "
        f"one clustering of all {tok('f.nsites')} sites mixes layers where depth 2 is separated with layers where it is merged, and adjacent pairs "
        f"do better (Couple panel).</p>"
        f"<p>Through training (CNN, all layers, K = 24, k = 32) the averaged score of depth 2 reaches "
        f"{rng(f't.{LAST}.av.d2')} at the end, its highest in every seed, where SLaTE’s falls by {rng('peak.d2.drop')} "
        f"after its peak. Networks trained on fewer inputs: depth 2 {rng('fin.P4096.av.d2')} at P = {tok('net.L3.P4096.P')}, {rng('fin.P512.av.d2')} "
        f"at P = {tok('net.L3.P512.P')}.</p>"
        f"<p><b>Linear CKA</b> with the planted indicator matrices, a second per-layer baseline. Activations: peak layer per seed (seeds {', '.join(SEEDS)}): "
        f"depth 2 at {', '.join(SN[pa[2][s]] for s in SEEDS)}; depth 1 at {', '.join(SN[pa[1][s]] for s in SEEDS)}; class at "
        f"{', '.join(SN[pa[0][s]] for s in SEEDS)}. CKA of one layer’s SLaTE coordinates: at K = 192 depth 2 peaks at "
        f"{', '.join(SN[p192[s]] for s in SEEDS)}. Linear CKA of K coordinates with G balanced groups cannot exceed "
        f"√(K / (G − 1)): {tok('cka.ceil.d1')} for depth 1 and {tok('cka.ceil.d2')} for depth 2 at K = 24, so the depth-2 line "
        f"({', '.join(rng(f'cka.sl24.{st}.d2') for st in SK)} from layer 1 to the logits) is at its ceiling from layer 2 on and cannot show a peak there. "
        f"With K = 192 it is {', '.join(rng(f'cka.sl192.{st}.d2') for st in SK)}. Values with the parent’s mean removed are in All numbers.</p>"
        + '<div class="rp-row rp-n2">'
        + rep.plot(fig_cka("act", W2L), "line = one planted level · dot = one seed", "CNN: linear CKA of activations")
        + rep.plot(fig_cka("sl", W2R), "solid: K = 24 · dotted: K = 192 · dashed: rank ceiling", "CNN: linear CKA of SLaTE coordinates")
        + "</div>")
    # ---------------- claims the text makes
    assert flat and drop_all and place, (flat, drop_all, place)
    for s in SEEDS:   # K = 24 depth-2 CKA at its ceiling from layer 2 on, below it at layer 1
        assert all(F.v(f"cka.sl24.{st}.d2.s{s}") >= F.v("cka.ceil.d2") - .01 for st in SK[1:]), s
        assert pa[2][s] == "l2" and p192[s] == "l2", s
    assert F.v("set.knn30.lg.d2.hi") < F.v("set.def.lg.d2.lo")
    assert F.v("set.c01.l1.d1.hi") < F.v("set.c01.lg.d1.lo")
    assert flat and fcn_follows, (flat, fcn_follows)
    assert F.v("avpeak.d2.drop.hi") < .05 < F.v("peak.d2.drop.lo")
    for s in SEEDS:   # depth 1 rises while depth 2 falls after its peak
        pk = round(F.v(f"peak.d2.step.s{s}"))
        assert F.v(f"t.s{s}.{pk}.sl.d1") + .1 < F.v(f"t.s{s}.{LAST}.sl.d1"), s
    # ---------------- answer and card
    VERD["answer"] = ANSWER()
    VERD["card_numbers"] = [
        f"default SLaTE clusters at the end of training, within-parent AMI, mean of {tok('rhm.nseeds')} seeds: class {tok('end.slm.d0')}, depth 1 {tok('end.slm.d1')}, depth 2 {tok('end.slm.d2')}",
        f"k-means on activations (planted k): depth 2 {tok('end.act.l2.d2')} at layer 2, depth 1 {tok('end.act.l3.d1')} at layer 3, class {tok('end.act.lg.d0')} at the logits",
        f"CNN without the logits, SLaTE's depth 2 at layer 2 is {tok('set.nologits.l2.d2')}; with layers shuffled, {tok('set.permt.l2.d2')}",
        f"P* = {tok('grid.rmin')}–{tok('grid.rmax')} P₀ over {tok('grid.ng')} grammars and {tok('rhm.nseeds')} seeds; test error {tok('net.L3.P16384.err')} at P = {tok('rhm.ratio')} P₀",
        f"fully connected network: SLaTE's depth 2 is {tok('f.set.def.l2.d2')} at layer 2 and {tok('f.set.def.lg.d2')} at the logits; averaged graph Laplacian on the CNN, depth 2: {tok('av.k32.all.d2')} against SLaTE's {tok('kk.K24.k32.d2')}",
    ]


def ANSWER():
    return ("<strong>Partly: default SLaTE finds class and depth&nbsp;1, not depth&nbsp;2, and clusters CNN layers alike. "
            "k-means (planted&nbsp;k) and averaged Laplacians match or beat it nearly everywhere.</strong>")


def card():
    c = {"answer": re.sub(r"<[^>]+>", "", VERD["answer"]),
         "numbers": VERD["card_numbers"],
         "figure": fig_card()}
    return {"card": c, "pins": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (SRC, SRC2)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    data_facts()
    texts()
    page = rep.report(ENTRY, TITLE, VERD["answer"], [rep.GRAPH, rep.COUPLE, rep.CLUSTER, rep.COMPARE], summary(), panels(), numbers(), definitions(),
                      links(), PRE, phi=PHI)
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
