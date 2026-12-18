"""Report `coupling`: must the coupling between layers be imposed?

Six ways of embedding one network's layers jointly (plus one static construction, a row of the table only), in one
notation, compared on the six ResNet-20s of the talk: how much each embedding changes from the stem to residual block 9,
where along depth it changes, whether the networks rank the same, and how the talk's answer depends on its coupling t.

Every number is read from the saved outputs of cms/ (repository root); nothing is typed here:
    cms/out/results.json         supra-Laplacian (E0), its t sweep (E2), the transfer-operator chains (E3)
    cms/out/chain_results.json   the all-pairs embeddings
    cms/out/depth_change.json    per construction: stem-to-block-9 change, change per link, D from the reference per layer
                                 (written by `cms/depth_change_fig.py compute` from the stored embeddings)
    cms/out/equiv.json           the symmetric chain against the supra-Laplacian unscaled at t = 1/2 (U) and the talk with
                                 c_l replaced by its mean (Cm), per network and layer (`cms/equiv.py`)
    cms/out/end_slices.json      check of the chain's end-slice identity f_1 = Q_1^T f_2 / lambda (`cms/end_slices.py`)
    cms/IDEAS.md                 the scope of the first-order argument (section IV.D)
    spacetime.py                 SCALE_R, the number of eigenvalues in each layer's scale c_l
The two animations in site/assets/fig/coupling/ are drawn by `cms/site_gifs.py`.

    uv run python site/xsite/gen_rep_coupling.py            # writes the fragment, the facts and the card
    uv run python site/xsite/gen_rep_coupling.py --check    # exit 1 if any of the three is out of date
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
from rep import COL, C, L, T, arrow, f1, formula, rnd, sub, sup, svg  # noqa: E402

ROOT = rep.ROOT
ENTRY, PRE = "coupling", "rc"
TITLE = "Must the coupling between layers be imposed?"
PAGE = ROOT / f"site/content/experiments/{ENTRY}.html"
OUT_FACTS = ROOT / f"site/assets/x/{ENTRY}.facts.json"
OUT_CARD = ROOT / f"site/assets/x/{ENTRY}.json"
GH = "https://github.com/CharlesR-W/DepthEmbedding/blob/talk-tab/"
SRC = {"results": ROOT / "cms/out/results.json", "chain": ROOT / "cms/out/chain_results.json",
       "depth": ROOT / "cms/out/depth_change.json", "equiv": ROOT / "cms/out/equiv.json",
       "ends": ROOT / "cms/out/end_slices.json", "ideas": ROOT / "cms/IDEAS.md", "st": ROOT / "spacetime.py"}
R = json.loads(SRC["results"].read_text())
CR = json.loads(SRC["chain"].read_text())
DC = json.loads(SRC["depth"].read_text())
EQ = json.loads(SRC["equiv"].read_text())
ES = json.loads(SRC["ends"].read_text())
IDEAS = SRC["ideas"].read_text()
F = rep.Facts(ENTRY)

# ---------------------------------------------------------------- networks (labels and colours of the report kit)
REF = R["ref"]
NETS = R["nets"]
assert REF == "c10-s0" and NETS[0] == REF and CR["reference"] == REF
OTHERS = NETS[1:]
NL = {"c10-s0": "reference (CIFAR-10, seed 0)", "c10-s1": "second seed", "in32-s0": "ImageNet 32 × 32", "c100-s0": "CIFAR-100",
      "svhn-s0": "SVHN", "init-s0": "untrained", "shuffled": "images shuffled"}
NC = {"c10-s0": rep.NET_COLOUR["c10_s0"], "c10-s1": rep.NET_COLOUR["c10_s1"], "in32-s0": "var(--x-set-in32)",
      "c100-s0": rep.NET_COLOUR["c100_s0"], "svhn-s0": rep.NET_COLOUR["svhn_s0"], "init-s0": rep.NET_COLOUR["init_s0"],
      "shuffled": COL["null"]}
ND = {"init-s0": rep.NET_DASH["init_s0"], "shuffled": "5 3"}

# ---------------------------------------------------------------- the constructions (keys of depth_change.json)
CONS = ["sep", "supra", "lit", "sym", "allg", "allp"]
CKEY = {"sep": "own layer eigvecs (no coupling)", "supra": "supra t*", "lit": "chain literal", "sym": "chain symmetric",
        "allg": "all-pairs global", "allp": "all-pairs local"}
CN = {"sep": "each layer separately", "supra": "supra-Laplacian, t = t* (the talk)", "lit": "adjacent layers, literal link",
      "sym": "adjacent layers, symmetric link", "allg": "all pairs, one variance budget", "allp": "all pairs, standardised per layer"}
CS = {"sep": "each layer separately", "supra": "supra-Laplacian (talk)", "lit": "adjacent, literal", "sym": "adjacent, symmetric",
      "allg": "all pairs, one budget", "allp": "all pairs, per layer"}
CC = {"sep": COL["null"], "supra": COL["default"], "lit": "var(--x-set-veh)", "sym": "var(--x-set-c100c)",
      "allg": "var(--x-set-anim)", "allp": "var(--x-set-anim)"}
CDASH = {"sep": "5 3", "allp": "2 3"}
ROWID = {"sep": "0", "supra": "1", "lit": "2a", "sym": "2b", "allg": "3a", "allp": "3b", "cms": "4"}

LAYERS = R["layers"]
NLAY = len(LAYERS)
assert LAYERS == ["stem"] + [f"b{i}" for i in range(1, NLAY)] == CR["layers"]
LN = ["stem"] + [f"residual block {i}" for i in range(1, NLAY)]
LINKS = [f"{'stem' if i == 0 else i}→{i + 1}" for i in range(NLAY - 1)]


def src(name, path):
    return f"{SRC[name].relative_to(ROOT)}: {path}"


def fx(key, value, places=3, source="", text=None, tier="P"):
    F.new(key, value, text if text is not None else rnd(value, places), source, tier)
    return F.tok(key)


tok, ft = F.tok, F.t


def sci(x):
    """1.02e-14 -> ('1.0', '−14'): mantissa and exponent, each a fact of its own (fact text is escaped, so no <sup> in it)."""
    m, e = f"{x:.1e}".split("e")
    return m, str(int(e)).replace("-", "−")


def fsci(key, value, source):
    m, e = sci(value)
    F.new(key, value, f"{m}e{e}", source, "P")
    F.new(key + ".m", value, m, source + " (mantissa)", "P")
    F.new(key + ".e", value, e, source + " (exponent of 10)", "P")


def tsci(key):
    return f"{tok(key + '.m')} × 10<sup>{tok(key + '.e')}</sup>"


# ---------------------------------------------------------------- data
def vs_ref(c, n):
    return DC["vs_ref"][CKEY[c]][n]


def mean(v):
    return sum(v) / len(v)


def order_ok(vals):
    """The talk's ranking: second seed < ImageNet, CIFAR-100 (either order) < SVHN < untrained < shuffled."""
    a, b = vals["in32-s0"], vals["c100-s0"]
    return vals["c10-s1"] < min(a, b) and max(a, b) < vals["svhn-s0"] < vals["init-s0"] < vals["shuffled"]


V = {}


def facts():
    fx("n", CR["N"], 0, src("chain", "N"))
    fx("k", R["K"], 0, src("results", "K"))
    fx("L", NLAY, 0, src("results", "len(layers)"))
    scale_r = int(re.search(r"^SCALE_R = (\d+)", SRC["st"].read_text(), re.M).group(1))
    fx("scale_r", scale_r, 0, src("st", "SCALE_R"))
    keys = ["c10-s1", "in32-s0", "c100-s0", "svhn-s0", "init-s0", "shuffled"]
    # change through depth, every network
    for c in CONS:
        for n in NETS:
            fx(f"sb9.{c}.{n}", DC[n][CKEY[c]]["stem_vs_b9"], 3, src("depth", f"{n}/{CKEY[c]}/stem_vs_b9"))
            fx(f"adjm.{c}.{n}", DC[n][CKEY[c]]["adjacent_mean"], 3, src("depth", f"{n}/{CKEY[c]}/adjacent_mean"))
        for i, v in enumerate(DC[REF][CKEY[c]]["adjacent"]):
            fx(f"link.{c}.{i}", v, 3, src("depth", f"{REF}/{CKEY[c]}/adjacent[{i}]"))
        for n in keys:
            vr = vs_ref(c, n)
            fx(f"mean.{c}.{n}", mean(vr), 3, src("depth", f"vs_ref/{CKEY[c]}/{n}, mean over layers"))
            for l, v in enumerate(vr):
                fx(f"vr.{c}.{n}.{l}", v, 3, src("depth", f"vs_ref/{CKEY[c]}/{n}[{l}]"))
    # range of the stem-to-block-9 change over the six networks
    for c in CONS:
        vals = [DC[n][CKEY[c]]["stem_vs_b9"] for n in NETS]
        fx(f"sb9.{c}.lo", min(vals), 3, src("depth", f"*/{CKEY[c]}/stem_vs_b9, min over networks"))
        fx(f"sb9.{c}.hi", max(vals), 3, src("depth", f"*/{CKEY[c]}/stem_vs_b9, max over networks"))
    V["init_least"] = all(min(NETS, key=lambda n: DC[n][CKEY[c]]["stem_vs_b9"]) == "init-s0" for c in CONS)
    assert V["init_least"]
    # recomputed D-from-reference against the curves saved by the runs themselves
    saved = {"supra": R["E0"]["D"], "lit": R["E3"]["a"]["D"], "sym": R["E3"]["b"]["D"], "allg": CR["distances"]["global"],
             "allp": CR["distances"]["local"]}
    diff = max(abs(a - b) for c, s in saved.items() for n in keys for a, b in zip(s[n], vs_ref(c, n)))
    assert diff < 1e-4, diff
    fx("recheck", diff, 5, "max |D| difference, depth_change.json vs_ref against results.json E0/E3 D and chain_results.json distances")
    # the talk's curves, reproduced
    fx("base.err", max(R["E0"]["max_abs_D_vs_talk"].values()), 5, src("results", "E0/max_abs_D_vs_talk, max over networks"))
    for n in NETS:
        fx(f"tstar.{n}", R["E0"]["tstar"][n], 2, src("results", f"E0/tstar/{n}"))
    # ranking of the networks by the layer mean of D, per construction
    ranks = {}
    for c in CONS:
        m = {n: mean(vs_ref(c, n)) for n in keys}
        assert order_ok(m), (c, m)
        ranks[c] = m["in32-s0"] < m["c100-s0"]
    V["in32_first"] = ranks
    gaps = {c: abs(mean(vs_ref(c, "in32-s0")) - mean(vs_ref(c, "c100-s0"))) for c in CONS}
    fx("gap.supra", gaps["supra"], 4, src("depth", "vs_ref/supra t*: |layer-mean D, ImageNet − CIFAR-100|"))
    fx("gap.others.lo", min(v for c, v in gaps.items() if c != "supra"), 3, src("depth", "vs_ref, other constructions: min gap"))
    fx("gap.others.hi", max(v for c, v in gaps.items() if c != "supra"), 3, src("depth", "vs_ref, other constructions: max gap"))
    assert gaps["supra"] < min(v for c, v in gaps.items() if c != "supra")
    # per-layer exceptions to that ranking
    exc = []
    for c in CONS:
        for l in range(NLAY):
            if not order_ok({n: vs_ref(c, n)[l] for n in keys}):
                exc.append((c, l))
    V["exc"] = exc
    fx("exc.n", len(exc), 0, "number of (construction, layer) cells where the per-layer D breaks the ranking")
    fx("cells", len(CONS) * NLAY, 0, "constructions × layers")
    # block 9, the talk against the chains
    for c in ("supra", "lit", "sym", "allg", "allp"):
        for n in ("in32-s0", "c100-s0"):
            fx(f"b9.{c}.{n}", vs_ref(c, n)[NLAY - 1], 2, src("depth", f"vs_ref/{CKEY[c]}/{n}[{NLAY - 1}]"))
    # where along depth: the reference network's links
    adj = {c: DC[REF][CKEY[c]]["adjacent"] for c in CONS}
    peak = {c: max(range(NLAY - 1), key=lambda i: adj[c][i]) for c in CONS}
    V["peak"] = peak
    for c in ("supra", "lit", "sym"):
        assert peak[c] in (3, 4), (c, peak[c])
    for c in ("lit", "sym"):
        assert max(adj[c][0], adj[c][-1]) < 0.1 * adj[c][peak[c]], c
    for c in ("allg", "allp"):
        assert peak[c] in (0, NLAY - 2) and max(adj[c]) < min(adj["supra"][3:6]), c
    fx("link.chain.ends.hi", max(adj[c][i] for c in ("lit", "sym") for i in (0, NLAY - 2)), 3,
       src("depth", f"{REF}/chain literal|symmetric/adjacent, max of the first and last link"))
    fx("link.all.hi", max(max(adj["allg"]), max(adj["allp"])), 3, src("depth", f"{REF}/all-pairs */adjacent, max"))
    fx("link.sep.lo", min(adj["sep"]), 3, src("depth", f"{REF}/own layer eigvecs/adjacent, min"))
    fx("link.sep.hi", max(adj["sep"]), 3, src("depth", f"{REF}/own layer eigvecs/adjacent, max"))
    # the t sweep (E2)
    e2 = R["E2"]
    ts = e2["t_over_tstar"]
    for i, t in enumerate(ts):
        fx(f"t.{i}", t, 3, src("results", f"E2/t_over_tstar[{i}]"))
        for n in keys:
            fx(f"e2.{n}.{i}", e2["mean_D_over_layers"][n][i], 3, src("results", f"E2/mean_D_over_layers/{n}[{i}]"))
        for n in NETS:
            fx(f"e2.A.{n}.{i}", e2["A"][n][i], 2, src("results", f"E2/A/{n}[{i}]"))
            fx(f"e2.B.{n}.{i}", e2["B"][n][i], 2, src("results", f"E2/B/{n}[{i}]"))
    for i in range(len(ts)):
        assert order_ok({n: e2["mean_D_over_layers"][n][i] for n in keys}), i
    fx("e2.nt", len(ts), 0, src("results", "len(E2/t_over_tstar)"))
    fx("e2.tlo", min(ts), 3, src("results", "E2/t_over_tstar, min"), f"1/{round(1 / min(ts))}")
    fx("e2.thi", max(ts), 0, src("results", "E2/t_over_tstar, max"))
    rng = e2["range_over_t_of_mean_D"]
    worst = max((n for n in rng if n != "shuffled"), key=rng.get)
    V["e2_worst"] = worst
    fx("e2.range.max", rng[worst], 2, src("results", f"E2/range_over_t_of_mean_D, max ({worst})"))
    seed = e2["mean_D_over_layers"]["c10-s1"]
    ib = min(range(len(ts)), key=lambda i: seed[i])
    V["e2_seed_best"] = ib
    fx("e2.seed.best_t", ts[ib], 2, src("results", "E2: t/t* at which the second seed's layer-mean D is lowest"))
    fx("e2.seed.best", seed[ib], 3, src("results", f"E2/mean_D_over_layers/c10-s1[{ib}]"))
    i1 = ts.index(1.0)
    V["e2_i1"] = i1
    # energy identity and solver checks
    fsci("id.err", R["E3"]["b"]["max_identity_err"], src("results", "E3/b/max_identity_err"))
    # same network, same layer: the symmetric chain against the talk's embedding
    be = R["E3"]["D_same_net"]["b_vs_e0"]
    allv = [v for n in NETS for v in be[n]]
    fx("same.lo", min(allv), 3, src("results", "E3/D_same_net/b_vs_e0, min over networks and layers"))
    fx("same.hi", max(allv), 3, src("results", "E3/D_same_net/b_vs_e0, max over networks and layers"))
    for l, v in enumerate(be[REF]):
        fx(f"same.ref.{l}", v, 3, src("results", f"E3/D_same_net/b_vs_e0/{REF}[{l}]"))
    # the scope of the first-order argument, as written in cms/IDEAS.md IV.D
    m = re.search(r"(Twenty|\d+) random chains .*?\(\$N=(\d+),(\d+)\$, \$L=(\d+)\$–\$(\d+)\$.*?seed (\d+)\).*?"
                  r"Maximum absolute discrepancy.*?was \$([\d.]+)\\times10\^\{(-\d+)\}\$", IDEAS, re.S)
    assert m, "cms/IDEAS.md IV.D changed: update the regex"
    nch = 20 if m[1] == "Twenty" else int(m[1])
    fx("fo.chains", nch, 0, "cms/IDEAS.md IV.D: number of random chains")
    fx("fo.nlo", int(m[2]), 0, "cms/IDEAS.md IV.D: N (smallest)")
    fx("fo.nhi", int(m[3]), 0, "cms/IDEAS.md IV.D: N (largest)")
    fx("fo.llo", int(m[4]), 0, "cms/IDEAS.md IV.D: L (smallest)")
    fx("fo.lhi", int(m[5]), 0, "cms/IDEAS.md IV.D: L (largest)")
    fsci("fo.err", float(m[7]) * 10 ** int(m[8]), "cms/IDEAS.md IV.D: maximum absolute discrepancy")
    equiv_facts(keys)


EQK = {"talk": "D_talk_chainsym", "U": "D_U_chainsym", "Cm": "D_Cm_chainsym"}
EQN = {"talk": "the talk", "Cm": "talk without per-layer scaling", "U": "U: supra-Laplacian, unscaled, t = 1/2"}


def equiv_facts(keys):
    """The symmetric chain as a supra-Laplacian (cms/equiv.py), its end slices (cms/end_slices.py), and the tie counts."""
    se = lambda p: src("equiv", p)
    # equiv.json's talk-vs-chain curve is the one the run saved
    be = R["E3"]["D_same_net"]["b_vs_e0"]
    assert max(abs(a - b) for n in NETS for a, b in zip(EQ[n]["D_talk_chainsym"], be[n])) < 1e-3
    means = {}
    for n in NETS:
        for k, key in EQK.items():
            v = EQ[n][key]
            for l, x in enumerate(v):
                fx(f"eq.{k}.{n}.{l}", x, 3, se(f"{n}/{key}[{l}]"))
            fx(f"eq.{k}.{n}.m", mean(v), 3, se(f"{n}/{key}, mean over layers"))
            fx(f"eq.{k}.{n}.lo", min(v), 3, se(f"{n}/{key}, min over layers"))
            fx(f"eq.{k}.{n}.hi", max(v), 3, se(f"{n}/{key}, max over layers"))
            means[k, n] = mean(v)
    closer = [n for n in NETS if means["U", n] < means["talk", n]]
    V["U_closer"] = closer
    V["U_not_closer"] = [n for n in NETS if n not in closer]
    fx("eq.U.closer", len(closer), 0, se("number of networks whose layer-mean D(U, chain) < D(talk, chain)"))
    fx("eq.nnets", len(NETS), 0, "number of networks")
    V["closest"] = {n: min(EQK, key=lambda k: means[k, n]) for n in NETS}
    assert means["Cm", REF] < means["U", REF] < means["talk", REF]
    hi = max(max(EQ[n][key]) for n in NETS for key in EQK.values())
    assert hi < 0.25, hi
    # t equivalent per layer, reference network: t_l = 1/(2 c_l)
    q = EQ[REF]
    for l, (c, te) in enumerate(zip(q["c"], q["t_equiv"])):
        assert abs(te - 1 / (2 * c)) < 1e-4 * te  # c is stored rounded
        fx(f"teq.{l}", te, 2, se(f"{REF}/t_equiv[{l}] = 1/(2 c_l)"))
        fx(f"c.{l}", c, 3, se(f"{REF}/c[{l}]"))
    assert abs(q["tstar"] - R["E0"]["tstar"][REF]) < 1e-6
    body = q["t_equiv"][:-1]
    fx("teq.lo", min(body), 2, se(f"{REF}/t_equiv, min over stem … block 8"))
    fx("teq.hi", max(body), 2, se(f"{REF}/t_equiv, max over stem … block 8"))
    assert max(body) < q["tstar"] < q["t_equiv"][-1]
    # U's links and block 9, against the chain
    for c in ("U", "chainsym"):
        for i, v in enumerate(q["link"][c]):
            fx(f"eqlink.{c}.{i}", v, 4 if v < 0.01 else 3, se(f"{REF}/link/{c}[{i}]"))
    assert max(q["link"]["chainsym"][0], q["link"]["chainsym"][-1]) < min(q["link"]["U"][0], q["link"]["U"][-1])
    for n in OTHERS:
        v = EQ[n]["D_ref_U"]
        fx(f"refU.{n}.m", mean(v), 3, se(f"{n}/D_ref_U, mean over layers"))
        fx(f"refU.{n}.9", v[NLAY - 1], 2, se(f"{n}/D_ref_U[{NLAY - 1}]"))
    mU = {n: mean(EQ[n]["D_ref_U"]) for n in OTHERS}
    a, b = mU["in32-s0"], mU["c100-s0"]
    assert mU["c10-s1"] < min(a, b) and max(a, b) < mU["svhn-s0"] < mU["init-s0"]
    # end slices of the symmetric chain: f_1 = Q_1^T f_2 / lambda, f_L = Q_{L-1} f_{L-1} / lambda
    fsci("ends.err", max(max(v["stem"], v["block9"]) for v in ES.values()),
         src("ends", "max over networks of the relative error at the stem and at block 9"))
    assert set(ES) == set(NETS)
    # the second seed under the talk, layer by layer
    sv = vs_ref("supra", "c10-s1")
    fx("seed.lo", min(sv), 3, src("depth", "vs_ref/supra t*/c10-s1, min over layers"))
    fx("seed.hi", max(sv), 3, src("depth", "vs_ref/supra t*/c10-s1, max over layers"))
    # per-layer exceptions if ImageNet and CIFAR-100 must keep the talk's order
    c100_first = not V["in32_first"]["supra"]
    strict = 0
    for c in CONS:
        for l in range(NLAY):
            v = {n: vs_ref(c, n)[l] for n in keys}
            pair_ok = (v["c100-s0"] < v["in32-s0"]) == c100_first
            if not (order_ok(v) and pair_ok):
                strict += 1
    fx("exc.strict", strict, 0, "cells breaking the ranking with ImageNet and CIFAR-100 in the talk's order")
    # the t sweep: values of t at which the pair is in the other order than at t*
    e2 = R["E2"]["mean_D_over_layers"]
    o = [e2["in32-s0"][i] < e2["c100-s0"][i] for i in range(len(R["E2"]["t_over_tstar"]))]
    fx("e2.swap", sum(x != o[V["e2_i1"]] for x in o), 0, src("results", "E2: values of t with ImageNet, CIFAR-100 ordered unlike at t*"))


# ---------------------------------------------------------------- small drawing helpers
def sheet(x, top=14, bot=60, w=6, cls=True):
    return (f'<path d="M{f1(x - w)},{f1(top + w)} L{f1(x + w)},{f1(top)} V{f1(bot - w)} L{f1(x - w)},{f1(bot)} Z" class="fr-sheet" '
            'style="fill:color-mix(in srgb, var(--fg) 7%, transparent);stroke:var(--mute);stroke-width:1.2"/>')


GLYPH_Y = [[25, 37, 49], [24, 38, 48], [26, 36, 50], [25, 37, 49]]


def glyph(kind):
    """The links of one construction, drawn on four layer sheets with three images each."""
    W, Ht = 156, 70
    X = [22 + 37 * k for k in range(4)]
    b = []
    for x in X:
        b.append(sheet(x))
    Y = GLYPH_Y if kind != "cms" else [GLYPH_Y[0]] * 4
    line = lambda x1, y1, x2, y2, w=1.2, op=.8, dash="": L(x1, y1, x2, y2, f"stroke:var(--fg);stroke-width:{w};opacity:{op};"
                                                            f"stroke-linecap:round;{dash}")
    if kind == "supra":
        for k in range(3):
            for i in range(3):
                b.append(line(X[k], Y[k][i], X[k + 1], Y[k + 1][i], 1.6, .85))
        b.append(T((X[1] + X[2]) / 2, 9, "t", "xch-end", "middle", "font:italic 12px var(--serif);fill:var(--fg)"))
    if kind in ("lit", "sym", "allg", "allp"):
        for k in range(3):
            for i in range(3):
                for j in range(3):
                    if abs(i - j) <= 1:
                        b.append(line(X[k], Y[k][i], X[k + 1], Y[k + 1][j], .9, .55))
    if kind == "lit":
        for k in range(3):
            b.append(arrow(X[k] + 10, 66, X[k + 1] - 10, 66, "var(--ink-2)", 1, 5))
    if kind in ("allg", "allp"):
        for a, c in ((0, 2), (1, 3), (0, 3)):
            h = 6 + 4 * (c - a)
            b.append(f'<path d="M{f1(X[a])},{f1(Y[a][0])} Q{f1((X[a] + X[c]) / 2)},{f1(Y[a][0] - h * 2.2)} {f1(X[c])},{f1(Y[c][0])}" '
                     'style="fill:none;stroke:var(--fg);stroke-width:.9;opacity:.55"/>')
    if kind == "cms":
        for k in range(3):
            b.append(T((X[k] + X[k + 1]) / 2, 42, "=", "xch-end", "middle", "font-size:14px;fill:var(--ink-2)"))
    for k in range(4):
        for i in range(3):
            b.append(C(X[k], Y[k][i], 3.6, rep.RS.CLS(i),
                       "stroke:var(--bg);stroke-width:1"))
    alt = {"sep": "four layer sheets, no links", "supra": "identity links joining each image to itself in the next layer, strength t",
           "lit": "each image linked to its neighbours in the next layer by the walk, in the direction of depth",
           "sym": "each image linked to its neighbours in the next layer by the walk, the same in both directions",
           "allg": "walk links between adjacent layers and between every pair of layers further apart",
           "allp": "walk links between adjacent layers and between every pair of layers further apart",
           "cms": "the same image positions in every layer"}[kind]
    return svg(W, Ht, "Links: " + alt, 156, b)


def dash_css(d):
    return f"stroke-dasharray:{d};" if d else ""


def legend(items, width=2.4):
    """HTML legend: [(label, colour, dash)]."""
    out = []
    for lab, col, d in items:
        out.append(f'<span style="display:inline-flex;align-items:center;gap:5px;margin:0 14px 2px 0;white-space:nowrap">'
                   f'<svg width="20" height="8" aria-hidden="true"><line x1="1" y1="4" x2="19" y2="4" style="stroke:{col};'
                   f'stroke-width:{width};stroke-linecap:round;{dash_css(d)}"/></svg>'
                   f'<span style="color:{col if col != COL["null"] else "var(--ink-2)"}">{lab}</span></span>')
    return f'<div style="font:12px/1.5 var(--sans);margin:6px 0 0">{"".join(out)}</div>'


def dots_legend(nets):
    out = []
    for n in nets:
        out.append(f'<span style="display:inline-flex;align-items:center;gap:5px;margin:0 14px 2px 0;white-space:nowrap">'
                   f'<svg width="10" height="10" aria-hidden="true"><circle cx="5" cy="5" r="3.8" style="fill:{"var(--bg)" if n == REF else NC[n]};'
                   f'stroke:{NC[n]};stroke-width:1.6"/></svg>'
                   f'<span style="color:{NC[n] if NC[n] != COL["null"] else "var(--ink-2)"}">{NL[n]}</span></span>')
    return f'<div style="font:12px/1.5 var(--sans);margin:6px 0 0">{"".join(out)}</div>'


def wide(html_, minw=640):
    return f'<div style="overflow-x:auto"><div style="min-width:{minw}px">{html_}</div></div>'


# ---------------------------------------------------------------- the summary: one notation for every construction
def mth(s):
    return f"\\({s}\\)"


TABLE_ROWS = [
    ("sep", "Each layer separately",
     mth(r"\min \operatorname{tr}(F_l^\top H_l F_l)"), mth(r"F_l^\top F_l = I_K") + " each \\(l\\)",
     "no links", "each layer’s eigenvectors"),
    ("supra", "Supra-Laplacian at \\(t = t^*\\) (the talk)",
     mth(r"\min \sum_l \operatorname{tr}(F_l^\top H_l F_l)") + "<br>" + mth(r"\quad + \, t \sum_l \lVert F_{l+1} - F_l \rVert_F^2"),
     mth(r"\sum_l F_l^\top F_l = I_K"),
     "identity links of strength \\(t\\), set to \\(t^*\\); scales \\(c_l\\)", "the embedding"),
    ("lit", "Adjacent layers, literal link (Trower et al.)",
     mth(r"\max \sum_l \operatorname{tr}(f_l^\top M_l f_{l+1})"),
     mth(r"\sum_l d_l f_l^\top f_l = I_K") + "<br>" + mth(r"F_l = d_l^{1/2} f_l"),
     "adjacent pairs; link = the earlier layer’s walk", "embedding; the link is the walk itself, so the roughness–mismatch trade-off is fixed, not tuned"),
    ("sym", "Adjacent layers, symmetric link",
     mth(r"\max \sum_l \operatorname{tr}(f_{l+1}^\top M_{l+1}^{1/2} M_l^{1/2} f_l)"), "as 2a",
     "adjacent pairs; half a walk step at each end", "as 2a"),
    ("allg", "All pairs, one variance budget",
     mth(r"\max \sum_{l \lt m} \operatorname{tr}(F_l^\top R_{lm} F_m)"), mth(r"\sum_l F_l^\top F_l = I_K"),
     "every pair, equal weight", "link strengths; each layer’s share of variance (how much of the one budget \\(\\sum_l F_l^\\top F_l\\) each layer takes)"),
    ("allp", "All pairs, standardised per layer", "as 3a", mth(r"F_l^\top F_l = I_K / L") + " each \\(l\\)",
     "every pair, equal weight; equal variance per layer", "link strengths"),
    ("cms", "Weighted average of the layers (Coifman, Marshall, Steinerberger)",
     mth(r"\min_U \max_l \operatorname{tr}(U^\top H_l U)") + "<br>" + mth(r"F_l = U") + " every \\(l\\)",
     mth(r"U^\top U = I_K"), "one embedding for all layers", "layer weights"),
]


def rank_cell(c):
    """Every construction passed order_ok (ImageNet and CIFAR-100 unordered) in facts()."""
    return "(the talk)" if c == "supra" else "yes"


def summary_table():
    head = ["", "links", "objective", "constraint", "imposed by us", "derived",
            "change, stem → block 9 (reference network)", "ranks networks as the talk? (ImageNet ≈ CIFAR-100)"]
    rows = []
    for c, name, obj, con, imp, der in TABLE_ROWS:
        if c == "cms":
            ch, rk = "none (static)", "not measured here"
        else:
            ch, rk = tok(f"sb9.{c}.{REF}"), rank_cell(c)
        rows.append([f'<span style="white-space:nowrap">{ROWID[c]}</span> {name}', glyph(c), obj, con, imp, der, ch, rk])
    th = "".join(f"<th>{h}</th>" for h in head)
    cls = lambda j: ' class="rp-glyph"' if j == 0 else (' class="rp-out"' if j == 5 else (' class="rp-math"' if j in (1, 2) else ""))
    tr = "".join("<tr><th>" + r[0] + "</th>" + "".join(f"<td{cls(j)}>{x}</td>" for j, x in enumerate(r[1:])) + "</tr>"
                 for r in rows)
    return f'<table class="x-mini rp-table rp-notation"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'


def notation():
    return (f'<p class="x-scope">\\(l = 1,\\dots,L\\): layers (\\(L = {tok("L")}\\): stem, residual blocks 1–9). '
            f'\\(N = {tok("n")}\\) probe images, \\(K = {tok("k")}\\) coordinates. '
            "\\(F_l\\): the \\(N \\times K\\) coordinates of the images at layer \\(l\\). "
            "\\(P_l\\): layer \\(l\\)’s 15-nearest-neighbour walk (symmetric, doubly stochastic); "
            "\\(M_l = (I + P_l)/2\\), the lazy walk; \\(H_l = (I - M_l)/c_l\\), with \\(c_l\\) the mean of the "
            f"{tok('scale_r')} smallest nonzero eigenvalues of \\(I - M_l\\). "
            "\\(R_{lm} = M_l^{1/2} M_{l+1} \\cdots M_{m-1} M_m^{1/2}\\): the walk from layer \\(l\\) to \\(m\\). "
            "\\(t\\): coupling strength; \\(t^*\\): the talk’s value. Every column of every \\(F_l\\) has mean zero. "
            "Chains (rows 2a, 2b): \\(d_l\\) = number of links at layer \\(l\\) (1 at the stem and block 9, 2 otherwise); "
            "\\(f_l\\) is the chain’s own slice and \\(F_l = d_l^{1/2} f_l\\) the one compared. "
            "Not a row: <b>U</b>, the supra-Laplacian with every \\(c_l = 1\\) and \\(t = 1/2\\), which row 2b approximates (next panel). "
            "Change: \\(D\\) between the embedding’s stem and block-9 slices (0 = same up to rotation). It is the column to read "
            "because a per-layer embedding exists to give coordinates that differ between layers: 0 is one static embedding (row 4), "
            "and each layer separately (row 0) is the most change possible with no coupling.</p>")


def summary():
    fig = (f'<figure class="rp-sch" id="{PRE}-summary"><figcaption><b>Seven ways to embed the layers jointly, in one notation</b>'
           f'<span class="rp-kind">definitions and results</span></figcaption>\n'
           + wide(summary_table(), 980) + "\n" + notation() + "\n</figure>")
    return f'<div class="rp-row rp-n1">\n{fig}\n</div>'


# ---------------------------------------------------------------- panel 1: does the embedding change through depth?
def sch_D():
    W, Ht = 330, 196
    b = []
    xa, xb = 70, 250
    pos_a = [(-14, 40), (8, 52), (-4, 70), (12, 86), (-10, 98)]
    pos_b = [(10, 44), (-12, 58), (6, 74), (-8, 84), (12, 100)]
    for x, pos, lab in ((xa, pos_a, "stem, " + "F" + sub("1")), (xb, pos_b, "residual block 9, " + "F" + sub("L"))):
        b.append(f'<path d="M{x - 26},{36} L{x + 26},{24} V{110} L{x - 26},{122} Z" class="fr-sheet" '
                 'style="fill:color-mix(in srgb, var(--fg) 7%, transparent);stroke:var(--mute);stroke-width:1.4"/>')
        for i, (dx, y) in enumerate(pos):
            b.append(C(x + dx, y, 5, f"var(--c-class-{[3, 1, 0, 3, 1][i]})", "stroke:var(--bg);stroke-width:1.2"))
        b.append(T(x, 140, lab, "xch-end", "middle"))
    b.append(arrow(xa + 34, 72, xb - 34, 72, "var(--ink-2)", 1.5))
    b.append(T((xa + xb) / 2, 64, "same network", "xch-end", "middle"))
    b.append(formula(W / 2, 170, f"D = ‖F{sub('1')}F{sub('1')}{sup('⊤')} − F{sub('L')}F{sub('L')}{sup('⊤')}‖² / "
                                 f"(‖F{sub('1')}F{sub('1')}{sup('⊤')}‖² + ‖F{sub('L')}F{sub('L')}{sup('⊤')}‖²)", "middle", 13))
    b.append(T(W / 2, 188, "each slice scaled to unit norm · 0 = same up to rotation", "xch-end", "middle"))
    return svg(W, Ht, "Schematic: the same network's embedding at the stem and at residual block 9, compared by the projector "
               "distance D, which is 0 when the two slices are the same up to a rotation of the coordinates.", 420, b)


def change_plot():
    rows = [(c, CS[c]) for c in CONS]
    cols = [{"title": "all six networks", "sub": "D(stem, residual block 9)", "lo": 0, "hi": 1, "ticks": [0, .25, .5, .75, 1],
             "series": [{"colour": NC[n], "get": (lambda c, n=n: F.v(f"sb9.{c}.{n}")), "label": None, "hollow": n == REF}
                        for n in NETS],
             "values": False, "refs": [(0, "static embedding")]},
            {"title": "reference network", "sub": "D(stem, residual block 9)", "lo": 0, "hi": 1, "ticks": [0, .5, 1],
             "get": lambda c: F.v(f"sb9.{c}.{REF}"), "fmt": lambda v: rnd(v, 3), "refs": [(0, "")]}]
    for col in cols[0]["series"]:
        del col["label"]
    lab = ("Dot plot: change of each construction's embedding between the stem and residual block 9, D, for six networks. "
           + "; ".join(f"{CS[c]}: reference {ft(f'sb9.{c}.{REF}')}, range {ft(f'sb9.{c}.lo')}–{ft(f'sb9.{c}.hi')}" for c in CONS) + ".")
    return rep.rowplot(rows, cols, label=lab, W=640, lw=186, rh=32, maxw=680, row_colour=lambda c: CC[c], default="supra",
                       breaks=[1]) + dots_legend(NETS)


# ---------------------------------------------------------------- panel 2: where along depth?
class LogFmt:
    def format(self, t):
        return f"{10 ** t:g}"


def ax_links():
    return {"pos": lambda v: v / (NLAY - 2), "ticks": [(i, LINKS[i], False) for i in range(NLAY - 1)],
            "label": "link: layer → next layer (stem → residual block 1, …, block 8 → 9)"}


def links_plot():
    series = []
    for c in CONS:
        pts = [(i, math.log10(F.v(f"link.{c}.{i}"))) for i in range(NLAY - 1)]
        series.append({"pts": pts, "colour": CC[c], "label": CS[c], "dash": CDASH.get(c), "dots": True,
                       "width": 2.4 if c == "supra" else 1.7})
    yax = {"lo": math.log10(0.003), "hi": 0, "ticks": [-2, -1, 0], "fmt": LogFmt(),
           "label": "D(layer, next layer), log scale", "sub": "reference network"}
    lab = ("Line chart, log scale: change D between consecutive layers, reference network, one line per construction. "
           + "; ".join(f"{CS[c]}: " + ", ".join(ft(f"link.{c}.{i}") for i in range(NLAY - 1)) for c in CONS) + ".")
    return rep.lineplot(series, ax_links(), yax, W=640, Ht=300, right=170, maxw=720, label=lab, leaders=True)


def ax_layers(label="layer"):
    """x = layer, ticks as in the tables: stem, 1 … 9."""
    ax = rep.ax_layer(tail=(), label=label, blocks="blocks 1–9")
    ax["ticks"] = [(l + 1, "stem" if l == 0 else str(l), False) for l in range(NLAY)]
    return ax


def net_legend(nets):
    return legend([(NL[n], NC[n], ND.get(n)) for n in nets], 2.2)


# ---------------------------------------------------------------- new panel: the chain as a supra-Laplacian
EQC = {"talk": COL["default"], "Cm": COL["default"], "U": "var(--x-set-c100c)"}
EQD = {"Cm": "5 3"}


def equiv_small(n, first=False):
    series = [{"pts": [(l + 1, F.v(f"eq.{k}.{n}.{l}")) for l in range(NLAY)], "colour": EQC[k], "dash": EQD.get(k),
               "width": 2.2 if k == "talk" else 1.8, "title": f"{EQN[k]}: " + ", ".join(ft(f"eq.{k}.{n}.{l}") for l in range(NLAY))}
              for k in EQK]
    yax = {"lo": 0, "hi": .25, "ticks": [0, .1, .2], "label": "D from the symmetric chain" if first else ""}
    lab = (f"{NL[n]}: D from the symmetric chain's embedding at each layer, same network. Layer means: "
           + ", ".join(f"{EQN[k]} {ft(f'eq.{k}.{n}.m')}" for k in EQK) + ".")
    s = rep.lineplot(series, ax_layers(), yax, W=300, Ht=200, right=10, top=22, maxw=360, label=lab)
    col = NC[n] if NC[n] != COL["null"] else "var(--ink-2)"
    return f'<div><div style="font:650 12.5px/1.3 var(--sans);color:{col};margin:0 0 2px">{NL[n]}</div>{s}</div>'


def equiv_grid():
    cells = "".join(equiv_small(n, i == 0) for i, n in enumerate(NETS))
    return (legend([(EQN[k], EQC[k], EQD.get(k)) for k in EQK])
            + f'<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:14px 18px;margin-top:8px">'
            + cells + "</div>")


# ---------------------------------------------------------------- panel 3: do the networks rank the same?
def rank_small(c, first=False):
    series = []
    for n in OTHERS + ["shuffled"]:
        series.append({"pts": [(l + 1, vs_ref(c, n)[l]) for l in range(NLAY)], "colour": NC[n], "dash": ND.get(n),
                       "width": 1.8, "title": f"{NL[n]}: " + ", ".join(ft(f"vr.{c}.{n}.{l}") for l in range(NLAY))})
    yax = {"lo": 0, "hi": 1, "ticks": [0, .5, 1], "label": "D from the reference" if first else ""}
    lab = (f"{CN[c]}: D from the reference network at each layer. Layer means: "
           + ", ".join(f"{NL[n]} {ft(f'mean.{c}.{n}')}" for n in OTHERS + ['shuffled']) + ".")
    s = rep.lineplot(series, ax_layers(), yax, W=300, Ht=210, right=10, top=22,
                     maxw=360, label=lab)
    return (f'<div><div style="font:650 12.5px/1.3 var(--sans);color:{CC[c] if c != "sep" else "var(--ink-2)"};margin:0 0 2px">'
            f'{ROWID[c]} · {CS[c]}</div>{s}</div>')


def rank_grid():
    cells = "".join(rank_small(c, i == 0) for i, c in enumerate(CONS))
    return (net_legend(OTHERS + ["shuffled"])
            + f'<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:14px 18px;margin-top:8px">'
            + cells + "</div>")


# ---------------------------------------------------------------- panel 4: does the talk's answer depend on t?
def t_plot():
    ts = R["E2"]["t_over_tstar"]
    keys = OTHERS + ["shuffled"]
    tick_t = [1 / 64, 1 / 16, 1 / 4, 1, 4, 16]
    tick_s = ["t*/64", "t*/16", "t*/4", "t*", "4 t*", "16 t*"]
    xax = rep.ax_t(tick_t, tick_s, default=1, label="coupling t / t* (log scale)")
    series = [{"pts": [(t, F.v(f"e2.{n}.{i}")) for i, t in enumerate(ts)], "colour": NC[n], "dash": ND.get(n), "label": NL[n],
               "width": 2 if n != "shuffled" else 1.6, "dots": n != "shuffled"} for n in keys]
    yax = {"lo": 0, "hi": 1, "ticks": [0, .25, .5, .75, 1], "label": "layer-mean D from the reference",
           "sub": "supra-Laplacian, every network at its own t*"}
    lab = ("Line chart: layer-mean D from the reference network against the coupling t / t*, log scale, one line per network. "
           + "; ".join(f"{NL[n]}: {ft(f'e2.{n}.0')} at t*/64, {ft('e2.' + n + '.' + str(V['e2_i1']))} at t*, "
                       f"{ft(f'e2.{n}.{len(ts) - 1}')} at 16 t*" for n in keys) + ".")
    under = lambda X, Y: [L(X(1), Y(1), X(1), Y(0), "stroke:var(--accent);stroke-width:1.2;stroke-dasharray:3 3")]
    return rep.lineplot(series, xax, yax, W=560, Ht=300, right=140, maxw=660, label=lab, under=under)


def ab_plot():
    ts = R["E2"]["t_over_tstar"]
    tick_t = [1 / 64, 1 / 16, 1 / 4, 1, 4, 16]
    tick_s = ["t*/64", "t*/16", "t*/4", "t*", "4 t*", "16 t*"]
    xax = rep.ax_t(tick_t, tick_s, default=1, label="coupling t / t* (log scale)")
    series = [{"pts": [(t, math.log10(F.v(f"e2.A.{REF}.{i}"))) for i, t in enumerate(ts)], "colour": "var(--accent)",
               "label": "A, within layers", "dots": True},
              {"pts": [(t, math.log10(F.v(f"e2.B.{REF}.{i}"))) for i, t in enumerate(ts)], "colour": "var(--ink-2)",
               "label": "B, between layers", "dots": True, "dash": "5 3"}]
    lo = math.floor(min(min(p[1] for p in s["pts"]) for s in series))
    hi = math.ceil(max(max(p[1] for p in s["pts"]) for s in series))
    yax = {"lo": lo, "hi": hi, "ticks": list(range(lo, hi + 1)), "fmt": LogFmt(), "label": "energy (log scale)",
           "sub": "reference network"}
    lab = ("Line chart, log scale: the two energies of the supra-Laplacian embedding against t / t*, reference network. A: "
           + ", ".join(ft(f"e2.A.{REF}.{i}") for i in range(len(ts))) + ". B: " + ", ".join(ft(f"e2.B.{REF}.{i}") for i in range(len(ts))) + ".")
    return rep.lineplot(series, xax, yax, W=460, Ht=250, right=130, maxw=560, label=lab)


# ---------------------------------------------------------------- panel 5: the embeddings layer by layer
def anim(file, alt):
    return (f'<div class="rp-paper"><img src="assets/fig/coupling/{file}" width="1000" height="650" loading="lazy" '
            f'alt="{alt}"></div>')


# ---------------------------------------------------------------- the page
def answer():
    return ("<strong>No, but little changes: linking adjacent layers by their own walks nearly reproduces the talk at a fixed "
            "coupling, and ranks networks alike.</strong>")


ENDS = "\\(f_1 = Q_1^\\top f_2/\\lambda\\) and \\(f_L = Q_{L-1} f_{L-1}/\\lambda\\)"


def names(ns):
    return ", ".join(NL[n] for n in ns)


def equiv_more():
    cl = V["closest"]
    by = {k: [n for n in NETS if cl[n] == k] for k in EQK}
    short = {"talk": "the talk", "Cm": "without scaling", "U": "U"}
    closest = "; ".join(f"{short[k]} for {names(ns)}" for k, ns in by.items() if ns)
    means = "; ".join(f"{NL[n]} {tok(f'eq.talk.{n}.m')} / {tok(f'eq.Cm.{n}.m')} / {tok(f'eq.U.{n}.m')}" for n in NETS)
    return (f"<p>Why (derivation in Definitions: the symmetric chain as a supra-Laplacian): where the walk barely smooths and at "
            f"interior layers, the chain’s energy is about \\(\\sum_l \\operatorname{{tr}}(F_l^\\top (I - M_l) F_l) + \\tfrac12 "
            f"\\sum_l \\lVert F_{{l+1}} - F_l\\rVert_F^2\\): U. The talk divides layer \\(l\\)’s roughness by \\(c_l\\), so the two "
            f"match at \\(t_l = 1/(2c_l)\\), a per-layer heuristic since each link spans two layers. Reference network: "
            f"\\(t_l\\) = {tok('teq.lo')}–{tok('teq.hi')} from the stem to block 8 and {tok(f'teq.{NLAY - 1}')} at block 9, where "
            f"\\(c_l\\) is smallest ({tok(f'c.{NLAY - 1}')}); the talk uses one \\(t^* = {tok(f'tstar.{REF}')}\\).</p>"
            f"<p>Which difference matters: “talk without per-layer scaling” keeps \\(t^*\\) and replaces every \\(c_l\\) by its "
            f"mean. Layer-mean D from the chain, talk / without scaling / U: {means}. Closest: {closest}. For the reference "
            f"network most of the gap is the per-layer scaling, not \\(t\\).</p>"
            f"<p>What U does not reproduce: the chain’s end slices. The first and last rows of the chain’s eigen-equation give "
            f"{ENDS}, with \\(Q_l = M_{{l+1}}^{{1/2}} M_l^{{1/2}}\\) (checked on all six networks: largest relative error "
            f"{tsci('ends.err')}, the float32 storage). The stem and block 9 are their neighbours carried one link by the walk. "
            f"Reference network, first and last link: U {tok('eqlink.U.0')} and {tok(f'eqlink.U.{NLAY - 2}')}, chain "
            f"{tok('eqlink.chainsym.0')} and {tok(f'eqlink.chainsym.{NLAY - 2}')}. U ranks the networks as the talk does "
            f"(layer-mean D from the reference: {', '.join(f'{NL[n]} {tok(f'refU.{n}.m')}' for n in OTHERS)}).</p>")


def panels():
    out = []
    nc = V["U_not_closer"]
    out.append(rep.panel(
        f"{PRE}-equiv", rep.COUPLE, "The chain is nearly the talk at a fixed coupling, without rescaling",
        figures=[rep.plot(equiv_grid(), "one line per construction · one chart per network · shared y axis",
                          "D from the symmetric chain, same network and layer")],
        verdict_=rep.verdict("held", f"U is closer to the chain than the talk on {tok('eq.U.closer')} of "
                                     f"{tok('eq.nnets')} networks{', not ' + names(nc) if nc else ''}."),
        more=equiv_more()))
    out.append(rep.panel(
        f"{PRE}-depth", rep.COUPLE, "Adjacent-layer couplings change as much as the talk’s; all pairs change less",
        figures=[rep.schematic(sch_D(), "Change through depth: one network, stem against block 9"),
                 rep.plot(change_plot(), "one dot = one network · open dot = reference network · ringed row = the talk",
                          "D(stem, residual block 9)")],
        verdict_=rep.verdict("held", f"Reference network: separately {tok(f'sb9.sep.{REF}')}, talk {tok(f'sb9.supra.{REF}')}, "
                                     f"adjacent {tok(f'sb9.lit.{REF}')}/{tok(f'sb9.sym.{REF}')}, all pairs "
                                     f"{tok(f'sb9.allg.{REF}')}/{tok(f'sb9.allp.{REF}')}."),
        more=(f"<p>Over the six networks: the talk {tok('sb9.supra.lo')}–{tok('sb9.supra.hi')}, the adjacent chains "
              f"{tok('sb9.lit.lo')}–{tok('sb9.lit.hi')} (literal) and {tok('sb9.sym.lo')}–{tok('sb9.sym.hi')} (symmetric), "
              f"all pairs {tok('sb9.allg.lo')}–{tok('sb9.allg.hi')} and {tok('sb9.allp.lo')}–{tok('sb9.allp.hi')}. "
              "The untrained network changes least under every construction. All pairs links distant layers directly, "
              "so its slices are pulled toward one shared embedding (Definitions: why all pairs drifts toward an average).</p>")))
    pk = V["peak"]
    out.append(rep.panel(
        f"{PRE}-where", rep.COUPLE, "Adjacent links change most mid-network; all pairs barely change anywhere",
        figures=[rep.plot(links_plot(), "one dot = one link · reference network", "Change from each layer to the next")],
        verdict_=rep.verdict("held", f"Chains peak at block {pk['lit']} → {pk['lit'] + 1} ({tok('link.lit.' + str(pk['lit']))}) "
                                     f"and stay ≤ {tok('link.chain.ends.hi')} at both ends; all pairs ≤ {tok('link.all.hi')}."),
        more=(f"<p>Layers embedded separately differ by {tok('link.sep.lo')}–{tok('link.sep.hi')} at every link: their "
              f"eigenvectors are unrelated across layers, so this line is the scale of no coupling. The talk’s change is "
              f"spread more evenly, also largest at block {pk['supra']} → {pk['supra'] + 1} ({tok('link.supra.' + str(pk['supra']))}). "
              f"The chains’ end links are small by construction: {ENDS} (first panel), so stem → 1 and 8 → 9 measure one walk "
              "step, not a change of layer. All pairs changes most at the two ends and least in the middle.</p>")))
    out.append(rep.panel(
        f"{PRE}-rank", rep.COMPARE, "Every construction ranks the networks alike; they disagree at block 9",
        figures=[rep.plot(rank_grid(), "one line per network · one chart per construction · shared y axis",
                          "D from the reference network, layer by layer")],
        verdict_=rep.verdict("held", f"Block 9, ImageNet / CIFAR-100: talk {tok('b9.supra.in32-s0')}/{tok('b9.supra.c100-s0')}, "
                                     f"U {tok('refU.in32-s0.9')}/{tok('refU.c100-s0.9')}, chain "
                                     f"{tok('b9.sym.in32-s0')}/{tok('b9.sym.c100-s0')}."),
        more=(f"<p>Ranked by the mean over layers, all six give second seed &lt; {{ImageNet, CIFAR-100}} &lt; SVHN &lt; untrained "
              f"&lt; shuffled. ImageNet and CIFAR-100 count as tied: {mid_order()} under all six, but by {tok('gap.supra')} under "
              f"the talk and {tok('gap.others.lo')}–{tok('gap.others.hi')} under the others. Layer by layer, the order with the "
              f"pair tied breaks in {tok('exc.n')} of {tok('cells')} cells, all in the first three layers: {exc_text()}; with "
              f"the pair in the talk’s order, in {tok('exc.strict')}. The chains part from the talk at block 9 because their "
              f"last slice is not free: block 9 is block 8 carried one link by the walk ({ENDS}, first panel), and the literal "
              f"chain never uses block 9’s walk. U, which has no such constraint, agrees with the talk there. These curves are "
              f"recomputed from the stored embeddings with the talk’s own control; they match the curves saved by the runs to "
              f"{tok('recheck')}.</p>")))
    nt = len(R["E2"]["t_over_tstar"]) - 1
    out.append(rep.panel(
        f"{PRE}-t", rep.COUPLE, "The talk’s ranking holds at every coupling from t*/64 to 16 t*",
        figures=[rep.plot(t_plot(), "one line per network · dashed = t*", "Supra-Laplacian, swept over t")],
        verdict_=rep.verdict("held", f"Order kept at all {tok('e2.nt')} values of t, with ImageNet and CIFAR-100 tied; "
                                     f"D moves ≤ {tok('e2.range.max')}."),
        more=(f"<p>The largest move is {NL[V['e2_worst']]}’s. ImageNet and CIFAR-100 are in the other order than at t* at "
              f"{tok('e2.swap')} of the {tok('e2.nt')} values. The second seed is closest to the reference at "
              f"{tok('e2.seed.best_t')} t* (D = {tok('e2.seed.best')}); the settings report, scoring subspace overlap on a "
              f"powers-of-two grid, finds the seeds closest at 4 t* (<a href=\"#experiments/rs-coupling\">settings: coupling</a>). "
              f"Below, the two energies the supra-Laplacian trades, shown to make \\(t\\) concrete: A = Σ<sub>l</sub> "
              f"tr(F<sub>l</sub><sup>⊤</sup>H<sub>l</sub>F<sub>l</sub>), roughness within layers, and B = Σ<sub>l</sub> "
              f"‖F<sub>l+1</sub> − F<sub>l</sub>‖², change between layers. From t*/64 to 16 t*, A rises from "
              f"{tok(f'e2.A.{REF}.0')} to {tok(f'e2.A.{REF}.{nt}')} and B falls from {tok(f'e2.B.{REF}.0')} to "
              f"{tok(f'e2.B.{REF}.{nt}')}, yet the ranking above holds. t* per network: "
              f"{', '.join(f'{NL[n]} {tok('tstar.' + n)}' for n in NETS)}.</p>"
              + ab_plot())))
    out.append(rep.panel(
        f"{PRE}-maps", rep.EMBED, "Layer by layer, the talk and the symmetric chain look alike",
        figures=[rep.plot('<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px">'
                          + anim("supra.webp", "Animation: the six networks' supra-Laplacian embeddings, coordinates 1 and 2, "
                                               "from the stem to residual block 9.")
                          + anim("adjacent_symmetric.webp", "Animation: the six networks' symmetric adjacent-chain embeddings, "
                                                            "coordinates 1 and 2, from the stem to residual block 9.") + "</div>",
                          "left: the talk · right: adjacent, symmetric link · coordinates 1–2, rotated onto the reference",
                          "The six networks, stem to block 9")],
        verdict_=rep.verdict("held", f"D between the two, same network and layer: {tok('same.lo')}–{tok('same.hi')}; "
                                     f"two seeds under the talk: {tok('seed.lo')}–{tok('seed.hi')}."),
        more=(f"<p>Reference network, D between the two embeddings at each layer: "
              f"{', '.join(tok(f'same.ref.{l}') for l in range(NLAY))} (stem to block 9). The second seed’s D from the reference "
              f"under the talk, the scale of a retrained network, is {tok('seed.lo')}–{tok('seed.hi')} over layers. The "
              "animations are drawn from the stored embeddings: each network is turned by one 16 × 16 rotation (least squares "
              "over all layers) onto the reference; dots are the probe images, coloured by CIFAR-10 class.</p>")))
    out.append('<aside class="x-interp" aria-label="Interpretation"><b>Our reading</b> Keep the supra-Laplacian at \\(t^*\\). '
               "The symmetric chain is a robustness check: the ranking hinges on neither \\(t\\) nor \\(c_l\\); ignore its end "
               "slices. All pairs and the weighted average lose the change through depth.</aside>")
    return out


def mid_order():
    """ImageNet and CIFAR-100 in the order the layer means give; the page claims one order, so it must hold for all six."""
    firsts = set(V["in32_first"].values())
    assert len(firsts) == 1, V["in32_first"]
    return "ImageNet &lt; CIFAR-100" if firsts.pop() else "CIFAR-100 &lt; ImageNet"


def exc_text():
    by = {}
    for c, l in V["exc"]:
        by.setdefault(c, []).append(LN[l])
    assert all(l <= 2 for _, l in V["exc"]), V["exc"]
    return "; ".join(f"{CS[c]} at {', '.join(ls)}" for c, ls in by.items()) if by else "none"


# ---------------------------------------------------------------- foot
def numbers():
    keys = OTHERS + ["shuffled"]
    t1 = rep.table(["D(stem, residual block 9)"] + [NL[n] for n in NETS],
                   [[CS[c]] + [tok(f"sb9.{c}.{n}") for n in NETS] for c in CONS])
    t2 = rep.table(["D(layer, next layer), reference network"] + LINKS,
                   [[CS[c]] + [tok(f"link.{c}.{i}") for i in range(NLAY - 1)] for c in CONS])
    t3 = rep.table(["layer-mean D from the reference"] + [NL[n] for n in keys],
                   [[CS[c]] + [tok(f"mean.{c}.{n}") for n in keys] for c in CONS])
    per = "".join(rep.table([f"{ROWID[c]} · {CS[c]}: D from the reference"] + ["stem"] + [str(i) for i in range(1, NLAY)],
                            [[NL[n]] + [tok(f"vr.{c}.{n}.{l}") for l in range(NLAY)] for n in keys]) for c in CONS)
    ts = R["E2"]["t_over_tstar"]
    t4 = rep.table(["supra-Laplacian, t / t*"] + [tok(f"t.{i}") for i in range(len(ts))],
                   [[f"layer-mean D, {NL[n]}"] + [tok(f"e2.{n}.{i}") for i in range(len(ts))] for n in keys]
                   + [[f"A, {NL[REF]}"] + [tok(f"e2.A.{REF}.{i}") for i in range(len(ts))],
                      [f"B, {NL[REF]}"] + [tok(f"e2.B.{REF}.{i}") for i in range(len(ts))]])
    lay = ["stem"] + [str(i) for i in range(1, NLAY)]
    t6 = "".join(rep.table([f"{NL[n]}: D from the symmetric chain"] + lay,
                           [[EQN[k]] + [tok(f"eq.{k}.{n}.{l}") for l in range(NLAY)] for k in EQK]) for n in NETS)
    t7 = rep.table([f"{NL[REF]}"] + lay,
                   [["\\(c_l\\)"] + [tok(f"c.{l}") for l in range(NLAY)],
                    ["\\(t_l = 1/(2c_l)\\)"] + [tok(f"teq.{l}") for l in range(NLAY)]])
    t8 = rep.table(["D(layer, next layer), reference network"] + LINKS,
                   [["U"] + [tok(f"eqlink.U.{i}") for i in range(NLAY - 1)],
                    ["symmetric chain (cms/equiv.py)"] + [tok(f"eqlink.chainsym.{i}") for i in range(NLAY - 1)]])
    t9 = rep.table(["U: D from the reference"] + [NL[n] for n in OTHERS],
                   [["layer mean"] + [tok(f"refU.{n}.m") for n in OTHERS], ["block 9"] + [tok(f"refU.{n}.9") for n in OTHERS]])
    t5 = rep.table(["check", "value"],
                   [[f"t*, {NL[n]}", tok(f"tstar.{n}")] for n in NETS] + [
                    ["symmetric chain’s end slices, \\(f_1 = Q_1^\\top f_2/\\lambda\\), \\(f_L = Q_{L-1} f_{L-1}/\\lambda\\), "
                     "max relative error", tsci("ends.err")],
                    ["talk’s D curves reproduced, max |difference|", tok("base.err")],
                    ["recomputed D from the reference against the saved curves, max |difference|", tok("recheck")],
                    ["energy identity, symmetric chain, max error", tsci("id.err")],
                    ["symmetric chain against the talk, same network and layer (reference network)",
                     ", ".join(tok(f"same.ref.{l}") for l in range(NLAY))]])
    return t1 + t2 + t3 + per + t4 + t6 + t7 + t8 + t9 + t5


def definitions():
    return f"""<dl class="rp-dl">
<dt>D, the projector distance</dt><dd>For two \\(N \\times K\\) slices \\(A, B\\), each scaled to unit Frobenius norm: \\(D = \\lVert AA^\\top - BB^\\top\\rVert_F^2 / (\\lVert AA^\\top\\rVert_F^2 + \\lVert BB^\\top\\rVert_F^2)\\). It ignores any rotation of the \\(K\\) coordinates: 0 when the slices agree up to rotation, near 1 for unrelated slices (images shuffled: about {tok('mean.supra.shuffled')}). “From the reference”: a network’s slice against the reference network’s slice at the same layer. Control: the rows of the second, third and fourth networks permuted once for all layers (seed 0), then averaged, as in the talk.</dd>
<dt>The walks</dt><dd>\\(P_l\\): Sinkhorn-balanced 15-nearest-neighbour walk on the {tok('n')} probe images’ activations at layer \\(l\\), symmetric and doubly stochastic. \\(M_l = (I + P_l)/2\\) is its lazy version; \\(M_l^{{1/2}}\\) its positive semidefinite square root.</dd>
<dt>\\(H_l\\) and \\(c_l\\)</dt><dd>\\(H_l = (I - M_l)/c_l\\): layer \\(l\\)’s roughness, with \\(c_l\\) the mean of the {tok('scale_r')} smallest nonzero eigenvalues of \\(I - M_l\\), so that every layer’s roughness is on one scale. Only the supra-Laplacian and the weighted average use \\(c_l\\); the chains and all pairs use the walks as they are.</dd>
<dt>\\(t^*\\)</dt><dd>The smallest coupling at which the first eigenvalue that varies only over depth, \\(t \\cdot 4\\sin^2(\\pi/(2L))\\), is no longer below the first eigenvalue that varies over images: the crossing rule of <a href="https://arxiv.org/abs/2409.11984">Froyland, Kalia and Koltai</a> for the supra-Laplacian. Computed per network.</dd>
<dt>Every column mean zero</dt><dd>All constructions work on functions whose every slice \\(F_l\\) has mean zero over the images; the constant on each layer is removed.</dd>
<dt>The symmetric chain as a supra-Laplacian</dt><dd>For the symmetric link \\(Q_l = M_{{l+1}}^{{1/2}} M_l^{{1/2}}\\), on each link, exactly: \\(\\lVert f_l\\rVert^2 + \\lVert f_{{l+1}}\\rVert^2 - 2 f_{{l+1}}^\\top Q_l f_l = f_l^\\top (I - M_l) f_l + f_{{l+1}}^\\top (I - M_{{l+1}}) f_{{l+1}} + \\lVert M_l^{{1/2}} f_l - M_{{l+1}}^{{1/2}} f_{{l+1}}\\rVert^2\\) (cms/IDEAS.md III.2; checked on the six networks: largest error {tsci('id.err')}). Summed over links, with \\(g_l = d_l^{{1/2}} f_l\\) (so \\(\\sum_l g_l^\\top g_l = I_K\\)), an eigenfunction with eigenvalue \\(\\lambda\\) has \\(1 - \\lambda = \\sum_l g_l^\\top (I - M_l) g_l + \\sum_l \\lVert M_l^{{1/2}} g_l / d_l^{{1/2}} - M_{{l+1}}^{{1/2}} g_{{l+1}} / d_{{l+1}}^{{1/2}}\\rVert^2\\): roughness within layers plus mismatch between smoothed neighbouring slices. At interior layers (\\(d_l = 2\\)) and where the walk barely smooths (\\(M_l^{{1/2}} \\approx I\\)) the second sum is about \\(\\tfrac12 \\sum_l \\lVert g_{{l+1}} - g_l\\rVert^2\\): the supra-Laplacian with every \\(c_l = 1\\) and \\(t = 1/2\\) (U). The talk’s layer \\(l\\) has roughness \\((I - M_l)/c_l\\); multiplied by \\(c_l\\), its coupling is \\(t c_l\\), so it matches the chain at \\(t_l = 1/(2 c_l)\\). That is per layer and heuristic: each link spans two layers with different \\(c_l\\). At the two ends the approximation fails: the chain’s eigen-equation forces \\(f_1 = Q_1^\\top f_2/\\lambda\\) and \\(f_L = Q_{{L-1}} f_{{L-1}}/\\lambda\\) (largest relative error on the six networks {tsci('ends.err')}).</dd>
<dt>Why all pairs drifts toward an average</dt><dd>A first-order argument, not a theorem about these networks (cms/IDEAS.md IV.C): replace each walk by \\(I - \\epsilon H_l\\) and keep terms of order \\(\\epsilon\\). Then \\(1 - \\lambda\\) is governed by a weighted average of the layers’ \\(H_l\\): \\(\\sum_l H_l/(L-1)\\) over all but the last layer for the literal chain, \\(\\sum_l d_l H_l/[2(L-1)]\\) for the symmetric chain, and \\(\\sum_l [1/L + 2(l-1)(L-l)/(L(L-1))]\\, H_l\\) for all pairs, where a layer gains weight from every pair that crosses it, so the middle layers weigh most. To this order each construction’s embedding is the same at every layer, set by its average. The walks here are far from that limit, but all pairs changes much less through depth than the chains (first panel). The expansions were checked numerically on {tok('fo.chains')} random chains (N = {tok('fo.nlo')}–{tok('fo.nhi')}, L = {tok('fo.llo')}–{tok('fo.lhi')}; largest discrepancy {tsci('fo.err')}).</dd>
<dt>Trower et al.’s construction</dt><dd>Row 2a is equations (2)–(4) of <a href="https://arxiv.org/abs/2407.12864">Trower, Djurdjevac Conrad and Klus</a> as summarised in cms/IDEAS.md III.2: adjacent pairs, the departure walk \\(M_l\\) on each link (so \\(M_L\\) is unused), one shared multiplier. Row 2b replaces the link by its symmetric form.</dd>
<dt>Weighted average</dt><dd>Row 4 is <a href="https://arxiv.org/abs/2107.14747">Coifman, Marshall and Steinerberger</a>’s one embedding for several graphs, extended to \\(K\\) coordinates (cms/IDEAS.md I): it is static, so it has no change through depth; its results belong to the Coherent Modes project and are not on this page.</dd>
</dl>"""


def links():
    code = " · ".join(f'<a href="{GH}{p}">{p.split("/")[-1]}</a>' for p in
                      ["cms/run.py", "cms/chain.py", "cms/depth_change_fig.py", "cms/equiv.py", "cms/end_slices.py", "cms/site_gifs.py", "site/xsite/gen_rep_coupling.py"])
    return (f'Code: {code}. Notes: <a href="{GH}cms/IDEAS.md">cms/IDEAS.md</a>. Papers: '
            '<a href="https://arxiv.org/abs/2407.12864">Trower et al. 2024</a> · '
            '<a href="https://arxiv.org/abs/2107.14747">Coifman, Marshall, Steinerberger 2021</a> · '
            '<a href="https://arxiv.org/abs/2409.11984">Froyland, Kalia, Koltai 2024</a>. Related: '
            '<a href="#experiments/rs-coupling">settings: the coupling t</a>.')


PHI = ("Φ varies on this page: each row of the table is a different way of embedding the K = 16 coordinates of the probe "
       "images at every layer; row 1 is the talk’s (<a href=\"#primer\">primer</a>).")


def card_fig():
    rows = [(c, CS[c]) for c in CONS]
    cols = [{"title": "D(stem, residual block 9)", "lo": 0, "hi": 1, "ticks": [0, 1], "get": lambda c: F.v(f"sb9.{c}.{REF}"),
             "fmt": lambda v: rnd(v, 3)}]
    return rep.rowplot(rows, cols, W=340, lw=164, rh=20, maxw=420, row_colour=lambda c: CC[c], default="supra",
                       label="Change of the reference network's embedding from the stem to residual block 9: "
                             + "; ".join(f"{CS[c]} {ft(f'sb9.{c}.{REF}')}" for c in CONS))


def card():
    c = {"answer": re.sub(r"<[^>]+>", "", answer()),
         "numbers": [f"change stem → block 9, reference network: talk {tok(f'sb9.supra.{REF}')}, adjacent chains "
                     f"{tok(f'sb9.lit.{REF}')}/{tok(f'sb9.sym.{REF}')}, all pairs {tok(f'sb9.allg.{REF}')}/{tok(f'sb9.allp.{REF}')}",
                     "the networks’ ranking by layer-mean D is the same under all six constructions, ImageNet and CIFAR-100 tied",
                     f"the symmetric chain ≈ the supra-Laplacian unscaled at t = 1/2, closer to it than the talk on "
                     f"{tok('eq.U.closer')} of {tok('eq.nnets')} networks"],
         "figure": card_fig()}
    thumb = ROOT / f"site/assets/fig/x_{ENTRY}_thumb.webp"
    if thumb.exists():
        c["thumb"] = f"assets/fig/x_{ENTRY}_thumb.webp"
    pins = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for k, p in SRC.items() if k != "st"}
    return {"card": c, "pins": pins}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    facts()
    page = rep.report(ENTRY, TITLE, answer(), [rep.EMBED, rep.COUPLE], summary(), panels(), numbers(), definitions(), links(),
                      PRE, phi=PHI)
    for bad in ("SLaTE", "E0", "e3b", "E3", "b9", "b6"):
        hits = re.findall(r"[^<>]{0,30}\b" + bad + r"\b[^<>]{0,30}", re.sub(r"\{\{[^}]*\}\}", "", page))
        assert not hits, (bad, hits[:3])
    cardj = json.dumps(card(), indent=1, ensure_ascii=False) + "\n"
    used = F.tokens_ok(page + cardj)
    for problem in rep.check_limits(page):
        print("LIMIT:", problem, file=sys.stderr)
    ok_ = all([rep.write_or_check(PAGE, page, a.check), rep.write_or_check(OUT_FACTS, F.dumps(), a.check),
               rep.write_or_check(OUT_CARD, cardj, a.check)])
    print(f"{len(F.out)} facts, {len(used)} used on the page; {rep.visible_words(page)} visible words outside figures")
    if not ok_:
        sys.exit("out of date")


if __name__ == "__main__":
    main()
