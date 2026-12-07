"""Build X3 chart/figure specs, facts and card from the saved run and packaged operators.

The browser checker captures the card thumbnail from the rendered lead figure;
rerun this generator after that capture to add it to the card.
"""
from __future__ import annotations

import base64
import hashlib
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from opdata import read_array
from xlib import DATA, PALETTE, ROOT, Out, bars, heat, lines

ID = "x3-adversarial"
RAW = ROOT / "xp/out/x3"
SITEOPS = DATA / "sitex/ops"
A, B = "c10-s0", "c10-s1"
EA, KNN = "ea100", "knn15"
ARROWS = 60
PREFIX = "xp/out/x3/"
ATTACK, CONTROL = PALETTE["accent"], PALETTE["mute"]
BLUE, TEAL = PALETTE["classes"][0:2]
STRETCH = "data/stretch/x3/"
# Pin this one matched regenerated run independently of the archived embedding bundle.
STRETCH_PINS = {
    STRETCH + "sets.npz": "7fb62156ef30946d72aa2da6a02839e18a9fd5c8b8cbed67f63f7176ea2ac8c7",
    STRETCH + "c10-s0_clean_pr100.npz": "2d44be10696753bb15821528930c58a64f4a56516176f7bc779fa539765a2815",
    STRETCH + "c10-s0_u8_pr100.npz": "727050cfe17522e7d65cda6ff13d4fc9652d5e9232dcab47fa85545604828bc2",
    STRETCH + "c10-s0_n8_pr100.npz": "fc9a7ad848698ada1f0342ff23098d06809f596753d2de17f38339e9e7845d40",
    STRETCH + "op_c10-s0_ea100.npz": "ca2a3e7690b9dc19cb76dc4f6005dfbadaf1bf384c9cb1d3e095d4ce83fc14e0",
    STRETCH + "op_c10-s0_pr100.npz": "9ff9bed423a530c4aaa6ddc3ddb187ee405969011009cea54426f16239a6acc1",
    STRETCH + "op_c10-s0_knn15.npz": "345cf118f2c7f3b57d0b73bf6d7def5ef9de366a39f3c152a2ed23e2e5b7cdb3",
    PREFIX + "sets.npz": "3e98c866e04c1ba3a6775fb3e36bfaf7641f43db4598dfc5908591c856b60d63",
    PREFIX + "c10-s0_clean.npz": "50a15ed2f2f7fcd64339abfdf72b0cfc87db2c839ee2c97850c46cb86d28b86b",
    PREFIX + "c10-s0_u8.npz": "4051a2ab38d9eb2ff5a6b0d1239fef5a7374717cff9629bab110dfcf428d15cc",
    PREFIX + "c10-s0_n8.npz": "1b2b7edb354b1a4c883a1148446821f40a70cad4d1efb62900f8bd915cfe1718",
}


def load_at(path: Path, *keys: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in keys}


def load(name: str, *keys: str) -> dict:
    return load_at(RAW / f"{name}.npz", *keys)


def token(key: str) -> str:
    return "{{fact:x." + ID + "." + key + "}}"


def norm(x, axis=-1):
    return np.linalg.norm(x, axis=axis)


def top_two(weights, axis):
    return np.take(np.partition(weights, -2, axis=axis), [-2, -1], axis=axis).sum(axis) / weights.sum(axis)


def localisation(root: Path, op: dict) -> tuple[np.ndarray, np.ndarray]:
    """Squared-norm fraction on the two largest images, from decoded shipped modes."""
    joint = read_array(root, op["kinds"]["joint"])
    site = read_array(root, op["kinds"]["site"])
    return top_two((joint**2).sum(axis=0), 0), top_two(site**2, 1)


def switches(mass, src, dst, top=False):
    """Read each trajectory backwards: one past the last site failing the rule."""
    i = np.arange(len(src))
    d = mass[:, i, dst]
    good = d >= mass.max(2) - 1e-12 if top else d > mass[:, i, src]
    return np.where(~good, np.arange(1, mass.shape[0] + 1)[:, None], 0).max(axis=0)


def line(name, y, color, dash=False):
    return dict(name=name, y=y, color=color, dash=dash, dots=2)


def matched_rerun(out, sites, k, archive, archived_med, si, sj):
    for rel, expected in STRETCH_PINS.items():
        with (ROOT / rel).open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"matched re-run cohort file {rel}: SHA-256 {actual}, expected {expected}")

    def get(name, *keys):
        return load_at(ROOT / (STRETCH + name + ".npz"), *keys)

    def fact(key, value, source, *, tier="P", digits=None, pct=False):
        out.fact(f"rerun.{key}", value, tier=tier, digits=digits, pct=pct,
                 source=f"matched re-run cohort: {source}")

    ids = get("sets", "S", "labels", "img_u8")
    if any(not np.array_equal(ids[key], archive[key]) for key in ("S", "labels")):
        raise ValueError("matched re-run cohort must use the archived clean image IDs and labels in the same order")
    if not np.array_equal(get("sets", "target")["target"], archive["target"]):
        raise ValueError("matched re-run cohort must reuse the archived targets")
    y = ids["labels"]
    srck = STRETCH + "c10-s0_{clean,u8,n8}_pr100.npz"
    for s in ("u8", "n8"):
        recomputed = get(f"{A}_{s}_pr100", "logits")["logits"].argmax(1)
        original = load(f"{A}_{s}", "logits")["logits"].argmax(1)
        fact(f"agreement.{s}.predictions", (recomputed == original).mean(),
             f"{STRETCH}c10-s0_{s}_pr100.npz vs {PREFIX}c10-s0_{s}.npz: share of matching argmax predictions", digits=1, pct=True)
    fact("agreement.u8.pixels", (ids["img_u8"] == load("sets", "img_u8")["img_u8"]).mean(),
         f"{STRETCH}sets.npz vs {PREFIX}sets.npz: fraction of equal rounded img_u8 channel values", digits=1, pct=True)

    pred = get(f"{A}_u8_pr100", "logits")["logits"].argmax(1)
    ok = pred != y
    ratios, fractions, pair_sites = {}, {}, {}
    ordered = [*sites, "Never"]
    for kernel in (EA, "pr100", KNN):
        coords = f"{kernel}_site_y"
        clean, attack, noise = (get(f"{A}_{s}_pr100", coords)[coords] for s in ("clean", "u8", "n8"))
        raw_op = get(f"op_{A}_{kernel}", "vecs", "site_vec")
        joint_share = top_two((raw_op["vecs"][..., :k] ** 2).sum(0), 0)
        walk_share = top_two(raw_op["site_vec"][..., :k].astype(float) ** 2, 1)

        def displacement(keep):
            unit = np.median(norm((clean[:, si] - clean[:, sj]) * keep), 1)
            return [np.median(norm((z - clean) * keep) / unit[:, None], 1) for z in (attack, noise)]

        a, n = displacement(True)
        ratios[kernel] = a / n
        m = get(f"{A}_u8_pr100", f"{kernel}_mass")[f"{kernel}_mass"][:, ok]
        pair_sites[kernel] = switches(m, y[ok], pred[ok])
        if kernel == KNN:
            continue  # k-NN contributes matched displacement and paired switch checks.
        for site in ("b6", "b7", "b8", "b9"):
            fact(f"ratio.{kernel}.{site}", ratios[kernel][sites.index(site)],
                 f"{srck}:{coords}; median u8 displacement divided by median n8 displacement at {site}", digits=3)
        for name, val, arr in (("joint", joint_share, "vecs"), ("site", walk_share, "site_vec")):
            fact(f"concentration.{kernel}.{name}", val.max(),
                 f"{STRETCH}op_{A}_{kernel}.npz:{arr}; maximum two-image fraction over the first 16 modes", tier="R", digits=2, pct=True)
        if kernel == EA:
            keep = walk_share <= 0.1
            ma, mn = displacement(keep[:, None, :])
            for site in ("b6", "b7", "b8", "b9"):
                l = sites.index(site)
                fact(f"mask.{site}.dropped", int((~keep[l]).sum()),
                     f"{STRETCH}op_{A}_ea100.npz:site_vec; count modes at {site} with two-image share > 0.1", tier="R")
                fact(f"mask.{site}.ratio", (ma / mn)[l],
                     f"{srck}:ea100_site_y, ratio of median lengths at {site} after applying the mode mask", digits=3)
            for s, new in (("u8", a), ("n8", n)):
                fact(f"archive_delta.{s}", np.abs(new - archived_med[s]).max(),
                     f"{srck} vs {PREFIX}c10-s0 set files; maximum sitewise difference in median ea100_site_y displacement", digits=3)
        src = f"{STRETCH}c10-s0_u8_pr100.npz:{kernel}_mass and logits; successful untargeted 8/255 attempts"
        for name, top in (("pair", False), ("top", True)):
            v = switches(m, y[ok], pred[ok], top=top)
            bins = np.bincount(v, minlength=len(ordered))
            fractions[kernel, name] = bins / len(v)
            fact(f"switch.{kernel}.{name}_median", ordered[np.searchsorted(bins.cumsum(), len(v) / 2)], src + f"; {name} rule median")
            fact(f"switch.{kernel}.{name}_mode", ordered[bins.argmax()], src + f"; {name} rule mode")
        dst = m[:, np.arange(ok.sum()), pred[ok]].mean(1)
        for site in ("pool", "logits"):
            fact(f"mass.{kernel}.{site}", dst[sites.index(site)], src + f"; mean final-class mass at {site}", digits=1, pct=True)
    medians = {ordered[np.searchsorted(np.bincount(v).cumsum(), len(v) / 2)] for v in pair_sites.values()}
    assert len(medians) == 1, f"matched rerun kernels disagree on the median site: {medians}"
    fact("switch.common_median", medians.pop(), STRETCH + "c10-s0_u8_pr100.npz: one common median under all three kernels, destination beats true rule")
    for kernel in ("pr100", KNN):
        diff = np.abs(pair_sites[EA] - pair_sites[kernel])
        for label, minimum in (("different", 1), ("two_plus", 2)):
            fact(f"switch.{kernel}.{label}", (diff >= minimum).mean(),
                 f"{STRETCH}c10-s0_u8_pr100.npz:ea100_mass,{kernel}_mass,logits; paired successful attacks with switch bins differing by at least {minimum}, including Never at the end", digits=1, pct=True)
    for name in ("pair", "top"):
        fact(f"switch.{name}_tv", np.abs(fractions[EA, name] - fractions["pr100", name]).sum() / 2,
             f"{STRETCH}c10-s0_u8_pr100.npz:ea100_mass,pr100_mass; {name} switch-rule histogram total variation, shown in percentage points",
             digits=1, pct=True)
    out.chart("kernel_sensitivity", lines(list(range(len(sites))), [
        line("Shannon 100", ratios[EA], ATTACK), line("Participation ratio 100", ratios["pr100"], BLUE),
        line("k-NN 15", ratios[KNN], CONTROL, True),
    ], "Site", "Attack ÷ noise", xticklabels=sites,
        yrange=[0, 1.08 * max(float(v.max()) for v in ratios.values())],
        refline={"y": 1, "label": "Same median distance"}))


def lasting_lead(delta):
    """One-based first layer of a strict suffix lead, or one past the end."""
    layers = delta.shape[-1]
    return 1 + np.where(delta <= 0, np.arange(1, layers + 1), 0).max(axis=-1)


def story_sprites(out, pos):
    pixels = load("sets", "img_clean", "img_u8")
    cols, size = 20, 32

    def sprite(name, tiles, columns):
        assert tiles.dtype == np.uint8 and tiles.shape[1:] == (size, size, 3)
        rows, rest = divmod(len(tiles), columns)
        assert not rest
        sheet = tiles.reshape(rows, columns, size, size, 3).transpose(0, 2, 1, 3, 4)
        path = out.fig_path(name, ".png")
        Image.fromarray(sheet.reshape(rows * size, columns * size, 3)).save(path)
        return f"assets/fig/{path.name}"

    clean, attacked = (pixels[k][pos].transpose(0, 2, 3, 1) for k in ("img_clean", "img_u8"))
    c, u = clean[122], attacked[122]
    illustrated = (128 + 96 * np.random.default_rng(0).choice([-1, 1], size=c.shape)).astype(np.uint8)
    crafted = np.clip(128 + 12 * (u.astype(np.int16) - c), 0, 255).astype(np.uint8)
    sprite("setup", np.stack((c, illustrated, crafted, u)), 4)
    return dict(clean=sprite("clean", clean, cols), u8=sprite("u8", attacked, cols), cols=cols, size=size)


def story(out, sites, knn_root, knn, ids, labels, target, natural_y):
    """Story page measurements; never use the legacy class-mass curves as neighbour counts."""
    layers, k = 10, 15
    assert sites[:layers] == ["stem", *(f"b{i}" for i in range(1, layers))]
    idx = np.arange(len(labels))
    amounts = [*(f"p{i}" for i in range(1, 8)), "u8"]
    copies = ["clean", *amounts, "n8"]
    coord = "knn15_site_y"
    op_file = f"op_{A}_{KNN}"
    ref = load(op_file, "probe_labels", "site_vec", "vecs")
    ref_labels = ref["probe_labels"]
    # The archive and viewer share the same ordered probe images, not just the same labels.
    probes = load_at(DATA / "fetch/crw-depth-xp-results/probes.npz", "c10_idx", "c10_y")
    viewer = load_at(DATA / "r20s0b/probe.npz", "idx", "labels")
    meta = knn["probe"]
    assert meta["viewer_order"] and meta["n"] == len(ref_labels) == 2000
    assert np.array_equal(probes["c10_idx"], viewer["idx"])
    assert hashlib.sha256(probes["c10_idx"].astype("<i8").tobytes()).hexdigest() == meta["ids_sha256"]
    assert np.array_equal(ref_labels, probes["c10_y"]) and np.array_equal(ref_labels, viewer["labels"])
    assert hashlib.sha256(ref_labels.astype(np.uint8).tobytes()).hexdigest() == meta["labels_sha256"]
    assert not np.intersect1d(ids, viewer["idx"]).size
    overlay = json.loads((knn_root / "ov/clean.json").read_text())
    pos = np.asarray(overlay["sample"]["pos"])
    assert len(pos) == len(np.unique(pos)) == 300 and pos[122] == 417
    assert np.array_equal(overlay["images"]["ids"], ids[pos])
    classes = json.loads((DATA / "r20s0b/meta.json").read_text())["classes"]

    def trees(points):
        return [cKDTree(points[l]) for l in range(layers)]

    def neighbours(index, q):
        return np.stack([tree.query(q[l], k=k)[1] for l, tree in enumerate(index)], axis=1)

    def counts(nn, own, wrong):
        votes = ref_labels[nn]
        return ((votes == own[:, None, None]).sum(-1), (votes == wrong[:, None, None]).sum(-1))

    run = {s: load(f"{A}_{s}", "logits", coord) for s in (*copies, "u1", "u2", "u4", "t8", "natA")}
    answers = {s: data["logits"].argmax(1) for s, data in run.items()}
    dest = answers["u8"]
    fooled = np.stack([answers[s] != labels for s in amounts])
    assert np.all(fooled[-1]) and len(labels) == 1000
    kmin = fooled.argmax(0) + 1
    clean_correct = answers["clean"] == labels
    assert np.all(clean_correct)
    noise_fooled = answers["n8"] != labels
    local = trees(ref["site_vec"])
    nn = {s: neighbours(local, data[coord]) for s, data in run.items()}
    pair = {s: counts(nn[s], labels, dest) for s in (*copies, "u1", "u2", "u4")}

    def avg(own, wrong):
        layer = lasting_lead((wrong - own).sum(0))
        return dict(own=own.mean(0), wrong=wrong.mean(0), takeover=int(layer) if layer <= layers else None)

    def curves(s):
        own, wrong = pair[s]
        return dict(own=own.mean(0), wrong=wrong.mean(0))

    mean = [avg(*pair[s]) for s in amounts]
    cohort = dict(layers=list(range(1, layers + 1)), amounts=list(range(1, 9)), fooled=fooled.sum(1),
                  takeover=[v["takeover"] for v in mean], own=[v["own"] for v in mean],
                  wrong=[v["wrong"] for v in mean], clean=curves("clean"),
                  noise=dict(**curves("n8"), fooled=int(noise_fooled.sum())))
    same = fooled[2]
    paired = dict(n=int(same.sum()), **{f"k{i}": avg(*(v[same] for v in pair[s])) for i, s in [(3, "p3"), (8, "u8")]})

    delta = np.stack([pair[s][1] - pair[s][0] for s in amounts])
    first_delta = delta[kmin - 1, idx]
    switch = lasting_lead(first_delta)
    by_amount = np.bincount(kmin, minlength=9)[1:]
    firstfool = dict(by_amount=by_amount, l10=int((switch == layers).sum()),
                     earlier=int((switch < layers).sum()), never=int((switch > layers).sum()),
                     never_own=int((first_delta[:, -1] < 0).sum()), never_tie=int((first_delta[:, -1] == 0).sum()),
                     anyearly=int((first_delta[:, :-1] > 0).any(1).sum()),
                     strict=int(((first_delta[:, :-1] < 0).all(1) & (first_delta[:, -1] > 0)).sum()))

    presets, seen = [122], {labels[pos[122]]}
    for i, j in enumerate(pos):
        if not noise_fooled[j] and labels[j] not in seen:
            presets.append(i)
            seen.add(labels[j])
            if len(presets) == 8:
                break
    assert len(presets) == 8
    packed = np.stack([nn[s][pos] for s in copies], axis=1).astype("<u2")
    out.chart("story", dict(cohort=cohort, paired=paired, firstfool=firstfool, nbrs=dict(
        n=len(pos), pos=pos, label=labels[pos], dest=dest[pos], kmin=kmin[pos],
        answers=np.stack([answers[s][pos] for s in copies], axis=1), copies=copies, layers=layers, k=k,
        nn=base64.b64encode(packed.tobytes()).decode("ascii"), presets=presets, classes=classes,
        sprite=story_sprites(out, pos), probe_op=knn["id"])))

    def fact(key, value, source, *, tier="R", **fmt):
        out.fact(key, value, tier=tier, source=source, **fmt)

    def count_fact(key, per_image, source):
        total, n = int(per_image.sum()), len(per_image)
        fact(key, total / n, source, digits=1)
        # The story specifies half-up from the exact count, not from a float.
        out.facts[key]["text"] = str((Decimal(total) / Decimal(n)).quantize(Decimal("0.1"), ROUND_HALF_UP))

    def path(s, field):
        return f"{PREFIX}c10-s0_{s}.npz:{field}"

    def vote_source(s, kernel=KNN, field=None, reference="site_vec"):
        return (f"{path(s, field or kernel + '_site_y')} vs {PREFIX}op_{A}_{kernel}.npz:{reference},probe_labels; "
                f"15 nearest over 16 coordinates; {PREFIX}sets.npz:labels; {path('u8', 'logits')} fixed destination")

    def flip_source(s):
        return f"{path(s, 'logits')}; argmax differs from {PREFIX}sets.npz:labels"

    def show(layer):
        return "none" if layer is None else layer

    fact("fool.n8", cohort["noise"]["fooled"], flip_source("n8"))
    fact("noise.same_dest", int((noise_fooled & (answers["n8"] == dest)).sum()),
         f"{flip_source('n8')}; argmax matches {path('u8', 'logits')}")
    for i, s in enumerate(amounts, 1):
        fact(f"fool.k{i}", cohort["fooled"][i - 1], flip_source(s))
        fact(f"takeover.k{i}", show(cohort["takeover"][i - 1]), vote_source(s) + "; strict lasting lead of mean counts")
    for s, site, fields in [("clean", "b9", ("own", "dest")), ("n8", "b9", ("own", "dest")),
                            ("p3", "b8", ("own", "dest")), ("p3", "b9", ("own", "dest")),
                            ("u8", "b6", ("own", "dest")), ("u8", "b7", ("dest",))]:
        for name in fields:
            count_fact(f"count.{s}.{site}.{name}", pair[s][name == "dest"][:, sites.index(site)],
                       vote_source(s) + f"; mean {name}-class neighbour count at {site}")
    fact("indiv.u8.b6", int((delta[-1, :, 6] > 0).sum()), vote_source("u8") + "; number of strict destination leads at layer 7")
    first_src = f"{path('{p1…p7,u8}', 'logits')}; first wrong answer vs {PREFIX}sets.npz:labels"
    for i in range(1, 6):
        fact(f"firstfool.k{i}", by_amount[i - 1], first_src)
    for key, rule in [("l10", "lasting lead starts at layer 10"), ("earlier", "lasting lead starts before layer 10"),
                      ("never", "no lasting lead"), ("never_own", "original class ahead at layer 10"),
                      ("never_tie", "classes tied at layer 10"), ("anyearly", "any wrong-class lead before layer 10"),
                      ("strict", "original class leads strictly through layer 9, wrong class leads at layer 10")]:
        fact(f"firstfool.{key}", firstfool[key], f"{first_src}; {vote_source('{p1…p7,u8}')}; {rule}")
    fact("paired.n", paired["n"], flip_source("p3"))
    for i, s in [(3, "p3"), (8, "u8")]:
        fact(f"paired.k{i}", show(paired[f"k{i}"]["takeover"]),
             f"{vote_source(s)}; strict lasting lead of mean counts, restricted to {flip_source('p3')}")

    draws = np.random.default_rng(241).integers(len(labels), size=(1500, len(labels)))
    boot_src = "cohort paired bootstrap over images, default_rng(241)"
    fact("boot.n", len(draws), f"{PREFIX}sets.npz:labels; {boot_src}")
    for i, s, ls in [(3, "p3", [10]), (8, "u8", [7, 6, 8])]:
        boot = lasting_lead(delta[i - 1, draws].sum(1))
        for l in ls:
            fact(f"boot.k{i}.l{l}", int((boot == l).sum()), f"{vote_source(s)}; {boot_src}, takeover at layer {l}")
    for i in (1, 2, 4):
        s = f"u{i}"
        fact(f"fresh.k{i}", int((answers[s] != labels).sum()), flip_source(s))
        fact(f"fresh.takeover.k{i}", show(avg(*pair[s])["takeover"]), vote_source(s) + "; strict lasting lead of mean counts")

    smooth = trees(load(f"op_{A}_{EA}", "site_vec")["site_vec"])
    smooth_counts = {s: counts(neighbours(smooth, load(f"{A}_{s}", "ea100_site_y")["ea100_site_y"]), labels, dest)
                     for s in amounts}
    for s, site in [("u8", "b7"), ("p3", "b9")]:
        count_fact(f"smooth.{s}.{site}.dest", smooth_counts[s][1][:, sites.index(site)],
                   vote_source(s, EA) + f"; mean destination-class neighbour count at {site}")
    fact("smooth.takeover.k4", show(avg(*smooth_counts["p4"])["takeover"]),
         vote_source("p4", EA) + "; strict lasting lead of mean counts")
    smooth_delta = np.stack([d - o for o, d in smooth_counts.values()])[kmin - 1, idx]
    fact("maps.switch_differ", (lasting_lead(smooth_delta) != switch).mean(),
         f"{first_src}; fraction with different lasting-lead layers under knn15 and ea100 site maps", pct=True)

    linked = neighbours(trees(ref["vecs"][..., :16]), load(f"{A}_u8", "knn15_y")["knn15_y"])
    fact("linked.takeover.u8", show(avg(*counts(linked, labels, dest))["takeover"]),
         vote_source("u8", field="knn15_y", reference="vecs[..., :16]") + "; strict lasting lead of mean counts")
    mass = load(f"{A}_u8", "knn15_mass")["knn15_mass"][:layers]
    layer = lasting_lead((mass[:, idx, dest] - mass[:, idx, labels]).mean(1, dtype=float))
    fact("links.takeover.u8", show(int(layer) if layer <= layers else None),
         f"{path('u8', 'knn15_mass,logits')}; sets.npz:labels; strict lasting lead of mean link-weight class mass", tier="P")

    for site in ("b7", "b8", "b9"):
        target_counts = (ref_labels[nn["t8"][:, sites.index(site)]] == target[:, None]).sum(1)
        count_fact(f"t8.{site}", target_counts,
                   f"{path('t8', coord)} vs {PREFIX}{op_file}.npz:site_vec,probe_labels; "
                   f"{PREFIX}sets.npz:target; mean target-class neighbour count at {site}")
    natural_ans = answers["natA"]
    errors = natural_y != natural_ans
    nat_src = f"{path('natA', 'logits')}; argmax differs from {PREFIX}sets.npz:natA_y"
    fact("nat.n", int(errors.sum()), nat_src)
    nat_votes = ref_labels[nn["natA"][errors, -1]] == natural_ans[errors, None]
    count_fact("nat.b9.answer", nat_votes.sum(1),
               f"{nat_src}; {path('natA', coord)} vs {PREFIX}{op_file}.npz:site_vec,probe_labels; mean answer-class count at b9")
    dose_logits = np.stack([run[s]["logits"] for s in amounts])
    for key, logits, src in [("u8", run["u8"]["logits"], path("u8", "logits")),
                             ("first", dose_logits[kmin - 1, idx], first_src),
                             ("nat", run["natA"]["logits"][errors], nat_src)]:
        top = np.sort(logits, axis=1)[:, -2:]
        fact(f"margin.{key}", np.median(top[:, 1] - top[:, 0]), src + "; median top-two logit gap", digits=1)
    transfer = load(f"{B}_u8", "logits")["logits"].argmax(1)
    transfer_src = f"{PREFIX}c10-s1_u8.npz:logits; argmax on all attempted images"
    fact("transfer.flip", int((transfer != labels).sum()), transfer_src + f" differs from {PREFIX}sets.npz:labels")
    fact("transfer.same", int((transfer == dest).sum()), transfer_src + f" matches {path('u8', 'logits')}")
    summary = json.loads((RAW.parent / "x3_summary.json").read_text())
    fact("acc.c10_s0", summary["info"]["clean_acc"][A], "xp/out/x3_summary.json:info.clean_acc.c10-s0", tier="S", pct=True)


def main():
    out = Out(ID)
    ea_root = SITEOPS / f"r20s0-c10-{EA}"
    knn_root = SITEOPS / f"r20s0-c10-{KNN}"
    ea, knn = [json.loads((d / "op.json").read_text()) for d in (ea_root, knn_root)]
    sites = ea["chain"]
    K = ea["K"]
    assert sites == knn["chain"] and K == knn["K"] == 16
    nsite = len(sites)
    x = list(range(nsite))
    source = load("sets", "S", "labels", "target", "natA_y")
    archive_ids, y, target, natural_y = (source[k] for k in ("S", "labels", "target", "natA_y"))
    n = len(y)
    assert len(archive_ids) == n

    # Confirm the chosen sets really are the same paired sample across choices and operators.
    first = None
    for d, op in ((ea_root, ea), (knn_root, knn)):
        for name in ("clean", "u2", "u8", "t8", "n8"):
            overlay = json.loads((d / "ov" / f"{name}.json").read_text())
            if first is None:
                first = overlay["sample"]["pos"]
            assert overlay["op_fp"] == op["fp"] and overlay["sample"]["pos"] == first
            assert overlay["images"]["ids"] == source["S"][first].tolist()
            assert overlay["pairs"] == (None if name == "clean" else {"set": "clean", "by": "index"})

    def fact(key, value, source, *, tier="P", digits=None, pct=False):
        out.fact(key, value, digits=digits, pct=pct, tier=tier, source=source)

    fact("cohort.n", n, PREFIX + "sets.npz:S length", tier="R")
    fact("probe.n", read_array(ea_root, ea["kinds"]["joint"]).shape[1], "data/sitex/ops/r20s0-c10-ea100: decoded joint probe image dimension", tier="R")
    fact("sample.n", len(first), "data/sitex/ops/r20s0-c10-ea100/ov/u8.json:sample.pos length", tier="R")
    fact("metric.k", K, PREFIX + "c10-s0_clean.npz:ea100_site_y last dimension", tier="R")

    clean = load(f"{A}_clean", f"{EA}_site_y", f"{EA}_mass", f"{EA}_y")
    attack = {s: load(f"{A}_{s}", "logits", f"{EA}_site_y", f"{EA}_mass") for s in ("u2", "u8", "t8")}
    pred = {s: d["logits"].argmax(1) for s, d in attack.items()}
    success = {s: p == target if s == "t8" else p != y for s, p in pred.items()}
    noise = load(f"{A}_n8", f"{EA}_site_y")
    i, j = np.random.default_rng(0).integers(0, n, (40_000, 2)).T
    same = (i != j) & (y[i] == y[j])
    z = clean[f"{EA}_site_y"]
    unit = np.median(norm(z[:, i[same]] - z[:, j[same]]), axis=1)
    disp = {s: norm(d[f"{EA}_site_y"] - z) / unit[:, None] for s, d in (*attack.items(), ("n8", noise))}
    med = {s: np.median(d, 1) for s, d in disp.items()}
    for s in ("u8", "n8"):
        for site in ("b6", "b7", "b9"):
            fact(f"disp.{s}.{site}", med[s][sites.index(site)],
                 f"{PREFIX}c10-s0_{{clean,{s}}}.npz:ea100_site_y; median of all attempts at {site}, divided by median clean same-class pair distance", digits=2)
    # Match embfig.js:arrowKeep on the packaged sample order. Compare underlying
    # projected lengths before display quantisation, axis scaling or clipping.
    shown = np.asarray(first)[(np.arange(len(first)) * 7919) % len(first) < ARROWS]
    for site in ("b6", "b7", "b9"):
        l = sites.index(site)
        a, nz = [np.median(norm(d[f"{EA}_site_y"][l, shown, :2] - z[l, shown, :2]))
                 for d in (attack["u8"], noise)]
        fact(f"projection.{site}.arrows", a / nz,
             f"{PREFIX}archived ea100_site_y at {site}; paired packaged sample, default arrow indices, first two walk modes", digits=2)
        fact(f"projection.{site}.full", med["u8"][l] / med["n8"][l],
             f"{PREFIX}archived ea100_site_y at {site}; ratio of full-cohort 16-mode median distances", digits=2)
    fact("projection.arrows", len(shown), "packaged u8 overlay sample filtered by embfig.js:arrowKeep", tier="R")
    def displacement(curves):
        return lines(x, [line("Untargeted PGD", curves["u8"], ATTACK), line("Sign noise", curves["n8"], CONTROL, True)],
                     "Site", "Median distance (same-class units)", yrange=[0, max(float(v.max()) for v in curves.values()) * 1.08],
                     xticklabels=sites, refline={"y": 1, "label": "Median clean same-class distance"})

    out.chart("displacement", displacement(med))
    # An additional sensitivity check from the saved k-NN coordinates, not part of the original report.
    zk = load(f"{A}_clean", f"{KNN}_site_y")[f"{KNN}_site_y"]
    unitk = np.median(norm(zk[:, i[same]] - zk[:, j[same]]), axis=1)
    kmed = {}
    for s in ("u8", "n8"):
        kmed[s] = np.median(norm(load(f"{A}_{s}", f"{KNN}_site_y")[f"{KNN}_site_y"] - zk) / unitk[:, None], axis=1)
        for site in ("b6", "b7", "b9"):
            fact(f"disp.knn15.{s}.{site}", kmed[s][sites.index(site)],
                 f"{PREFIX}c10-s0_{{clean,{s}}}.npz:knn15_site_y; median of all attempts at {site}, divided by median clean same-class pair distance", digits=2)
    out.chart("displacement_knn", displacement(kmed))
    matched_rerun(out, sites, K, source, med, i[same], j[same])

    cohorts = {s: (d[f"{EA}_mass"][:, success[s]], y[success[s]], pred[s][success[s]]) for s, d in attack.items()}
    natural = load(f"{A}_natA", "logits", f"{EA}_mass")
    npred = natural["logits"].argmax(1)
    err = npred != natural_y
    cohorts["natA"] = (natural[f"{EA}_mass"][:, err], natural_y[err], npred[err])
    check = load(f"{A}_u8", f"{KNN}_mass")
    cohorts[KNN] = (check[f"{KNN}_mass"][:, success["u8"]], y[success["u8"]], pred["u8"][success["u8"]])
    ordered = [*sites, "Never"]
    sw = {s: switches(*data) for s, data in cohorts.items()}
    sw_top = switches(*cohorts["u8"], top=True)

    def switch_source(s="u8", kernel=EA):
        return f"{PREFIX}c10-s0_{s}.npz:{kernel}_mass and logits; sets.npz labels/target; persistent class-mass rule"

    def shares(v):
        return np.bincount(v, minlength=nsite + 1) / len(v)

    def med_site(v):
        return ordered[np.searchsorted(np.cumsum(np.bincount(v, minlength=nsite + 1)), len(v) / 2)]

    def modal_site(v):
        return ordered[np.argmax(np.bincount(v, minlength=nsite + 1))]

    for s in ("u8", "u2", "t8"):
        fact(f"switch.{s}.median", med_site(sw[s]), switch_source(s))
    fact("switch.u8.mode", modal_site(sw["u8"]), switch_source())
    fact("switch.u8.by_b6", (sw["u8"] <= sites.index("b6")).mean(), switch_source(), pct=True)
    stem = sw["u8"] == 0
    fact("switch.u8.stem_n", int(stem.sum()), switch_source())
    m, src, dst = cohorts["u8"]
    stem_rows = m[0, stem]
    ii = np.arange(len(stem_rows))
    fact("switch.u8.stem_lead", np.median(stem_rows[ii, dst[stem]] - stem_rows[ii, src[stem]]),
         switch_source() + "; median final-minus-true class mass at stem, among stem leads", digits=3)
    fact("switch.u8.top_median", med_site(sw_top), switch_source() + "; destination at row maximum within 1e-12")
    fact("switch.natural.never", shares(sw["natA"])[-1], switch_source("natA") + "; natA_y and holdout natural errors", pct=True)
    fact("switch.knn15.mode", modal_site(sw[KNN]), switch_source(kernel=KNN))
    fact("switch.kernel_tv", np.abs(shares(sw["u8"]) - shares(sw[KNN])).sum() / 2,
         switch_source() + " vs knn15_mass; half L1 distance between binned shares", pct=True)

    def bar(name, values, color, control=False):
        return dict(name=name, values=values, color=color, control=control)

    def hist_panel(title, series):
        return bars(ordered, series, "Share of cohort", "First persistent switch", title=title, yrange=[0, 0.5], fmt="pct")

    u8_bar = bar("Untargeted 8/255", shares(sw["u8"]), ATTACK)
    out.chart("switches", hist_panel("Final class outweighs true class", [u8_bar, bar("Natural errors", shares(sw["natA"]), CONTROL, True)]))
    # Separate the rule change from the kernel change: comparisons use exactly the same attempts.
    out.chart("switch_checks", {"panels": [
        hist_panel("Same rule, different kernel", [bar("Shannon", u8_bar["values"], ATTACK), bar("k-NN", shares(sw[KNN]), CONTROL, True)]),
        hist_panel("Same kernel, different rule", [bar("Beats true class", u8_bar["values"], ATTACK), bar("Highest mass", shares(sw_top), CONTROL, True)]),
        hist_panel("Other attack settings", [bar("Untargeted 2/255", shares(sw["u2"]), BLUE), bar("Targeted 8/255", shares(sw["t8"]), TEAL)]),
    ]})

    mass_panels = []
    clean_own = clean[f"{EA}_mass"][:, np.arange(n), y].mean(1)
    for s, title in (("u8", "Untargeted 8/255"), ("t8", "Targeted 8/255"), ("natA", "Natural errors")):
        m, src, dst = cohorts[s]
        i = np.arange(len(src))
        a, b = m[:, i, src].mean(1), m[:, i, dst].mean(1)
        if s == "u8":
            for nm, v in (("true", a), ("destination", b), ("clean_true", clean_own)):
                fact(f"mass.u8.b6.{nm}", v[sites.index("b6")], switch_source() + "; mean b6 mass, clean reference from c10-s0_clean.npz", digits=2)
            fact("mass.u8.logits.destination", b[-1], switch_source() + "; mean logits mass on destination", pct=True)
        if s == "natA":
            fact("mass.natural.logits.destination", b[-1], switch_source("natA") + "; mean logits mass on destination", pct=True)
        mass_panels.append(lines(x, [line("True class", a, BLUE), line("Final class", b, ATTACK), line("Other classes", 1 - a - b, TEAL),
                                      line("True class, correct clean images", clean_own, CONTROL, True)], "Site", "Mean class mass", title=title, xticklabels=sites))
    out.chart("class_mass", {"panels": mass_panels})

    uk = success["u8"]
    for label, logits, subset in (("u8", attack["u8"]["logits"], uk), ("natural", natural["logits"], err)):
        source_key = "u8" if label == "u8" else "natA"
        src = f"{PREFIX}c10-s0_{source_key}.npz:logits; {'successful attacks' if label == 'u8' else 'natural errors'}"
        top = np.sort(logits[subset], axis=1)[:, -2:]
        fact(f"comparison.{label}.n", int(subset.sum()), src + "; cohort size")
        fact(f"comparison.{label}.margin", np.median(top[:, 1] - top[:, 0]), src + "; median winning-minus-runner-up raw logit margin", digits=2)
    arms = [cohorts[s] for s in ("natA", "u8")]
    pairs = sorted(set(zip(*arms[0][1:])))
    matched, weights = [], []
    for src, dst in pairs:
        mask = [(true == src) & (predicted == dst) for _, true, predicted in arms]
        if min(t.sum() for t in mask) >= 3:
            matched.append([m[-1, t, dst].mean() for (m, _, _), t in zip(arms, mask)])
            weights.append(int(mask[0].sum()))
    match_src = PREFIX + "c10-s0_{natA,u8}.npz:logits, ea100_mass; sets.npz:labels,natA_y; xp/analyze_x3.py: groups with ≥3 per cohort, weighted by natural-error counts"
    fact("comparison.matched.pairs", len(weights), match_src)
    for arm, value in zip(("natural", "u8"), np.average(matched, axis=0, weights=weights)):
        fact(f"comparison.matched.{arm}", value, match_src, pct=True, digits=2)

    pixels = load("sets", "img_clean", "img_u8")
    x0, xu = (pixels[key].astype(float).reshape(n, -1) / 255 for key in ("img_clean", "img_u8"))
    fact("pixel.u8.l2", np.median(norm(xu - x0)), PREFIX + "sets.npz:img_clean,img_u8; rounded pixels scaled to [0,1], median L2", tier="R", digits=2)
    eps = 8 / 255  # archived n8 budget, xp/stage_x3.py:run
    squared = (np.minimum(eps, x0)**2 + np.minimum(eps, 1 - x0)**2) / 2
    fact("pixel.n8.l2_rms", np.median(np.sqrt(squared.sum(1))),
         PREFIX + "sets.npz:img_clean; median per-image RMS under clipped independent sign noise, not an archived-noise measurement", tier="R", digits=2)

    geometry = {s: load(f"{A}_{s}", "relpert", "actcos") for s in ("u8", "n8")}
    geom = {s: {k: np.median(v, 1) for k, v in d.items()} for s, d in geometry.items()}
    for s in geom:
        fact(f"activation.{s}.b6.cosine", geom[s]["actcos"][sites.index("b6")],
             f"{PREFIX}c10-s0_{s}.npz:actcos; median at b6 over all attempts", digits=2)
    out.chart("geometry", {"panels": [
        lines(x, [line("Untargeted PGD", geom["u8"][k], ATTACK), line("Sign noise", geom["n8"][k], CONTROL, True)],
              "Site", axis, yrange=lim, xticklabels=sites, title=title)
        for k, title, axis, lim in (
            ("relpert", "Relative activation change", "Median relative norm", [0, 1.08 * float(max(geom[s]["relpert"].max() for s in geom))]),
            ("actcos", "Activation direction", "Median cosine", [min(0., float(min(geom[s]["actcos"].min() for s in geom))), 1]),
        )
    ]})

    # The saved intervention norms cover 32 joint modes. Reconstruct the same row swap in the plotted 16.
    op = load(f"op_{A}_{EA}", "vals", "c", "t")
    vals, c, t = op["vals"][:K], op["c"], op["t"]
    adj = np.eye(nsite, k=1) + np.eye(nsite, k=-1)
    diagonal = 0.5 / c[None, :] + t * adj.sum(1)[None, :] - vals[:, None]
    T = np.eye(nsite) * diagonal[:, :, None] - t * adj
    for key, kernel in (("ea", EA), ("knn", KNN)):
        source = f"{PREFIX}op_{A}_{kernel}.npz"
        v = load(f"op_{A}_{kernel}", "vals", "c", "t", "cond")
        d = 0.5 / v["c"][None, :] + v["t"] * adj.sum(1)[None, :] - v["vals"][:K, None]
        cond = np.linalg.cond(np.eye(nsite) * d[:, :, None] - v["t"] * adj)
        assert np.allclose(cond, v["cond"][:K])
        fact(f"depth.{key}_cond", cond.max(), source + ":c,t,vals; maximum 2-norm condition number of T among first K modes", tier="R", digits=1)
    done = json.loads((RAW / "DONE").read_text())
    replay = max(done[f"{A}_{kernel}_replay"] for kernel in (EA, KNN))
    fact("depth.replay", replay, PREFIX + "DONE: seed 0 Shannon and k-NN masked probe replay, maximum absolute joint-coordinate error over full fits", tier="S")
    out.facts["depth.replay"]["text"] = f"{replay:.2g}"
    full = load(f"{A}_u8", f"{EA}_y")[f"{EA}_y"] - clean[f"{EA}_y"]
    delta = full.transpose(2, 0, 1)
    rhs = np.zeros_like(delta, dtype=float)
    rhs[:, -1] = (T @ delta)[:, -1]
    mix = np.linalg.solve(T, rhs).transpose(1, 2, 0)
    ratio = np.median(norm(mix), 1) / np.median(norm(full), 1)
    for site in ("stem", "b9"):
        fact(f"logits_only.{site}", ratio[sites.index(site)],
             f"{PREFIX}c10-s0_{{clean,u8}}.npz:ea100_y and op_c10-s0_ea100.npz:c,t,vals; apply T to full joint-coordinate change, keep only logits RHS, solve; ratio of median norms in first 16 modes at {site}", digits=1, pct=True)
    ck = load("check_logits_only", "local_max_change")
    fact("logits_only.earlier_site_local", float(ck["local_max_change"]), PREFIX + "check_logits_only.npz:local_max_change; saved scalar maximum absolute pre-logits change", tier="S", digits=0)

    loc = [localisation(r, d) for r, d in ((ea_root, ea), (knn_root, knn))]
    for name, (joint, site) in zip((EA, KNN), loc):
        which = np.unravel_index(site.argmax(), site.shape)
        locsrc = f"data/sitex/ops/r20s0-c10-{name}/op.json kinds arrays; fraction of squared norm on two largest images"
        fact(f"localisation.{name}.joint16", joint[-1], locsrc + "; joint mode 16, summed over sites per image", tier="R", digits=1, pct=True)
        fact(f"localisation.{name}.site_max", site[which], locsrc + "; maximum across sites and their first 16 nonconstant walk modes", tier="R", digits=1, pct=True)
        fact(f"localisation.{name}.site_at", sites[which[0]], locsrc + "; site of that maximum", tier="R")
        fact(f"localisation.{name}.site_mode", int(which[1]) + 1, locsrc + "; walk-mode index of that maximum, counting from first nonconstant", tier="R")
    out.chart("localisation", {"panels": [
        bars(labels, [bar("Shannon", q0, ATTACK), bar("k-NN", q1, CONTROL, True)],
             "Share on two images", "", title=title, yrange=[0, max(float(q0.max()), float(q1.max())) * 1.1], fmt="pct")
        for labels, q0, q1, title in (
            ([str(k + 1) for k in range(K)], loc[0][0], loc[1][0], "Each joint mode"),
            (sites, loc[0][1].max(1), loc[1][1].max(1), "Largest walk-mode share at each site"),
        )
    ]})
    out.chart("walk_localisation", heat([loc[1][1], loc[0][1]], sites, list(range(1, K + 1)),
                                        "share on two images", "Site", "Walk mode", fmt="pct", zrange=[0, 1],
                                        slider={"label": "Kernel", "values": ["k-NN", "Shannon"]}, ml=57))

    for s in ("u8", "t8"):
        guess = load(f"{B}_{s}", "logits")["logits"].argmax(1)
        ok = success[s]
        trans = f"{PREFIX}{{c10-s0,c10-s1}}_{s}.npz:logits; sets.npz:labels,target; argmax on attempted images"
        fact(f"success.{s}", ok.mean(), trans + "; success on seed 0", pct=True)
        fact(f"transfer.{s}.flip", (guess[ok] != y[ok]).mean(), trans + "; seed 1 any flip conditional on seed 0 success", digits=1, pct=True)
        fact(f"transfer.{s}.same", (guess[ok] == pred[s][ok]).mean(), trans + "; same destination conditional on seed 0 success", digits=1, pct=True)

    def filmstrip(curves):
        # Fixed 8/255 reference, not the projected lengths or the current menu selection.
        return {
            "sites": ["stem", "b3", "b6", "b7", "b8", "b9"],
            "stat": {"label": "Local A÷N", "kind": "site", "values": curves["u8"] / curves["n8"]},
        }

    out.chart("emb_lead", {
        "type": "emb", "schema": 1, "switchLabel": "Kernel", "switch": [
            {"label": "Shannon", "panels": [{"op": ea["id"], "label": "Shannon perplexity 100"}], "site": "b6"},
            {"label": "k-NN", "panels": [{"op": knn["id"], "label": "k-NN 15"}], "site": "b6", "filmstrip": filmstrip(kmed)},
        ],
        "kinds": ["site", "source", "joint"], "kind": "site", "site": "b6", "K": K,
        "dims": 2, "axes": "pooled:0", "norm": "site", "colour": {"by": "class"},
        "overlays": [{"set": "u8", "draw": "arrows", "from": "clean"}], "overlayMenuLabel": "Perturbation",
        "overlayMenu": ["u2", "u8", "t8"],
        "control": {"set": "n8", "label": "Sign noise ε 8/255", "mode": "side"},
        "arrows": ARROWS, "filmstrip": filmstrip(med), "height": 330,
    })
    card = {
        "answer": "On average at layer 10 when the attack is turned down to 3/255, and from layer 7 at full strength.",
        "numbers": [f"At 3/255 (fools {token('fool.k3')} of 1,000): wrong class overtakes on average only at layer {token('takeover.k3')}",
                    f"At 8/255: overtakes on average from layer {token('takeover.k8')}",
                    f"At each image’s first tested amount that fooled it, {token('firstfool.never')} of 1,000 still had no lasting lead for the full-strength answer"],
    }
    if out.fig_path("thumb").is_file():
        card["thumb"] = f"assets/fig/x_{ID}_thumb.webp"
    out.chart("card", card)
    story(out, sites, knn_root, knn, archive_ids, y, target, natural_y)
    out.write()


if __name__ == "__main__":
    main()
