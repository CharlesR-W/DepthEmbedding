import os
from pathlib import Path
import time
import numpy as np


def halves(labels):
    rng = np.random.default_rng(6201)
    parts = [rng.permutation(np.flatnonzero(labels[:2000] == c)) for c in np.unique(labels[:2000])]
    return tuple(np.sort(np.concatenate([p[i * 100 : (i + 1) * 100] for p in parts])) for i in range(2))


def file(base, net, probe, aff, bank, variant="default"):
    return base / "fits" / net / probe / f"{aff}_{bank}_{variant}.npz"


def existing(net):
    path = {
        "c10-s0": "r20s0b",
        "c10-s1": "salign/resnet20-relu-seed1",
        "r56s0": "salign/resnet56-relu-seed0",
        "v16s0": "v16s0",
    }[net]
    return Path("/out/analysis") / path / "spacetime" / "st_64000_0.npz"


def restore(z, idx):
    u = z["vecs"][0, idx].astype(float) * z["vmax"][0, idx, :, :, None] / 32767
    u /= np.maximum(1e-300, np.linalg.norm(u, axis=2, keepdims=True))
    return (u * np.sqrt(z["weight"][0, idx, :, :, None])).transpose(1, 2, 0)


def run(base, u):
    from rob.inputs import load_inputs, fit_cosines

    os.environ["ROB_SEA_SOLVER"] = u.get("solver", "Adam")
    kind = u["kind"]
    net = u.get("net", "c10-s0")
    probe = u.get("probe", "dev")
    if kind == "coupling-extra-input":
        from rob.coupling_extra import prepare_extra

        return prepare_extra(base, net, u["factor"])
    if kind == "coupling-extra":
        from rob.coupling_extra import summary_extra

        return summary_extra(base, net, u["factor"])
    if kind == "split-extra":
        from rob.split_extra import run as split_extra

        return split_extra(base, net, probe, u["aff"])
    if kind == "qdg":
        from rob.qdg import prepare

        return prepare(base, net, probe)
    if kind == "prepare":
        a = load_inputs(net, probe, augment=True)
        return dict(shape=a["grams"].shape, source=a["source"], ids=a["ids"], sites=a["sites"])
    if kind == "fit":
        from rob.operators import fit
        from rob.metrics import heat_sketch, heat_columns

        bank = u.get("bank", "full")
        aff = u["aff"]
        variant = u.get("variant", "default")
        p = file(base, net, probe, aff, bank, u.get("fit_variant", variant))
        p.parent.mkdir(parents=True, exist_ok=True)
        a = load_inputs(net, probe, augment=bank != "full")
        if bank == "full":
            C = a["grams"]
            cross = None
        else:
            train = halves(a["labels"])[int(bank[-1])]
            C, cross = fit_cosines(a, train, np.arange(2000, 2400))
        start = time.monotonic()
        nn = None
        if bank == "full" and aff == "knn15" and probe == "dev":
            origin = Path("/results/embed") / net / "c10" / "knn.npy"
            if origin.exists():
                nn = np.load(origin)

        def heat(w, c, t):
            return heat_sketch(w, c, t), heat_columns(w, c, t, a["labels"])

        op = fit(
            C,
            aff,
            k=u.get("k", 42),
            cross=cross,
            solve_method=u.get("solve_method", "default"),
            neighbors=nn,
            heat_action=heat if u.get("heat") else None,
            coupling=u.get("coupling", 1.0),
            shuffle=u.get("shuffle"),
            device="cuda" if u.get("hardware") in ("gpu", "a100") else "cpu",
        )
        timing = time.monotonic() - start
        arrays = {
            key: op[key]
            for key in ("vals", "vecs", "extended", "condition", "c", "t", "tstar", "residual", "site_order")
            if key in op and op[key] is not None
        }
        for key in ("vecs", "extended"):
            if key in arrays:
                arrays[key] = arrays[key].astype("f4")
        if "heat_action" in op:
            arrays["heat"], cols = op["heat_action"]
            if cols is not None:
                arrays["heat_columns"] = cols
        pending = p.with_suffix(".pending.npz")
        np.savez(pending, **arrays)
        pending.replace(p)
        return dict(
            shape=arrays["vecs"].shape,
            seconds_fit=timing,
            phases=op["seconds"],
            diagnostics=op["diagnostics"],
            tstar=op["tstar"],
            max_residual=float(np.max(op["residual"])),
        )
    if kind == "affinity":
        from rob.affinity import build

        a = load_inputs(net, probe)
        l = u.get("site", 0)
        g = a["grams"][l]
        sel = np.arange(0, 2000, 2) if u.get("n", 1000) == 1000 else np.arange(2000)
        from rob.inputs import recenter_site

        g, cross = recenter_site(g, a["norms"][l], sel, sel[::40] + 1) if len(sel) < 2000 else (g, None)
        tick = time.monotonic()
        output = build(g, u["aff"], cross=cross, device="cuda")
        return dict(seconds_kernel=time.monotonic() - tick, diagnostics=output[-1])
    if kind == "coupling-prep":
        from rob.coupling import prepare

        return prepare(base, net)
    from rob.analyze import analyze

    return analyze(base, u)
