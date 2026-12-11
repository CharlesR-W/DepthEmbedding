"""Stage-two controls on cached development and fresh probes, without changing the shipped fits."""

from pathlib import Path
import os
import tempfile
import time

import numpy as np

from rob import runner
from rob.inputs import N_PROBE, load_inputs, recenter_site

SEEDS = ("c10-s0", "c10-s1")
PROBES = ("dev", "fresh")
BANKS = ("full", "half0", "half1")
ORIGINAL = ("knn10", "knn15", "knn30", "ea100", "vmf5", "vmf20", "angular")
SEA = ("sea15", "sea50", "sea150")


def sea_site_path(base, net, probe, aff, bank, site):
    return Path(base) / "smooth" / net / probe / aff / bank / f"site-{site}.npz"


def save_arrays(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        name = Path(tmp) / "arrays.npz"
        np.savez(name, **arrays)
        os.replace(name, path)


def sea_site(base, u):
    from rob.sne_retry import solve_site, RetryFailure

    net, probe, aff, bank = [u[k] for k in ("net", "probe", "aff", "bank")]
    site = u["site"]
    images = load_inputs(net, probe, augment=True)
    g = images["grams"][site]
    norm = images["norms"][site]
    test = np.arange(N_PROBE, len(images["labels"]))
    if bank == "full":
        train = np.arange(N_PROBE)
        gram = load_inputs(net, probe)["grams"][site]
        cross = g[N_PROBE:, :N_PROBE]
    else:
        train = runner.halves(images["labels"])[int(bank[-1])]
        gram, cross = recenter_site(g, norm, train, test)
    path = sea_site_path(base, net, probe, aff, bank, site)
    diag = []
    for method in u["methods"]:
        tic = time.monotonic()
        try:
            p, state, checks = solve_site(
                gram,
                int(aff[3:]),
                method=method,
                device="cuda" if u.get("hardware") == "a100" else "cpu",
                cross=cross,
            )
        except RetryFailure as err:
            diag.append(
                dict(method=method, passed=False, seconds=time.monotonic() - tic, checks=err.diagnostics)
            )
            continue
        diag.append(dict(method=method, passed=True, seconds=time.monotonic() - tic, checks=checks))
        from rob import affinity

        oos = state.get("oos_rows")
        if oos is None:
            oos = affinity.checked_rows(cross, state)[0]
        save_arrays(
            path,
            dict(
                P=p,
                rows=oos,
                train_ids=images["ids"][train],
                eval_ids=images["ids"][test],
                site=site,
                method=method,
                aff=aff,
                mu=state["mu"],
                eps=state["eps"],
                scale=state["scale"],
                offset=state["offset"],
                polish=state["polish"],
            ),
        )
        return dict(
            valid=True, attempts=diag, train_ids=images["ids"][train].tolist(), site_name=images["sites"][site]
        )
    return dict(
        valid=False, attempts=diag, train_ids=images["ids"][train].tolist(), site_name=images["sites"][site]
    )


def sea_fit(base, u):
    from rob.operators import _solve
    from xp.dm import joint_forward

    net, probe, aff, bank = [u[k] for k in ("net", "probe", "aff", "bank")]
    data = load_inputs(net, probe, augment=True)
    train = np.arange(N_PROBE) if bank == "full" else runner.halves(data["labels"])[int(bank[-1])]
    kernels = []
    rows = []
    methods = []
    for site in range(len(data["sites"])):
        with np.load(sea_site_path(base, net, probe, aff, bank, site)) as z:
            np.testing.assert_array_equal(z["train_ids"], data["ids"][train])
            np.testing.assert_array_equal(z["eval_ids"], data["ids"][N_PROBE:])
            p = z["P"]
            if int(z["site"]) != site or str(z["aff"]) != aff:
                raise ValueError("misidentified SEA site")
            kernels.append((p + np.eye(len(p))) * 0.5)
            rows.append(z["rows"])
            methods.append(str(z["method"]))
    result = _solve(kernels, 42, 1.0)
    residual = float(np.max(result["residual"]))
    if not np.isfinite(residual) or residual > 1e-5:
        raise ArithmeticError(f"SEA joint residual {residual}")
    ext, cond = joint_forward(np.stack(rows), result)
    if not np.isfinite(ext).all():
        raise ArithmeticError("nonfinite SEA OOS extension")
    save_arrays(
        runner.file(base, net, probe, aff, bank),
        dict(
            vals=result["vals"],
            vecs=result["vecs"].astype("f4"),
            extended=ext.astype("f4"),
            condition=cond,
            c=result["c"],
            t=result["t"],
            tstar=result["tstar"],
            residual=result["residual"],
            site_order=np.arange(len(kernels)),
        ),
    )
    return dict(shape=result["vecs"].shape, methods=methods, max_residual=residual, tstar=result["tstar"])


def run(base, u):
    kind = u["kind"]
    if kind == "smooth-image-recall":
        from rob.recall_rows import worker

        return worker(base, u)
    if kind == "sea-site":
        return sea_site(base, u)
    if kind == "sea-fit":
        return sea_fit(base, u)
    if kind in ("smooth-reference", "smooth-geometry"):
        from rob import smooth_geometry as geom

        if kind == "smooth-reference":
            return geom.reference(base, u["net"], u["probe"])
        return geom.geometry(base, u["net"], u["probe"], u["aff"])
    return runner.run(base, u)
