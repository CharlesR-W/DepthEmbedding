"""Wide-space containment and full heat actions for the relative-coupling sweep."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
from threadpoolctl import threadpool_limits

from opt import sparse_core as sc
from rob import metrics as m
from rob.coupling import FACTORS, _avg
from rob.inputs import load_inputs
from rob.runner import file

REF = "c10-s0"
WIDTH = 42
GRID = 10


def _factor(factor):
    if factor in ("separate", "average"):
        return factor
    value = float(factor)
    if value not in FACTORS:
        raise ValueError(f"Unsupported finite coupling {value}")
    return value


def _key(factor):
    return factor if isinstance(factor, str) else f"{factor:g}"


def _path(base, net, factor):
    return Path(base) / "coupling-extra" / net / (_key(factor) + ".npz")


def _walks(data, net):
    """Rebuild the same sparse, floor-preserving lazy walks as coupling.prepare."""
    path = Path("/results/embed") / net / "c10/knn.npy"
    stored = np.load(path, mmap_mode="r") if path.exists() else None
    out = []
    for i, g in enumerate(data["grams"]):
        nn = stored[i] if stored is not None else sc.knn(np.asarray(g, dtype=float), 15)
        adj = sc.adjacency(nn)
        scale, _, _ = sc.balance_weights(adj)
        out.append(sc.make_walk(adj, scale))
    return out


def _limit_heat(walks, c, labels, limit, grid=GRID, taus=m.HEAT_TIMES):
    """Use the exact block-diagonal or depth-constant semigroup with the same probes.

    At infinity each native input/output depth pair has block exp(-tau Hbar)/L.
    All L native sites contribute to Hbar, including those outside the display grid.
    """
    l, n = len(walks), len(labels)
    if not 1 <= grid <= l:
        raise ValueError("Heat grid must fit the native chain")
    selected = np.rint(np.linspace(0, l - 1, grid)).astype(int)
    held, src = m.heat_banks(labels, 2, 0)
    rng = np.random.default_rng(911)
    z = 2.0 * rng.integers(2, size=(grid, n, 12), dtype=np.int8) - 1.0
    z -= z.mean(1, keepdims=True)
    sources = np.full((n, len(src)), -1.0 / n)
    sources[held[src], np.arange(len(src))] += 1.0
    cols = np.zeros((len(taus), grid, len(held), len(src), grid), dtype="f4")
    if limit == "average":
        # Hbar = (I - sum_l weight_l M_l) / c_eff.
        inv = 1.0 / np.asarray(c)
        eff = 1.0 / inv.mean()
        weights = inv / inv.sum()

        class MeanWalk:
            def __matmul__(self, x):
                return sum(wt * (w @ x) for wt, w in zip(weights, walks))

        rhs = np.column_stack((z.sum(0), sources))[None] / l
        block = m._heat_apply([MeanWalk()], np.array([eff]), 0.0, [0], rhs, taus, 1e-9)[:, 0]
        sketch = np.repeat(block[:, None, :, :12], grid, axis=1)
        cols[:] = block[:, None, held, 12:, None]
        return sketch, cols
    if limit != "separate":
        raise ValueError(limit)
    sketch = np.empty((len(taus), grid, n, 12), dtype="f4")
    for i, site in enumerate(selected):
        rhs = np.column_stack((z[i], sources))[None]
        block = m._heat_apply([walks[site]], c[site : site + 1], 0.0, [0], rhs, taus, 1e-9)[:, 0]
        sketch[:, i] = block[:, :, :12]
        cols[:, i, :, :, i] = block[:, held, 12:]
    return sketch, cols


def _wide_modes(walks, c, tstar, factor):
    n = len(walks[0].u)
    joint = sc.Joint(walks, c)
    if factor == "separate":
        vals, vecs, residual = [], [], []
        for w, cl in zip(walks, c):
            op = LinearOperator((n, n), lambda x: w @ x, dtype=float)
            lam, v = eigsh(op, k=WIDTH + 1, which="LA", tol=1e-9, v0=np.random.default_rng(280).normal(size=n))
            # The leading spatially constant mode has eigenvalue 1.
            v = v[:, -2::-1]
            val = (1.0 - lam[-2::-1]) / cl
            residual.extend(np.linalg.norm((v - w @ v) / cl - v * val, axis=0))
            vals.append(val)
            vecs.append(v)
        return np.stack(vals), np.stack(vecs), max(residual)
    if factor == "average":
        val, v = _avg(joint, WIDTH)
        resid = joint.apply(v, 0.0).mean(0) - v[0] * val
        return val, v, float(np.sqrt(len(c)) * np.linalg.norm(resid, axis=0).max())
    t = float(factor) * tstar
    if factor >= 16.0:
        inverse = sc.SparseInverse(joint, t, tol=2e-11)
        val, v, _ = sc.modes(joint.shape, t, WIDTH, inverse.solve, joint.apply, ncv=100, tol=1e-9)
    else:
        val, v, _ = sc.normal_modes(joint, t, WIDTH, ncv=100, tol=1e-9)
    r = joint.apply(v, t) - v * val
    return val, v, float(np.linalg.norm(r.reshape(-1, WIDTH), axis=0).max())


def prepare_extra(base, net, factor):
    """One independently retryable network/factor cache. The mainline is reused in place."""
    factor = _factor(factor)
    if factor == 1.0:
        with np.load(file(base, net, "dev", "knn15", "full")) as z:
            if not {"vecs", "heat", "heat_columns"} <= set(z.files) or z["vecs"].shape[2] < WIDTH:
                raise ValueError("Incomplete mainline 42-space or heat actions")
        return dict(net=net, factor=_key(factor), source="mainline", seconds=0.0)
    start = monotonic()
    with threadpool_limits(limits=1):
        data = load_inputs(net, "dev")
        with np.load(Path(base) / "coupling" / (net + ".npz")) as old:
            np.testing.assert_array_equal(old["ids"], data["ids"])
            c = (1.0 - old["site_lam"][:, :8]).mean(1)
        tstar = json.loads((Path(base) / "coupling" / (net + ".json")).read_text())["tstar"]
        walks = _walks(data, net)
        mode_start = monotonic()
        result = dict(ids=data["ids"], labels=data["labels"])
        residual = None
        # A's 16-dimensional test space always comes from the original archive.
        if net != REF:
            vals, wide, residual = _wide_modes(walks, c, tstar, factor)
            if not np.isfinite(residual) or residual > 1e-5:
                raise ArithmeticError(f"Wide solve residual {residual:g}")
            result.update(wide=wide.astype("f4"), wide_vals=vals)
        heat_start = monotonic()
        if isinstance(factor, str):
            heat, columns = _limit_heat(walks, c, data["labels"], factor)
        else:
            heat = m.heat_sketch(walks, c, tstar * factor)
            columns = m.heat_columns(walks, c, tstar * factor, data["labels"])
        if not np.all(np.isfinite(heat)) or not np.all(np.isfinite(columns)):
            raise ArithmeticError("Non-finite heat action")
        p = _path(base, net, factor)
        p.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=p.parent) as tmp:
            pending = Path(tmp) / "cache.npz"
            np.savez(pending, **result, heat=heat, heat_columns=columns)
            pending.replace(p)
    return dict(
        net=net,
        factor=_key(factor),
        source=str(p),
        max_residual=residual,
        seconds=monotonic() - start,
        seconds_modes=heat_start - mode_start,
        seconds_heat_write=monotonic() - heat_start,
    )


def _containment(a, b, labels, draws):
    rng = np.random.default_rng(0)
    train, test = m._split(labels, rng)
    pa, ra, ea = m._basis(a[:, test], 16)
    pb, rb, eb = m._basis(b[:, test], WIDTH)
    path = m.fractional_path(len(a), len(b))

    def score(p):
        return m._projector_at(pa, pb, ra, rb, path, p, containment=True)

    sites = score(np.arange(len(test)))
    obs = float(sites.mean())
    result = dict(
        observed=obs,
        sites=sites.tolist(),
        rank_a=ra.tolist(),
        rank_b=rb.tolist(),
        energy_a=ea.tolist(),
        energy_b=eb.tolist(),
        path=np.stack(path, axis=1).tolist(),
    )
    for tag, within in (("free", False), ("within_class", True)):
        null = []
        for _ in range(draws):
            m._perm(labels[train], rng, within)  # synchronize with the primary test's permutation stream
            null.append(float(score(m._perm(labels[test], rng, within)).mean()))
        result[tag] = m.calibrate(obs, null) if draws else None
    return result


def summary_extra(base, net, factor, draws=39):
    if net == REF:
        raise ValueError("A target network distinct from seed zero is required")
    factor = _factor(factor)
    wide_key = "vecs" if factor == 1.0 else "wide"
    path = lambda n: file(base, n, "dev", "knn15", "full") if factor == 1.0 else _path(base, n, factor)
    narrow_key = (
        ("site_vecs" if factor == "separate" else "avg_vecs")
        if isinstance(factor, str)
        else f"vecs_{FACTORS.index(factor)}"
    )
    with (
        threadpool_limits(limits=1),
        np.load(Path(base) / "coupling" / (REF + ".npz")) as old,
        np.load(path(REF)) as ref,
        np.load(path(net)) as target,
    ):
        labels = old["labels"]
        if factor != 1.0:
            np.testing.assert_array_equal(old["ids"], ref["ids"])
            np.testing.assert_array_equal(old["ids"], target["ids"])
        result = _containment(old[narrow_key], target[wide_key], labels, draws)
        return dict(
            net=net,
            factor=_key(factor),
            source="coupling-extra",
            dimensions=[16, WIDTH],
            grid=GRID,
            draws=draws,
            containment=result,
            heat=m.heat_agreement(ref["heat"], target["heat"]),
            heat_null=m.heat_column_null(ref["heat_columns"], target["heat_columns"], labels, draws=draws),
        )


def check_small():
    """Independently form the dense semigroups of both limiting operators."""
    from scipy.linalg import block_diag, expm
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(715)
    l, n, grid = 5, 52, 3
    c = np.linspace(0.25, 0.5, l)
    walks = []
    for _ in range(l):
        p = np.eye(n)[rng.permutation(n)]
        local = 0.5 * np.eye(n) + 0.25 * (p + p.T)
        walks.append(sc.Walk(csr_matrix(0.9 * local), np.full(n, np.sqrt(0.1 / n))))
    labels = np.arange(n) % 2
    sites = np.rint(np.linspace(0, l - 1, grid)).astype(int)
    held, src = m.heat_banks(labels)
    h = np.stack([(np.eye(n) - w.dense()) / cl for w, cl in zip(walks, c)])
    z = 2.0 * np.random.default_rng(911).integers(2, size=(grid, n, 12), dtype=np.int8) - 1.0
    z -= z.mean(1, keepdims=True)
    for limit in ("average", "separate"):
        sketch, columns = _limit_heat(walks, c, labels, limit, grid=grid, taus=(1.0,))
        heat = (
            block_diag(*[expm(-hl) for hl in h])
            if limit == "separate"
            else np.kron(np.ones((l, l)) / l, expm(-h.mean(0)))
        )
        heat = heat @ np.kron(np.eye(l), np.eye(n) - 1.0 / n)
        heat = heat.reshape(l, n, l, n)[sites][:, :, sites, :]
        hz = (heat.reshape(grid * n, grid * n) @ z.reshape(grid * n, 12)).reshape(grid, n, 12)
        np.testing.assert_allclose(sketch[0], hz, atol=2e-7)
        np.testing.assert_allclose(
            columns[0], heat[:, held][:, :, :, held[src]].transpose(0, 1, 3, 2), atol=2e-7
        )
        _, _, residual = _wide_modes(walks, c, 3.0, limit)
        assert residual < 1e-7
    wide = rng.normal(size=(4, 160, WIDTH))
    obs = _containment(wide[:, :, :16], wide, np.arange(160) % 4, 0)
    np.testing.assert_allclose(obs["sites"], 1.0, atol=1e-10)
    assert obs["rank_a"] == [16] * 4 and obs["rank_b"] == [WIDTH] * 4


if __name__ == "__main__":
    check_small()
    print("Both limiting heat operators and wide-space containment passed.")
