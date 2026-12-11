"""Fit and package the full-chain coupling sensitivity experiment."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

CASES = ("cifar", "inval", "c10up")
RATIOS = (1/100, 1/30, 1/10, 1/3, 1., 3., 10., 30., 100.)
DIMS = (32, 128)


def fit_case(case, reference, dest):
    """Fit the same operators as mono.compute, changing only the coupling."""
    import spacetime as st
    from mono.geometry import ATOL, build_site, completed
    from mono.inputs import load, sha256

    start = time.monotonic()
    inputs = load(case, False, None)
    assert sha256(inputs.ids) == reference["probe_ids_sha256"]
    sites = [build_site(name, gram, nn, walk) for name, gram, nn, walk in
             zip(inputs.sites[1:-1], inputs.grams[1:-1],
                 inputs.neighbours[1:-1], inputs.walks[1:-1], strict=True)]
    assert [site.name for site in sites] == reference["sites"]
    walks = np.stack([site.walk for site in sites])
    units = np.array([site.unit for site in sites])
    np.testing.assert_allclose(units, reference["c"], rtol=1e-9, atol=1e-12)
    spectra = (np.stack([site.lam for site in sites]), np.stack([site.vec for site in sites]))
    tstar = st.balance_direct(walks, units, eigs=spectra)
    np.testing.assert_allclose(tstar, reference["tstar"], rtol=1e-8)
    del spectra, sites, inputs

    dest.mkdir(parents=True, exist_ok=True)
    setup = time.monotonic() - start
    timings = []
    for i, ratio in enumerate(RATIOS):
        start = time.monotonic()
        t = ratio * reference["tstar"]
        solver = st.Solver(walks, units, t)
        count = max(DIMS) + 8
        while True:
            values, frames = st.modes(walks, units, t, k=count, solver=solver)
            residual = st.residual(walks, units, t, values, frames)
            assert residual.max() < ATOL, (case, ratio, residual.max())
            cutoffs = [completed(values, k, residual) for k in DIMS]
            if max(cutoffs) < count:
                break
            count += 16
        if ratio == 1:
            np.testing.assert_allclose(values[0], st.temporal_eigs(len(walks), t)[1],
                                       atol=1e-9, rtol=1e-8)
        del solver
        np.savez_compressed(dest / f"{i}.npz", values=values, frames=frames.astype(np.float32),
                            cutoffs=cutoffs, residual_max=residual.max(), ratio=ratio, t=t)
        seconds = time.monotonic() - start
        timings.append(seconds)
        print(case, ratio, round(seconds, 2), float(residual.max()), flush=True)
    return dict(setup_seconds=setup, fit_seconds=timings)


def bootstrap_counts(n, rng):
    indices = rng.integers(0, n, (2000, n))
    return np.stack([np.bincount(row, minlength=n) for row in indices], axis=1).astype(float)


def summarize_curve(d2, counts, sites, raw_steps):
    distance = np.sqrt(d2.mean(1))
    relative = distance / distance[0]
    boot = np.sqrt((d2 @ counts) / d2.shape[1]) / distance[0]
    steps = np.diff(relative)
    intervals = np.percentile(np.diff(boot, axis=0), [2.5, 97.5], axis=1).T
    i = int(np.argmax(steps))
    return dict(
        rms_to_logits=distance.tolist(),
        relative_to_stem=relative.tolist(),
        curve_bootstrap_95=np.percentile(boot, [2.5, 97.5], axis=1).T.tolist(),
        signed_steps=steps.tolist(),
        step_bootstrap_95=intervals.tolist(),
        largest_signed_step=float(steps[i]),
        largest_edge=list(sites[i:i+2]),
        largest_step_bootstrap_95=intervals[i].tolist(),
        bootstrap_95_max_nonnegative=np.percentile(
            np.maximum(np.diff(boot, axis=0).max(0), 0), [2.5, 97.5]).tolist(),
        resolved_rises=[dict(edge=list(sites[j:j+2]), rise=float(steps[j]))
                        for j in np.flatnonzero(intervals[:, 0] > 0)],
        pearson={key: float(np.corrcoef(-steps, value)[0, 1]) for key, value in raw_steps.items()},
    )


def trajectory(frames, values, counts, sites, raw_steps):
    x = frames.astype(np.float64) * np.exp(-values)
    d2 = np.sum((x - x[-1]) ** 2, axis=-1)
    st2 = np.sum(np.diff(x, axis=0) ** 2, axis=-1)
    row = summarize_curve(d2, counts, sites, raw_steps)
    away = np.diff(np.sqrt(d2), axis=0) > 0
    path = np.sqrt(st2).sum(0)
    straightness = np.divide(np.sqrt(d2[0]), path, out=np.full_like(path, np.nan), where=path > 0)
    row.update(relative_rms_steps=(np.sqrt(st2.mean(1)) / row["rms_to_logits"][0]).tolist(),
               away_by_step=away.mean(1).tolist(), any_away=float(away.any(0).mean()),
               mean_away=float(away.mean()), straightness_25_50_75=
               np.nanpercentile(straightness, [25, 50, 75]).tolist())
    return row


def shared_support(frames, values, counts, sites, raw_steps):
    """Compare unit-norm mode slices weighted by the energy shared with logits."""
    energy = np.sum(frames ** 2, axis=1) * np.exp(-2 * values)
    shared = np.minimum(energy, energy[-1])
    total = shared.sum(1)
    if not np.all(total > 0):
        raise ValueError("a site has no shared mode energy with logits")
    norms = np.linalg.norm(frames, axis=1, keepdims=True)
    unit = np.divide(frames, norms, out=np.zeros_like(frames), where=norms > 0)
    # Weight each squared coordinate discrepancy before summing over modes.
    d2 = np.einsum("lnk,lk->ln", (unit - unit[-1]) ** 2, shared / total[:, None])
    row = summarize_curve(d2, counts, sites, raw_steps)
    row["shared_energy_fraction"] = (2 * total / (energy.sum(1) + energy[-1].sum())).tolist()
    row["shared_effective_modes"] = (total ** 2 / (shared ** 2).sum(1)).tolist()
    return row


def slice_amplitude_fraction(frames, values, rms):
    """Fraction of squared RMS attributable to unequal slice norms alone."""
    norms = np.linalg.norm(frames, axis=1) * np.exp(-values)
    amplitude = np.sum((norms - norms[-1]) ** 2, axis=1)
    total = frames.shape[1] * np.square(rms)
    fraction = np.divide(amplitude, total, out=np.zeros_like(total), where=total > 0)
    # The logits-to-logits distance is zero, so it has no such fraction.
    return [*fraction[:-1].tolist(), None]


def raw_curves(doc, sites):
    progress = doc["progress"]
    target = progress["targets"]["logits"]
    indices = [progress["sites"].index(name) for name in sites]
    curves = {
        "rsa": np.array(target["distance"])[indices],
        "neighbour": 1 - np.array(target["kernel_nn_overlap"])[indices],
    }
    return {key: value / value[0] for key, value in curves.items()}


def reproduction(ref_frames, ref_values, fit_frames, fit_values, counts, sites, raw_steps):
    np.testing.assert_allclose(fit_values, ref_values, rtol=0, atol=1e-8)
    ref = trajectory(ref_frames, ref_values, counts, sites, raw_steps)
    fit = trajectory(fit_frames, fit_values, counts, sites, raw_steps)
    metrics = ("rms_to_logits", "relative_to_stem", "relative_rms_steps", "curve_bootstrap_95",
               "signed_steps", "step_bootstrap_95", "straightness_25_50_75",
               "bootstrap_95_max_nonnegative")
    errors = {key: float(np.max(np.abs(np.asarray(ref[key]) - fit[key]))) for key in metrics}
    assert max(errors.values()) < 1e-6, errors
    for key in ("away_by_step", "any_away", "mean_away"):
        np.testing.assert_allclose(fit[key], ref[key], rtol=0, atol=1e-12, err_msg=key)
    for key in ("largest_edge", "resolved_rises"):
        assert fit[key] == ref[key], (key, fit[key], ref[key])
    return dict(passed=True, max_abs_errors=errors,
                max_eigenvalue_abs_error=float(np.max(np.abs(fit_values - ref_values))),
                away_shares_exact=True, archive=ref)


def package(parts, data):
    import spacetime as st

    rng = np.random.default_rng(0)
    output = {}
    for case in CASES:
        base = data / case
        doc = json.loads((base / "summary.json").read_text())
        chain = doc["chains"]["full"]
        sites = chain["sites"]
        raw = raw_curves(doc, sites)
        raw_steps = {key: -np.diff(value) for key, value in raw.items()}
        with np.load(base / "arrays.npz", allow_pickle=False) as archive:
            ref_frames = archive["frames/full"]
            ids = archive["probe_ids"]
        ref_k = min(chain["K"]["32"], ref_frames.shape[-1])
        counts = bootstrap_counts(ref_frames.shape[1], rng)
        arrays = dict(sites=np.asarray(sites), probe_ids=ids, ratios=np.asarray(RATIOS))
        rows = []
        gate = None
        for i, ratio in enumerate(RATIOS):
            with np.load(parts / case / f"{i}.npz") as part:
                assert part["ratio"].item() == ratio
                values = part["values"]
                frames = part["frames"].astype(np.float64)
                k, k_wide = map(int, part["cutoffs"])
                t = float(part["t"])
                residual = float(part["residual_max"])
            assert frames.shape[:2] == ref_frames.shape[:2]
            assert t == ratio * chain["tstar"]
            if ratio == 1:
                assert k == ref_k
                gate = reproduction(ref_frames[:, :, :k], np.asarray(chain["eigenvalues"][:k]),
                                    frames[:, :, :k], values[:k], counts, sites, raw_steps)
            x = frames[:, :, :k]
            share = st.depth_weight(x)
            use = 1 / (share ** 2).sum(1)
            row = trajectory(x, values[:k], counts, sites, raw_steps)
            display = x.astype(np.float16)
            wide_frames = frames[:, :, :k_wide]
            wide_values = values[:k_wide]
            wide = trajectory(wide_frames, wide_values, counts, sites, raw_steps)
            wide["rms_squared_from_slice_amplitude"] = slice_amplitude_fraction(
                wide_frames, wide_values, wide["rms_to_logits"])
            row.update(ratio=ratio, t=t, k=k, k_wide=k_wide, residual_max=residual,
                       effective_sites_25_50_75=np.percentile(use, [25, 50, 75]).tolist(),
                       effective_sites_by_mode=use.tolist(), site_mode_share=share.tolist(),
                       rms_squared_from_slice_amplitude=slice_amplitude_fraction(
                           x, values[:k], row["rms_to_logits"]),
                       weighted_site_energy_share=(
                           share.T @ np.exp(-2 * values[:k]) / np.exp(-2 * values[:k]).sum()
                       ).tolist(),
                       wide=wide,
                       shared=shared_support(x, values[:k], counts, sites, raw_steps),
                       frame_float16_max_abs_error=float(np.max(np.abs(display - x))))
            row["pearson_without_final_edge"] = {
                key: float(np.corrcoef(-np.asarray(row["signed_steps"][:-1]), val[:-1])[0, 1])
                for key, val in raw_steps.items()
            }
            arrays[f"frames/{i}"] = display
            arrays[f"eigenvalues/{i}"] = values[:k]
            rows.append(row)
        assert gate and gate["passed"]
        result = dict(case=case, sites=sites, tstar=chain["tstar"], ratios=list(RATIOS),
                      probe_ids_sha256=doc["provenance"]["probe_ids_sha256"],
                      bootstrap=dict(draws=2000, seed=0, case_order=CASES, pointwise=True),
                      raw={key: val.tolist() for key, val in raw.items()},
                      reproduction=gate, rows=rows)
        np.savez_compressed(base / "coupling.npz", **arrays)
        (base / "coupling.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
        output[case] = result
    return output


def plot(output, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = ("ResNet-20 on CIFAR-10", "ResNet-50 on ImageNet", "ResNet-50 on upsampled CIFAR-10")
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), layout="constrained", sharex="col")
    norm = matplotlib.colors.LogNorm(RATIOS[0], RATIOS[-1])
    cmap = matplotlib.colormaps["viridis"]
    for col, (case, title) in enumerate(zip(CASES, titles, strict=True)):
        doc = output[case]
        sites = doc["sites"]
        ax = axes[0, col]
        x = np.arange(len(sites))
        for row in doc["rows"]:
            ratio = row["ratio"]
            color = cmap(norm(ratio))
            width = 2.4 if ratio == 1 else 1.25
            ax.plot(x, row["relative_to_stem"], color=color, lw=width)
            axes[1, col].plot(x[:-1] + .5, -np.asarray(row["signed_steps"]),
                             color=color, lw=width)
        for key, style, label in (("rsa", "--", "Raw RSA"), ("neighbour", ":", "Raw neighbour distance")):
            ax.plot(x, doc["raw"][key], style, color="#242424", lw=1.8, label=label)
            axes[1, col].plot(x[:-1] + .5, -np.diff(doc["raw"][key]), style, color="#242424", lw=1.8)
        ax.set_title(title)
        axes[1, col].axhline(0, color="#999999", lw=.7, zorder=0)
        axes[1, col].set_xticks(x, sites, rotation=55, ha="right")
        for panel in axes[:, col]:
            panel.grid(axis="y", alpha=.22)
            panel.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(loc="lower left", fontsize=8, frameon=False)
    axes[0, 0].set_ylabel("Distance to logits / stem distance")
    axes[1, 0].set_ylabel("Drop at each edge / stem distance")
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes,
                       ticks=RATIOS, shrink=.88, pad=.02)
    bar.set_ticklabels(["1/100", "1/30", "1/10", "1/3", "1", "3", "10", "30", "100"])
    bar.set_label("Coupling / balance coupling")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/mono"))
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    plot(package(args.parts, args.data), args.figure)


if __name__ == "__main__":
    main()
