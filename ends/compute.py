"""Run the ends-only experiment on one network's lazy walks."""
from dataclasses import replace
import time

import numpy as np

from constants import KS, NEIGHBOURS, RESIDUAL_ATOL
from metrics import Fit, compare, matches, neighbours
import spacetime as st
from viewer import reproduce

N_MODES = 24
SWEEP = (1/16, 1/4, 1, 4, 16)
CHANCE_DRAWS = 20
BROKEN_DRAWS = 5


def fit(walks, scales, eigs, sites, selected, t=None, tstar=None):
    """Use the fit_op operator with cached site spectra and optional fixed coupling."""
    ms, c = walks[selected], scales[selected]
    if t is None:
        sel_eigs = tuple(x[selected] for x in eigs)
        tstar = t = st.balance_direct(ms, c, eigs=sel_eigs)
        del sel_eigs
    vals, vecs = st.modes(ms, c, t, k=N_MODES)
    residuals = st.residual(ms, c, t, vals, vecs)
    assert np.max(residuals) < RESIDUAL_ATOL, (selected, t, residuals)
    if t == tstar:
        np.testing.assert_allclose(vals[0], st.temporal_eigs(len(selected), t)[1], atol=1e-9, rtol=1e-8)
    end_sites = (sites[selected[0]], sites[selected[-1]])
    return Fit(end_sites, np.tile(vals, (2, 1)), vecs[[0, -1]],
               np.tile(residuals, (2, 1)), c, tstar, t, tuple(sites[i] for i in selected))


def own(walks, scales, eigs, sites, selected):
    lam, vec = eigs
    c = scales[selected]
    vals = (1 - lam[selected, 1:N_MODES+1]) / c[:, None]
    frames = vec[selected, :, 1:N_MODES+1]
    residuals = np.stack([st.residual(walks[i:i+1], scales[i:i+1], 0, w, f[None])
                          for i, w, f in zip(selected, vals, frames, strict=True)])
    end_sites = tuple(sites[i] for i in selected)
    return Fit(end_sites, vals, frames, residuals, c, None, None, end_sites, joint=False)


def identical(walks, scales, eigs, sites, stem, length, labels):
    selected = np.repeat(stem, length)
    h = (1 - eigs[0][stem, 1:]) / scales[stem]
    tau = st.temporal_eigs(length, 1)[1]
    tstar = h[0] / tau
    # Keep depth-varying modes out of even the largest recorded cutoff band.
    tstrong = 1.1 * (h[N_MODES] - h[0]) / tau
    reference = own(walks, scales, eigs, sites, selected[[0, -1]])
    inputs = (walks, scales, eigs, sites, selected)
    output = {}
    for tag, t in (("tstar", tstar), ("strong", tstrong)):
        result = fit(*inputs, t=t, tstar=tstar)
        products = h[:, None] + st.temporal_eigs(length, t)[None, :]
        ii, jj = np.unravel_index(np.argsort(products, axis=None)[:N_MODES], products.shape)
        error = float(np.max(np.abs(result.values[0] - products[ii, jj])))
        assert error < 1e-8, (tag, length, error)
        checks = {"product_max_eval_error": error}
        # The physical sites coincide, so label the two ends separately in metrics.
        control_sites = ("first_copy", "last_copy")
        result = replace(result, sites=control_sites)
        comparison = replace(reference, sites=control_sites)
        measurements, arrays, bands = compare(result, comparison, labels)
        for k in KS:
            # A cutoff inside a tie need not have a unique rank. Check the completed band there.
            m = bands[str(k)]
            for site in result.sites:
                row = measurements[site][str(m)]
                expected = len(np.unique(ii[:m]))
                row["predicted_rank"] = expected
                assert row["rank"] == expected, (tag, length, m, row)
                if tag == "strong":
                    assert abs(row["subspace_overlap"] - 1) < 1e-8, (length, m, row)
            checks[str(k)] = dict(K=m, predicted_rank=expected)
            if m == k:
                continue
            for site in result.sites:
                measurements[site][str(k)]["product_rank_in_analytic_order"] = len(np.unique(ii[:k]))
        output[f"identical-{length}@{tag}"] = (result, measurements, arrays, bands, checks)
    return output


def run(walks, eigs, sites, labels, pinned, seed):
    start = time.monotonic()
    scales = (1 - eigs[0][:, 1:1+st.SCALE_R]).mean(axis=1)
    # Walk 0 is pixels; the native sites start at 1.
    length = len(sites) - 1
    native = np.arange(1, length + 1)
    native_ends, pixel_ends = np.array([1, length]), np.array([0, length])
    full = fit(walks, scales, eigs, sites, native)
    reproduced, agreement, reproduction_diag = reproduce(full, pinned)
    print("viewer reproduction passed", sites[-1], reproduction_diag, flush=True)

    def solve(selected, **kwargs):
        return fit(walks, scales, eigs, sites, np.asarray(selected), **kwargs)

    ends = solve(native_ends)
    pixel_full = solve(np.arange(length+1))
    pixel_end = solve(pixel_ends)
    work = {
        "full": (full, full),
        "ends": (ends, full),
        "ends@tfull": (solve(native_ends, t=full.t, tstar=ends.tstar), full),
        "ends@gap": (solve(native_ends, t=st.temporal_eigs(length, full.t)[1] / 2, tstar=ends.tstar), full),
        "own": (own(walks, scales, eigs, sites, native_ends), full),
        "full+pix": (pixel_full, pixel_full),
        "pix-ends": (pixel_end, pixel_full),
        "pix-own": (own(walks, scales, eigs, sites, pixel_ends), pixel_full),
    }
    for name, first, nsites, reference in (("interior-replaced", 1, length, full),
                                            ("pix-interior-replaced", 0, length+1, pixel_full)):
        left = (nsites + 1) // 2
        selected = [first] * left + [length] * (nsites - left)
        work[name] = (solve(selected, t=reference.t), reference)
    for factor in SWEEP:
        result = ends if factor == 1 else solve(native_ends, t=factor * ends.tstar, tstar=ends.tstar)
        work[f"ends@{factor:g}x"] = (result, full)
    for nsites in (2, 3, 4, 6, length):
        selected = native[np.rint(np.linspace(0, length-1, nsites)).astype(int)]
        result = {2: ends, length: full}.get(nsites)
        work[f"kept-{nsites}"] = (result if result is not None else solve(selected), full)

    rng = np.random.default_rng(seed)
    perms = np.stack([rng.permutation(len(labels)) for _ in range(BROKEN_DRAWS)])
    for index, perm in enumerate(perms, 1):
        inverse = np.argsort(perm)
        permuted_walks = np.stack([walks[0], walks[1], walks[-1][np.ix_(perm, perm)]])
        permuted_eigs = (eigs[0][[0, 1, -1]], np.stack([eigs[1][0], eigs[1][1], eigs[1][-1, perm]]))
        for tag, first, reference in (("broken", 1, full), ("pix-broken", 0, pixel_full)):
            result = fit(permuted_walks, scales[[0, 1, -1]], permuted_eigs,
                         (sites[0], sites[1], sites[-1]), np.array([first, 2]))
            # Solver order is permuted at logits only. Restore original IDs for scoring.
            result.frames[1] = result.frames[1, inverse]
            work[f"{tag}-{index}"] = (result, reference)

    measures, arrays, diagnostics = {}, {}, {}
    for name, (result, reference) in work.items():
        m, a, bands = compare(result, reference, labels)
        record(name, result, m, a, bands, measures, arrays, diagnostics)
    for nsites in (2, length):
        for name, (result, measures_i, arrays_i, bands, checks) in identical(
                walks, scales, eigs, sites, 1, nsites, labels).items():
            record(name, result, measures_i, arrays_i, bands, measures, arrays, diagnostics)
            diagnostics[name].update(checks=checks)

    for name, site_rows in reproduced.items():
        measures[f"reproduction-{name}"] = site_rows
    arrays.update({f"reproduction-{key.replace('.', '/', 1)}": x for key, x in agreement.items()})
    diagnostics["reproduction"] = reproduction_diag
    probabilities = {}
    for key, fit_i in (("chance", full), ("pix-chance", pixel_full)):
        probabilities[key] = {}
        for site_idx, site in enumerate(fit_i.sites):
            probabilities[key][site] = {}
            for k in KS:
                y, _, _, nn = fit_i.geometry(site_idx, k)
                # Relabel rows, transport the already fitted neighbour list into that order.
                controls = []
                for _ in range(CHANCE_DRAWS):
                    perm = rng.permutation(len(y))
                    controls.append(matches(nn, np.argsort(perm)[nn[perm]]))
                counts = np.stack(controls)
                arrays[f"{key}/{site}.{k}"] = counts
                probabilities[key][site][str(k)] = dict(
                    neighbour_agreement=float(counts.mean() / NEIGHBOURS),
                    expected=NEIGHBOURS / (len(y) - 1),
                    draw_min=float(counts.mean(1).min() / NEIGHBOURS),
                    draw_max=float(counts.mean(1).max() / NEIGHBOURS),
                    draws=CHANCE_DRAWS)
    measures.update(probabilities)
    arrays["broken_permutations"] = perms
    print("metrics complete", time.monotonic() - start, flush=True)
    return measures, arrays, diagnostics


def record(name, result, metrics, small_arrays, bands, measures, arrays, diagnostics):
    measures[name] = metrics
    diagnostics[name] = dict(sites=result.sites, selected_sites=result.selected_sites,
                             t=result.t, tstar=result.tstar, joint=result.joint, band_K=bands)
    arrays.update({f"{name}/{key}": value for key, value in small_arrays.items()})
    arrays[f"{name}/frames"] = result.frames.astype("float32")
    arrays[f"{name}/eigenvalues"] = result.values
    arrays[f"{name}/residuals"] = result.residuals
    arrays[f"{name}/scales"] = result.scales
