"""Replay the four two-site chains and export their first 32 joint modes."""
from pathlib import Path
import time

import numpy as np


CHAINS = ("stem-logits", "pix-logits", "stem-labels", "pix-labels")


def fit_case(case, references, dest, full_reference=None):
    """Refit recorded chains without changing their sites, units, or coupling."""
    from mono.compute import chain_selection
    from mono.geometry import build_sites, joint
    from mono.inputs import load, sha256

    started = time.monotonic()
    inputs = load(case, False, None)
    expected_hash = references[CHAINS[0]]["probe_ids_sha256"]
    assert sha256(inputs.ids) == expected_hash
    built_sites = build_sites(inputs)
    available = chain_selection(built_sites)
    by_name = {site.name: site for site in built_sites}

    arrays = {"probe_ids": np.asarray(inputs.ids, dtype=np.int64)}
    checks = {}
    for name in CHAINS:
        reference = references[name]
        selected = [by_name[site] for site in reference["sites"]]
        assert [site.name for site in available[name]] == reference["sites"]
        np.testing.assert_allclose([site.unit for site in selected], reference["c"], rtol=1e-9, atol=1e-12)
        chain = joint(selected, dims=(32,), units=reference["c"], coupling=reference["t"])
        np.testing.assert_allclose(chain.tstar, reference["tstar"], rtol=1e-8, atol=0)
        t_error = float(abs(chain.t - reference["t"]))
        np.testing.assert_allclose(chain.t, reference["t"], rtol=1e-12, atol=1e-14)
        error = float(np.max(np.abs(chain.values[:32] - np.asarray(reference["eigenvalues"][:32]))))
        np.testing.assert_allclose(chain.values[:32], reference["eigenvalues"][:32], rtol=0, atol=1e-8)
        arrays[f"frames/{name}"] = chain.frames[:, :, :32].astype(np.float32)
        arrays[f"eigenvalues/{name}"] = chain.values[:32].astype(np.float64)
        arrays[f"sites/{name}"] = np.asarray(reference["sites"])
        checks[name] = dict(t=float(chain.t), t_abs_error=t_error, tstar=float(chain.tstar),
                            eigenvalue_max_abs_error=error,
                            residual_max=float(chain.residual.max()))

    if full_reference is not None:
        reference = references["full"]
        full = joint([by_name[site] for site in reference["sites"]], dims=(32,), units=reference["c"],
                     coupling=reference["t"])
        np.testing.assert_allclose(full.t, reference["t"], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(full.values[:32], reference["eigenvalues"][:32], rtol=0, atol=1e-8)
        ref = np.asarray(full_reference, dtype=np.float64).reshape(-1, 32)
        fit = np.asarray(full.frames[:, :, :32], dtype=np.float64).reshape(-1, 32)
        correlations = np.sum(ref * fit, axis=0) / (
            np.linalg.norm(ref, axis=0) * np.linalg.norm(fit, axis=0))
        overlap = float(np.linalg.norm(ref.T @ fit, ord="fro") ** 2 / 32)
        checks["full_reproduction"] = dict(
            eigenvalue_max_abs_error=float(np.max(np.abs(full.values[:32] - reference["eigenvalues"][:32]))),
            abs_per_mode_correlation_min=float(np.min(np.abs(correlations))),
            abs_per_mode_correlation_mean=float(np.mean(np.abs(correlations))),
            subspace_overlap=overlap,
        )

    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **arrays)
    return dict(case=case, checks=checks, seconds=time.monotonic() - started,
                shapes={key: list(value.shape) for key, value in arrays.items()})
