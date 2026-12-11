"""Verify the packaged run and recompute its main scores from the stored frames."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from compute import BROKEN_DRAWS
from constants import KS, NETS, NEIGHBOURS, RESIDUAL_ATOL, STEP
from metrics import matches
from summarize import read_fit
from viewer import archive_code_errors, digest


def read_neighbours(frame):
    ds = cdist(frame, frame, metric="sqeuclidean")
    np.fill_diagonal(ds, np.inf)
    return np.argpartition(ds, NEIGHBOURS - 1, axis=1)[:, :NEIGHBOURS]


def independent_agreement(a, b):
    return matches(read_neighbours(a), read_neighbours(b)).mean() / NEIGHBOURS


def check_arrays(summary, short, z):
    measures = summary["networks"][short]
    chains = summary["chain_metadata"][short]
    n, labels = summary["n_probe"], z["labels"]
    for name, meta in chains.items():
        if "sites" not in meta:
            continue
        fit = read_fit(z, name, meta)
        assert fit.frames.shape[:2] == (2, n) and fit.frames.shape[2] >= max(KS) + 1
        assert fit.frames.dtype == np.float32 and np.isfinite(fit.frames).all()
        assert (np.diff(fit.values, axis=1) >= 0).all()
        assert np.max(fit.residuals) < RESIDUAL_ATOL
        for i, site in enumerate(fit.sites):
            for dim, row in measures[name][site].items():
                k = int(dim)
                counts = z[f"{name}/agreement.{site}.{k}"]
                assert counts.dtype == np.uint8 and counts.shape == (n,) and counts.max() <= NEIGHBOURS
                np.testing.assert_allclose(row["neighbour_agreement"], counts.mean() / NEIGHBOURS, atol=1e-15)
                np.testing.assert_allclose(row["cutoff_gap"], np.diff(fit.values[i, k-1:k+1])[0], atol=1e-15)
                np.testing.assert_allclose(row["singular_values"],
                                           np.linalg.svd(fit.frames[i, :, :k].astype(float), compute_uv=False),
                                           atol=2e-8, rtol=1e-6)
                if not fit.joint:
                    assert "rotation_residual" not in row
    for name, ref in (("ends", "full"), ("interior-replaced", "full"), ("own", "full"),
                      ("pix-ends", "full+pix"), ("pix-interior-replaced", "full+pix"),
                      ("pix-own", "full+pix"), ("broken-1", "full"), ("pix-broken-1", "full+pix")):
        a = z[f"{name}/frames"].astype(float)
        b = z[f"{ref}/frames"].astype(float)
        for i, site in enumerate(chains[name]["sites"]):
            for k in KS:
                row = measures[name][site][str(k)]
                frame = a[i, :, :k]
                nn = read_neighbours(frame)
                np.testing.assert_allclose(row["neighbour_agreement"],
                                           independent_agreement(frame, b[i, :, :k]), atol=2e-4, rtol=0)
                np.testing.assert_allclose(row["class_purity"],
                                           np.mean(labels[nn] == labels[:, None]), atol=2e-4, rtol=0)
                if "rotation_residual" in row:
                    rot = z[f"{name}/rotation.{k}"]
                    other = b[i, :, :k]
                    x, y = frame / np.linalg.norm(frame), other / np.linalg.norm(other)
                    np.testing.assert_allclose(row["rotation_residual"], np.sum((x @ rot - y)**2), atol=1e-7)
    assert np.array_equal(np.sort(z["broken_permutations"], axis=1),
                          np.broadcast_to(np.arange(n), (BROKEN_DRAWS, n)))
    for control in ("chance", "pix-chance"):
        for site, rows in measures[control].items():
            for k, row in rows.items():
                counts = z[f"{control}/{site}.{k}"]
                np.testing.assert_allclose(counts.mean() / NEIGHBOURS, row["neighbour_agreement"], atol=1e-15)
                assert abs(row["expected"] - row["neighbour_agreement"]) < .001


def verify(output, viewer):
    summary = json.loads((output / "summary.json").read_text())
    assert summary["step"] == STEP and set(summary["networks"]) == set(NETS)
    assert sum(f.stat().st_size for f in output.iterdir() if f.is_file()) < 200_000_000
    for filename, sha256 in summary["sha256"].items():
        assert digest(output / filename) == sha256, filename
    common_ids, pixel = None, None
    for short in NETS:
        with np.load(output / f"{short}.npz") as z:
            common_ids = z["probe_idx"] if common_ids is None else common_ids
            np.testing.assert_array_equal(z["probe_idx"], common_ids)
            check_arrays(summary, short, z)
            current = z["pix-own/frames"][0]
            pixel = current if pixel is None else pixel
            np.testing.assert_allclose(current, pixel, atol=5e-8, rtol=0)
            with np.load(viewer / f"{short}.npz") as pinned:
                codes = archive_code_errors(z["full/frames"], pinned["archive"])
                assert np.max(codes) <= 1, (short, codes)
        print(short, "verified")
    with np.load(output / "comparisons.npz") as z:
        for short, chains in summary["networks"].items():
            for name in ("broken", "pix-broken", "another-seed", "pix-another-seed"):
                if name not in chains:
                    continue
                for site, rows in chains[name].items():
                    if site == "joint":
                        continue
                    for k, row in rows.items():
                        n = z[f"{short}/{name}/agreement.{site}.{k}"]
                        np.testing.assert_allclose(row["neighbour_agreement"], n.mean() / NEIGHBOURS, atol=1e-15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--viewer", type=Path, required=True)
    args = parser.parse_args()
    verify(args.output, args.viewer)
