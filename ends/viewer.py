"""Pin the 16-bit archive and decode the corresponding built-viewer frames."""
import argparse
import gzip
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from constants import KS, NETS, NEIGHBOURS, REFERENCE, REPO, STEP
from metrics import alignment, matches, neighbours

SOURCE = REPO / "data"
BUILT = SOURCE / "build_viewer/d"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def frames(q, weights):
    """JS buildG convention, before optional whole-site normalisation."""
    q = q.astype(np.float64)
    x = q / np.linalg.norm(q, axis=2, keepdims=True) * np.sqrt(weights[..., None])
    return x.transpose(1, 2, 0)


def prepare(dest):
    sys.path.insert(0, str(REPO / "site"))
    build_spec = importlib.util.spec_from_file_location("build_site", REPO / "site/build_site.py")
    build = importlib.util.module_from_spec(build_spec)
    build_spec.loader.exec_module(build)
    assert build.ST_RULE == 0
    viewer_meta = json.loads((BUILT / "meta.json").read_text())
    with np.load(SOURCE / "r20s0b/probe.npz") as data:
        idx, labels = data["idx"], data["labels"]
    assert len(idx) == 2000
    np.testing.assert_array_equal(np.fromfile(BUILT / "labels.bin", dtype="uint8"), labels)
    dest.mkdir(parents=True, exist_ok=True)
    provenance = {}
    for short in NETS:
        if short == REFERENCE:
            archive = SOURCE / f"r20s0b/spacetime/st_{STEP}_0.npz"
            built = BUILT / "st"
            sites = viewer_meta["sites"]
            fidx = range(len(viewer_meta["spacetime"]["factors"]))
        else:
            archive = SOURCE / "stnets" / short / f"st_{STEP}_0.npz"
            built = BUILT / "stn" / short
            entry = next(n for n in viewer_meta["stnets"]["nets"] if n["id"] == short)
            sites, fidx = entry["sites"], entry["fidx"]
        binary = built / f"{STEP}_own.bin.gz"
        metadata = built / f"{STEP}.json.gz"
        with np.load(archive) as z:
            np.testing.assert_array_equal(z["probe_idx"], idx)
            if "sites" in z:
                np.testing.assert_array_equal(z["sites"], sites)
            fi, = np.flatnonzero(z["factors"] == 1)
            q16 = z["vecs"][0, fi]
            weights16 = z["weight"][0, fi]
            vals = z["vals"][0, fi]
            t = float(z["t"][0, fi])
        blob = gzip.decompress(binary.read_bytes())
        q8 = np.frombuffer(blob, dtype="int8", count=len(fidx) * q16.size)
        q8 = q8.reshape(len(fidx), *q16.shape)[list(fidx).index(fi)]
        np.testing.assert_array_equal(q8, build.st_q8(q16))
        with gzip.open(metadata, "rt") as file:
            variant = json.load(file)["variants"]["own"]
        weights8 = np.asarray(variant["weight"][list(fidx).index(fi)])
        assert np.allclose(weights16, weights8, rtol=5e-4, atol=0)
        take = [0, len(sites)-1]
        np.savez_compressed(dest / f"{short}.npz", archive=frames(q16, weights16)[take],
                            viewer=frames(q8, weights8)[take], vals=vals, t=t,
                            probe_idx=idx, labels=labels, sites=sites)
        provenance[short] = {str(p.relative_to(REPO)): digest(p) for p in (archive, binary, metadata)}
    (dest / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def archive_code_errors(a, b):
    """Compare end-frame 16-bit codes after choosing a sign per shared mode."""
    a = np.asarray(a[:, :, :b.shape[-1]], dtype=np.float64)
    signs = np.where(np.sum(a * b, axis=(0, 1)) < 0, -1, 1)
    qa = np.rint((a * signs) / np.abs(a).max(axis=1, keepdims=True) * 32767)
    qb = np.rint(b / np.abs(b).max(axis=1, keepdims=True) * 32767)
    return np.max(np.abs(qa - qb), axis=(1, 2)).astype(int)


def reproduce(fit, pinned):
    """Check raw end geometry against both quantizations, using the viewer residual."""
    candidate = fit.frames
    reference = pinned["archive"]
    viewer = pinned["viewer"]
    abs_t_error = abs(fit.t - float(pinned["t"]))
    max_eval_error = float(np.max(np.abs(fit.values[0, :16] - pinned["vals"][:16])))
    checks, agreement = {}, {}
    for key, a, b in (("archive16", candidate, reference), ("viewer8", candidate, viewer),
                      ("quantization8_vs_16", viewer, reference)):
        site_rows = {site: {} for site in fit.sites}
        checks[key] = site_rows
        site_rows["joint"] = {}
        for k in KS:
            _, residuals = alignment(a[:, :, :k], b[:, :, :k])
            for i, (site, residual) in enumerate(zip(fit.sites, residuals, strict=True)):
                both = matches(neighbours(a[i, :, :k]), neighbours(b[i, :, :k]))
                agreement[f"{key}.agreement.{site}.{k}"] = both
                site_rows[site][str(k)] = dict(neighbour_agreement=float(both.mean() / NEIGHBOURS),
                                               rotation_residual=residual)
            site_rows["joint"][str(k)] = dict(rotation_residual=float(np.mean(residuals)))
    for site in fit.sites:
        for k, raw in checks["archive16"][site].items():
            shipped = checks["viewer8"][site][k]
            rounding = checks["quantization8_vs_16"][site][k]
            assert (raw["rotation_residual"] <= 1e-6
                    and abs(shipped["neighbour_agreement"] - rounding["neighbour_agreement"]) <= .002
                    and shipped["rotation_residual"] <= rounding["rotation_residual"] + 1e-5), (
                        site, k, raw, shipped, rounding, abs_t_error, max_eval_error)
    code_errors = archive_code_errors(candidate, reference)
    assert np.max(code_errors) <= 1, code_errors
    assert abs_t_error <= 1e-6 and max_eval_error <= 1e-6, (abs_t_error, max_eval_error)
    return checks, agreement, dict(abs_t_error=abs_t_error, max_eval_error=max_eval_error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    prepare(parser.parse_args().dest)
