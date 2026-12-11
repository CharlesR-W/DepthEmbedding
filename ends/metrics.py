"""Measure end frames in their common image order."""
from dataclasses import dataclass, field
import sys

import numpy as np

from constants import BAND_RTOL, KS, NEIGHBOURS, RANK_RTOL, REPO

sys.path.insert(0, str(REPO / "xp"))
from dm import sqdist


def neighbours(frame):
    distance = sqdist(frame, frame)
    np.fill_diagonal(distance, np.inf)
    return np.argpartition(distance, NEIGHBOURS - 1, axis=1)[:, :NEIGHBOURS]


def matches(a, b):
    """Number of common neighbours per image (maximum 15)."""
    return (a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1).astype(np.uint8)


def geometry(y, k):
    frame = np.asarray(y[:, :k], dtype=np.float64)
    u, singular, _ = np.linalg.svd(frame, full_matrices=False)
    basis = u[:, singular > RANK_RTOL * singular[0]]
    return frame, singular, basis, neighbours(frame)


def alignment(a, b):
    """Orthogonal Procrustes after frame-wise Frobenius normalisation."""
    a = [x / np.linalg.norm(x) for x in a]
    b = [x / np.linalg.norm(x) for x in b]
    u, _, vt = np.linalg.svd(sum(x.T @ y for x, y in zip(a, b, strict=True)))
    rotation = u @ vt
    residual = [float(np.sum((x @ rotation - y) ** 2)) for x, y in zip(a, b, strict=True)]
    return rotation, residual


@dataclass
class Fit:
    sites: tuple[str, ...]
    values: np.ndarray      # (2, modes), repeated for both ends of a joint fit
    frames: np.ndarray      # (2, images, modes)
    residuals: np.ndarray   # (2, modes), repeated for a joint fit
    scales: np.ndarray
    tstar: float | None
    t: float | None
    selected_sites: tuple[str, ...]
    joint: bool = True
    cached: dict = field(default_factory=dict, init=False, repr=False)

    def geometry(self, site, k):
        key = (site, k)
        if key not in self.cached:
            self.cached[key] = geometry(self.frames[site], k)
        return self.cached[key]


def _complete(a, b, k):
    """Advance while either spectrum has a boundary inside a near tie."""
    while True:
        close = False
        for fit in (a, b):
            lo, hi = fit.values[:, k-1:k+1].T
            threshold = np.maximum(BAND_RTOL * np.abs(lo), 100 * fit.residuals.max())
            close |= bool(np.any(hi - lo <= threshold))
        if not close:
            return k
        k += 1
        if k >= min(a.values.shape[1], b.values.shape[1]):
            raise ValueError(f"full band requires more than {k} computed modes")


def compare(a, b, labels):
    """Candidate a vs reference b. Return scalars and labelled small arrays."""
    metrics, arrays = {site: {} for site in (*a.sites, "joint")}, {}
    bands = {str(k): _complete(a, b, k) for k in KS}
    for k in sorted(set(KS) | set(bands.values())):
        af, bf = [], []
        for i, site in enumerate(a.sites):
            x, singular, qa, nn = a.geometry(i, k)
            y, _, qb, ref_nn = b.geometry(i, k)
            af.append(x)
            bf.append(y)
            shared = matches(nn, ref_nn)
            rank, ref_rank = qa.shape[1], qb.shape[1]
            arrays[f"agreement.{site}.{k}"] = shared
            row = dict(neighbour_agreement=float(shared.mean() / NEIGHBOURS),
                       class_purity=float(np.mean(labels[nn] == labels[:, None])),
                       subspace_overlap=float(np.sum((qa.T @ qb) ** 2) / max(rank, ref_rank)),
                       rank=rank, reference_rank=ref_rank, t=a.t, tstar=a.tstar,
                       cutoff_gap=float(a.values[i, k] - a.values[i, k-1]),
                       max_residual=float(a.residuals[i, :k+1].max()),
                       singular_values=singular.tolist(), eigenvalues=a.values[i, :k+1].tolist())
            metrics[site][str(k)] = row
        if a.joint and b.joint:
            rotation, residual = alignment(af, bf)
            arrays[f"rotation.{k}"] = rotation.astype("float32")
            metrics["joint"][str(k)] = dict(rotation_residual=float(np.mean(residual)))
            for site, r in zip(a.sites, residual, strict=True):
                metrics[site][str(k)]["rotation_residual"] = r
        if not a.joint:
            for site, x, y in zip(a.sites, af, bf, strict=True):
                rotation, _ = alignment([x], [y])
                arrays[f"site_display_rotation.{site}.{k}"] = rotation.astype("float32")
    return metrics, arrays, bands
