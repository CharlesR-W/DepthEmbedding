"""Shared experiment inputs and artifact names."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VOLUME = "cm-cifar-coherent"
MOUNT = Path("/out")
REMOTE = MOUNT / "analysis/ends"
STEP = 64000
NETS = {f"r{d}s{s}": f"resnet{d}-relu-seed{s}" for d in (20, 32, 56) for s in (0, 1)}
REFERENCE = "r20s0"
PIXEL_SOURCE = "r56s0"
KS = (3, 8, 16)
NEIGHBOURS = 15
RANK_RTOL = 1e-7
BAND_RTOL = .005
RESIDUAL_ATOL = 1e-8
