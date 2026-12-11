"""Enumerate follow-up jobs. Each task has one output and can be retried independently."""

import itertools
import json
import sys
from pathlib import Path

from rob.smooth_jobs import BANKS, ORIGINAL, PROBES, SEA, SEEDS


def task(kind, net, probe, aff=None, bank=None, **extra):
    u = dict(kind=kind, net=net, probe=probe, **extra)
    if aff is not None:
        u["aff"] = aff
    if bank is not None:
        u["bank"] = bank
    u["name"] = "_".join(str(x) for x in (net, probe, aff, bank, kind, u.get("site")) if x is not None)
    return u


def archived(probe, aff):
    return aff in ORIGINAL if probe == "dev" else aff in ("knn15", "vmf5")


def units(stage, arms):
    if stage == "image-recall":
        return [
            dict(kind="smooth-image-recall", net=n, probe=p, arms=list(arms), name=f"{p}_{n}")
            for n, p in itertools.product(SEEDS, PROBES)
        ]
    if stage == "reference":
        return [task("smooth-reference", n, p) for n, p in itertools.product(SEEDS, PROBES)]
    out = []
    for a, p in itertools.product(arms, PROBES):
        for n in SEEDS:
            if stage == "geometry":
                out.append(task("smooth-geometry", n, p, a))
            if stage == "fits" and not archived(p, a):
                for bank in BANKS:
                    out.append(task("sea-fit" if a in SEA else "fit", n, p, a, bank, k=42))
            if stage == "scores" and not archived(p, a):
                for kind in ("split", "split-extra"):
                    out.append(task(kind, n, p, a))
                if n == SEEDS[1]:
                    out.append(task("selection", n, p, a))
            if stage == "sea-sites" and a in SEA:
                for bank, site in itertools.product(BANKS, range(12)):
                    out.append(task("sea-site", n, p, a, bank, site=site, hardware="a100"))
    return out


if __name__ == "__main__":
    stage, arms, dst = sys.argv[1:]
    Path(dst).write_text(json.dumps(units(stage, arms.split(",")), indent=2) + "\n")
