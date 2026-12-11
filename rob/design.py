"""Enumerate independently retryable measurement units for each stage."""

import json
from pathlib import Path

NETS = ("c10-s0", "c10-s1", "r56s0", "v16s0", "init-s0", "rand-s0", "c100-s0", "svhn-s0")
AFF = ("knn10", "knn15", "knn30", "sne15", "sne50", "sne150", "ea100", "vmf5", "vmf20", "angular")


def units(stage, affinities, probe="dev"):
    nets = NETS if probe == "dev" else NETS[:2]
    if stage == "qdg":
        return [dict(kind="qdg", net=n, probe=probe, name=n) for n in nets]
    if stage in ("coupling-extra-input", "coupling-extra"):
        factors = (1 / 64, 1 / 16, 1 / 4, 1.0, 4.0, 16.0, 64.0, "separate", "average")
        return [
            dict(kind=stage, net=n, probe=probe, variant=f"t{factor}", factor=factor, name=f"{n}_{factor}")
            for n in (nets if stage == "coupling-extra-input" else nets[1:])
            for factor in factors
        ]
    if stage == "split-extra":
        return [dict(kind=stage, net=n, probe=probe, aff=a, name=f"{n}_{a}") for n in nets for a in affinities]
    if stage == "inputs":
        return [
            dict(kind="prepare", net=n, probe=probe, hardware="gpu", name=n)
            for n in nets
            if probe != "dev" or n not in NETS[:2]
        ]
    rows = []
    for n in nets:
        for a in affinities:
            for b in ("full", "half0", "half1"):
                if stage == "fits":
                    rows.append(
                        dict(
                            kind="fit",
                            net=n,
                            probe=probe,
                            aff=a,
                            bank=b,
                            heat=b == "full",
                            k=257 if a == "knn15" and probe == "dev" else 42,
                            hardware="a100" if a.startswith("sne") else "cpu",
                            name=f"{n}_{a}_{b}",
                        )
                    )
            if stage == "scores":
                rows.append(dict(kind="split", net=n, probe=probe, aff=a, name=f"{n}_{a}_split"))
                if n != nets[0]:
                    rows.append(dict(kind="pair", net=n, probe=probe, aff=a, name=f"{n}_{a}_pair"))
                if n == nets[1]:
                    rows.append(dict(kind="selection", net=n, probe=probe, aff=a, name=f"{n}_{a}_selection"))
        if stage == "controls" and probe == "dev":
            rows.append(dict(kind="coupling-prep", net=n, name=n + "_couplings"))
            for sh in ("sites", "links"):
                rows.append(
                    dict(kind="fit", aff="knn15", net=n, shuffle=sh, variant=sh, k=42, name=n + "_" + sh)
                )
            if n != nets[0]:
                rows.append(dict(kind="raw", net=n, name=n + "_raw"))
        if stage == "control-scores" and n != nets[0]:
            rows.append(dict(kind="coupling", net=n, name=n + "_couplings"))
            for sh in ("sites", "links"):
                rows.append(dict(kind="pair", aff="knn15", net=n, variant=sh, name=n + "_" + sh))
    return rows


if __name__ == "__main__":
    import sys

    stage, probe, arms, dst = sys.argv[1:]
    Path(dst).write_text(json.dumps(units(stage, arms.split(","), probe), indent=2) + "\n")
