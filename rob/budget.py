"""Price the actual design from pilot worker durations. Rates are USD per second on 2026-12-10."""

import json
from pathlib import Path
import sys
from rob.design import NETS, units
import numpy as np

CPU = 4 * 0.0000131 + 12 * 0.00000222
GPU = 0.000206
A100 = 0.000608
ROOT = Path(__file__).parent / "results"


def read(stage, name):
    return json.loads((ROOT / stage / (name + ".json")).read_text())


def estimate(affinities):
    low = read("pilot-solve", "sparse-low")["seconds"]
    high = read("pilot-heat", "sparse-heat")["seconds"]
    dense = read("pilot-heat", "dense-heat")["seconds"]
    lowhalf = read("pilot-measures", "dense-half-low")["seconds"]
    highhalf = read("pilot-measures", "sparse-half-high")["seconds"]
    score = read("pilot-measures", "seed-pair")["seconds"]
    raw = read("pilot-measures", "raw-pair")["seconds"]
    prep = np.mean([read("pilot-inputs", k)["seconds"] for k in ("inputs-seed0", "inputs-seed1")])
    # Ratio of native sites to the 12-site pilot network; reference has 30 sites in R56 and 11 in VGG.
    l = {"r56s0": 30, "v16s0": 11}
    stages = {}

    def cost(stage, u):
        ratio = l.get(u.get("net"), 12) / 12
        kind = u["kind"]
        if kind == "prepare":
            return ratio * prep * (GPU + CPU)
        if kind == "fit":
            aff = u.get("aff", "knn15")
            half = u.get("bank", "full") != "full"
            if u.get("k", 42) > 42:
                sec = highhalf if half else high
            elif aff.startswith("knn"):
                sec = low * (0.5 if half else 1)
            else:
                sec = lowhalf if half else dense
            rate = CPU
            if aff.startswith("sne"):
                stage = "pilot-entropy"
                half_t = read(stage, aff + "-n1000")["result"]["seconds_kernel"]
                ref_small = read(stage, "sne50-n1000")["result"]["seconds_kernel"]
                ref_large = read(stage, "sne50-n2000")["result"]["seconds_kernel"]
                sec += 12 * half_t * (1 if half else ref_large / ref_small)
                rate += A100
            elif aff == "ea100":
                sec += 12 * read("pilot-kernel-r3", "ea100")["result"]["seconds_kernel"] * (1 if half else 4)
            return sec * ratio * rate
        if kind == "raw":
            return raw * ratio * CPU
        if kind == "coupling-prep":
            return (2 if u["net"] in NETS[:4] else 8) * low * ratio * CPU
        if kind == "coupling":
            return 9 * score * ratio * CPU
        return score * ratio * CPU

    for stage in ["inputs", "fits", "scores", "controls", "control-scores"]:
        stages["dev-" + stage] = sum(cost(stage, u) for u in units(stage, affinities, "dev"))
    # Confirmation compares the selected candidate and baseline. Before selection
    # use the most expensive eligible candidate to show a conditional upper scenario.
    fresh = {
        a: sum(
            cost(stage, u)
            for stage in ("inputs", "fits", "scores")
            for u in units(stage, sorted(set([a, "knn15"])), "fresh")
        )
        for a in affinities
    }
    return dict(
        development=stages,
        development_total=sum(stages.values()),
        fresh_by_winner=fresh,
        with_fresh_range=[sum(stages.values()) + v for v in [min(fresh.values()), max(fresh.values())]],
    )


if __name__ == "__main__":
    print(json.dumps(estimate(sys.argv[1].split(",")), indent=2))
