"""Follow-up worker bookkeeping and numerically checkable control cases."""

import numpy as np

from rob.recall_rows import hit_counts
from rob.smooth_jobs import save_arrays, sea_site_path
from rob.sne_summary import summarize


def test_hits_save_identity_specific_counts(tmp_path):
    ids = np.arange(19)[::-1]
    x = np.arange(19, dtype=float)[:, None]
    idx = []
    for i in range(len(x)):
        candidates = [j for j in range(len(x)) if j != i]
        idx.append(sorted(candidates, key=lambda j: (abs(i - j), ids[j]))[:15])
    target = np.asarray(idx)
    np.testing.assert_array_equal(hit_counts(target, x, ids), np.full(len(x), 15))
    target[0, -1] = 18
    assert hit_counts(target, x, ids)[0] == 14
    path = sea_site_path(tmp_path, "c10-s0", "fresh", "sea50", "half0", 8)
    save_arrays(path, {"ids": ids})
    with np.load(path) as z:
        np.testing.assert_array_equal(z["ids"], ids)


def test_sne_pilot_dependency_is_distinguished_from_numeric_failure():
    unit = dict(kind="sea-site", site=1, net="c10-s0", aff="sea15", bank="half0", probe="dev")
    rows = [
        dict(method="authors64", passed=False, seconds=0.1, checks={"error": "No module named 'tqdm'"}),
        dict(
            method="torchdr64",
            passed=False,
            seconds=1.0,
            checks={"error": "mass", "worst_rows": [{"index": 0, "row_mass": 1.02, "entropy": 2.5}]},
        ),
    ]
    record = dict(ok=True, unit=unit, result={"attempts": rows, "train_ids": [214], "valid": False})
    doc, facts = summarize({("smooth-sea-pilot", "fixture"): record})
    assert doc["pilot_by_method"]["authors64"]["tried"] == 0 and len(doc["setup_errors"]) == 1
    assert facts["sne.pilot.worst.cifar_id"]["value"] == 214
    assert not doc["sites"] and doc["pilot_case_count"] == 1
