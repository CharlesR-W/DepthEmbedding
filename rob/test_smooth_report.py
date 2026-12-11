import json
import math
from copy import deepcopy

import pytest

from rob import smooth_report as report
from rob.selection import Record


def mock_geometry(arm, site_names):
    stats = dict(
        overlap=1.0,
        chance=0.01,
        excess=1.0,
        nominal_k_share=1.0,
        a_in_b=1.0,
        b_in_a=1.0,
        rank_a=16,
        rank_b=16,
    )
    local = dict(**stats, activation_variance_captured=0.8)
    pc = dict(independent=local, joint=local, positive_rank=16, rank_retained=16, captured_variance=0.9)
    recall = {
        key: {"mean": 0.95 if arm == "knn15" else 0.61, "chance": 15 / 1999}
        for key in ("joint", "independent", "pca_unit", "pca_raw")
    }
    sites = [
        dict(site=s, index=i, site_cutoff_gap=0.01, knn15_joint=stats, pca_unit=pc, pca_raw=pc, recall=recall)
        for i, s in enumerate(site_names)
    ]
    return dict(
        images=2000,
        k=16,
        neighbors=15,
        stacked_knn15=stats,
        sites=sites,
        means=dict(pca_unit=pc, pca_raw=pc, recall=recall, knn15_joint=stats),
    )


def workers():
    records = {}
    arms = [*report.ORIGINAL, "linear"]
    bank = dict(
        fit_images=1000,
        centroid_fit_images=1000,
        evaluation_images=400,
        draws=39,
        size=[1000] * 12,
        retained=0.6,
        bound=0.8,
        frac_bound=0.75,
        depth_modes=3,
        size_calibration={},
    )
    names = [f"s{i}" for i in range(12)]
    for i, p in enumerate(report.PROBES):
        ids = list(range(i * 400, (i + 1) * 400))
        for n in report.SEEDS:

            def put(kind, arm, result, n=n, p=p):
                unit = dict(kind=kind, aff=arm, net=n, probe=p)
                rec = Record(f"{p}/{n}-{arm}-{kind}", "fixture", unit, result, None, 0.0)
                records[rec.key] = rec

            ref = dict(overlap=0.96, chance=0.04, excess=0.958)
            put(
                "smooth-reference",
                "knn15",
                dict(
                    sites=names,
                    pca_split=dict(
                        k=16,
                        fit_images=[1000, 1000],
                        evaluation_ids=ids,
                        sites=[dict(site=s, pca_raw=ref, pca_unit=ref) for s in names],
                        means={"pca_raw": ref, "pca_unit": ref},
                    ),
                ),
            )
            for a in arms:
                put("fit", a, {"diagnostics": [{"entropy_median": 2 + i / 10} for i in range(12)]})
                score = 0.91 if a == ("linear" if p == "dev" else "vmf5") else 0.85
                within = dict(calibrated=0.6, threshold95=0.3, p=0.025, null_mean=0.25)
                obs = dict(ari=0.9 if a == "knn10" else 0.75)
                cal = dict(observed=obs, within_class={"ari": within}, images=400, draws=39)
                split = dict(
                    evaluation_ids=ids, curve={"16": {"overlap": score}}, clusters=obs, retained=[bank, bank]
                )
                if n == report.SEEDS[1]:
                    split["seed_clusters_oos"] = cal
                    put(
                        "selection",
                        a,
                        dict(
                            draws=39,
                            within_class_draws=[0.3] * 39,
                            free_draws=[0.2] * 39,
                            observed=score,
                            free={**within, "calibrated": score},
                            within_class=within,
                        ),
                    )
                put("split", a, split)
                put(
                    "split-extra",
                    a,
                    dict(
                        clusters=cal,
                        evaluation_ids=ids,
                        images=400,
                        draws=39,
                        cluster_count=12,
                        cluster_spatial_modes=[24, 24],
                    ),
                )
                put("smooth-geometry", a, mock_geometry(a, names))
    return records, arms


def test_grading_keeps_probes_and_metrics_separate():
    records, arms = workers()
    doc = report.grade(records, arms)
    dev, fresh = (doc["probes"][p] for p in report.PROBES)
    assert dev["linear_wins_original"]
    assert not fresh["linear_wins_original"]
    assert dev["leaders"]["original_score"] == ["linear"]
    assert fresh["leaders"]["original_score"] == ["vmf5"]
    assert fresh["leaders"]["recall15"] == ["knn15"]
    assert fresh["leaders"]["seed_ari"] == ["knn10"]
    assert not fresh["vmf5_leads_fidelity"]["recall15"]
    assert len(doc["source_sha256"]) == len(records)
    assert report.facts(doc)["smooth.dev.linear.rank.original_score"]["value"] == 1
    assert report.facts(doc)["smooth.fresh.vmf5.chi2_frac"]["value"] == pytest.approx(0.75)
    assert report.facts(doc)["smooth.dev.literal.pca_raw_split_overlap"]["value"] == pytest.approx(0.96)


def test_missing_or_wrong_eval_rows_block_publication():
    records, arms = workers()
    key = ("fresh", "split-extra", "c10-s1", "vmf5", "default", "full")
    rec = records.pop(key)
    with pytest.raises(ValueError, match="Missing worker records"):
        report.grade(records, arms)
    records[key] = deepcopy(rec)
    records[key].result["evaluation_ids"] = rec.result["evaluation_ids"][::-1]
    with pytest.raises(ValueError, match="same ordered images"):
        report.grade(records, arms)


def test_site_solver_rows_cannot_shadow_measurements(tmp_path):
    stage = tmp_path / "smooth-results/smooth-validate"
    stage.mkdir(parents=True)
    for i in (1, 2):
        row = dict(
            ok=True,
            unit=dict(kind="sea-site", net="c10-s0", aff="sea15", site=i, bank="full"),
            seconds=1,
            result={"site": i, "valid": True},
        )
        (stage / f"site-{i}.json").write_text(json.dumps(row))
    records = report.collect(tmp_path / "results", stage.parent)
    assert len(records) == 2
    assert {(r.unit["site"], r.key[4]) for r in records.values()} == {(1, "site-1"), (2, "site-2")}


def test_measured_bandwidth_ties_and_nonmonotonicity():
    def columns(counts, scores):
        return {
            a: {"metrics": {"effective_neighbors": c, "original_score": s}}
            for a, c, s in zip("abcd", counts, scores, strict=True)
        }

    tied = report.bandwidth(columns([1, 1, 3, 8], [0.2, 0.2, 0.75, 0.9]))
    assert tied["score_nondecreasing"] and tied["score_monotone"]
    assert tied["spearman"] == pytest.approx(1.0)
    changed = report.bandwidth(columns([1, 3, 5, 8], [0.2, 0.75, 0.5, 0.9]))
    assert not changed["score_monotone"]
    assert changed["spearman"] == pytest.approx(0.8)


def test_sea_bandwidth_uses_post_entropy_and_one_success_per_site(tmp_path):
    stage = tmp_path / "smooth-results/smooth-dev-sea15-sites"
    retry = stage.with_name(stage.name + "-retry2")
    pilot = stage.with_name("smooth-sea-pilot")
    stage.mkdir(parents=True)
    retry.mkdir()
    pilot.mkdir()
    names = [f"s{i}" for i in range(12)]
    for i, name in enumerate(names):
        unit = dict(kind="sea-site", aff="sea15", probe="dev", net="c10-s1", bank="full", site=i)
        result = dict(
            site_name=name,
            valid=True,
            attempts=[
                dict(
                    passed=True,
                    checks=dict(entropy_target=math.log(15), post={"entropy_median": math.log(21 + i)}),
                )
            ],
        )
        (stage / f"{i}.json").write_text(json.dumps(dict(ok=True, unit=unit, seconds=1, result=result)))
        pilot_copy = deepcopy(result)
        pilot_copy["attempts"][0]["checks"]["post"]["entropy_median"] = math.log(55)
        (pilot / f"{i}.json").write_text(json.dumps(dict(ok=True, unit=unit, seconds=1, result=pilot_copy)))
        (retry / f"{i}.json").write_text(
            json.dumps(dict(ok=True, unit=unit, seconds=1, result={"valid": False}))
        )
    records = report.collect(tmp_path / "results", stage.parent)
    values, sources = report.effective_neighbors(records, "dev", "c10-s1", "sea15", names)
    assert list(values.values()) == pytest.approx(list(range(21, 33)))
    assert len(sources) == 12
    assert all("retry" not in source and "pilot" not in source for source in sources)
