"""Audit a packaged Mono experiment using the actual array and figure assets."""
import argparse
from itertools import combinations
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score

from ends.viewer import archive_code_errors, frames
from mono.cka import (MEASURES, bootstrap_rsa, comparison_summary, known_answers,
                      neighbour_comparison, rank_matrix, spectral_distances)
from mono.geometry import bootstrap_counts, fixed_pairs
from mono.inputs import select_subset
from mono.partitions import FULL_CHAINS, KS
from mono.summarize import PRIMARY, REQUIRED, ROOT, check_cifar_sprite, digest

ATOL = 1e-12


def read(path):
    return json.loads(path.read_text())


def close(measured, recorded, atol=ATOL):
    np.testing.assert_allclose(measured, recorded, atol=atol, rtol=0)


def check_pair(a, b, row):
    close(adjusted_rand_score(a, b), row["ari"])
    close(adjusted_mutual_info_score(a, b), row["ami"])


def check_partitions(path, d, z, truth):
    n = len(truth)
    for dim, ks in d["partitions"].items():
        for k, block in ks.items():
            names = block["against_true_classes"]
            saved = {name: z[f"partition/{dim}/{k}/{name}"] for name in names}
            for name, row in names.items():
                y = saved[name]
                assert y.shape == (10, n)
                if name == "classes":
                    np.testing.assert_array_equal(y, np.broadcast_to(truth, y.shape))
                else:
                    assert y.dtype == np.uint8
                for batch in y:
                    np.testing.assert_array_equal(np.unique(batch), np.arange(int(k)))
                check_pair(y[0], truth, row)
                scores = [adjusted_rand_score(i, j) for i, j in combinations(y, 2)]
                close(np.mean(scores), row["restart"]["mean"])
                close(np.percentile(scores, [5, 95]), row["restart"]["interval_90"])
            for name, group in block["comparisons"].items():
                for ref, row in group.items():
                    check_pair(saved[name][0], saved[ref][0], row)
                    close(names[name]["restart"]["mean"], row["restart_candidate"]["mean"])
                    close(names[ref]["restart"]["mean"], row["restart_reference"]["mean"])
                    if "shuffled" in row:
                        rng = np.random.default_rng(1705)
                        draws = [rng.permutation(saved[name][0]) for _ in range(20)]
                        close(np.mean([adjusted_rand_score(y, saved[ref][0]) for y in draws]),
                              row["shuffled"]["ari"]["mean"])
                        assert abs(row["shuffled"]["ari"]["mean"]) < .02
                        assert abs(row["shuffled"]["ami"]["mean"]) < .02
    if not (path / "partitions.json").exists():
        return
    display = read(path / "partitions.json")
    np.testing.assert_array_equal(display["labels"], truth)
    for k, names in display["by_k"].items():
        for name, row in names.items():
            raw = z[f"partition/32/{k}/{name}"][0]
            for ref, sub in row["matched_to"].items():
                assigned = z[f"matched/{k}/{name}/against/{ref}"]
                np.testing.assert_array_equal(assigned, sub["labels"])
                target = z[f"partition/32/{k}/{ref}"][0]
                table = np.zeros((int(k), int(k)), dtype=int)
                np.add.at(table, (raw, target), 1)
                ii, jj = linear_sum_assignment(-table)
                assert table[ii, jj].sum() == (assigned == target).sum()
                close(np.mean(assigned == target), sub["matched_share"])
                for i, counts in enumerate(sub["class_counts"]):
                    np.testing.assert_array_equal(
                        np.bincount(truth[assigned == i], minlength=len(d["classes"])), counts)
                for i, examples in sub.get("typical_images", {}).items():
                    assert np.all(assigned[examples] == int(i))
                cell = sub["largest_unmatched_cell"]
                if cell:
                    where = np.flatnonzero((assigned == cell["candidate"]) & (target == cell["reference"]))
                    assert cell["count"] == len(where)
                    np.testing.assert_array_equal(where, cell["images"])


def check_progress(d, z, truth):
    curves = d["progress"]
    sites = curves["sites"]
    dist = z["progress/dissimilarities"]
    pairs = z["progress/pairs"]
    nn = z["progress/neighbours"]
    assert dist.shape == (len(sites), curves["sampled_pairs"])
    assert pairs.shape == (2, dist.shape[1]) and pairs.max() < len(truth)
    assert (pairs[0] < pairs[1]).all() and np.unique(pairs, axis=1).shape[1] == dist.shape[1]
    assert hashlib.sha256(pairs.astype(np.int64).tobytes()).hexdigest() == curves["pair_indices_sha256"]
    assert nn.shape == (len(sites), len(truth), 15) and nn.max() < len(truth)
    assert not np.any(nn == np.arange(len(truth))[None, :, None])
    targets = {site: dist[sites.index(site)] for site in ("logits", "stem", "pixels")}
    targets["labels"] = truth[pairs[0]] != truth[pairs[1]]
    for target, statistic in curves["targets"].items():
        corr = spearmanr(np.vstack([dist, targets[target]]), axis=1).statistic[:-1, -1]
        close(1 - corr, statistic["distance"])
        if target == "labels":
            counts = np.bincount(truth)[truth]
            expected = np.mean(np.sum(truth[nn] == truth[None, :, None], axis=-1) / (counts - 1), axis=1)
        else:
            nd = nn[sites.index(target)]
            expected = [np.mean([len(np.intersect1d(a, b)) for a, b in zip(row, nd, strict=True)]) / 15
                        for row in nn]
        close(expected, statistic["kernel_nn_overlap"])
        for first, field in ((0, "with_pixels_rise"), (1, "native_rise")):
            selected = statistic[field]
            steps = np.diff(np.asarray(statistic["distance"])[first:])
            close(steps, selected["all_steps"])
            close(steps.max(), selected["maximum_signed_step"])
            close(max(0., steps.max()), selected["largest_rise"])
            i = first + int(np.argmax(steps))
            assert selected["edge"] == sites[i:i + 2]
            for lo, hi in [selected["largest_rise_bootstrap_95"], selected["selected_step_bootstrap_95"],
                           *selected["all_step_bootstrap_95"]]:
                assert -2 <= lo <= hi <= 2


def check_layers(path, d, z):
    for name in FULL_CHAINS:
        phi = energy = None
        if f"frames/{name}" in z:
            frame = z[f"frames/{name}"].astype(float)
            layers, n, K = frame.shape
            chain = d["chains"][name]
            spatial = np.asarray(chain["eigenvalues"][:K])
            j = np.arange(1, layers)
            temporal = 4 * chain["t"] * np.sin(np.pi * j / (2 * layers)) ** 2
            keep = temporal <= spatial[-1]
            depth_modes = np.cos(np.pi * (np.arange(layers)[:, None] + .5) * j[keep] / layers)
            depth_modes = np.repeat(depth_modes, n, axis=0) * np.sqrt(2 / (layers * n))
            energy = np.r_[spatial, temporal[keep]]
            phi = np.column_stack([frame.reshape(layers * n, K), depth_modes]) * np.exp(-energy)
        for k in KS:
            info = d["layer_partitions"][name][str(k)]
            labels = z[f"layer/{k}/{name}"]
            assert list(labels.shape) == [len(info["sites"]), d["n"]]
            close([adjusted_rand_score(y, labels[0]) for y in labels], info["ari_to_first"])
            close([adjusted_rand_score(y, labels[-1]) for y in labels], info["ari_to_last"])
            switch = z[f"switch/{k}/{name}"]
            info = d["switching"][name][str(k)]
            close(np.mean(switch[1:] != switch[:-1], axis=1), info["share_switching"])
            if "talk_file" not in info:
                continue
            talk = read(path / info["talk_file"])
            w, c = (talk[key] for key in ("weights", "coordinates"))
            weights = np.frombuffer(gzip.decompress((path / w["file"]).read_bytes()), np.uint8).reshape(w["shape"])
            np.testing.assert_array_equal(weights.sum(0), 255)
            np.testing.assert_array_equal(weights.argmax(0), switch)
            np.testing.assert_array_equal((weights == 255).sum(2), [s["size_by_slice"] for s in talk["sets"]])
            counts = np.bincount(switch.ravel(), minlength=k)
            centers = np.zeros((k, phi.shape[1]))
            np.add.at(centers, switch.ravel(), phi)
            retained = np.sum(np.sum(centers ** 2, axis=1) / counts)
            close(retained, info["retained"], atol=1e-7)
            close(retained / np.sum(np.exp(-2 * np.sort(energy)[:k - 1])), info["frac_bound"], atol=1e-7)
            classes = z["true_labels"]
            table = np.zeros((k, len(d["classes"])), dtype=int)
            np.add.at(table, (switch.ravel(), np.tile(classes, len(switch))), 1)
            chi2 = np.sum(table ** 2 / np.outer(table.sum(1), table.sum(0))) - 1
            close(chi2, info["class_chi2"])
            coded = np.frombuffer(gzip.decompress((path / c["file"]).read_bytes()), np.uint8).reshape(c["shape"])
            f = z[f"frames/{name}"][:, :, :3] * np.sqrt(switch.size)
            wanted = np.round((np.clip(f, -4, 4) / 4 + 1) * 127.5)
            assert np.max(np.abs(coded - wanted)) <= 1


def check_controls(d, z):
    controls = d["controls"]
    if not controls:
        assert d["n"] == 500
        return
    assert set(controls) == {"reproduction", "exact_reversal", "exact_identical_walk"}
    assert all(row["passed"] for row in controls.values())
    replay = controls["reproduction"]
    if "stem_and_logits_16bit_code_max_error" in replay:
        seed1 = d["case"] == "cifar-seed1"
        path = (ROOT / "data/stnets/r20s1/st_64000_0.npz" if seed1 else
                ROOT / "data/r20s0b/spacetime/st_64000_0.npz")
        assert max(replay["stem_and_logits_16bit_code_max_error"]) <= 1
        assert replay["abs_t_error"] < 1e-6 and replay["max_eval_error"] < 1e-6
        if "frames/full" in z:
            with np.load(path) as raw:
                fi, = np.flatnonzero(raw["factors"] == 1)
                archive = frames(raw["vecs"][0, fi], raw["weight"][0, fi])[[0, -1]]
            assert max(archive_code_errors(z["frames/full"][[0, -1]], archive)) <= 1
    else:
        assert abs(replay["joint_subspace_overlap"] - 1) < 1e-8
        assert replay["tstar_abs_error"] < 1e-6 and replay["eigenvalue_max_abs_error"] < 1e-6
    positive = controls["exact_identical_walk"]
    assert positive["relative_distance_max_error"] < 1e-8
    for row in positive["comparison"].values():
        close(row["paired_seed_ari"]["min"], 1.)
        close(row["independent_full_vs_two_ari"]["mean"], row["restart_full"]["mean"])
        close(row["independent_full_vs_two_ari"]["mean"], row["restart_two"]["mean"])
    reversal = controls["exact_reversal"]
    assert np.max(np.diff(reversal["ordered_distance"])) <= 1e-10
    assert np.flatnonzero(np.diff(reversal["backtracking_distance"]) > 1e-10).tolist() == [1, 3]
    kernel = reversal["kernel"]
    assert kernel["passed"]
    assert np.max(np.diff(kernel["ordered_distance"])) <= 1e-10
    assert np.flatnonzero(np.diff(kernel["backtracking_distance"]) > 1e-10).tolist() == [1, 3]
    start, end = z["progress/dissimilarities"][[1, -1]]
    for mixture, distances in (("ordered_mix", "ordered_distance"), ("backtracking_mix", "backtracking_distance")):
        rebuilt = [1 - spearmanr((1 - a) * start + a * end, end).statistic for a in reversal[mixture]]
        close(rebuilt, reversal[distances])
    control = d["sensitivity"]["planted_partition"]
    plant = z["synthetic/plant"]
    for k, row in control["by_k"].items():
        y = z[f"synthetic/layers/{k}/planted"]
        for i, data in enumerate(row["planted"]["per_site_against_plant"]):
            check_pair(y[i], plant, data)
        for name in ("interpolated", "planted"):
            end = z[f"synthetic/{k}/ends"][0]
            full = z[f"synthetic/{k}/{name}"][0]
            cropped = z[f"synthetic/{k}/{name}@ends"][0]
            check_pair(end, full, row[name]["ends_vs_full"])
            check_pair(cropped, full, row[name]["cropped_vs_full"])
            check_pair(end, cropped, row[name]["ends_vs_cropped"])


def check_label_units(d, z, truth):
    alternate = d["sensitivity"]["label_unit"]
    for name, chain in alternate["chains"].items():
        close(chain["c"][0], chain["c"][-1])
        assert chain["sites"] == d["chains"][name]["sites"]
        assert chain["sites"][-1] == "labels"
        assert d["chains"][name]["c"][-1] == d["chains"]["labels"]["c"][0]
        for k, values in alternate["by_k"].items():
            y = z[f"label-unit/32/{k}/{name}"][0]
            check_pair(y, z[f"partition/32/{k}/{name}"][0], values[name]["against_default_unit"])
            check_pair(y, truth, values[name]["against_true_classes"])
            if name in ("stem-labels", "pix-labels"):
                ref = "full" if name == "stem-labels" else "full+pix"
                check_pair(y, z[f"label-unit/32/{k}/{ref}/labels"][0], values[name]["against_changed_reference"])
                check_pair(y, z[f"partition/32/{k}/{ref}"][0], values[name]["against_logits_reference"])


def check_chains(d):
    label = d["chains"]["labels"]
    nclass = len(d["classes"])
    for name, row in d["chains"].items():
        if name == "classes":
            continue
        assert len(row["c"]) == len(row["sites"]) and min(row["c"]) > 0
        values = np.asarray(row["eigenvalues"])
        assert np.all(np.diff(values) >= 0) and values[0] > 0
        assert row["residual_max"] < (1e-6 if "labels" in row["sites"] else 1e-8)
        for default, actual in row["K"].items():
            assert int(default) <= actual <= len(values)
            if actual < len(values):
                tol = max(1e-9, 100 * row["residual_max"])
                assert values[actual] - values[actual - 1] > tol
    close(label["eigenvalues"][:nclass - 1], 1., atol=1e-8)
    assert label["eigenvalues"][nclass - 1] > 700


def check_comparison(path, summary, z, truth):
    record = summary["geometry_comparison"]
    sites = tuple(summary["progress"]["sites"]) + ("labels",)
    chain = summary["chains"]["full+pix"]
    assert list(sites[:-1]) == chain["sites"]
    cka_atol = 1e-10  # BLAS sums up to four million Gram entries.
    with np.load(path / "cka.npz") as result:
        np.testing.assert_array_equal(result["sites"], sites)
        matrices = {key: result[key] for key in MEASURES}
        trials = {key: result[f"bootstrap_{key}"] for key in MEASURES}
        for matrix, draws in zip(matrices.values(), trials.values(), strict=True):
            assert matrix.shape == (len(sites), len(sites))
            assert draws.shape == (summary["progress"]["bootstrap_draws"], len(sites) - 1)
            assert np.isfinite(matrix).all() and np.isfinite(draws).all()
            assert np.max(np.abs(matrix)) <= 1 + cka_atol
            close(matrix, matrix.T)
            close(matrix.diagonal(), 1, atol=cka_atol)
            close(draws[:, -1], 1, atol=cka_atol)
        assert record["spectral_frames_rebuilt"] == ("frames/full+pix" not in z)
        if record["spectral_frames_rebuilt"]:
            frames = result["spectral_frames"]
        else:
            frames = z["frames/full+pix"]

    rng = np.random.default_rng(summary["progress"]["seed"])
    pairs = fixed_pairs(len(truth), rng)
    np.testing.assert_array_equal(pairs, z["progress/pairs"])
    counts = np.array(list(bootstrap_counts(len(truth), rng)), dtype=float).T
    label_distance = truth[pairs[0]] != truth[pairs[1]]
    rsa_distances = np.vstack([z["progress/dissimilarities"], label_distance])
    spectral = spectral_distances(frames, chain, truth, pairs)
    for key, distances in (("rsa", rsa_distances), ("spectral_rsa", spectral)):
        close(matrices[key], rank_matrix(distances))
        close(trials[key], bootstrap_rsa(distances, pairs, counts))
    nn, overlap = neighbour_comparison(z["progress/neighbours"], truth)
    close(matrices["nn_overlap"], nn)
    close(trials["nn_overlap"], counts.T @ overlap.T / len(truth))
    original = summary["progress"]["targets"]["logits"]
    close(1 - matrices["rsa"][:-1, -2], original["distance"])
    close(matrices["nn_overlap"][:-1, -2], original["kernel_nn_overlap"])

    rebuilt = comparison_summary(sites, matrices, trials)
    close(rebuilt["matrix_spearman"], record["matrix_spearman"])
    assert list(rebuilt["sites"]) == record["sites"]
    for key in ("logits_index", "measures", "bootstrap_draws"):
        assert rebuilt[key] == record[key]
    for measure, row in rebuilt["progress"].items():
        reference = record["progress"][measure]
        close(row["similarity_to_logits"], reference["similarity_to_logits"])
        for kind in ("native_rise", "with_pixels_rise"):
            assert row[kind]["edge"] == reference[kind]["edge"]
            for key, value in row[kind].items():
                if key != "edge":
                    close(value, reference[kind][key])
    assert record.get("cka_source_vs_rsa_cosine_max_abs", 0.) < 1e-5


def verify(output):
    index = read(output / "index.json")
    assert index["units"] == list(REQUIRED)
    assert sum(p.stat().st_size for p in output.rglob("*") if p.is_file()) < 300_000_000
    for filename, sha in index["sha256"].items():
        assert digest(output / filename) == sha, filename
    comparisons = [(output / unit / "cka.npz").is_file() for unit in REQUIRED]
    if any(comparisons):
        assert all(comparisons)
        known_answers()
    probes = {}
    for unit in REQUIRED:
        path = output / unit
        summary = read(path / "summary.json")
        check_chains(summary)
        with np.load(path / "arrays.npz") as z:
            n = summary["n"]
            truth, ids = z["true_labels"], z["probe_ids"]
            assert n == (500 if unit.endswith("-500") else 2000)
            assert truth.shape == ids.shape == (n,) and len(set(ids)) == n
            np.testing.assert_array_equal(z["class_names"], summary["classes"])
            probes[unit] = ids, z["source_labels"], truth
            if unit in PRIMARY:
                doc = read(path / "sprite.json")
                np.testing.assert_array_equal(doc["labels"], truth)
                assert doc["classes"] == summary["classes"]
                with Image.open(path / "sprite.png") as im:
                    assert im.size == (doc["cols"] * doc["tile"], doc["rows"] * doc["tile"])
            check_partitions(path, summary, z, truth)
            check_progress(summary, z, truth)
            assert ("geometry_comparison" in summary) == any(comparisons)
            if any(comparisons):
                assert f"{unit}/cka.npz" in index["sha256"]
                check_comparison(path, summary, z, truth)
            check_layers(path, summary, z)
            check_controls(summary, z)
            check_label_units(summary, z, truth)
        print(unit, "verified", flush=True)
    ids, source, labels = probes["cifar"]
    for unit in ("c10up", "cifar-seed1"):
        for actual, ref in zip(probes[unit], (ids, source, labels), strict=True):
            np.testing.assert_array_equal(actual, ref)
    for unit in PRIMARY:
        ids, source, _ = probes[unit]
        target_ids, target_source, _ = probes[f"{unit}-500"]
        take = select_subset(source, "inval" if unit == "inval" else "cifar")
        np.testing.assert_array_equal(target_ids, ids[take])
        np.testing.assert_array_equal(target_source, source[take])
    seed = read(output / "cifar/summary.json")["sensitivity"]["seed_1"]["cross_seed"]
    with np.load(output / "cifar/arrays.npz") as a, np.load(output / "cifar-seed1/arrays.npz") as b:
        for K, groups in seed.items():
            for k, partitions in groups.items():
                for name, row in partitions.items():
                    key = f"partition/{K}/{k}/{name}"
                    check_pair(a[key][0], b[key][0], row)
    check_cifar_sprite(output / "cifar")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    verify(parser.parse_args().output)
