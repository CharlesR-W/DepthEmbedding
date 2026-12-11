"""Comparisons of saved per-network fits. All returned records contain unrounded scores."""

import numpy as np
from threadpoolctl import threadpool_limits
from rob.inputs import load_inputs
from rob.runner import file
from rob import metrics as m
from rob import qdg

KS = (4, 8, 16, 32, 64, 128, 256)


def analyze(base, u):
    with threadpool_limits(limits=1):
        return _analyze(base, u)


def _partition_null(a, b, labels, draws=39):
    observed = m.clustering_agreement(a, b)
    out = dict(observed=observed, draws=draws, images=len(labels))
    rng = np.random.default_rng(0)
    for name, within in (("free", False), ("within_class", True)):
        null = [m.clustering_agreement(a, b[:, m._perm(labels, rng, within)]) for _ in range(draws)]
        out[name] = {key: m.calibrate(value, [r[key] for r in null]) for key, value in observed.items()}
    return out


def _analyze(base, u):
    net = u.get("net", "c10-s1")
    probe = u.get("probe", "dev")
    aff = u.get("aff", "knn15")
    kind = u["kind"]
    if kind == "raw":
        from rob.raw import raw_suite

        return raw_suite(load_inputs("c10-s0", probe), load_inputs(net, probe))
    if kind == "coupling":
        from rob.coupling import coupling_summary

        return coupling_summary(base, net)
    inputs = load_inputs(net, probe, augment=kind == "split")
    labels = inputs["labels"]
    if kind == "split":
        with (
            np.load(file(base, net, probe, aff, "half0")) as a,
            np.load(file(base, net, probe, aff, "half1")) as b,
        ):
            ea, eb = a["extended"], b["extended"]
            ca, cb = [], []
            for fit, e, dst in [(a, ea, ca), (b, eb, cb)]:
                k = min(24, e.shape[-1])
                dst.extend(
                    m.fit_clusters(
                        fit["vecs"][:, :, :k],
                        e[:, :, :k],
                        fit["vals"][:k],
                        float(fit["t"]),
                        classes=labels[2000:],
                    )
                )
            split = dict(
                curve=m.k_curve(
                    ea,
                    eb,
                    KS,
                    a["vals"],
                    b["vals"],
                    labels=labels[2000:],
                    draws=u.get("curve_draws", 39) if aff == "knn15" else 0,
                ),
                clusters=m.clustering_agreement(ca[0], cb[0]),
                joint_containment=m.joint_containment(ea, eb, KS),
                retained=[ca[1], cb[1]],
                condition_max=[np.max(a["condition"]), np.max(b["condition"])],
                evaluation_ids=inputs["ids"][2000:],
            )
            if net == "c10-s1":
                with np.load(file(base, "c10-s0", probe, aff, "half0")) as ref:
                    kk = min(24, ref["extended"].shape[-1])
                    pred, _ = m.fit_clusters(
                        ref["vecs"][:, :, :kk],
                        ref["extended"][:, :, :kk],
                        ref["vals"][:kk],
                        float(ref["t"]),
                        draws=0,
                    )
                    split["seed_clusters_oos"] = _partition_null(pred, ca[0], labels[2000:])
            split["qdg"] = [
                qdg.calibrated_agreement(
                    qdg.load_labels(base, net, probe, bank)[1],
                    lab,
                    np.arange(len(labels) - 2000),
                    labels[2000:],
                    39,
                )
                for bank, lab in [("half0", ca[0]), ("half1", cb[0])]
            ]
            return split
    variant = u.get("variant", "default")
    with (
        np.load(file(base, "c10-s0", probe, aff, "full")) as a,
        np.load(file(base, net, probe, aff, "full", u.get("fit_variant", variant))) as b,
    ):
        va, vb = a["vecs"], b["vecs"]
        if kind == "selection":
            return m.seed_calibration(va, vb, labels)
        centroid_ids, evaluation_ids = m._split(labels, np.random.default_rng(0))

        def clusters(fit, vecs):
            k = min(24, vecs.shape[-1])
            return m.fit_clusters(
                vecs[:, :, :k],
                vecs[:, :, :k],
                fit["vals"][:k],
                float(fit["t"]),
                classes=labels,
                centroid_ids=centroid_ids,
                site_order=fit["site_order"] if "site_order" in fit else None,
            )

        if variant == "sites" and "site_order" not in b:
            raise ValueError("Shuffled fit needs site_order to restore its analytic depth coordinates")
        ca, sa = clusters(a, va)
        cb, sb = clusters(b, vb)
        result = m.compare(va, vb, labels, vals_a=a["vals"], vals_b=b["vals"], clusters_a=ca, clusters_b=cb)
        result["qdg"] = {
            n: qdg.calibrated_agreement(
                qdg.load_labels(base, n, probe, "full")[0], lab, evaluation_ids, labels, 39
            )
            for n, lab in [("c10-s0", ca), (net, cb)]
        }
        result.update(
            curve=m.k_curve(
                va,
                vb,
                KS,
                a["vals"],
                b["vals"],
                labels=labels,
                draws=u.get("curve_draws", 39) if aff == "knn15" else 0,
            ),
            retained=[sa, sb],
        )
        if "heat" in a and "heat" in b:
            result["heat"] = m.heat_agreement(a["heat"], b["heat"])
        if "heat_columns" in a and "heat_columns" in b:
            result["heat_null"] = m.heat_column_null(a["heat_columns"], b["heat_columns"], labels)
        return result
