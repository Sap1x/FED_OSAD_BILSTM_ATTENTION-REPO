"""Create a compact, readable run report without an external tracking service."""

from .config import atomic


def percent(x):
    return "unavailable" if x is None else f"{x:.2%}"


def write_report(path, report, diagnostics):
    rows = [
        "# FedEVT-OSAD evaluation",
        "",
        f"**{report['method']}** · {report['rows']:,} source rows · holdout folds {len(report['holdouts'])} · seed {report['seed']}",
        "",
        f"Reference type is **{report['reference_kind']}**. "
        "Scores come from supervised family grouping during offline window construction.",
        "",
    ]
    if report["name"] == "synthetic":
        rows += ["> Synthetic demonstration only. These numbers do not measure real traffic.", ""]
    if report["simulated_clients"]:
        rows += [
            f"One corpus was partitioned into {report['simulated_clients']} virtual clients.",
            "",
        ]
    for key, title in [
        ("all_known", "Unknown versus all known traffic"),
        ("reference", "Unknown versus reference traffic"),
    ]:
        rows += [
            "## " + title,
            "",
            "Each fold contributes equally. The final column averages the highest site rejection rate in each fold.",
            "",
            "| Rule | Target | Accuracy | Balanced accuracy | Recall | Observed FAR | Worst-site FAR |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for rule, points in report["macro"][key].items():
            for p, m in points.items():
                rates = " | ".join(
                    percent(m[k])
                    for k in (
                        "accuracy",
                        "balanced_accuracy",
                        "recall",
                        "observed_far",
                        "worst_site_far",
                    )
                )
                rows.append(f"| {rule} | {p} | {rates} |")
        rows.append("")
    rows += [
        "## Calibration checks",
        "",
        "Counts below show site fits that fell back to another rule. Inspect the individual JSON files for reasons.",
        "",
        "| Fold | Sites | Local to empirical | Known mix to empirical | Peer to local |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for i, d in enumerate(diagnostics, 1):
        rows.append(f"| {i} | {d['sites']} | {d['local']} | {d['known_mix']} | {d['shared']} |")
    rows += [
        "",
        "See [summary.json](summary.json) for the ordered holdout list, confusion counts, configuration fingerprint and versions.",
        "",
        "A high accuracy can hide missed unknowns. Read recall together with false alarms. "
        "Decide which threshold rule to use on development data before testing a later capture.",
        "",
    ]
    with atomic(path) as f:
        f.write("\n".join(rows).encode())
