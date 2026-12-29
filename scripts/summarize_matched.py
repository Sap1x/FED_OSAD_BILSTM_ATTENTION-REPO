"""Verify both sets of runs and export aggregate statistics without private records."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from fedevt.config import read, save
from fedevt.matched import CLIENTS, MODES, ROUNDS, VERSION, restore
from fedevt.matched_eval import BENCHMARK, summary, verify_chain
from scripts.run_ugransome import COHORT, TEMPLATE


def release(root):
    cfg = yaml.safe_load(TEMPLATE.read_text())
    names = sorted([cfg["reference"], *cfg["holdouts"]])
    reports = {}
    checks = {}
    families = {}
    for mode in MODES:
        study = read(root / mode / "summary.json")
        folds = study["folds"]
        if (
            study["mode"] != mode
            or study["protocol"] != VERSION
            or sorted(folds) != names
            or summary(folds) != study["summary"]
        ):
            raise ValueError("Incomplete or stale study")
        rows = {}
        for h in names:
            folder = root / mode / h
            _, run = restore(folder, h, mode)
            verify_chain(run)
            if h in run["classes"] or set(run["classes"]) != set(names) - {h}:
                raise ValueError("Vocabulary mismatch")
            checks[mode, h] = run
            info = read(folder / "thresholds.json")["rules"]
            rows[h] = {
                "reference": folds[h]["reference"],
                "closed_correct": folds[h]["closed_correct"],
                "closed_total": folds[h]["closed_total"],
                "fallbacks": folds[h]["fallback"],
                "counts": {},
            }
            for rule, levels in folds[h]["results"].items():
                counts = {}
                for p, values in levels.items():
                    ref = values["proxy"]
                    all_known = values["known"]
                    if (
                        (ref["tp"], ref["fn"]) != (all_known["tp"], all_known["fn"])
                        or ref["fp"] + ref["tn"] != 231
                        or p not in info[rule]["cut"]
                    ):
                        raise ValueError("Population mismatch")
                    counts[p] = [
                        ref["tp"],
                        ref["fn"],
                        ref["fp"],
                        ref["tn"],
                        all_known["fp"],
                        all_known["tn"],
                    ]
                rows[h]["counts"][rule] = counts
        reports[mode] = study["summary"]
        families[mode] = rows
    for h in names:
        a, b = (checks[m, h] for m in MODES)
        if (
            a["stats"] != b["stats"]
            or a["classes"] != b["classes"]
            or a["initial"][CLIENTS[0]] != b["initial"]["central"]
            or any(
                sum(x["samples"].values()) != y["samples"]["central"]
                for x, y in zip(a["rounds"], b["rounds"], strict=True)
            )
        ):
            raise ValueError("Mismatched control")
    verification = dict(
        checkpoints=len(checks),
        rounds_per_fold=ROUNDS,
        clients=list(CLIENTS),
        federated_aggregations=len(names) * ROUNDS,
        post_update_receipts=len(names) * ROUNDS * len(CLIENTS),
        parameters_bytes=checks["federated", names[0]]["state_bytes"],
        training_window_visits_per_mode=sum(
            sum(r["samples"].values()) for n in names for r in checks["federated", n]["rounds"]
        ),
    )
    return dict(
        protocol=VERSION,
        cohort=COHORT,
        verification=verification,
        historical_macro_recall_5pct=BENCHMARK,
        count_order=[
            "hits",
            "misses",
            "proxy_flagged",
            "proxy_retained",
            "known_flagged",
            "known_retained",
        ],
        summary=reports,
        families=families,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--include-replay", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    out = release(args.root)
    if args.include_replay:
        from scripts.replay_remainder import summarize

        replay = read(args.root / "replay.json")
        folds = read(args.root / "federated" / "summary.json")["folds"]
        if (
            sorted(replay["folds"]) != sorted(folds)
            or summarize(folds, replay["folds"]) != replay["summary"]
        ):
            raise ValueError("Replay disagrees with primary counts")
        out["replay"] = {k: replay[k] for k in ("summary", "windows", "distinct")}
        out["replay"]["context_by_family"] = {
            h: {
                r: details[r]["5%"][scope]
                for r, scope in (("context", "proxy"), ("context_mix", "known"))
            }
            for h, details in replay["folds"].items()
            if h in replay["windows"]
        }
    save(args.output, out)
    print(out["verification"])


if __name__ == "__main__":
    main()
