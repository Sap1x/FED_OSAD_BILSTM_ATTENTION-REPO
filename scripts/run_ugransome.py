"""Reproduce the 149,043-row UGRansome proxy study. Use the normal CLI for other cohorts."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fedevt.cli import run
from fedevt.config import Config, atomic, digest, norm, read, save
from fedevt.evaluation import macro, metrics, summarize
from fedevt.ingest import header, prepare
from fedevt.model import WINDOW
from fedevt.windows import partition, split

TEMPLATE = Path(__file__).resolve().parents[1] / "configs" / "ugransome-proxy.yaml"
# Fingerprint of the eight retained columns in original row order, after header correction.
COHORT = "25cdfa6c099ea994c946ff702dd4fdacce8e90bb9613e701aa1360bfae280e19"
KEEP = ["Time", "Clusters", "BTC", "USD", "Netflow_Bytes", "Protcol", "Flag", "Family"]


def project_csv(source):
    """Only this small, fixed cohort is read into memory. Ignore identifiers and predictions."""
    keys = header(source)
    if any(norm(k) not in keys for k in KEEP):
        raise ValueError(
            "Expected the UGRansome Family, Time and Protcol schema. See docs/study.md."
        )
    selected = [keys[norm(k)] for k in KEEP]
    data = pd.read_csv(source, usecols=selected, keep_default_na=False, dtype=str, nrows=149044)
    data = data.loc[:, selected].set_axis(KEEP, axis=1)
    data.rename(columns={"Time": "Duration", "Protcol": "Protocol"}, inplace=True)
    return data


def validated_bytes(frame, template):
    if len(frame) != 149043 or set(frame.Family) != {template["reference"], *template["holdouts"]}:
        raise ValueError(
            "Expected 149,043 rows and 17 families. Use the generic CLI for another release."
        )
    vocab = template["categorical"]
    if set(frame.Protocol) != set(vocab["Protocol"]) or set(frame.Flag) != {*vocab["Flag"], "R"}:
        raise ValueError("Protocol or flag vocabulary differs from the measured cohort.")
    raw = frame.to_csv(index=False, lineterminator="\n").encode()
    if hashlib.sha256(raw).hexdigest() != COHORT:
        raise ValueError(
            "The retained features, labels or row order changed. Use a separate study."
        )
    return raw


def plans(base):
    """Only the Locky holdout changes the reference. Both mappings use the same feature order."""
    regular = {**base, "sites": {"collection": "flows.csv"}}
    alternate = {
        **regular,
        "name": "ugransome-alternate",
        "reference": "SamSam",
        "holdouts": ["Locky"],
    }
    return {"regular": regular, "alternate": alternate}


def immutable(path, body):
    if path.exists():
        if path.read_bytes() != body:
            raise ValueError(f"Refusing to overwrite {path.name}. Choose a new --output directory.")
    else:
        with atomic(path) as f:
            f.write(body)


def configure(source, output):
    base = yaml.safe_load(TEMPLATE.read_text())
    payload = validated_bytes(project_csv(source), base)
    if (output / "flows.csv").resolve() == source.resolve():
        raise ValueError("Keep the source outside the generated files.")
    immutable(output / "flows.csv", payload)
    by_family = {}
    for name, settings in plans(base).items():
        path = output / f"{name}.yaml"
        if not path.exists() or yaml.safe_load(path.read_text()) != settings:
            immutable(path, yaml.safe_dump(settings, sort_keys=False).encode())
        cfg = Config(path, output / "work")
        by_family.update(dict.fromkeys(cfg.holdouts, cfg))
    return by_family


def conflict_counts(known, unknown):
    """Even an oracle predicting one decision per unique input misses the minority of each tie."""
    return sum((Counter(known) & Counter(unknown)).values())


def inspect_overlap(configs, manifest):
    """Diagnostic only. No scores, features or labels from this audit change training."""
    cfg = next(iter(configs.values()))
    cache = cfg.cache("sim001")
    ids = {}
    records = {}
    for s in manifest["segments"]:
        raw = np.fromfile(cache / s["file"], dtype="<f4").reshape(s["rows"], cfg.width)
        raw[np.isnan(raw)] = np.float32("nan")
        codes = np.array([ids.setdefault(x.tobytes(), len(ids)) for x in raw], dtype="<u4")
        records[s["file"]] = [
            x.tobytes() for x in np.lib.stride_tricks.sliding_window_view(codes, WINDOW)
        ]

    def windows(spans):
        for span in spans:
            yield from records[span.file][span.start : span.start + span.windows]

    counts = Counter()
    ceilings = []
    for family, cfg in configs.items():
        parts = split(manifest, cfg.reference, family)
        sites = [partition(parts, cfg, site) for site in cfg.sites]
        train = {x for site in sites for x in windows(site["train"])}
        fold = Counter()
        for site in sites:
            unknown = list(windows(site["unknown"]))
            known = list(windows(site["test"]))
            fold.update(
                unknown=len(unknown),
                known=len(known),
                unknown_matches_train=sum(x in train for x in unknown),
                known_matches_train=sum(x in train for x in known),
                minimum_errors=conflict_counts(known, unknown),
            )
        ceilings.append(1 - fold["minimum_errors"] / (fold["unknown"] + fold["known"]))
        counts.update(fold)
    return {
        **counts,
        "distinct_feature_rows": len(ids),
        "pooled_accuracy_ceiling": 1
        - counts["minimum_errors"] / (counts["unknown"] + counts["known"]),
        "macro_accuracy_ceiling": float(np.mean(ceilings)),
    }


def aggregate(configs):
    folds = {}
    rows = {}
    for h, cfg in configs.items():
        folder = cfg.root / "reports" / (cfg.name + "-" + digest([cfg.plan, [h]])[:16])
        file = folder / (cfg.fold(h) + ".json")
        if not file.exists():
            raise ValueError(f"Missing trained fold {h}. Run --all to resume.")
        report = read(file)
        if report["holdout"] != h or len(report["communication"]) != cfg.rounds:
            raise ValueError(f"Unexpected report for {h}")
        folds[h] = summarize(report["sites"])
        rows[h] = folds[h]["all_known"]["known_mix"]["1%"]

    def combine(task, rule, target):
        points = [f[task][rule][target] for f in folds.values()]
        return metrics(*(sum(r[k] for r in points) for k in ("tp", "fp", "tn", "fn")))

    at_five = {
        h: {"all_known": f["all_known"]["known_mix"]["5%"], "proxy": f["reference"]["local"]["5%"]}
        for h, f in folds.items()
    }
    return {
        "primary": "all_known / known_mix / 1%",
        "families": rows,
        "macro": macro(folds),
        "pooled_primary": combine("all_known", "known_mix", "1%"),
        "families_at_5pct": at_five,
        "pooled_at_5pct": {
            "all_known": combine("all_known", "known_mix", "5%"),
            "proxy": combine("reference", "local", "5%"),
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path, help="Original 149,043-row CSV")
    p.add_argument("--output", type=Path, default=Path("runs/ugransome"))
    g = p.add_mutually_exclusive_group()
    g.add_argument("--holdout", type=norm, help="Train one family, for example WannaCry")
    g.add_argument("--all", action="store_true", help="Train all 17 folds, resuming saved rounds")
    g.add_argument("--summarize", action="store_true", help="Combine all 17 existing reports")
    g.add_argument(
        "--audit", action="store_true", help="Measure repeats and conflicts without training"
    )
    args = p.parse_args()
    cfgs = configure(args.csv, args.output)
    cfg = next(iter(cfgs.values()))
    manifest = prepare(cfg, "sim001")
    if manifest["hashes"] != [COHORT]:
        raise ValueError("Stale feature cache. Use a fresh output directory.")
    print(f"Checked {manifest['rows']:,} flows, {len(cfgs)} families, {cfg.width} features.")
    if args.audit:
        result = inspect_overlap(cfgs, manifest)
        save(args.output / "overlap.json", result)
        print(result)
    elif args.holdout is not None:
        if args.holdout not in cfgs:
            p.error("Unknown holdout. Choose from " + ", ".join(cfgs))
        run(cfgs[args.holdout], [args.holdout])
    elif args.all or args.summarize:
        if args.all:
            for h, conf in cfgs.items():
                run(conf, [h])
        result = aggregate(cfgs)
        save(args.output / "study-summary.json", result)
        for target in ("1%", "5%"):
            print("All known, target", target, result["macro"]["all_known"]["known_mix"][target])
            print("Proxy, target", target, result["macro"]["reference"]["local"][target])
        print("Pooled window decisions", result["pooled_primary"])
    else:
        print("Prepared only. Select --holdout WannaCry, --all, --audit or --summarize.")


if __name__ == "__main__":
    main()
