"""Apply one research checkpoint to a new, ordered, unlabelled CSV recording."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fedevt.config import Config, atomic, read
from fedevt.ingest import convert
from fedevt.matched import prepare_fold, restore, windows
from fedevt.matched_eval import RULES, fit_rules, predictions, verify_chain
from fedevt.model import WINDOW
from fedevt.windows import normalize
from scripts.run_matched import load
from scripts.run_ugransome import TEMPLATE


def score(net, fold, info, frame, rule, target, bank, other):
    """Score one recording in order. No family column participates in replay."""
    cfg = Config(TEMPLATE)
    frame = frame.rename(columns={"Time": "Duration", "Protcol": "Protocol"})
    if frame.columns.duplicated().any() or not set([*cfg.numeric, *cfg.vocab]) <= set(
        frame.columns
    ):
        raise ValueError("Expected the seven input columns without duplicate aliases")
    x = windows(normalize(convert(cfg, frame), fold.stats))
    scores, pred = predictions(net, info, bank, other, x)
    values = scores[rule.removesuffix("_mix")]
    cut = info["rules"][rule]["cut"][target]
    return pd.DataFrame(
        {
            "start_row": np.arange(1, len(x) + 1),
            "end_row": np.arange(len(frame) - len(x) + 1, len(frame) + 1),
            "score": values,
            "threshold": cut,
            "alert": values > cut,
            "nearest_known": [fold.classes[i] for i in pred.tolist()],
        }
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Original private benchmark file")
    p.add_argument("recording", type=Path, help="One new continuous recording")
    p.add_argument("--output", required=True, type=Path, help="Trained run directory")
    p.add_argument("--holdout", required=True)
    p.add_argument("--save", required=True, type=Path)
    p.add_argument("--rule", choices=[*RULES, *(r + "_mix" for r in RULES)], required=True)
    p.add_argument("--target", choices=["1%", "5%"], default="5%")
    args = p.parse_args()
    if args.save.exists():
        p.error("Choose an unused output filename")
    torch.set_num_threads(1)
    data = load(args.source)
    if args.holdout not in data:
        p.error("Unknown holdout")
    folder = args.output / "federated" / args.holdout
    net, run = restore(folder, args.holdout, "federated")
    verify_chain(run)
    info = read(folder / "thresholds.json")
    fold = prepare_fold(data, args.holdout)
    if run["classes"] != fold.classes or run["stats"] != fold.stats:
        p.error("Checkpoint does not match source")
    _, bank, other = fit_rules(net, fold.sites, fold.validation)
    count = alerts = 0
    carry = pd.DataFrame()
    with (
        atomic(args.save) as f,
        pd.read_csv(args.recording, dtype=str, keep_default_na=False, chunksize=2048) as chunks,
    ):
        for batch in chunks:
            frame = pd.concat([carry, batch], ignore_index=True)
            carry = frame.tail(WINDOW - 1).copy()
            if len(frame) < WINDOW:
                continue
            out = score(net, fold, info, frame, args.rule, args.target, bank, other)
            out[["start_row", "end_row"]] += count
            f.write(out.to_csv(index=False, header=count == 0).encode())
            count += len(out)
            alerts += int(out.alert.sum())
        if count == 0:
            raise ValueError("Need at least ten rows in the recording")
    print(f"{alerts} of {count} windows flagged. Unlabelled alerts do not measure recall.")


if __name__ == "__main__":
    main()
