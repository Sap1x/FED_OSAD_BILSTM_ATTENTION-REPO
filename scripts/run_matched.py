"""Run the matched, capped study from a checkout of the repository."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import torch
import yaml

from fedevt.config import Config
from fedevt.ingest import convert
from fedevt.matched import CAP, MODES, fit_job
from scripts.run_ugransome import TEMPLATE, project_csv, validated_bytes


def load(source):
    frame = project_csv(source)
    validated_bytes(frame, yaml.safe_load(TEMPLATE.read_text()))
    cfg = Config(TEMPLATE)
    return {key: convert(cfg, rows.iloc[:CAP]) for key, rows in frame.groupby("Family", sort=True)}


def worker(job):
    data, held, mode, folder = job
    start = time.monotonic()
    fit_job(data, held, mode, folder)
    print(f"{mode}/{held} saved or verified in {time.monotonic() - start:.1f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--mode", choices=[*MODES, "both"], default="both")
    p.add_argument("--stage", choices=["train", "evaluate", "both"], default="both")
    p.add_argument("--holdout")
    args = p.parse_args()
    if args.workers < 1:
        p.error("Need positive --workers")
    data = load(args.source)
    if args.holdout and args.holdout not in data:
        p.error("Unknown holdout")
    names = [args.holdout] if args.holdout else sorted(data)
    modes = MODES if args.mode == "both" else [args.mode]
    if args.stage != "evaluate":
        jobs = [(data, h, m, args.output) for m in modes for h in names]
        if args.workers == 1:
            for job in jobs:
                worker(job)
        else:
            method = (
                "fork"
                if "fork" in mp.get_all_start_methods() and sys.platform == "linux"
                else "spawn"
            )
            with mp.get_context(method).Pool(min(args.workers, len(jobs))) as pool:
                list(pool.imap_unordered(worker, jobs))
    if args.stage != "train":
        from fedevt.matched_eval import study

        torch.set_num_threads(1)
        study(data, names, modes, args.output)


if __name__ == "__main__":
    main()
