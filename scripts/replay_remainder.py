"""Stress test the frozen capped federated models on every available post-cap segment."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from fedevt.config import Config, read, save
from fedevt.evaluation import metrics
from fedevt.evt import TARGETS
from fedevt.ingest import convert
from fedevt.matched import CAP, prepare_fold, restore
from fedevt.matched_eval import aggregate, fit_rules, predictions, verify_chain
from fedevt.model import WINDOW
from fedevt.windows import normalize
from scripts.run_ugransome import TEMPLATE, project_csv, validated_bytes


def pack(segments):
    """Cache exact repeated inputs once. Keep every family's original multiplicities."""
    ids = {}
    values = []
    index = {}
    for k, rows in segments.items():
        if len(rows) < WINDOW:
            continue
        seq = []
        for row in rows:
            key = row.tobytes()
            if key not in ids:
                ids[key] = len(values)
                values.append(row)
            seq.append(ids[key])
        index[k] = np.lib.stride_tricks.sliding_window_view(np.array(seq, dtype=np.int32), WINDOW)
    flat, inv = np.unique(np.concatenate(list(index.values())), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    weights = {}
    i = 0
    for k, seqs in index.items():
        weights[k] = np.bincount(inv[i : i + len(seqs)], minlength=len(flat))
        i += len(seqs)
    return np.stack(values)[flat], weights


def replay(job):
    root, data, h, unique, weights = job
    torch.set_num_threads(1)
    folder = root / "federated" / h
    net, run = restore(folder, h, "federated")
    verify_chain(run)
    fold = prepare_fold(data, h)
    if run["classes"] != fold.classes or run["stats"] != fold.stats:
        raise ValueError("Mismatched study")
    frozen = read(folder / "thresholds.json")
    computed, bank, other = fit_rules(net, fold.sites, fold.validation)
    if frozen != computed:
        raise ValueError("Thresholds differ. Evaluate with the same runtime before replay.")
    # Only the prefix informs the bank, normalization and thresholds.
    x = torch.from_numpy(normalize(unique, fold.stats))
    scores, _ = predictions(net, frozen, bank, other, x)
    pos = weights.get(h, np.zeros(len(x), dtype=int))
    ref = weights[fold.classes[0]]
    known = sum(weights.values()) - pos
    out = {}
    for rule, settings in frozen["rules"].items():
        out[rule] = {}
        for p, cutoff in settings["cut"].items():
            alerted = scores[rule.removesuffix("_mix")] > cutoff
            tp = int(pos[alerted].sum())
            out[rule][p] = {}
            for name, w in (("proxy", ref), ("known", known)):
                fp = int(w[alerted].sum())
                out[rule][p][name] = metrics(tp, fp, int(w.sum()) - fp, int(pos.sum()) - tp)
    print("Replayed", h, flush=True)
    return h, out


def summarize(prefix, extra):
    totals = {}
    for rule in next(iter(extra.values())):
        totals[rule] = {}
        for p in TARGETS:
            totals[rule][p] = {}
            for scope in ("proxy", "known"):
                tail = []
                combined = []
                for h, out in extra.items():
                    r = out[rule][p][scope]
                    if r["tp"] + r["fn"]:
                        tail.append(r)
                    prev = prefix[h]["results"][rule][p][scope]
                    combined.append(metrics(*(r[k] + prev[k] for k in ("tp", "fp", "tn", "fn"))))
                totals[rule][p][scope] = {
                    "remainder": aggregate(tail),
                    "combined": aggregate(combined),
                }
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Existing matched run folder")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Need positive --workers")
    frame = project_csv(args.source)
    validated_bytes(frame, yaml.safe_load(TEMPLATE.read_text()))
    cfg = Config(TEMPLATE)
    groups = {k: convert(cfg, x) for k, x in frame.groupby("Family", sort=True)}
    prefix = {k: x[:CAP] for k, x in groups.items()}
    unique, weights = pack({k: x[CAP:] for k, x in groups.items()})
    initial = read(args.output / "federated" / "summary.json")["folds"]
    print(
        "Post-cap windows",
        sum(int(x.sum()) for x in weights.values()),
        "distinct",
        len(unique),
        flush=True,
    )
    jobs = [(args.output, prefix, h, unique, weights) for h in sorted(groups)]
    if args.workers == 1:
        out = dict(map(replay, jobs))
    else:
        method = "fork" if sys.platform == "linux" else "spawn"
        with mp.get_context(method).Pool(min(len(jobs), args.workers)) as pool:
            out = dict(pool.imap(replay, jobs))
    summary = summarize(initial, out)
    save(
        args.output / "replay.json",
        dict(
            folds=out,
            summary=summary,
            distinct=len(unique),
            windows={k: int(v.sum()) for k, v in weights.items()},
        ),
    )
    for rule, values in summary.items():
        scope = "known" if rule.endswith("_mix") else "proxy"
        for part, report in values["5%"][scope].items():
            s = report["macro"]
            print(rule, part, f"recall {s['recall']:.2%}, rejection {s['observed_far']:.2%}")


if __name__ == "__main__":
    main()
