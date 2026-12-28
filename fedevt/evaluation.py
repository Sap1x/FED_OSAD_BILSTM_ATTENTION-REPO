"""Exact confusion counts and bounded-memory ranking estimates for two negative sets."""

from __future__ import annotations

from collections import Counter

import numpy as np
import torch

from .config import save
from .evt import TARGETS, fuse
from .model import signals

BINS = 65536


def ratio(a, b):
    return a / b if b else None


def metrics(tp, fp, tn, fn):
    tpr = ratio(tp, tp + fn)
    far = ratio(fp, fp + tn)
    return dict(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        accuracy=ratio(tp + tn, tp + tn + fp + fn),
        balanced_accuracy=(1 + tpr - far) / 2 if tpr is not None and far is not None else None,
        recall=tpr,
        observed_far=far,
        precision=ratio(tp, tp + fp),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
    )


def ranking(neg, pos):
    if not neg.sum() or not pos.sum():
        return dict(auroc=None, average_precision=None)
    # Ties receive half credit. AP uses precision at the end of each occupied bin.
    below = np.cumsum(neg) - 0.5 * neg
    auc = float(np.sum(pos * below) / (float(neg.sum()) * float(pos.sum())))
    tp = np.cumsum(pos[::-1])
    denom = np.cumsum((neg + pos)[::-1])
    ap = float((pos[::-1] * tp.astype(float) / np.maximum(denom, 1)).sum() / pos.sum())
    return dict(auroc=auc, average_precision=ap)


def index(scores):
    # Monotone transform handles unbounded real scores without learning test quantiles.
    return np.clip(((np.arctan(scores) / np.pi + 0.5) * BINS).astype(np.int64), 0, BINS - 1)


@torch.inference_mode()
def evaluate(client):
    state, rules, reason = client.thresholds()
    encoder, heads = client.frozen()
    hist = {k: np.zeros(BINS, dtype=np.int64) for k in ("unknown", "reference", "known")}
    alerts = {(rule, p): Counter() for rule in rules for p in TARGETS}
    correct = 0
    for part in ("test", "unknown"):
        for x, y in client.data.batches(part, client.device):
            pair, pred = signals(encoder, heads, x)
            scores = fuse(pair.cpu().numpy(), state["normalizer"])
            labels = y.cpu().numpy()
            bins = index(scores)
            # An evaluation batch contains exactly one pure stream.
            key = "unknown" if part == "unknown" else ("reference" if labels[0] == 0 else "known")
            if part == "test":
                correct += int((pred.cpu().numpy() == labels).sum())
            np.add.at(hist[key], bins, 1)
            for (rule, p), counter in alerts.items():
                counter[key] += int(np.count_nonzero(scores > rules[rule][p]))
    counts = {k: int(h.sum()) for k, h in hist.items()}
    known_total = counts["reference"] + counts["known"]
    results = {}
    for name, negative in (
        ("reference", hist["reference"]),
        ("all_known", hist["reference"] + hist["known"]),
    ):
        section = {"ranking": ranking(negative, hist["unknown"]), "rules": {}}
        for (rule, p), c in alerts.items():
            tp = c["unknown"]
            fp = c["reference"] + (c["known"] if name == "all_known" else 0)
            m = metrics(tp, fp, int(negative.sum()) - fp, counts["unknown"] - tp)
            section["rules"].setdefault(rule, {})[p] = {"threshold": rules[rule][p], **m}
        results[name] = section
    report = dict(
        holdout=client.holdout,
        site=client.site,
        reference_kind=client.cfg.reference_kind,
        counts=counts,
        closed_set_accuracy=ratio(correct, known_total),
        ranking_bins=BINS,
        local_fallback=state["fit"]["fallback"],
        known_mix_fallback=state["known_fit"]["fallback"],
        peer_fallback=reason,
        **results,
    )
    save(client.path / "metrics.json", report)
    return report


def summarize(reports):
    """Pool counts within a fold. Never average invalid site rates as zero."""
    if not reports or sum(x["counts"]["unknown"] for x in reports) == 0:
        raise ValueError("No held-out test windows across sites")
    summary = {}
    for task in ("reference", "all_known"):
        item = {}
        for rule in reports[0][task]["rules"]:
            item[rule] = {}
            for p in TARGETS:
                ms = [r[task]["rules"][rule][p] for r in reports]
                pooled = metrics(*(sum(x[k] for x in ms) for k in ("tp", "fp", "tn", "fn")))
                rs = [m["recall"] for m in ms if m["recall"] is not None]
                item[rule][p] = {
                    **pooled,
                    "worst_site_recall": min(rs),
                    "sites_with_unknown": len(rs),
                    "worst_site_far": max(m["observed_far"] for m in ms),
                }
        summary[task] = item
    return summary


def macro(folds):
    example = next(iter(folds.values()))
    out = {}
    for task in ("reference", "all_known"):
        out[task] = {}
        for rule in example[task]:
            out[task][rule] = {}
            for p in TARGETS:
                entry = {}
                for key in (
                    "accuracy",
                    "balanced_accuracy",
                    "recall",
                    "observed_far",
                    "precision",
                    "f1",
                    "worst_site_recall",
                    "worst_site_far",
                ):
                    values = [f[task][rule][p][key] for f in folds.values()]
                    entry[key] = None if None in values else float(np.mean(values))
                out[task][rule][p] = entry
    return out


@torch.inference_mode()
def replay(client, source, rule="local", target="1%"):
    """Use the window's final flow as ground truth, preserving all transitions."""
    from pathlib import Path

    from .ingest import file_hash
    from .model import WINDOW

    path = Path(source)
    checksum = file_hash(path)
    if checksum in client.data.manifest["hashes"]:
        raise ValueError("Replay requires a separate capture. This file was in the local study.")
    _, rules, _ = client.thresholds()
    if rule not in rules:
        raise ValueError("Requested calibration rule is disabled")
    threshold = rules[rule][target]
    counts = Counter()
    hists = {k: np.zeros(BINS, dtype=np.int64) for k in ("neg", "pos")}
    allowed = set(client.data.labels) | {client.holdout}
    for start, scores, _, labels in client.score_capture(source, labeled=True):
        if len(labels) != len(scores) or start != WINDOW + counts["rows"]:
            raise ValueError("Label and score alignment error")
        if set(labels) - allowed:
            raise ValueError("Unexpected replay label. Check aliases and site vocabulary.")
        positive = labels == client.holdout
        ref = labels == client.cfg.reference
        alert = scores > threshold
        counts["tp"] += int(np.count_nonzero(alert & positive))
        counts["fp"] += int(np.count_nonzero(alert & ~positive))
        counts["positive"] += int(positive.sum())
        counts["reference"] += int(ref.sum())
        counts["ref_alert"] += int((ref & alert).sum())
        counts["rows"] += len(scores)
        bins = index(scores)
        np.add.at(hists["pos"], bins[positive], 1)
        np.add.at(hists["neg"], bins[~positive], 1)
    if not counts["rows"]:
        raise ValueError("Capture shorter than 10 rows")
    tp, fp = counts["tp"], counts["fp"]
    pos = counts["positive"]
    result = {
        "site": client.site,
        "holdout": client.holdout,
        "rule": rule,
        "target": target,
        "reference_kind": client.cfg.reference_kind,
        "threshold": threshold,
        "window_label": "last_flow",
        "scored_windows": counts["rows"],
        "unknown_windows": pos,
        "reference_rejection": ratio(counts["ref_alert"], counts["reference"]),
        "all_known": metrics(tp, fp, counts["rows"] - pos - fp, pos - tp),
        "ranking": ranking(hists["neg"], hists["pos"]),
    }
    save(client.path / f"replay-{checksum[:16]}-{rule}-{target}.json", result)
    return result
