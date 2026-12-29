"""Label-aware upper bounds. This diagnostic must never set a detector threshold."""

from __future__ import annotations

import argparse
from collections import Counter
from math import fsum
from pathlib import Path

import yaml

from fedevt.config import save
from fedevt.matched import CAP, split_rows
from fedevt.model import WINDOW
from scripts.run_ugransome import TEMPLATE, project_csv, validated_bytes


def fractional_bound(items, budget):
    """Relax each tied input group's alert to [0,1] and spend FAR in gain/cost order.

    Each item contains the increase in macro recall and macro rejection incurred
    by flagging one group. Unknown-only groups are free. Ignoring groups without
    any positives can only help the oracle.
    """
    if not 0 <= budget <= 1:
        raise ValueError("Expected a fractional rejection budget")
    gains = []
    for gain, cost in sorted(
        items, key=lambda x: x[0] / x[1] if x[1] else float("inf"), reverse=True
    ):
        if not cost:
            gains.append(gain)
        elif budget >= cost:
            budget -= cost
            gains.append(gain)
        else:
            gains.append(gain * budget / cost)
            break
    return min(1.0, fsum(gains))


def sequences(rows, clients):
    counts = Counter()
    for i in range(clients):
        part = rows[len(rows) * i // clients : len(rows) * (i + 1) // clients]
        counts.update((i, tuple(part[j : j + WINDOW])) for j in range(len(part) - WINDOW + 1))
    return counts


def audit(families, capped, proxy):
    negatives = {}
    positives = {}
    for fam, rows in families.items():
        if capped:
            selected = rows[:CAP]
            negatives[fam] = sequences(split_rows(selected)[2], 1)
            positives[fam] = sequences(selected, 1)
        else:
            negatives[fam] = sequences(rows[8 * len(rows) // 10 :], 3)
            positives[fam] = sequences(rows, 3)
    items = []
    errors = total = 0
    accuracy = []
    for held, unseen in positives.items():
        reference = "SamSam" if held == "Locky" else "Locky"
        familiar = Counter()
        for k, group in negatives.items():
            if k != held and (not proxy or k == reference):
                familiar.update(group)
        nu, nk = unseen.total(), familiar.total()
        conflicts = (unseen & familiar).total()
        errors += conflicts
        total += nu + nk
        accuracy.append(1 - conflicts / (nu + nk))
        items.extend(
            (n / (nu * len(families)), familiar[key] / (nk * len(families)))
            for key, n in unseen.items()
        )
    return dict(
        decisions=total,
        minimum_errors=errors,
        macro_accuracy_upper=fsum(accuracy) / len(accuracy),
        macro_recall_upper_at_5pct=fractional_bound(items, 0.05),
        macro_recall_upper_at_1pct=fractional_bound(items, 0.01),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    frame = project_csv(args.source)
    validated_bytes(frame, yaml.safe_load(TEMPLATE.read_text()))
    # Exact equality before floating point transforms is sufficient. Rounding,
    # imputation and feature deletion can create further ties.
    ids = {}
    families = {}
    for f, rows in frame.groupby("Family", sort=True):
        families[f] = [
            ids.setdefault(row, len(ids))
            for row in rows.drop(columns="Family").itertuples(index=False, name=None)
        ]
    out = {
        a + "_" + b: audit(families, capped, proxy)
        for a, capped in (("capped", True), ("full", False))
        for b, proxy in (("proxy", True), ("known", False))
    }
    save(args.output, out)
    print(out)


if __name__ == "__main__":
    main()
