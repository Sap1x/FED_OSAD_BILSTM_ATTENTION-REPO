"""Fixed operating rules for the capped experiment. Test scores enter counts only.

The optional bank is private. This is a single-owner offline evaluator, not a
claim about private distributed nearest-neighbour search.
"""

from __future__ import annotations

from math import sqrt

import numpy as np
import torch

from .config import save
from .evaluation import metrics
from .evt import TARGETS, calibrate, fuse
from .matched import CLIENTS, VERSION, prepare_fold, restore
from .model import WINDOW

RULES = ("dual", "embedding", "memory", "context")
BENCHMARK = 0.8474


def context(x):
    # Mean protocol, flag indicators and standardized log USD in the same window.
    return torch.cat((x[:, :, 5:].mean(1), x[:, :, 3:4].mean(1)), dim=1)


@torch.inference_mode()
def features(net, x):
    def extract(a):
        z, rec, logits = net(a)
        error = a - rec
        raw = torch.stack((error.square().mean((1, 2)), 1 - logits.softmax(1).amax(1)), dim=1)
        return z, error.mean(1), context(a), raw, logits.argmax(1)

    return tuple(torch.cat(cols) for cols in zip(*(extract(a) for a in x.split(256)), strict=True))


def purge(lengths):
    """Exclude a query and every reference neighbour sharing at least one raw row."""
    parts = []
    for n in lengths:
        idx = torch.arange(n)
        parts.append((idx[:, None] - idx[None, :]).abs() < WINDOW)
    return torch.block_diag(*parts)


def compact_context(x):
    # Identical contexts can contribute once with multiplicity.
    values, counts = np.unique(context(x).numpy(), axis=0, return_counts=True)
    return torch.from_numpy(values), torch.tensor(counts / len(x), dtype=torch.float32)


def kernel(d):
    return (-0.5 * (d / 0.25).square()).exp()


@torch.inference_mode()
def neighbourhood(query, bank, other, mask=None):
    """Mean of the three shortest distances, computed in bounded batches."""
    z, residual, ctx = query[:3]
    bz, br, bc = bank[:3]
    oc, weight = other
    outputs = []
    for i in range(0, len(z), 256):
        sl = slice(i, i + 256)
        latent = torch.cdist(z[sl], bz) / sqrt(z.shape[1])
        err = torch.cdist(residual[sl], br) / sqrt(residual.shape[1])
        match = kernel(torch.cdist(ctx[sl], bc))
        if mask is None:
            support = match.mean(1)
        else:
            latent.masked_fill_(mask[sl], float("inf"))
            match.masked_fill_(mask[sl], 0.0)
            support = match.sum(1) / (~mask[sl]).sum(1)
        background = kernel(torch.cdist(ctx[sl], oc)) @ weight
        adjustment = ((background + 0.01) / (support + 0.01)).pow(0.25)
        pure = latent.topk(3, largest=False).values.mean(1)
        joint = (0.70 * latent + 0.30 * err).topk(3, largest=False).values.mean(1)
        outputs.append(torch.stack([pure, joint, joint * adjustment], 1))
    out = torch.cat(outputs).numpy()
    if not np.isfinite(out).all():
        raise ValueError("Incomplete reference neighbourhood")
    return dict(zip(RULES[1:], out.T, strict=True))


def threshold(scores, extra=None):
    """Validation EVT, with a conservative training floor for the bank variants."""
    fit = calibrate(scores, min_excess=10)
    cut = fit["local"].copy()
    guard = None
    if extra is not None:
        guard = calibrate(extra)
        cut = {p: max(cut[p], guard["local"][p]) for p in TARGETS}
    return dict(validation=fit, guard=guard, cut=cut)


def fit_rules(net, sites, validation):
    """Only non-test sections may be passed here."""
    vx, vy = validation
    ref = [x[y == 0] for x, y in sites]
    other = compact_context(torch.cat([x[y != 0] for x, y in sites]))
    parts = [*ref, vx[vy == 0]]
    bank = features(net, torch.cat(parts))
    a = sum(map(len, ref))
    normals = bank[3][a:].numpy().astype(float)
    scaler = {"mean": normals.mean(0).tolist(), "std": normals.std(0).clip(min=1e-8).tolist()}
    val = fuse(normals, scaler)
    rules = {"dual": threshold(val)}
    mask = purge([len(x) for x in parts])
    bank_scores = neighbourhood(bank, bank, other, mask)
    for rule, scores in bank_scores.items():
        rules[rule] = threshold(scores[a:], scores[:a])
    # Known-mixture rules recalibrate to a different negative population.
    # Their reference component uses purged scores, never a self-match.
    nonref = features(net, vx[vy != 0])
    mixed = neighbourhood(nonref, bank, other)
    for rule in RULES:
        known = fuse(nonref[3].numpy(), scaler) if rule == "dual" else mixed[rule]
        proxy = val if rule == "dual" else bank_scores[rule][a:]
        rules[rule + "_mix"] = threshold(np.concatenate([proxy, known]))
    return dict(scaler=scaler, rules=rules), bank, other


def predictions(net, calibration, bank, other, x):
    q = features(net, x)
    scores = neighbourhood(q, bank, other)
    scores["dual"] = fuse(q[3].numpy(), calibration["scaler"])
    return scores, q[4]


def counts(scores, labels, cutoff):
    pos = labels == -1
    neg = labels == 0
    familiar = ~pos
    detected = scores > cutoff
    tp = int(detected[pos].sum())
    fn = int(pos.sum()) - tp

    def report(mask):
        fp = int(detected[mask].sum())
        return metrics(tp, fp, int(mask.sum()) - fp, fn)

    return {"proxy": report(neg), "known": report(familiar)}


def verify_chain(run):
    names = CLIENTS if run["mode"] == "federated" else ("central",)
    before = run["initial"][names[0]]
    if run["initial"] != dict.fromkeys(names, before):
        raise ValueError("Initial broadcast mismatch")
    for r, entry in enumerate(run["rounds"], 1):
        if (
            entry["round"] != r
            or before != entry["start"]
            or entry["receipts"] != dict.fromkeys(names, entry["end"])
            or set(entry["update_hashes"]) != set(names)
            or set(entry["samples"]) != set(names)
            or min(entry["samples"].values()) <= 0
        ):
            raise ValueError("Broken round chain")
        before = entry["end"]


def evaluate(data, h, mode, folder):
    net, run = restore(folder, h, mode)
    verify_chain(run)
    fold = prepare_fold(data, h)
    if run["stats"] != fold.stats or run["classes"] != fold.classes:
        raise ValueError("Fold does not match checkpoint")
    calibration, bank, other = fit_rules(net, fold.sites, fold.validation)
    save(folder / "thresholds.json", calibration)
    # The detector and every threshold are now fixed.
    x, y = fold.familiar
    scores, pred = predictions(net, calibration, bank, other, torch.cat([x, fold.unseen]))
    labels = np.concatenate([y.numpy(), np.full(len(fold.unseen), -1)])
    result = {}
    for rule, settings in calibration["rules"].items():
        values = scores[rule.removesuffix("_mix")]
        result[rule] = {p: counts(values, labels, cut) for p, cut in settings["cut"].items()}
    return dict(
        reference=fold.classes[0],
        closed_correct=int((pred[: len(y)] == y).sum()),
        closed_total=len(y),
        results=result,
        fallback={
            rule: {k: v["fallback"] for k, v in settings.items() if k != "cut" and v}
            for rule, settings in calibration["rules"].items()
        },
    )


def aggregate(rows):
    fields = ("recall", "observed_far", "accuracy", "balanced_accuracy")
    macro = {k: float(np.mean([r[k] for r in rows])) for k in fields}
    pooled = metrics(*(sum(r[k] for r in rows) for k in ("tp", "fp", "tn", "fn")))
    return {"macro": macro, "pooled": pooled}


def summary(folds):
    out = {}
    for rule in next(iter(folds.values()))["results"]:
        out[rule] = {}
        for p in TARGETS:
            out[rule][p] = {}
            for scope in ("proxy", "known"):
                rows = [r["results"][rule][p][scope] for r in folds.values()]
                unit = aggregate(rows)
                fixed = [
                    r["results"][rule][p][scope]
                    for r in folds.values()
                    if r["reference"] == "Locky"
                ]
                unit["locky_reference_macro"] = aggregate(fixed)["macro"] if fixed else None
                out[rule][p][scope] = unit
    return out


def study(data, names, modes, output):
    for mode in modes:
        folds = {}
        for h in names:
            folder = output / mode / h
            folds[h] = evaluate(data, h, mode, folder)
            print(f"Scored {mode}/{h}", flush=True)
        result = dict(protocol=VERSION, mode=mode, folds=folds, summary=summary(folds))
        name = "summary.json" if set(names) == set(data) else f"partial-{names[0]}.json"
        save(output / mode / name, result)
        for rule, levels in result["summary"].items():
            scope = "known" if rule.endswith("_mix") else "proxy"
            row = levels["5%"][scope]["macro"]
            print(
                mode,
                rule,
                scope,
                f"recall {row['recall']:.2%}, rejection {row['observed_far']:.2%}",
            )
