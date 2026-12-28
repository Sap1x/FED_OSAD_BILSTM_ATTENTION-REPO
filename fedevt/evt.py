"""Client-side PWM-GPD calibration and optional leave-one-site-out tail sharing."""

from __future__ import annotations

import math

import numpy as np

TARGETS = {"1%": 0.01, "5%": 0.05}


def cutoff(u, shape, scale, q, p):
    if not (0 < p < q <= 1 and scale > 0 and all(map(math.isfinite, (u, shape, scale, q)))):
        raise ValueError("Invalid tail or target")
    log_ratio = math.log(q / p)
    return u + scale * (log_ratio if abs(shape) < 1e-8 else math.expm1(shape * log_ratio) / shape)


def fit_pwm(excess):
    e = np.sort(np.asarray(excess, dtype=float))
    n = len(e)
    if n < 2 or not np.isfinite(e).all() or e[0] <= 0 or e[0] == e[-1]:
        raise ValueError("degenerate excesses")
    m0 = float(e.mean())
    m1 = float(np.mean(e * np.linspace(1, 0, n)))
    denom = m0 - 2 * m1
    if denom <= np.finfo(float).eps * m0:
        raise ValueError("unstable PWM denominator")
    shape, scale = 2 - m0 / denom, 2 * m0 * m1 / denom
    if not (math.isfinite(scale) and math.isfinite(shape) and scale > 0 and shape < 1):
        raise ValueError("invalid PWM parameters")
    if 1 + shape * e[-1] / scale <= 0:
        raise ValueError("sample outside fitted GPD support")
    return shape, scale


def fuse(raw, normalizer):
    z = (np.asarray(raw, dtype=float) - normalizer["mean"]) / normalizer["std"]
    result = 0.70 * z[:, 0] + 0.30 * z[:, 1]
    if not np.isfinite(result).all():
        raise ValueError("Non-finite fused scores")
    return result


def calibrate(scores, min_excess=30):
    scores = np.asarray(scores, dtype=float)
    if len(scores) < 100 or not np.isfinite(scores).all() or np.ptp(scores) == 0:
        raise ValueError("Need at least 100 finite, nonconstant calibration scores")
    u = float(np.quantile(scores, 0.9))
    excess = scores[scores > u] - u
    q = len(excess) / len(scores)
    empir = {k: float(np.quantile(scores, 1 - p, method="higher")) for k, p in TARGETS.items()}
    result = dict(
        n=len(scores),
        m=len(excess),
        u=u,
        q=q,
        ties=int((scores == u).sum()),
        empirical=empir,
        local=empir.copy(),
        fallback=None,
    )
    try:
        if len(excess) < min_excess or q <= max(TARGETS.values()):
            raise ValueError("thin or tied tail")
        shape, scale = fit_pwm(excess)
        local = {k: cutoff(u, shape, scale, q, p) for k, p in TARGETS.items()}
        if not all(map(math.isfinite, local.values())):
            raise ValueError("non-finite cutoff")
        result.update(shape=shape, scale=scale, local=local)
    except (ValueError, OverflowError) as exc:
        result["fallback"] = str(exc)
    return result


def release(fit):
    """Only dimensionless distances and the tail sample count leave a participating site."""
    if fit["fallback"]:
        return {"m": 0, "r": {}}
    return {"m": fit["m"], "r": {k: (v - fit["u"]) / fit["scale"] for k, v in fit["local"].items()}}


def blend(fit, peers, prior):
    if fit["fallback"]:
        return fit["local"], "local fallback"
    if len(peers) < 2 or any(not x["m"] for x in peers):
        return fit["local"], "need two valid peer fits and no failed peers"
    out = {}
    w = fit["m"] / (fit["m"] + prior)
    local = release(fit)
    for k in TARGETS:
        r = sum(x["m"] * x["r"][k] for x in peers) / sum(x["m"] for x in peers)
        distance = w * local["r"][k] + (1 - w) * r
        if not math.isfinite(distance) or distance <= 0 or 1 + fit["shape"] * distance <= 0:
            return fit["local"], "invalid blended support"
        out[k] = fit["u"] + fit["scale"] * distance
    if out["1%"] < out["5%"]:
        return fit["local"], "unordered cutoffs"
    return out, None


class Reservoir:
    """Bounded uniform sample by independent random priority, for calibration only."""

    def __init__(self, capacity, seed):
        self.rng = np.random.default_rng(seed)
        self.capacity = capacity
        self.seen = 0
        self._chunks = []

    def add(self, scores):
        x = np.asarray(scores)
        self.seen += len(x)
        self._chunks.append(np.column_stack((self.rng.random(len(x)), x)))
        if self.seen >= getattr(self, "_next", 2 * self.capacity):
            self._compact()
            self._next = self.seen + self.capacity

    def _compact(self):
        data = np.concatenate(self._chunks)
        if len(data) > self.capacity:
            data = data[np.argpartition(data[:, 0], self.capacity - 1)[: self.capacity]]
        self._chunks = [data]

    def values(self):
        self._compact()
        return self._chunks[0][:, 1:]
