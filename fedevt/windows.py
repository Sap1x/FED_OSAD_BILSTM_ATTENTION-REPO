"""Split raw row ranges, then generate stride-one windows from bounded disk reads."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .config import digest, read, save
from .model import WINDOW


@dataclass(frozen=True)
class Span:
    file: str
    family: str
    start: int
    stop: int

    @property
    def windows(self):
        return max(0, self.stop - self.start - WINDOW + 1)


def split(manifest, reference, holdout):
    parts = {k: [] for k in ("train", "norm", "tail", "attack_tail", "test", "unknown")}
    for s in manifest["segments"]:
        n, f = s["rows"], s["family"]
        train, mid, end = 7 * n // 10, 75 * n // 100, 8 * n // 10

        def add(key, a, b, file=s["file"], family=f):
            if a < b:
                parts[key].append(Span(file, family, a, b))

        if f == holdout:
            add("unknown", 0, n)
            continue
        add("train", 0, train)
        if f == reference:
            add("norm", train, mid)
            add("tail", mid, end)
        else:
            add("attack_tail", mid, end)
        add("test", end, n)
    return parts


def partition(parts, cfg, site):
    """Split each existing row interval into disjoint contiguous virtual sites.

    Only training attack volumes are Dirichlet-skewed. The split uses neither test
    counts nor window values to determine the training fractions.
    """
    total = cfg.simulated_clients
    idx = sorted(cfg.sites).index(site)
    sliced = {k: [] for k in parts}
    for role, spans in parts.items():
        for span in spans:
            n = span.stop - span.start
            if role == "train" and span.family != cfg.reference and n >= WINDOW * total:
                # Ensure one valid training window per client before assigning the remainder.
                seed = int(digest([cfg.seed, span.family, span.file])[:16], 16)
                rng = np.random.default_rng(seed)
                weights = rng.dirichlet(np.full(total, cfg.dirichlet_alpha))
                sizes = WINDOW + rng.multinomial(n - WINDOW * total, weights)
                a, b = int(sizes[:idx].sum()), int(sizes[: idx + 1].sum())
            else:
                a, b = n * idx // total, n * (idx + 1) // total
            if a < b:
                sliced[role].append(Span(span.file, span.family, span.start + a, span.start + b))
    return sliced


def rows(path, width, start, count):
    x = np.fromfile(path, dtype="<f4", count=width * count, offset=start * width * 4)
    if len(x) != width * count:
        raise ValueError(f"Short read from {path}")
    return x.reshape(count, width)


def scaler(cfg, site, spans):
    """Parallel variance merge. No held-out, calibration, or test rows enter the fit."""
    n = np.zeros(cfg.width, dtype=np.int64)
    mean = np.zeros(cfg.width)
    m2 = np.zeros(cfg.width)
    total = 0
    for s in spans:
        for a in range(s.start, s.stop, cfg.chunk_rows):
            x = rows(
                cfg.cache(site) / s.file, cfg.width, a, min(cfg.chunk_rows, s.stop - a)
            ).astype("f8")
            valid = np.isfinite(x)
            k = valid.sum(0)
            local = np.where(valid, x, 0).sum(0) / np.maximum(k, 1)
            diff = local - mean
            joined = np.maximum(1, n + k)
            m2 += np.square(np.where(valid, x - local, 0)).sum(0) + diff**2 * n * k / joined
            mean += diff * k / joined
            n += k
            total += len(x)
    if not total or np.any(n == 0) or np.any((total - n) > cfg.max_missing * total):
        raise ValueError(f"{site}: missing or invalid training features exceed max_missing")
    scale = np.sqrt(m2 / n)
    scale[scale < 1e-8] = 1
    return dict(mean=mean.tolist(), std=scale.tolist(), train_rows=total, observed=n.tolist())


def normalize(x, stats):
    x = (x.astype("f8") - np.asarray(stats["mean"])) / np.asarray(stats["std"])
    x[np.isnan(x)] = 0.0
    # Avoid infinite squared errors from corrupted values or degenerate scales.
    if not np.isfinite(x).all() or np.abs(x).max(initial=0) > 1e12:
        raise ValueError("Implausible standardized feature. Check units and extreme values.")
    return x.astype("f4")


class Dataset:
    def __init__(self, cfg, site, holdout):
        self.cfg, self.site, self.holdout = cfg, site, holdout
        self.directory = cfg.cache(site)
        self.manifest = read(self.directory / "manifest.json")
        self.parts = split(self.manifest, cfg.reference, holdout)
        if cfg.simulated_clients:
            self.parts = partition(self.parts, cfg, site)
        self.counts = {}
        for name, spans in self.parts.items():
            counts = Counter()
            for s in spans:
                counts[s.family] += s.windows
            self.counts[name] = dict(counts)
        known = {k for k, n in self.counts["train"].items() if n}
        if cfg.reference not in known or len(known) < 2:
            raise ValueError(f"{site}: need reference and at least one known attack after LOFO")
        self.labels = [cfg.reference, *sorted(known - {cfg.reference})]
        if any(n and family not in known for family, n in self.counts["test"].items()):
            raise ValueError("Test class lacks local training windows")
        for key in ("norm", "tail", "test"):
            minimum = 100 if key == "tail" else 2
            if self.counts[key].get(cfg.reference, 0) < minimum:
                raise ValueError(f"{site}: need at least {minimum} reference {key} windows")
        self.identity = digest(
            [
                self.manifest["hashes"],
                self.manifest["segments"],
                self.labels,
                cfg.reference,
                holdout,
                cfg.schema,
                site,
                [asdict(s) for s in self.parts["train"]],
            ]
        )
        stat_path = self.directory / ("scaler-" + self.identity[:16] + ".json")
        if not stat_path.exists():
            save(stat_path, scaler(cfg, site, self.parts["train"]))
        self.stats = read(stat_path)
        self.stats_hash = digest(self.stats)
        self.identity = digest([self.identity, self.stats_hash])

    def audit(self):
        return dict(
            identity=self.identity,
            labels=self.labels,
            windows=self.counts,
            spans={k: [asdict(s) for s in v] for k, v in self.parts.items()},
            scaler=self.stats,
        )

    def blocks(self, part, seed=None):
        cfg = self.cfg
        mapping = {s: i for i, s in enumerate(self.labels)}
        blocks = [
            (s.file, mapping.get(s.family, -1), s.start + i, min(cfg.block_windows, s.windows - i))
            for s in self.parts[part]
            for i in range(0, s.windows, cfg.block_windows)
        ]
        if seed is not None:
            np.random.default_rng(seed).shuffle(blocks)
        return blocks

    def batches(self, part, device, seed=None):
        cfg = self.cfg
        train = part == "train"
        if train and seed is None:
            raise ValueError("Training requires a shuffle seed")
        blocks = self.blocks(part, seed if train else None)
        rng = np.random.default_rng(seed)
        limit = cfg.max_train_windows if train else 0
        group = 4 if train else 1
        done = 0
        for offset in range(0, len(blocks), group):
            xs, ys = [], []
            for file, label, start, count in blocks[offset : offset + group]:
                if limit:
                    count = min(count, limit - done)
                if not count:
                    break
                x = rows(self.directory / file, cfg.width, start, count + WINDOW - 1)
                xs.append(normalize(x, self.stats))
                ys.append(np.full(count, label, dtype=np.int64))
                done += count
            if not xs:
                break
            # Build a view per block. A batch cannot bridge two label streams.
            views = [torch.from_numpy(x).unfold(0, WINDOW, 1).transpose(1, 2) for x in xs]
            if train:
                # Bounded buffer, independent of the total number of windows.
                windows = torch.cat(views)
                y = torch.from_numpy(np.concatenate(ys))
                order = torch.from_numpy(rng.permutation(len(y)))
                for idx in order.split(cfg.batch_size):
                    yield windows.index_select(0, idx).to(device), y.index_select(0, idx).to(device)
            else:
                for x, y in zip(views, ys, strict=True):
                    for j in range(0, len(y), cfg.batch_size):
                        a = slice(j, j + cfg.batch_size)
                        yield x[a].contiguous().to(device), torch.from_numpy(y[a]).to(device)
            if limit and done >= limit:
                break
