"""One pass over selected flow columns. Store each transformed row once per site."""

from __future__ import annotations

import csv
import glob
import gzip
import hashlib
import re
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import norm, read, save


def natural(path):
    return [int(t) if t.isdigit() else t.casefold() for t in re.split(r"(\d+)", str(path))]


def files(pattern):
    paths = sorted(
        [
            Path(x).resolve()
            for x in glob.glob(str(pattern), recursive=True)
            if Path(x).is_file() and x.lower().endswith((".csv", ".csv.gz", ".parquet"))
        ],
        key=natural,
    )
    if not paths:
        raise ValueError(f"No CSV, CSV.gz or Parquet shards matched {pattern}")
    return paths


def header(path):
    if path.suffix.lower() == ".parquet":
        names = pq.ParquetFile(path).schema_arrow.names
    else:
        op = gzip.open if path.suffix.lower() == ".gz" else open
        with op(path, "rt", encoding="utf-8-sig", newline="") as f:
            names = next(csv.reader(f))
    if len(set(map(norm, names))) != len(names):
        raise ValueError(f"Ambiguous duplicate headers in {path.name}. Rename them before mapping.")
    return {norm(x): x for x in names}


def frames(path, names, chunk):
    keys = header(path)
    missing = [n for n in names if norm(n) not in keys]
    if missing:
        raise ValueError(f"{path.name} lacks {missing}. Run inspect and review the mapping.")
    real = [keys[norm(n)] for n in names]
    if path.suffix.lower() == ".parquet":
        batches = (
            b.to_pandas()
            for b in pq.ParquetFile(path).iter_batches(
                columns=real, batch_size=chunk, use_threads=False
            )
        )
    else:
        batches = pd.read_csv(
            path,
            usecols=real,
            chunksize=chunk,
            encoding="utf-8-sig",
            keep_default_na=False,
            dtype=str,
            on_bad_lines="error",
            index_col=False,
        )
    for frame in batches:
        yield frame.loc[:, real].set_axis(names, axis=1)


def strings(series):
    return (
        series.astype("string")
        .fillna("")
        .str.strip()
        .str.casefold()
        .str.replace(r"\s+", " ", regex=True)
    )


def inspect(pattern, label=None):
    paths = files(pattern)
    schemas = {}
    counts = Counter()
    for p in paths:
        cols = list(header(p).values())
        schemas.setdefault(tuple(cols), 0)
        schemas[tuple(cols)] += 1
        if label:
            for frame in frames(p, [label], 50000):
                counts.update(
                    {str(k): int(v) for k, v in strings(frame[label]).value_counts().items()}
                )
                if len(counts) > 10000:
                    raise ValueError("Label cardinality >10,000. Check for an identifier column.")
    return {
        "files": len(paths),
        "input_bytes": sum(p.stat().st_size for p in paths),
        "schemas": [{"columns": list(k), "files": n} for k, n in schemas.items()],
        "rows": sum(counts.values()) if label else None,
        "label_counts": dict(counts),
    }


def convert(cfg, frame):
    """Only protocol-approved vocabulary is expanded. Invalid numeric values stay missing."""
    x = np.zeros((len(frame), cfg.width), dtype="<f4")
    for j, name in enumerate(cfg.numeric):
        values = pd.to_numeric(frame[name], errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan, copy=True
        )
        values[~np.isfinite(values)] = np.nan
        if name in cfg.log1p:
            values[values < 0] = np.nan
            np.log1p(values, out=values)
        values[np.abs(values) > np.finfo("f4").max] = np.nan
        x[:, j] = values
    j = len(cfg.numeric)
    for col, levels in cfg.vocab.items():
        ids = pd.Categorical(strings(frame[col]), categories=levels).codes.astype(np.int64)
        ids[ids < 0] = len(levels)
        x[np.arange(len(frame)), j + ids] = 1
        j += len(levels) + 1
    return x


def stream(cfg, path, labeled=True):
    names = [*cfg.numeric, *cfg.vocab]
    if labeled:
        names.append(cfg.label)
    if cfg.order != "input":
        names.append(cfg.order)
    last = None
    for frame in frames(path, names, cfg.chunk_rows):
        if frame.empty:
            continue
        first = end = None
        if cfg.order != "input":
            if cfg.timestamp_format == "numeric":
                t = pd.to_numeric(frame[cfg.order], errors="raise")
            else:
                t = (
                    pd.to_datetime(
                        frame[cfg.order], format=cfg.timestamp_format, utc=True, errors="raise"
                    )
                    .astype("datetime64[ns, UTC]")
                    .astype("int64")
                )
                if (t == np.iinfo("i8").min).any():
                    raise ValueError("Missing event time")
            if (
                not np.isfinite(t).all()
                or not t.is_monotonic_increasing
                or (last is not None and t.iloc[0] < last)
            ):
                raise ValueError(
                    f"Unordered times in {path.name}. Stable-sort by event time before ingestion."
                )
            first, end = t.iloc[0], t.iloc[-1]
            last = end
        labels = None
        if labeled:
            labels = strings(frame[cfg.label]).replace(cfg.label_aliases)
            if labels.isin(["", "nan", "none", "null", "na", "n/a"]).any():
                raise ValueError("Missing label. Quarantine or label the affected capture first.")
        yield convert(cfg, frame), labels, first, end


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(paths):
    return [[str(p), p.stat().st_size, p.stat().st_mtime_ns] for p in paths]


def prepare(cfg, site):
    dest = cfg.cache(site)
    paths = files(cfg.path.parent / cfg.sites[site])
    sources = signature(paths)
    if (dest / "manifest.json").exists():
        info = read(dest / "manifest.json")
        if info["sources"] != sources or info["schema"] != cfg.schema:
            raise ValueError(f"Inputs changed at {site}. Use a new --work directory.")
        for s in info["segments"]:
            if (dest / s["file"]).stat().st_size != 4 * cfg.width * s["rows"]:
                raise ValueError("Truncated cache")
        return info
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        stage = Path(folder)
        segments = {}
        labels_seen = set()
        missing = np.zeros(cfg.width, dtype=np.int64)
        unseen = Counter()
        checksums = set()
        last = None
        rows = 0
        for capture, path in enumerate(paths):
            checksum = file_hash(path)
            if checksum in checksums:
                raise ValueError(f"Duplicate input shard at {site}: {path.name}")
            checksums.add(checksum)
            if cfg.capture == "per_file":
                last = None
            for x, labels, first, end in stream(cfg, path):
                if last is not None and first < last:
                    raise ValueError(
                        "Time reversal across shards. Verify order or use independent per_file captures."
                    )
                last = end
                rows += len(x)
                missing += np.isnan(x).sum(axis=0)
                j = len(cfg.numeric)
                for col, levels in cfg.vocab.items():
                    j += len(levels) + 1
                    unseen[col] += int(x[:, j - 1].sum())
                groups = labels.groupby(labels, sort=False).indices
                labels_seen.update(groups)
                if len(labels_seen) > 1000:
                    raise ValueError("Too many family labels. Verify label column.")
                for family, indices in groups.items():
                    key = (capture if cfg.capture == "per_file" else 0, str(family))
                    if key not in segments:
                        segments[key] = dict(
                            family=str(family),
                            file=f"{len(segments):06}.bin",
                            rows=0,
                            capture=key[0],
                        )
                    part = segments[key]
                    with (stage / part["file"]).open("ab") as f:
                        x[indices].tofile(f)
                    part["rows"] += len(indices)
        if rows == 0 or sources != signature(paths):
            raise ValueError("Empty site or source file changed during ingestion")
        info = dict(
            schema=cfg.schema,
            site=site,
            sources=sources,
            hashes=sorted(checksums),
            rows=rows,
            width=cfg.width,
            cache_bytes=rows * cfg.width * 4,
            invalid_numeric=dict(
                zip(cfg.numeric, missing[: len(cfg.numeric)].tolist(), strict=True)
            ),
            unknown_categories=dict(unseen),
            segments=list(segments.values()),
        )
        save(stage / "manifest.json", info)
        stage.rename(dest)
    return info


def audit_sites(manifests):
    seen = set()
    for info in manifests:
        if seen.intersection(info["hashes"]):
            raise ValueError("Identical raw shard assigned to multiple sites")
        seen.update(info["hashes"])
    return sum(m["rows"] for m in manifests)
