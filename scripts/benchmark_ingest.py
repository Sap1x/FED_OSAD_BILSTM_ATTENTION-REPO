"""Generate and process one large, synthetic CSV shard. Run after installing the package."""

import argparse
import json
import platform
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fedevt.config import Config
from fedevt.ingest import prepare
from fedevt.windows import Dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path, help="a new, empty directory")
    parser.add_argument("--rows", type=int, default=2_000_000)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    path = a.out / "flows.csv"
    rng = np.random.default_rng(42)
    names = [f"Metric_{j}" for j in range(14)]
    for start in range(0, a.rows, 50000):
        n = min(50000, a.rows - start)
        frame = pd.DataFrame(rng.integers(0, 1000000, size=(n, 14)), columns=names)
        frame["Protocol"] = rng.choice(["tcp", "udp"], n)
        frame["Label"] = rng.choice(["benign", "known", "held"], n, p=[0.8, 0.12, 0.08])
        frame["Sequence"] = np.arange(start, start + n)
        frame.to_csv(path, mode="a", index=False, header=start == 0)
    cfgfile = a.out / "benchmark.yaml"
    cfgfile.write_text(
        yaml.safe_dump(
            dict(
                name="benchmark",
                sites={"single": path.name},
                label="Label",
                numeric=names,
                categorical={"Protocol": ["tcp", "udp", "icmp"]},
                log1p=names,
                reference="benign",
                holdouts=["held"],
                aggregation="local",
                order="Sequence",
                timestamp_format="numeric",
                capture="continuous",
                chunk_rows=50000,
            )
        )
    )
    cfg = Config(cfgfile)
    start = time.monotonic()
    manifest = prepare(cfg, "single")
    if manifest["rows"] != a.rows:
        raise RuntimeError("Raw record count mismatch")
    ingested = time.monotonic()
    data = Dataset(cfg, "single", "held")
    expected = sum(data.counts["train"].values())
    scaled = time.monotonic()
    seen = sum(len(y) for _, y in data.batches("train", "cpu", 42))
    if seen != expected:
        raise RuntimeError(f"Window count mismatch: {seen} versus {expected}")
    elapsed = time.monotonic() - scaled
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            dict(
                rows=a.rows,
                input_bytes=path.stat().st_size,
                cache_bytes=manifest["cache_bytes"],
                train_windows=seen,
                ingest_seconds=ingested - start,
                scaling_seconds=scaled - ingested,
                train_window_iteration_seconds=elapsed,
                process_peak_mib=rss / (1024**2 if platform.system() == "Darwin" else 1024),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
