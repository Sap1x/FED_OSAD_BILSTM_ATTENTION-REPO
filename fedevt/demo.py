"""Generate correlated numerical telemetry only. No network activity or packet generation."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def make_demo(out, reference_rows=8000):
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    if any((root / item).exists() for item in ("experiment.yaml", "data", "later.csv")):
        raise FileExistsError("Demo directory already contains data or a config")
    sites = {}
    numeric = ["Duration", "Bytes", "Packets"] + [f"Signal_{j}" for j in range(11)]
    for i in range(3):
        site = f"lab{i + 1}"
        rng = np.random.default_rng(640 + i)
        folder = root / "data" / site
        folder.mkdir(parents=True)
        sites[site] = f"data/{site}/*.csv"
        frames = []
        for j, (label, n) in enumerate(
            [
                ("BENIGN", reference_rows),
                ("known_a", 1000 + 500 * i),
                ("known_b", 1850 - 600 * i),
                ("withheld", 800 + 100 * i),
            ]
        ):
            v = rng.normal(size=(n, len(numeric)))
            v[1:] += 0.5 * v[:-1]
            v += 0.13 * i
            if j:
                v[:, 2 * j : 2 * j + 4] += 1.6 + 0.3 * j
            v[:, :3] = np.expm1(np.maximum(0, 3 + 0.6 * v[:, :3]))
            f = pd.DataFrame(v, columns=numeric)
            f["Protocol"] = rng.choice(
                ["tcp", "udp", "icmp"], n, p=[0.7 - 0.15 * i, 0.2 + 0.15 * i, 0.1]
            )
            f["Label"] = label
            f["Source IP"] = "redacted"
            f["Destination Port"] = 9000 + j
            f["Sequence"] = rng.uniform(0, 1, n)
            frames.append(f)
        df = pd.concat(frames).sort_values("Sequence", kind="stable").reset_index(drop=True)
        df["Sequence"] = np.arange(len(df))
        df.loc[10, "Bytes"] = np.inf
        middle = len(df) // 2
        df.iloc[:middle].to_csv(folder / "part-1.csv", index=False, float_format="%.6f")
        df.iloc[middle:].to_csv(folder / "part-2.csv", index=False, float_format="%.6f")
    # A separate later capture has alternating episodes and never matches a site glob.
    rng = np.random.default_rng(2027)
    replay = []
    for label, n, shift in [
        ("BENIGN", 450, 0),
        ("known_a", 150, 1),
        ("BENIGN", 220, 0),
        ("withheld", 170, 3),
        ("known_b", 200, 2),
        ("withheld", 110, 3),
        ("BENIGN", 300, 0),
    ]:
        rows = rng.normal(size=(n, len(numeric)))
        rows[1:] += 0.5 * rows[:-1]
        if shift:
            rows[:, 2 * shift : 2 * shift + 4] += 1.6 + 0.3 * shift
        rows[:, :3] = np.expm1(np.maximum(0, 3 + 0.6 * rows[:, :3]))
        frame = pd.DataFrame(rows, columns=numeric)
        frame["Protocol"] = rng.choice(["tcp", "udp", "icmp"], n, p=[0.7, 0.2, 0.1])
        frame["Label"] = label
        replay.append(frame)
    later = pd.concat(replay, ignore_index=True)
    later["Sequence"] = np.arange(len(later)) + reference_rows + 10000
    later.to_csv(root / "later.csv", index=False, float_format="%.6f")
    cfg = dict(
        name="synthetic",
        sites=sites,
        label="Label",
        reference="BENIGN",
        holdouts=["withheld"],
        order="Sequence",
        timestamp_format="numeric",
        capture="continuous",
        numeric=numeric,
        log1p=numeric[:3],
        categorical={"Protocol": ["tcp", "udp", "icmp"]},
        rounds=2,
        seed=42,
        chunk_rows=733,
        block_windows=512,
        batch_size=128,
        share_tail=True,
        threads=2,
        device="cpu",
    )
    path = root / "experiment.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path
