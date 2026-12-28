import shutil

import numpy as np
import pandas as pd
import pytest
import yaml

from fedevt.config import Config
from fedevt.ingest import audit_sites, convert, inspect, prepare, stream
from fedevt.windows import Dataset, normalize, split


def config(tmp_path, **options):
    raw = dict(
        name="fixture",
        sites={"a": "data/*"},
        aggregation="local",
        label="Kind",
        reference="normal",
        holdouts=["zero"],
        numeric=["Packets", "Volume"],
        categorical={"Proto": ["tcp", "udp"]},
        log1p=["Volume"],
        order="Time",
        timestamp_format="numeric",
        capture="continuous",
        chunk_rows=113,
        batch_size=87,
        block_windows=250,
    )
    path = tmp_path / "test.yaml"
    path.write_text(yaml.safe_dump({**raw, **options}))
    return Config(path)


def records():
    kind = np.repeat(["normal", "known", "zero"], [4000, 200, 100])
    return pd.DataFrame(
        {
            " Time ": np.arange(len(kind)),
            "PackETS": np.arange(len(kind), dtype=float),
            "Volume": 2.0,
            "Kind": kind,
            "Proto": "tcp",
            "Source IP": "canary",
        }
    )


@pytest.mark.parametrize(
    "bad",
    [
        "Label",
        "Port",
        "Dst Port",
        "Src IP",
        "Time",
        "Kind",
        "Prediction",
        "IPaddress",
        "SeddAddress",
        "Flow ID",
        "Family",
        "Timestamp",
        "Attack Type",
        "Unnamed: 0",
    ],
)
def test_feature_leakage_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        config(tmp_path, numeric=["Volume", bad])


def test_nonfinite_and_oov(tmp_path):
    cfg = config(tmp_path)
    frame = pd.DataFrame(
        {"Packets": [np.inf, "oops", 1], "Volume": [-1, 0, 2], "Proto": ["new", "Tcp", "  udp"]}
    )
    x = convert(cfg, frame)
    assert np.isnan(x[:2, 0]).all() and np.isnan(x[0, 1])
    assert x[:, 2:].tolist() == [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    assert np.isfinite(normalize(x, dict(mean=[1] * 5, std=[2] * 5))).all()


def test_heldout_and_validation_cannot_change_training_statistics(tmp_path):
    cfg = config(tmp_path)
    p = tmp_path / "data"
    p.mkdir()
    df = records()
    df.loc[2800:3999, "PackETS"] = 1e9
    df.loc[4200:, "PackETS"] = 1e11
    df.iloc[:1501].to_csv(p / "part2.csv.gz", index=False)
    df.iloc[1501:].to_parquet(p / "part10.parquet", index=False)
    info = inspect(str(p / "*"), "kind")
    assert info["rows"] == 4300 and info["label_counts"]["zero"] == 100
    manifest = prepare(cfg, "a")
    data = Dataset(cfg, "a", "zero")
    assert data.labels == ["normal", "known"]
    expected = np.r_[np.arange(2800), np.arange(4000, 4140)]
    assert data.stats["mean"][0] == pytest.approx(expected.mean())
    assert data.stats["std"][0] == pytest.approx(expected.std())
    assert data.counts["train"] == {"normal": 2791, "known": 131}
    assert data.counts["unknown"] == {"zero": 91}
    assert data.counts["tail"] == {"normal": 191}
    assert data.counts["norm"] == {"normal": 191}
    assert all("zero" not in v for k, v in data.counts.items() if k != "unknown")
    assert b"canary" not in (cfg.cache("a") / manifest["segments"][0]["file"]).read_bytes()
    windows = []
    for x, _y in data.batches("train", "cpu", 42):
        assert x.shape[1:] == (10, 5)
        raw = (x[:, :, 0].numpy() * data.stats["std"][0] + data.stats["mean"][0]).round()
        assert np.all(np.diff(raw, axis=1) == 1)
        windows.extend(raw[:, 0].tolist())
    assert sorted(windows) == list(range(2791)) + list(range(4000, 4131))
    assert all((y == -1).all() for _, y in data.batches("unknown", "cpu"))
    assert prepare(cfg, "a") == manifest


def test_independent_files_have_independent_windows(tmp_path):
    cfg = config(tmp_path, capture="per_file")
    p = tmp_path / "data"
    p.mkdir()
    df = records()
    df.to_csv(p / "1.csv", index=False)
    df["Volume"] = 4.0
    df.to_csv(p / "2.csv", index=False)
    manifest = prepare(cfg, "a")
    assert len(manifest["segments"]) == 6
    assert Dataset(cfg, "a", "zero").counts["unknown"] == {"zero": 182}
    with pytest.raises(ValueError, match="multiple sites"):
        audit_sites([manifest, manifest])
    (p / "2.csv").touch()
    with pytest.raises(ValueError, match="Inputs changed"):
        prepare(cfg, "a")


def test_missing_label_reversed_clock_and_duplicates(tmp_path):
    cfg = config(tmp_path)
    p = tmp_path / "data"
    p.mkdir()
    df = records()
    df.iloc[:5].to_csv(p / "a.csv", index=False)
    shutil.copyfile(p / "a.csv", p / "b.csv")
    with pytest.raises(ValueError, match="Duplicate input"):
        prepare(cfg, "a")
    df.iloc[1:11].to_csv(p / "b.csv", index=False)
    with pytest.raises(ValueError, match="reversal"):
        prepare(cfg, "a")
    assert not cfg.cache("a").exists()
    df.loc[20, "Kind"] = ""
    df.to_csv(p / "b.csv", index=False)
    with pytest.raises(ValueError, match="Missing label"):
        list(stream(cfg, p / "b.csv"))


def test_time_parser_and_aliases(tmp_path):
    cfg = config(tmp_path, timestamp_format="ISO8601", label_aliases={"X": "zero"})
    df = records().iloc[:3].copy()
    df[" Time "] = ["2026-01-01T01:00:00Z", "2026-01-01T02:00:00Z", "2026-01-01T03:00:00Z"]
    df["Kind"] = " X "
    path = tmp_path / "t.csv"
    df.to_csv(path, index=False)
    assert next(stream(cfg, path))[1].tolist() == ["zero"] * 3
    df.iloc[::-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="Unordered"):
        list(stream(cfg, path))


def test_no_overlap_or_use_of_short_sequences():
    spans = split(
        {
            "segments": [
                dict(file="a", family="normal", rows=200),
                dict(file="b", family="zero", rows=9),
            ]
        },
        "normal",
        "zero",
    )
    a = [spans[k][0] for k in ("train", "norm", "tail", "test")]
    assert [s.start for s in a] == [0, 140, 150, 160]
    assert [s.stop for s in a] == [140, 150, 160, 200]
    assert spans["unknown"][0].windows == 0
