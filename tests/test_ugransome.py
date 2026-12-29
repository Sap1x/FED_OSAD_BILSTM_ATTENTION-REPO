"""Small fixtures for the published cohort runner. No traffic records are required."""

import pytest
import yaml

from fedevt.config import Config
from scripts.run_ugransome import (
    TEMPLATE,
    conflict_counts,
    immutable,
    plans,
    project_csv,
    validated_bytes,
)


def test_reference_rotation_and_all_holdouts(tmp_path):
    config = {}
    for name, plan in plans(yaml.safe_load(TEMPLATE.read_text())).items():
        file = tmp_path / f"{name}.yaml"
        file.write_text(yaml.safe_dump(plan, sort_keys=False))
        cfg = Config(file)
        assert cfg.width == 18
        assert cfg.simulated_clients == 3 and cfg.rounds == 10
        assert cfg.max_train_windows == 0 and cfg.reference_kind == "proxy"
        assert cfg.reference not in cfg.holdouts
        config[name] = cfg
    standard, alternate = config["regular"], config["alternate"]
    assert standard.schema == alternate.schema
    assert len(standard.holdouts) == 16 and standard.reference == "locky"
    assert alternate.holdouts == ["locky"] and alternate.reference == "samsam"
    assert "samsam" in standard.holdouts and "wannacry" in standard.holdouts


def test_only_the_seven_fields_and_label_survive(tmp_path):
    raw = tmp_path / "source.csv"
    raw.write_text(
        "Time,Protcol,Flag,Family,Clusters,BTC,USD,Netflow_Bytes,Prediction,Threats,Port,IPaddress\n"
        "7,TCP,R,Globe,1,2,3,4,S,unknown,0,unused\n"
    )
    data = project_csv(raw)
    assert list(data) == [
        "Duration",
        "Clusters",
        "BTC",
        "USD",
        "Netflow_Bytes",
        "Protocol",
        "Flag",
        "Family",
    ]
    assert list(data.iloc[0]) == ["7", "1", "2", "3", "4", "TCP", "R", "Globe"]
    with pytest.raises(ValueError, match="149,043"):
        validated_bytes(data, yaml.safe_load(TEMPLATE.read_text()))


def test_bound_counts_frequency_not_just_unique_values():
    assert conflict_counts(["X", "X", "X", "Y", "Z"], ["X", "X", "Y", "Y", "V"]) == 3
    assert conflict_counts(["X"], ["Y"]) == 0


def test_protect_existing_preparation_and_preserve_timestamp(tmp_path):
    target = tmp_path / "test" / "flows.csv"
    immutable(target, b"version 1")
    version = target.stat().st_mtime_ns
    immutable(target, b"version 1")
    assert target.stat().st_mtime_ns == version
    with pytest.raises(ValueError, match="Refusing"):
        immutable(target, b"version 2")
    assert target.read_bytes() == b"version 1"
