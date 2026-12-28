import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from fedevt.cli import run
from fedevt.client import Client
from fedevt.config import Config, read
from fedevt.demo import make_demo
from fedevt.federation import Exchange, combine, read_packet, validate, write_packet
from fedevt.ingest import prepare
from fedevt.model import Encoder, LocalHeads, objective


def test_dimensions_attention_and_masked_reconstruction():
    torch.set_num_threads(1)
    torch.manual_seed(2)
    encoder = Encoder(18)
    heads = LocalHeads(18, 3)
    assert encoder.lstm.num_layers == 2 and encoder.lstm.bidirectional
    assert sum(p.numel() for p in encoder.parameters()) == 244881
    x = torch.randn(4, 10, 18)
    z, alpha = encoder(x)
    assert z.shape == (4, 80)
    assert alpha.shape == (4, 10)
    torch.testing.assert_close(alpha.sum(1), torch.ones(4))
    reconstructed, logits = heads(z)
    assert reconstructed.shape == x.shape
    reconstructed.retain_grad()
    loss = objective(x, torch.tensor([1, 0, 1, 2]), z, reconstructed, logits, heads.prototypes)
    loss.backward()
    assert torch.count_nonzero(reconstructed.grad[[0, 2, 3]]) == 0
    assert torch.count_nonzero(reconstructed.grad[1]) > 0
    assert torch.isfinite(heads.prototypes.grad).all()
    with pytest.raises(ValueError):
        encoder(x[:, :9])


def tensor(value):
    return {"weights": np.array([value], dtype="f4")}


def test_weighted_and_trimmed_aggregation():
    values = [tensor(1), tensor(2), tensor(90)]
    assert combine(values, [2, 3, 5], "fedavg")["weights"][0] == pytest.approx(45.8)
    assert combine(values, [2, 3, 5], "trimmed", 1)["weights"][0] == 2
    for counts in ([1, 2], [0, 1, 3], [1, 1.2, 2]):
        with pytest.raises(ValueError):
            combine(values, counts, "fedavg")
    with pytest.raises(ValueError):
        combine(values, [1, 2, 3], "trimmed", 2)


@pytest.mark.parametrize(
    "bad",
    [
        tensor(np.nan),
        tensor(np.inf),
        {"decoder": np.zeros(1)},
        {"weights": np.zeros(2, dtype="f4")},
        {"weights": np.zeros(1, dtype="f8")},
    ],
)
def test_client_boundary(bad):
    with pytest.raises(ValueError):
        validate(bad, tensor(0))


def test_stale_packet_round(tmp_path):
    path = tmp_path / "update.npz"
    write_packet(path, tensor(0), {"round": 1, "parent": "a"})
    with pytest.raises(ValueError, match="Stale"):
        read_packet(path, tensor(0), {"round": 2})
    with pytest.raises(ValueError, match="Stale"):
        read_packet(path, tensor(0), {"parent": "b"})


def small(tmp_path, **extra):
    path = make_demo(tmp_path, reference_rows=2500)
    raw = yaml.safe_load(path.read_text())
    raw.update(dict(rounds=1, block_windows=80, max_train_windows=320, chunk_rows=400, threads=1))
    raw.update(extra)
    path.write_text(yaml.safe_dump(raw))
    return Config(path)


def test_unfinished_round_is_never_committed(tmp_path):
    cfg = small(tmp_path)
    prepare(cfg, "lab1")
    client = Client(cfg, "lab1", "withheld")
    server = client.exchange
    server.init()
    client.train(1)
    with pytest.raises(FileNotFoundError):
        server.aggregate(1)
    assert not server.global_path(1).exists()
    with pytest.raises(FileNotFoundError):
        client.calibrate()


def test_complete_run_resume_and_predict_without_labels(tmp_path):
    cfg = small(tmp_path, rounds=2, prox_mu=0.01, local_epochs=2)
    result = run(cfg)
    server = Exchange(cfg, "withheld")
    shared, meta = server.global_state(2)
    assert len(meta["members"]) == 3
    assert all(not any(t in k for t in ("decoder", "prototype", "scaler")) for k in shared)
    assert read(server.path / "round-0002.json")["windows"] == 960
    assert result["macro"] == run(cfg)["macro"]
    c = Client(cfg, "lab2", "withheld")
    assert c.restore(2)["windows"] == 320
    assert "known_mix" in c.thresholds()[1]
    assert read(c.path / "calibration.json")["fit"]["fallback"] is not None
    incoming = pd.read_csv(tmp_path / "data/lab2/part-1.csv").iloc[:420].drop(columns=["Label"])
    src = tmp_path / "in.csv"
    incoming.to_csv(src, index=False)
    out = tmp_path / "out.jsonl"
    assert c.predict(src, out) == 411
    recs = list(map(json.loads, out.read_text().splitlines()))
    assert [r["end_row"] for r in recs] == list(range(10, 421))
    assert all(r["unknown"] == (r["score"] > r["threshold"]) for r in recs)
    assert all(r["nearest"] != "withheld" for r in recs)
    with pytest.raises(FileExistsError):
        c.predict(src, out)


@pytest.mark.parametrize("method", ["local", "trimmed"])
def test_multiple_folds_and_controls(tmp_path, method):
    cfg = small(tmp_path, aggregation=method, holdouts=["known_a", "known_b"], share_tail=False)
    result = run(cfg)
    assert len(result["folds"]) == 2
    assert (cfg.root / "exchange").exists() == (method == "trimmed")
    for h in cfg.holdouts:
        client = Client(cfg, "lab1", h)
        assert h not in client.data.labels
        assert "shared" not in client.thresholds()[1]


def test_flat_files_are_partitioned_before_windowing(tmp_path):
    cfg = small(
        tmp_path,
        sites={"pool": "data/lab1/*.csv"},
        simulated_clients=3,
        capture="continuous",
        holdouts=["withheld"],
        share_tail=False,
    )
    # Generate enough reference windows for three independent tail partitions.
    path = tmp_path / "data/lab1"
    frame = pd.concat([pd.read_csv(f) for f in sorted(path.glob("*.csv"))])
    for i in range(1, 4):
        frame["Sequence"] += len(frame)
        frame.to_csv(path / f"part-{i + 2}.csv", index=False)
    report = run(cfg)
    assert report["rows"] == len(frame) * 4 and report["simulated_clients"] == 3
    clients = [Client(cfg, s, "withheld") for s in cfg.sites]
    assert len({c.data.identity for c in clients}) == 3
    assert len({c.data.directory for c in clients}) == 1
    for role in ("train", "norm", "tail", "test", "unknown", "attack_tail"):
        for family in ("benign", "known_a", "known_b", "withheld"):
            spans = [s for c in clients for s in c.data.parts[role] if s.family == family]
            for left, right in zip(spans, spans[1:], strict=False):
                assert left.stop == right.start


def test_independent_workspaces_exchange_only_encoder_packets(tmp_path):
    from shutil import copyfile

    from fedevt.evaluation import evaluate

    def deliver(src, dst):
        dst.parent.mkdir(parents=True, exist_ok=True)
        copyfile(src, dst)

    settings = small(tmp_path, share_tail=False, rounds=2)
    coordinator = Config(settings.path, tmp_path / "coordinator")
    server = Exchange(coordinator, "withheld")
    server.init()
    sites = []
    for site in coordinator.sites:
        cfg = Config(settings.path, tmp_path / f"host-{site}")
        prepare(cfg, site)
        c = Client(cfg, site, "withheld")
        sites.append(c)
    for r in (1, 2):
        for c in sites:
            deliver(server.global_path(r - 1), c.exchange.global_path(r - 1))
            c.train(r)
            deliver(c.exchange.update_path(r, c.site), server.update_path(r, c.site))
        server.aggregate(r)
    assert not (coordinator.root / "private").exists()
    for c in sites:
        deliver(server.global_path(2), c.exchange.global_path(2))
        c.calibrate()
        assert evaluate(c)["counts"]["unknown"] > 0
        assert [x.name for x in (c.cfg.root / "private").iterdir()] == [c.site]


def test_capture_replay_keeps_transitions_and_matches_predictions(tmp_path):
    from fedevt.evaluation import replay

    cfg = small(tmp_path, share_tail=False, chunk_rows=53)
    run(cfg)
    c = Client(cfg, "lab1", "withheld")
    with pytest.raises(ValueError, match="separate capture"):
        replay(c, tmp_path / "data/lab1/part-1.csv")
    source = tmp_path / "later.csv"
    out = tmp_path / "predictions.jsonl"
    c.predict(source, out, rule="known_mix")
    alerts = [json.loads(line)["unknown"] for line in out.read_text().splitlines()]
    result = replay(c, source, rule="known_mix")
    truth = pd.read_csv(source).Label.iloc[9:].to_numpy() == "withheld"
    assert result["scored_windows"] == len(truth) == 1591
    assert result["unknown_windows"] == truth.sum() == 280
    assert result["all_known"]["tp"] == sum(truth & np.asarray(alerts))
    assert result["all_known"]["fp"] == sum(~truth & np.asarray(alerts))
    report = next((cfg.root / "reports").glob("*/report.md")).read_text()
    assert "Known mix to empirical" in report and "Synthetic demonstration" in report


def test_replay_rejects_undeclared_labels(tmp_path):
    from fedevt.evaluation import replay

    cfg = small(tmp_path, share_tail=False)
    run(cfg)
    source = tmp_path / "later.csv"
    frame = pd.read_csv(source).iloc[:40].copy()
    frame.loc[20, "Label"] = "new-label"
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError, match="Unexpected replay label"):
        replay(Client(cfg, "lab1", "withheld"), source)
