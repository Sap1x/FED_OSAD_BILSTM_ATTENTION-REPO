"""Protocol, synchronization, scoring and ceiling checks without the private CSV."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from fedevt.matched import CLIENTS, GlobalServer, Update, prepare_fold, split_rows, train
from fedevt.matched_eval import counts, fit_rules, predictions, purge, verify_chain
from scripts.audit_budget import fractional_bound


def sample(n=1200):
    rng = np.random.default_rng(872)
    return {
        k: rng.normal(size=(n, 18)).astype("f4") for k in ("SamSam", "Locky", "WannaCry", "Other")
    }


@pytest.mark.parametrize(
    ("n", "lengths"),
    [(1200, (840, 120, 240)), (73, (49, 10, 14)), (788, (553, 78, 157)), (150, (105, 15, 30))],
)
def test_original_boundaries(n, lengths):
    assert tuple(map(len, split_rows(list(range(n))))) == lengths


def test_no_holdout_or_validation_in_training():
    data = sample()
    for i, x in enumerate(data.values()):
        x[:, 5] = np.arange(len(x)) + i * 10000
    f = prepare_fold(data, "WannaCry")
    assert f.classes == ["Locky", "Other", "SamSam"]
    assert len(f.unseen) == 1191 and (f.validation[1] == 0).sum() == 111
    assert (f.familiar[1] == 0).sum() == 231
    partitions = [x for x, _ in f.sites] + [f.validation[0], f.familiar[0], f.unseen]
    seen = set()
    for x in partitions:
        assert (x[:, :, 5].diff(dim=1) == 1).all()
        ids = set(x[:, :, 5].flatten().tolist())
        assert seen.isdisjoint(ids)
        seen.update(ids)
    assert len(seen) == 4800
    data["WannaCry"][:] = 2e5
    data["Locky"][840:] = 1e5
    g = prepare_fold(data, "WannaCry")
    assert g.stats == f.stats
    assert all(torch.equal(a[0], b[0]) for a, b in zip(f.sites, g.sites, strict=True))
    assert prepare_fold(data, "Locky").classes[0] == "SamSam"


def make_updates(server):
    return [
        Update(k, server.version, i, {"weight": torch.tensor([[float(i)]])}, 0.0)
        for i, k in enumerate(CLIENTS, 1)
    ]


def test_sample_weighted_once_and_reject_stale():
    server = GlobalServer(torch.nn.Linear(1, 1, bias=False))
    updates = make_updates(server)
    server.aggregate(updates)
    assert server.net.weight.item() == pytest.approx(14 / 6)
    with pytest.raises(ValueError, match="Stale"):
        server.aggregate(updates)


@pytest.mark.parametrize("problem", ["size", "nan", "shape", "duplicate"])
def test_no_partial_update_on_fault(problem):
    server = GlobalServer(torch.nn.Linear(1, 1, bias=False))
    u = make_updates(server)
    old = server.net.weight.detach().clone()
    if problem == "size":
        u[2] = replace(u[2], size=0)
    elif problem == "nan":
        u[2].state["weight"].fill_(float("nan"))
    elif problem == "shape":
        u[2].state["weight"] = torch.zeros(2, 2)
    else:
        u[2] = u[0]
    with pytest.raises(ValueError):
        server.aggregate(u)
    assert torch.equal(server.net.weight, old)


def test_train_and_broadcast_then_detect_tampering():
    torch.set_num_threads(1)
    fold = prepare_fold(sample(90), "Locky")
    _, log = train(fold, "federated", rounds=2)
    _, base = train(fold, "central", rounds=2)
    assert base["initial"]["central"] == log["initial"]["client-1"]
    assert sum(log["rounds"][0]["samples"].values()) == base["rounds"][0]["samples"]["central"]
    assert len(set(log["rounds"][1]["update_hashes"].values())) == 3
    verify_chain({"mode": "federated", **log})
    log["rounds"][-1]["receipts"]["client-2"] = "wrong"
    with pytest.raises(ValueError):
        verify_chain({"mode": "federated", **log})


def test_overlap_purge_with_site_boundary():
    m = purge([11, 13])
    assert m[0, 9] and not m[0, 10] and not m[10, 11]
    assert torch.equal(m, m.T)
    assert m.diagonal().all()


def test_counts_strict_boundary_and_populations():
    result = counts(np.array([0.5, 0.6, 0.1, 0.9, 0.5]), np.array([0, 1, 1, -1, -1]), 0.5)
    assert result["proxy"]["recall"] == 0.5
    assert result["proxy"]["observed_far"] == 0
    assert result["known"]["observed_far"] == pytest.approx(1 / 3)
    assert result["known"]["balanced_accuracy"] == pytest.approx((0.5 + 2 / 3) / 2)


def test_oracle_relaxation():
    assert fractional_bound([(0.5, 0), (0.2, 0.1), (0.3, 0.9)], 0.05) == pytest.approx(0.6)
    assert fractional_bound([(0.75, 0.5), (0.25, 0)], 0) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        fractional_bound([], 1.2)


def test_fixed_cuts_and_all_rules_score_new_windows():
    torch.set_num_threads(1)
    fold = prepare_fold(sample(), "Other")
    net, _ = train(fold, "federated", rounds=1)
    info, bank, other = fit_rules(net, fold.sites, fold.validation)
    assert info["rules"]["dual"]["validation"]["n"] == 111
    assert info["rules"]["memory"]["guard"]["n"] == 813
    for settings in info["rules"].values():
        assert settings["cut"]["5%"] <= settings["cut"]["1%"]
    scores, _ = predictions(net, info, bank, other, fold.unseen[:8])
    assert set(scores) == {"dual", "embedding", "memory", "context"}
    assert all(np.isfinite(s).all() and len(s) == 8 for s in scores.values())


def test_remainder_cache_preserves_duplicate_windows_and_boundaries():
    from scripts.replay_remainder import pack

    one = np.ones((14, 18), dtype="f4")
    two = one.copy()
    two[0, 0] = 3
    unique, weights = pack({"A": one, "B": two, "C": two[:9]})
    assert set(weights) == {"A", "B"}
    assert len(unique) == 2
    assert sorted(weights["A"]) == [0, 5]
    assert sorted(weights["B"]) == [1, 4]
    assert int(weights["B"][unique[:, 0, 0] == 3].sum()) == 1


def test_replay_ignores_family_labels_and_carries_nine_rows():
    import pandas as pd

    from scripts.score_matched import score

    torch.set_num_threads(1)
    fold = prepare_fold(sample(), "Other")
    net, _ = train(fold, "federated", rounds=1)
    info, bank, other = fit_rules(net, fold.sites, fold.validation)
    rows = pd.DataFrame(
        {
            "Time": np.arange(42),
            "Protcol": "UDP",
            "Flag": "R",
            "Clusters": 4,
            "USD": 500,
            "BTC": 300,
            "Netflow_Bytes": 6,
            "Family": "hidden",
        }
    )

    def run(frame):
        return score(net, fold, info, frame, "context", "5%", bank, other)

    whole = run(rows)
    chunks = pd.concat(
        [run(rows.iloc[:21].drop(columns="Family")), run(rows.iloc[12:].assign(Family="wrong"))]
    )
    assert whole.end_row.tolist() == list(range(10, 43))
    assert np.allclose(whole.score, chunks.score, rtol=1e-4, atol=1e-5)
    assert np.array_equal(whole.alert, chunks.alert)
