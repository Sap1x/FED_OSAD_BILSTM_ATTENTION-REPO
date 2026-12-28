"""Synchronous, full-participation federation. This module never opens a flow cache."""

from __future__ import annotations

import json

import numpy as np
import torch

from .config import atomic, save
from .ingest import file_hash
from .model import Encoder


def arrays(module):
    return {k: t.detach().cpu().numpy().copy() for k, t in module.state_dict().items()}


def load_arrays(module, values):
    module.load_state_dict({k: torch.from_numpy(x) for k, x in values.items()}, strict=True)


def validate(values, template):
    if values.keys() != template.keys():
        raise ValueError("Only the exact encoder tensor set may cross the boundary")
    for key, value in values.items():
        if (
            value.shape != template[key].shape
            or value.dtype != np.float32
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Bad encoder tensor {key}")


def combine(states, counts, method, trim=1):
    if (
        not states
        or len(states) != len(counts)
        or any(type(n) is not int or n <= 0 for n in counts)
    ):
        raise ValueError("Invalid contributor count")
    for state in states:
        validate(state, states[0])
    if method not in ("fedavg", "trimmed") or (
        method == "trimmed" and not 0 < 2 * trim < len(states)
    ):
        raise ValueError("Invalid aggregation settings")
    out = {}
    for key in states[0]:
        stack = np.stack([s[key] for s in states])
        if method == "fedavg":
            value = np.average(stack, axis=0, weights=np.asarray(counts, dtype=np.float64))
        else:
            value = np.sort(stack, axis=0)[trim:-trim].mean(0, dtype=np.float64)
        out[key] = value.astype("f4")
    validate(out, states[0])
    return out


def write_packet(path, values, meta):
    with atomic(path) as fp:
        np.savez(fp, metadata=np.array(json.dumps(meta, sort_keys=True, allow_nan=False)), **values)


def read_packet(path, template, expected):
    with np.load(path, allow_pickle=False) as packet:
        if (
            set(packet.files) != set(template) | {"metadata"}
            or len(packet.files) != len(template) + 1
        ):
            raise ValueError("Unexpected packet fields")
        meta = json.loads(str(packet["metadata"].item()))
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError("Stale packet or mismatched experiment, round, site or parent")
        state = {k: packet[k] for k in template}
        validate(state, template)
    return state, meta


class Exchange:
    def __init__(self, cfg, holdout):
        self.cfg = cfg
        self.fold = cfg.fold(holdout)
        self.path = cfg.root / "exchange" / self.fold
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            self.template = arrays(Encoder(cfg.width))

    def global_path(self, r):
        return self.path / f"global-{r:04}.npz"

    def update_path(self, r, site):
        return self.path / f"round-{r:04}" / f"{site}.npz"

    def init(self):
        target = self.global_path(0)
        if not target.exists():
            write_packet(
                target, self.template, dict(fold=self.fold, round=0, site="server", members={})
            )
        state, _ = self.global_state(0)
        if any(not np.array_equal(self.template[k], v) for k, v in state.items()):
            raise ValueError("Unexpected initialization in existing run")
        return target

    def global_state(self, r):
        return read_packet(
            self.global_path(r), self.template, dict(fold=self.fold, round=r, site="server")
        )

    def send(self, r, site, count, state, parent):
        if site not in self.cfg.sites or not 1 <= r <= self.cfg.rounds:
            raise ValueError("Invalid round or site")
        validate(state, self.template)
        path = self.update_path(r, site)
        meta = dict(fold=self.fold, round=r, site=site, windows=count, parent=parent)
        if path.exists():
            old, _ = read_packet(path, self.template, meta)
            if any(not np.array_equal(v, old[k]) for k, v in state.items()):
                raise ValueError("Conflicting update. Use a fresh work directory.")
        else:
            write_packet(path, state, meta)
        return file_hash(path)

    def aggregate(self, r):
        if not 1 <= r <= self.cfg.rounds or self.cfg.aggregation == "local":
            raise ValueError("No server round requested")
        parent = file_hash(self.global_path(r - 1))
        states, counts, members = [], [], {}
        for site in sorted(self.cfg.sites):
            path = self.update_path(r, site)
            values, meta = read_packet(
                path, self.template, dict(fold=self.fold, round=r, site=site, parent=parent)
            )
            if set(meta) != {"fold", "round", "site", "windows", "parent"}:
                raise ValueError("Unexpected client metadata")
            states.append(values)
            counts.append(meta["windows"])
            members[site] = file_hash(path)
        state = combine(states, counts, self.cfg.aggregation, self.cfg.trim)
        path = self.global_path(r)
        meta = dict(fold=self.fold, round=r, site="server", members=members, parent=parent)
        if path.exists():
            old, _ = read_packet(path, self.template, meta)
            if any(not np.array_equal(v, old[k]) for k, v in state.items()):
                raise ValueError("Conflicting aggregate")
        else:
            write_packet(path, state, meta)
        # Model bytes and actual serialized file bytes are intentionally separate.
        n = sum(x.nbytes for x in state.values())
        stats = dict(
            round=r,
            method=self.cfg.aggregation,
            windows=sum(counts),
            participants=len(states),
            encoder_parameters=n // 4,
            encoder_bytes=n,
            upload_bytes=sum(self.update_path(r, s).stat().st_size for s in members),
            broadcast_bytes=len(states) * path.stat().st_size,
            disagreement_l2=[
                float(np.sqrt(sum(np.square(w[k].astype("f8") - state[k]).sum() for k in w)))
                for w in states
            ],
            sites=sorted(members),
        )
        save(self.path / f"round-{r:04}.json", stats)
        return stats
