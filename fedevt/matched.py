"""Controlled three-client experiment for the original capped ransomware study.

One process simulates each fold. Clients have independent parameters, gradients
and AdamW state. The evaluator, not the server, owns the test splits.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import atomic, read, save
from .model import WINDOW, Encoder, LocalHeads, objective
from .windows import normalize

CLIENTS = ("client-1", "client-2", "client-3")
CAP = 1200
ROUNDS = 14
BATCH = 128
SEED = 42
MODES = ("federated", "central")
VERSION = "matched-v1"


def split_rows(x):
    """Original per-family floor/minimum rule. Input is already capped."""
    n = len(x)
    end = n - max(WINDOW, n // 5)
    mid = end - max(WINDOW, n // 10)
    if mid < len(CLIENTS) * WINDOW:
        raise ValueError("Not enough training rows for three separate clients")
    return x[:mid], x[mid:end], x[end:]


def windows(x):
    if len(x) < WINDOW:
        raise ValueError("Incomplete temporal window")
    return torch.from_numpy(x).unfold(0, WINDOW, 1).transpose(1, 2).contiguous()


def moments(blocks):
    """Each client sends count, sum and sum of squares for numeric features only."""
    z = np.concatenate(blocks)[:, :5].astype("f8")
    return np.stack([np.isfinite(z).sum(0), np.nansum(z, 0), np.nansum(z**2, 0)])


def scaling(reports, width=18):
    n, s, ss = np.sum(reports, axis=0)
    if np.any(n < 1):
        raise ValueError("Missing numeric training feature")
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean**2, 0))
    std[std < 1e-8] = 1
    return {"mean": mean.tolist() + [0.0] * (width - 5), "std": std.tolist() + [1.0] * (width - 5)}


def labeled(blocks, stats):
    xs = [windows(normalize(a, stats)) for a in blocks]
    return torch.cat(xs), torch.cat([torch.full((len(x),), c) for c, x in enumerate(xs)])


@dataclass
class Fold:
    classes: list
    stats: dict
    sites: list
    validation: tuple
    familiar: tuple
    unseen: torch.Tensor


def prepare_fold(data, held):
    """No row can cross a split, family or client boundary within a fold."""
    ref = "SamSam" if held == "Locky" else "Locky"
    classes = [ref] + sorted(set(data) - {ref, held})
    train, val, known = zip(*(split_rows(data[k]) for k in classes), strict=True)
    blocks = [[] for _ in CLIENTS]
    for i, rows in enumerate(train):
        for j, part in enumerate(np.array_split(rows, len(CLIENTS))):
            blocks[(i + j) % len(CLIENTS)].append(part)
    stats = scaling([moments(b) for b in blocks])
    return Fold(
        classes,
        stats,
        [labeled(b, stats) for b in blocks],
        labeled(val, stats),
        labeled(known, stats),
        windows(normalize(data[held], stats)),
    )


class Detector(nn.Module):
    """The shared class dictionary makes averaging all heads well-defined."""

    def __init__(self, classes=16):
        super().__init__()
        self.encoder = Encoder(18)
        self.heads = LocalHeads(18, classes)

    def forward(self, x):
        z, _ = self.encoder(x)
        reconstruction, logits = self.heads(z)
        return z, reconstruction, logits


def fingerprint(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@dataclass
class Update:
    name: str
    start: str
    size: int
    state: dict
    loss: float


class Client:
    def __init__(self, name, training, classes):
        self.name = name
        self.x, self.y = training
        self.net = Detector(classes)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=1e-3, weight_decay=1e-5)

    def receive(self, state):
        self.net.load_state_dict(state)
        return fingerprint(self.net.state_dict())

    def train_epoch(self):
        start = fingerprint(self.net.state_dict())
        self.net.train()
        total = 0.0
        for idx in torch.randperm(len(self.y)).split(BATCH):
            x, y = self.x[idx], self.y[idx]
            self.opt.zero_grad(set_to_none=True)
            z, rec, logits = self.net(x)
            loss = objective(x, y, z, rec, logits, self.net.heads.prototypes)
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0, error_if_nonfinite=True)
            self.opt.step()
            total += float(loss.detach()) * len(idx)
        return Update(self.name, start, len(self.y), self.net.state_dict(), total / len(self.y))


class GlobalServer:
    def __init__(self, model, names=CLIENTS):
        self.net = model
        self.names = tuple(names)
        self.version = fingerprint(model.state_dict())

    def broadcast(self, clients):
        receipts = {c.name: c.receive(self.net.state_dict()) for c in clients}
        if receipts != dict.fromkeys(self.names, self.version):
            raise ValueError("Broadcast verification failed")
        return receipts

    def aggregate(self, updates):
        if len(updates) != len(self.names) or {u.name for u in updates} != set(self.names):
            raise ValueError("Missing or duplicate client")
        old = self.net.state_dict()
        total = sum(u.size for u in updates)
        for u in updates:
            if u.size <= 0 or u.start != self.version or u.state.keys() != old.keys():
                raise ValueError("Stale or invalid client update")
            for k, t in u.state.items():
                if (
                    t.shape != old[k].shape
                    or t.dtype != old[k].dtype
                    or not torch.isfinite(t).all()
                ):
                    raise ValueError("Malformed model tensor")
        averaged = {}
        for k in old:
            averaged[k] = (
                sum(u.state[k].double() * u.size for u in updates).div_(total).to(old[k].dtype)
            )
        self.net.load_state_dict(averaged)
        self.version = fingerprint(self.net.state_dict())


def train(fold, mode, rounds=ROUNDS, seed=SEED):
    if mode not in MODES or rounds < 1:
        raise ValueError("Invalid training protocol")
    torch.manual_seed(seed)
    count = len(fold.classes)
    names, sites = CLIENTS, fold.sites
    if mode == "central":
        names = ("central",)
        sites = [tuple(torch.cat(a) for a in zip(*fold.sites, strict=True))]
    server = GlobalServer(Detector(count), names)
    clients = [Client(n, xy, count) for n, xy in zip(names, sites, strict=True)]
    size = sum(t.numel() * t.element_size() for t in server.net.state_dict().values())
    initial = server.broadcast(clients)
    history = []
    for r in range(rounds):
        torch.manual_seed(seed + r + 1)
        updates = [c.train_epoch() for c in clients]
        update_hashes = {u.name: fingerprint(u.state) for u in updates}
        server.aggregate(updates)
        receipts = server.broadcast(clients)
        history.append(
            dict(
                round=r + 1,
                start=updates[0].start,
                loss={u.name: u.loss for u in updates},
                samples={u.name: u.size for u in updates},
                update_hashes=update_hashes,
                end=server.version,
                receipts=receipts,
            )
        )
    return server.net.eval(), dict(initial=initial, state_bytes=size, rounds=history)


def fit_job(data, held, mode, folder: Path):
    """One atomic checkpoint per fold. An interrupted fold starts over."""
    torch.set_num_threads(1)
    folder = folder / mode / held
    path = folder / "weights.pt"
    record = folder / "run.json"
    if record.exists():
        restore(folder, held, mode)
        return
    fold = prepare_fold(data, held)
    net, audit = train(fold, mode)
    with atomic(path) as out:
        torch.save(net.state_dict(), out)
    save(
        record,
        dict(
            protocol=VERSION,
            held=held,
            mode=mode,
            classes=fold.classes,
            stats=fold.stats,
            seed=SEED,
            batch=BATCH,
            cap=CAP,
            **audit,
        ),
    )


def restore(folder, held, mode):
    run = read(folder / "run.json")
    if (run["protocol"], run["held"], run["mode"], len(run["rounds"])) != (
        VERSION,
        held,
        mode,
        ROUNDS,
    ):
        raise ValueError("Incompatible run")
    net = Detector(len(run["classes"]))
    net.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu", weights_only=True))
    if fingerprint(net.state_dict()) != run["rounds"][-1]["end"]:
        raise ValueError("Checkpoint hash mismatch")
    return net.eval(), run
