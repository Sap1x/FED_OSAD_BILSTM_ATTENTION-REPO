"""Private training state, calibration, and unlabeled streaming inference."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from . import evt
from .config import atomic, read, save
from .federation import Exchange, arrays, load_arrays
from .ingest import file_hash, stream
from .model import WINDOW, Encoder, LocalHeads, objective, signals
from .windows import Dataset, normalize


def runtime(cfg):
    torch.set_num_threads(cfg.threads)
    if cfg.device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return cfg.device


def fit(cfg, data, encoder, heads, round_no, device):
    seed = cfg.seed + 1000003 * round_no + 997 * sorted(cfg.sites).index(data.site)
    torch.manual_seed(seed)
    encoder.train().to(device)
    heads.train().to(device)
    params = list(encoder.parameters()) + list(heads.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=1e-5)
    reference = [p.detach().clone() for p in encoder.parameters()] if cfg.prox_mu else []
    total, seen = 0.0, 0
    for _ in range(cfg.local_epochs):
        count = 0
        # The same sampled subset is used for each local epoch in a round.
        for x, y in data.batches("train", device, seed):
            optimizer.zero_grad(set_to_none=True)
            z, _ = encoder(x)
            reconstruction, logits = heads(z)
            loss = objective(x, y, z, reconstruction, logits, heads.prototypes)
            if reference:
                prox = sum(
                    (p - q).square().sum()
                    for p, q in zip(encoder.parameters(), reference, strict=True)
                )
                loss = loss + 0.5 * cfg.prox_mu * prox
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            count += len(x)
            total += loss.detach().item() * len(x)
        seen += count
    if not seen or not math.isfinite(total):
        raise ValueError("Empty or nonfinite training pass")
    return count, total / seen


class Client:
    def __init__(self, cfg, site, holdout):
        self.cfg, self.site, self.holdout = cfg, site, holdout
        self.device = runtime(cfg)
        self.data = Dataset(cfg, site, holdout)
        self.exchange = Exchange(cfg, holdout)
        self.path = cfg.root / "private" / site / self.exchange.fold
        self.local = cfg.aggregation == "local"
        save(self.path / "split.json", self.data.audit())

    def checkpoint(self, r):
        return self.path / f"local-{r:04}.pt"

    def modules(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.cfg.seed)
            encoder = Encoder(self.cfg.width)
            heads = LocalHeads(self.cfg.width, len(self.data.labels))
        return encoder, heads

    def restore(self, r):
        ckpt = torch.load(self.checkpoint(r), map_location="cpu", weights_only=True)
        if (ckpt["identity"], ckpt["fold"], ckpt["round"]) != (
            self.data.identity,
            self.exchange.fold,
            r,
        ):
            raise ValueError("Checkpoint does not match the private dataset or round")
        return ckpt

    def paired(self, r, checkpoint):
        if self.local:
            return checkpoint["encoder"]
        shared, meta = self.exchange.global_state(r)
        if meta["members"].get(self.site) != read(self.path / f"sent-{r:04}.json")["sha256"]:
            raise ValueError("Server did not acknowledge this site's saved round")
        if meta["parent"] != checkpoint["parent"]:
            raise ValueError("Checkpoint and aggregate have different parent models")
        return {k: torch.from_numpy(x) for k, x in shared.items()}

    def train(self, r):
        if not 1 <= r <= self.cfg.rounds:
            raise ValueError("Round outside configured schedule")
        encoder, heads = self.modules()
        if r > 1:
            prev = self.restore(r - 1)
            heads.load_state_dict(prev["heads"])
            encoder.load_state_dict(self.paired(r - 1, prev))
        elif not self.local:
            load_arrays(encoder, self.exchange.global_state(0)[0])
        parent = (
            (file_hash(self.checkpoint(r - 1)) if r > 1 else "init")
            if self.local
            else file_hash(self.exchange.global_path(r - 1))
        )
        if self.checkpoint(r).exists():
            ckpt = self.restore(r)
            if ckpt["parent"] != parent:
                raise ValueError("Existing checkpoint used a different parent")
            encoder.load_state_dict(ckpt["encoder"])
        else:
            n, loss = fit(self.cfg, self.data, encoder, heads, r, self.device)
            ckpt = dict(
                encoder=encoder.cpu().state_dict(),
                heads=heads.cpu().state_dict(),
                windows=n,
                loss=loss,
                round=r,
                identity=self.data.identity,
                fold=self.exchange.fold,
                parent=parent,
            )
            with atomic(self.checkpoint(r)) as f:
                torch.save(ckpt, f)
        if not self.local:
            checksum = self.exchange.send(r, self.site, ckpt["windows"], arrays(encoder), parent)
            save(self.path / f"sent-{r:04}.json", {"sha256": checksum})
        metrics = {k: ckpt[k] for k in ("round", "windows", "loss")}
        save(self.path / f"train-{r:04}.json", metrics)
        return metrics

    def frozen(self):
        r = self.cfg.rounds
        ckpt = self.restore(r)
        encoder, heads = self.modules()
        encoder.load_state_dict(self.paired(r, ckpt))
        heads.load_state_dict(ckpt["heads"])
        return encoder.to(self.device).eval(), heads.to(self.device).eval()

    def version(self):
        r = self.cfg.rounds
        return dict(
            private=file_hash(self.checkpoint(r)),
            scaler=self.data.stats_hash,
            shared=None if self.local else file_hash(self.exchange.global_path(r)),
        )

    @torch.inference_mode()
    def calibrate(self):
        encoder, heads = self.frozen()
        normal = evt.Reservoir(self.cfg.max_calibration, self.cfg.seed)
        for x, _ in self.data.batches("norm", self.device):
            normal.add(signals(encoder, heads, x)[0].cpu().numpy())
        ref = normal.values()
        std = ref.std(0)
        if not np.isfinite(ref).all() or (std <= 1e-12).any():
            raise ValueError(
                "Constant or invalid reference signal. Inspect the local model and data."
            )
        scale = dict(mean=ref.mean(0).tolist(), std=std.tolist())
        tails = evt.Reservoir(self.cfg.max_calibration, self.cfg.seed + 1)
        # Compare a reference-only threshold against one fitted on all known classes.
        # Both use identical frozen signals. No unknown score enters either reservoir.
        mixture = evt.Reservoir(self.cfg.max_calibration, self.cfg.seed + 1)
        for part in ("tail", "attack_tail"):
            for x, _ in self.data.batches(part, self.device):
                score = evt.fuse(signals(encoder, heads, x)[0].cpu().numpy(), scale)
                mixture.add(score)
                if part == "tail":
                    tails.add(score)
        known_fit = evt.calibrate(mixture.values().ravel(), self.cfg.min_excess)
        fit = evt.calibrate(tails.values().ravel(), self.cfg.min_excess)
        state = dict(
            version=self.version(),
            normalizer=scale,
            norm_used=len(ref),
            norm_seen=normal.seen,
            tail_seen=tails.seen,
            fit=fit,
            known_fit=known_fit,
            known_seen=mixture.seen,
        )
        save(self.path / "calibration.json", state)
        if self.cfg.share_tail:
            save(
                self.exchange.path / "tails" / f"{self.site}.json",
                dict(
                    site=self.site,
                    fold=self.exchange.fold,
                    shared=state["version"]["shared"],
                    **evt.release(fit),
                ),
            )
        return state

    def thresholds(self):
        state = read(self.path / "calibration.json")
        if state["version"] != self.version():
            raise ValueError("Model changed. Recalibrate before evaluation.")
        fit = state["fit"]
        rules = {
            "empirical": fit["empirical"],
            "local": fit["local"],
            "known_mix": state["known_fit"]["local"],
        }
        reason = None
        if self.cfg.share_tail:
            peers = []
            for s in self.cfg.sites:
                if s == self.site:
                    continue
                p = read(self.exchange.path / "tails" / f"{s}.json")
                if (p["site"], p["fold"], p["shared"]) != (
                    s,
                    self.exchange.fold,
                    state["version"]["shared"],
                ):
                    raise ValueError("Stale peer summary")
                if (
                    type(p["m"]) is not int
                    or not 0 <= p["m"] <= self.cfg.max_calibration
                    or (
                        p["m"]
                        and (
                            p["m"] < self.cfg.min_excess
                            or set(p["r"]) != set(evt.TARGETS)
                            or any(not math.isfinite(x) or x <= 0 for x in p["r"].values())
                        )
                    )
                ):
                    raise ValueError("Malformed peer summary")
                peers.append(p)
            rules["shared"], reason = evt.blend(fit, peers, self.cfg.prior_count)
        return state, rules, reason

    def score_capture(self, source, labeled=False):
        """Score consecutive windows in capture order. Labels never construct windows."""
        state = read(self.path / "calibration.json")
        if state["version"] != self.version():
            raise ValueError("Model changed. Recalibrate before scoring.")
        encoder, heads = self.frozen()
        carry = np.empty((0, self.cfg.width), dtype="f4")
        done = 0
        for x, labels, _, _ in stream(self.cfg, Path(source), labeled=labeled):
            raw = np.concatenate([carry, normalize(x, self.data.stats)])
            previous = len(carry)
            carry = raw[-(WINDOW - 1) :].copy()
            if len(raw) >= WINDOW:
                windows = torch.from_numpy(raw).unfold(0, WINDOW, 1).transpose(1, 2)
                for i in range(0, len(windows), self.cfg.batch_size):
                    with torch.inference_mode():
                        pair, pred = signals(
                            encoder,
                            heads,
                            windows[i : i + self.cfg.batch_size].contiguous().to(self.device),
                        )
                        scores = evt.fuse(pair.cpu().numpy(), state["normalizer"])
                    offset = i + WINDOW - 1 - previous
                    truth = (
                        labels.iloc[offset : offset + len(scores)].to_numpy() if labeled else None
                    )
                    yield done + offset + 1, scores, pred.cpu().numpy(), truth
            done += len(x)

    def predict(self, source, output, rule="local", target="1%"):
        if Path(output).exists():
            raise FileExistsError("Choose a new prediction output path")
        _, rules, _ = self.thresholds()
        if rule not in rules:
            raise ValueError("Requested calibration rule is disabled")
        threshold = rules[rule][target]
        count = 0
        with atomic(Path(output)) as f:
            for start, scores, pred, _ in self.score_capture(source):
                for j, (score, label) in enumerate(
                    zip(scores.tolist(), pred.tolist(), strict=True)
                ):
                    record = dict(
                        end_row=start + j,
                        score=score,
                        threshold=threshold,
                        unknown=score > threshold,
                        nearest=self.data.labels[label],
                    )
                    f.write((json.dumps(record, allow_nan=False) + "\n").encode())
                count += len(scores)
        return count
