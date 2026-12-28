"""Explicit, dataset-independent feature contracts and run identifiers."""

from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

DEFAULTS = dict(
    rounds=10,
    local_epochs=1,
    batch_size=128,
    learning_rate=0.001,
    seed=42,
    aggregation="fedavg",
    trim=1,
    prox_mu=0.0,
    chunk_rows=50000,
    block_windows=4096,
    max_train_windows=0,
    max_calibration=200000,
    min_excess=30,
    share_tail=False,
    prior_count=30,
    max_missing=0.02,
    categorical={},
    log1p=[],
    label_aliases={},
    simulated_clients=0,
    dirichlet_alpha=0.5,
    reference_kind="benign",
    threads=2,
    device="cpu",
    timestamp_format="",
)
REQUIRED = {"name", "sites", "label", "reference", "holdouts", "numeric", "order", "capture"}
ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def norm(value):
    return " ".join(str(value).strip().casefold().split())


def token(name):
    return re.sub("[^a-z0-9]", "", norm(name))


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def unsafe_feature(name):
    value = token(name)
    return (
        not value
        or value
        in {
            "id",
            "index",
            "time",
            "date",
            "day",
            "attack",
            "class",
            "category",
            "target",
            "threats",
            "prediction",
            "source",
            "destination",
            "flow",
            "src",
            "dst",
            "ip",
            "host",
            "mac",
            "device",
            "seddaddress",
            "expaddress",
        }
        or value.startswith(("unnamed", "attack", "malware", "intrusion", "classid"))
        or any(
            x in value
            for x in (
                "address",
                "port",
                "flowid",
                "timestamp",
                "precisetime",
                "timeprecise",
                "family",
                "label",
                "prediction",
                "sourceip",
                "destinationip",
                "srcip",
                "dstip",
                "clientid",
                "siteid",
                "sessionid",
                "captureid",
                "rowid",
                "srcmac",
                "dstmac",
                "ipdst",
                "ipsrc",
                "starttime",
                "endtime",
                "hostname",
            )
        )
    )


@contextmanager
def atomic(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temp:
            yield temp
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def save(path, obj):
    with atomic(path) as f:
        f.write((json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def read(path):
    return json.loads(path.read_text())


class Config:
    def __init__(self, path, root=None):
        self.path = Path(path).resolve()
        raw = yaml.safe_load(self.path.read_text())
        if not isinstance(raw, dict) or not REQUIRED <= raw.keys():
            raise ValueError(f"Required fields: {sorted(REQUIRED)}")
        extra = raw.keys() - REQUIRED - DEFAULTS.keys()
        if extra:
            raise ValueError(f"Unknown settings: {extra}")
        cfg = {**DEFAULTS, **raw}
        self.__dict__.update(cfg)
        self.root = Path(root or self.path.parent / "work").resolve()
        if not ID.fullmatch(self.name) or not isinstance(self.sites, dict) or not self.sites:
            raise ValueError("Use a simple experiment name and a non-empty site mapping")
        for s, pat in self.sites.items():
            if not ID.fullmatch(s) or not isinstance(pat, str) or not pat:
                raise ValueError("Each site needs a simple ID and a file glob")
        if (
            type(self.simulated_clients) is not int
            or self.simulated_clients < 0
            or self.dirichlet_alpha <= 0
        ):
            raise ValueError("Check simulated_clients and dirichlet_alpha")
        if self.simulated_clients:
            if len(self.sites) != 1 or self.simulated_clients < 2:
                raise ValueError(
                    "Simulation needs one source glob and at least two virtual clients"
                )
            pattern = next(iter(self.sites.values()))
            self.sites = {f"sim{i + 1:03}": pattern for i in range(self.simulated_clients)}
        if (
            self.capture not in ("continuous", "per_file")
            or not isinstance(self.order, str)
            or not self.order
        ):
            raise ValueError("Set capture to continuous/per_file and order to a column or 'input'")
        if self.order != "input" and not self.timestamp_format:
            raise ValueError("Specify timestamp_format (numeric, ISO8601 or an explicit format)")
        if self.reference_kind not in ("benign", "proxy") or not isinstance(self.share_tail, bool):
            raise ValueError("Check reference_kind or share_tail")
        if self.aggregation not in ("fedavg", "trimmed", "local"):
            raise ValueError("aggregation must be fedavg, trimmed or local")
        if self.aggregation != "local" and len(self.sites) < 2:
            raise ValueError("Federation requires at least two sites")
        if self.aggregation == "trimmed" and not 0 < 2 * self.trim < len(self.sites):
            raise ValueError("Trim at least one per side and retain at least one site")
        for key in (
            "rounds",
            "local_epochs",
            "batch_size",
            "block_windows",
            "chunk_rows",
            "threads",
            "min_excess",
            "max_calibration",
            "prior_count",
            "trim",
            "seed",
            "max_train_windows",
        ):
            if type(cfg[key]) is not int or cfg[key] < (
                0 if key in ("max_train_windows", "seed") else 1
            ):
                raise ValueError(f"Check positive integer setting {key}")
        if (
            not 0 <= self.max_missing < 1
            or self.learning_rate <= 0
            or self.prox_mu < 0
            or self.min_excess < 2
        ):
            raise ValueError("Invalid missing fraction, learning rate, proximal term or tail count")
        if self.max_calibration < 100 or self.device not in ("cuda", "mps", "cpu", "auto"):
            raise ValueError("Check calibration capacity and device")
        if not isinstance(self.holdouts, list) or not self.holdouts:
            raise ValueError("List one or more named attack holdouts")
        self.reference = norm(self.reference)
        if self.reference in ("locky", "samsam") and self.reference_kind != "proxy":
            raise ValueError("Locky and SamSam require reference_kind: proxy")
        self.holdouts = [norm(x) for x in self.holdouts]
        self.label_aliases = {norm(k): norm(v) for k, v in self.label_aliases.items()}
        labels = [self.reference, *self.holdouts]
        if (
            len(set(labels)) != len(labels)
            or not all(labels)
            or set(labels) & self.label_aliases.keys()
        ):
            raise ValueError("Use distinct canonical reference and holdout labels")
        if (
            self.label_aliases.keys() & set(self.label_aliases.values())
            or "" in self.label_aliases.values()
        ):
            raise ValueError("Label aliases must map directly to nonempty canonical labels")
        if (
            not isinstance(self.numeric, list)
            or not self.numeric
            or not isinstance(self.categorical, dict)
        ):
            raise ValueError(
                "Set numeric to an explicit non-empty list and categorical to a mapping"
            )
        names = [*self.numeric, *self.categorical]
        special = [self.label] + ([] if self.order == "input" else [self.order])
        if len(set(map(token, names + special))) != len(names + special) or any(
            unsafe_feature(n) for n in names
        ):
            raise ValueError("Duplicate, label, identifier, port or timestamp in feature schema")
        if not isinstance(self.log1p, list) or not set(self.log1p) <= set(self.numeric):
            raise ValueError("log1p columns must be numeric")
        self.vocab = {}
        for name, values in self.categorical.items():
            if not isinstance(values, list) or not 1 <= len(values) <= 128:
                raise ValueError("Use a small fixed vocabulary for each category")
            self.vocab[name] = list(map(norm, values))
            if len(set(self.vocab[name])) != len(values) or "" in self.vocab[name]:
                raise ValueError("Duplicate or blank category")
        self.width = len(self.numeric) + sum(len(v) + 1 for v in self.vocab.values())
        self.schema = digest(
            [
                self.numeric,
                self.log1p,
                list(self.vocab.items()),
                self.label,
                self.label_aliases,
                self.order,
                self.timestamp_format,
                self.capture,
                self.max_missing,
                "layout-v1",
            ]
        )
        public = {
            k: v
            for k, v in cfg.items()
            if k not in ("sites", "device", "threads", "chunk_rows", "holdouts")
        }
        self.plan = digest([public, self.schema, sorted(self.sites), "bilstm80x2-10-v1"])

    def cache(self, site):
        if site not in self.sites:
            raise ValueError(f"Unknown site {site}")
        directory = "_simulation" if self.simulated_clients else site
        return self.root / "private" / directory / "cache" / self.schema[:16]

    def fold(self, holdout):
        if holdout not in self.holdouts:
            raise ValueError(f"Unknown fold {holdout}")
        return self.name + "-" + digest([self.plan, holdout])[:16]
