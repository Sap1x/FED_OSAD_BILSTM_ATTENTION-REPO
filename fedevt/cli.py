"""Command-line entry points shared by the simulator and independent site processes."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .client import Client, runtime
from .config import Config, digest, norm, read, save
from .demo import make_demo
from .evaluation import evaluate, macro, replay, summarize
from .federation import Exchange
from .ingest import audit_sites, inspect, prepare
from .model import Encoder
from .report import write_report


def show(value):
    print(json.dumps(value, indent=2, allow_nan=False), flush=True)


def stage(cfg, sites):
    manifests = []
    for site in sites[:1] if cfg.simulated_clients else sites:
        m = prepare(cfg, site)
        manifests.append(m)
        print(
            f"{site}: {m['rows']:,} rows, {m['width']} features, {m['cache_bytes']:,} cache bytes",
            flush=True,
        )
    audit_sites(manifests)
    return manifests


def run(cfg, holdouts=None, preflight=False):
    start = time.monotonic()
    sites = sorted(cfg.sites)
    device = runtime(cfg)
    manifests = stage(cfg, sites)
    holdouts = holdouts or cfg.holdouts
    n = sum(x["rows"] for x in manifests)
    enc = sum(p.numel() for p in Encoder(cfg.width).parameters())
    folds = {}
    diagnostics = []
    directory = cfg.root / "reports" / (cfg.name + "-" + digest([cfg.plan, holdouts])[:16])
    for h in holdouts:
        exchange = Exchange(cfg, h)
        clients = [Client(cfg, s, h) for s in sites]
        unknown = sum(c.data.counts["unknown"].get(h, 0) for c in clients)
        if not unknown:
            raise ValueError(
                f"No windows for held-out family '{h}'. Review labels and capture boundaries."
            )
        print(f"Holdout {h}: {unknown:,} unknown windows. Encoder {enc:,} parameters.", flush=True)
        if preflight:
            for c in clients:
                show(
                    dict(site=c.site, windows=c.data.counts, train_rows=c.data.stats["train_rows"])
                )
            continue
        if cfg.aggregation != "local":
            exchange.init()
        for r in range(1, cfg.rounds + 1):
            for client in clients:
                stats = client.train(r)
                print(
                    f"Round {r}/{cfg.rounds}  {client.site}  n={stats['windows']}  loss={stats['loss']:.5f}",
                    flush=True,
                )
            if cfg.aggregation != "local":
                exchange.aggregate(r)
        for c in clients:
            c.calibrate()
        reports = [evaluate(c) for c in clients]
        summary = summarize(reports)
        diagnostics.append(
            {
                "sites": len(reports),
                "local": sum(r["local_fallback"] is not None for r in reports),
                "known_mix": sum(r["known_mix_fallback"] is not None for r in reports),
                "shared": sum(r["peer_fallback"] is not None for r in reports)
                if cfg.share_tail
                else "off",
            }
        )

        folds[h] = summary
        output = dict(holdout=h, sites=reports, pooled=summary)
        if cfg.aggregation != "local":
            output["communication"] = [
                read(exchange.path / f"round-{r:04}.json") for r in range(1, cfg.rounds + 1)
            ]
        save(directory / f"{exchange.fold}.json", output)
        show(
            {
                "fold": h,
                "all_known_mix_1%": summary["all_known"]["known_mix"]["1%"],
                "reference_local_1%": summary["reference"]["local"]["1%"],
                "fallback_sites": [x["site"] for x in reports if x["local_fallback"]],
            }
        )
    if preflight:
        return None
    report = dict(
        name=cfg.name,
        plan=cfg.plan,
        method=cfg.aggregation,
        seed=cfg.seed,
        holdouts=holdouts,
        simulated_clients=cfg.simulated_clients,
        rows=n,
        reference=cfg.reference,
        reference_kind=cfg.reference_kind,
        encoder_parameters=enc,
        device=device,
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        pandas=pd.__version__,
        elapsed_seconds=time.monotonic() - start,
        macro=macro(folds),
        folds=folds,
    )
    save(directory / "summary.json", report)
    write_report(directory / "report.md", report, diagnostics)
    print(f"Saved {directory / 'report.md'} and {directory / 'summary.json'}", flush=True)
    return report


def parser():
    p = argparse.ArgumentParser(prog="fedevt", description="Federated open-set flow detector")
    sub = p.add_subparsers(dest="cmd", required=True)
    demo = sub.add_parser("demo", help="create synthetic three-site data and a runnable config")
    demo.add_argument("directory", type=Path)
    demo.add_argument("--run", action="store_true")
    scan = sub.add_parser("inspect", help="scan headers and optionally count label values")
    scan.add_argument("glob", help="quote your CSV or Parquet pattern")
    scan.add_argument("--label")
    for name, helptext in [
        ("prepare", "build or validate the flow cache"),
        ("preflight", "audit splits and training features"),
        ("run", "train, calibrate and evaluate one or more folds"),
        ("init", "server publishes the initial encoder"),
        ("fit", "train one site for one round"),
        ("aggregate", "server validates and aggregates a round"),
        ("calibrate", "fit site thresholds"),
        ("test", "evaluate a frozen site"),
        ("predict", "score an unlabeled chronological capture"),
        ("replay", "evaluate a separate labeled capture in original flow order"),
    ]:
        cmd = sub.add_parser(name, help=helptext)
        cmd.add_argument("config", type=Path)
        cmd.add_argument("--work", type=Path, help="work root, default CONFIG_DIR/work")
        if name != "prepare":
            cmd.add_argument("--holdout", help="single family from the configured holdouts")
        if name in ("fit", "prepare", "calibrate", "test", "predict", "replay"):
            cmd.add_argument("--site", required=name != "prepare")
        if name in ("fit", "aggregate"):
            cmd.add_argument("--round", type=int, required=True)
        if name in ("predict", "replay"):
            cmd.add_argument("input", type=Path)
            if name == "predict":
                cmd.add_argument("output", type=Path)
            cmd.add_argument(
                "--rule", choices=["local", "shared", "empirical", "known_mix"], default="local"
            )
            cmd.add_argument("--target", choices=["1%", "5%"], default="1%")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.cmd == "demo":
        path = make_demo(args.directory)
        print(f"Synthetic data only. Config: {path}")
        if args.run:
            run(Config(path))
        return
    if args.cmd == "inspect":
        show(inspect(args.glob, args.label))
        return
    cfg = Config(args.config, args.work)
    runtime(cfg)
    if args.cmd == "prepare":
        results = stage(cfg, [args.site] if args.site else sorted(cfg.sites))
        for m in results:
            show(
                {
                    k: m[k]
                    for k in (
                        "site",
                        "rows",
                        "invalid_numeric",
                        "unknown_categories",
                        "cache_bytes",
                    )
                }
            )
        return
    holds = [norm(args.holdout)] if args.holdout else cfg.holdouts
    if not set(holds) <= set(cfg.holdouts):
        raise ValueError("Holdout must be listed in the configuration")
    if args.cmd in ("run", "preflight"):
        run(cfg, holds, args.cmd == "preflight")
        return
    if len(holds) != 1:
        raise ValueError("Select a single --holdout")
    h = holds[0]
    if args.cmd == "init":
        print(Exchange(cfg, h).init())
    elif args.cmd == "aggregate":
        show(Exchange(cfg, h).aggregate(args.round))
    else:
        client = Client(cfg, args.site, h)
        if args.cmd == "fit":
            show(client.train(args.round))
        if args.cmd == "calibrate":
            show(client.calibrate())
        if args.cmd == "test":
            show(evaluate(client))
        if args.cmd == "replay":
            show(replay(client, args.input, args.rule, args.target))
        if args.cmd == "predict":
            show({"windows": client.predict(args.input, args.output, args.rule, args.target)})
