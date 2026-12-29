# Synthetic validation record

For measured results on 149,043 ransomware-family rows, see the [17-family study](study.md). This page documents separate engineering checks with generated data.

The following checks used generated numerical records on Linux with Python 3.12.16, CPU PyTorch 2.16.0, NumPy 2.3.5, pandas 2.2.3 and PyArrow 25.0.1. The experiment used no private captures, malware samples or network traffic.

## Engineering checks

The test suite checks the temporal shape and attention sum, decoder mask, known-label indexing, feature leakage guards, chronological isolation, split counts, numerical PWM behavior, duplicate shards, calibration fallbacks, aggregation rules, stale packets, crash recovery and label-free inference. It also exercises multiple holdouts, virtual sites, one coordinator and three independent client work roots.

```bash
python -m pip install -e '.[dev]'
make check
```

For environments without Make, run the individual commands in the [README](../README.md).

## Large-shard test

```bash
OMP_NUM_THREADS=2 python scripts/benchmark_ingest.py runs/large-trial
```

| Measurement | One synthetic run |
| --- | ---: |
| CSV rows | 2,000,000 |
| Raw CSV bytes | 229,218,990 |
| Encoded width | 18 |
| Cached float32 bytes | 144,000,000 |
| Eligible training windows iterated | 1,288,073 |
| Process peak resident memory | 433.1 MiB |
| Parsing and cache creation | 33.82 s |
| Training-only scaler fit | 0.27 s |
| Window iteration without model execution | 0.81 s |

Peak memory includes the generator, Python runtime and imported libraries. Costs vary with hardware, storage, formats, missingness and width. This benchmark validates a single shard through window generation. The complete 46 GB workload, all-family training time, GPU usage and network throughput remain unmeasured.

## Three-site integration example

```bash
python -m fedevt demo demo --run
```

The generated demo has 34,950 rows across six shards. It uses three sites, two weighted FedAvg rounds, one local epoch each and a single holdout. Each round includes 22,494 training windows. The encoder has 244,881 float32 parameters, or 979,524 bytes before serialization. All three local reference tail fits used 39 excesses from 391 calibration windows apiece.

The table shows performance on the **synthetic example only** at a nominal 1% cutoff. The generator deliberately shifts features and shares its construction across sites. The demo was used while developing the system. These are functional checks, with no independent accuracy claim.

| Negative population | Calibration rule | True positives | False positives | True negatives | False negatives | Accuracy | Recall | Observed rejection of negatives |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference only | Local reference EVT | 2,673 | 52 | 4,721 | 0 | 99.30% | 100.00% | 1.09% |
| All known | Local reference EVT | 2,673 | 1,641 | 4,728 | 0 | 81.85% | 100.00% | 25.77% |
| All known | Known-mixture calibration | 2,660 | 49 | 6,320 | 13 | 99.31% | 99.51% | 0.77% |

The reference-only rule can reject a familiar attack because the decoder was trained to rebuild reference traffic. The known-mixture rule changed that tradeoff and missed 13 unknown windows here. One site's known-mixture fit failed its support check and used the empirical fallback. Two sites kept local cutoffs when the peer blend would have left the fitted support. Report all such fallbacks in real experiments.

No result here establishes a 98% accuracy claim on the anticipated dataset. Confirm family definitions, label provenance, true benign reference traffic and collection boundaries before running a final benchmark.

## Chronological replay

The generator also writes a separate 1,600-row file outside the training globs. The following comparison uses the final flow in each ten-row window as the ground truth, preserving the transitions between traffic classes.

```bash
python -m fedevt replay demo/experiment.yaml demo/later.csv --site lab1 --rule known_mix
```

In the example run, 1,591 windows were scored. Of 280 ending in the withheld class, 272 were detected and eight were missed. Seventy of the 1,311 known windows triggered an unknown alert. This gives **95.10% accuracy**, **97.14% recall** and **5.34% observed rejection of known traffic**. Rejection among reference traffic alone was 0.83%. This site used the empirical fallback for the known mixture. The 1% target did not hold across all known traffic.

The replay uses one site and a different class mix from the pooled family-grouped example. Differences cannot be attributed to window construction alone. Both examples are synthetic.
