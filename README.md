![FedEVT-OSAD. Each model learns from 16 families while one stays unseen.](docs/overview.svg)

**Can three clients recognize a ransomware family none of them trained on?** We trained a BiLSTM attention autoencoder with three simulated clients and a global server. We also trained a centralized control on exactly the same windows.

[**Read the 16-page guide**](docs/FedEVT-OSAD-Guide.pdf) · [All 17 families](docs/matched.md#family-results) · [Install](#installation) · [Train](#repeat-the-study) · [Inspect the results](docs/matched-results.json)

## What the detector learned

**88.82% mean detection with 4.07% reference rejection** on the capped, single-reference benchmark. This clears the historical 84.74% figure by 4.08 percentage points with a new scoring rule. Beyond the cap, the same rule rejected **79.38%** of reference windows. It failed the 5% budget on that test.

| Federated experiment at the 5% target | Unseen recall | Incorrectly flagged | Balanced accuracy |
| :--- | ---: | ---: | ---: |
| Original dual signal · capped reference | 26.59% | 4.30% | 61.14% |
| Embedding and residuals · capped reference | 88.49% | 4.02% | 92.23% |
| **With context · capped reference** | **88.82%** | **4.07%** | **92.37%** |
| Same cutoff · remaining rows, 14 families | 84.33% | 79.38% | 52.47% |
| Context recalibrated on all familiar families · capped | 3.35% | 3.04% | 50.16% |
| Dual signal calibrated on all familiar families · capped | 7.86% | 3.98% | 51.94% |

> [!IMPORTANT]
> **What counts as an incorrect flag?** The CSV contains ransomware only. The reference is Locky, or SamSam when Locky is held out. Under the single-reference cutoff, 77.16% of **all** familiar ransomware windows were flagged as new on average. Real false alarms on benign traffic remain unmeasured.

The original study used up to 1,200 rows per family. The [previous full-file experiment](docs/study.md) measured **7.59%** against all familiar families. These experiments ask different questions. The [paired comparison](docs/matched.md#paired-results) separates the effect of federation from the effect of scoring.

## How the three clients train

![All three clients train locally. The server averages the full model and returns identical parameters after each round.](docs/matched-architecture.svg)

1. **Hold one family out everywhere.** Split the 16 remaining families before forming windows. Assign disjoint contiguous training blocks to each client.
2. **Learn from ten flows at a time.** Two bidirectional LSTM layers and attention produce an 80-dimensional representation. A decoder reconstructs the input and prototypes represent familiar families.
3. **Synchronize the full model.** The server weights each update by the client’s training-window count. Every client verifies its received parameters before the next round.
4. **Freeze, calibrate and test.** An offline evaluator compares the original dual signal with three reference-based alternatives. It uses training and validation information for the cutoffs and counts test errors separately.

The experiment verified **34 checkpoints**, **238 server aggregations** and **714 post-update client receipts**. The training server receives updates and summary statistics. The offline reference bank requires access to representations from all three clients. This single-host simulation provides no formal privacy guarantee.

<details>
<summary><strong>Compare every held-out family</strong></summary>

![Per-family recall at independently fitted reference and all-known cutoffs, plus observed reference rejection.](docs/matched-recall.svg)

WannaCry produced **968 hits and 223 misses** in 1,191 windows at the reference cutoff. Globe had the lowest recall at 29.81%. The Locky holdout flagged 142 of 231 SamSam reference windows. [Open all counts and both targets](docs/matched.md#family-results).

</details>

## Installation

Use Python 3.11 or 3.12. Run these commands in Terminal on macOS or Linux.

```bash
git clone https://github.com/Sap1x/FED_OSAD_BILSTM_ATTENTION-REPO.git
cd FED_OSAD_BILSTM_ATTENTION-REPO
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m fedevt --help
```

<details>
<summary><strong>Windows, Apple Silicon and GPU setup</strong></summary>

In Windows PowerShell, use the following commands after cloning and opening the project directory.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m fedevt --help
```

The measured study ran on CPU. On an 8 GB Mac, start with one fold. For the separate large-dataset pipeline, `auto` selects CUDA when available and CPU otherwise. Apple Silicon users can try `device: mps` in a separate configuration. For GPU builds, choose the appropriate [PyTorch installer](https://pytorch.org/get-started/locally/) before installing the project. [Package dependencies](pyproject.toml) are declared in one place.

</details>

## Repeat the study

Start in the cloned directory. Place the original CSV in `data/`. The matched runner checks its retained features, family labels and row order before it trains. It runs on the CPU. Start with one worker on an 8 GB laptop.

### 1. Train one held-out family

```bash
DATA="data/final(2).csv"
RUN="runs/matched"
python -m scripts.run_matched "$DATA" --output "$RUN" --mode federated --holdout WannaCry
```

Check `runs/matched/federated/WannaCry/` for the global weights, training log and cutoffs. The single-fold summary is `federated/partial-WannaCry.json`.

### 2. Train all 17 pairs and test beyond the cap

```bash
python -m scripts.run_matched "$DATA" --output "$RUN" --workers 1
python -m scripts.replay_remainder "$DATA" --output "$RUN"
python -m scripts.summarize_matched "$RUN" --include-replay --output "$RUN/verified.json"
python -m scripts.audit_budget "$DATA" --output "$RUN/bounds.json"
```

Completed folds are verified and reused. An interrupted fold restarts. For existing checkpoints, add `--stage evaluate` to the first command. Use a clean output directory for protocol changes. [Read the run and file guide](docs/matched.md#reproduction).

### 3. Inspect an ordered recording

```bash
python -m scripts.score_matched "$DATA" data/new.csv --output "$RUN" \
  --holdout WannaCry --rule context --target 5% --save "$RUN/alerts.csv"
```

Use one continuous recording with the same seven input columns. The command rebuilds the reference bank from the private benchmark, ignores incoming family labels and preserves windows across CSV chunks. Alerts alone cannot measure recall.

<details>
<summary><strong>Reproduce the prior uncapped, personalized experiment</strong></summary>

```bash
python scripts/run_ugransome.py "data/final(2).csv" --all
python scripts/run_ugransome.py "data/final(2).csv" --audit
```

The previous pipeline shares encoders while retaining site-specific decoders and prototypes. Its [study record](docs/study.md) and [coordinator guide](docs/federation.md) explain the distinct settings.

</details>

## Try a synthetic example

**No dataset yet?** Use this small synthetic example to check your installation.

```bash
python -m fedevt demo demo --run
python -m fedevt replay demo/experiment.yaml demo/later.csv --site lab1 --rule known_mix
```

Open the printed path to `report.md`. The replay scores 1,591 windows from an independent generated file, preserving transitions between families. [Read the synthetic example](docs/validation.md) separately from the measured study.

## Large datasets

Different release or new capture? Start with the [schema and storage guide](docs/large-datasets.md). CSV, compressed CSV and Parquet are supported. The loader stores each transformed row once and constructs overlapping windows on demand. The planned 46 GB collection remains unevaluated.

<details>
<summary><strong>Inspect shards, audit the split and try a pilot</strong></summary>

```bash
python -m fedevt inspect 'data/incoming/**/*'
python -m fedevt inspect 'data/incoming/**/*' --label 'Label'
cp configs/flows.yaml configs/study.local.yaml
```

Replace the example labels, file patterns and feature fields in the copied YAML. Then choose a real family in place of `FamilyA`.

```bash
python -m fedevt prepare configs/study.local.yaml --work runs/study
python -m fedevt preflight configs/study.local.yaml --work runs/study
python -m fedevt run configs/study.local.yaml --work runs/study --holdout FamilyA
```

For real-time evaluation, reserve a later capture and [replay it in arrival order](docs/start-here.md#8-validate-on-a-later-recording). Family-grouped offline windows depend on labels and do not measure live performance.

</details>

## Verification

```bash
python -m pip install -e '.[dev]'
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

[Engineering checks](docs/validation.md) cover the synthetic demonstration and a two-million-row ingestion benchmark. The [matched experiment](docs/matched.md) includes a control for centralized training, label-free replay and [upper bounds at fixed rejection budgets](docs/recall-bounds.json).

## Project background

The semester-seven FedEVT-OSAD project at **Adamas University** was developed by Srijit Paul, Saptarshi Mondal and Saikat Paul, guided by Aninda Kundu. This continuation adds federated training and threshold comparisons to the [original research](https://github.com/Sap1x/FedEVT-OSAD-Federated-Extreme-Value-Theory-Open-Set-Anomaly-Detection-for-Zero-Day-Cyberattacks).

Only aggregate research results are included. Source traffic, client-specific statistics, checkpoints and logs stay out of version control.
