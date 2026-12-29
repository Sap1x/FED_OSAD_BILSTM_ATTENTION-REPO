![FedEVT-OSAD. Each model learns from 16 families while one stays unseen.](docs/overview.svg)

**Can three clients recognize a ransomware family none of them trained on?** We trained a BiLSTM attention autoencoder with three simulated clients and a global server. We also trained a centralized control on exactly the same windows.

[**Read the 18-page guide**](docs/FedEVT-OSAD-Guide.pdf) · [Architecture](#how-the-three-clients-train) · [All 17 families](#zero-day-detection-and-accuracy-by-family) · [Install](#installation) · [Train](#repeat-the-study) · [Inspect the results](docs/matched-results.json)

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

### Original design · shared encoder

![Original architecture. At each site, a ten-flow window passes through BiLSTM attention to a private decoder and private prototypes. The server returns an aggregated encoder.](docs/architecture.svg)

**Follow the green arrows to see how a client raises an alert.** The two-layer BiLSTM reads ten ordered flows in both directions. Attention weights each step, and the encoder summarizes the window in 80 numbers. The decoder tries to rebuild the window. The client also compares the summary with a learned example of each familiar family, called a prototype. It standardizes both signals and flags the window as unfamiliar when the combined score exceeds its calibrated cutoff.

```text
Novelty score = 0.70 × standardized reconstruction error
              + 0.30 × standardized class uncertainty
```

The 70% and 30% are scoring weights. Detection rates are measured separately on held-out windows. An alert means the pattern looks unfamiliar. Confirming a new attack requires further investigation.

**Follow the blue arrows to see what the server learns.** Each site sends its encoder weights, training-window count and round information. FedAvg gives more weight to sites that trained on more windows. The optional trimmed mean drops extreme values for each parameter before averaging. The server returns one shared encoder. Raw flows, feature statistics, the decoder and prototypes stay at each site in this [earlier design](docs/federation.md).

### Current experiment · full-model FedAvg

![Each of three clients trains for one local epoch. The server averages the encoder, decoder and prototypes and returns the full model to each client.](docs/matched-architecture.svg)

The three simulated clients use disjoint training rows and the same ordered list of 16 familiar families. This lets the server average the **encoder, decoder and prototypes** together. Each client’s weight is proportional to its training-window count. All three receive and verify the updated model after each of 14 rounds. The optimizer stays local.

At the 5% reference rejection target, the [context score](docs/matched.md#scoring-and-calibration) detected **88.82%** of unseen windows on average across the capped study. The original 70/30 scoring rule above reached **26.59%** on the same federated weights.

<details>
<summary><strong>Inside a temporal window · real attention weights from the WannaCry holdout</strong></summary>

![The first two windows cover flows 1 through 10 and 2 through 11. The BiLSTM reads in both directions and attention weights the ten states before projection.](docs/temporal-attention.svg)

Each flow has 18 features. Moving by one flow keeps nine rows in common. The two directions supply 80 values each at every step. Attention takes a weighted sum of those ten states, then the model projects and normalizes that sum to 80 values.

In the saved round-14 model, flow 2 received **10.9%** of the attention in window A and **25.9%** in window B. Its position and surrounding flows changed. These percentages describe how the model combines information. The separate context score for window A was 0.05175, below the 0.13380 cutoff. The model missed that window.

[See the diagrams on pages 4 and 17](docs/FedEVT-OSAD-Guide.pdf) · [Check how the encoder computes attention](fedevt/model.py) · [Inspect the server update](fedevt/matched.py)

</details>

The experiment verified **34 checkpoints**, **238 server aggregations** and **714 post-update client receipts**. The training server receives updates and summary statistics. The offline reference bank requires access to representations from all three clients. This single-host simulation provides no formal privacy guarantee.

## Zero-day detection and accuracy by family

Each row shows one family held out from all three clients. The **1% and 5% targets** set the intended false alert rate on familiar reference windows. **Detection** measures the share of unseen windows flagged as new. **Accuracy** also counts correct decisions on the 231 reference windows in each test.

We used the [context score](docs/matched.md#scoring-and-calibration) with up to 1,200 rows per family. Each family contributes equally to the mean.

| Held-out family | Unseen windows | Zero-day detection at 1% | Zero-day detection at 5% | Accuracy at 1% | Accuracy at 5% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Locky | 1,191 | 100.00% | 100.00% | 90.08% | 90.01% |
| SamSam | 1,191 | 99.83% | 99.83% | 99.86% | 98.87% |
| WannaCry | 1,191 | 81.02% | 81.28% | 84.11% | 84.32% |
| JigSaw | 1,191 | 98.82% | 98.91% | 99.02% | 99.09% |
| Flyper | 1,191 | 100.00% | 100.00% | 100.00% | 100.00% |
| DMALocker | 1,191 | 100.00% | 100.00% | 100.00% | 100.00% |
| APT | 1,191 | 100.00% | 100.00% | 100.00% | 100.00% |
| CryptXXX | 1,191 | 100.00% | 100.00% | 100.00% | 100.00% |
| Razy | 1,191 | 69.94% | 70.45% | 74.82% | 75.25% |
| Globe | 1,191 | 29.47% | 29.81% | 40.93% | 41.21% |
| EDA2 | 1,191 | 83.38% | 83.54% | 86.08% | 86.22% |
| TowerWeb | 1,191 | 80.60% | 80.77% | 83.76% | 83.90% |
| Cryptohitman | 1,191 | 65.49% | 65.66% | 71.10% | 71.24% |
| NoobCrypt | 1,191 | 100.00% | 100.00% | 100.00% | 99.79% |
| CryptoLocker | 779 | 99.36% | 99.74% | 99.50% | 99.80% |
| CryptoLocker2015 | 141 | 100.00% | 100.00% | 100.00% | 99.73% |
| Globev3 | 64 | 100.00% | 100.00% | 100.00% | 100.00% |
| **Mean of 17 families** |  | **88.70%** | **88.82%** | **89.96%** | **89.97%** |

**Why is Locky’s accuracy lower than its detection rate?** At the 5% target, the model caught all 1,191 Locky windows for **100% detection**. It also flagged 142 of 231 familiar SamSam windows by mistake. The 89 correctly retained windows bring accuracy to **90.01%** (1,280 correct decisions out of 1,422).

Moving from 1% to 5% caught **23 more unseen windows** and raised **19 more false alerts**. Mean reference rejection rose from **3.59% to 4.07%**. Only the 5% setting met its target on average. The benchmark contains no benign traffic.

[Illustrated table on page 18](docs/FedEVT-OSAD-Guide.pdf#page=18) · [Family counts](docs/matched.md#family-results) · [Experiment data](docs/matched-results.json)

<details>
<summary><strong>View the 1% and 5% comparison as a chart</strong></summary>

![Zero-day detection and accuracy for the 17 held-out families. Blue bars show the 1% target and green bars show the 5% target. All values appear in the table above.](docs/family-comparison.svg)

</details>

<details>
<summary><strong>Compare the single reference with all 16 familiar families</strong></summary>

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

The repository includes aggregate results and an example of attention weights for two overlapping windows. Source traffic, client-specific statistics, checkpoints and logs stay out of version control.
