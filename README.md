![FedEVT-OSAD. Each fold learns 16 families and keeps one unseen.](docs/overview.svg)

**Can three sites recognise an unfamiliar ransomware family without sending their flow records to a central trainer?** FedEVT-OSAD tests this question with a shared BiLSTM attention encoder, site-specific autoencoder heads and an alert threshold from extreme value theory (EVT).

[**Read the illustrated PDF**](docs/FedEVT-OSAD-Guide.pdf) · [See all 17 folds](docs/study.md) · [Install](#installation) · [Reproduce the run](#repeat-the-study) · [Explore the design](docs/research.md)

## What the model detected

The experiment used **149,043 flows** from **17 ransomware families**. In each fold, all three simulated sites held out the same family, trained for ten FedAvg rounds and then tested whether they could recognise that family as unfamiliar. Each family has equal weight in this table.

| Decision rule | Accuracy | Balanced accuracy | Unseen recall | Known windows flagged |
| :--- | ---: | ---: | ---: | ---: |
| Known mixture, 1% target | 75.80% | 49.52% | 3.41% | 4.38% |
| Known mixture, 5% target | 74.53% | 50.14% | 7.59% | 7.32% |
| Always predict familiar | 78.17% | 50.00% | 0.00% | 0.00% |

**The model struggled to separate new families from familiar ones.** At the 1% target, it detected 6,489 of 148,584 held-out windows across all folds. Its accuracy was 2.37 percentage points below the always-familiar baseline. The target sets a cutoff on validation data. The last column reports what happened on the test rows.

**Zero-day detection at the 5% target.** Moving from 1% to 5% increased mean unseen recall from 3.41% to 7.59%. The observed known rejection rate reached 7.32%. With the original proxy-only calibration, recall was 17.36% and proxy rejection was 12.30%. [Compare both settings](docs/study.md#zero-day-detection-at-the-5-target).

<details>
<summary><strong>See recall and incorrect alerts for each held-out family</strong></summary>

**At the 1% target**

![Recall and known rejection across the 17 holdouts at the 1% target](docs/family-recall.svg)

**At the 5% target**

![Recall and known rejection across the 17 holdouts at the 5% target](docs/family-recall-5pct.svg)

[Open the accessible data table and threshold comparison](docs/study.md#family-results)

</details>

> [!IMPORTANT]
> **A familiar family can still be malicious.** This CSV contains no benign family. The last column counts familiar ransomware windows incorrectly flagged as new. Measuring false alarms on normal traffic requires a separate benign capture.

**Why the 98% target is out of reach on this split.** Some identical ten-flow sequences have opposite test labels within the same site and fold. A deterministic classifier using these inputs would make at least **64,619 errors** in **618,456** pooled decisions. Its best-case accuracy is **89.55% pooled** or **90.45% averaged by family**. [See the calculation and exact counts.](docs/study.md#identical-inputs)

## How a decision is made

![Ten flows enter a BiLSTM and temporal attention. The coordinator averages encoders. The decoder, prototypes and alert decision stay at each site.](docs/architecture.svg)

| Step | What happens |
| --- | --- |
| **1 · Split** | Exclude an entire family across all clients. Split the remaining rows into training, validation and test intervals before creating windows. |
| **2 · Encode** | Move a ten-flow window forward one row at a time. Two bidirectional LSTM layers and attention produce an 80-dimensional representation. |
| **3 · Federate** | Average encoder updates by training-window count. Each client keeps its scaler, LSTM decoder and family prototypes. |
| **4 · Alert** | Combine 70% standardised reconstruction error and 30% prototype uncertainty. Flag the window if its score exceeds the local validation cutoff. |

The experiment simulates three clients on a single host. The [coordinator guide](docs/federation.md) explains the optional exchange of tail summaries, file formats and privacy limitations.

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

The measured study ran on CPU. On an 8 GB Mac, start with one fold. For new studies, `auto` selects CUDA when available and CPU otherwise. Apple Silicon users can try `device: mps` in a separate configuration. For GPU builds, choose the appropriate [PyTorch installer](https://pytorch.org/get-started/locally/) before installing the project. [Package dependencies](pyproject.toml) are declared in one place.

</details>

## First run

**No dataset yet?** Use this small synthetic example to check your installation.

```bash
python -m fedevt demo demo --run
python -m fedevt replay demo/experiment.yaml demo/later.csv --site lab1 --rule known_mix
```

Open the printed path to `report.md`. The replay scores 1,591 windows from an independent generated file, preserving transitions between families. [Read the synthetic example](docs/validation.md) separately from the measured study.

## Repeat the study

Place the original 149,043-row release at `data/final(2).csv`. The runner checks the seven retained inputs, family labels and row order. Run one family first or go straight to the full experiment.

```bash
python scripts/run_ugransome.py "data/final(2).csv" --holdout WannaCry
python scripts/run_ugransome.py "data/final(2).csv" --all
python scripts/run_ugransome.py "data/final(2).csv" --audit
```

The full run resumes completed rounds. Read `runs/ugransome/study-summary.json` for the family mean and pooled decisions, then `runs/ugransome/overlap.json` for repeated sequences. [Study settings, counts and limitations](docs/study.md) explain how to interpret them.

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

[Engineering checks](docs/validation.md) cover the synthetic demonstration and a two-million-row ingestion benchmark. The [study record](docs/study.md) covers the separate federated training run, all 51 client models and the classification limits of this cohort.

## Project background

The semester-seven FedEVT-OSAD project at **Adamas University** was developed by Srijit Paul, Saptarshi Mondal and Saikat Paul, guided by Aninda Kundu. This continuation adds federated training and threshold comparisons to the [original research](https://github.com/Sap1x/FedEVT-OSAD-Federated-Extreme-Value-Theory-Open-Set-Anomaly-Detection-for-Zero-Day-Cyberattacks).

Only aggregate research results are included. Source traffic, client-specific statistics, checkpoints and logs stay out of version control.
