# Three-client experiment and research record

[Overview](../README.md) · [Illustrated guide](FedEVT-OSAD-Guide.pdf) · [Counts and metrics](matched-results.json) · [Upper bounds](recall-bounds.json) · [Previous study](study.md)

## Research question

Can we exceed the reported 84.74% mean held-out detection while limiting observed mean reference rejection to 5%? **Yes on a restricted benchmark, with an additional scoring step.** The documented dual signal alone did not recover 84.74%. The gain also did not transfer to the rest of the file under the 5% limit.

The 17-fold result gives each family one vote. For each fold the score is the fraction of windows from the withheld family flagged as unfamiliar. An alert does not predict the family's name. The **reference** is Locky unless it is held out, in which case it is SamSam. The **all-known** population includes all 16 ransomware families available to the training fold, including that reference. Benign traffic is absent.

## Paired results

Each comparison uses the same initialization, training rows, windows and budget of 14 passes. The centralized trainer shuffles the union of client windows. The federated trainer maintains three local optimizers and averages parameters once per round. Cells are **mean unseen recall / observed rejection**. The rejection denominator is the population named in the first column.

| Calibration and test population | Rule | Central 1% | Federated 1% | Central 5% | Federated 5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single reference | Dual signal | 28.46% / 7.41% | 25.12% / 3.97% | 34.43% / 8.81% | 26.59% / 4.30% |
| Single reference | Embedding distance | 85.61% / 10.03% | 87.86% / 5.30% | 87.67% / 21.42% | 89.37% / 18.97% |
| Single reference | Embedding + residual | 76.75% / 5.25% | 88.16% / 3.59% | 88.49% / 7.92% | 88.49% / 4.02% |
| Single reference | With context | 88.67% / 4.18% | 88.70% / 3.59% | 88.89% / 6.70% | 88.82% / 4.07% |
| All known | Dual signal | 2.42% / 1.47% | 2.09% / 0.24% | 8.34% / 5.42% | 7.86% / 3.98% |
| All known | Embedding distance | 2.11% / 1.43% | 0.26% / 0.62% | 4.96% / 4.74% | 2.42% / 3.91% |
| All known | Embedding + residual | 1.24% / 0.45% | 2.49% / 0.38% | 5.48% / 4.16% | 5.62% / 3.78% |
| All known | With context | 0.48% / 0.54% | 1.55% / 0.57% | 3.18% / 2.41% | 3.35% / 3.04% |

With the context score, the 17-fold reference comparison was 88.82% / 4.07% federated and 88.89% / 6.70% centralized. The 0.07-point recall difference is descriptive. There was one seed and no independent replication. With the same federated weights and a reference cutoff, the dual signal reached 26.59% and the bank comparison reached 88.49%. Context added 0.33 percentage points. Embeddings alone exceeded the rejection budget.

**Selection matters.** We explored distance combinations on training and validation subsets, then evaluated the listed scoring variants. We highlight the highest measured federated reference recall with mean observed rejection at most 5%. This is an exploratory comparison on a previously studied dataset. An independent cohort is required to confirm the selected method. We did not use a test score quantile to choose any cutoff.

**What if we keep the single-reference cutoff but count all familiar attacks?** The context model still detects 88.82% of unseen windows, but now incorrectly flags 77.16% of familiar windows. Its balanced accuracy falls to 55.83%. Recalibrating on all known validation windows gives 3.35% recall at 3.04% rejection. This second decision rule is `context_mix`. It has a different cutoff.

## Family results

The first table uses the single-reference context score. Only the first 1,200 rows per family participate, with smaller families retained intact. Each fold has 231 reference test windows. All counts are window decisions, not incidents.

| Held out | CSV rows | Unseen | 1% hits | 1% recall | 5% hits | 5% misses | 5% recall | Ref. alerts | Ref. rejected | Accuracy | Balanced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Locky | 25,062 | 1,191 | 1,191 | 100.00% | 1,191 | 0 | 100.00% | 142 | 61.47% | 90.01% | 69.26% |
| SamSam | 19,657 | 1,191 | 1,189 | 99.83% | 1,189 | 2 | 99.83% | 14 | 6.06% | 98.87% | 96.89% |
| WannaCry | 16,110 | 1,191 | 965 | 81.02% | 968 | 223 | 81.28% | 0 | 0.00% | 84.32% | 90.64% |
| JigSaw | 13,712 | 1,191 | 1,177 | 98.82% | 1,178 | 13 | 98.91% | 0 | 0.00% | 99.09% | 99.45% |
| Flyper | 12,014 | 1,191 | 1,191 | 100.00% | 1,191 | 0 | 100.00% | 0 | 0.00% | 100.00% | 100.00% |
| DMALocker | 11,360 | 1,191 | 1,191 | 100.00% | 1,191 | 0 | 100.00% | 0 | 0.00% | 100.00% | 100.00% |
| APT | 9,730 | 1,191 | 1,191 | 100.00% | 1,191 | 0 | 100.00% | 0 | 0.00% | 100.00% | 100.00% |
| CryptXXX | 9,335 | 1,191 | 1,191 | 100.00% | 1,191 | 0 | 100.00% | 0 | 0.00% | 100.00% | 100.00% |
| Razy | 7,862 | 1,191 | 833 | 69.94% | 839 | 352 | 70.45% | 0 | 0.00% | 75.25% | 85.22% |
| Globe | 7,373 | 1,191 | 351 | 29.47% | 355 | 836 | 29.81% | 0 | 0.00% | 41.21% | 64.90% |
| EDA2 | 6,054 | 1,191 | 993 | 83.38% | 995 | 196 | 83.54% | 0 | 0.00% | 86.22% | 91.77% |
| TowerWeb | 4,381 | 1,191 | 960 | 80.60% | 962 | 229 | 80.77% | 0 | 0.00% | 83.90% | 90.39% |
| Cryptohitman | 4,134 | 1,191 | 780 | 65.49% | 782 | 409 | 65.66% | 0 | 0.00% | 71.24% | 82.83% |
| NoobCrypt | 1,248 | 1,191 | 1,191 | 100.00% | 1,191 | 0 | 100.00% | 3 | 1.30% | 99.79% | 99.35% |
| CryptoLocker | 788 | 779 | 774 | 99.36% | 777 | 2 | 99.74% | 0 | 0.00% | 99.80% | 99.87% |
| CryptoLocker2015 | 150 | 141 | 141 | 100.00% | 141 | 0 | 100.00% | 1 | 0.43% | 99.73% | 99.78% |
| Globev3 | 73 | 64 | 64 | 100.00% | 64 | 0 | 100.00% | 0 | 0.00% | 100.00% | 100.00% |

Of the 160 reference alerts, 142 came from the Locky holdout and 14 came from the SamSam holdout. The 16 folds with a fixed Locky reference average 88.12% recall and 0.49% rejection. Eleven folds exceed 84.74% recall. Nine do so while meeting 5% reference rejection individually.

**WannaCry example.** Of 1,191 unseen windows, 968 were flagged and 223 were missed. The 231 reference windows were all retained. Recall is 968 / 1,191 = 81.28%. Accuracy is (968 + 231) / 1,422 = 84.32%. Balanced accuracy is (81.28% + 100%) / 2 = 90.64%. The 17-fold mean recall is 88.82%. Pooled recall is 15,396 / 17,658 = 87.19%, which gives larger families more weight.

### All familiar families as negatives

This table uses the same trained models with cutoffs calibrated on all known validation windows. The last two columns show the original dual signal for comparison. Each cutoff has its own observed rejection rate.

| Held out | Known | Context hits | Misses | Known alerts | Recall | Rejected | Accuracy | Balanced | Dual recall | Dual rejected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Locky | 3,177 | 66 | 1,125 | 488 | 5.54% | 15.36% | 63.07% | 45.09% | 2.52% | 8.31% |
| SamSam | 3,177 | 35 | 1,156 | 79 | 2.94% | 2.49% | 71.73% | 50.23% | 6.13% | 2.86% |
| WannaCry | 3,177 | 0 | 1,191 | 73 | 0.00% | 2.30% | 71.06% | 48.85% | 10.33% | 5.57% |
| JigSaw | 3,177 | 196 | 995 | 73 | 16.46% | 2.30% | 75.55% | 57.08% | 18.30% | 1.89% |
| Flyper | 3,177 | 51 | 1,140 | 74 | 4.28% | 2.33% | 72.21% | 50.98% | 13.01% | 3.18% |
| DMALocker | 3,177 | 6 | 1,185 | 66 | 0.50% | 2.08% | 71.36% | 49.21% | 2.52% | 4.53% |
| APT | 3,177 | 0 | 1,191 | 82 | 0.00% | 2.58% | 70.86% | 48.71% | 1.26% | 3.75% |
| CryptXXX | 3,177 | 0 | 1,191 | 86 | 0.00% | 2.71% | 70.76% | 48.65% | 0.00% | 3.37% |
| Razy | 3,177 | 14 | 1,177 | 82 | 1.18% | 2.58% | 71.18% | 49.30% | 34.84% | 3.24% |
| Globe | 3,177 | 0 | 1,191 | 72 | 0.00% | 2.27% | 71.09% | 48.87% | 2.85% | 4.22% |
| EDA2 | 3,177 | 0 | 1,191 | 75 | 0.00% | 2.36% | 71.02% | 48.82% | 0.00% | 3.65% |
| TowerWeb | 3,177 | 0 | 1,191 | 25 | 0.00% | 0.79% | 72.16% | 49.61% | 3.69% | 5.76% |
| Cryptohitman | 3,177 | 0 | 1,191 | 73 | 0.00% | 2.30% | 71.06% | 48.85% | 0.00% | 3.37% |
| NoobCrypt | 3,177 | 0 | 1,191 | 103 | 0.00% | 3.24% | 70.38% | 48.38% | 3.78% | 3.40% |
| CryptoLocker | 3,260 | 203 | 576 | 44 | 26.06% | 1.35% | 84.65% | 62.35% | 34.40% | 3.22% |
| CryptoLocker2015 | 3,387 | 0 | 141 | 85 | 0.00% | 2.51% | 93.59% | 48.75% | 0.00% | 4.43% |
| Globev3 | 3,403 | 0 | 64 | 73 | 0.00% | 2.15% | 96.05% | 48.93% | 0.00% | 2.91% |

## Stress test beyond 1,200 rows

Every checkpoint, feature transformation, bank and cutoff was frozen. The remaining 131,232 rows supplied 131,106 unseen windows in 14 eligible folds. CryptoLocker, CryptoLocker2015 and Globev3 had no remainder. Every eligible family was also tested as a familiar family in the other folds. We never joined a prefix to a suffix when forming a window. We cached exact repeated inputs for inference while keeping their full counts. There were 19,796 distinct windows in this part.

| Held out | Unseen | Hits | Ref. recall | Ref. rejected | All-known recall | All-known rejected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Locky | 23,853 | 19,909 | 83.47% | 84.89% | 12.29% | 9.37% |
| SamSam | 18,448 | 14,423 | 78.18% | 78.20% | 3.62% | 5.57% |
| WannaCry | 14,901 | 11,219 | 75.29% | 78.13% | 4.19% | 5.06% |
| JigSaw | 12,503 | 10,629 | 85.01% | 78.80% | 7.20% | 4.90% |
| Flyper | 10,805 | 8,317 | 76.97% | 78.51% | 4.94% | 2.72% |
| DMALocker | 10,151 | 8,855 | 87.23% | 78.98% | 7.95% | 4.78% |
| APT | 8,521 | 7,566 | 88.79% | 79.69% | 7.25% | 5.00% |
| CryptXXX | 8,126 | 6,934 | 85.33% | 80.41% | 7.41% | 4.93% |
| Razy | 6,653 | 5,037 | 75.71% | 79.17% | 2.99% | 5.41% |
| Globe | 6,164 | 4,707 | 76.36% | 78.92% | 9.56% | 3.98% |
| EDA2 | 4,845 | 4,403 | 90.88% | 78.34% | 0.00% | 5.23% |
| TowerWeb | 3,172 | 3,052 | 96.22% | 78.14% | 1.26% | 4.86% |
| Cryptohitman | 2,925 | 2,373 | 81.13% | 78.08% | 1.06% | 4.98% |
| NoobCrypt | 39 | 39 | 100.00% | 81.03% | 61.54% | 6.89% |

At the reference cutoff the remainder averaged **84.33% detection with 79.38% rejection**. The all-known calibration averaged **9.38% detection with 5.26% rejection**. Neither met the objective. This is a within-file distribution shift check. The CSV has no verified event timestamp. For example, the 240 rows in the initial Locky test all carry APSF, while the remaining 23,862 Locky rows include only 2,538 with APSF.

Combining the prefix test and remaining rows within each of 17 folds gives 86.62% / 78.64% for the reference comparison and 5.45% / 5.28% for the known comparison. Training used the prefix only. This differs from the previous full-file training run. None of these figures measures false alarms on ordinary traffic.

## How to reproduce the design

### Data and split

- The fixed [cohort loader](../scripts/run_ugransome.py) verifies the ordered projection of 149,043 rows and the family vocabulary. The [runner](../scripts/run_matched.py) retains up to 1,200 rows per family, leaving 17,811. Family directs the split and supervised loss, never a model input. Grouping test flows by family is a benchmark assumption that cannot be made by a live detector.
- Use duration (Time), Clusters, BTC, USD, Netflow_Bytes, Protocol (spelled Protcol in the CSV) and Flag. Apply log1p to nonnegative duration, BTC, USD and byte counts. Impute invalid numeric values with the training mean. Standardize the five numeric channels using merged client counts, sums and squared sums. Keep thirteen fixed one-hot slots for protocol and flag. The reference bank therefore relies on context fields including USD that may be unavailable or misleading in a live system.
- For each familiar family with n rows, use the last max(10, floor(0.20n)) for testing and the preceding max(10, floor(0.10n)) for validation. Divide the rest into three contiguous training blocks, rotating assignment by family. Use within-block ten-flow windows with stride one. The same window set feeds the centralized control. A full-sized reference yields 813 training, 111 validation and 231 test windows. A held-out family with n selected rows yields n − 9 windows.
- Neither the withheld family nor known test rows enter the fitted scaler, optimizers, bank or thresholds of that fold. Identical input sequences can still recur under different labels. Dataset labels are required for the offline split.

### Training and synchronization

The existing [backbone and four-term loss](../fedevt/model.py) are unchanged. The shared model contains a two-layer BiLSTM with 80 units per direction, additive attention, 80-dimensional projection, LSTM decoder and 16 prototypes. The [server](../fedevt/matched.py) weights **every** floating-point tensor by the number of local training windows. All sites use the same reference-first vocabulary, so a prototype row always represents the same family. Each client retains its AdamW state across rounds. No optimizer state is averaged.

Seed 42, one local epoch for each of 14 rounds, batch size 128, learning rate 0.001, weight decay 0.00001, clipping at 1.0 and dropout 0.20. The loss weights are 1.2 for classification, 1.2 for reference-only reconstruction, 0.03 for prototype separation and 0.02 for compactness. Each mode saw 2,689,792 training-window visits over 17 folds. The final round is used in every fold.

Three simulated clients run on a single host. The server checks updates and broadcasts the aggregated model, including after the final round. The logs record a hash for each local update and each broadcast receipt. The release check validates the continuity of these hashes and the final state. These checks establish consistency. They cannot protect against malicious clients. Each full state has 357,779 FP32 values. An initial download for three clients and 14 upload/download cycles amount to 118.74 MiB per fold before overhead.

### Scoring and calibration

The [evaluation code](../fedevt/matched_eval.py) freezes the network. There are four scores and two calibration populations.

1. `dual` uses the original 70% standardized mean squared reconstruction error and 30% standardized prototype uncertainty, where uncertainty equals one minus the maximum known-class probability. Standardization uses the reference validation scores.
2. `embedding` averages the three shortest root-mean-square distances between the query embedding and the reference bank.
3. `memory` combines 70% embedding distance and 30% distance between mean signed reconstruction residual vectors before finding the three closest reference windows.
4. `context` multiplies memory by `((B + 0.01) / (R + 0.01)) ** 0.25`. R and B are mean Gaussian similarities, with bandwidth 0.25, to reference windows and non-reference training windows respectively. Context features are mean protocol and flag indicators and standardized log USD.

The offline evaluator uses representations from three training clients and the reference validation portion. When scoring any entry in the reference bank, the evaluator excludes itself and every neighbour sharing a row. Validation entries may support one another outside this exclusion. These correlated scores do not offer an independent coverage guarantee. The bank and the background context statistics require private training information. A distributed evaluation protocol would need separate privacy protections.

The [EVT code](../fedevt/evt.py) fits a generalized Pareto distribution to excesses above the 90th percentile using probability-weighted moments. Validation requires at least 10 excesses. This is a small-sample experiment with typically 11 excesses. If estimation fails, the empirical higher 95th or 99th percentile is used. Five context validation fits fell back. The bank-based reference rules use the larger of the validation cutoff and a training floor fitted on overlap-excluded scores with at least 30 excesses. The `_mix` variants fit the validation tail across all familiar families without a training floor. An alert requires a score strictly greater than the cutoff.

### Why 84.74%, 7.59% and 90.45% differ

The semester-seven report, Table 5.2, provided a 17-family reference of 84.74%. Supporting materials specify a cap. The original verification example used 831 calibration observations with 83 in the tail, while 120 validation rows give 111 windows under the stated split. A single 840-row training segment would yield 831. We cannot determine from those counts alone how the historical run calibrated. The exact final Phase 2 checkpoint and indices were unavailable. This study reconstructs the documented settings with explicit client boundaries.

The older 7.59% result used all 149,043 rows with a different partition, personalized heads and all-known calibration. Its 90.45% number is a ceiling on mean accuracy. In that split the same seven fields sometimes give identical windows with opposing labels in the same fold and site.

The [budget audit](../scripts/audit_budget.py) gives an optimistic upper bound on recall for a fixed decision per input within site and fold. For group g in fold f, let U and K be the numbers of unseen and known occurrences. Divide U by the total unseen count in that fold and by 17 to obtain the contribution to mean recall. Do the analogous calculation for K to obtain the cost in mean rejection. Flag zero-cost groups, then take groups from highest gain per cost down, allowing a fractional final group. Even this label-aware relaxation gives [82.74%](recall-bounds.json) at 5% actual mean known rejection in the **previous uncapped split**. This bound does not apply to a different split, additional information or a violated budget. The audit has no role in training or threshold selection.

## Reproduction

Follow the [installation and training commands](../README.md#installation). The measured environment was Linux CPU, Python 3.12.16, PyTorch 2.16.0+cpu, pandas 2.2.3, NumPy 2.3.5, PyArrow 25.0.1 and PyYAML 6.0.3. Launch from the repository root. Use one worker by default or increase the number to train independent folds concurrently. CPU kernels and floating-point differences can affect exact scores across machines.

| File under the run directory | What to inspect |
| --- | --- |
| `federated/<family>/run.json` | Ordered classes, training scaler, window counts, per-round losses and checksums |
| `federated/<family>/weights.pt` | Final global state dictionary. Load trusted checkpoints with `weights_only=True` |
| `federated/<family>/thresholds.json` | Standardization, fitted tails, fallbacks and cutoffs |
| `federated/summary.json` | Family-level and aggregate counts for every rule |
| `central/summary.json` | Matched pooled-training control |
| `replay.json` | Suffix-only and combined tests without refitting |
| `verified.json` | Aggregate export after verifying both sets of checkpoints |

The scoring command takes a single ordered CSV recording and carries nine rows between chunks. The original file rebuilds the bank locally. For the same 1,200-row WannaCry segment with family labels removed, the alert count was 968. Recording boundaries must be preserved. Family labels cannot define windows at deployment.

Before claiming generalization, evaluate a frozen protocol on a new, timestamped, duplicate-controlled dataset with benign traffic, distinct clients and several independent runs. Track alerts per hour and time to first detection alongside family recall. Neither the proposed 46 GB cohort nor live benign traffic was part of this experiment.
