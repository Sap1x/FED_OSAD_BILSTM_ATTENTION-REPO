# Earlier full-file study · shared encoder and personalized heads

This page preserves the earlier uncapped experiment. For the three-client matched comparison, see [the new study](matched.md).

[Project overview](../README.md) · [Illustrated handbook](FedEVT-OSAD-Guide.pdf) · [Machine-readable results](study-results.json) · [Repeat the study](#repeat-the-study)

**Question.** Can a model trained on 16 ransomware families recognise the 17th as unfamiliar? We rotated the holdout across all 17 families. Each experiment began from a fresh initialisation and used three simulated clients. The primary threshold used validation windows from all familiar families and a 1% rejection target.

**Result.** Mean accuracy was **75.80%**, balanced accuracy **49.52%** and unseen recall **3.41%**. A rule that always answers “familiar” has a mean accuracy of 78.17% with zero recall. The model missed most unseen windows. The file contains ransomware only, so normal-traffic false alarms remain unmeasured.

## What the numbers count

| Pooled decisions | Flagged as unseen | Kept as familiar | Total |
| --- | ---: | ---: | ---: |
| Unseen family | 6,489 hits | 142,095 misses | 148,584 |
| Familiar families | 20,309 incorrect alerts | 449,563 correct | 469,872 |

Across **618,456** window decisions, pooled accuracy was 73.74%, balanced accuracy 50.02%, precision 24.21%, recall 4.37% and F1 7.40%. Pooled totals give larger folds more influence. Known windows recur in other folds, and neighbouring windows share nine rows. These are dependent observations.

The main comparison pools counts across the three clients **within each fold**. It then averages the 17 fold rates equally. Balanced accuracy gives equal weight to unseen recall and the proportion of known windows correctly retained. The separate 16-way prototype classifier correctly named 15.78% of familiar windows on average.

## Family results

![Held-out family recall compared with known-window rejection](family-recall.svg)

At the 1% calibration target, hits are held-out windows flagged as unseen. Incorrect alerts are known windows flagged as unseen. Rejection divides the latter by all tested known windows.

| Held out | Unseen | Hits | Incorrect alerts | Recall | Rejection | Accuracy | Balanced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Locky | 25,035 | 2,733 | 2,737 | 10.92% | 11.23% | 49.33% | 49.85% |
| SamSam | 19,630 | 275 | 1,373 | 1.40% | 5.39% | 54.03% | 48.00% |
| WannaCry | 16,083 | 238 | 460 | 1.48% | 1.76% | 61.41% | 49.86% |
| JigSaw | 13,685 | 475 | 1,723 | 3.47% | 6.47% | 62.98% | 48.50% |
| Flyper | 11,987 | 282 | 370 | 2.35% | 1.37% | 69.02% | 50.49% |
| DMALocker | 11,333 | 370 | 1,722 | 3.26% | 6.35% | 67.01% | 48.46% |
| APT | 9,703 | 273 | 338 | 2.81% | 1.23% | 73.71% | 50.79% |
| CryptXXX | 9,308 | 286 | 1,144 | 3.07% | 4.16% | 72.40% | 49.46% |
| Razy | 7,835 | 257 | 866 | 3.28% | 3.11% | 76.32% | 50.08% |
| Globe | 7,346 | 390 | 1,371 | 5.31% | 4.91% | 76.39% | 50.20% |
| EDA2 | 6,027 | 394 | 1,678 | 6.54% | 5.95% | 78.63% | 50.29% |
| TowerWeb | 4,354 | 248 | 1,066 | 5.70% | 3.74% | 84.27% | 50.98% |
| Cryptohitman | 4,107 | 251 | 827 | 6.11% | 2.89% | 85.67% | 51.61% |
| NoobCrypt | 1,221 | 0 | 1,080 | 0.00% | 3.71% | 92.42% | 48.15% |
| CryptoLocker | 761 | 17 | 1,187 | 2.23% | 4.06% | 93.56% | 49.09% |
| CryptoLocker2015 | 123 | 0 | 1,013 | 0.00% | 3.45% | 96.15% | 48.28% |
| Globev3 | 46 | 0 | 1,354 | 0.00% | 4.61% | 95.24% | 47.69% |

**Worked example.** WannaCry has 16,110 flows. All three clients hold it out, leaving 5,370 rows per client. Each client scores 5,361 complete windows. The model detected 238 of 16,083 and missed 15,845. It wrongly flagged 460 of 26,172 familiar windows.

## Zero-day detection at the 5% target

![Held-out family recall and observed rejection at the 5% target](family-recall-5pct.svg)

The 5% setting is a validation target. It does not guarantee a 5% test rejection rate. Both settings use the same trained models.

| Evaluation | Detection at 1% | Detection at 5% | Measured rejection at 5% |
| --- | ---: | ---: | ---: |
| All known, 17 folds | 3.41% | 7.59% | 7.32% |
| Proxy, all 17 folds | 15.49% | 17.36% | 12.30% |
| Proxy, 16 folds with Locky fixed | 14.55% | 16.39% | 10.85% |

With all familiar families included, the 5% setting caught **13,054 of 148,584 unseen windows** and incorrectly flagged **34,049 of 469,872 known windows**. This added 6,565 correct detections and 13,740 incorrect alerts compared with the 1% setting. The 5% pooled accuracy was 72.58%. The equal-family mean was 74.53%.

<details>
<summary><strong>All 17 folds at the 5% target</strong></summary>

| Held out | Hits | Recall | Known rejection | Accuracy | Proxy recall | Proxy rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Locky | 3,431 | 13.70% | 15.05% | 48.85% | 32.84% | 35.44% |
| SamSam | 775 | 3.95% | 8.76% | 53.24% | 15.78% | 16.11% |
| WannaCry | 1,381 | 8.59% | 6.25% | 61.34% | 9.02% | 5.03% |
| JigSaw | 802 | 5.86% | 8.41% | 62.50% | 31.06% | 18.03% |
| Flyper | 1,027 | 8.57% | 6.47% | 67.40% | 12.77% | 5.13% |
| DMALocker | 686 | 6.05% | 8.85% | 66.07% | 21.52% | 18.11% |
| APT | 1,532 | 15.79% | 3.39% | 75.50% | 13.63% | 3.75% |
| CryptXXX | 453 | 4.87% | 6.73% | 70.93% | 13.28% | 5.52% |
| Razy | 743 | 9.48% | 7.53% | 74.24% | 22.90% | 7.32% |
| Globe | 650 | 8.85% | 7.65% | 74.96% | 25.32% | 19.88% |
| EDA2 | 819 | 13.59% | 7.37% | 78.71% | 27.28% | 19.68% |
| TowerWeb | 384 | 8.82% | 6.83% | 82.00% | 20.05% | 16.65% |
| Cryptohitman | 260 | 6.33% | 3.88% | 84.84% | 19.48% | 5.68% |
| NoobCrypt | 0 | 0.00% | 7.76% | 88.53% | 1.80% | 7.26% |
| CryptoLocker | 111 | 14.59% | 7.19% | 90.83% | 28.38% | 6.02% |
| CryptoLocker2015 | 0 | 0.00% | 6.38% | 93.23% | 0.00% | 7.00% |
| Globev3 | 0 | 0.00% | 5.94% | 93.91% | 0.00% | 12.49% |

The first four numeric columns use the all-known comparison. The final two use reference-only thresholds.

</details>

Table 5.2 of the earlier minor project reported 84.74% detection at the 5% target for its 17-fold centralised experiment. That figure belongs to the previous capped study. The new study changed the training population, federation and validation intervals together.

## Threshold comparison

All rows use the same frozen weights and standardised dual score. The target controls the validation cutoff. The rejection column records the measured negative-class rate at test time.

| Test negatives · calibration · target | Accuracy | Balanced | Recall | Rejection | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| All known · mixture · 1% | 75.80% | 49.52% | 3.41% | 4.38% | 5.54% |
| All known · mixture · 5% | 74.53% | 50.14% | 7.59% | 7.32% | 10.72% |
| All known · reference EVT · 1% | 70.33% | 49.95% | 15.49% | 15.58% | 16.92% |
| All known · reference EVT · 5% | 69.10% | 49.75% | 17.36% | 17.86% | 18.15% |
| Proxy · reference EVT · 1% | 52.86% | 52.80% | 15.49% | 9.89% | 23.97% |
| Proxy · reference EVT · 5% | 53.04% | 52.53% | 17.36% | 12.30% | 26.10% |
| Proxy · peer blend · 1% | 52.84% | 52.79% | 15.48% | 9.90% | 23.96% |
| Proxy · peer blend · 5% | 53.03% | 52.53% | 17.36% | 12.30% | 26.10% |
| Proxy · empirical · 1% | 52.95% | 52.86% | 15.49% | 9.76% | 24.00% |
| Proxy · empirical · 5% | 53.01% | 52.56% | 17.29% | 12.17% | 26.02% |

- **All known** includes the reconstruction reference and every other familiar family with test windows. **Proxy** uses the reference alone. Locky served as reference in 16 folds. The Locky holdout used SamSam instead.
- **Mixture** fits the tail to all known validation scores. **Reference EVT** fits the tail to reference scores. **Empirical** uses the reference sample quantile. **Peer blend** combines fitted tail distances across sites when valid.
- Of the 51 client models, 24 mixture fits and 15 reference fits used empirical cutoffs. The peer comparison kept the local cutoff in 36 cases. These rules were applied to the same scores, without choosing the best target per family.

## Identical inputs

There were **15,408 distinct feature rows** after selecting the seven fields. Each held-out family stayed out of all training, scaling and validation. Even so, **134,094 of 148,584 unseen windows (90.25%)** matched a complete ten-row sequence in some training client of the same fold.

| Window sequence compared with training | Pooled unseen recall | Known rejection |
| --- | ---: | ---: |
| Exact match | 3.27% | 3.11% |
| No exact match | 14.54% | 19.82% |

This diagnostic did not change the test set. The accuracy bound comes from a second check, **conflicting labels within each test set**. For each client in a fold, group equal ten-row inputs and count their familiar and unfamiliar occurrences. A deterministic rule has to give the same answer to each occurrence. Its smallest possible error count for a group is the smaller of those two counts. For example, if five identical windows have three familiar labels and two unseen labels, even the best constant decision misses two.

Summing those minima gives 64,619 unavoidable errors for these particular inputs. The pooled upper bound is `1 - 64,619 / 618,456 = 89.55%`. Averaging the 17 separate bounds gives **90.45%**. These figures use test labels to diagnose ambiguity. They are specific to this representation and split and do not predict accuracy on a new capture.

## Repeat the study

After [installation](../README.md#installation), store the original CSV under `data/`. Its filename can differ. Keep paths quoted and preserve row order. The runner validates the retained columns before training. No data is downloaded.

```bash
python scripts/run_ugransome.py "data/final(2).csv"
python scripts/run_ugransome.py "data/final(2).csv" --holdout WannaCry
python scripts/run_ugransome.py "data/final(2).csv" --all
python scripts/run_ugransome.py "data/final(2).csv" --summarize
python scripts/run_ugransome.py "data/final(2).csv" --audit
```

The first command prepares a local cache. The next trains one fold. The full run resumes completed client rounds and generates `runs/ugransome/study-summary.json`. The fourth command rebuilds the summary from saved reports without training. Use `families_at_5pct` and `pooled_at_5pct` for both 5% comparisons. The last command independently measures overlap and writes `runs/ugransome/overlap.json`. For a fresh run, pass the same new `--output` directory to each command. Larger datasets should use [the general pipeline](large-datasets.md).

### Run settings

| Setting | Value |
| --- | --- |
| Cohort | 149,043 rows, 14 columns, 17 families, no per-family cap |
| Feature mapping | Five numbers, four protocol indicators and nine flag indicators. The script checks all nine flags. Only R uses the last slot. |
| Input order | Original row order within each family. Time is treated as duration. The file has no verified event timestamps. |
| Sanitisation | Log1p on duration, BTC, USD and Netflow_Bytes. Negative durations (139) imputed after transformation with each client's training mean. |
| Excluded fields | SeddAddress, ExpAddress, IPaddress, Port, Threats and Prediction. Family is the label. |
| Partition | Known rows split 70/10/20 before windowing. The first validation half supplies reference score scaling. The second fits cutoffs. Every holdout row enters only the unseen partition. |
| Clients | Three contiguous virtual slices per interval. Non-reference training volume uses a Dirichlet-multinomial draw with alpha 0.5. |
| Windows | Ten rows, stride one, pure family. A slice of N rows yields max(0, N - 9) windows. Globev3 has zero known test windows when its three slices are shorter than ten rows. |
| Model | Two BiLSTM layers with 80 units per direction, additive temporal attention, 80-D embedding, private LSTM reconstruction and prototype heads |
| Training | Seed 42, AdamW, batch 128, shuffle block 128, one local epoch, ten sample-weighted FedAvg rounds per fold |
| Score | 70% standardised reconstruction error and 30% standardised uncertainty. 90th percentile tail, PWM-GPD with checked fallback. |
| Work completed | 170 server rounds, 510 client updates, 16,618,240 training-window presentations across all folds and rounds |
| Verification | All 17 saved encoders and 51 site heads reloaded and scored again. The site confusion counts matched both evaluation populations, all four rules and both targets. |
| Runtime | CPU, Python 3.12.16, PyTorch 2.16.0+cpu, NumPy 2.3.5, pandas 2.2.3, PyArrow 25.0.1 |

The [model and evaluation protocol](research.md) explains the equations. The experiment used one seed and removed the older 1,200-row cap, so these scores cannot isolate the effect of federation relative to the minor project. The [synthetic tests](validation.md) serve a different purpose. The proposed 46 GB capture remains unevaluated.

**Next experiment.** Reserve a later timestamped capture with verified benign traffic, group repeated sources before splitting and replay in arrival order without family grouping. Compare local training and FedAvg under identical splits across multiple seeds.
