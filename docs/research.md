# Research protocol

[Measured 17-family study](study.md) · [Configuration and memory planning](large-datasets.md) · [Federation mechanics](federation.md)

## Primary question

When sites have different traffic distributions, does a shared temporal representation improve detection of globally withheld attack families at a fixed cost in false alarms? A second question is whether a site can improve its cutoff using evidence from peers while keeping its own score scale.

This is a reproducible hypothesis. An improvement or a first-in-literature claim would require independent experiments and a systematic literature review.

## What the implementation preserves

The minor report, presentation, team guide, revision guide and earlier notebook describe related stages. This implementation chooses the final report's equations where the summaries differ.

| Component | Implementation |
| --- | --- |
| Input | `B × 10 × F`. Ten completed flows, stride one. The measured cohort encodes 18 features. An alternative schema changes only the input and reconstruction widths. |
| Temporal encoder | Two bidirectional LSTM layers, 80 hidden units per direction, recurrent dropout 0.2 between layers. Each step has width 160. |
| Attention | Linear 160 → 80, tanh, linear 80 → 1, softmax over time. Weighted sum, learned 160 → 80 projection and LayerNorm. |
| Decoder | Project the 80-dimensional embedding, repeat ten times, decode through two unidirectional LSTM layers, then project each step to F. |
| Local head | Orthogonally initialized trainable prototypes over local known classes. Logits are negative Euclidean distances divided by 0.30. |
| Objective | 1.2 × label-smoothed cross-entropy + 1.2 × reference-only Smooth L1 + 0.03 × squared separation hinge + 0.02 × compactness. Smoothing 0.03, pairwise margin 2.8. |
| Novelty | 0.70 × standardized window MSE + 0.30 × standardized prototype uncertainty. Uncertainty equals one minus maximum class probability. |
| Optimization | AdamW, learning rate 0.001, weight decay 0.00001, gradient norm clipped to 1.0. Fresh optimizer each round. |
| Threshold | Upper 10% tail, strict positive excesses, probability-weighted moments (PWM) and generalized Pareto distribution (GPD). Decisions use strict `score > cutoff`. |

A batch containing only attacks has zero reconstruction loss. Classification, separation and compactness continue to train. Smooth L1 is the training loss in report equation 4.5. The inference score uses MSE as specified in section 4.6.

### Parameter-count discrepancy

The earlier notebook has smaller defaults. The presentation specifies 80 hidden units and an 80-dimensional embedding. With 18 input features and 80 units **per direction**, the recurrent layers alone contain 218,880 parameters. The reconstructed encoder has **244,881** parameters (979,524 float32 bytes). A site with 16 known classes has 112,898 additional private parameters. The historical count of 158,529 encoder parameters cannot describe this exact layout. No matching historical checkpoint was provided. The implementation preserves the documented architecture and reports measured sizes. It makes no claim of bitwise replication.

## Data boundaries

1. Freeze label aliases, units, category vocabularies and behavior fields from the data dictionary. The parser accepts a deliberate allowlist. It discards identifiers and unused columns. Log compression is deterministic and restricted to declared nonnegative fields. Invalid numeric entries become missing. Unknown categories have a separate indicator.
2. In every fold, isolate one complete family across **all** sites. No row from it enters training, scaler fitting, class construction, score normalization, calibration or aggregation. Repeat from a fresh initialization for each listed family.
3. In each remaining site, family and capture, use chronological row intervals. Training occupies the first 70%, score normalization the next 5%, cutoff fitting the next 5% and test the last 20%. Only the reference family supplies score normalization. Known attack calibration rows are used only by the `known_mix` comparison. All held-out rows go to unknown testing.
4. With a pooled corpus, slice those existing intervals into disjoint contiguous virtual sites. Reference and evaluation slices are balanced by row count. For each sufficiently long known attack training interval, assign ten rows per site and distribute the rest with a seeded Dirichlet–multinomial draw. No overlapping window is randomly assigned to a different client. Shorter intervals are divided evenly and may yield zero windows. Inspect every count.
5. Fit the site scaler on all known training rows only, using a streaming mean and variance merge. Missing values are imputed at the training mean, which becomes zero after standardization. Stop if any training feature is entirely missing or exceeds the configured missing fraction.
6. Generate windows independently inside each interval. A length-N interval supplies `max(0, N − 9)` windows. Parsing, training-block and batch boundaries do not remove or duplicate windows. Each block reads the additional nine required rows from its own interval.
7. Freeze the last aggregated encoder and local heads before normalization, calibration and evaluation. The same score and frozen weights are used for every threshold comparison.

Use the native site split whenever available. Virtual clients on one machine share a physical cache. They provide a statistical simulation only. A client needs training windows for the reference and at least one known attack. An entirely absent holdout is permitted at one site and produces undefined recall there. A run with no unknown windows across sites stops.

### What this protocol cannot establish

Pure-family windowing uses labels offline to preserve the historical protocol. Interleaved rows of other families are skipped. Within each family the loader preserves input order. This represents chronology only when the capture has a verified time order. Test periods can overlap training dates of other families. For a deployment study, reserve a separate later capture before developing the detector and run `replay` without grouping by labels. The last flow defines the window label. The first nine flows provide context and receive no predictions. The evaluator rejects byte-identical copies of the local source files, but cannot verify a separate acquisition or find every partial overlap. Use `predict` for unlabeled inputs. Report event-level detection delay separately when the data supports it.

Exact duplicate raw files are checked within a site and across sites in the single-host runner. Partial duplicate flows, replayed captures and identical feature windows in differently serialized files can still cross partitions. Audit acquisition provenance and repeated windows separately. With separate hosts, the coordinator never receives raw-file hashes. Do not remove repeated traffic blindly.

## Calibration rules

The local reference normalization buffer supplies a mean and standard deviation for each signal. Constant signals stop calibration. The disjoint tail buffer supplies fused scores. Each buffer uses seeded uniform sampling by random priority above its capacity. Counts before and after sampling are recorded.

For a tail threshold `u` at the 90th percentile, let `q = m/n` be the observed fraction strictly above it. Sort positive excesses in ascending order as `y₁ … yₘ`. Compute `b₀ = mean(y)` and `b₁ = mean(yᵢ (m−i)/(m−1))` with one-based indices. The shape is `ξ = 2 − b₀/(b₀−2b₁)` and scale is `σ = 2b₀b₁/(b₀−2b₁)`. For `0 < p < q` the cutoff is

```math
\tau_p = u + \sigma\,\frac{\exp(\xi\log(q/p))-1}{\xi}.
```

At zero shape use `u + σ log(q/p)`. The code checks positive scale, finite parameters, fitted sample support and effective tail mass. Too few excesses, ties or an invalid fit trigger an explicitly logged upper empirical quantile. Each site needs at least 100 tail windows. A useful initial target is at least 300 reference tail windows per site, preferably many more from independent captures. Overlapping windows reduce the effective sample size.

| Rule | Calibration population and purpose |
| --- | --- |
| `empirical` | Reference-only sample quantile. Baseline for assessing the effect of extrapolation. |
| `local` | Reference-only PWM-GPD. Baseline for the historical detector. |
| `known_mix` | GPD on the observed mix of reference and known attack calibration scores, with an independent empirical fallback. Tests whether reconstruction errors on familiar attacks cause unnecessary unknown alerts. Changes the population whose false rejection rate is targeted. |
| `shared` | Optional peer comparison. Each eligible site sends two dimensionless distances `r = (τ−u)/σ` and its excess count m. Each receiver computes an excess-weighted mean excluding itself. It blends local and peer distances using local weight `m/(m+prior_count)`, then transforms back to the local scale. |

The peer rule requires at least two peer fits and rejects failed peers, unordered thresholds and invalid GPD support. The default prior count of 30 is a pilot setting. This experimental shrinkage rule avoids taking an arithmetic mean of thresholds with incompatible units. It is a heuristic and offers no calibration guarantee.

## Evaluation plan for the 98% target

* Designate **unknown versus all known** as the harder primary comparison. Also report unknown versus verified benign separately. Keep closed-set family classification separate from unknown rejection.
* A detector that calls every sample known can reach 98% accuracy when 2% are unknown, while missing every unknown. Publish the confusion counts, class prevalences, balanced accuracy, unknown recall, precision, F1 and observed false-alarm rate at both cutoffs. A nominal 1% cutoff can produce a different test FAR.
* Site-level AUROC and average precision use 65,536 ordered arctangent bins. They are estimates. Confusion counts at the frozen cutoffs are exact for the scored windows. Undefined rates are null. Within each fold, counts are pooled before computing rates. Across folds, the summary gives each family equal weight. Include worst-site measures and the number of sites with positive support.
* Freeze hypotheses, data version, feature mapping, seed list, alert budgets and selection criteria before opening the final test. Choose hyperparameters using separate development families. Report all prespecified fold and seed results. Do not claim that the current synthetic example is independent validation.
* Compare local, sample-weighted encoder FedAvg and trimmed aggregation on identical splits. Repeat with an encoder proximity penalty if site disagreement is high. Compare all calibration rules on the same frozen scores. Measure encoder traffic and count every fallback.
* For uncertainty estimates use repeated seeds and resample independent captures or time blocks. Adjacent windows share nine rows. Treating every window as independent overstates precision. Confidence intervals and acquisition-level audits require dataset-specific grouping and are not computed automatically.

## Method references

- [McMahan et al. (2017), communication-efficient federated averaging](https://proceedings.mlr.press/v54/mcmahan17a.html)
- [Collins et al. (2021), personalized federated representations](https://proceedings.mlr.press/v139/collins21a.html). The code trains the local heads jointly with the encoder, without the alternating schedule of FedRep.
- [Yin et al. (2018), coordinate-wise robust aggregation](https://proceedings.mlr.press/v80/yin18a.html)
- Hosking and Wallis (1987), *Parameter and Quantile Estimation for the Generalized Pareto Distribution*, Technometrics 29(3), 339–349.
