# Working with large datasets

[Installation](../README.md#installation) · [Measured study](study.md) · [Coordinator and clients](federation.md)

Run the commands from the root of the repository. Treat the schema and file sizes below as planning examples.

## 1. Inventory before mapping

Keep the original shards outside version control. The parser accepts UTF-8 comma-separated CSV, CSV.gz and Parquet. The first command scans headers and sizes. The second reads only the selected label field to count records and show the normalized labels. Quote the glob so the shell passes it intact.

```bash
python -m fedevt inspect 'data/incoming/**/*'
python -m fedevt inspect 'data/incoming/**/*' --label 'Label'
cp configs/flows.yaml configs/study.local.yaml
```

Use those counts to plan the experiment. File size alone cannot resolve how many records exist. A 2,000,000-row file holds two million flows. Each window uses ten flows. An optimizer batch holds several windows.

## 2. Review the schema

[flows.yaml](../configs/flows.yaml) is an illustration with **placeholder family names and headers**. Edit the local copy before running. Paths in the YAML resolve relative to that file. Keep the same ordered feature contract and units at every site.

| Setting | Decision |
| --- | --- |
| `sites` | Map site IDs to globs. Use one glob and `simulated_clients: 3` for a pooled corpus. Remove that setting when using genuine sites. |
| `label`, `reference`, `holdouts` | Select a verified benign class and canonical attack-family labels. Each listed family gets a separate fold. Binary-only labels cannot establish family-level isolation. |
| `label_aliases` | Map spelling variants to one canonical family before splitting. Review semantically related variants manually. |
| `order`, `timestamp_format` | Give a verified time or sequence column and an exact format, `numeric` or `ISO8601`. Use `order: input` only with authoritative capture order. |
| `capture` | Use `continuous` for consecutive shards of the same stream. Use `per_file` for independent captures. Split unrelated sessions upstream. |
| `numeric`, `log1p` | List behavioral measurements. Apply log compression only to nonnegative quantities. |
| `categorical` | Declare a small, fixed vocabulary from the data dictionary. Every field has an extra unknown bucket. Match the recorded encoding, for example protocol names versus numbers. |
| `max_missing` | Fraction of invalid training values allowed per feature. The default is 0.02. Above this limit the fold stops. |
| `aggregation` | Choose `fedavg`, `trimmed` or `local`. Use `share_tail: false` for a fully local control. |

Header and label matching trims and normalizes whitespace and case. The loader checks for duplicate headers, missing columns, blank labels, duplicate files and time reversals. It reads allowlisted features only. Identifier checks are a second safeguard. Review fields with indirect labels, generated cluster IDs, capture-specific encodings or post-event information before use.

Use the [study runner](study.md#repeat-the-study) for the measured UGRansome release. The [proxy configuration](../configs/ugransome-proxy.yaml) expects the runner’s corrected headers. Locky and SamSam are ransomware families. A proxy rejection rate has a different meaning from a benign false-alarm rate.

## 3. Build the cache and audit the folds

```bash
python -m fedevt prepare configs/study.local.yaml --work runs/study
python -m fedevt preflight configs/study.local.yaml --work runs/study
```

Each site stores one float32 row per flow, with a separate file per family and capture. There is no permanent copy of the overlapping windows. A 2,000,000-row shard with 18 features needs 144 MB of row storage. For the complete collection, budget **4 × row count × encoded feature count** bytes plus source files, checkpoints, manifests and free disk headroom. A 200-million-row, 18-feature cache uses 14.4 GB in decimal units. Wider schemas change that estimate.

The first preparation reads each file for its checksum and parses the selected columns in chunks. Later runs verify path, size, modification time and cache lengths. Use immutable inputs and a fresh work directory when the dataset changes. Reuse the cache across holdouts. Training statistics are fitted separately for each site and fold.

## 4. Start with one fold

Replace `FamilyA` with an actual configured label. To train the entire list, omit `--holdout`.

```bash
python -m fedevt run configs/study.local.yaml --work runs/study --holdout FamilyA
python -m fedevt run configs/study.local.yaml --work runs/study
```

For a pilot, set a new experiment name, two rounds and a positive `max_train_windows` per site and round. This samples shuffled contiguous blocks, so small budgets can miss rare classes. Check the distributions and reset the cap to 0 for a full training pass. Calibration and test scoring still read their full partitions. Plan these costs separately. Repeat the same command after interruption to reuse complete client rounds. A failed client pass restarts from the beginning of that pass.

| Control | Default | What it changes |
| --- | ---: | --- |
| `chunk_rows` | 50,000 | Peak parsing and scaler buffer size |
| `block_windows` | 4,096 | Local shuffle buffer uses up to four blocks |
| `batch_size` | 128 | Number of windows per optimizer step |
| `local_epochs` | 1 | Passes over a client's selected training windows per round |
| `rounds` | 10 | Number of synchronized updates |
| `prox_mu` | 0 | Optional encoder proximity penalty for client drift |
| `max_calibration` | 200,000 | Maximum uniformly sampled observations per calibration buffer |
| `min_excess` | 30 | Minimum tail observations before using PWM |
| `share_tail` | false | Enables the peer-calibration comparison |

On an 8 GB machine, start with 10,000-row chunks, 512-window blocks, a batch of 32 and two CPU threads. These are pilot settings. Use an SSD and measure a complete pilot before scheduling multi-fold GPU runs.

## Reading the results

The default work root is `work/` next to the YAML. Use the same `--work` on all commands for a given run.

| File under the work root | What to examine |
| --- | --- |
| `private/<site>/cache/*/manifest.json` | Row counts, invalid values, unknown categories and file hashes. Simulated sites use a common `_simulation` cache. |
| `private/<site>/<fold>/split.json` | Row ranges, window counts by class, training statistics and label order |
| `private/<site>/<fold>/calibration.json` | Reference normalization, actual exceedance rate, shape, scale, cutoffs and fallback reasons |
| `private/<site>/<fold>/metrics.json` | Confusion counts, observed FAR, recall, balanced accuracy, closed-set accuracy and ranking estimates |
| `exchange/<fold>/round-*.json` | Encoder payload sizes, update disagreement and participant counts |
| `reports/<run>/report.md` | Comparison tables and counts of failed fits by calibration rule |
| `reports/<run>/summary.json` | Pooled counts by holdout and equal-weight macro metrics across folds |
| `reports/<run>/<fold>.json` | Per-site results, pooled metrics and estimated file-transfer budget |

Read **both** `reference` and `all_known`. The former compares the unseen family with reference traffic. The latter also counts known attack families as negatives for an *unknown* alert. The headline target should be accompanied by recall at the 1% and 5% targets, measured false alarms, balanced accuracy and worst-site behavior. The [research protocol](research.md) explains why this matters.
