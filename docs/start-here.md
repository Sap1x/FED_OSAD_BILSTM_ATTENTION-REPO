# Start here · FedEVT-OSAD

For the 149,043-row file, complete installation and then [repeat the 17-family study](study.md#repeat-the-study). The synthetic example below is an optional installation check. It needs no packet capture or external dataset.

## 1. Install the project

Use Terminal on macOS or Linux. If you downloaded the ZIP, extract it, open its folder and skip the first two commands.

```bash
git clone https://github.com/Sap1x/FED_OSAD_BILSTM_ATTENTION-REPO.git
cd FED_OSAD_BILSTM_ATTENTION-REPO
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m fedevt --help
```

Use Python 3.11 or 3.12. On Windows, create the environment with `py -3.11 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`. The final command should list the available commands. Run everything below from the folder containing `pyproject.toml`.

## 2. Train the three-site demonstration

```bash
python -m fedevt demo demo --run
```

The first `demo` names the command. The second names its new folder. Each site keeps its own network-flow records. All three train from the same encoder, then contribute encoder weights to two rounds of averaging. When the command finishes, open the printed `report.md` path. Expect 34,950 study rows, three sites, 18 features and 2,673 held-out windows. The numerical results can vary with the software and device.

If you want to repeat the evaluation, run `python -m fedevt run demo/experiment.yaml`. Complete training checkpoints are reused. For an independent run use a fresh folder.

## 3. Replay a later capture

```bash
python -m fedevt replay demo/experiment.yaml demo/later.csv --site lab1 --rule known_mix
python -m fedevt predict demo/experiment.yaml demo/later.csv demo/alerts.jsonl --site lab1 --rule known_mix
```

The first command measures performance on a separate labeled stream. The second scores the same stream without using labels. You should see **1,591** windows because the first nine rows only provide context. Each line of `alerts.jsonl` reports an end row, a score, a cutoff, an unknown flag and the closest known family. Use a new output filename for each prediction run.

## 4. Read the result

| Question | Field |
| --- | --- |
| How many unseen windows were detected? | `tp` |
| How many were missed? | `fn` |
| How many known windows triggered an unknown alert? | `fp` |
| What share of the unseen windows were detected? | `recall` |
| How often was known traffic rejected? | `observed_far` under `all_known` |
| Were familiar attacks included in the negatives? | Yes for `all_known`. Only reference traffic for `reference`. |

Compare accuracy with balanced accuracy, recall and the observed rate of false alarms. The demo is an engineering check. Read [the measured example and limitations](validation.md) before discussing it as a research result.

## 5. Map your actual files

Put the study shards under `data/incoming/`. Leave a later capture outside this folder. Run the first command before choosing the label column.

```bash
python -m fedevt inspect 'data/incoming/**/*'
python -m fedevt inspect 'data/incoming/**/*' --label 'Label'
cp configs/flows.yaml configs/study.local.yaml
```

Replace `Label` with the exact header in the inventory. Edit `configs/study.local.yaml` to match the file pattern, verified benign label, attack family names, chronological field, numeric columns, units and categorical vocabularies. A protocol encoded as 6 differs from the text TCP. If the labels distinguish only benign and attack, obtain family information before attempting LOFO.

Use a single collection with `simulated_clients: 3` when the files are just consecutive shards. For real sites, remove that option and map one local file pattern per site. Keep the feature order and units identical. See [the schema reference](large-datasets.md).

## 6. Check the split before training

```bash
python -m fedevt prepare configs/study.local.yaml --work runs/study
python -m fedevt preflight configs/study.local.yaml --work runs/study
```

Confirm the total row count, unexpected category counts and invalid numeric values. Every site needs reference windows and at least one known attack family after the chosen family is withheld. The held-out family must occur only in `unknown`. Use at least 100 reference tail windows per site and aim much higher for stable fits.

## 7. Run a pilot and then the full study

Replace `FamilyA` with a single actual holdout. Start with `rounds: 2` and a positive training cap for a pilot. For the full study set a new name, restore `max_train_windows: 0`, set the final round count and freeze the protocol. Omit the holdout flag to run all configured folds.

```bash
python -m fedevt run configs/study.local.yaml --work runs/study --holdout FamilyA
python -m fedevt run configs/study.local.yaml --work runs/study
```

Calibration and test scoring still cover the full selected intervals. The original 46 GB volume has not been benchmarked. A capped pilot can underrepresent a rare family. Compare the local and federated controls before drawing conclusions.

## 8. Validate on a later recording

Use one capture that was reserved before development. Replace the path, site ID and family with your real values. The filename should stay outside all training globs.

```bash
python -m fedevt replay configs/study.local.yaml data/later.csv --work runs/study --site sim001 --holdout FamilyA --rule known_mix
```

Each traffic class in the scored portion must be the selected holdout or a known local class. For a stream with no ground truth use `predict` and an unused output path. For separate client machines see [the coordinator guide](federation.md). For the evaluation design and assumptions see [the research protocol](research.md).

## Troubleshooting

| Message or symptom | Action |
| --- | --- |
| No files matched | Check the glob relative to the YAML location. |
| Header missing or duplicated | Compare the inventory with the allowlist. Verify units before renaming. |
| Time reversal | Check date format and shard order. Use independent capture mode only if the files actually represent independent streams. |
| Not enough reference tail windows | Collect more verified reference rows, reduce simulated sites or review unnecessarily fragmented captures. |
| Constant reference signal | Check the units, local labels, training mix and checkpoint. Inspect the data before changing a cutoff. |
| Changed source or stale packet | Keep the old run for comparison. Use a new work root for the revised experiment. |
| Insufficient memory | Reduce chunk rows, block windows and batch size. Preserve the ten-flow temporal window. |
