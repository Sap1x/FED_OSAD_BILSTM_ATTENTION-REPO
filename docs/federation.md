# Running the federation

## Single-host runner

`python -m fedevt run CONFIG` calls the same training and aggregation functions used by the separate commands. It processes one site at a time to limit memory. The runner can see all local caches for orchestration and reporting. The separate-host protocol below isolates those directories.

| Mode | Shared during training | Personal state |
| --- | --- | --- |
| `fedavg` | Full encoder tensors, weighted by the number of training windows used once per round | Decoder, prototypes, vocabulary, scaler and alert thresholds |
| `trimmed` | Full encoder tensors, sorted by coordinate. Discard `trim` values at each end and average the rest equally. | Same local state |
| `local` | None. Each site continues from its own encoder. Disable tail exchange for a fully independent control. | Entire detector |

The weighted mean uses the training-window count once per client, irrespective of local epochs. A cap changes that count. With three sites, trimming one value from each end gives the coordinate-wise median. A positive `prox_mu` adds half that coefficient times the squared encoder distance from the starting state to the loss. All clients participate in every federated round.

## Separate client and coordinator processes

These steps implement synchronous exchange through files. They can be exercised on a shared machine with separate work roots or on separate hosts with an approved transfer mechanism. There is no listening service or built-in transport. Use only trusted participants and authenticated, access-controlled transfer. The coordinator needs the protocol configuration and encoder messages. It never needs the source shards.

For the commands below, use the three-site config from `python -m fedevt demo demo` and run them at the repository root. All parties must agree on the experiment name, protocol settings, site IDs, feature order and holdout. File locations, thread count, device and chunk size may differ. All single-fold commands accept `--holdout` when the configuration lists several families.

1. On the coordinator, publish the starting encoder.

   ```bash
   python -m fedevt init demo/experiment.yaml --work runs/server
   ```

2. On each site, prepare its own cache. Replace `lab1` with that site's ID. Only a site's own source glob needs to resolve there.

   ```bash
   python -m fedevt prepare demo/experiment.yaml --site lab1 --work runs/lab1
   ```

3. Transfer the printed `exchange/<fold>/global-0000.npz` from the coordinator into the same relative location inside each client's work root. In every transfer, keep the exact bytes and relative path. The next command writes a private checkpoint, an outgoing encoder packet and a receipt.

   ```bash
   python -m fedevt fit demo/experiment.yaml --site lab1 --round 1 --work runs/lab1
   ```

4. Send only `exchange/<fold>/round-0001/lab1.npz` from that client to the matching path under `runs/server/`. Repeat for each site. Once all packets arrive, run the following on the coordinator.

   ```bash
   python -m fedevt aggregate demo/experiment.yaml --round 1 --work runs/server
   ```

5. Deliver `global-0001.npz` to every site. Repeat steps 3 and 4 with round 2, then deliver `global-0002.npz`. For longer experiments, continue until the configured round count. Each global packet acknowledges the hashes of the accepted site packets. A site verifies that its private state matches the acknowledged round before any further training or scoring.

6. On every site, freeze the final encoder with the corresponding private heads and calibrate.

   ```bash
   python -m fedevt calibrate demo/experiment.yaml --site lab1 --work runs/lab1
   ```

7. If `share_tail` is enabled, distribute each `exchange/<fold>/tails/<site>.json` to the other sites. The demo enables this comparison. A disabled experiment requires no tail files. Test locally after all required summaries arrive.

   ```bash
   python -m fedevt test demo/experiment.yaml --site lab1 --work runs/lab1
   ```

The test command writes local metrics. The single-host runner pools them automatically. Separate hosts keep reports private unless the operators arrange to combine approved results. The automated isolated-workspace test in [test_federation.py](../tests/test_federation.py) exercises two rounds with three separate client directories and one coordinator directory.

## Audit and recovery

- Only the expected float32 encoder tensors are allowed. The coordinator checks finite values, parameter keys and shapes, site ID, fold, round, previous global packet digest and a positive integer count. The count is self-reported.
- Client packets use NumPy archives loaded with pickling disabled. Private PyTorch checkpoints load with `weights_only=True`. File checks detect mismatches and corruption. They do not authenticate the sender.
- All writes use temporary files followed by replacement. The coordinator refuses incomplete rounds. Retry the same command after recovering a missing file. It checks completed packets for conflicts. Keep one writer per site and one coordinator per experiment. Do not race two runs against the same directory.
- Keep `private/` inaccessible to peers. It includes source paths, family metadata, caches and models. Keep both private and exchange files for reproducible restarts. Use a new work root after changing the data or code. Experiment names and protocol settings identify runs, but they do not pin a Git commit.
- Per-round logs give serialized packet bytes, encoder tensor bytes and L2 distances to the aggregated encoder. Broadcast cost assumes one copy per participant. The figures exclude connection overhead, initial broadcast, tail summaries and retransmissions.

## Privacy boundary

Raw records stay at their site in the separate-host workflow. Updates, participant counts and optional tail summaries may still reveal information. The implementation has no secure aggregation, formal differential privacy, participant authentication, network encryption layer or dropout-tolerant quorum. Trimming is an experimental aggregation control. It provides no blanket poisoning defense. Use the code for controlled research and review the deployment design before handling operational telemetry.
