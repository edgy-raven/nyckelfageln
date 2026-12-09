# Build a training dataset

The dataset builder converts ranked game archives into compressed TFRecords
for policy, belief and settlement training. Run commands from the repository
root after completing [setup](../SETUP.md).

Records include optional ron/tsumo decisions: `win_action` is `0` for pass,
`1` for win, and `-1` outside a win decision.

Every record also carries `round_end_kind` (0 ron, 1 tsumo, 2 exhaustive
draw, 3 abort, 4 nagashi), `round_end_source` (actor-relative ron discarder,
`-1` for other endings), and `round_end_tenpai` (four actor-relative readiness
flags). Ending labels are required supervision, not model inputs. They
separate zero-payment exhaustive draws from aborts and preserve dealer
continuation for nagashi. The common ron source distinguishes split pao
responsibility and fixes honba/priority allocation for multiple winners. Prepared records from before this label change
must be amended from their original hand logs before using current training.
Existing decision membership, expert choices and saved roots can be retained.

## Build

For existing rank-enriched archives containing `player_ranks.json`:

```sh
python -m log_dataset \
  --archives /path/to/enriched-archives \
  --reserve /path/to/reserve.json \
  --output /path/to/dataset \
  --workers 24
```

The reserve file excludes evaluation games. Its format is:

```json
{"games": [{"game_id": "evaluation-game-id"}]}
```

Use `{"games": []}` when there are no reserved games. Keep generated data
outside the source checkout. The builder requires at least 15 GiB free before
starting each shard, in addition to space for the corpus itself.

| Option | Use |
| --- | --- |
| `--archives DIR` | Read existing archives. |
| `--databases DIR` | Enrich ranks from historical Tenhou databases. Without `--archives`, download the pinned Houou archives first. |
| `--extra-archives DIR` | Add another enriched source; repeat for multiple sources. |
| `--limit-games N` | Build a small sample before a full corpus. |
| `--workers N` | Set the number of CPU record builders. |

## Output and recovery

Pass the output's **`data/` subdirectory** to training commands.

| Path | Contents |
| --- | --- |
| `pipeline.json` | Source selection and build settings. |
| `data/train-*.tfrecord.gz` | Main record shards. |
| `data/validation-*.tfrecord.gz` | Sampled validation records. |
| `data/*.tfrecord.json` | Completed shard metadata. |
| `data/dataset_summary.json` | Completed corpus counts and schema. |
| `data/status.json` | Build stage, completed/total shards, rows and elapsed seconds; also printed to stdout. |

Rerun the same command to resume an interrupted build. Worker count may change;
inputs and record definitions must stay the same. Completed shards are checked
against their metadata, and incomplete shards are rebuilt. A writer lock
prevents two builds from using the same directory.

## Prepare human root states

Monte Carlo initialization requires saved simulator states beside its training
records. After preparing the final dataset, including reference policy action labels, run:

```sh
python -m log_dataset.root_states \
  --data /path/to/dataset/data \
  --workers 16
```

This CPU preparation replays each retained training hand once through the
feature producer and native simulator, verifies identical decision features,
and saves resumable states in compressed SQLite shards. Runtime collection
loads these states directly without opening or replaying source archives.
Recorded opponent hands, furiten, pending actions, and public history are
preserved; each continuation shuffles only the remaining wall. Sakigiri
witnesses are prepared alongside the states using the current selector.

The builder writes all retained training roots to `data/root-states/`.
`complete.json` binds them to the dataset summary and feature schema.
For a small pilot, build a sample corpus with `log_dataset --limit-games N`
and prepare that corpus's root states. Completed shards are reused on restart.
`status.json` reports progress. Worker count can change when resuming.

## Reference

| Topic | Read |
| --- | --- |
| Sampling, labels and compatibility | [Record contract](RECORDS.md) |
| Feature tensors and simulator interface | [Native engine](native_collection/README.md) |
| Model prediction meanings | [Architecture](../model/ARCHITECTURE.md) |
