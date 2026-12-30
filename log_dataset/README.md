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

## Reference

| Topic | Read |
| --- | --- |
| Sampling, labels and compatibility | [Record contract](RECORDS.md) |
| Feature tensors and simulator interface | [Native engine](native_collection/README.md) |
| Model prediction meanings | [Architecture](../model/ARCHITECTURE.md) |

## Public RiichiLab bot replays

To assign bot ranks and apply the same deterministic player-game sampling
as Tenhou, create a separate ranked archive directory:

```bash
python -m log_dataset.riichilab_ranks \
  --corpus /path/to/riichilab-source \
  --output /path/to/riichilab-ranked/archives \
  --ranks 580=8 3=9 357=10 245=10
```

The assigned dan is recorded explicitly, separately from historical human
ranks. Disconnected seats are excluded before sampling. The existing rates
retain 75% of eligible 8d seats and all eligible 9d/10d seats. Original replay
events and the complete collected game inventory remain available; only
`retained_seats` controls which decisions enter the prepared records.

Freeze the latest available games for selected four-player bots, then build
records using the normal pipeline:

```sh
CUDA_VISIBLE_DEVICES=-1 python -m log_dataset.riichilab \
  --bots 580 3 357 245 --latest 7500 --workers 8 \
  --output /path/to/riichilab-source
python -m log_dataset --archives /path/to/riichilab-source/archives \
  --reserve /path/to/reserve.json --output /path/to/riichilab-records \
  --workers 24
```

Each bot's first saved history page fixes its cursor window. Restarting resumes
those pages and downloads; use a new output directory to request a newer
snapshot. Bots with fewer games contribute all available history, with the
shortfall recorded in `complete.json`. Shared games are downloaded once and
retain the union of the selected bot seats. Other seats supply replay context
but do not emit training decisions. Disconnected selected seats are excluded
because public logs do not identify when fallback actions began.

Original compressed replays, API pages, bot profiles and SHA-256 hashes remain
alongside the normalized, rank-enriched archives. `collection.json` records the
selection; `selection.json` records every selected bot/game/seat. Successful
collection writes `complete.json`; failed downloads prevent completion.

## Convert an earlier ranked corpus

Run `python -m log_dataset.temporal_records --root OLD --output NEW`.
The source contains `data`, `boundary-labels`, `boundary-censoring` and
`threat-flags` directories plus access to the original game archives. For relocated archives,
pass `--archive-fallback DIRECTORY` to resolve missing files by basename.
Use `--sample` in a separate output directory for a three-shard check. The
converter checks source and label hashes, joins each record to one replay
prefix and checks the ordered identity digest with the boundary inventory.
A draw decision includes consecutive dora reveals before the choice. The
trigger index remains unchanged for the label join.
It removes `call_efficiency`, `call_discard_ukeire_count` and
`discard_retained_genbutsu`, repacks call rows and embeds boundary, threat
and censoring data. No external label directories are needed for the new
records. Start training only after a complete nonsample summary exists.
## Consolidated training archives

Recorded training accepts a dataset directory or a SQLite archive as `--data`.
An archive stores original compressed shards and metadata in
`blobs(kind, name, sha256, data)` and requires a `merge_complete` receipt in
`metadata(key, value)`. The reader verifies each member's SHA256 before
decompression and preserves shard assignment, partition filtering and shuffle
semantics. It reads source records directly, without extracting a second copy.
Derived feature members and optional teacher annotations may coexist in the
archive; this reader does not add them to the training objective or model inputs.
