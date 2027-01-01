# Export and evaluation

## Export weights

```sh
python -m model.export \
  --weights /path/to/run/final.weights.h5 --output /path/to/export
```

Export uses a fixed game seed to produce its input probe. It validates finite outputs, normalized distributions and numerical parity
before and after saving.

| Output | Purpose |
| --- | --- |
| `saved_model/` | TensorFlow prediction signatures |
| `source/` | Matching feature and policy source |
| `export-verification.json` | Weight identity and validation results |

Keep the model and source together. The `policy` signature returns five action
heads; the full signature returns the
[serving tensors](../model/ARCHITECTURE.md#savedmodel-interface). Local applications
can use `model.inference.Predictor`.

## Recorded-action agreement

Compare a policy with recorded actions on the reserved validation set:

```sh
python -m training.evaluate_imitation \
  --model /path/to/export/saved_model \
  --data /path/to/expert-data \
  --output /path/to/agreement.json
```

Use `--weights /path/to/checkpoint.weights.h5` instead of `--model` to evaluate
weights with matching source. The evaluator snapshots the checkpoint before
loading it, records its hash and scores the full reserved validation set.

The report contains exact match counts, disagreements, top-1 agreement and
supported-target NLL, overall and by decision type. Call agreement includes
the follow-up discard; branch agreement and discard agreement conditional on
the target's chi/pon are also reported. The full reserved cohort stays fixed across checkpoint comparisons.

## Compare two models

```sh
python -m training.evaluate \
  --new /path/to/export/saved_model \
  --old /path/to/opponent/saved_model \
  --output /path/to/match \
  --games 10000 --seed 941 --workers 1 --devices -1
```

Each policy loads its own frozen feature and action source. Every wall seed
rotates the candidate through all four seats, so the game count must be a
positive multiple of four. Tile-copy aliases and exact policy ties use seeded
randomness keyed by wall, seat, event and decision phase. Neural outputs may
still differ slightly with inference batch shape.

Each seat has its own event cursor. After the first request the evaluator
sends only new events to the policy worker. The random seed still uses
the full event count. Starting a new group of games resets the cursors.
Greedy exports that predate batched call features use their original
worker and receive the full event log. Replay files remain complete.

To limit GPU compilation, the current worker rounds batches of two or
more positions up to a multiple of eight. Only original rows produce
actions or sampling records. As with other batch shape changes, small
numerical differences can change the course of a game. Start a fresh
match when comparing different evaluator versions.

Repeating an unchanged command resumes completed games. Changed model files
or settings require a new output directory. Use independent seeds for later
checkpoint comparisons.

| Output | Contents |
| --- | --- |
| `evaluation.json` | Model identities, rule format and seed range |
| `games.jsonl` and `replays/` | Completed game results and MJAI replays |
| `summary.json` | Placements, scores, ST3, hand behavior and paired bootstrap intervals |
| `metrics.jsonl` | Timestamped progress and comparison metrics |

Summaries include complete four-seat groups only. `new` identifies the
candidate and `old` its opponents. Metric rows use stage `evaluation` and
completed games as their step. Lower training loss or higher action agreement alone does not
establish stronger play.

Hand behavior reports accepted-riichi, win and deal-in rates per completed
seat-hand, plus win and deal-in rates conditional on accepted riichi. Multiple
ron counts one deal-in for the discarder. The `behavior_counts` entry retains
each model's denominators and event counts; `models`, `new_minus_old` and
`paired_bounds` include the five rates. Rates pool counts across complete
four-seat groups, and confidence intervals resample whole wall-seed groups.
No accepted riichi means a null conditional rate, not zero.

Recompute these statistics for retained matches without playing new games:

```python
from training import evaluate

evaluate.summarize_replays("/path/to/match")
```

This reads completed replays, atomically replaces `summary.json` and appends
one evaluation metric observation. Original game results remain unchanged.

### Distributed match collection

Assign disjoint seed ranges to workers and keep each seed's four rotations
together. Use identical model, opponent and adapter files throughout.
`evaluate.merge_parts()` combines complete result lines from the worker
outputs. Finalization checks every requested seed/seat and replay, then copies
the replays into the merged match directory for training.

## Duplicate rules

Every match uses duplicate South rules. Each wall seed runs the candidate
once in each seat against three opponents. Ordinary draws follow per-seat
queues, replacement draws use a shared queue, and 14 tiles remain reserved
at exhaustion. Calls preserve the next ordinary draw for each other seat.

The evaluator, resumed runs, merged host results and replay summaries require
`riichienv_duplicate_south`. The start-game event records `"duplicate": true`.
Training consumes one indexed replay for each seed and candidate-seat pair.

Start with four games. CPU inference uses `--devices -1`; a comma-separated
GPU UUID list selects GPU workers. `--batch-games` controls concurrent games.
Measure full-game throughput and memory before increasing concurrency.

## Evaluate a training checkpoint

`python -m training.checkpoint_match` exports the checkpoint under
`OUTPUT/policy/` and runs its comparison under `OUTPUT/matches/`. An existing
export must match the checkpoint hash. Human review uses the resulting measurements to judge the checkpoint.
The checkpoint command uses the same duplicate South rules for every opponent.

## Reusing duplicate games

Evaluate each weighted pass with up to 10,000 games against the incumbent
champion. Use `--stochastic` in `training.checkpoint_match` to sample both
policies at temperature 1.0. A wall, actor, event and policy head determine
a shared random draw across rotations. Only above +1 ST3/game use
`training.evaluate` without the flag to confirm greedily against the same
opponent. Margins above +1 ST3/game in both matches promote the
challenger and end evaluation. If either champion match scores at or
below +1 ST3/game, use `training.evaluate --q-greedy`.
Only the challenger switches to the exported `q_policy` signature. Take
the maximum Q over legal joint actions, including any follow-up discard.
Keep forced moves unchanged. A tie counts as a loss.
The diagnostic supplies training records and has no promotion vote.

Reserve 7,500 wall seeds per pass. Use offsets 0 for sampled play,
2,500 for confirmation and 5,000 for the diagnostic. Keep unused offsets retired. Score all scheduled games
before publishing the next replay. Use one directory per match.
For matches scheduled with sequential stopping, finish each planned
block before assigning more games. Check after 1,792, 3,584, 5,376,
7,168 and 10,000 games. At each check use the central 99% paired
bootstrap interval for ST3/game across 10,000 resamples of whole walls.
Bonferroni allocation across five looks targets 95% simultaneous coverage
per match, subject to bootstrap approximation. Between checks the live
95% estimates are descriptive. Stop if the adjusted interval is entirely
above or below +1. At 10,000 games use the point estimate. The unused
seed suffix stays retired. All completed games feed replay.

The evaluation uses all four rotations of every fresh wall. Score the full
match before releasing any rows for learning. Extract with

```sh
python -m training.duplicate OUTPUT/matches replay-1.gz
```

This also recovers all games from a prior split match when its fixed walls
are retired.

Concatenate the resulting gzip archives in match order when there are
multiple matches. Include every match regardless of its result.
Supply the initial replay archive to training.recorded with --replay.
For subsequent passes publish replay-N.gz atomically to each learner's
stage output directory after evaluating pass N. Every replica waits
cooperatively for release. The [match fit](OBJECTIVE.md#duplicate-replay-during-imitation)
runs before the frozen human scan. The replay JSON receipt records the
format, split, extraction counts and file digest.

Every worker waits for the final unweighted archive before completing
the stage. Use the final weights and that archive as the next stage's
--initial and --replay. Select a fresh stage seed. The learner initializes
optimizer, warmup, cursor and exposure counters separately for each stage.

Use a replay receipt with `ron_payments: true` for alternative settlement
supervision. Older zero-filled amounts are ignored. Rebuild those records
from the same games to recover available payments.

QT4 records store the legal move IDs and probabilities sampled by the
acting policy. Validate against the reconstructed choice and legal mask.
Use QT3 for greedy matches. Each eligible decision appears once. The header identifies
the duplicate seed, hand, rotation, actor and decision order. Reconstruct
traces from later moves by the same seat in the same game and hand.
The two sides of a matched comparison stay adjacent even if the match
file presents them before earlier singles. Rebuild older sampled streams
from the original match logs. Retain the final scored replay for restart.
