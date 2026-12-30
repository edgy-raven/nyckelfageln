# Weighted imitation with duplicate replay

Each of 12 cycles has four passes. Each pass fits predictions on scored
duplicate games, freezes the resulting network as a teacher and trains on
recorded decisions. The teacher scores the sampled actions. The policy
learns from weighted cross-entropy and expected teacher advantage.
See the [objective](OBJECTIVE.md) for the equations.

## Start a run

Supply a compatible checkpoint and its scored [match archive](EVALUATION.md#reusing-duplicate-games).
To queue a second archive, add
`--queued-replay /path/to/second.gz` to the command below.

```sh
python -m training.run \
  --data /path/to/recorded-data \
  --initial /path/to/current.weights.h5 \
  --replay /path/to/replay.gz \
  --output /path/to/new-run \
  --batch-size BATCH_SIZE --seed SEED
```

Use a fresh output directory and shuffle seed. Both `training.run` and
`training.recorded` start from weights with fresh AdamW moments, sample
cursor and counters. The imitation and match optimizers warm up over
their first 256 updates to 5e-6 and 2.5e-6 respectively.

Run the [match evaluator](EVALUATION.md#reusing-duplicate-games) separately.
With one opening archive, pass N + 1 waits for `replay-N.gz` after pass N.
Publish each completed archive atomically on every worker. Keep the final
scored replay for the next run.

## Start from a fitted teacher

If the initial checkpoint already includes the first match fit, use
`--post-match` in place of the opening replay.

```sh
python -m training.recorded --stage weighted --post-match \
  --initial /path/to/teacher-1.weights.h5 --data /path/to/recorded-data \
  --output /path/to/new-run/weighted --batch-size BATCH_SIZE --seed SEED
```

The first pass uses the fitted teacher directly. Later passes fit the
preceding match. Keep the final scored archive for the next run.

## Pipelined weighted training

Provide two distinct scored inputs with `--replay` and `--queued-replay`
for quarters one and two. Keep complete four-seat rotations together.
Quarter N + 2 consumes `replay-N.gz`. The evaluator scores immutable
checkpoints in order and grants one quarter of lookahead by atomically
publishing `advance-N.json` in the stage directory when it starts match N.
Grant the final credit only after scoring finishes. Keep both pending
archives for the next run.

## Sampling

Each pass fits its assigned archive. Plan four sweeps
(all, focus, focus, all), reducing repeats to fit the quarter budget.
Only replay fits conditional Q. Human updates retain settlement and all
eight beliefs. The live encoder is shared. Weighted passes each sample one quarter of the assigned game shards.
Replay supplies no policy loss. Only the recorded imitation phase
optimizes the action distribution, using the frozen post-match teacher.

For filtered training set `--eligible-positions` to the measured eligible
count from a complete scan. That count sets the four-quarter cycle budget including
replay. The remaining slots are sampled half naturally and half from
public categories: improving calls, riichi/dama choices, late
near-tenpai choices, South 4 (all honba), and visible threats. Overlapping rows
belong to the first eligible category in that order. Categories receive equal
available shares with seeded ordering. Neither hindsight nor model inference
is needed for selection. Eligibility considers all legal improving calls;
it does not sample a preferred action first. Natural-stream rows supply
agreement diagnostics.

Each weighted pass freezes a separate post-match network. Score only the
sampled decisions, using the teacher for both Q and its policy baseline.
The small benchmark scan checks sampled advantages against the reference.
Match action corrections still use whole hands.

A one-sided exponential discounts negative gaps with scale 0.005 J
before mean-one normalization.
The live policy also maximizes expected frozen Q on covered decisions.
See [the objective](OBJECTIVE.md#imitation) for scales and masks.

## Workers and control

Use one visible GPU per worker. Set `TF_CONFIG` for distributed training.
Each worker needs its assigned shards, starting weights and replay archives.
The chief writes `plan.json`, `status.json`, `metrics.jsonl` and checkpoints.
`teacher-N.weights.h5` precedes human imitation. `pass-N.weights.h5` follows it.

Create `PAUSE` in the chief output directory to retain optimizer and cursor
state. Remove it to resume. Create `STOP` to save the latest weights and
exit cooperatively. A restart uses a new directory and fresh optimizer state.

## Validation

Run `python -m pytest` and the [evaluation checks](EVALUATION.md).
`python -m benchmarks.training --help` measures weighted updates using
training batches, with warmup excluded from timed throughput. Benchmark
updates do not count toward a candidate's budget. Human review uses the
full-match ST3 differences against the champion. Promotion requires
positive margins in both sampled and greedy play. A subsequent greedy
R1 match is diagnostic. [Match procedure](EVALUATION.md#reusing-duplicate-games)

See [objective equations](OBJECTIVE.md) and [model constraints](../model/CONSTRAINTS.md).

## Unequal recorded batches

For one process per GPU, set the same JSON list in `NYCK_LEARNER_BATCHES`
on every worker. Entries follow the worker order and must be positive
integers summing to `--batch-size`. For example, a global batch of 768
can use `[256,512]`. Multiples of 256 fill the
compiled readers. Leave the variable unset for striped shard assignment.

Each worker needs the same dataset summary. Stage its training files using
the indices from `training.partitioning.assign_shards(shard_manifest, sizes)`.
The planner assigns every shard once using training row counts and each
worker's share of the batch. All ranks take the same number of steps.
Tail padding has zero training mass. Only the weight normalization gather
pads its two columns to the largest worker batch.

## Recorded training throughput

Set `NYCK_FP16_REDUCE=1` on every learner to send scaled float16
gradients through the distributed sum. Each replica scales by 64 before
the cast. The summed gradient returns to float32 before removing the scale,
checking its norm, clipping and applying AdamW. This opt-in reduction
introduces rounding and limits the magnitude of partial sums to about 1,024.
Unscaled objective statistics, masks and ESS diagnostics keep full precision.
Monitor the finite-norm check when evaluating a new workload.
