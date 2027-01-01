# Training

Run **12 unweighted passes followed by 36 weighted passes over 12 cycles** from a
compatible checkpoint with Q preparation complete. Supply the scored replay
from that checkpoint's match against its predecessor.

## Run the schedule

```sh
python -m training.run \
  --data /path/to/recorded-data \
  --initial /path/to/current.weights.h5 \
  --replay /path/to/replay.gz \
  --output /path/to/new-run \
  --batch-size 5120 --seed SEED
```

Run a separate [match evaluator](EVALUATION.md#reusing-duplicate-games)
after each pass. Publish its scored replay to every worker. The launcher
waits for the next input and requires a completed unweighted stage before
starting weighted imitation. Retain the final weighted match for the next
run. Use a fresh directory and seed for each restart.

Each stage starts from weights with fresh AdamW moments, sample cursor,
shuffle and counters. Weighted training starts from the final unweighted
checkpoint and uses the initial seed plus 100. Each stage warms the human
learning rate over 256 updates to 5e-6 for weighted imitation and 1e-5
for unweighted imitation. Match fitting uses separate AdamW moments
and warms up to 2.5e-6. See the [objective](OBJECTIVE.md).

## Weighted restart from a fitted teacher

To skip unweighted imitation and reuse the parent match fit exactly once,
run the weighted stage directly.

```sh
python -m training.recorded --stage weighted --post-match \
  --initial /path/to/teacher-1.weights.h5 --data /path/to/recorded-data \
  --output /path/to/new-run/weighted --batch-size 5120 --seed SEED
```

The first pass uses the fitted teacher directly. Later passes fit the
preceding match. Keep the final scored archive for the next run.

## Pipelined weighted training

Provide two distinct scored inputs with `--replay` and `--queued-replay`
for passes one and two. Keep complete four-seat rotations together.
Pass N + 2 consumes `replay-N.gz`. The evaluator scores immutable
checkpoints in order and grants one pass of lookahead by atomically
publishing `advance-N.json` in the stage directory when it starts match N.
Grant the final credit only after scoring finishes. Keep both pending
archives for the next run.

## Recorded stages

Use `python -m training.recorded --help` to run stages separately.
Each pass fits its assigned archive. Plan four sweeps
(all, focus, focus, all), reducing repeats to fit the pass budget.
Replay fits Q and future beliefs. Human updates train the private actor
and current-state corrections. Each weighted pass samples one third of
the assigned shards. After pass k the cumulative budget is
floor(k × eligible positions / 3), including repeated replay rows.
Replay supplies no policy loss. Only the recorded imitation phase
optimizes the action distribution, using the frozen post-match teacher.

For filtered training set `--eligible-positions` to the measured eligible
count from a complete scan. That count sets the three-pass cycle budget including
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
The policy loss is weighted recorded-action cross-entropy.
See [the objective](OBJECTIVE.md#imitation) for scales and masks.

## Separate self-play tool

`python -m training.play --help` runs complete games with four copies of the
current policy. A round collects fresh games, fits Q and beliefs on observed
outcomes, then improves the policy on those same decisions. Before collection,
the complete network is copied into a fixed mirror. Policy improvement uses
expected detached Q and KL to that previous own-policy snapshot, coefficient
0.3. There is no external-policy anchor. Both optimizers retain their state
across rounds and warm up independently.

Games per round must divide evenly across learner replicas. Generated labeled
rows, checkpoint identities, seeds, counters and completion receipts are saved.
Native simulation supplies legal actions and exact outcome labels.

## Workers and control

Use one visible GPU per process. `TF_CONFIG` configures synchronized workers;
a single process also works without it. All workers must see their input
checkpoint and data. For multiple hosts, launch the recorded stages separately
and copy each completed checkpoint to every host before the next stage.
The combined command assumes a shared output filesystem.

Place `PAUSE` or `STOP` in a stage output directory for cooperative control.
Pause retains optimizer and cursor state. Stop saves latest weights; restarting
uses a fresh run and explicitly records checkpoint lineage. Self-play checks
control before optimizer updates, after its current collection window finishes.

`plan.json` records inputs and budgets; `status.json` and `metrics.jsonl`
report progress. Throughput uses measured intervals. Recorded-stage ETA covers
only that stage.

## Validation

Run `python -m pytest` and the [evaluation checks](EVALUATION.md).
`python -m benchmarks.training --help` measures current recorded stages using
training batches, with warmup excluded from timed throughput. Benchmark
updates do not count toward a candidate's budget. Human review uses the
full-match ST3 differences against the champion. Promotion requires
more than +1 ST3/game in both sampled and greedy play. Use R1 after promotion or Q-greedy
after a loss for diagnosis. [Match procedure](EVALUATION.md#reusing-duplicate-games)

See [objective equations](OBJECTIVE.md) and [model constraints](../model/CONSTRAINTS.md).

## Unequal recorded batches

For one process per GPU, set the same JSON list in `NYCK_LEARNER_BATCHES`
on every worker. Entries follow the worker order and must be positive
integers summing to `--batch-size`. For example, a global batch of 5,120
can use `[768,768,1024,1024,768,512,256]`. Multiples of 256 fill the
compiled readers. Leave the variable unset for striped shard assignment.

Each worker needs the same dataset summary. Stage its training files using
the indices from `training.partitioning.assign_shards(shard_manifest, sizes)`.
The planner assigns every shard once using training row counts and each
worker's share of the batch. All ranks take the same number of steps.
Tail padding has zero training mass. Only the weighted calibration gather
pads its two columns to the largest worker batch.

## Recorded training throughput

Set `NYCK_FP16_REDUCE=1` on every learner to send scaled float16
gradients through the distributed sum. Each replica scales by 64 before
the cast. The summed gradient returns to float32 before removing the scale,
checking its norm, clipping and applying AdamW. This opt-in reduction
introduces rounding and limits the magnitude of partial sums to about 1,024.
Unscaled objective statistics, masks and ESS diagnostics keep full precision.
Monitor the finite-norm check when evaluating a new workload.

Q and imitation reuse settlement gradients in the same update. This relies
on both supervised objectives using the same valid rows and fixed loss
coefficients. The general critic path is available for other weightings.
