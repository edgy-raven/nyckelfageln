# Training

The supported schedule is **Q warm-up → unweighted imitation → weighted imitation
→ self-play**. All stages use the current network. Training and evaluation need
no external policy, teacher, opponent bundle or reference-policy logits.

## Run the schedule

```sh
python -m training.run \
  --data /path/to/recorded-data \
  --initial /path/to/current.weights.h5 \
  --output /path/to/new-run \
  --q-passes Q_PASSES \
  --self-play-rounds ROUNDS --self-play-games-per-round GAMES \
  --batch-size BATCH --seed SEED
```

Specify the Q warm-up and self-play budgets explicitly. The two imitation stages each
run ten complete corpus-exposure passes. Every stage takes the preceding
stage's final checkpoint, creates fresh AdamW state and uses a distinct shuffle
seed range. Natural/focused stream seeds do not overlap across stages;
`plan.json` records every pass seed. Counters start at zero. The learning
rate warms to 1e-5 over 256 updates; this optimizer warmup is separate from
the initial Q stage.
Use a new output directory for each run; an interrupted stage never advances
the schedule. No automatic strength verdict follows training completion.

The initial checkpoint must match the current architecture. Earlier completed
initialization checkpoints remain lineage; initialization from another policy
is not a stage in this schedule. Incompatible weights fail to load.

## Recorded stages

The initial Q stage warms up the learned estimates of utility **J**, together
with settlement and belief predictions. It prepares the predictions for subsequent learning. Q keeps learning during imitation and
self-play. See the [definition of J](OBJECTIVE.md).

`python -m training.recorded --help` exposes Q, unweighted and weighted stages
for separately supervised workers. All three fit observed-action conditional
Q, settlement likelihood and the seven supervised belief groups. Only the
imitation stages add recorded-action cross-entropy.

Each pass contains one corpus-sized exposure budget, sampled half naturally
and half from public categories: improving calls, riichi/dama choices, late
near-tenpai choices, South 4 (all honba), and visible threats. Overlapping rows
belong to the first eligible category in that order. Categories receive equal
available shares with seeded ordering. Neither hindsight nor model inference
is needed for selection. Eligibility considers all legal improving calls;
it does not sample a preferred action first. Natural-stream rows supply
agreement diagnostics.

Weighted imitation uses detached Q(recorded action) minus the current legal
policy's expected Q. Mean-one exponential weights target a 75% effective
sample fraction; only policy cross-entropy receives these weights.

## Self-play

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
only that stage; future self-play row counts are unknown until collection.

## Validation

Run `python -m pytest` and the [evaluation checks](EVALUATION.md).
`python -m benchmarks.training --help` measures current recorded stages using
training batches, with warmup excluded from timed throughput. Benchmark
updates do not count toward a candidate's budget. Human review judges playing
strength from held-out evidence and duplicate matches against own checkpoints.

See [objective equations](OBJECTIVE.md) and [model constraints](../model/CONSTRAINTS.md).
