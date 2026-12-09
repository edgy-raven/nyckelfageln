# Training

Training starts with expert imitation passes, then improves the policy through
matches and self-play continuations. See [setup](../SETUP.md) for dependencies
and [dataset preparation](../log_dataset/README.md) for training records.

## Remote collection

`--collection-remote CONFIG` sends serialized roots from each learner to a
persistent SSH process. The remote CPU workers simulate the continuations
and build their labels. The remote GPU scores the fixed reference with its
matching frozen feature producer. The learner receives the completed rows
and root reference probabilities. Without this option, each learner runs
its own reference and four local CPU workers.

The JSON configuration requires `host`, `python`, `source`, `reference`,
`devices`, `workers`, `memory_mb`, `environment` and
`reference_files_sha256`. Devices are assigned by learner rank. Each server
checks the reference file hashes before accepting a collection window.
`workers` and `memory_mb` size its simulation pool and GPU allocation.

## Initialize from expert logs

The initializer runs five Q-weighted expert imitation passes. Each pass
samples one corpus-sized budget with 50% natural and 50% focused
examples. There is no placement-based sampling stratum. Validation
records are excluded. Each pass starts a fresh AdamW optimizer at `1e-5`.

All passes train an outcome belief with NLL and a separate direct Q head
with calibrated MSE (half weight each),
plus unit-weight direct nagashi and seven supervised beliefs.
See [loss units and target eligibility](OBJECTIVE.md#current-hand-critic). Human settlement targets belong to the recorded
human action. Recorded reference policy choices supply the Q-weight comparator.
Targeted alternatives also receive one simulated root settlement each. Compact focused
seeds accumulate while human training continues each batch. Every 64 human batches and at pass end, their continuations enter a single-window background
buffer. The next human window overlaps collection. At the next boundary,
completed root labels fit the critic, followed by an MMD actor pass; the final
window is drained before the pass completes. Rollout starts are focused-only; human batches remain 50/50 natural/focused. The simulated-decision
target matches the window's human exposures, estimated using the previous
consumed window's decisions per continuation (initially 32). Started hands finish;
there is no debt or repayment. Each selected action is simulated once.
Focused human examples, human-log rollout roots and match roots use one
collector eligibility function: discard Q disagreement, visible threat at any
shanten, keiten, improving calls, riichi/dama and defensive sakigiri.
Focused human sampling evaluates the current model and saved sakigiri witnesses
before each update; yaku-route priorities no longer select examples.
[Focus conditions](../log_dataset/focus_sampling.py) ·
[Shared eligibility](root_selection.py) · [Live sampling](human_sampling.py)

Rollout actions do not become imitation labels. Discard Q disagreement
requires the best legal discard to exceed the actor's choice by at least
0.0025 J. Optional wins have only one critic candidate and are excluded from
focused roots. Focused human examples and both root collectors target one
sixth of their selected positions per category when the candidate pool permits.
Within each category, larger Q gaps take priority; seeded random order breaks
ties. A position matching several categories is selected once, and unavailable
category slots are redistributed to categories with remaining candidates.

The live eligibility scan evaluates the current policy, legal action Qs and
saved sakigiri evidence. Human sampling chooses from bounded shuffled pools;
human-log roots choose from each local batch, capped at 128 unique positions
and constrained by their continuation budget. Match roots are selected from
collected game candidates and paired with normal roots. These are local
category targets, not a claim of equal probability over the entire corpus.
Every selected human-log root retains the human, recorded reference policy and actor
actions, plus category-specific alternatives, deduplicated. A sparse shortlist
may underfill the estimated budget. Q scoring uses the post-outcome-attention
direct head without expanding the settlement distribution.
Policy losses train the private actor upper encoder and policy layers. Critic
and belief losses train their own upper encoder and the shared lower
representations; the actor reads those lower representations detached.
The [objective reference](OBJECTIVE.md) defines the losses and gradient rules.

Gradient reduction and finite-gradient checks precede an XLA-compiled local
AdamW update. Clipping, weight decay and moment updates run together on each
replica; optimizer gradients are not reduced a second time.
Action-Q scoring uses fixed-size chunks with padding removed from the output.
The shared scorer supports differentiable Q uses; weighting and root-selection
uses remain detached.

Run the initializer from an existing checkpoint.

```sh
python -m training.expert \
  --data /path/to/expert-data \
  --initial /path/to/initial.weights.h5 \
  --reference /path/to/fixed-reference/saved_model \
  --output /path/to/new-initializer \
  --seed 941
```

The human and rollout fitting batches default to 1,024 and 512 rows per
learner respectively. Set `--batch-size` and `--rollout-batch-size` to
override their global row counts for the available hardware. Use the
[remote collection configuration](#remote-collection) to run the
continuations and reference inference on another machine.

Prepare the dataset's [persistent root states](../log_dataset/README.md#prepare-human-root-states)
before starting initialization. The collector loads verified simulator snapshots
directly; source archives are needed only during preparation. One wall seed
is shared across all competing actions at each focused root. After the forced root action, the fixed reference plays every seat
using its own frozen feature producer. These settlement targets describe
reference-policy continuations, not current-learner continuations. Root
selection still uses the live learner. The match/root improvement loop retains
learner self-play.
Independent action streams share inference batches. Each learner divides its
2,048 continuation streams evenly across its CPU workers.
Four persistent CPU processes per learner advance continuations and
build labels; ready workers share reference GPU inference without waiting
for every worker. A bounded collection thread overlaps reference inference
and simulation with human training. Workers
have no visible GPUs and retain their processes across collection windows.
Frozen-reference replay reads incremental event slices from the collector;
the reference artifact still supplies all feature calculations. Completed
root features and action mappings are batched before packing for training.
Reference inference also uses lossless buffers grouped by dtype, unpacked
inside its TensorFlow graph, instead of transferring each field separately.
Only root rows are retained; future-tenpai scoring stops once each
requested decision has its first witness. Each stream retains its own RNG and
outcome labels. Visible candidate yaku-affinity labels reuse the recorded
human-state labels and are shared across its actions and walls; future-hand and settlement labels
remain specific to each continuation.
Collection is additional work beyond the corpus-sized human exposure budget.

The output includes per-rank `imitation-rollouts/pass-N/window-*-rank-N/`
directories containing `roots.json`, `statistics.json` and, when eligible
roots exist, `outcomes.npz`. Receipts record original position identities,
head-local actions, targeted kind, matching categories, selected category,
category Q gap and per-action wall seeds. Outcome shards contain packed
root features, global critic actions, one settlement per selected action
and directly supervised belief labels. Collection receipts and metric reports
include total collection time and the remaining foreground wait. Store run
outputs on artifact storage.

The output also includes a checkpoint for each pass, `final.weights.h5`, progress
JSON and `metrics.jsonl`. `training-complete.json` marks successful
completion. Use the final checkpoint as `--initial` for the
[match/root training command](corrections/README.md#run). Its first match is
the first post-initialization evaluation; no match runs between expert passes.

## Improve through matches

The [MMD runner](corrections/README.md) alternates reference-policy matches,
critic and actor fitting, and self-play continuations from selected positions. Every
phase trains on eligible decisions from all four seats. The final match
measures the final checkpoint and is not trained afterward.

Create a `STOP` file in a run's output directory to stop at the next safe
boundary. Training commands require a new output directory and start fresh
optimizers. Evaluation commands can resume unchanged matches.

## Eligibility and monitoring

Single-legal-action decisions and discards committed by riichi do not train
policy, critic or beliefs. Voluntary riichi/dama decisions and the ordinary
discard after staying dama remain eligible. Unknown belief targets are masked
independently. An entirely excluded batch leaves optimizer state unchanged.

`exposures` counts sampled records; `actor_exposures` and `critic_exposures`
count eligible positions processed by their respective phases. Progress files
include the `imitation-rollout` critic phase: its samples increase
`critic_exposures`, while `actor_exposures` and corpus `exposures` count human
records only. Fresh optimizer state is shared by both update types within
each pass. Replica padding contributes no loss, including ranks with no roots.
JSON metric reports include losses, policy agreement, gradient norms and
throughput. Each human batch reports `expert_top1` and `expert_top3` from
the pre-update policy, averaged over all valid expert targets drawn from the
natural stream, without Q weighting. Unsupported targets count as misses.
Exact stream membership follows
the alternating sampler across batch boundaries; focused draws and padded rows
do not enter these metrics. Training remains 50% natural and 50% focused, with
unchanged loss weights. Plans record `expert_accuracy_sampling` as
`natural stream only`. These training match rates are not held-out scores.
[Independent evaluation](EVALUATION.md) measures playing strength separately.

Use one visible GPU per learner process. Leave `TF_DETERMINISTIC_OPS` unset
or set it to `0` for normal GPU execution; data and game seeds are controlled
separately. [Distributed execution](corrections/README.md#multiple-workers)
uses global loss normalization and synchronized updates.

To pause an active fitting stage, create `PAUSE` in its candidate output
directory. All learners pause together at the next optimizer-step boundary;
`pause.json` acknowledges when they are parked. Remove `PAUSE` to resume
the same in-memory weights and optimizers. `STOP` also works while paused.
Initializer elapsed time excludes acknowledged pauses. Keep learner and
supervisor processes running: freezing or suspending them also stops the
distributed heartbeats and can fail the run when resumed.

| Guide | Purpose |
| --- | --- |
| [Objectives](OBJECTIVE.md) | Supervision, values and gradient boundaries |
| [Match/root workflow](corrections/README.md) | Improvement loop and command-line setup |
| [Match records](MATCH_RECORDS.md) | Recorded decisions and training targets |
| [Evaluation](EVALUATION.md) | Export, action agreement and matches |


## Metric reporting

Each trainer writes `metrics.jsonl` in its output directory. Each line is one
complete observation containing Unix `time`, numeric `step`, `stage`, and a
`metrics` object mapping metric names to scalar values. Initializer records
include `pass`; self-play records include `round`. The format supports any
number of imitation passes followed by self-play, including no initializer.
The selected training recipe still determines the actual number of passes.

`step` is a shared chronological training-position clock. Each human batch
advances it once by its global position count. Each targeted-rollout critic
fit and MMD actor update then advances it by the positions trained, in actual
execution order. Collection itself does not advance it. The complete cycle
belongs to the imitation pass, so matching metrics can be interleaved on one
position axis. Self-play uses cumulative actor plus critic fitting positions.
The clock starts at zero for each training invocation; `reporting_positions`
in status/progress JSON records the same value. Existing human, actor and
critic exposure counters retain their original meanings.

Match reports use completed games. Stage and pass or round identify phase
boundaries within the timeline; consumers must not interpolate across them.
Empty metric objects mark stage changes. Missing measurements are absent,
not zero. On evaluation resume,
an incomplete trailing JSON line is removed before the next append; complete
records are preserved.

Run settings and constants, including learning rates and loss coefficients,
live in `plan.json` and belong in configuration panels. Learning rates are not
repeated as scalar curves. `status.json` and `progress.jsonl` retain controller
progress, counters and state. The reporting service owns chart retention;
training checkpoints and source artifacts are not pruned by the writer.

Per-update reporting retains supervised losses, top-1/top-3 agreement,
weighted/unweighted CE, policy target coverage, nagashi loss, Q-MSE/RMSE,
Q-target coverage, the two weighted critic components, MMD value/KL
terms, total objectives and the checked gradient norm.
Reporting-only ESS/Q-gap summaries, entropy, normalized weight means,
multi-ron frequency, duplicated critic totals and belief calibration/count
diagnostics are no longer computed. ESS calibration still determines expert
weights; all seven belief losses and their masks are unchanged.

Selected-rule settlement support includes ordinary and responsible-payer
wins, all nagashi qualifier combinations, exhaustive draws and aborts. A
unit-weight four-player nagashi classification loss accompanies observed
settlement NLL. Required ending-kind/readiness labels distinguish zero-payment
draws and supervise nagashi dealer continuation without adding a head.
Unsupported valid labels fail outside compiled chunks using
the existing NLL denominator; the constant coverage metric is removed.

Regenerate prepared records for the two new public constraint fields
(`nagashi_possible`, `pao_payer`) and corrected multiple-nagashi targets.
Earlier checkpoints need explicit transfer for the added critic layers.
The exact Q table has 12,863 states per dealer versus 7,313 previously;
benchmark memory before restarting training with this architecture.
