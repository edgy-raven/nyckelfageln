# Train, export and evaluate

Start with [setup](../README.md#setup) and a [built dataset](../log_dataset/README.md).
Use its `data/` directory in the commands below. The [architecture guide](ARCHITECTURE.md)
explains the policy, beliefs and settlement model.

Training requires CUDA GPUs visible to TensorFlow. Select devices by UUID with
`CUDA_VISIBLE_DEVICES`; batch and phase allocations must divide evenly across
the replicas. Initial weights must match the current architecture and feature
schema.

## Candidate replay schedule

Every completed cohort preserves weights in
`checkpoints/<cumulative-exposures>.weights.h5`. Existing snapshots cannot be
overwritten; `latest.weights.h5` is an atomically replaced relative symlink.
Stage snapshots and stage-boundary evaluations remain separate. These are
weights-only checkpoints, not optimizer or replay snapshots for mid-AWR resume.

AWR reports `gradient/local_norm`, the local replica's pre-clipping gradient
norm (averaged across replicas in distributed reports). Non-finite norms fail
before the optimizer update. Existing per-tensor clipping is unchanged; this
metric is not the norm of the globally aggregated gradient.

`model.candidate_training` warm-starts joint weights with fresh optimizer state
and fresh counters. It runs seven passes; `N` is the exact number of positions
in training partitions 0–6, including the final partial batch:

| Pass | Objective | Recorded / generated positions |
| --- | --- | --- |
| 1 | Forward-KL distillation from frozen production | 100% / 0% |
| 2 | Shared AWR actor, V and settlement objective | 100% / 0% |
| 3–7 | Shared AWR over mixed replay | 80/20, 60/40, 40/60, 20/80, 0/100 |

The first two passes visit every training record once. Each later pass is an
`N`-exposure budget, including sampled replay; it is not a promise to visit each
generated position once. `--record-fractions` configures the five source shares
and must end in zero. The defaults above and `--target-fraction 0.4` are starting
settings, not experimentally selected optima. No PPO or expert anchor is added
to this candidate schedule.

Include a dedicated collection GPU in `CUDA_VISIBLE_DEVICES` and pass its UUID
as `--collection-device`. The learner uses the other visible GPUs. Collection
uses a separate frozen joint model and prefetches at most one cohort while AWR
updates run. After the first cohort of each pass, generated data is one cohort
behind the learner; actor, V and action-utility weights stay fixed together
throughout each collection job. Evaluation remains a pass boundary barrier.

Within **each** source, 40% of positions are drawn from its targeted pool and
60% from its ordinary stream/pool. This is an oversampling allocation: ordinary
sampling can also encounter targeted states. Cumulative quotas preserve both
source and target allocations across partial batches. All four strata enter
one shuffled minibatch and one globally normalized AWR update/optimizer.

Targets use the same observable predicates for both sources:

- Keiten: actual shanten ≤1 with at most 16 live-wall tiles.
- Tenpai: actual shanten ≤0. Stored shanten fields encode actual shanten +1.
- Calls: optional response and own-kan decisions, including pass choices.
  The corpus focused sampler now derives this same eligibility from decision
  phase; stored fast-call metadata does not narrow the sampled opportunities.
- Disagreement: sampled discard states comparing the max-Q action with the
  legal action whose Q is closest to V. Both use current-hand projected ST3.
  Distinct choices qualify when their Q gap is at least 0.25 ST3 or the
  closest action is still at least 8 ST3 from V. Identical choices do not
  form an action pair. Score 1/64 of discard states to bound inference cost.
  Critic preferences select experiments, not correctness labels.

Generated roots are captured during fresh self-play. Reservoir sampling keeps
one eligible position per natural game, then scores those roots in batches.
Each root is assigned an explicit path. Calls compare the policy-preferred
legal call with pass (own kan with decline). Tenpai compares keeping tenpai
with breaking it; keiten compares preserving the best available shanten with
worsening it. In each hand group, choose the highest-policy-probability legal
action, including riichi/discard variants. Skip roots without both groups.
Only disagreement compares max-Q with closest-to-V, skipping identical choices.
Calls retain their own path when they overlap hand categories; overlapping
hand/disagreement categories are sampled uniformly before reservoir selection.
`--root-copies` is the number of repeated rollouts **per action**.
The two actions use the same fork seeds: concealed hands and the observed
prefix remain fixed, and each repeat resamples the unseen wall while retaining
revealed indicators. Calls are attempted before ordinary priority resolution.

The number of selected roots is reduced approximately in proportion to
`--root-copies`, targeting the former two continuation-games per natural game
when enough distinct pairs exist. The fixed fresh-position budget and replay
source/target shares remain unchanged. Branch counts and position counts are
not interchangeable, and repeated samples are correlated within each root.

Only the selected initial action is forced. `paired_root` marks that row and
`root_path` records keiten=1, tenpai=2, calls=4 or disagreement=8 (zero for
ordinary rows). Its behavior distribution records the intervention; continuation actions are
sampled normally. Realized current-hand settlements supervise the critic and
AWR. V remains a replay-mixture baseline, including forced-root examples;
these are not unbiased current-policy V observations. Paired focused collection
is AWR-only. Natural trajectories remain eligible, and only suffix decisions
enter replay. This path does not reconstruct roots from recorded features.
Independent root streams share inference batches and retain their own sampling
streams and settlement targets. Multiprocess collection restores feature rows
to trajectory order before assembling replay labels.

Ordinary recorded examples stream through the corpus rather than a fixed small
cache. A bounded targeted-record reservoir is built during pass 2, then refreshed
from the ordinary record stream. Generated replay uses bounded recent pools,
shuffled within collection chunks so a chunk's final fork cannot dominate simply
because it was appended last. `--replay-positions` (default 524,288) is capacity
**per pool**; three memory-mapped pools live under the run output. Use artifact
storage for both the run and teacher companions. `--fresh-positions` controls
new collection before each cohort; `--cohort-exposures` controls replay updates.
The final partial cohort scales its fresh-position requirement proportionally.
Collection shrinks its last game batch using observed positions per game and
continues until that requirement is met, avoiding an unnecessary full batch.

Production has eight inputs that the current dataset no longer stores. Reuse
retained production records when available, joining by game, hand, decision and
actor. Prepare aligned companions without regenerating existing inputs:

```sh
python -m model.teacher_features \
  --data /path/to/dataset/data \
  --source /path/to/production/source \
  --teacher /path/to/production/saved_model \
  --records /path/to/retained/production/data \
  --output /path/to/artifacts/teacher-features --workers 8
```

This copies retained inputs and reconstructs only missing decisions from original
game archives using the frozen production producer. Copied and reconstructed
counts are recorded separately. Omit `--records` only when no retained corpus is
available. Empty historical shards do not imply that their inputs exist. It does not
regenerate student records, scoring labels or settlement targets. The frozen
source remains unchanged; compiled helper caches live with the companions.
`--reconstructed /path/to/previous/companions` hard-links completed shards from
an interrupted archive reconstruction on the same filesystem, after checking
the producer, teacher and dataset manifests. Reused work is excluded from the
new preparation throughput and ETA calculation.
Teacher hashes, corpus manifest hashes, per-row fingerprints, decision phase,
wall count and own hand are checked. Reconstruction fails on unmatched states.
The teacher's actual policy probabilities supply distillation targets; observed
recorded actions identify the active head but are not distillation labels.

A required evaluation argv JSON runs immediately after every saved pass and
must succeed before the next pass starts. For example, `evaluation-command.json`:

```json
["python", "-m", "model.candidate_evaluation", "--weights", "{weights}",
 "--output", "{output}", "--opponent", "/path/to/incumbent/export",
 "--games", "512", "--seed", "2031010000", "--devices", "GPU-UUID"]
```

Use the same fixed incumbent and evaluation seeds across phases, with fresh
reserved seeds for a subsequent confirmation. The hook exports each checkpoint
and plays rotated-seat duplicate matches. It does not automatically promote a
screening winner or guarantee that the candidate improves.

```sh
CUDA_VISIBLE_DEVICES=GPU-TRAIN0,GPU-TRAIN1,GPU-TRAIN2,GPU-TRAIN3,GPU-COLLECT \
python -m model.candidate_training --collection-device GPU-COLLECT \
  --games 408 \
  --initial /path/to/current.weights.h5 \
  --teacher /path/to/production/saved_model \
  --teacher-features /path/to/artifacts/teacher-features \
  --data /path/to/dataset/data --output /path/to/artifacts/candidate \
  --evaluation-command /path/to/evaluation-command.json
```

Evaluation workers use `--devices` GPU UUIDs in round-robin order.
`model.candidate_evaluation --batch-games` forwards the number of concurrent
games per worker (default 8). Benchmark worker allocation and batch size
separately from optimizer throughput; checkpoint evaluations pause training.

`--resume-after-distill` continues an interrupted distillation checkpoint
match in the existing output directory, then enters recorded AWR. Pass that
directory's exact `distill.weights.h5` as `--initial`. This narrow recovery
requires the completed distillation exposure count and empty replay pools;
AWR has not started, so its optimizer state is still fresh. Completed match
records, exposure counters, elapsed time and TensorBoard history are retained.
An existing evaluation export is reused only when its checkpoint hash matches.
Later AWR boundaries require their own optimizer/replay state and are not
supported by this flag.

Distillation uses constant `--distill-learning-rate`. AWR ramps linearly from
`--awr-learning-rate` to `--awr-final-learning-rate` across all AWR exposure
budgets, excluding distillation and evaluation time. All three defaults are
`1e-5`, so equal endpoints give a constant rate. The AWR ramp and optimizer
persist across recorded and mixed pass boundaries.
`--awr-pull` adds a nonnegative coefficient times KL(current || previous)
on the legal action distribution in every AWR update. The previous actor is
frozen for each cohort and refreshed at the next boundary; recorded AWR uses
`--cohort-exposures` boundaries too. Distillation retains its teacher-to-student
forward KL and does not use this pull. Pull diagnostics are `mirror_kl` and
`weighted_mirror_loss`. A zero coefficient disables the reference forward pass.
V fits the
sampled replay return distribution; it is not guaranteed to equal current-policy
full-match value. Returns retain observed hand settlement plus fixed ST3
continuation. V and actor are updated jointly, with detached advantage weights;
this differs from original AWR's separate value fitting and policy regression.
Shared encoder changes can move V and the settlement predictor during policy
training. Inspect value MSE/bias, payment NLL, weight clipping and effective
sample fraction alongside matched-game results at each boundary.

## Phasic training

`model.training` combines expert records with fresh self-play. This small example
starts from joint weights and exercises every phase:

```sh
CUDA_VISIBLE_DEVICES=GPU-UUID python -m model.training \
  --data /path/to/dataset/data \
  --initial /path/to/initial.weights.h5 \
  --output /path/to/run/candidate \
  --batch-size 128 \
  --foundation-exposures 0 \
  --awr-only-exposures 16384 \
  --awr-exposures 49152 \
  --final-awr-exposures 16384 \
  --ppo-learning-rate 1e-5
```

Budgets count positions used by optimizer updates, including repeated records.
For a pass budget `N`, the example follows this schedule:

| Phase | Exposures | Control |
| --- | --- | --- |
| Optional supervised foundation | Separate budget | `--foundation-exposures` |
| Expert AWR prefix | `N` | `--awr-only-exposures N` |
| Alternating expert AWR and self-play PPO | `2N` each | `--awr-exposures 3N`, `--ppo-exposure-ratio 1` |
| Anchored expert AWR tail | `N` | `--final-awr-exposures N` |

Set every run's AWR budget explicitly.
Choose `N` from the rebuilt corpus size and round to the batch allocation.
The rollout objective is selectable with `--rollout-objective`: `ppo`
(default), `ppo-awr` (alternate PPO and AWR passes on the same cohort), or
`awr` (all cohort passes use AWR). With `--ppo-epochs 2`, the latter two
compare PPO then AWR against two AWR passes at equal exposure budgets.
Recorded and generated replay use one AWR actor/value/settlement update and
one AdamW optimizer, separate from PPO and supervised distillation. Its learning
rate currently uses `--ppo-learning-rate`; the supervised cosine schedule counts
only foundation updates. The
recorded-data and native-rollout adapters only construct its inputs. AWR uses
detached `(observed return - current V) / temperature` in ST3 units, capped
positive regression weights, and settlement supervision on chosen actions.
`--awr-temperature` controls both replay sources and defaults to 3 ST3 units.
The former dataset-specific advantage helper and rollout-specific AWR loss,
optimizer name and temperature option have been removed. Old optimizer-state
checkpoints are not a supported resume format; warm-start with model weights.

AWR does not train hindsight belief/completion auxiliary losses or consume
separate auxiliary replay. Supervised foundation updates retain those losses.
The AWR source mix therefore cannot silently change the actor objective.
AWR-only cohorts skip PPO baseline scoring, standardized advantages and
behavior-KL scans. PPO retains its fixed, standardized cohort advantages.

Existing `ppo` budget, checkpoint and metric names count rollout updates
for all three objectives; the plan records the selected objective. Cohorts
are discarded after their configured passes; there is no cross-cohort replay.

The AWR total includes its prefix. PPO's budget is
`(awr_exposures - awr_only_exposures) × ppo_exposure_ratio`.
Positive finite ratios may exceed 1; with fixed cohort size and passes,
this collects more fresh cohorts. Auxiliary expert replay accompanies every
PPO update, so increasing this ratio also increases auxiliary replay.
The final AWR budget is additional, giving `6N` overall when foundation is zero.

`--expert-sampling`, `--replay-sampling`, and `--final-awr-sampling`
select expert-record distributions independently for middle/prefix AWR,
PPO auxiliary replay, and final AWR. Each accepts `mixed` (default),
`natural`, `focused`, or `placement_gap`. These options do not select
self-play starting states.

In this phasic entry point, each cycle finishes recorded AWR, collects games with
the updated policy, and runs PPO on that cohort before discarding it.

Both phases use a state-only value head on the shared pre-action encoder.
Expert records carry the actual post-hand scores, ranks, next dealer/hand,
terminal flag and outstanding deposits. AWR and PPO apply the same fixed
ST3 continuation forecast to these observed endings. This is a hand-return
target with fixed continuation, not a full-match Monte Carlo or TD(lambda)
target. The value head predicts ST3 / 100 and learns by squared error against
these returns: expert replay during offline updates, fresh returns during PPO.

AWR uses detached `(observed_return - state_value) * 100 / temperature`
for every decision, including responses and win/pass. Exponential weights are
capped at 20 before batch normalization. The default temperature remains 3 ST3.
The actor cannot backpropagate through these weights. Value fitting and actor
regression share an update and encoder; AWR weights are recomputed each batch,
not frozen after a separate value-fitting phase as in original AWR. PPO fixes
the cohort's baseline and standardized advantages before its update epochs.

The action-conditioned settlement predictor remains supervised separately
within the joint loss, but no longer supplies AWR or PPO baselines. Its derived
action utilities need not match the replay value head. Monitor held-out value
MSE and signed bias, payment NLL and policy metrics across phase boundaries;
gradient detachment does not prevent drift through shared encoder updates.

The dataset must contain `critic/settlement` and checkpoints must include the
state-value head. The existing observed-return corpus already satisfies this
contract; no full feature rebuild is needed.
There is no missing-field fallback or automatic partial checkpoint loading.

Only supervised foundation uses `CosineDecay`: the first
2% of updates warm up from 10% to the peak rate, then cosine decay reaches
10% of the peak at the end. AWR and PPO use separate constant-rate AdamW
optimizers. All optimizers use weight
decay `1e-4` and per-variable `clipnorm=1.0`. Repeated tile-embedding gradients
are summed locally before clipping and synchronization, matching a dense
one-hot projection. Distributed loss reductions use
TensorFlow autodiff.
Final AWR freezes the post-PPO actor as a reference and penalizes forward
KL with `--final-awr-kl` (default `0.1`). The moving policy prior is controlled
separately by `--prior-weight` (default `1`).

| Option | Controls |
| --- | --- |
| `--block-exposures`, `--cycle-blocks` | Length of each offline segment. |
| `--games`, `--collection-workers` | Self-play collection. |
| `--cohort-exposures`, `--ppo-epochs` | Maximum reuse of each collected cohort. |
| `--validation-data` | Optional fixed validation subset. |

For offline AWR only, set foundation to zero, set equal AWR-prefix and AWR-total
budgets, and use `--ppo-exposure-ratio 0`.
Use `python -m model.training --help` for all options.

## Monitor and recover

Paths below are relative to `--output`:

| Path | Contents |
| --- | --- |
| `plan.json` | Settings, budgets and replica count. |
| `status.json`, `progress.jsonl` | Current progress and metric history. |
| `tensorboard/` | Training and validation events. |
| `recovery/` | Two retained full checkpoints. |
| `latest.weights.h5` | Joint weights written with the latest recovery checkpoint. |
| `ppo-budget/` | Checkpoint at PPO-budget exhaustion. |
| `middle.weights.h5` | Joint weights before final AWR. |
| `final.weights.h5` | Joint weights after all phases finish. |

TensorBoard focuses on held-out policy agreement and NLL, sampled policy updates,
AWR weight concentration, PPO cohort drift, self-play outcomes and throughput.
Aggregate payment and belief losses are retained as validation health checks.
Self-play projected returns use ST3 divided by 100; they are not opponent
benchmark results. All detailed metrics remain in `progress.jsonl` and
`validation-*.json`, including stable auxiliary losses. The horizontal axis
counts total optimizer exposures across phases.

To resume an interrupted phasic run, repeat its command with `--resume` and the
same output directory. This restores optimizers, counters, schedule and elapsed
training time. Work after the last checkpoint is repeated.

To start fresh, use a new output directory and pass the previous run's
`latest.weights.h5` as `--initial`. This starts new optimizers, counters,
schedules and TensorBoard history. Weights must match the current architecture.

## Export and evaluate

```sh
python -m model.export \
  --weights /path/to/run/candidate/final.weights.h5 \
  --data /path/to/dataset/data --output /path/to/run/policy

python -m model.evaluate \
  --new /path/to/run/policy/saved_model \
  --old /path/to/opponent/saved_model \
  --output /path/to/run/evaluation \
  --games 5000 --workers 1 --devices GPU-UUID
```

Export needs a dataset with a training partition. It verifies finite outputs,
normalized distributions and SavedModel round-trip parity, and saves matching
source beside the model.

Each evaluation player uses its own frozen features. The opponent therefore
needs its matching `source/model` beside or above its SavedModel. Matches rotate
each seed through four seats, so the game count must be divisible by four.
Rerunning an unchanged evaluation resumes completed games. `summary.json`
contains paired estimates and confidence intervals.

Use the [service guide](../service/README.md) to serve the resulting export.

For schedule comparisons, `--cycle-blocks 1` alternates expert AWR blocks
with self-play blocks. Setting it to the entire middle-stage block count
runs all expert AWR first, then self-play. Both consume one continuous
expert stream; PPO still collects fresh cohorts at `--cohort-exposures`.

## Self-play-only training

`python -m model.online_training --initial WEIGHTS --output NEW_DIRECTORY
--exposures N` trains from fresh games without reading expert records.
Model setup uses fresh native simulator inputs. PPO/AWR returns and payment
critic labels come from self-play; expert belief replay is disabled. Existing
weights may initialize the model, with new optimizer state and counters.

`--objectives ppo`, `awr`, `ppo,awr`, or `awr,ppo` selects cohort objectives;
`--phase-cohorts` determines how many cohorts each objective uses. `ppo-awr`
alternates objectives within cohort passes. `--ppo-epochs` controls reuse.
These returns still use the existing fixed hand-end ST3 continuation forecast.
`--focus natural`, `keiten`, `tenpai`, `calls`, `disagreement`, or `targeted`
selects collection. `targeted` takes the union of the four target categories.
Comma-separated focus sequences advance with `--phase-cohorts`, alongside the
objective sequence. Focused collection uses the paired repeated-rollout
contract in the candidate schedule above; `--root-copies` counts repeats per
action. All non-natural focus modes require AWR. Keiten selects actual shanten
<=1 with <=16 live-wall tiles; tenpai selects actual shanten <=0 (stored
thresholds 2 and 1). Calls select response and own-kan decisions. Disagreement
uses max-Q versus closest-to-V, with the same 0.25/8 ST3 thresholds as recorded
sampling. Report unique roots, repeated branches and training positions
separately.

Export without records using `python -m model.export --weights WEIGHTS
--self-play-seed 941 --output OUTPUT`.


### Warm value-head continuation pilot

`python -m model.value_experiment collect --weights CHECKPOINT --output DATA`
collects one uniformly sampled decision per independently seeded base game,
then forks repeated continuations under the checkpoint's fixed stochastic
policy. Native forks resample unseen wall tiles and future actions while
retaining opponents' concealed hands. These targets reduce future-continuation
noise conditional on those hands; they are not hidden-hand posterior averages.
The target remains observed hand settlement with fixed ST3 continuation.

Each `roots-*.npz` shard stores root IDs, observable features, cached frozen
board embeddings, per-continuation returns and root actions, head and legality.
V and targets use the same current-hand projection in ST3 / 100 units:
`observed_payoffs` applies the fixed continuation mapping to the observed
current-hand ending. It never uses realized outcomes from later hands.
Evaluate predicted projected ST3 against the mean of these projected outcomes,
not the projection of an averaged settlement (the mapping is nonlinear).
All policy continuations contribute, including attempted calls that lose
priority. Q-like forecasts also condition on attempting the action: accepted
and preempted calls both contribute to training. Hypothetical accepted-call
features describe the candidate, while hard scoring constraints retain only
guaranteed pre-call facts. The planned post-call discard is contingent, so
its outcome belongs to the joint hand forecast. This V experiment does not
use Q-like forecasts or losses. Match strength remains a separate test.
It does not provide concealed hands to the value model. Unique contiguous root
IDs and whole-game 75/12.5/12.5 percent train/validation/test splits are required.

`python -m model.value_experiment fit --weights CHECKPOINT --data DATA
--output OUTPUT` compares unchanged V, single-return fitting and mean-return
fitting. Every arm restores the checkpoint's existing `value_hidden` and
`state_value` weights exactly; only Adam state starts fresh. Value fitting
leaves every non-value model weight unchanged. Validation mean-return error
selects the epoch (including epoch zero); test roots never participate in
fitting or selection. Reports distinguish mean-target error, individual-return
error, bias, explained variance, calibration and target sampling variance.

The same short AWR probe follows each arm, with identical sampled root actions,
observed returns, beta, learning rate and minibatch order. Shared encoder and
value weights stay fixed during these actor-head-only probes. This isolates
baseline changes and does not reproduce the full joint training recipe.
`*.value.weights.h5` saves the value-only fit; `*.policy.weights.h5` saves the
subsequent probe. Production matches are a separate validation stage. A lower
value error alone does not establish improved playing strength.

`sweep --weights CHECKPOINT --data DATA --split SPLIT --output OUTPUT`
searches learning rates and batch sizes on cached embeddings. Split values
are 0 for training, 1 for validation and 2 for excluded test games. The
unchanged checkpoint remains eligible. `confirm --compare CHECKPOINT` reports
paired root-bootstrap error differences on a separately collected panel.

`learning-curve` fits nested training subsets (default 2,048/4,096/8,192/12,288
roots) against the unchanged development validation split. It compares the
original warm head at LR 1e-6 with a zero-output residual correction of depth
2, dropout 0.1 at LR 1e-5, batch 64, across seeds 941/942/943. Subset order is
seeded and shared between arms; `--training-roots` overrides subset sizes.
Reports retain row membership, epoch histories, and training/validation errors.
This is a development diagnostic, not independent confirmation or a capacity
comparison at matched optimizer-update budgets.

`regularized --scoring-features` appends observable per-seat public meld fu
(divided by 128) and public bonus han (divided by 13) to the residual branch.
The learned V path still receives only its original board embedding and starts
unchanged. Compare with `regularized` using identical rates, penalties, batches
and fitting seeds. Use the same `--scoring-features` flag with `confirm-heads`
for these saved augmented-input heads. No concealed hands or outcome labels
enter either feature path.

`architecture` uses the same data/split arguments to compare widths
128/256/512 and additional residual branches with 1/2/3 GELU layers of width
128, with dropout 0 or 0.1. Widening copies the learned units and gives new
units zero output weights. Residual branches have zero output initialization.
Both preserve the original learned V at initialization. Residual variants
freeze the learned V path and train only its additive correction. Dropout applies only
to new residual hidden activations during fitting; validation is deterministic.
The original policy and encoder remain frozen.

Each configuration runs fitting seeds 941/942/943. Mean validation MSE across
seeds selects the configuration, and validation selects each seed's epoch.
`--residual-learning-rates` overrides the residual-branch rate grid (default
1e-6, 1e-5, 1e-4); the width-only control grid remains unchanged.
Selected heads are standalone `seed-941.keras`, `seed-942.keras` and
`seed-943.keras` models taking the frozen board embedding. They are not full
policy checkpoints. `confirm-heads --compare DIRECTORY` evaluates these three
heads against the unchanged learned V on fresh roots. Each seed must reduce
mean-target MSE by at least 2% and have a paired bootstrap upper confidence
bound below zero. `--alpha` sets the per-seed interval error rate. Independent
panels and repeated-search error allocation are controlled by the caller.

`encoder` uses the same data/split arguments to fit V through a separate
warm-started copy of the board encoder and the existing value layers. It
compares learning rates 1e-6/3e-6/1e-5 across fitting seeds 941/942/943, with
64-row batches and gradient clipping at norm 1. Unrelated head weights are
hash-checked unchanged. Validation selects epochs, including epoch zero, and
the mean validation error selects the learning rate. Test roots are excluded.
Saved `seed-*.value.weights.h5` files contain full-network weights for V
evaluation. Their policy heads share the adapted encoder, so these files are
not validated policy candidates. Collection must continue with the original
fixed policy, and any selected V needs independent fresh-game confirmation.
`confirm-encoder --compare DIRECTORY` evaluates these full-network V files on
fresh structured features using the same three-seed criteria as `confirm-heads`.
The original and adapted encoders both run with the same inference batch size.
Confirmation bootstraps use at least 10,000 replicates and increase with
stricter `--alpha` to retain at least 100 draws in each confidence tail;
root-index sampling is batched to limit memory use.

`regularized` searches a zero-initialized linear correction to the frozen
learned V, using L2 kernel penalties 0/1e-4/1e-3/1e-2/0.1/1.0. The correction
has 513 parameters on a 512-dimensional board embedding. The penalty affects
fitting only; unpenalized validation MSE selects epochs and configurations.
Use `--residual-learning-rates` to specify the optimization grid. Saved heads
use the same standalone `.keras` contract and `confirm-heads` evaluation.


For a fresh mixed-AWR run from an existing checkpoint, use `--mixed-only`
with `--initial`. This skips distillation and record-only training, initializes
fresh optimizers and replay, and starts exposure counters and TensorBoard at
zero. Teacher inputs are unnecessary in this mode. The five nonincreasing
`--record-fractions` may end above zero: `0.8,0.6,0.4,0.2,0.2` caps self play
at 80% while retaining the five-pass exposure budget. Collection loads the
initial architecture and receives the current learner weights before each
prefetch cohort.
