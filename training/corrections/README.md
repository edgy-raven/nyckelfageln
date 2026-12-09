# Match and root magnetic mirror descent

This workflow improves an initialized policy using recorded outcomes from
reference-policy matches and self-play continuations. See the
[training objective](../OBJECTIVE.md) for losses and gradient ownership.

## Training sequence

1. Play 10,000 duplicate South games against the reference policy: 2,500 wall seeds, each
   rotated through all four learner seats.
2. Fit the critic once on eligible decisions from all four seats, then run
   one MMD actor pass over the same decisions.
3. Select targeted positions and an equal number of uniformly sampled normal
   positions from those games. Generate two self-play continuations per root.
4. Fit the critic once on eligible roots and descendants, then run one MMD
   actor pass over the same decisions.
5. Play a fresh 10,000-game reference-policy match. It supplies the next iteration;
   the final match is not trained afterward.

The initializer's final checkpoint starts the first match. Reference policy actions are
observed experience, not policy imitation labels. Their outcomes reflect the
original policies; the self-play continuations provide additional outcomes
under the learner. Continuations stop at the current hand's settlement.
Match records require duplicate South manifests. Discovery preserves the
seeded duplicate wall in each root and its counterfactual continuations.

The previous-policy reference refreshes before each critic/actor phase. The
fixed magnet policy stays frozen. Both optimizers persist across phases.

## Root selection

Focused human sampling, initializer roots and match roots use the same six
collector conditions below. A decision qualifies when any condition holds:

| Category | Comparison |
| --- | --- |
| Q disagreement | Policy discard versus max-Q discard, with at least 0.0025 J gap |
| Threat | Keep versus break the minimum-shanten route while facing a historical visible threat, at any shanten |
| Keiten | The same comparison within one shanten and 16 live tiles |
| Calls | Strictly shanten-improving call or kan versus declining |
| Riichi | Declare versus dama, preferring the same discard |
| Sakigiri | Earlier safe cuts before a future genbutsu/non-genbutsu dilemma at best shanten |

The collector scores every non-win candidate decision and retains the
largest-gap proposal for each game/category. It then jointly assigns one
root per eligible game to categories: each category receives one sixth where
feasible, shortages redistribute, and Q gaps determine selection within
those quotas. Overlapping categories do not duplicate a root or game.
The shared allocator maximizes total Q gap for the feasible initial quota
assignment without reusing games. Unfillable slots then go to the least-filled
category still able to contribute, taking its largest remaining gap.

The gap is the largest absolute Q difference within the category's allowed
comparison: calls compare pass against an improving call, sakigiri compares
the recorded cut against an earlier candidate, and other categories compare
their two proposed actions. Those same two actions supply the continuations.
Yaku routes are not separate eligibility conditions. Sakigiri evidence selects
starts only; its ordering never supervises the actor.

The visible-threat rule applies at any shanten: riichi, at
least three open melds, at least two open melds after nine opponent discards,
or a public value estimate of at least three han. The value estimate counts
exposed yakuhai, visible/red dora, and a supported flush signal. Closed kans
do not count as open melds. Hidden readiness is not required.

Sakigiri finds the first pre-own-riichi decision where a threatening opponent
has both genbutsu and non-genbutsu legal cuts tied for the best immediate
shanten. It searches backward for earlier opportunities to cut those future
non-genbutsu tiles. The early alternative and recorded cut must both avoid
immediate ron and leave exactly equal immediate shanten. Endpoints are never
training roots. Calls and kans may intervene; later hands and waits may differ.
All qualifying alternatives are stored, followed by the recorded cut. Main-loop
paired roots use the largest-Q-gap earlier/recorded comparison; initializer
MC evaluates all stored alternatives. Witnesses select roots only and never
become imitation labels.

Each targeted root is paired with an unfiltered normal root from the same
game. Targeted alternatives share an unseen wall; normal roots sample their
initial actions and independent walls from the frozen policy. Subsequent
choices use that policy in all seats. Hidden opponent hands remain fixed
within each continuation. No root selection uses the new outcomes.

The one-root-per-game budget gives games equal representation rather than
weighting games by eligible counts. The sampler balances targeted and normal
root starts. Every eligible descendant trains once per
phase, so longer continuations contribute more rows. Human and match jobs use
the same forced-action fork through hand end and the same packed-row archive
writer. Match jobs retain descendants and human jobs retain the root outcomes.
[Continuation execution](../self_play.py) · [Rollout rows](rollouts.py)

## Run

Save an evaluation argument list as `evaluation-command.json`. It must include
`--games 10000`, `--seed`, `--reference-source`, and the `{weights}` / `{output}`
placeholders:

```json
["python", "-m", "training.checkpoint_match",
 "--weights", "{weights}", "--output", "{output}",
 "--opponent", "/path/to/reference-checkpoint.zip",
 "--reference-source", "/path/to/reference-source",
 "--games", "10000", "--seed", "941",
 "--workers", "1", "--devices", "-1"]
```

```sh
python -m training.corrections \
  --initial /path/to/initializer/final.weights.h5 \
  --reference /path/to/fixed-reference/saved_model \
  --output /path/to/new-run \
  --evaluation-command evaluation-command.json \
  --rounds 5 --root-games 10000 --seed 941 \
  --match-batch-size 2560 --root-batch-size 4096
```

Choose batch sizes and collector concurrency for the available hardware.
`--workers` defaults to the CPU count available to the process. Match-record
conversion uses that many CPU processes, each with one TensorFlow/OpenMP
compute thread; it does not inherit the GPU learner's thread settings.
Reduce `--workers` explicitly when sharing the host or limiting memory use.
Each collecting learner runs a four-process CPU pool. It uses the same worker lifecycle and ready-request inference
scheduler as imitation. Discovery, root selection, simulation, labels and
shard writing run in CPU workers; policy, Q and fixed-reference inference stay
in the learner. Ready requests of each kind share an inference batch.
`--root-games` limits the source games inspected for roots; match training
always consumes the full match. Each evaluation advances its base seed by
2,500. Each training invocation requires a new output directory.

Outputs include checkpoints, match replays, training records, root-selection
receipts, rollout shards, progress JSON and `metrics.jsonl` observations. Create `STOP`
to stop after the current collection wave or update batch. Completed outputs
and the latest trained weights are preserved. Match results describe the
checkpoint evaluated before learning from that match.
Metric `step` is cumulative actor plus critic fitting positions, preserving
the execution order on a shared timeline. Status/progress JSON also expose
this count as `reporting_positions`; individual exposure counters are retained.

## Multiple workers

Set `TF_CONFIG` to the same worker list in every process, with distinct worker
indices. Select one GPU per process using `CUDA_VISIBLE_DEVICES`. Worker 0
coordinates checkpoints and progress. On a shared filesystem all workers
collect roots through their CPU pools, then participate in synchronized
learner updates. Each CPU worker processes a distinct 32-game chunk per wave.
Global chunk indices determine seeds and filenames, so rank assignment does
not change the root sampling seeds or manifest order. GPU batching can change
numerical outputs and sampled actions; seeded equivalence tests use
deterministic policy/Q outputs. The final wave may have fewer chunks; all ranks still synchronize.
STOP drains the active wave
and retains only completed chunks. Each learner loads the fixed reference;
CPU workers request its probabilities through the shared scheduler. Imitation
keeps fixed-reference continuations and root-only rows. This main loop keeps
frozen-learner continuations, balanced roots and all descendant rows.

Match and root batch sizes are global row budgets. The match default is 512 rows per learner, and the root default is 4,096 global rows. Replica padding carries no loss
mass, and losses and gradients are normalized globally. Each worker decodes
only its assigned records. Set `--gpu-memory-mb` when an explicit allocator
limit is needed.

Separate-filesystem collection remains on worker 0. For these launchers,
`--sync-command` names a JSON argument list using
`{root}` and `{stage}` placeholders. The command copies the stage inputs and
publishes `{stage}-ready.pending.json` as `{stage}-ready.json` on each worker
only after all inputs arrive. Worker output roots may differ.

| Stage | Inputs to synchronize |
| --- | --- |
| `round-N-match` | `round-N-match-data/` |
| `round-N-roots` | `round-N-*-rollouts.npz` and `round-N-rollouts.json` |
| `complete` | Ready marker only |

A marker with `stopped: true` needs no data transfer. The launcher must stop
all peers if a worker fails.

## Source layout

| Module | Responsibility |
| --- | --- |
| [run.py](run.py) | Stage sequence and checkpoints |
| [focus_sampling.py](../../log_dataset/focus_sampling.py) | Public threat, late-hand shanten and improving-call conditions |
| [root_selection.py](../root_selection.py) | Root categories and candidate action comparisons for imitation and match collection |
| [collection.py](collection.py) | Match root mining, paired starts and continuation results |
| [matches.py](matches.py) | Recorded-match discovery |
| [rollouts.py](rollouts.py) | Rollout storage and batches |
| [trainer.py](trainer.py) | MMD updates |
| [distributed.py](distributed.py) | Replica coordination |
