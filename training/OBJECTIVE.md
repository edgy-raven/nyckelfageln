# Training objective

The model learns from observed current-hand outcomes and recorded decisions.
Its actor and settlement critic share lower encodings with seven supervised
belief predictions. [Training](README.md) describes the commands.

## Head regularization

During every imitation, critic and MMD actor update, the seven supervised
beliefs use 20% dropout on their private readout inputs: opponent shanten,
ukeire and held counts; completion yaku and score; route affinity and ron
eligibility. Settlement fitting uses the same rate on event (including
nagashi), score, deposit and pao readouts. Shared encoder, belief refinement
attention, settlement result attention, actor policy and direct Q remain
undropped. Supervision rereads heads from the clean encoding; predictions
consumed as evidence remain deterministic and detached as before. The clean
pass retains tile-attention features for supervised readouts, preserving their
gradients and BF16 activation dtype without repeating attention. Each readout
still samples its own dropout mask. Ukeire, held counts, completion yaku,
completion score and route affinity apply their masks before their first
private dense layer. This preserves the learned bias through GELU and its
output projection. Opponent shanten, ron eligibility and the auxiliary tile
and yaku corrections retain their own readout masks.
Inference disables dropout and preserves existing weights and predictions.
Settlement chunk recomputation reuses the forward stateless dropout seeds,
so its backward pass differentiates the same sampled readouts. This is a
selected regularization setting, not a measured strength improvement.

## Numerical compilation

Training initialization compiles the shared river encoder, three suit residual
blocks, two private actor refinement blocks and the deterministic belief
tile-attention encoder with XLA. Belief dropout and supervised readouts remain
outside the compiled attention encoder. Sparse hand identification, dynamic
candidate assembly and the outer update remain outside these compiled blocks. Variables, objectives and gradient ownership are
unchanged. BF16 fusion changes rounding, so numerical equality with unfused
execution is not expected. Compiled workspace increases peak memory; batch
sizes must be validated at the intended device capacity. Suit residual
activations are recomputed during backpropagation to bound retained memory
on call-heavy batches; their variables and gradients remain trainable.

## Decision eligibility

Padding, single-legal-action rows and discards committed by riichi contribute
zero loss. Voluntary riichi/dama decisions and the ordinary discard after
staying dama are eligible. Unknown belief targets are masked per coordinate.
An entirely excluded global batch does not update optimizer state.

A policy target must also lie within the actor's effective support. A legal
teacher discard excluded by the final-wall safe-cut rule receives no policy
cross-entropy or normalization mass, while its known predictive targets
remain eligible. Q-weight calibration uses all eligible rows.

## Expert initialization

The initializer has a configured number of corpus-sized passes of Q-weighted
cross-entropy against the recorded human action. Each pass uses a fresh
optimizer at learning rate `1e-5`.

Every pass also fits the calibrated settlement objective below, and all seven supervised
belief losses. The settlement target
belongs to the human action actually played. Unplayed reference policy actions receive
no copied human outcome labels. Human CE has no MMD penalty.

Settlement sufficient statistics and their gradients use 128-row chunks,
with one loop iteration in flight to bound the settlement workspace.
Padding has zero valid mass; chunk totals are reduced over the original
eligible rows. The backward pass recomputes each chunk instead of retaining
all settlement distributions. Observed support and scalar J targets are
prepared once outside gradient recomputation and reused by both passes.
Fixed support and target preparation uses one compiled operation per batch.
Recorded payments determine final scores directly; only event/honba ambiguity
is projected through the fixed continuation mapping. No full settlement/deposit
payoff table is constructed for observed targets. Unknown payment amounts or
disagreement among compatible values still exclude a row from Q-MSE.
Expert-action Q comparisons use the direct Q head without payoff tables.
Settlement kernels use XLA compilation. Encoder blocks use ordinary
TensorFlow graph execution to avoid large nested compilation workspaces and
repeated shape-specialization costs.

Focused human examples and both root collectors share six eligibility
categories: discard Q disagreement, visible threat at any shanten, keiten,
strictly shanten-advancing calls, riichi/dama and defensive sakigiri.
Discard disagreement compares the actor's choice with the highest-Q legal
cut and requires a minimum 0.0025 J gap. Focused human rows are selected
before each update using current policy and Q scores and saved replay evidence.

Focused human examples, human-log rollout roots and match roots aim for equal
shares across the six categories: one sixth each where candidates are
available. Within each category, select the largest Q gaps; seeded random
order resolves ties. Overlapping candidates are selected once. Categories
without enough remaining candidates give their unused slots to the others.
The gap is the largest valid action-pair gap for that category, using current
model values at selection time. Calls compare against pass. Saved
[sakigiri witnesses](../log_dataset/sakigiri_witnesses.py) identify earlier
safe, equal-shanten alternatives to the recorded cut. The selector compares
each alternative's Q with the recorded cut's Q. The witnesses affect which
examples and rollout roots are selected. They supply no separate loss term.

Human examples are selected from bounded shuffled candidate pools; human-log
roots are selected from the local training batch, capped at 128 unique roots.
Match roots use collected game candidates. Continuation budgets and these
candidate-pool boundaries remain, so category balance is best effort within
each selection rather than a global corpus probability guarantee.

The budget includes every retained action. Human, reference policy and actor actions
join category-specific alternatives; actions and duplicate positions within
the local batch are deduplicated. Advancing legal call-plus-discard choices
include pass. Sakigiri keeps qualifying earlier alternatives and the recorded
cut. Optional wins have only one critic candidate and are excluded from
focused roots.

Collect and fit the selected roots' Monte Carlo outcomes at each 64-batch
window boundary and at pass end. Imitation rollouts use only focused roots;
ordinary human batches still train observed actions and their settlements.

Each 64-batch collection window targets one actual simulated decision per
human exposure. Every requested decision across all seats counts, including
forced roots and descendants not retained for training. Padding and scoring
recorded human candidates do not count.

Each human batch selects category-balanced focused roots using an estimate
of decisions per continuation: initially 32, then the latest consumed window's
actual global decisions divided by its continuations. Root selection stops
when its estimated cost reaches the batch's human count. The live selection
pass supplies category action Q gaps before the update; the training forward
pass reuses its actor choices. Selection remains local to each learner, while
scalar training statistics retain their existing global reductions.
Root affinities
reuse the recorded labels for the unchanged observed human state.
Compact metadata, selected actions, wall seeds and root affinities are retained;
full human batches are
not buffered. Human fitting continues each batch. Every 64 human batches and at
pass end, accumulated continuations enter a one-window background buffer.
Each learner advances up to 2,048 streams with 512-row reference inference.
Ready CPU workers share inference without an all-worker
barrier. Collection overlaps
the next human window; its root labels are fitted at the following boundary.
The final buffer is drained before ending the pass. Each action runs once.
Started hands finish. Actual
counts can differ from the estimate; there is no debt or repayment. Root
starts are focused-only, with no placement-based sampling or passes.

Seed choices use the live learner at selection time. After the forced root
action, initializer continuations use the fixed reference policy with its own
frozen replay feature producer. They estimate settlement under reference
continuation, not under the changing learner. The buffer delays their critic
and MMD updates by one human window. Collection can run ahead because its
continuation policy is immutable; the match/root improvement loop continues
to use learner self-play.

All alternatives at a focused root share one wall seed. The reference plays all seats
after the forced root action. Original opponent hands remain fixed; unseen wall tiles, including
unrevealed indicators, are reshuffled. Human roots load directly from saved
simulator states whose features were verified during dataset preparation.
Held-out games are rejected. A batch with no focused roots collects nothing.

Each continuation supplies its own root settlement and eligible belief labels.
Root likelihoods are averaged over valid samples. Mean payments are never treated as a settlement.
Only roots are retained for initializer updates; descendants are used to
produce outcomes and labels. These critic/belief updates share the stage's
optimizer with human updates. They do not train policy CE or turn forced
actions into imitation labels. Human expert updates compute Q weights from
the learner at that update, including prior collection-window updates. All initializer passes use this
collection/fitting sequence; their human exposure budgets remain unchanged.

Each MC window then trains the actor with the same MMD objective as the
main loop: detached expected Q, previous-policy KL 0.3, fixed-reference KL
0.3, and all seven direct belief losses at
unit weight. Snapshot the learner actor immediately before fitting that
window's critic targets; keep this mirror fixed through both fits. The magnet
uses the immutable reference model and its own frozen replay features at the
root before any forced action. Reference inference batches independent roots
together; alternatives at the same root share its reference distribution.
MMD has its own optimizer at 1e-5, fresh each initializer pass and retained
across windows within that pass. All collected root rows receive one critic
pass followed by one actor pass. Forced actions are not imitation labels.

For the expert passes, both action values come from the current learner:

```text
gap = stop_gradient(Q(human) - Q(reference_policy))
raw_weight = min(20, exp(gap / beta))
weight = raw_weight / mean_valid(raw_weight)
loss = mean_valid(weight * human_cross_entropy)
     + critic_loss
```

Each global batch calibrates beta in `[0.0001, 1.28]` to target 75% effective
sample size. The solver chooses the highest-beta crossing; when the target
is unattainable, it reports the closest grid value. Weights are detached and
apply only to policy cross-entropy. Recorded reference policy choices come from the
prepared corpus and are mapped into the critic's candidate-action space.

Each pass draws 50% natural and 50% focused records, with
replacement. Its total exposure budget equals the number of training records;
validation remains natural and disjoint. Focused sampling uses the live
collector eligibility in [root_selection.py](root_selection.py), including
current discard Q disagreement and saved sakigiri witnesses. Each learner
shard must supply eligible focused records; an empty full scan fails
explicitly. Initializer MC uses
focused roots only. Main-loop root collection pairs focused and unfiltered
normal starts 50/50. This is a root-start balance: all generated eligible training rows
remain supervised, so differing action counts or trajectory lengths need not
produce equal loss-row counts.

## Current-hand critic

```text
J = projected_ST3 / 100 + P(first) - P(fourth)
Q(action) = Q_head(outcome_attention(shared_action_context))
belief_Q(action) = sum(settlement_probability * J)  # review diagnostic
q_mse = mean_identified((Q(played_action) - observed_J)^2)
critic_loss = 0.5 * payment_nll + 0.5 * Q_MSE_TO_NLL * q_mse
              + nagashi_loss + sum(belief_losses)
```

The critic fits observed payments for the action played, including forced
alternatives with their own simulated outcomes.
The direct Q head predicts J; its target retains the fixed continuation mapping. It is
eligible only when all payment amounts are known and every compatible legal
settlement has the same J (within 1e-6). Required actor-relative
`round_end_source` records the actual ron discarder, shared by all winners
in multi-ron; non-ron endings use -1. It distinguishes discarder and liable
payer in split pao payments, fixing the honba allocation in both NLL and Q.
Required `round_end_kind` and actor-relative `round_end_tenpai` labels
distinguish nobody-tenpai,
all-tenpai and abort even when every payment is zero. Nagashi readiness
identifies the actual dealer continuation. These are supervision labels,
never prediction inputs. Every valid training row must identify its Q target;
unknown amounts or ambiguous settlements fail training rather than silently
dropping Q supervision. Zero-mass padding is exempt. Support and Q-target
checks run outside XLA after aggregation. `q_target_coverage` remains an
internal eligibility diagnostic.
The same exact ending labels constrain NLL; its value is not directly
comparable to earlier payment-only marginalized NLL.

`Q_MSE_TO_NLL = 9.921187963468466` is a fixed reference-sample NLL/MSE ratio,
in nats per J squared. Calibration used 2,048 held-out, balanced
natural/focused positions: NLL 5.3469339609 nats, MSE 0.5389408991 J squared,
and 100% identifiable Q targets. These are fixed reference risks,
not target loss values or per-batch normalizers.
Thus the two terms receive equal weight on their calibrated scales while
preserving the prior aggregate critic scale relative to the direct auxiliary
losses. The constant does not adapt to current batches or receive gradients.
Raw `q_mse` remains in J squared and `q_rmse` in J; weighted components are
reported separately. Equal calibrated losses do not imply equal gradients.
A 128-unit GELU readout followed by a scalar linear readout consumes the
flattened post-outcome-attention tokens. Q-MSE trains that head and the shared
attention/context, with no path through outcome probability readouts. NLL
trains the outcome-belief readouts and shared context.
No consistency penalty couples the heads. Their shared gradients can still
conflict; separate readouts do not imply independent representations.
Critic recomputation uses 128-row chunks. Fixed Q-target preparation batches
compact observed event/honba transitions, retaining exact target eligibility
without expanding score atoms and deposit combinations. Direct action Q
evaluation needs neither settlement expansion nor payoff construction.
Review exports retain both direct and belief-implied Q per action, plus signed
value disagreement in inference records, so rankings can be compared without
forcing agreement. This diagnostic projection is outside the training hot path.
A newly initialized Q head requires supervised fitting and held-out validation
before its outputs drive actor improvement or Q-weighted imitation.
The nagashi term is unit-weight binary cross-entropy averaged across four
players, using qualifier marginals of the constrained settlement distribution
and observed ending labels. Multiple qualifiers receive simultaneous positive
labels. This loss trains the critic in imitation and rollout critic fits;
MMD policy improvement consumes detached Q as before. Alternatives without an
observed or simulated outcome receive no settlement target. Each possible
settlement passes through the fixed match-continuation mapping before taking
its expectation. Terminal
values use realized placement and rounded ST3; nonterminal values use
calibrated placement probabilities. Final-match returns are not targets.

The likelihood marginalizes compatible total han/fu outcomes. Public scoring
evidence conditions the score network; future bonuses are learned within its
single total-score distribution, with no separate added-han prediction.
Belief and critic losses train their own readouts and shared representations.
A call candidate includes its contingent discard; settlement forecasts account
for the possibility that another player preempts the attempted call.

## Magnetic mirror descent

Each match/root phase fits the critic once, then trains the actor once:

```text
actor_loss = -sum((P(current) - P(previous)) * stop_gradient(Q))
           + 0.3 * KL(current || previous)
           + 0.3 * KL(current || fixed_reference)
           + sum(belief_losses)
```

The previous policy is frozen at the start of each phase, before critic
fitting. The fixed reference remains unchanged throughout the run. Both
references and Q values are detached. All legal actions enter the objective;
forcing an action at a rollout root does not make it an imitation target.
The previous-policy value term is a constant baseline.

Reference probabilities are evaluated with the reference export's own frozen
feature producer, then stored with each training decision. The actor and critic
use separate AdamW optimizers at `1e-5`. Optimizer state persists across the
match/root phases. Gradients are summed globally, clipped per variable at norm
1, and checked for finite values before an update.

## Gradient ownership

The critic, imitation and MMD objectives add the seven directly supervised
belief losses at unit weight. Each head retains its own label mask and
reported loss. Route affinity and ron eligibility average over all known
candidate/channel labels from eligible decisions. In distributed fitting, input preparation
adds the label counts and imitation policy masks to the existing learner
coordination exchange. Each replica differentiates its own loss sums
normalized by the global counts, and the gradient exchange also carries
the reported metrics. The prepared valid-decision count normalizes MMD.
Observed settlement and direct-Q statistics retain their existing reduction.

| Objective | Shared representation | Own prediction layers | Actor layers |
| --- | --- | --- | --- |
| Direct belief supervision | Yes | Yes | No |
| Settlement likelihood | Yes | Yes | No |
| Direct Q regression | Yes | Yes | No |
| Policy cross-entropy, Q improvement and KL | No | No | Yes |

Every consumed belief prediction is detached, including predictions consumed
by another belief. The private actor upper encoder consumes detached lower
hand/public encodings and remains trainable through policy losses. Shared
candidate evidence also stays detached at its policy consumer. Critic and
belief losses train the other upper encoder and shared lower encodings,
without updating the private actor branch. Consequently, shared features
can change during an MMD actor pass through direct belief supervision, while
Q itself remains outside the actor's gradient path.

Monitor likelihood, supervised belief losses, KL penalties and gradient
norms alongside [independent match results](EVALUATION.md). J includes placement
bonuses, so multiplying it by 100 does not recover ST3. Lower training loss
alone does not establish stronger play.
