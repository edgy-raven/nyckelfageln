# Training objective

Weighted restarts use 12 cycles, each split into three scored passes.
A pass number identifies one match boundary, for 36 match boundaries in total. Call the utility **J**:

```
J = expected ST3 / 100 + 0.5 * (P(first) - P(fourth))
```
`model/joint_settlement.py` derives it from the observed hand settlement:
terminal match states use exact ST3 and placement; nonterminal states use a
fixed Gumbel continuation forecast from scores, remaining hands and dealer
opportunities. This defines J for training; ST3 and placement remain useful
match-evaluation components. Q estimates expected J conditional on an action.
Duplicate replay can use a frozen external opponent. No external policy
provides imitation targets or KL anchors.

## Observed outcome fitting

The immediate boundary has 61 classes: survival plus 60 joint ending events.
The settlement model predicts immediate and survival-conditional outcomes.
Q is the probability-weighted mixture of their conditional value readouts.
Observed `boundary_event` chooses the supervised conditional Q branch; the
base target is J derived from the observed settlement. Conditional Q
regression does not train the gate. Settlement likelihood supervises the gate and settlement.

Match prediction losses use the following weights.

```
1.1923115968276727 * (settlement NLL + alternative ron NLL + eight belief losses)
+ 3.769169696847093 * conditional Q MSE (match updates only)
```

The eight beliefs are opponent shanten, improving tiles conditional on shanten,
concealed counts, completion yaku, own completion han/fu, scorable shape
availability, candidate route
and candidate ron eligibility. Nagashi belongs to settlement likelihood.
Hard legality and public impossibility masks constrain predictions. Unknown targets,
padding and non-trainable decisions have zero mass.

For the recorded discard, including declaration decisions, train binary
cross-entropy per mode on whether the first observed tenpai has a legal
scorable witness. Missing scores are negatives for availability and masked
for conditional score loss. Train only the projection on detached features.
This estimates recorded completion availability, not win probability.
For ready cuts, exact scorer validity replaces learned availability.

Train improving tiles with binary cross-entropy at the observed shanten,
weighting tenpai and non-tenpai group means 9:1. Unknown targets are
masked. Add 0.1 times mean wait-count cross-entropy to this group
for fully labeled tenpai hands. Count distinct types in bins 1, 2, 3, 4,
5–9 and 13. Ignore unsupported counts in this term. Structural wait probability remains the product of predicted
tenpai and conditional completion probability, without a separate loss.
Replay fits the base predictions. Human decisions supervise separate
corrections for shanten, improving tiles including wait count, concealed
counts and ron eligibility at the same belief coefficient. Only match
replay fits route affinity. The policy and critic share its frozen logits
during imitation.
Use known labels with the same masks and per-decision denominators.
Current facts use direct labels. Future outcomes use the replay controls
below. Historical search-based route labels do not enter the replay loss.

On replay decisions, train the raw eligibility logit with
binary cross-entropy against legal ron only for actual tenpai opponents
whose concealed hand completes on the candidate tile. Publicly safe tiles,
triple ron and non-waits contribute zero. Keep the original average over
known discard/opponent pairs per decision. This preserves the frequency
of structural waits in the shared objective. The combined ron risk loss
remains a diagnostic. Unknown payment amounts do not hide known legality.

Alternative discards with a known legal ron payment train the existing
immediate score cells on replay. Remove honba and sum the
probability of all score states paying that amount. Average over supported
claims per decision, then over valid decisions with zero for missing labels.
Exclude the played move, triple ron, unknown amounts and old zero placeholders.
These labels describe legal claims. Only observed events train the claim gate.
The extra gradient reaches the cell projection and immediate score readout.
Player context is detached on this path. The reported alternative NLL is
conditional on coverage, so its loss contribution includes coverage.

## Recorded survival Q targets

The match fit computes later own-action corrections for sampled games
using their logged policies. Greedy decisions have zero correction.
Human updates report errors against observed J without fitting conditional Q.

## Imitation

Unweighted imitation adds recorded-action cross-entropy at coefficient one.
Weighted imitation uses the frozen post-match teacher for the entire pass.
For a recorded decision, let pi0 be the teacher policy.

```
A(a) = Q0(a) - sum_b pi0(b) Q0(b)
gap = A(recorded action)
w_raw = exp(min(gap, 0) / 0.005)
w = w_raw / mean(w_raw)
delta = log pi - log pi0
regression = mean_legal((delta - mean_legal(delta))**2)
policy_loss = mean(w * cross_entropy + 0.01 * regression)
```

Nonnegative gaps receive raw weight one. Every 0.005 J of negative
advantage multiplies the weight by exp(−1) before normalization.
The scale stays fixed through warmup and across passes.
Missing Q coverage gives zero gap. The frozen teacher scores each
sampled batch. Center legal scores separately per decision so a common logit shift
has no cost. Average the penalty across valid supported decisions without
advantage weighting. The frozen teacher provides both targets in one call.
Each weighted human update reports the global `imitation_beta` and
`hinge_ess_fraction`. The diagnostic ESS fraction equals the squared
mean weight divided by the mean squared weight on eligible rows.
An empty batch reports zero ESS.
Natural-stream agreement is reported separately from the focused examples.

`NYCK_EXCLUDED_SEATS` can name a text file with one exact
`game_id:zero_based_seat` per line. These seats are censored in the
training Q scan and skipped in both recorded sampling streams. Other seats
still see the full public history. Validation and match replay are unchanged.
With `--eligible-positions N`, each cycle spends N exposures including
all replay updates. Without it, N is the full partition size. Weighted
pass k ends at floor(k N / 3) cumulative exposures. Each worker takes
every third assigned shard starting at offset (k − 1) modulo three.
Count eligible and censored rows when preparing the filtered data. Unweighted cycles remain whole.

## Separate self-play policy improvement

The mirror is a complete own-network snapshot made before collecting a round
and fitting its critic. It remains fixed through both optimizer phases.

```
policy_loss = -sum_a (policy(a) - mirror(a)) * stop_gradient(Q(a))
              + 0.3 * KL(policy || mirror)
```

Actor updates also include the eight supervised belief losses at the fixed
belief-group coefficient. Q/settlement fitting is the preceding critic phase.
There is no second KL term or outside reference model.

## Gradients and optimization

Q, settlement and policy share the decision board and move correction.
Settlement and belief losses train the event memory and predictive board.
Conditional Q reads detached predictive context and the live decision
features. Policy-only evidence, refinement,
capacity and final action readouts do not receive Q gradients. Predicted
belief evidence consumed by the policy is detached. Q used as a policy target
is detached. See [constraints](../model/CONSTRAINTS.md) for the full boundary.

AdamW uses weight decay 1e-4 and per-variable norm clipping at one after global
gradient summation. BF16 compute and FP32 variables/probabilities are retained.
Replay belief readouts have 10% training dropout; consumed predictions,
shared encoders and settlement/Q readouts remain deterministic.

## Acceptance

Evaluate every checkpoint on up to 10,000 fresh duplicate South games against
the incumbent champion. Sample both policies at temperature 1.0. On a
margin above +1 ST3/game, play up to 10,000 games greedily
against that same champion. Promote only if both margins exceed
+1 ST3/game. Otherwise retain the incumbent. Promotion ends evaluation.
If either margin is at or below +1 ST3/game, play up to 10,000 games with the
challenger maximizing action Q against the same champion's greedy actor.
Apply the [planned interval checks](EVALUATION.md#reusing-duplicate-games)
to each match, including the Q diagnostic. Include its games in
replay without a promotion vote.
Continue training from the latest pass regardless of the results.
Completion does not deploy a model.

## Duplicate replay during imitation

Recover every identifiable nonforced decision from all four seats of
all completed games of each match, including losses. Include ordinary
discards, riichi and dama with their
cuts, pass or call with the accepted follow-up discard, kans and win
decisions. Exclude ambiguous preempted responses and locked cuts.
Every eligible decision trains Q, settlement and the eight beliefs,
including positions where the policies agreed. There is no direct action
imitation from replay.

Check all six comparisons between the four rotations of each wall.
Match the first different visible choice of the same actor at the same
decision after an identical event prefix, including private draws and
starting hands. Require identical native features, legal masks and
post-call children. Assign each observation at most one partner.
The two realized continuations may differ in later decisions and
opponent policy. Their return difference is a noisy paired estimate.

Plan four sweeps before human sampling. The first and fourth cover every
decision. The middle two independently shuffle the units qualifying for
a public focus category, including calls and riichi. Include both halves
if either qualifies. Compute action traces before the first sweep and
collect focus categories as that sweep trains. Charge all repeated rows
to the pass budget. If the four
sweeps would consume the entire pass, use one full and one focused
sweep, or only one full sweep if necessary. Require room for human updates
after processing every unique row. Use separate
AdamW moments, a peak learning rate of 2.5e-6 and the same warmup
length on its own update clock. Keep both optimizers through the stage.
All confirmed predictive targets use the ordinary loss coefficients.
Replay updates Q, settlement and beliefs without a policy loss or a
reference policy pass. The shared encoder and predictions can change
the action distribution. Freeze the refreshed estimates for the
following imitation phase, which supplies the policy objective.

For each row, T starts at the observed hand return J, including the
forecast of subsequent hands. A surviving boundary uses J
minus the sum of later own-seat action advantages in the same hand. Use
frozen pre-fit Q values and center each later decision on the acting
policy's recorded probabilities. Omit forced and preempted choices.
A greedy policy puts all mass on its selected move, giving zero correction.
Immediate outcomes retain J.

Apply the same Expected SARSA(1) correction to each forecast in its own
units. For action forecast F, subtract the sum of later differences
F(s,b) - sum_a mu(a|s) F(s,a) from its outcome indicator. Use the logged
distribution mu and one frozen predictor before any replay updates.
State forecasts include the current difference. Keep rotations and hands
separate. Use each seat's own actions for its completion forecasts.
Stop completion and route traces at observed tenpai. For a played cut
(including a call and discard), label tanyao, flush and outside families
from either scoring witness at first tenpai. No witness means no hit.

Correct availability and joint yaku or score mass before computing the
conditional loss. Signed controls can be negative. Bound their logits or
log probabilities at hard masks. For surviving actions correct the terminal
event likelihood using unconditional event estimates at later decisions.
Keep immediate boundaries and conditional payout and deposit labels exact.

Add

    0.25 * Q_MSE_WEIGHT * mean_pairs(((Q(a) - Q(b)) - (T(a) - T(b))) ** 2)

Both Qs are unconditional mixtures with detached boundary probabilities.
Keep each pair together at an even offset within a 128-row critic chunk.
The pair mean uses a separate global denominator and gives zero loss when
there are no pairs. No extra rollouts are simulated.

Save the complete post-fit predictor as teacher-N.weights.h5. Copy its
weights into an independent inference network for the whole imitation
phase. Score the sampled legal actions under that snapshot. Human AdamW can update only
policy evidence and public threat projections, both actor refinement
blocks, win acceptance, candidate pooling, the final scorer and residual,
response scores, boundary and completion policy projections, ron price
and riichi priors, plus the current-state correction matrix.
The policy reads detached corrected predictions. Q, settlement and
completion forecasts use the original match predictions and stay fixed
along with the shared encoder, including through weight decay.
