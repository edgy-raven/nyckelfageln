# Model architecture

Nejimakidori predicts legal actions, opponent beliefs and current-hand
settlements for four-player South games. Shared lower encodings combine the known
hand with public table state; separate upper stacks serve the actor and
critic/beliefs. The actor chooses an action; the critic predicts
its consequences. Hidden opponent tiles are training labels, never inputs.

This document describes the source architecture. Use the source bundled with
a released checkpoint for its exact input and output contract.

[Model guide](README.md) ·
[Training objective](../training/OBJECTIVE.md)

## Inputs and representations

The [native interface](../log_dataset/native_collection/README.md) defines
103 feature tensors for each decision state. Their main groups are:

| Group | Contents |
| --- | --- |
| Table | Scores, ranks, round wind, hands remaining, wall, dealer and deposits |
| Hand | Concealed tile counts, red fives, fixed melds and resulting-hand states |
| Opponents | Public melds, discards, riichi declarations and visible tile evidence |
| Candidates | Legal actions, resulting-hand references and deterministic scoring support |

Scores and ranks use East, South, West, North order. Opponent-specific tensors
use seats relative to the acting player. `seat_wind` connects these axes.
The constraint-only `nagashi_possible[4]` and `pao_payer[4]` encode exact
public river eligibility and established responsibility (-1 when absent).
`hands_remaining` is 7 at East 1, 0 at South 4 and negative in extensions.

The 34 base tiles share one learned 32-coordinate embedding of identity and
current public tile state. A single GELU projection combines base-tile one-hot
identity, current dora, six opponent genbutsu flags and remaining availability.
Hands, rivers, table occurrences, candidate heads and opponent tile attention
all consume the full vector. Red fives share their ordinary five's vector;
red status remains separate. Padding and no-tile choices use a zero sentinel.
River current-dora and dora-at-discard history arrays are unused by the model,
including its direct head inputs. They remain in the stored native input
contract; existing corpora are not rewritten by this model-only change. Other categorical values use
one-hot coordinates or shared category embeddings; counts and magnitudes are
scaled separately from masks and probabilities.

Each state has a bank of up to 16 distinct hand states, including the current
hand and legal discard/kan results. The shared hand encoder reads each
state's tiles and melds. The private heads receive its 19 yaku-feasibility
flags as evidence of possible routes. `candidate_fu` records the fixed-meld
fu contribution.

## Shared encoder

Public river events pass through shared convolutions and attention across
opponents and riichi segments. Their summaries join table features to form a
shared context. That context conditions the hand encoder before suit-local
convolutions; honors have their own projection. Hand and public readouts use
384-wide linear factors before their 512-wide outputs. The current hand
(bank slot zero) and table context then split into two independent upper
encoders, each with its own fusion, three residual blocks and board readout.
The actor branch reads detached lower encodings; policy gradients train its
fusion and residual stack. The other branch trains through critic and belief
supervision. The table also includes the acting hand’s normal, seven-pairs
and thirteen-orphans shanten codes. Candidate hands, legality and post-cut
summaries enter downstream action representations. Our current concealed tiles
remain evidence about the copies available to opponents.

Every legal candidate receives the representation of its resulting hand,
shared board context and action-specific evidence. Discard, dama and riichi
candidates include the normal-family and all-family shanten and ukeire for
their exact cut. Ukeire counts remaining copies of draws that decrease the
corresponding distance. Call continuations use the accepted child’s cut.
The actor queries the
complete legal action set, including call-plus-discard choices, using its
normalized policy context. Detached normalized candidate vectors supply
128-wide keys and values; scaled dot-product softmax weights are normalized
within each decision. A zero-initialized 128-to-768 projection adds the
attention summary to the actor's policy context. Accepted-call states receive
the same parent decision summary.
Win, call-branch and per-candidate policy scores consume this pooled context.
Different decisions never share a pool; empty sets contribute zero.
Exact candidate yaku distances, kan efficiency and abort flags enter
private head layers. These heads also receive the four shared post-cut
progress values.

Candidate route readouts and the settlement critic consume each candidate's
unmixed representation. Immediate ron eligibility is predicted once per opponent and
base tile from the board, then indexed by the proposed cut. The policy reads
detached copies. Attention trains only through actor objectives; settlement and
route supervision retain their direct paths to shared candidate encodings.

The complete model has **20,435,691 trainable parameters**, including
**2,657,810** in the settlement critic and **3,158,503** in the belief model.
Each upper encoder has three 512 → 576 → 576 → 512 residual blocks.
The actor combines its 512-wide board with 256-wide policy evidence and
applies two 768 → 384 → 768 residual blocks before the shared
1622 → 512 → 1 candidate scorer. The critic has six 384 → 240 → 384
residual blocks, 96-wide player and claim representations, and 32-wide event
representations. Residual skips preserve the full state across narrower
internal transforms. No convolution stage was added.
The actor-only candidate attention has 298,368 parameters. It uses one
query per decision and linear memory in the number of legal candidates.

Shared hand, river, both upper board stacks and initial candidate projections use BF16 computation with FP32
variables. The opponent tile-attention projections, attention and feedforward
blocks also compute in BF16, retaining FP32 normalization and belief readouts.
Predictions, probabilities and losses use FP32; constrained count
gradients use higher precision for numerical stability.

## Calls and action selection

A chi or pon and its follow-up discard form one candidate. Feature extraction
constructs the hypothetical accepted-call state, including changed melds and
kuikae restrictions. That state uses the same encoder and discard scorer as an
ordinary decision.

Hypothetical calls reuse the original decision's opponent shanten, improving
tiles, held-count distributions, structural waits and ron eligibility. A call
proposal adds no hidden-hand evidence. Its changed board and hand still
determine candidate representations and completion potential. Once a new
state is actually observed, ordinary inference runs on that observation.

The response policy first assigns probability to six branches: pass, three
chi patterns, pon and open kan. Each chi/pon branch is multiplied by its
conditional discard distribution. Pass and open kan have no immediate discard
continuation. Greedy selection chooses the branch by marginal probability
before choosing its discard.

The other policy heads cover ordinary discard, dama versus riichi with a
discard, concealed/added kan, and win versus decline. Red fives remain distinct
actions. Equivalent physical copies share a tile action. Automatic aborts
and forced choices are handled by the game rules.

Call settlement forecasts include competing claims that may preempt the
attempt. Accepted-call features describe the proposed result; guaranteed
public constraints remain those of the original call window.

## Supervised predictions

The model trains seven named prediction groups alongside the policy and
settlement objectives:

| Prediction | Meaning |
| --- | --- |
| Opponent shanten | Four classes: tenpai, one away, two away and three or more away |
| Opponent improving tiles | Structural improvement probability for each tile, conditional on shanten |
| Opponent tile counts | Marginal held-count distributions, constrained by known melds, hand sizes and remaining copies |
| Completion yaku | Yaku of the highest-scoring ordinary completion witness for the next observed tenpai shape, separately for ron and tsumo |
| Completion score | Our own total han/fu for that same completion witness; ron and tsumo |
| Candidate route affinity | Visible shortest-route support for tanyao, flush and outside-hand families |
| Candidate ron | Each opponent's legal ron probability on the proposed discard |

Opponent and completion predictions share a board representation. Tile
attention couples count and improving-tile predictions across suits. Opponent
yaku evidence includes our hand, public availability and detached
opponent count predictions. Completion-score logits have shape `[1, 2, 38]`:
only our own seat, for ron and tsumo. No opponent completion-score readout,
residual, supervised loss or actor/critic score input remains.

Structural wait probability is tenpai probability multiplied by conditional
wait probability. Candidate ron combines that structural wait with learned
tile-specific eligibility. A shared 128-wide nonlinear opponent readout
combines board context, detached opponent ron-yaku probabilities and attached
64-wide yaku evidence features. Ron supervision trains those features without
flowing through yaku probability readouts or structural waits. Completion yaku
is soft evidence, not a current-tile legality gate. Dama, riichi and alternative
calls offering the same tile share immediate danger under the same observed state;
red and ordinary fives share their base-tile danger. Known-safe tiles and
actions without a discard have zero ron
liability. Structural waits alone do not imply legal ron: furiten and yaku
requirements still matter.

Completion yaku and score targets refer to one shared witness. Scores include
known riichi, visible dora and menzen tsumo where applicable, but exclude
hypothetical ura and situational bonuses. Completion potential and route
support do not represent the probability of eventually winning.

This separation changes table, board-fusion, candidate and ron-readout shapes.
Earlier checkpoints require an explicit architecture transfer before training
with this source; their frozen source remains the matching evaluation path.

## Settlement and action value

The post-outcome-attention tokens feed a separate direct Q head: flatten the
ordered tokens, append direct engineered features, apply a 128-unit GELU
layer, then a scalar linear J readout.
This shares the critic context and outcome attention, but has independent output
weights from the outcome belief. Observed/MC J regression trains this head;
Q gradients never traverse settlement probabilities. Actor objectives consume
detached direct Q. The settlement-derived expected J remains a review diagnostic,
with no consistency penalty. Neither branch detaches the shared attention.
A new Q head must be fitted before use in policy objectives.

The critic predicts how the current hand ends: ron claims, tsumo, exhaustive
draw, nagashi mangan or abort, with deposit states and conditional winning-hand values.
Rule-based settlement converts these predictions to transfers, including
dealer shares, honba, riichi deposits and pot priority. Multiple ron claims
are represented jointly; triple ron shares the general abort event, including its
pre-acceptance deposit possibilities.

The 49 learned event representations exchange information through one residual
attention block before the event and deposit readouts. Each candidate has its
own 49 × 32 tensor; attention never crosses candidate rows. Pre-LayerNorm
feeds four heads with 16 channels per head, followed by a bias-free 32-channel
correction initialized to zero. The block initially preserves every event
representation and adds 9,504 parameters. No event-index positional embedding
is used, preserving the role-based permutation structure. These are all fixed
hypothetical event slots, not padding or observed future outcomes. Exact legal
settlement support still applies after the learned readouts. The total han/fu
score head remains a separate prediction.

Each claim predicts one distribution over total han/fu, including future
situational yaku and hidden ura. Fixed-meld fu, visible bonus han, open/closed
status and required riichi enter the score network directly; player and
candidate context supplies yaku evidence. Public minima and legal score
support constrain the distribution. Fixed-meld fu is not completed-hand fu,
and possible yaku are not guaranteed han. There is no separate added-han
prediction or bonus-conditioned score axis. This differs from the ordinary
completion prediction above. Claim amounts are conditionally factorized
given their shared context; all tsumo payer shares use the same score law.
Observed settlement likelihood trains the total score prediction without
separate han/fu supervision.

Four learned nagashi readouts generate all 15 nonempty qualifier masks, giving
60 derived event choices. Exact public river eligibility masks impossible
qualifiers. A middle discard removes our eligibility; an accepted call removes
the source player's eligibility. Nagashi transfers use fixed mangan payments
between all relevant players, including transfers between qualifiers, retain
the riichi pot and add no honba. Dealer continuation marginalizes the existing
exhaustive-draw tenpai prediction; it has no separate learned readout.

Each winning claim also predicts a four-seat payment allocation, used only
for named yakuman. The winner's allocation entry denotes ordinary payment;
the other entries denote the responsible payer. The selected Tenhou rules
apply responsibility to the whole yakuman stack. Established public liability
fixes the payer and requires yakuman scoring. An attempted decisive dragon or
wind call fixes liability if that call leads to our eventual win. A prospective
discard flag identifies offers that could complete an opponent's third dragon
or fourth wind group; this is learned risk evidence, not automatic liability
or an action ban. Known liability and nagashi eligibility bypass learned
encoders, leaving their widths unchanged.

Observed payments supervise the action actually played. Unknown winning
amounts are marginalized. Settlement likelihood and a unit-weight four-seat
nagashi classification loss share the constrained distribution. An assertion
outside the compiled chunks rejects unsupported valid targets using the
existing likelihood denominator; no coverage scalar is reported. Unplayed
actions receive no observed settlement target.

Observed Q targets and belief-implied Q use a fixed continuation model:

`J = expected ST3 / 100 + P(first) - P(fourth)`

Completed matches use exact scores and ranks. Earlier hands use scores,
remaining hands and scheduled dealerships to forecast final placement. The
continuation coefficients are fixed during training. There is no separate
state-value head or final-match-return regression.

## Gradient ownership

Every belief is detached wherever another prediction, the actor or critic
consumes it. Its own direct supervision still trains its readout and upstream
shared representations and the critic/belief upper encoder. Settlement
supervision also trains that upper encoder and the shared lower and candidate
encodings. Policy losses train the separate actor upper encoder,
policy evidence/refinement, candidate pooling and scoring layers. The actor's lower inputs,
shared candidate evidence and consumed beliefs are detached; its own board
output remains attached. Critic and belief losses do not train the private
actor branch. Q is detached in policy objectives. Accepted-call positions
recompute both upper encoders with the same respective weights.

This changes checkpoint shapes and adds private actor weights. Existing
checkpoints require an explicit architecture transfer before a warm start.

All seven prediction groups train on eligible decisions with known labels.
Already-riichi and forced decisions are excluded; discretionary dama choices
remain eligible. See the
[training objective](../training/OBJECTIVE.md) for loss and phase coverage.

Learner features carry precomputed yaku and han/fu support flags for
each decision and hypothetical after-call position. The flags encode public
legality. Yaku exclusion and yaku-conditioned score projection still use
the model's predicted logits. Exact action score bounds continue to come
from the native candidate feature producer.

## SavedModel interface

Both signatures accept 208 named inputs: 103 base tensors, 103 sparse
accepted-call tensors, and their owner and option vectors. Base tensors have
`B` decision rows; accepted-call tensors have `C` rows, which may be zero.
Use [call_states.py](../log_dataset/call_states.py) to batch and select them.

The `policy` signature returns the five policy heads. `serving_default`
returns the following tensors. Shapes omit the leading decision axis unless
marked as candidate outputs.

| Output | Shape |
| --- | --- |
| `discard_policy_logits` | `[37]` |
| `riichi_policy_logits` | `[74]` |
| `response_policy_logits` | `[150]` |
| `kan_action_logits` | `[35]` |
| `win_decision_logits` | `[2]` |
| `opponent_shanten_logits` | `[3, 4]` |
| `riichi_action_logits` | `[2]` |
| `response_action_logits` | `[4]` |
| `chi_pattern_logits` | `[3]` |
| `terminal_payment_probabilities` | `[4, 4, 4, 60]` |
| `payment_values` | `[60]` |
| `final_placement_probabilities` | `[4]` |
| `review_outcome_probabilities` | `[7]` |
| `settlement_mean`, `settlement_variance` | `[5]` each |
| `critic_expected_points` | `[4]` per active candidate |
| `critic_action_indices` | `[2]` per active candidate |
| `critic_action_q` | scalar direct J per active candidate |
| `critic_belief_q` | scalar belief-implied J per active candidate |

`critic_action_indices` identifies each candidate as `(decision, action)`.
Decision-level forecasts average over the active policy. Typed payments and
settlement moments exclude honba; current-hand action values use the complete
settlement rules. Other belief predictions are internal training and policy
inputs rather than serving outputs.

## Direct engineered features and tile context

The board encodes observed hand/public state. One shared Dense(32, GELU)
projects 42 inputs per tile: 34 identity coordinates, current-dora boolean,
three permanent and three temporary genbutsu flags in relative opponent order,
and `(4 - known_unavailable_counts) / 4`. Every tile consumer receives this
entire learned vector, including opponent tile attention and direct candidate
heads. The hand's count, red and meld coordinates accompany the same vector.
Own-seat safety is omitted. No separate tile identity table or truncated
public embedding remains. Native availability also feeds exact constraints
and existing direct count inputs.

Permanent flags combine the opponent's own discards with established safety
following riichi. Temporary flags describe resolved passes since that
opponent's last tedashi, meld call or kan upgrade. Draws and tsumogiri preserve
those flags. Permanent flags suppress overlapping temporary flags. They are
learned evidence; deterministic ron-support rules retain their own exact masks.

The model does not learn from sotogawa, retained-genbutsu tables, flattened
whole-board genbutsu/guaranteed-safe maps or derived live-suji summaries.
The original native fields remain in stored records but have no learned path.
Candidate heads gather the shared 32-coordinate vector for their action tile;
no-tile choices use a zero sentinel. Accepted-call choices use the child's
tile state and the same projection and discard scorer. Critic and supervised
losses train the shared projection; policy heads detach this evidence, matching
the existing detached shared-encoder boundary.

The three current-hand shanten codes and four post-cut progress quantities
also remain available to the private heads. Other engineered analysis
bypasses the shared board and candidate embeddings.
There are 375 state coordinates and 89 coordinates per candidate. Each head
receives its engineering inputs at its first private projection, including
policy evidence, candidate scoring, win/call, beliefs, route, ron, settlement
and direct Q. Five base belief heads have private 256-unit hidden layers.
The candidate scorer sees 1,622 coordinates. The win head uses one linear
accept logit with a zero pass logit before the legality mask. The call and
route hidden layers have width 128.

The 375-wide state vector retains last-tedashi identity,
yaku feasibility, availability, dora multiplicity, threat summaries and own
progress. Candidate inputs retain selected-hand yaku/fu, value bounds,
shanten/ukeire, kan efficiency, end-of-wall analysis and action flags.
Full candidate-bank arrays are gathered by action, never flattened per head.

Old checkpoint shapes are incompatible with this architecture. Explicit
transfer and validation are required before continued training; source changes
do not restart training or change serving deployments.

The actor derives an any-opponent public threat flag on each board. A
zero-initialized 1 × 256 projection adds it to policy evidence before the
policy context blocks. Hypothetical call boards use the same rule.
