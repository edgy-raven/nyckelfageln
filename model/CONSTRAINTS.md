# Constraints and gradients

[Architecture](ARCHITECTURE.md) · [Training objective](../training/OBJECTIVE.md)

## Legal support

The native engine determines legal actions. Forward masks remove unavailable
choices before policy normalization. Uncomputed candidate slots are padding;
they do not receive a penalty for their arbitrary score offset. Positions
without a legal win opportunity do not train the model to decline wins.

Opponent shanten is fixed to tenpai after declared riichi or four fixed melds.
The observed shanten selects the improving-tile logits for supervision.
Only the tenpai slice has a constrained expected number of tile types.
The readiness loss cannot update the relative distance logits through
their normalizer. Tile identities remain multi-label.
Structural wait probability combines predicted tenpai and conditional tile
completion. The actor consumes detached belief evidence.
The count head predicts one expected concealed count per opponent and physical
tile code. A masked softmax over available tile types allocates the known
concealed hand size (13 minus three per meld). Unavailable types receive zero;
expected counts sum to that hand size. Known meld tiles are separate public
facts. There is no iterative solver, rounding, categorical count distribution
or shared-copy projection. Individual expected counts are not hard-capped by
the remaining copies; availability and shared-copy consistency beyond zero
support are learned from supervision.


Completion yaku masks exclude publicly impossible combinations. Our own
completion-score probabilities respect the corresponding yaku lower bounds and yakuman mass.
Possible yaku do not become positive labels merely because they are feasible.
Candidate ron requires a structural wait and learned eligibility, with zero
liability for publicly safe tiles and actions without a discard.
Both wait and eligibility are inferred from the observed state once per
opponent and tile. Changing a hypothetical hand or cut does not change the
opponent posterior. Hypothetical calls inherit the parent posterior; their
future completion and settlement predictions can depend on the action.

Settlement support enforces score legality, dealer shares, deposits, claim
priority and hand-ending rules. Public river eligibility constrains the four
nagashi outputs and their derived qualifier combinations; exact rules supply
their transfers. Established pao fixes the responsible payer and yakuman
score support. Prospective third-dragon/fourth-wind discard flags inform
learned future risk without forbidding those actions. Last-discard boundaries still allow ron before
a draw or abort. Four fixed melds imply tenpai but do not imply a riichi
deposit. Call attempts retain the possibility of preemption by other claims.

Opening symmetry pools equivalent discards without changing their total
probability. Final-wall safety rules preserve legal branch mass and retain
possible nagashi mangan outcomes.

The immediate gate enumerates survival and joint ending events, rather than
multiplying independent opponent ron probabilities. Genbutsu and other public
impossibility masks make the corresponding immediate ron outcomes exactly
zero. Survival forecasts may still contain later deal-ins. Forced endings
remove survival only where resolution is already determined by public rules;
response candidates retain competing claims and accepted-call continuations.
Immediate settlement support also constrains pending deposits and exact
possible ending/readiness states. Riichi payments occur only when the
corresponding declaration survives the preempting claim.

## Gradient boundaries

| Objective or connection | Gradient behavior |
| --- | --- |
| Direct belief supervision | Trains the belief readout and its shared representation |
| Boundary outcome likelihood | Trains the shared immediate gate and critic context |
| Conditional settlement likelihood | Trains the observed immediate/survival settlement branch and shared context |
| Alternative ron amounts | Train the shared score-cell projection and immediate score readout with detached player context |
| Conditional raw-Q regression | Trains the value readout, event attention and decision features. Settlement state, player context and gate probabilities are detached |
| Candidate route supervision | Match replay trains the readout and shared candidate/board encodings |
| Immediate ron supervision | Actual waits train eligibility and the shared encoder directly. Combined risk is diagnostic. |
| Belief consumed by another prediction | Detached at the consumption boundary |
| Predictive memory, predictive moves and beliefs consumed by the actor | Detached |
| Human imitation | Update private policy evidence, threat context, refinement, candidate pooling and action heads. Train private current-state corrections on direct labels. Freeze match predictions and shared inputs |
| Q and boundary components consumed by actor or policy optimization | Detached |
| Upper `actor_board` consumed by Q | Shared by Q, settlement and policy |
| Policy evidence, refinement, capacity and final action readouts | No Q gradient |

Board-level beliefs read observed state and our current concealed hand, with
no candidate-bank pooling or candidate-analysis inputs. Policy-only refinement consumes detached predictive evidence. The upper
actor-board representation is also consumed directly by Q; it is not a
policy-only branch. Unknown targets,
padding, already-riichi decisions and forced choices contribute no supervised
training mass. Discretionary dama discards remain eligible.

Hard masks constrain predictions and supervised likelihoods.
Count supervision retains
its observed-target regression and differentiable normalization.

Settlement likelihood joins the eight supervised beliefs as one calibrated
group; raw Q MSE is the other group. Conditional Q regression does not train
the boundary gate, which is supervised by settlement likelihood.

## Data and checkpoint contracts

Feature layouts, labels and score vocabularies must agree across datasets,
weights and exports. Consumers validate the declared schema and signatures.
Regenerate records when their contract changes; changing metadata does not
convert stored tensors. A released export must be used with its matching
source and feature producer.


`boundary_event` is required for every valid split-Q training row. It records
actual immediate resolution, including the joint winner set and draw state;
legal-ron availability is not an outcome label. Padded rows carry zero mass.
Unknown labels, impossible observed boundaries and unsupported settlements
fail validation. Unplayed alternatives acquire labels only from their own
simulated continuation. Exact archive sidecars preserve the original record
order and validate the source identity before joining labels.

Warm starts load compatible weights; incompatible architectures require an
explicit checkpoint migration. Q initialization is a warm-up of the learned
J estimates, settlement and beliefs. It starts with fresh optimizer, cursor,
seed and zero exposure/step counters; Q continues fitting in later stages.

The MMD mirror snapshots the complete network before critic fitting, including
the boundary and surviving settlement-event probabilities read by its actor. It remains fixed through
the critic and actor phases; copying only actor layers is insufficient.
