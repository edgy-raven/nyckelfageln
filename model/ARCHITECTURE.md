# Current architecture

The repository supports one architecture, with 20,529,032 trainable parameters.
`network.JointPolicyPayment` owns the actor, supervised beliefs and settlement/Q
model. Layer names are retained for compatible checkpoint loading; there are
no runtime architecture variants.

## Inputs and shared representations

Native public feature rows describe the current decision. Sparse accepted
chi/pon states carry separate rows and owner/option indices. Current and
hypothetical hands share the hand encoder. No opponent concealed information
or future outcome is a prediction input.

A 32-channel shared tile embedding feeds the hand, river and belief encoders.
The hand bank retains suit convolutions, honor processing and tile-sum evidence.
Three masked river convolutions with dilations 1, 2 and 4 and cross-river
attention provide public river summaries. Table context and the current hand
feed two upper representations, each with a 512-coordinate output:

| Representation | Residual blocks | Consumers |
| --- | --- | --- |
| Predictive board | Six, 512→336→336→512 | Beliefs, candidates, settlement and Q |
| Upper actor board | Two, 512→768→768→512 | Policy and Q |

The second representation retains the historical `actor_board` layer names.
It is shared by Q and policy. Q gradients reach its twenty trainable arrays;
policy-only refinements and action readouts remain disconnected from Q.

## Beliefs

Seven supervised groups predict opponent shanten, improving tiles conditional
on shanten, expected concealed tile counts, completion yaku, own completion
han/fu, candidate route affinity and ron eligibility. Their readouts use direct
public engineered features plus learned representations. The compact belief
refinement has width 384; private head projections have width 128.

Concealed counts are expected counts of 37 physical tile codes for each of
three opponents. A masked softmax allocates the known concealed hand size;
there is no categorical count distribution or iterative projection solver.
Two width-128 tile-attention blocks refine counts and conditional improving
logits. Public impossibility masks constrain shanten, yaku and ron support.

Predicted evidence is detached when consumed by another prediction path.
Supervised readouts use 20% dropout; evidence consumed during policy inference
stays deterministic. Completion targets describe a selected highest-point
ordinary completion witness for the next observed tenpai shape, rather than
an eventual-win probability.

## Policy

Two 768→384→768 residual refinements combine the upper actor-board state with
detached belief evidence. Candidate attention reads detached legal candidate
vectors. A shared candidate scorer includes 512→1024→512 residual capacity.
Final policy-only scoring consumes route and constrained ron probabilities.
Five heads cover discard, riichi/discard, response, kan and win/pass.

Response decisions factor a six-way call choice with the ordinary discard
network on sparse after-call states. Pass and open kan have no immediate
follow-up discard state. Legal support and opening symmetry preserve branch
mass. The canonical critic address space contains 295 action slots; only
active candidates are evaluated.

The latest resolved discard is immediately ron-safe before our next draw or
accepted call, provided counters establish that no opponent has since drawn
and no later opposing meld invalidates the guarantee. An unresolved response
window is not safe under this rule. Safety changes immediate risk, not later
survival-conditional deal-in forecasts.

## Settlement and Q

`PaymentCritic` combines candidate, public player and detached belief context.
Six 384→240→384 residual blocks refine common predictive context. Shared
player projections and attended whole-event tokens encode joint outcomes.
The actor-board state enters an early 896→768→384 residual fusion before Q's
event attention. There is no policy-only readout feedback into Q.

The immediate boundary distribution has 61 classes: survival and 60 joint
ending events. Separate immediate and survival-conditional settlement
readouts model claim scores, deposit masks and pao allocations. Exact rules
supply legal transfers, honba, deposits, multiple-ron and nagashi handling.

Conditional Q predicts a value for each boundary class. Final Q is their
boundary-probability-weighted mixture. Observed boundary labels select the
conditional regression target; Q regression does not train gate probabilities.
Settlement likelihood supervises the gate and observed settlement branch.
The policy reads detached boundary/settlement evidence and uses detached Q
as a training target. See [objectives](../training/OBJECTIVE.md).

## SavedModel interface

`actions.SERVING_OUTPUTS` declares the runtime output shapes. Exported `policy`
and `serving_default` signatures use the sparse input contract in
`log_dataset.call_states`. `model.inference.Predictor` validates the schema.
Keep exported source and weights together. The exporter checks finite outputs,
normalized distributions and before/after-save numerical parity.

Historical checkpoints must use their matching source. Compatible current
checkpoints load directly; changing their metadata cannot convert an older
architecture. [Constraints](CONSTRAINTS.md) describes gradient and data rules.
