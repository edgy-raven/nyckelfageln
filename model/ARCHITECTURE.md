# Event attention and joint moves

The model has 22,601,713 trainable parameters including all prediction
heads. All training modes use the same architecture.

## Event memory

The [event encoder](temporal.py) uses one 128-wide token per observed event.
It sums embeddings of event type, actor, source, physical tile and consumed
copies. The first event includes the viewer’s initial hand. Two causal
blocks use four heads, rotary positions, residuals and a 256-wide GELU
feedforward layer. A shared projection emits keys and values. Padding
cannot contribute to valid queries. Hidden opponent draws have a known
actor and no tile identity. Each decision carries its own prefix.

## Current board

The predictive reader projects current tile, seat and global fields onto
39 rows of width 256. It runs spatial attention, cross-attention to the
event memory and another spatial block. The register, own seat and
count-weighted hand mean feed a 768 → 2048 → 768 residual, then a
512-wide projection. Three opponent rows feed the belief heads and critic.

Three predictive GELU residuals start with zero output projections so
older weights preserve the initial predictions. A 512 → 256 → 512 layer
mixes the four seat reads of the causal history once per decision.
After spatial attention, each opponent attends over the 34 tile rows
using scaled dot products. A shared 512 → 432 → 256 layer combines the
seat and its attended tiles to update that opponent. A 512 → 512 → 512
layer refines the normalized board summary.

The decision reader has independent projections, blocks and queries. It
uses a 768 → 1792 → 768 residual and reads the detached predictive rows
and memory. Private policy layers incorporate detached belief evidence.

Recorded training uses 256-position chunks for dynamic reader rows. A partial
chunk is padded on the batch axis and trimmed after the reader. Attention
operates within each position, so the extra rows cannot affect real ones.
The event encoder runs once per parent batch. Both belief refinements and
completion evidence reuse the same observed features for a given board.

Accepted chi/pon branches gather the observed memory by parent index.
They update the current fields and completion evidence and inherit the
parent opponent posterior. The [move encoder](encoder.py) computes
count-weighted tile sums across the hand bank in a single matrix product.
Red counts, melds, three yaku distances and cut features distinguish
resulting hands. A 640-wide correction combines the decision board and
move evidence. The actor pools legal moves, then scores each complete
action. Settlement uses the live predictive candidate and the correction.
Conditional Q uses the decision board and move adapter.

## Beliefs

For imitation, one zero-initialized matrix adjusts current beliefs for
the policy. A 128 by 17 tile projection adjusts shanten, wait count,
conditional improving tiles, ordinary and red counts and ron eligibility.
Route affinity stays fixed during imitation. Reapply
wait calibration, concealed hand size and legality constraints. Accepted
calls reuse the parent opponent estimates. The critic and all completion
forecasts consume the original, unadjusted evidence. Loading an earlier
checkpoint starts the projection at zero.

Eight supervised groups predict opponent shanten, improving tiles conditional
on shanten, expected concealed tile counts, completion yaku, own completion
han/fu, scorable shape availability, candidate route affinity and ron
eligibility. Their readouts use direct
public engineered features plus learned representations. The compact belief
refinement has width 384. The private improving-tile and concealed-count
projections have width 96. Shanten and both completion projections use 128.

Concealed counts are expected counts of 37 physical tile codes for each of
three opponents. A masked softmax allocates the known concealed hand size;
there is no categorical count distribution or iterative projection solver.
One width-128 tile-attention block refines counts and conditional improving
logits. Public impossibility masks constrain shanten, yaku and ron support.

A zero-initialized 128 by 13 projection reads the contextual tile tokens.
One pooled output adjusts tenpai log odds. Three other shanten classes
are normalized conditional on being outside tenpai. Six pooled scores
adjust a prior interpolated from the inherited wait mass. Six queries
attend over the 34 tile types, mixed by predicted wait count. Their
residual refines only the tenpai slice. A log-odds shift and proportional
correction match its summed marginals to the expected count. The 5–9 bin
uses midpoint 7. Older checkpoints initialize this projection to zero.
The old shanten posterior is preserved. Wait mass can change through
smoothing and the lower bound of one wait.

A separate 759 → 64 → 102 GELU correction uses the predictive summary
and observed evidence. Its output starts at zero. It adjusts only the 34
ready logits per opponent before the calibration step. The original wait
count prior, non-ready slices and shanten probabilities remain independent
of this correction.

Predicted evidence is detached when consumed by another prediction path.
Supervised readouts use 10% dropout; evidence consumed during policy inference
stays deterministic. Completion targets describe a selected highest-point
ordinary completion witness for the next observed tenpai shape, rather than
an eventual-win probability.

Ready cuts use their own native maximum point values, separately for ron
and tsumo. Dama and riichi index different ranges. An unavailable mode
has zero mass. Equal-point han/fu classes share mass according to the
board prior. At declaration decisions the shared policy context omits
the mixed score forecast. The critic reads the per-cut distribution.

A detached 601-wide board and cut vector predicts two availability logits.
A separate policy projection reads the 76 conditional score probabilities
and two availability probabilities. Both projections initialize at zero
when transferring earlier checkpoints. Serving signatures are unchanged.

## Policy

Two 768→384→768 residual refinements combine the upper actor-board state with
detached belief evidence. Candidate attention reads detached legal candidate
vectors. A shared candidate scorer adds a 512 → 1472 → 1 residual to
the linear score of the 512 input values.
Final policy-only scoring consumes route and constrained ron probabilities.
Five heads cover discard, riichi/discard, response, kan and win/pass.

The training and export paths project the board part of the final affine
layer once per decision and the move part once per legal candidate. They
add the projection and the bias before GELU. On loading an older
checkpoint, multiply the 1472 × 512 output matrix by the final 512 × 1
readout. Store the product divided by 100 and scale its contribution by
100 to approximate the old effective AdamW step. The initial function is
preserved up to rounding. Subsequent updates can differ. New checkpoints
store only the direct scalar residual and the skip readout.
During Q warm-up the model skips policy
refinements, pooling, policy scores and summaries. Route and ron evidence
and the shared decision move remain available to settlement and Q.

Each call competes with its follow-up cut as a single move. Pass and open kan have no immediate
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
Two 384→1920→384 residual blocks refine common predictive context. Shared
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
The policy also reads detached expected ordinary deal-in cost in units of
10,000 points. It uses the immediate score distributions for the three
opponents and the six joint single/double ron events, counting honba once.
Events involving known responsibility payments are omitted from this
feature. A zero-initialized scalar preserves the old policy at migration.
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

## Joint response scores and placement thresholds

Each accepted chi or pon candidate is the complete call and subsequent
discard. The shared candidate scorer evaluates its resulting state. Its raw
discard score competes directly with other complete candidates, pass and open
kan in the 150-action response distribution. There is no separate normalized
call-choice distribution or conditional-discard normalization. Existing
legality, opening symmetry and final-wall support transforms still apply.

The shared observed context includes 36 placement-reversal thresholds.
For each relative winner and each of three opponents, three routes describe
direct ron, ron from a third player and tsumo. Each threshold is the minimum
attainable basic-point class that overtakes the opponent under current scores,
dealer payments, honba, riichi sticks and initial-dealer tie priority. Zero
means already ahead and the final sentinel means unreachable. Classes include
stacked yakuman and are normalized by the sentinel index for neural inputs.
This describes hypothetical scoring requirements without claiming that the
current hand can realize the required value. Action-conditioned settlement
predictions retain their existing legality and hand-value supports.

The new inputs require matching native code, records and exports.
Older model checkpoints require explicit weight migration.

### Compiled event prefixes

The fixed-batch training path groups event histories by the last nonempty
slot. If the shortest three eighths fit 64 slots and the shortest seven
eighths fit 128 slots, it runs those two groups and the remaining eighth
at widths 64, 128 and 192. Other batches keep the full width. No valid
event is cropped. The output is zero-padded and restored to its original
order before the board readers use it. Both readers and accepted calls
reuse the rotated keys. Aligned static boards compile directly. Sparse
rows use the fixed chunk loop.
