# Training objective

The schedule is Q warm-up → unweighted imitation → weighted imitation →
self-play. Call the utility **J**:

```
J = expected ST3 / 100 + 0.5 * (P(first) - P(fourth))
```
`model/joint_settlement.py` derives it from the observed hand settlement:
terminal match states use exact ST3 and placement; nonterminal states use a
fixed Gumbel continuation forecast from scores, remaining hands and dealer
opportunities. This defines J for training; ST3 and placement remain useful
match-evaluation components. Q estimates expected J conditional on an action.
No external policy supplies labels, opponents, KL anchors or acceptance gates.

## Q warm-up and observed outcome fitting

Q initialization is a warm-up before imitation. It fits Q, settlement and
beliefs without action cross-entropy. These estimates continue training
through both imitation stages and self-play; initialization does not require
a fully converged critic. Its exposure budget is `--q-passes`, distinct from
the optimizer learning-rate warmup controlled by `--warmup-steps`.

The immediate boundary has 61 classes: survival plus 60 joint ending events.
The settlement model predicts immediate and survival-conditional outcomes.
Q is the probability-weighted mixture of their conditional value readouts.
Observed `boundary_event` chooses the supervised conditional Q branch; the
regression target is J derived from the observed settlement. Conditional Q
regression does not train the gate. Settlement likelihood supervises the gate and settlement.

The fixed loss is:

```
1.1923115968276727 * (settlement NLL + seven belief losses)
+ 3.769169696847093 * conditional Q MSE
```

The seven beliefs are opponent shanten, improving tiles conditional on shanten,
concealed counts, completion yaku, own completion han/fu, candidate route
and candidate ron eligibility. Nagashi belongs to settlement likelihood.
Raw-versus-constrained auxiliary penalties have zero objective weight; hard
legality and public impossibility masks remain active. Unknown targets,
padding and non-trainable decisions have zero mass.

## Imitation

Unweighted imitation adds recorded-action cross-entropy at coefficient one.
Weighted imitation instead adds `w * cross_entropy`, with detached advantage:

```
gap = Q(recorded action) - sum_a policy(a) * Q(a)
w_raw = exp(min(gap / beta, log(20)))
w = w_raw / mean(w_raw)
```

Beta targets effective sample fraction 0.75 over eligible rows across all
replicas, within bounds 0.0001–1.28. Neither Q nor belief fitting is reweighted.
Natural-stream agreement is reported separately from the focused examples.

## Self-play policy improvement

The mirror is a complete own-network snapshot made before collecting a round
and fitting its critic. It remains fixed through both optimizer phases.

```
policy_loss = -sum_a (policy(a) - mirror(a)) * stop_gradient(Q(a))
              + 0.3 * KL(policy || mirror)
```

Actor updates also include the seven supervised belief losses at the fixed
belief-group coefficient. Q/settlement fitting is the preceding critic phase.
There is no second KL term or outside reference model.

## Gradients and optimization

Q and settlement learn shared predictive representations. Q also consumes the
512-dimensional upper `actor_board` representation: it is shared by Q and
policy despite its historical name. Policy-only evidence, refinement,
capacity and final action readouts do not receive Q gradients. Predicted
belief evidence consumed by the policy is detached. Q used as a policy target
is detached. See [constraints](../model/CONSTRAINTS.md) for the full boundary.

AdamW uses weight decay 1e-4 and per-variable norm clipping at one after global
gradient summation. BF16 compute and FP32 variables/probabilities are retained.
Supervised belief readouts have 20% training dropout; consumed predictions,
shared encoders and settlement/Q readouts remain deterministic.

## Acceptance

Numerical and contract tests establish correctness, not playing strength.
Use held-out recorded metrics and complete duplicate seat rotations against
own checkpoints, with independent evaluation seeds. Human judgment decides
whether the candidate is accepted. Completion does not deploy a model.
