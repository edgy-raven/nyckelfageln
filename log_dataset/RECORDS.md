# Record contract

[Build a dataset](README.md)

## Training positions and sampling

Reserved evaluation games are excluded before deterministic train, validation
and held-out partitioning. Historical ranks select all 9+ dan seats, 75% of
8d seats and 50% of 7d seats. Other players still supply game context.

Forced moves supply replay context only. A riichi decision selects both the
declaration and its discard. Staying dama also supplies an ordinary discard
row when multiple distinct cuts are legal. Declaration discards and subsequent
locked discards supply context only; optional wins and kans remain decisions.
Replay reconstructs missed-win furiten before exposing ron choices. A passed
ron after riichi cannot create later ron-pass labels in that hand. A legal
ron declined on the last discard remains a win-pass row before an exhaustive
draw. Accepted calls censor other seats' losing claims, which are not labeled
as passes.

Recorded training draws a corpus-sized budget per pass using 50% natural and
50% focused examples. The raw reader remains natural; only the training loader
applies emphasis. Focus uses public threat, keiten, improving calls,
riichi/dama and South 4, including every honba. Eligible rows use seeded
sampling and balanced category targets.
See the [training sampler contract](../training/README.md).
Any public opponent threat qualifies a discard row with a legal alternative,
including when all discards leave the same shanten. The loader computes this
from existing corpus fields. New records also store `feature/any_visible_threat`
as a scalar integer (0 or 1). Legacy rows derive the same flag from public
fields; the model derives it on both ordinary and hypothetical call boards.
Yaku routes and stored dataset priority values do not select focused examples.

Validation uses a deterministic 1/16 decision sample from the natural
validation partition, stored separately to avoid scanning training shards.
[afk.py](afk.py) excludes hands with suspected inactivity: consecutive long
all-tsumogiri hands, or long unforced tsumogiri runs ignoring improving draws
outside tenpai and opponent riichi. These are behavioral heuristics; archives
have no timeout signal. A flagged hand is removed for every seat while other
hands retain their context.

## Features and labels

The [native engine](native_collection/README.md) extracts public features.
[replay.py](replay.py) reconstructs decisions; [training_targets.py](training_targets.py)
and [scoring.py](scoring.py) produce labels. Hidden hands and later outcomes
are available to target generation, never to policy inputs.
[records.py](records.py) defines label names, shapes and serialization.

`label/boundary_event` records what happens while resolving the chosen action.
Zero means the hand survives; positive values are one plus the event index in
`boundary_outcomes.EVENTS`, matching the joint settlement event contract.
This preserves joint ron winners, exhaustive readiness, aborts, and nagashi.
Riichi includes the selected cut. Accepted chi/pon includes its follow-up cut;
a competing ron can instead preempt the intended call. Passing a win or kan
does not include a later own discard. These outcomes never enter model inputs.

New replay observations carry the label inline. An older record decodes to
`-1`, distinguishable from known survival. Split-Q training requires exact
labels, supplied for an existing immutable corpus by `boundary_labels.py`:

```sh
python -m log_dataset.boundary_labels --data DATA --output BOUNDARY \
    --workers 16 --archive-fallback RETAINED_ARCHIVES
```

The builder aligns each record to one archive event using its hand identity,
actor, phase, four discard counters, live-wall count and kan count. Nonunique
or missing matches fail. It verifies source shard hashes and writes identity
and output hashes. Set `NYCK_BOUNDARY_LABELS=BOUNDARY` to attach the verified,
one-byte-per-record sidecars before partition selection and shuffling. Existing
dataset schemas remain immutable; the extension has its own completion receipt.

Legacy response-pass rows immediately preceding a proven triple-ron abort are
censored: the three players claimed ron, so their call/pass intentions were
never observed. `boundary_censoring.py` audits these rare rows against the
archived hand and native ron legality. For an unannotated abort it also rules
out wall exhaustion, four declarations, multiple-owner four-kan and four-wind
aborts before inferring the three claims. Ambiguous cases are retained without
inventing actions. The corrected replay producer emits the three win accepts
only when this proof succeeds, and suppresses the fabricated call-pass rows.

```sh
python -m log_dataset.boundary_censoring --data DATA --boundary BOUNDARY \
    --output CENSORING --workers 16 --archive-fallback RETAINED_ARCHIVES
```

Set `NYCK_BOUNDARY_CENSORING=CENSORING` alongside `NYCK_BOUNDARY_LABELS`.
The sparse receipt selects exact original shard offsets before partitioning
and shuffling. Originating cuts and observed accepted calls whose later cut
aborts remain eligible. Existing corpus and boundary sidecars are unchanged.
The configured exposure budget is unchanged; repeated sampling fills it from
valid rows. Excluded row counts and source hashes are recorded independently.

The native schema contains 103 tensors and 10,084 bytes per row. Scores and
ranks use current seat-wind order; other seat axes are actor-relative. Each
state has a 16-slot bank for its current hand, ordinary discards and kans.
The native contract specifies tile sentinels and the 110-row scoring map.

`initial_hand[37]` counts physical codes, separating red fives.
`public_events[192,8]` stores the observed hand prefix through the current
decision boundary. Each row holds kind, actor, target, tile and up to four
consumed tiles. Seats are viewer-relative and codes are offset by one.
Zero means absent. Kind IDs 1–12 denote start, draw, drawn discard, hand
discard, chi, pon, open kan, closed kan, added kan, dora, declaration and
acceptance. Opponent draws carry no tile. Post-call branches retain the
parent prefix. `meta/censored=1` excludes a row from training and validation
while preserving its source identity.

Every record requires `feature/post_call`, a variable-length byte string.
Each legal chi/pon entry contains one option byte (chi 0–2, pon 3) followed by
a stored row without the riichi prior, totaling 10,048 bytes. Other decisions store an
empty string. Calls accompanying a ron decision remain available after a
declined win. Open kan has no immediate discard state. Decode after local
row selection, concatenate the entries and construct their owner indices.

`reference/dora_tile_id` and `reference/dora_valid` preserve five ordered
indicator slots for a frozen reference policy, outside the learned feature
schema. IDs are base-34 marker identities with zero-filled unused slots.
The decoder exposes them as `labels.reference_inputs`. Indicator order cannot
be recovered from dora multiplicities; `reference_schema` records this
sideband separately.

Settlement supervision includes `round_end_kind`, `round_end_source` and
`round_end_tenpai`. The scalar int8 source is the actual ron discarder in
actor-relative seats, shared by all simultaneous winners; it is `-1` for
non-ron endings. It disambiguates split pao payer roles and multi-ron honba
allocation. These required targets never enter prediction features.

Belief labels cover counterfactual ron, local yaku-route affinity, opponent
concealed counts, shanten, ukeire, completion yaku and completion han/fu.
`candidate_yaku_affinity[16,3]` labels the local hand bank. Joint chi/pon
candidates are masked from parent-bank route supervision because their hands
belong to accepted-call states.

`round_completion_yaku` and `round_completion_score` use a highest-point
ordinary ron/tsumo witness for the next observed tenpai shape. Completion
score includes actual declared riichi, visible dora and applicable menzen
tsumo, without hypothetical ura, ippatsu or special-event bonuses. Recorded
score labels retain their four-seat evidence layout; the current completion
score head and loss consume only actor-relative seat zero. Yaku supervision
still covers all four seats. No record regeneration is required for this
output-head removal.

[training_data.py](training_data.py) also stores `critic/bonus` and
`critic/score`: categorical added-han labels and total-han/fu classes
conditional on added han, retained as recorded scoring evidence. The current
critic does not consume these sidebands: observed terminal payments supervise
its single total han/fu distribution through settlement likelihood. Recorded
future scoring values are never encoder inputs.

Action labels include `continuation_discard`. Metadata identifies the game,
hand, decision, actor and partition; sampling sidebands remain separate.
`records.parse_batch` returns inputs and labels;
`training_data.parse_batch` additionally returns critic supervision.

Consumers validate schemas and scoring definitions against
`dataset_summary.json`. Rebuild into a new directory after a contract change;
editing metadata cannot convert existing records. See
[model architecture](../model/ARCHITECTURE.md) for prediction meanings.

## Recorded training targets

Prepared records preserve played actions, exact boundary/settlement outcomes
and seven belief labels. Training consumes those observed targets directly.
Older archives may retain external-policy annotation fields as historical
metadata; current training neither requires nor reads those action fields.
Weighted imitation compares recorded-action Q with current-policy expected Q.

Full-game ingestion corroborates omitted riichi acceptances before draws or
aborts against the next hand's scores and riichi pot. Missing paid deposits
are annotated on the existing terminal event and included as 1,000-point bank
payments. Four-riichi endings also receive their abort reason. This includes
riichi declared immediately before a four-kan abort. Event indices and decision
inputs stay unchanged. Declarations interrupted before payment retain their
unpaid sticks; missing or inconsistent score evidence is an error, never a
masked target.

The main corpus backfill writes a row-aligned byte flag for every train and
validation record. Set `NYCK_THREAT_BACKFILL` to its completed directory to join
the flags before partition selection, including when boundary censoring is
enabled. The manifest binds the sidecar to the dataset summary and records
the source and flag digests for each shard.
