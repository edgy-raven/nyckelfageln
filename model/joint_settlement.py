"""Scored hand endings and bank transitions, with coexisting ron claims.

The learned tensor describes events and hand scores. Monetary transfers are
computed by rules, including double ron, dealer repeats and deposit priority.
"""

import itertools

import numpy
import tensorflow as tf

from log_dataset import scoring
from model import losses, outcomes, payment_scoring

DEPOSITS = numpy.array(
    [[(mask >> seat) & 1 for seat in range(4)] for mask in range(16)],
    numpy.float32,
)
# kind, discarder (or tsumo winner), absolute winner bits, draw mask.
# Single and double ron claims; triple ron shares the general abort event.
READOUT_EVENTS = (
    tuple(
        (
            0,
            payer,
            sum(
                1 << ((payer + offset + 1) % 4)
                for offset in range(3)
                if mask & (1 << offset)
            ),
            0,
        )
        for payer in range(4)
        for mask in range(1, 7)
    )
    + tuple((1, seat, 1 << seat, 0) for seat in range(4))
    + tuple((2, -1, 0, mask) for mask in range(16))
    + ((3, -1, 0, 16),)
    + tuple((4, seat, 1 << seat, 0) for seat in range(4))
)
EVENTS = READOUT_EVENTS[:45] + tuple((4, -1, mask, 0) for mask in range(1, 16))
DRAW_EVENTS = numpy.array([i for i, row in enumerate(EVENTS) if row[0] == 2])
BASE_VALUES = numpy.array(
    sorted(
        {
            8000 * fu if han == 0 else outcomes.basic_points(han, fu)
            for han, fu in payment_scoring.SCORES
        }
    ),
    numpy.int32,
)
SCORE_TO_BASE = numpy.array(
    [
        BASE_VALUES
        == (8000 * fu if han == 0 else outcomes.basic_points(han, fu))
        for han, fu in payment_scoring.SCORES
    ],
    numpy.float32,
)


# Each claim has ordinary base values plus full-stack Tenhou pao atoms.
TSUMO_CELLS = tuple(
    tuple(
        index
        for index, cell in enumerate(scoring.CELLS[:24])
        if cell[0] == 1 and cell[2] == winner
    )
    for winner in range(4)
)
SCORE_HEADS = tuple(range(12)) + tuple(cells[0] for cells in TSUMO_CELLS)
EVENT_CLAIMS = numpy.array(
    [
        [
            kind == scoring.CELLS[head][0]
            and bool(winners & (1 << scoring.CELLS[head][2]))
            and (kind == 1 or payer == scoring.CELLS[head][1])
            for head in SCORE_HEADS
        ]
        for kind, payer, winners, _ in EVENTS
    ]
)
CLAIM_CELLS = numpy.array(
    [
        [
            index
            for index, cell in enumerate(scoring.CELLS[:24])
            if cell[0] == scoring.CELLS[head][0]
            and cell[2] == scoring.CELLS[head][2]
        ]
        for head in SCORE_HEADS
    ]
)
CLAIM_VALUES = numpy.r_[BASE_VALUES, numpy.tile(8000 * numpy.arange(1, 5), 3)]
CLAIM_PAYERS = numpy.array(
    [
        [scoring.CELLS[head][2]] * len(BASE_VALUES)
        + [
            seat
            for seat in range(4)
            if seat != scoring.CELLS[head][2]
            for _ in range(4)
        ]
        for head in SCORE_HEADS
    ]
)

ORDINARY_ALLOCATION = numpy.array(
    [
        [
            seat == scoring.CELLS[head][2]
            or (scoring.CELLS[head][0] == 0 and seat == scoring.CELLS[head][1])
            for seat in range(4)
        ]
        for head in SCORE_HEADS
    ]
)


def claim_transfers():
    transfers = numpy.zeros((4, 16, len(CLAIM_VALUES), 36), numpy.int32)
    honba = numpy.zeros_like(transfers)
    for dealer, claim, atom in itertools.product(
        range(4), range(16), range(len(CLAIM_VALUES))
    ):
        kind, source, winner = scoring.CELLS[SCORE_HEADS[claim]]
        liable = CLAIM_PAYERS[claim, atom]
        value = CLAIM_VALUES[atom]
        for cell in CLAIM_CELLS[claim]:
            payer = scoring.CELLS[cell][1]
            if liable == winner:
                factor = (
                    (6 if winner == dealer else 4)
                    if kind == 0
                    else (2 if winner == dealer or payer == dealer else 1)
                )
                active = kind == 1 or payer == source
                transfers[dealer, claim, atom, cell] = (
                    active * 100 * ((factor * value + 99) // 100)
                )
                honba[dealer, claim, atom, cell] = active * (
                    300 if kind == 0 else 100
                )
            else:
                total = value * (6 if winner == dealer else 4)
                transfers[dealer, claim, atom, cell] = (
                    total * (payer == liable)
                    if kind == 1
                    else total // 2 * ((payer == liable) + int(payer == source))
                )
                honba[dealer, claim, atom, cell] = 300 * (payer == liable)
    return transfers, honba


CLAIM_TRANSFERS, CLAIM_HONBA = claim_transfers()


def settlement_support():
    """Enumerate score/allocation atoms, with deposits on a separate axis."""
    rows, transfers, selectors, honba = [], [], [], []
    for dealer in range(4):
        for event_id, (kind, payer, mask, draw) in enumerate(EVENTS):
            winners = [seat for seat in range(4) if mask & (1 << seat)]
            collector = (
                min(winners, key=lambda seat: (seat - payer) % 4)
                if kind < 2
                else -1
            )
            heads = [
                SCORE_HEADS.index(
                    next(
                        index
                        for index, cell in enumerate(scoring.CELLS[:24])
                        if cell[0] == kind
                        and cell[2] == winner
                        and (kind == 1 or cell[1] == payer)
                    )
                )
                for winner in winners
                if kind < 2
            ]
            for values in itertools.product(
                *[
                    [
                        atom
                        for atom in range(len(CLAIM_VALUES))
                        if atom < len(BASE_VALUES)
                        or not ORDINARY_ALLOCATION[
                            head, CLAIM_PAYERS[head, atom]
                        ]
                    ]
                    for head in heads
                ]
            ):
                payment = numpy.zeros(36, numpy.int32)
                bonus = numpy.zeros(36, numpy.int32)
                for winner, head, value in zip(winners, heads, values):
                    payment += CLAIM_TRANSFERS[dealer, head, value]
                    if winner == collector:
                        bonus += CLAIM_HONBA[dealer, head, value]
                if kind == 2:
                    count = int(DEPOSITS[draw].sum())
                    if 0 < count < 4:
                        for cell, (mode, source, winner) in enumerate(
                            scoring.CELLS[:36]
                        ):
                            if (
                                mode == 2
                                and not DEPOSITS[draw, source]
                                and DEPOSITS[draw, winner]
                            ):
                                payment[cell] = 3000 // (count * (4 - count))
                elif kind == 4:
                    for cell, (mode, source, winner) in enumerate(
                        scoring.CELLS[:36]
                    ):
                        if mode == 2 and winner in winners:
                            payment[cell] = (
                                4000
                                if winner == dealer or source == dealer
                                else 2000
                            )
                for repeat in (range(2) if kind == 4 else (draw,)):
                    rows.append(
                        (dealer, kind, collector, repeat, mask, event_id)
                    )
                    transfers.append(payment)
                    honba.append(bonus)
                    selectors.append(
                        list(zip(heads, values)) + [(-1, 0)] * (2 - len(heads))
                    )
    return tuple(
        numpy.array(values, numpy.int32)
        for values in (rows, transfers, selectors, honba)
    )


SUPPORT, TRANSFERS, SELECTORS, HONBA = settlement_support()
CLASSES = outcomes.payment_classes(TRANSFERS)
COEFFICIENTS = numpy.array(
    [
        [int(recipient == seat) - int(payer == seat) for seat in range(4)]
        for _, payer, recipient in scoring.CELLS[:36]
    ],
    numpy.float32,
)
EVENT_ROWS = numpy.array(
    [
        numpy.flatnonzero((SUPPORT[:, 0] == 0) & (SUPPORT[:, 5] == event))[0]
        for event in range(len(EVENTS))
    ]
)


def observed_settlements():
    """Collapse score atoms with identical event and honba transitions.

    Only the bank collector's claim supplies honba. Within each group its
    matching atoms and the other claim's atoms remain independent.
    """
    groups, first, inverse = numpy.unique(
        numpy.concatenate(
            [SUPPORT, (HONBA @ COEFFICIENTS).astype(numpy.int32)], axis=1
        ),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    return (
        groups[:, :6],
        groups[:, 6:],
        SELECTORS[first, :, 0],
        numpy.stack(
            [
                numpy.any(
                    SELECTORS[inverse == group, :, 1, None]
                    == numpy.arange(len(CLAIM_VALUES)),
                    axis=0,
                )
                for group in range(len(groups))
            ]
        ),
    )


OBSERVED_STATES, OBSERVED_HONBA, OBSERVED_HEADS, OBSERVED_ATOMS = (
    observed_settlements()
)


def dealer_indices(dealer):
    """Select the contiguous settlement block for each position's dealer."""
    return (
        tf.cast(dealer, tf.int32)[:, None] * (len(SUPPORT) // 4)
        + tf.range(len(SUPPORT) // 4)[None]
    )


def bank_transfers(collectors, pot):
    """Bank movement for every position, settlement and deposit mask."""
    return (
        tf.one_hot(collectors, 4)[:, :, None]
        * (
            pot[:, None, None, None]
            + 1000
            * tf.reduce_sum(tf.constant(DEPOSITS), -1)[None, None, :, None]
        )
        - 1000 * tf.constant(DEPOSITS)[None, None]
    )


def claim_probabilities(inputs):
    """Only true yakuman can redirect a claim through responsibility."""
    score = tf.gather(inputs["score_probability"], SCORE_HEADS, axis=1)
    allocation = tf.nn.softmax(inputs["pao_logits"])
    # Responsibility assigned to the ron discarder is the ordinary transfer.
    ordinary = tf.reduce_sum(
        allocation * tf.constant(ORDINARY_ALLOCATION, tf.float32)[None],
        -1,
    )
    base = tf.linalg.matmul(
        score
        * tf.where(
            tf.constant(payment_scoring.SCORE_HAN == 0)[None, None],
            ordinary[..., None],
            1.0,
        ),
        tf.constant(SCORE_TO_BASE),
    )
    liable = tf.reduce_sum(
        (allocation * tf.constant(~ORDINARY_ALLOCATION, tf.float32)[None])[
            :, :, None
        ]
        * tf.one_hot(CLAIM_PAYERS[:, len(BASE_VALUES) :: 4], 4)[None],
        -1,
    )
    return tf.concat(
        [
            base,
            tf.reshape(
                score[..., None, -4:] * liable[..., :, None],
                [tf.shape(score)[0], 16, 12],
            ),
        ],
        -1,
    )


def public_inputs(features):
    return {
        "scores": tf.gather(
            tf.cast(features["scores"], tf.float32),
            tf.cast(features["seat_wind"], tf.int32),
            batch_dims=1,
        ),
        "honba": tf.cast(features["honba"], tf.float32),
        "pot": tf.cast(features["riichi_sticks"], tf.float32) * 1000,
        "first_dealer": (
            tf.cast(features["dealer_relative_seat"], tf.int32)
            - ((7 - tf.cast(features["hands_remaining"], tf.int32)) % 4)
        )
        % 4,
        "hand_number": 7 - tf.cast(features["hands_remaining"], tf.int32),
    }


def settlement_ranks(scores, first_dealer):
    """Rank settlement/deposit score tensors with initial-seat tie priority."""
    priority = (tf.range(4)[None] - first_dealer[:, None]) % 4
    return tf.reduce_sum(
        tf.cast(
            (scores[..., None, :] > scores[..., :, None])
            | (
                (scores[..., None, :] == scores[..., :, None])
                & (
                    priority[:, None, None, None, :]
                    < priority[:, None, None, :, None]
                )
            ),
            tf.int64,
        ),
        -1,
    )


def settlement_states(inputs):
    """Rule-derived outcomes depend only on the position, not its actions."""
    indices = dealer_indices(inputs["dealer"])
    classes = tf.gather(tf.constant(CLASSES, tf.int64), indices)
    support = tf.gather(tf.constant(SUPPORT, tf.int64), indices)
    bank = bank_transfers(support[:, :, 2], inputs["pot"])
    # Physical point transfers must not pass through reduced-precision GEMM.
    delta = tf.gather(
        tf.constant(TRANSFERS @ COEFFICIENTS, tf.float32), indices
    ) + inputs["honba"][:, None, None] * tf.gather(
        tf.constant(HONBA @ COEFFICIENTS, tf.float32), indices
    )
    scores = inputs["scores"][:, None, None] + delta[:, :, None] + bank
    return {
        "joint_classes": classes,
        "joint_bank": bank,
        "joint_scores": scores,
        "joint_ranks": settlement_ranks(scores, inputs["first_dealer"]),
        "joint_support": support,
    }


def event_legal(inputs):
    """Shared event/bank support, including deterministic last-discard facts."""
    kind = tf.constant([event[0] for event in EVENTS])
    payer = tf.constant([event[1] for event in EVENTS])
    ready = tf.constant(
        [
            [bool(mask & (1 << seat)) for seat in range(4)]
            for _, _, _, mask in EVENTS
        ]
    )
    claims = tf.constant(
        [
            [bool(mask & (1 << seat)) for seat in range(4)]
            for _, _, mask, _ in EVENTS
        ]
    )
    deposits = tf.constant(DEPOSITS, tf.bool)
    # A pending declarer's deal-in may precede acceptance or occur later.
    # Other endings require acceptance. Already paid sticks are in scores/pot.
    preempted = (kind[:, None] == 0) & (payer[:, None] == tf.range(4)[None])
    legal = tf.reduce_all(
        (~deposits[None, None] | inputs["deposit_allowed"][:, None, None])
        & (
            deposits[None, None]
            | ~inputs["deposit_required"][:, None, None]
            | preempted[None, :, None]
        ),
        -1,
    )
    legal &= tf.reduce_all(
        (kind != 2)[None, :, None, None]
        | ready[None, :, None]
        | ~(inputs["tenpai_required"][:, None, None] | deposits[None, None]),
        -1,
    )
    boundary = inputs["ending_draw_kind"] > 0
    ron = (kind == 0) & (payer == 0)
    allowed = ron[None] | tf.where(
        inputs["ending_draw_kind"][:, None] == 1,
        (kind[None] == 2) | (kind[None] == 4),
        kind[None] == 3,
    )
    allowed &= ~ron[None] | ~tf.reduce_any(
        claims[None, :, 1:] & inputs["ending_safe"][:, None], -1
    )
    allowed &= (kind != 2)[None] | tf.reduce_all(
        (inputs["ending_tenpai"][:, None] < 0)
        | (tf.cast(ready, tf.int32)[None] == inputs["ending_tenpai"][:, None]),
        -1,
    )
    # No further declarations can occur once this discard ends the hand.
    boundary_deposits = inputs["deposit_required"][:, None] & ~preempted[None]
    legal &= ~boundary[:, None, None] | (
        allowed[..., None]
        & tf.reduce_all(
            deposits[None, None] == boundary_deposits[:, :, None], -1
        )
    )
    # The merged abort retains the bank support of triple ron: exactly
    # one pending declarer's discard may end before accepting their stick.
    triple_preempted = tf.eye(4, dtype=tf.bool)
    triple_legal = tf.reduce_all(
        (~deposits[None, None] | inputs["deposit_allowed"][:, None, None])
        & (
            deposits[None, None]
            | ~inputs["deposit_required"][:, None, None]
            | triple_preempted[None, :, None]
        ),
        -1,
    )
    triple_legal &= ~boundary[:, None, None] | (
        (tf.range(4)[None, :, None] == 0)
        & ~tf.reduce_any(inputs["ending_safe"], -1)[:, None, None]
        & tf.reduce_all(
            deposits[None, None]
            == (inputs["deposit_required"][:, None] & ~triple_preempted[None])[
                :, :, None
            ],
            -1,
        )
    )
    legal |= (kind == 3)[None, :, None] & tf.reduce_any(triple_legal, axis=1)[
        :, None
    ]
    legal &= (kind != 4)[None, :, None] | tf.reduce_all(
        ~claims[None] | inputs["nagashi_allowed"][:, None], -1
    )[..., None]
    # Nagashi inherits the same feasible readiness/deposit combinations.
    legal &= (kind != 4)[None, :, None] | tf.reduce_any(
        tf.gather(legal, DRAW_EVENTS, axis=1), axis=1
    )[:, None]
    if "immediate_branch" in inputs:
        immediate = inputs["immediate_branch"]
        survival_bank = tf.reduce_all(
            deposits[None, None] | ~inputs["resolved_deposits"][:, None, None],
            -1,
        )
        legal &= tf.where(
            immediate[:, None, None],
            inputs["immediate_bank_legal"]
            & inputs["immediate_event_legal"][..., None],
            survival_bank,
        )
    return legal


def survival_event_support(inputs):
    """Existence of a legal bank assignment without enumerating 16 banks.

    Survival has no last-discard restriction. The smallest required deposit
    set witnesses feasibility; every superset only adds constraints. All 16
    readiness masks exist, so nagashi has feasible draw support whenever its
    required deposits are allowed.
    """
    kind = tf.constant([event[0] for event in EVENTS])
    payer = tf.constant([event[1] for event in EVENTS])
    ready = tf.constant(DEPOSITS, tf.bool)
    preempted = (kind[:, None] == 0) & (payer[:, None] == tf.range(4)[None])
    required = (
        inputs["deposit_required"][:, None] & ~preempted[None]
    ) | inputs["resolved_deposits"][:, None]
    legal = tf.reduce_all(~required | inputs["deposit_allowed"][:, None], -1)
    event_ready = tf.gather(
        ready, tf.constant([event[3] % 16 for event in EVENTS])
    )
    legal &= (kind != 2)[None] | tf.reduce_all(
        ~(required | inputs["tenpai_required"][:, None]) | event_ready[None],
        -1,
    )
    abort_required = (
        inputs["deposit_required"][:, None] & ~tf.eye(4, dtype=tf.bool)[None]
    ) | inputs["resolved_deposits"][:, None]
    legal |= (kind == 3)[None] & tf.reduce_any(
        tf.reduce_all(~abort_required | inputs["deposit_allowed"][:, None], -1),
        -1,
    )[:, None]
    claims = tf.gather(ready, tf.constant([event[2] for event in EVENTS]))
    return legal & (
        (kind != 4)[None]
        | tf.reduce_all(~claims[None] | inputs["nagashi_allowed"][:, None], -1)
    )


def branch_inputs(inputs, immediate):
    """The branch fixes declaration timing, not future ron eligibility."""
    return {
        **inputs,
        "immediate_branch": tf.cast(immediate, tf.bool),
        # Survival permits every later ending. Immediate support is supplied
        # explicitly by the boundary model and deposit masks.
        "ending_draw_kind": tf.zeros_like(inputs["ending_draw_kind"]),
    }


def conditional_factors(inputs, immediate, event=None):
    result = branch_inputs(inputs, immediate)
    for name in ("score_logits", "pao_logits", "deposit_logits"):
        result[name] = tf.where(
            immediate[:, None, None], inputs["immediate_" + name], inputs[name]
        )
    result["score_probability"] = tf.nn.softmax(result["score_logits"])
    if event is not None:
        legal = event_legal(result)
        survival = tf.nn.softmax(
            tf.where(tf.reduce_any(legal, -1), result["event_logits"], -1e9)
        )
        result["fixed_event_probability"] = tf.where(
            immediate[:, None],
            tf.one_hot(event - 1, len(EVENTS)),
            survival,
        )
    return result


def event_probabilities(inputs):
    legal = event_legal(inputs)
    deposit = tf.nn.softmax(
        tf.where(legal, inputs["deposit_logits"], -1e9)
    ) * tf.cast(legal, tf.float32)
    event = tf.nn.softmax(
        tf.where(tf.reduce_any(legal, -1), inputs["event_logits"], -1e9)
    )
    if "fixed_event_probability" in inputs:
        event = inputs["fixed_event_probability"]
    return event, deposit, legal


def dealer_repeat_probability(inputs, legal):
    """Nagashi repeat law from legal exhaustive readiness and deposits."""
    draw_legal = tf.gather(legal, DRAW_EVENTS, axis=1)
    readiness = tf.nn.softmax(
        tf.where(
            draw_legal,
            tf.gather(inputs["event_logits"], DRAW_EVENTS, axis=1)[..., None],
            -1e9,
        ),
        axis=1,
    ) * tf.cast(draw_legal, tf.float32)
    dealer_ready = tf.gather(
        tf.constant(DEPOSITS), tf.cast(inputs["dealer"], tf.int32), axis=1
    )
    return tf.reduce_sum(
        readiness * tf.transpose(dealer_ready)[:, :, None], axis=1
    )


def probabilities(inputs):
    """Exact categorical law, without ranks or payment marginals."""
    indices = dealer_indices(inputs["dealer"])
    support = tf.gather(tf.constant(SUPPORT, tf.int64), indices)
    selectors = tf.gather(tf.constant(SELECTORS, tf.int32), indices)
    amount = tf.gather(
        tf.reshape(
            claim_probabilities(inputs), (tf.shape(inputs["dealer"])[0], -1)
        ),
        tf.maximum(selectors[..., 0], 0) * len(CLAIM_VALUES)
        + selectors[..., 1],
        axis=1,
        batch_dims=1,
    )
    amount = tf.reduce_prod(tf.where(selectors[..., 0] >= 0, amount, 1.0), -1)
    event, deposit, legal = event_probabilities(inputs)
    probability = (
        tf.gather(event, support[:, :, 5], axis=1, batch_dims=1) * amount
    )[..., None] * tf.gather(deposit, support[:, :, 5], axis=1, batch_dims=1)
    repeat = dealer_repeat_probability(inputs, legal)
    probability *= tf.where(
        support[:, :, 1, None] == 4,
        tf.where(
            support[:, :, 3, None] == 1, repeat[:, None], 1.0 - repeat[:, None]
        ),
        1.0,
    )
    legal = tf.gather(legal, support[:, :, 5], axis=1, batch_dims=1)
    return probability, legal


def decode(inputs):
    """Rule-derived transfers, ranks and diagnostics for serving."""
    probability, _ = probabilities(inputs)
    return {
        "joint_probability": probability,
        **settlement_states(inputs),
    }


def observed_support(labels, inputs):
    """Label-compatible score atoms and public event/deposit support."""
    legal = event_legal(inputs)
    amounts = tf.gather(
        tf.constant(outcomes.PAYMENT_VALUES, tf.int32),
        tf.maximum(labels["payment"][:, :24], 0),
    )
    targets = tf.gather(amounts, CLAIM_CELLS, axis=1)
    unknown = tf.gather(labels["payment"][:, :24] < 0, CLAIM_CELLS, axis=1)
    claim_transfers = numpy.take_along_axis(
        CLAIM_TRANSFERS, CLAIM_CELLS[None, :, None], axis=-1
    )
    transfers = tf.gather(
        tf.constant(claim_transfers), tf.cast(inputs["dealer"], tf.int32)
    )
    score_match = tf.reduce_all(
        tf.where(
            unknown[:, :, None],
            transfers != 0,
            transfers == targets[:, :, None],
        ),
        -1,
    )
    selected = EVENT_CLAIMS
    active = numpy.array(
        [
            [
                kind == cell[0] and bool(winners & (1 << cell[2]))
                for cell in scoring.CELLS[:24]
            ]
            for kind, _, winners, _ in EVENTS
        ]
    )
    compatible = tf.reduce_all(
        (labels["payment"][:, None, :24] == 1) | tf.constant(active)[None], -1
    )
    compatible &= tf.reduce_all(
        labels["payment"][:, None, 24:36]
        == tf.gather(
            tf.constant(CLASSES[:, 24:36], tf.int32),
            tf.cast(inputs["dealer"], tf.int32)[:, None] * (len(SUPPORT) // 4)
            + tf.constant(EVENT_ROWS, tf.int32)[None],
        ),
        -1,
    )
    compatible &= tf.reduce_all(
        ~tf.constant(selected)[None] | tf.reduce_any(score_match, -1)[:, None],
        -1,
    )
    kinds = tf.constant([event[0] for event in EVENTS], tf.int32)
    compatible &= (
        kinds[None] == tf.cast(labels["round_end_kind"], tf.int32)[:, None]
    )
    compatible &= (kinds != 0)[None] | (
        tf.constant([event[1] for event in EVENTS], tf.int32)[None]
        == tf.cast(labels["round_end_source"], tf.int32)[:, None]
    )
    readiness = tf.reduce_sum(
        tf.cast(labels["round_end_tenpai"], tf.int32)
        * tf.constant([1, 2, 4, 8]),
        -1,
    )
    compatible &= (kinds != 2)[None] | (
        tf.constant([event[3] for event in EVENTS])[None] == readiness[:, None]
    )
    bank = bank_transfers(
        tf.constant(SUPPORT[EVENT_ROWS, 2])[None], inputs["pot"]
    )
    actual_bank = tf.gather(
        payment_values(labels), labels["payment"][:, 36:], axis=1, batch_dims=1
    )
    bank_match = tf.reduce_all(bank == actual_bank[:, None, None], -1)
    return {
        "score_match": score_match,
        "selected": tf.constant(selected),
        "compatible": compatible,
        "matches": compatible[..., None]
        & bank_match
        & legal
        & (
            (kinds != 4)[None, :, None]
            | tf.gather(
                tf.gather(legal, DRAW_EVENTS, axis=1),
                readiness,
                axis=1,
                batch_dims=1,
            )[:, None]
        ),
        "legal": legal,
    }


def observed_terms(labels, inputs, mean=losses.mean_valid, support=None):
    """Observed categorical likelihood without a score Cartesian product.

    Recorded ending kind and readiness distinguish zero-payment draws and
    aborts. Responsibility and joint nagashi use the same law as action Q.
    """
    if support is None:
        support = observed_support(labels, inputs)
    event, deposit, _ = event_probabilities(inputs)
    score = tf.reduce_sum(
        claim_probabilities(inputs)
        * tf.cast(support["score_match"], tf.float32),
        -1,
    )
    event_score_likelihood = tf.reduce_prod(
        tf.where(support["selected"][None], score[:, None], 1.0), -1
    )
    probability = (event * event_score_likelihood)[..., None] * deposit
    repeat = dealer_repeat_probability(inputs, support["legal"])
    probability *= tf.where(
        tf.constant([row[0] == 4 for row in EVENTS])[None, :, None],
        tf.where(
            tf.gather(
                tf.cast(labels["round_end_tenpai"], tf.bool),
                tf.cast(inputs["dealer"], tf.int32),
                axis=1,
                batch_dims=1,
            )[:, None],
            repeat,
            1.0 - repeat,
        )[:, None],
        1.0,
    )
    supported = tf.reduce_any(support["matches"], axis=(1, 2))
    likelihood = tf.reduce_sum(
        tf.where(support["matches"], probability, 0.0), (1, 2)
    )
    nll = -tf.math.log(tf.maximum(likelihood, 1e-30))
    if "event_adjustment" in labels:
        # Correct the surviving event factor, preserving observed amounts,
        # deposits and the immediate boundary likelihood.
        correction = tf.reduce_sum(
            labels["event_adjustment"] * tf.math.log(tf.maximum(event, 1e-6)),
            -1,
        )
        nll -= tf.where(labels["boundary_event"] == 0, correction, 0.0)
    return {"payment_nll": mean(nll, supported)}


def observed_payoff(labels, inputs, support=None):
    """Project recorded payments over event/honba ambiguity only."""
    observed = observed_support(labels, inputs) if support is None else support
    indices = (
        tf.cast(inputs["dealer"], tf.int32)[:, None]
        * (len(OBSERVED_STATES) // 4)
        + tf.range(len(OBSERVED_STATES) // 4)[None]
    )
    states = tf.gather(tf.constant(OBSERVED_STATES, tf.int64), indices)
    heads = tf.gather(tf.constant(OBSERVED_HEADS), indices)
    matched_scores = tf.gather(
        observed["score_match"], tf.maximum(heads, 0), axis=1, batch_dims=1
    )
    matches = tf.reduce_all(
        (heads < 0)
        | tf.reduce_any(
            matched_scores & tf.gather(tf.constant(OBSERVED_ATOMS), indices),
            axis=-1,
        ),
        axis=-1,
    ) & tf.gather(
        tf.reduce_any(observed["matches"], -1),
        states[:, :, 5],
        axis=1,
        batch_dims=1,
    )
    matches &= (states[:, :, 1] != 4) | (
        states[:, :, 3]
        == tf.gather(
            tf.cast(labels["round_end_tenpai"], tf.int64),
            tf.cast(inputs["dealer"], tf.int32),
            axis=1,
            batch_dims=1,
        )[:, None]
    )
    payment = tf.gather(
        payment_values(labels),
        tf.maximum(labels["payment"], 0),
        axis=1,
        batch_dims=1,
    )
    # These transfers are physical points, including the observed bank move.
    # Reduce directly rather than using reduced-precision matrix products.
    scores = (
        inputs["scores"][:, None]
        + tf.reduce_sum(
            payment[:, :36, None] * tf.constant(COEFFICIENTS)[None], axis=1
        )[:, None]
        + inputs["honba"][:, None, None]
        * tf.gather(tf.constant(OBSERVED_HONBA, tf.float32), indices)
        + payment[:, None, 36:]
    )[:, :, None]
    st3, probability = continuation_forecast(
        scores=scores,
        ranks=settlement_ranks(scores, inputs["first_dealer"]),
        support=states,
        dealer=inputs["dealer"],
        hand_number=inputs["hand_number"],
        pot=inputs["pot"],
        deposit_count=-tf.reduce_sum(payment[:, 36:], -1)[:, None, None] / 1000,
    )
    payoff = policy_objective(st3, probability)[:, :, 0]
    minimum = tf.reduce_min(tf.where(matches, payoff, float("inf")), 1)
    maximum = tf.reduce_max(tf.where(matches, payoff, -float("inf")), 1)
    identifiable = (
        tf.reduce_all(labels["payment"] >= 0, -1)
        & tf.reduce_any(matches, 1)
        & (maximum - minimum <= 1e-6)
    )
    return tf.stop_gradient(tf.where(identifiable, minimum, 0.0)), identifiable


def expectation(probability, values):
    """Sum deposits before scored events to avoid long FP32 channel sums."""
    if values.shape.rank == 4:
        probability = probability[..., None]
    return tf.reduce_sum(tf.reduce_sum(probability * values, axis=2), axis=1)


@tf.function(jit_compile=True)
def prepare_supervision(inputs, labels):
    """Prepare fixed support and compact observed targets in one batch."""
    if "boundary_event" in labels:
        inputs = branch_inputs(inputs, labels["boundary_event"] > 0)
    support = observed_support(labels, inputs)
    target, identified = observed_payoff(labels, inputs, support=support)
    return {
        **labels,
        "q_target": target,
        "q_identified": identified,
        **{
            "support_" + name: value
            for name, value in support.items()
            if name != "selected"
        },
    }


@tf.function(jit_compile=True)
def continuation_forecast(
    scores, ranks, support, dealer, hand_number, pot, deposit_count
):
    """Public-state payoff of each settlement, shared by every action."""
    dealer = tf.cast(dealer, tf.int64)
    tenpai = tf.gather(
        tf.constant(DEPOSITS, tf.bool), tf.minimum(support[:, :, 3], 15)
    )
    repeat = (
        (
            tf.bitwise.bitwise_and(
                support[:, :, 4],
                tf.bitwise.left_shift(tf.ones_like(dealer), dealer)[:, None],
            )
            > 0
        )
        & (support[:, :, 1] < 2)
        | (support[:, :, 1] == 3)
        | ((support[:, :, 1] == 4) & (support[:, :, 3] == 1))
        | (
            (support[:, :, 1] == 2)
            & tf.gather(tenpai, dealer, axis=2, batch_dims=1)
        )
    )
    dealer_rank = tf.gather(ranks, dealer, axis=3, batch_dims=1)
    terminal = (
        tf.reduce_any(scores < 0, -1)
        | (
            (hand_number[:, None, None] >= 7)
            & (support[:, :, 1, None] != 3)
            & (tf.reduce_max(scores, -1) >= 30000)
            & (~repeat[:, :, None] | (dealer_rank == 0))
        )
        | ((hand_number[:, None, None] >= 11) & ~repeat[:, :, None])
    )
    phase = hand_number[:, None] + tf.cast(~repeat, tf.int32)
    next_dealer = (dealer[:, None] + tf.cast(~repeat, tf.int64)) % 4
    terminal_bank = tf.where(
        support[:, :, 1, None] < 2,
        0.0,
        pot[:, None, None] + 1000 * deposit_count,
    )
    return post_hand_forecast(
        scores=scores,
        ranks=ranks,
        next_dealer=next_dealer[:, :, None],
        next_hand=phase[:, :, None],
        terminal=terminal,
        pot=terminal_bank,
    )


def policy_objective(st3, probability):
    """Utility J: normalized expected ST3 plus first-versus-fourth placement."""
    return st3 / outcomes.OBJECTIVE_ST3_SCALE + 0.5 * (
        probability[..., 0] - probability[..., 3]
    )


def post_hand_forecast(scores, ranks, next_dealer, next_hand, terminal, pot):
    """Forecast match outcomes from a post-hand state."""
    rounds = tf.cast(tf.maximum(8 - next_hand, 0), tf.float32)
    future = tf.range(8, dtype=tf.int64)
    dealerships = tf.reduce_sum(
        tf.cast(
            (tf.cast(future, tf.float32) < rounds[..., None])[..., None]
            & (
                ((next_dealer[..., None] + future) % 4)[..., None]
                == tf.range(4, dtype=tf.int64)
            ),
            tf.float32,
        ),
        axis=-2,
    )
    smooth, probability = continuation_values(scores, rounds, dealerships)
    offsets = tf.constant(outcomes.SAINT3_JADE_SOUTH_OFFSETS, tf.float32)
    terminal_points = scores[..., 0] + tf.where(ranks[..., 0] == 0, pot, 0.0)
    exact = tf.math.ceil(
        (terminal_points - 25000) / 1000 + tf.gather(offsets, ranks[..., 0])
    )
    return tf.where(terminal, exact, smooth), tf.where(
        terminal[..., None], tf.one_hot(ranks[..., 0], 4), probability
    )


def continuation_values(scores, rounds, dealerships):
    """Fixed Gumbel continuation with time-dependent score variance.

    Scores use 10,000-point units. Positive dealership drift and a positive
    quadratic variance in remaining hands preserve directional consistency.
    The calibrated coefficients are fixed during policy and critic training.
    """
    coefficient = tf.nn.softplus(
        tf.constant(
            [-2.9851044578, -2.9903753151, -2.0806273807, -4.2473072284],
            tf.float32,
        )
    )
    location = scores / 10000 + coefficient[0] * (
        dealerships - tf.reduce_mean(dealerships, -1, keepdims=True)
    )
    noise = tf.sqrt(
        coefficient[1]
        + coefficient[2] * rounds
        + coefficient[3] * tf.square(rounds)
    )
    probability = placement_prior(location, noise[..., None])
    return (
        location[..., 0] * 10
        - 25
        + 0.5
        + tf.reduce_sum(
            probability
            * tf.constant(outcomes.SAINT3_JADE_SOUTH_OFFSETS, tf.float32),
            -1,
        )
    ), probability


def marginals(outputs):
    """Class marginals; four state-dependent atoms encode the bank exactly."""
    probability = outputs["joint_probability"]
    batch = tf.shape(probability)[0]
    count = len(outcomes.PAYMENT_VALUES) + 4
    base = tf.reduce_sum(probability, -1)
    transfers = tf.reshape(
        tf.math.unsorted_segment_sum(
            tf.reshape(
                tf.broadcast_to(
                    base[..., None], tf.shape(outputs["joint_classes"])
                ),
                [-1],
            ),
            tf.reshape(
                tf.cast(
                    tf.range(batch)[:, None, None] * 36
                    + tf.range(36)[None, None],
                    tf.int64,
                )
                * count
                + outputs["joint_classes"],
                [-1],
            ),
            batch * 36 * count,
        ),
        (batch, 36, count),
    )
    # Sum by pot collector first, avoiding a long scatter-add for every
    # score combination that has the same bank movement.
    # Tree reductions avoid the long float32 dot-product accumulation that
    # can move bank probability mass outside the export tolerance on GPU.
    bank_probability = tf.stack(
        [
            tf.reduce_sum(
                tf.where(
                    outputs["joint_support"][:, :, 2, None] == seat,
                    probability,
                    0.0,
                ),
                axis=1,
            )
            for seat in range(-1, 4)
        ],
        axis=1,
    )
    winner = tf.one_hot(tf.range(5) - 1, 4, dtype=tf.int32)
    deposits = tf.constant(DEPOSITS, tf.int32)
    bank_classes = tf.where(
        winner[:, None] > 0,
        len(outcomes.PAYMENT_VALUES)
        + tf.reduce_sum(deposits, -1)[None, :, None]
        - deposits[None],
        1 - deposits[None],
    )
    bank = tf.reduce_sum(
        tf.where(
            bank_classes[..., None] == tf.range(count),
            bank_probability[..., None, None],
            0.0,
        ),
        axis=(1, 2),
    )
    # Almost every transfer is zero. Recover its complement instead of
    # accumulating thousands of tiny zero-class masses in arbitrary order.
    nonzero = transfers * (1 - tf.one_hot(1, count))
    transfers = nonzero + tf.maximum(
        0.0, 1 - tf.reduce_sum(nonzero, -1, keepdims=True)
    ) * tf.one_hot(1, count)
    return tf.concat([transfers, bank], axis=1)


def payment_values(inputs):
    return tf.concat(
        [
            tf.broadcast_to(
                tf.constant(outcomes.PAYMENT_VALUES, tf.float32),
                [tf.shape(inputs["pot"])[0], len(outcomes.PAYMENT_VALUES)],
            ),
            inputs["pot"][:, None] + 1000 * tf.range(4, dtype=tf.float32)[None],
        ],
        -1,
    )


def payment_labels(
    points,
    public,
    *,
    ending_kind,
    ending_tenpai,
    ending_source,
    boundary_event=None,
):
    """Map transfers; -1 denotes a known win with unknown payment amount."""
    matches = (
        tf.cast(points[..., None], tf.float32)
        == payment_values(public)[:, None]
    )
    tf.debugging.Assert(
        tf.reduce_all(tf.reduce_any(matches, -1) | (points == -1)),
        [
            "Unsupported payment targets (row, cell), points, public pots:",
            tf.where(~tf.reduce_any(matches, -1)),
            tf.boolean_mask(points, ~tf.reduce_any(matches, -1)),
            tf.boolean_mask(
                public["pot"], ~tf.reduce_all(tf.reduce_any(matches, -1), -1)
            ),
        ],
    )
    # Exact 0/1 floats keep ArgMax on the GPU instead of copying matches.
    return {
        "payment": tf.where(
            points == -1,
            -1,
            tf.argmax(tf.cast(matches, tf.float32), -1, output_type=tf.int32),
        ),
        "pot": public["pot"],
        **(
            {"boundary_event": tf.cast(boundary_event, tf.int32)}
            if boundary_event is not None
            else {}
        ),
        "round_end_kind": tf.cast(ending_kind, tf.int32),
        "round_end_source": tf.cast(ending_source, tf.int32),
        "round_end_tenpai": tf.cast(ending_tenpai, tf.int32),
    }


def settlement_moments(outputs):
    """Exact honba-free player/bank moments, retaining transfer covariance."""
    net = (
        tf.linalg.matmul(
            tf.gather(
                tf.constant(outcomes.PAYMENT_VALUES, tf.float32),
                outputs["joint_classes"],
            ),
            tf.constant(COEFFICIENTS),
        )[:, :, None]
        + outputs["joint_bank"]
    )
    net = tf.concat([net, -tf.reduce_sum(net, -1, keepdims=True)], -1)
    mean = expectation(outputs["joint_probability"], net)
    second = expectation(outputs["joint_probability"], net**2)
    return mean, second


def placement_prior(scores, scale):
    """Coherent actor rank probabilities from a Gumbel future-score prior.

    Scores and scale must share units; leading batch dimensions broadcast.
    Enumerate only opponent orders, avoiding the 24-permutation score tensor.
    """
    scores = tf.cast(scores, tf.float32)
    location = (scores - scores[..., :1]) / scale
    total = tf.reduce_logsumexp(location, axis=-1)
    first = tf.exp(-total)
    second = tf.zeros_like(first)
    fourth = tf.zeros_like(first)
    for seat in (1, 2, 3):
        after_first = tf.reduce_logsumexp(
            tf.gather(location, [i for i in range(4) if i != seat], axis=-1),
            axis=-1,
        )
        second += tf.exp(location[..., seat] - total - after_first)
        for other in (i for i in (1, 2, 3) if i != seat):
            last = 6 - seat - other
            fourth += tf.exp(
                tf.reduce_sum(location[..., 1:], axis=-1)
                - total
                - after_first
                - tf.nn.softplus(location[..., last])
            )
    probability = tf.stack(
        [first, second, tf.maximum(1 - first - second - fourth, 0), fourth],
        axis=-1,
    )
    return probability / tf.reduce_sum(probability, axis=-1, keepdims=True)
