"""Complete physical-hand settlements supervise one shared rank/payoff law."""

import numpy
import tensorflow as tf

from log_dataset import scoring
from model import joint_settlement, payment_scoring
from tests import settlement_reference


def test_signed_round_progress_preserves_initial_dealer_and_tie_priority():
    features = {
        "scores": tf.constant([[25000] * 4] * 4, tf.int32),
        "seat_wind": tf.constant(
            [[2, 3, 0, 1], [3, 0, 1, 2], [2, 3, 0, 1], [1, 2, 3, 0]],
            tf.int8,
        ),
        "honba": tf.zeros(4, tf.int16),
        "riichi_sticks": tf.zeros(4, tf.int8),
        # East1, South4, West1 and West2; initial dealer is always seat2.
        "hands_remaining": tf.constant([7, 0, -1, -2], tf.int8),
        "dealer_relative_seat": tf.constant([2, 1, 2, 3], tf.int8),
    }
    public = joint_settlement.public_inputs(features)
    numpy.testing.assert_array_equal(public["hand_number"], [0, 7, 8, 9])
    numpy.testing.assert_array_equal(public["first_dealer"], [2] * 4)
    # Wire scores stay East/South/West/North; settlement uses actor seats.
    features["scores"] = tf.constant(
        [[500, 125000, -50000, 24500]] * 4, tf.int32
    )
    numpy.testing.assert_array_equal(
        joint_settlement.public_inputs(features)["scores"],
        [
            [-50000, 24500, 500, 125000],
            [24500, 500, 125000, -50000],
            [-50000, 24500, 500, 125000],
            [125000, -50000, 24500, 500],
        ],
    )


def test_joint_law_conserves_points_and_reconstructs_tsumo_bank_and_tie_order():
    public = settlement_reference.inputs()
    result = joint_settlement.decode(public)
    # GPU execution must retain exact integer transfers, including 8,700.
    compiled = tf.function(joint_settlement.settlement_states, jit_compile=True)
    indices = joint_settlement.dealer_indices(public["dealer"]).numpy()
    integer_delta = (
        joint_settlement.TRANSFERS[indices].astype(numpy.int64)
        + public["honba"].numpy().astype(numpy.int64)[:, None, None]
        * joint_settlement.HONBA[indices].astype(numpy.int64)
    ) @ joint_settlement.COEFFICIENTS.astype(numpy.int64)
    numpy.testing.assert_array_equal(
        compiled(public)["joint_scores"],
        public["scores"].numpy()[:, None, None]
        + integer_delta[:, :, None]
        + result["joint_bank"].numpy(),
    )
    probability = result["joint_probability"].numpy()[0]
    numpy.testing.assert_allclose(probability.sum(), 1, atol=1e-6)
    assert not probability[:, joint_settlement.DEPOSITS[:, 2] == 1].any()
    support = result["joint_support"].numpy()[0]
    # One winner receives a shared nondealer mangan: 4000/2000/2000.
    payment = numpy.zeros((4, 4, 4), numpy.int32)
    payment[1, [0, 2, 3], 1] = [4000, 2000, 2000]
    classes = payment_scoring.payment_classes(payment)[
        payment_scoring.PAYMENT_CELLS
    ][:36]
    row = numpy.flatnonzero(
        numpy.all(result["joint_classes"][0] == classes, -1)
    )[0]
    # New riichi by winner and seat 3; existing deposits aren't paid twice.
    numpy.testing.assert_array_equal(
        result["joint_bank"][0, row, 10], [0, 15000, 0, -1000]
    )
    numpy.testing.assert_array_equal(
        result["joint_scores"][0, row, 10], [19800, 47600, 16800, 15800]
    )
    outstanding = numpy.where(
        support[:, 1, None] < 2,
        0,
        14000 + 1000 * joint_settlement.DEPOSITS.sum(-1)[None],
    )
    numpy.testing.assert_allclose(
        result["joint_scores"][0].numpy().sum(-1) + outstanding, 100000
    )
    zero = numpy.flatnonzero((support[:, 1] == 2) & (support[:, 3] == 0))[0]
    numpy.testing.assert_array_equal(
        result["joint_ranks"][0, zero, 0], [0, 1, 2, 3]
    )
    tied = joint_settlement.decode(
        {**public, "scores": tf.constant([[25000.0] * 4])},
    )
    numpy.testing.assert_array_equal(
        tied["joint_ranks"][0, zero, 0], [2, 3, 0, 1]
    )
    marginal = joint_settlement.marginals(result)
    numpy.testing.assert_allclose(tf.reduce_sum(marginal, -1), 1, atol=3e-5)
    cells = numpy.array(scoring.CELLS)
    coefficient = numpy.array(
        [
            (cells[:, 2] == seat).astype(float)
            - (cells[:, 1] == seat)
            + ((cells[:, 0] == 3) & (cells[:, 1] == seat))
            for seat in range(4)
        ]
    ).T
    expected = (
        tf.reduce_sum(
            marginal * joint_settlement.payment_values(public)[:, None], -1
        ).numpy()
        @ coefficient
    )
    numpy.testing.assert_allclose(
        expected,
        joint_settlement.expectation(
            result["joint_probability"],
            result["joint_scores"] - public["scores"][:, None, None],
        ),
        atol=0.3,
    )

    # Concentrated legal score distributions must not create negative
    # zero-payment probability through float32 complement roundoff.
    concentrated = {
        name: tf.repeat(value, 10, 0) for name, value in public.items()
    }
    concentrated["event_logits"] = tf.one_hot(
        [0] * 10, len(joint_settlement.EVENTS), 0.0, -1e9
    )
    concentrated["score_probability"] = tf.nn.softmax(
        tf.random.stateless_normal(
            (10, 24, len(payment_scoring.SCORES)), [4, 6]
        )
        * 3
    )
    marginal = joint_settlement.marginals(joint_settlement.decode(concentrated))
    assert tf.reduce_min(marginal) >= 0
    numpy.testing.assert_allclose(tf.reduce_sum(marginal, -1), 1, atol=3e-5)


def test_payment_likelihood_and_utility_differentiate_ron_settlements():
    public = {
        **settlement_reference.inputs(),
        "pot": tf.zeros(1),
        "honba": tf.zeros(1),
    }
    factors = tf.Variable(tf.zeros((1, len(joint_settlement.EVENTS))))
    deposits = tf.Variable(public["deposit_logits"])
    payment = numpy.zeros((4, 4, 4), numpy.int32)
    payment[0, 1, 0] = 12000
    labels = {
        "payment": tf.constant(
            payment_scoring.payment_classes(payment)[
                payment_scoring.PAYMENT_CELLS
            ][None],
            tf.int32,
        ),
        "pot": public["pot"],
        "round_end_kind": tf.zeros(1, tf.int8),
        "round_end_source": tf.ones(1, tf.int8),
        "round_end_tenpai": tf.zeros((1, 4), tf.int8),
    }
    with tf.GradientTape(persistent=True) as tape:
        result = joint_settlement.decode(
            {**public, "event_logits": factors, "deposit_logits": deposits}
        )
        terms = settlement_reference.expanded_terms(labels, result)
        utility = settlement_reference.projected_st3(result, public)
    for loss in (terms["payment_nll"], utility):
        for gradient in tape.gradient(loss, [factors, deposits]):
            assert gradient is not None
            assert numpy.isfinite(gradient).all()
            assert numpy.any(gradient.numpy() != 0)
    payment[0, 1, 2] = 8000
    masked = settlement_reference.expanded_terms(
        {
            **labels,
            "payment": tf.constant(
                payment_scoring.payment_classes(payment)[
                    payment_scoring.PAYMENT_CELLS
                ][None],
                tf.int32,
            ),
        },
        result,
    )
    assert masked["payment_nll"] > 0


def test_pao_and_single_nagashi_train_the_same_law_as_ordinary_ron():
    # Ordinary ron is supported. Recorded pao fixtures charge one tsumo
    # payer, and nagashi charges mangan through draw cells. All four
    # outcomes must train their event law, and pao also trains allocation.
    public = {
        name: tf.repeat(value, 4, axis=0)
        for name, value in settlement_reference.inputs().items()
    }
    public.update(pot=tf.zeros(4), honba=tf.zeros(4))
    points = numpy.zeros((4, 4, 4, 4), numpy.int32)
    points[0, 0, 1, 0] = 12000
    points[1, 1, 0, 1] = 32000
    points[2, 1, 1, 0] = 48000
    points[3, 2, :, 2] = [4000, 2000, 0, 2000]
    labels = joint_settlement.payment_labels(
        points=points[:, payment_scoring.PAYMENT_CELLS],
        public=public,
        ending_kind=tf.constant([0, 1, 1, 4], tf.int8),
        ending_source=tf.constant([1, -1, -1, -1], tf.int8),
        ending_tenpai=tf.zeros((4, 4), tf.int8),
    )
    factors = tf.Variable(public["event_logits"])
    pao = tf.Variable(public["pao_logits"])
    with tf.GradientTape(persistent=True) as tape:
        terms = joint_settlement.observed_terms(
            labels, {**public, "event_logits": factors, "pao_logits": pao}
        )
    assert terms["payment_nll"] > 0
    gradient = tape.gradient(terms["payment_nll"], factors).numpy()
    assert numpy.all(numpy.any(gradient != 0, axis=1))
    allocation_gradient = tape.gradient(terms["payment_nll"], pao).numpy()
    assert numpy.all(numpy.any(allocation_gradient[1:3] != 0, axis=(1, 2)))
    numpy.testing.assert_array_equal(allocation_gradient[3], 0)
    expanded = settlement_reference.expanded_terms(
        labels, joint_settlement.decode(public)
    )
    numpy.testing.assert_allclose(
        terms["payment_nll"], expanded["payment_nll"], atol=1e-6
    )
    numpy.testing.assert_allclose(
        terms["nagashi_loss"], expanded["nagashi_loss"], atol=1e-6
    )
    assert numpy.all(
        numpy.any(
            tape.gradient(terms["nagashi_loss"], factors).numpy() != 0, axis=1
        )
    )
    assert tape.gradient(terms["nagashi_loss"], pao) is None


def test_policy_objective_adds_rank_bonuses_and_preserves_raw_st3():
    scores = numpy.array(
        [numpy.roll([40000.0, 30000, 20000, 10000], -seat) for seat in range(4)]
    )
    ranks = numpy.argsort(numpy.argsort(-scores, axis=1), axis=1)
    st3, probability = joint_settlement.post_hand_forecast(
        scores=tf.constant(scores, tf.float32),
        ranks=tf.constant(ranks, tf.int64),
        next_dealer=tf.zeros(4, tf.int64),
        next_hand=tf.fill([4], 8),
        terminal=tf.ones(4, tf.bool),
        pot=tf.zeros(4),
    )
    numpy.testing.assert_array_equal(st3, [140, 65, -10, -270])
    objective = joint_settlement.policy_objective(st3, probability)
    numpy.testing.assert_allclose(objective, [2.4, 0.65, -0.1, -3.7], atol=1e-6)
    # A forecast mixes terminal utilities; neither normalization nor bonuses
    # may be applied to a hard predicted rank instead of the rank distribution.
    weight = tf.constant([0.1, 0.2, 0.3, 0.4])
    numpy.testing.assert_allclose(
        joint_settlement.policy_objective(tf.reduce_sum(weight * st3), weight),
        -1.14,
        atol=1e-6,
    )
    numpy.testing.assert_allclose(
        tf.reduce_sum(weight * objective), -1.14, atol=1e-6
    )


def test_terminal_ron_draw_and_abort_obey_deposit_and_readiness_rules():
    public = {
        **settlement_reference.inputs(),
        "deposit_required": tf.constant([[True, False, False, False]]),
    }
    # Before the final boundary, an actor-payer ron can occur before or after
    # declaration acceptance. Tsumo requires its deposit.
    ordinary, _, legal = joint_settlement.event_probabilities(public)
    assert legal[0, 0, 0] and legal[0, 0, 1]
    assert not legal[0, 24, 0] and legal[0, 24, 1]
    numpy.testing.assert_allclose(tf.reduce_sum(ordinary), 1, atol=1e-6)
    for event, boundary, deposit, kind, mask in (
        (0, 1, 0, 0, 0),  # Last declaration discard is ronned.
        (43, 1, 1, 2, 15),  # All tenpai: no noten transfer.
        (44, 2, 1, 3, 16),  # Four-riichi abort accepts the fourth stick.
        (44, 2, 0, 3, 16),  # Triple ron abort precedes acceptance.
    ):
        ended = joint_settlement.decode(
            {
                **public,
                "ending_draw_kind": tf.constant([boundary]),
                "deposit_logits": tf.broadcast_to(
                    tf.one_hot([deposit], 16, 0.0, -1e9)[:, None],
                    (1, len(joint_settlement.EVENTS), 16),
                ),
                "event_logits": tf.one_hot(
                    [event], len(joint_settlement.EVENTS), 0.0, -1e9
                ),
            }
        )
        probability = ended["joint_probability"].numpy()[0]
        support = ended["joint_support"].numpy()[0]
        numpy.testing.assert_allclose(probability.sum(), 1, atol=1e-6)
        assert not probability[:, numpy.arange(16) != deposit].any()
        assert not probability[support[:, 1] != kind].any()
        if kind >= 2:
            assert not probability[support[:, 3] != mask].any()
    assert len(joint_settlement.EVENTS) == 60
    assert len(joint_settlement.READOUT_EVENTS) == 49
    # A safe opponent rules out triple ron on this final discard, leaving
    # only the ordinary abort's accepted declaration at the same event slot.
    _, _, legal = joint_settlement.event_probabilities(
        {
            **public,
            "ending_draw_kind": tf.constant([2]),
            "ending_safe": tf.constant([[True, False, False]]),
        }
    )
    numpy.testing.assert_array_equal(legal[0, 44], numpy.arange(16) == 1)
    boundary = {
        **public,
        "ending_draw_kind": tf.constant([1]),
        "ending_tenpai": tf.constant([[1, 1, -1, -1]]),
        "ending_safe": tf.ones((1, 3), tf.bool),
    }
    event, _, legal = joint_settlement.event_probabilities(boundary)
    kinds = numpy.array([row[0] for row in joint_settlement.EVENTS])
    masks = numpy.array([row[3] for row in joint_settlement.EVENTS])
    assert not event.numpy()[0, (kinds != 2) & (kinds != 4)].any()
    assert not event.numpy()[0, (kinds == 2) & ((masks & 3) != 3)].any()
    assert not legal.numpy()[0, (kinds != 2) & (kinds != 4)].any()
    # Safety at this action must not prohibit a later deal-in.
    future, _, _ = joint_settlement.event_probabilities(
        {**boundary, "ending_draw_kind": tf.zeros(1, tf.int32)}
    )
    assert future.numpy()[0, 0] > 0


def test_double_ron_awards_honba_and_bank_once_and_keeps_dealer_repeat():
    public = {
        **settlement_reference.inputs(),
        "dealer": tf.constant([2]),
        "event_logits": tf.one_hot(
            [2], len(joint_settlement.EVENTS), 0.0, -1e9
        ),
        "score_probability": tf.broadcast_to(
            tf.one_hot(
                payment_scoring.SCORES.index((5, 0)),
                len(payment_scoring.SCORES),
            ),
            (1, 24, len(payment_scoring.SCORES)),
        ),
        "deposit_required": tf.constant([[False, False, False, True]]),
        "deposit_logits": tf.broadcast_to(
            tf.one_hot([8], 16, 0.0, -1e9)[:, None],
            (1, len(joint_settlement.EVENTS), 16),
        ),
    }
    result = joint_settlement.decode(public)
    probability = result["joint_probability"].numpy()[0]
    row, deposit = numpy.argwhere(probability > 0)[0]
    assert probability[row, deposit] == 1
    assert deposit == 8
    # Seat 1 takes the pot/honba, while seat 2's dealer win still repeats.
    numpy.testing.assert_array_equal(
        result["joint_bank"][0, row, deposit], [0, 15000, 0, -1000]
    )
    numpy.testing.assert_array_equal(
        result["joint_scores"][0, row, deposit], [3400, 47600, 31000, 18000]
    )
    assert result["joint_support"][0, row, 4] == 6
    triple = joint_settlement.decode(
        {
            **public,
            "event_logits": tf.one_hot(
                [44], len(joint_settlement.EVENTS), 0.0, -1e9
            ),
        }
    )
    numpy.testing.assert_allclose(
        tf.reduce_sum(
            triple["joint_probability"][..., None] * triple["joint_bank"],
            (1, 2),
        ),
        [[0, 0, 0, -1000]],
        atol=1e-5,
    )


def test_partial_ron_amount_marginalizes_scores_but_preserves_exact_event():
    public = {
        **settlement_reference.inputs(),
        "pao_logits": tf.one_hot(
            [[scoring.CELLS[head][2] for head in joint_settlement.SCORE_HEADS]],
            4,
            0.0,
            -1e9,
        ),
    }
    event_logits = tf.Variable(public["event_logits"])
    score_logits = tf.Variable(tf.math.log(public["score_probability"]))
    reference = joint_settlement.decode(public)
    # An unseen ura indicator hides a winning amount, while the event and
    # bank remain known. Score uncertainty must not erase the ron target.
    row = numpy.flatnonzero(reference["joint_support"].numpy()[0, :, 5] == 0)[0]
    bank = numpy.argmax(
        reference["joint_bank"][:, row, 0, :, None].numpy()
        == joint_settlement.payment_values(public)[:, None].numpy(),
        -1,
    )
    payment = tf.concat(
        [tf.cast(reference["joint_classes"][:, row], tf.int32), bank], -1
    )
    payment = tf.where((tf.range(40)[None] < 24) & (payment != 1), -1, payment)
    labels = {
        "payment": payment,
        "pot": public["pot"],
        "round_end_kind": tf.zeros(1, tf.int8),
        "round_end_source": tf.zeros(1, tf.int8),
        "round_end_tenpai": tf.zeros((1, 4), tf.int8),
    }
    with tf.GradientTape(persistent=True) as tape:
        values = {
            **public,
            "event_logits": event_logits,
            "score_probability": tf.nn.softmax(score_logits),
        }
        actual = joint_settlement.observed_terms(labels, values)
        expected = settlement_reference.expanded_terms(
            labels, joint_settlement.decode(values)
        )
    numpy.testing.assert_allclose(
        actual["payment_nll"], expected["payment_nll"], atol=1e-6
    )
    assert actual["payment_nll"] > 0
    for variable in (event_logits, score_logits):
        numpy.testing.assert_allclose(
            tape.gradient(actual["payment_nll"], variable),
            tape.gradient(expected["payment_nll"], variable),
            atol=1e-6,
        )
    numpy.testing.assert_allclose(
        tape.gradient(actual["payment_nll"], score_logits), 0, atol=1e-6
    )
    assert (
        float(
            tf.linalg.global_norm(
                [tape.gradient(actual["payment_nll"], event_logits)]
            )
        )
        > 0
    )
