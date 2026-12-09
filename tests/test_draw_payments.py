"""Native draw payments charge accepted riichi deposits exactly once."""

import json
import pathlib

import numpy
import pytest
import tensorflow as tf

from log_dataset import replay_outcomes
from model import joint_settlement, payment_scoring
from tests import settlement_reference


@pytest.mark.parametrize(
    "reason,dealer,accepted,deltas,corrected",
    [
        (
            "nagashimangan",
            1,
            [1],
            [-2000, -5000, 8000, -2000],
            [-2000, -4000, 8000, -2000],
        ),
        (
            "nagashimangan",
            2,
            [3, 2],
            [8000, -2000, -5000, -3000],
            [8000, -2000, -4000, -2000],
        ),
        ("exhaustive_draw", 0, [1], [0, -1000, 0, 0], [0, 0, 0, 0]),
    ],
)
def test_draws_charge_accepted_deposits_once(
    reason, dealer, accepted, deltas, corrected
):
    # Recorded draw-payment failures: final nagashi, two deposits, all-tenpai.
    events = [
        {
            "type": "start_kyoku",
            "scores": [25000] * 4,
            "honba": 0,
            "oya": dealer,
        },
        *[{"type": "reach_accepted", "actor": seat} for seat in accepted],
        {"type": "ryukyoku", "reason": reason, "deltas": deltas},
        {"type": "end_kyoku"},
        {"type": "end_game"},
    ]
    replay_outcomes.normalize_draw_payments(events)
    assert events[-3]["deltas"] == corrected
    payment = replay_outcomes.terminal_payments(events)
    payment_scoring.payment_classes(payment)
    expected = numpy.array(corrected) - 1000 * numpy.bincount(
        accepted, minlength=4
    )
    numpy.testing.assert_array_equal(
        replay_outcomes.net_payments(payment)[:4], expected
    )
    assert replay_outcomes.net_payments(payment)[4] == 1000 * len(accepted)
    replay_outcomes.normalize_draw_payments(events)
    assert events[-3]["deltas"] == corrected
    events[-3]["deltas"][0] -= 100
    with pytest.raises(ValueError, match="Invalid native draw payment"):
        replay_outcomes.normalize_draw_payments(events)


def test_recorded_single_nagashi_is_supported_and_retains_honba_and_deposits():
    events = json.loads(
        pathlib.Path(__file__)
        .parent.joinpath("fixtures/model/nagashi_deposit.json")
        .read_text()
    )["events"]
    starts = [row for row in events if row["type"] == "start_kyoku"]
    hand = events[: events.index(starts[1])]
    replay_outcomes.normalize_draw_payments(hand)
    payment = replay_outcomes.terminal_payments(hand)
    ending = replay_outcomes.terminal_ending(hand)
    public = {
        **settlement_reference.inputs(),
        "dealer": tf.constant([starts[0]["oya"]]),
        "pot": tf.constant([float(starts[0]["kyotaku"] * 1000)]),
        "honba": tf.constant([float(starts[0]["honba"])]),
    }
    # Every seat receives the same terminal target in relative coordinates.
    for actor in range(4):
        public["dealer"] = tf.constant([(starts[0]["oya"] - actor) % 4])
        public["deposit_allowed"] = tf.ones((1, 4), tf.bool)
        terms = joint_settlement.observed_terms(
            joint_settlement.payment_labels(
                points=numpy.roll(payment, -actor, axis=(1, 2))[
                    payment_scoring.PAYMENT_CELLS
                ][None],
                public=public,
                ending_kind=tf.constant([ending["round_end_kind"]]),
                ending_source=tf.constant([-1], tf.int8),
                ending_tenpai=tf.constant(
                    numpy.roll(ending["round_end_tenpai"], -actor)[None]
                ),
            ),
            public,
            mean=settlement_reference.complete_mean,
        )
        assert numpy.isfinite(terms["payment_nll"])
    matching = (joint_settlement.SUPPORT[:, 0] == starts[0]["oya"]) & (
        joint_settlement.TRANSFERS
        == payment[payment_scoring.PAYMENT_CELLS][:36]
    ).all(-1)
    assert matching.any()
    numpy.testing.assert_array_equal(joint_settlement.HONBA[matching], 0)
    # A riichi dealer repeats although another seat wins nagashi. The pot
    # carries and honba increments; neither is paid to the nagashi winner.
    assert starts[1]["oya"] == starts[0]["oya"] == 3
    assert starts[1]["honba"] == starts[0]["honba"] + 1
    assert starts[1]["kyotaku"] == starts[0]["kyotaku"] + 1
    numpy.testing.assert_array_equal(
        numpy.array(starts[1]["scores"]) - starts[0]["scores"],
        replay_outcomes.net_payments(payment)[:4],
    )


def test_every_nagashi_qualifier_set_preserves_native_net_payments():
    payments, dealers = [], []
    for dealer in range(4):
        for mask in range(1, 16):
            directed = numpy.zeros((4, 4), numpy.int32)
            delta = numpy.zeros(4, numpy.int32)
            for winner in range(4):
                if not mask & (1 << winner):
                    continue
                for payer in range(4):
                    if payer == winner:
                        continue
                    share = 4000 if dealer in (winner, payer) else 2000
                    directed[payer, winner] = share
                    delta[payer] -= share
                    delta[winner] += share
            accepted = (dealer + 1) % 4
            native_delta = delta.copy()
            native_delta[accepted] -= 1000
            events = [
                {"type": "start_kyoku", "oya": dealer, "honba": 3},
                {"type": "reach_accepted", "actor": accepted},
                {
                    "type": "ryukyoku",
                    "reason": "nagashimangan",
                    "deltas": native_delta.tolist(),
                },
            ]
            replay_outcomes.normalize_draw_payments(events)
            payment = replay_outcomes.terminal_payments(events)
            numpy.testing.assert_array_equal(payment[2], directed)
            numpy.testing.assert_array_equal(
                replay_outcomes.net_payments(payment)[:4], native_delta
            )
            assert replay_outcomes.net_payments(payment)[4] == 1000
            archive_events = [
                events[0],
                *[{"type": "tsumo"}] * 70,
                {"type": "ryukyoku", "deltas": delta.tolist()},
            ]
            numpy.testing.assert_array_equal(
                replay_outcomes.terminal_payments(archive_events)[2], directed
            )
            payment_scoring.payment_classes(payment)
            payments.append(payment[payment_scoring.PAYMENT_CELLS])
            dealers.append(dealer)
    public = {
        name: tf.repeat(value, len(payments), axis=0)
        for name, value in settlement_reference.inputs().items()
    }
    public.update(
        dealer=tf.constant(dealers),
        deposit_allowed=tf.ones((len(payments), 4), tf.bool),
    )
    terms = joint_settlement.observed_terms(
        joint_settlement.payment_labels(
            points=numpy.array(payments),
            public=public,
            ending_kind=tf.fill([len(payments)], numpy.int8(4)),
            ending_source=tf.fill([len(payments)], numpy.int8(-1)),
            ending_tenpai=tf.ones((len(payments), 4), tf.int8),
        ),
        public,
        mean=settlement_reference.complete_mean,
    )
    assert numpy.isfinite(terms["payment_nll"])
    assert numpy.isfinite(terms["nagashi_loss"])


def test_reasonless_zero_draw_does_not_turn_abort_into_nagashi():
    start = {"type": "start_kyoku", "oya": 0, "honba": 0}
    draw = {"type": "ryukyoku", "deltas": [0] * 4}
    for middle in (
        [],
        [{"type": "tsumo"}] * 70 + [{"type": "dahai", "actor": 0, "pai": "5m"}],
        [{"type": "tsumo"}] * 70 + [{"type": "pon", "target": 0}],
    ):
        numpy.testing.assert_array_equal(
            replay_outcomes.terminal_payments([start, *middle, draw]), 0
        )
    for reason in ({}, {"reason": "abortive_draw"}):
        with pytest.raises(ValueError, match="Invalid non-nagashi"):
            replay_outcomes.terminal_payments(
                [
                    start,
                    {**draw, **reason, "deltas": [12000, -4000, -4000, -4000]},
                ]
            )
