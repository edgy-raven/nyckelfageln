"""Bonus scoring and one payment distribution are the critic contract."""

import json
import pathlib
import types

import numpy
import pytest
import riichienv
import tensorflow as tf

from log_dataset import _native_collection, replay_outcomes, scoring
from model import joint_settlement, payment_scoring
from tests import settlement_reference


def test_score_states_are_canonical_and_respect_win_methods():
    expected = {
        1: tuple(range(30, 111, 10)),
        2: (20, 25, *range(30, 111, 10)),
        3: (20, 25, 30, 40, 50, 60),
        4: (20, 25, 30),
    }
    assert payment_scoring.SCORES == (
        tuple((han, fu) for han, values in expected.items() for fu in values)
        + ((5, 0), (6, 0), (8, 0), (11, 0), (13, 0))
        + ((0, 1), (0, 2), (0, 3), (0, 4))
    )
    for han, fu, target in (
        (3, 60, (3, 60)),
        (4, 30, (4, 30)),
        (3, 70, (5, 0)),
        (4, 40, (5, 0)),
        (5, 20, (5, 0)),
        (7, 30, (6, 0)),
        (10, 30, (8, 0)),
        (12, 30, (11, 0)),
        (26, 30, (13, 0)),
    ):
        assert (
            payment_scoring.SCORES[payment_scoring.score_class(han, fu, False)]
            == target
        )
    assert payment_scoring.SCORES[payment_scoring.score_class(26, 0, True)] == (
        0,
        2,
    )
    for han, fu in ((1, 20), (1, 25), (1, 120), (2, 120)):
        with pytest.raises(ValueError):
            payment_scoring.score_class(han, fu, False)
    legal = payment_scoring.LEGAL_SCORE_STATES.reshape(4, 129, 3, -1)
    for score, ron, tsumo in (
        ((2, 20), False, True),
        ((2, 25), True, False),
        ((3, 25), True, True),
        ((1, 110), True, False),
        ((2, 110), True, True),
    ):
        state = payment_scoring.SCORES.index(score)
        assert bool(legal[2, 0, 1, state]) == ron
        assert bool(legal[0, 0, 1, state]) == tsumo


def test_same_hand_scoring_separates_bonuses_and_respects_limits():
    ctx = types.SimpleNamespace(
        tiles=riichienv.parse_hand("234m234p234678s55z")[0],
        melds=[],
        agari_tile=100,
        dora_indicators=[],
        ura_indicators=[],
        conditions=riichienv.Conditions(
            riichi=True, player_wind=riichienv.Wind.South, round_wind=0
        ),
    )
    ctx.actual = _native_collection.score_hand(ctx, ctx.conditions, [])
    amounts, observed, details = scoring.bonus_han_scores(ctx)
    numpy.testing.assert_array_equal(
        details[observed], [ctx.actual.han, ctx.actual.fu, 0]
    )
    assert observed == 1
    assert amounts[1:6, 0].tolist() == [5200, 8000, 8000, 12000, 12000]
    assert amounts[13, 0] == 32000
    # Different bonus sources with equal han collapse to the same label.
    for conditions, ura in (
        (
            riichienv.Conditions(
                riichi=True, ippatsu=True, player_wind=riichienv.Wind.South
            ),
            [],
        ),
        (
            riichienv.Conditions(riichi=True, player_wind=riichienv.Wind.South),
            [0],
        ),
    ):
        ctx.conditions = conditions
        ctx.actual = _native_collection.score_hand(ctx, conditions, ura)
        same_amounts, bonus, _ = scoring.bonus_han_scores(ctx)
        assert bonus == 2
        numpy.testing.assert_array_equal(same_amounts, amounts)

    # A valid hand with two kans must remain scorable. This also exercises
    # repeated physical IDs from the replay's native meld representation.
    ctx.tiles = [24, 25, 84, 85, 86]
    ctx.melds = [
        riichienv.Meld(riichienv.MeldType.Chi, [53, 48, 56], True),
        riichienv.Meld(riichienv.MeldType.Kakan, [100] * 4, True),
        riichienv.Meld(riichienv.MeldType.Ankan, [96] * 4, False),
    ]
    ctx.agari_tile = 84
    ctx.dora_indicators = [80]
    ctx.conditions = riichienv.Conditions(
        tsumo=True, player_wind=riichienv.Wind.East, round_wind=0
    )
    ctx.actual = _native_collection.score_hand(ctx, ctx.conditions, [])
    amounts, observed, _ = scoring.bonus_han_scores(ctx)
    numpy.testing.assert_array_equal(amounts[observed], [0, 4000, 0])
    assert numpy.all(amounts[2:] < 0)
    for fixture, key, payer, winner, points in (
        ("payment_pao.json", "S3-2", 0, 1, 32000),
        ("payment_dealer_pao.json", "S1-0", 1, 0, 48000),
    ):
        pao = scoring.round_labels(
            json.loads(
                pathlib.Path(__file__)
                .parent.joinpath("fixtures/model")
                .joinpath(fixture)
                .read_text()
            )
        )[key]
        assert pao["payment"][1, payer, winner] == points
        assert numpy.count_nonzero(pao["payment"]) == 1
        assert pao["bonus"][1, payer, winner] == -1
        assert all(
            payment_scoring.SCORES[index][0] == 0
            for index in pao["score"][1, payer, winner]
            if index >= 0
        )

    # Hidden indicators cannot add han without riichi.
    ctx.tiles = riichienv.parse_hand("234m234p234678s55z")[0]
    ctx.melds = []
    ctx.agari_tile = 100
    ctx.dora_indicators = []
    ctx.conditions = riichienv.Conditions(
        player_wind=riichienv.Wind.South, round_wind=0
    )
    without_ura = _native_collection.score_hand(ctx, ctx.conditions, [])
    ignored_ura = _native_collection.score_hand(ctx, ctx.conditions, [0])
    assert ignored_ura.han == without_ura.han
    assert ignored_ura.ron_agari == without_ura.ron_agari

    # Named double yakuman count once; separate yakuman still stack.
    for hand, tile, expected in (
        ("119m19p19s1234567z", 0, 32000),
        ("11122233344455z", 124, 96000),
    ):
        ctx.tiles = riichienv.parse_hand(hand)[0]
        ctx.agari_tile = tile
        score = _native_collection.score_hand(ctx, ctx.conditions, [])
        assert score.is_win and score.yakuman
        assert score.ron_agari == expected


def test_pao_records_and_stacked_split_claims_have_exact_settlement_support():
    records = [
        json.loads(
            pathlib.Path(__file__)
            .parent.joinpath("fixtures/model", name)
            .read_text()
        )
        for name in ("payment_pao.json", "payment_dealer_pao.json")
    ]
    for dealer in (0, 1):
        for count in range(1, 5):
            for mode in ("tsumo", "ron", "same-payer", "double-ron"):
                # Tenhou pao applies to the complete stacked yakuman total.
                # Winner 1 receives honba/pot first; a second ron receives
                # neither. The liable seat pays all honba for split ron.
                total = count * (48000 if dealer == 1 else 32000)
                deltas = (
                    [0, total + 600 + 3000, 0, -total - 600]
                    if mode == "tsumo"
                    else [-total // 2, total + 600 + 3000, 0, -total // 2 - 600]
                )
                if mode == "same-payer":
                    deltas = [-total - 600, total + 600 + 3000, 0, 0]
                events = [
                    {
                        "type": "start_kyoku",
                        "oya": dealer,
                        "honba": 2,
                        "kyotaku": 2,
                    },
                    {"type": "reach_accepted", "actor": 2},
                    {
                        "type": "hora",
                        "actor": 1,
                        "target": 1 if mode == "tsumo" else 0,
                        "deltas": deltas,
                    },
                ]
                if mode == "double-ron":
                    events.append(
                        {
                            "type": "hora",
                            "actor": 2,
                            "target": 0,
                            "deltas": [-8000, 0, 8000, 0],
                        }
                    )
                records.append(events)
    for events in records:
        start = next(row for row in events if row["type"] == "start_kyoku")
        payment = replay_outcomes.terminal_payments(events)
        public = {
            **settlement_reference.inputs(),
            "dealer": tf.constant([start["oya"]]),
            "pot": tf.constant([float(start["kyotaku"] * 1000)]),
            "honba": tf.constant([float(start["honba"])]),
            "deposit_allowed": tf.ones((1, 4), tf.bool),
        }
        terms = joint_settlement.observed_terms(
            joint_settlement.payment_labels(
                points=payment[payment_scoring.PAYMENT_CELLS][None],
                public=public,
                ending_kind=tf.constant(
                    [replay_outcomes.terminal_ending(events)["round_end_kind"]]
                ),
                ending_source=tf.constant(
                    [
                        replay_outcomes.terminal_ending(events)[
                            "round_end_source"
                        ]
                    ]
                ),
                ending_tenpai=tf.zeros((1, 4), tf.int8),
            ),
            public,
            mean=settlement_reference.complete_mean,
        )
        assert numpy.isfinite(terms["payment_nll"])
        wins = [row for row in events if row["type"] == "hora"]
        event = joint_settlement.EVENTS.index(
            (
                int(wins[0]["actor"] == wins[0]["target"]),
                wins[0]["target"],
                sum(1 << row["actor"] for row in wins),
                0,
            )
        )
        matching = (
            (joint_settlement.SUPPORT[:, 0] == start["oya"])
            & (joint_settlement.SUPPORT[:, 5] == event)
            & (
                joint_settlement.TRANSFERS
                == payment[payment_scoring.PAYMENT_CELLS][:36]
            ).all(-1)
        )
        assert matching.any()
        reconstructed = (
            joint_settlement.TRANSFERS[matching]
            + start["honba"] * joint_settlement.HONBA[matching]
        ) @ joint_settlement.COEFFICIENTS + numpy.diag(payment[3])
        recorded = sum(
            numpy.array(row["deltas"])
            for row in events
            if row["type"] == "hora"
        ) - 1000 * numpy.bincount(
            [row["actor"] for row in events if row["type"] == "reach_accepted"],
            minlength=4,
        )
        numpy.testing.assert_array_equal(
            reconstructed, numpy.broadcast_to(recorded, reconstructed.shape)
        )


def test_robbed_kan_preserves_ippatsu_in_scoring_labels():
    events = json.loads(
        pathlib.Path(__file__)
        .parent.joinpath("fixtures/model")
        .joinpath("payment_chankan_ippatsu.json")
        .read_text()
    )
    key, ctx = next(scoring.win_contexts(events))
    assert key == "S4-0"
    assert ctx.conditions.chankan and ctx.conditions.ippatsu
    assert (ctx.actual.han, ctx.actual.fu, ctx.actual.ron_agari) == (
        8,
        40,
        24000,
    )
    target = scoring.round_labels(events)[key]
    scenario = target["bonus"][0, 2, 3]
    assert scenario == 4
    assert target["payment"][0, 2, 3] == 24000
    assert payment_scoring.SCORES[target["score"][0, 2, 3, scenario]] == (8, 0)
