"""Final ST3 evaluation scoring and target isolation."""

import json
import pathlib

import numpy
import pytest

from log_dataset import (
    afk,
    call_states,
    records,
    replay,
    replay_outcomes,
    shanten,
)
from model import payment_scoring


def test_full_scoring_and_hand_label_record_roundtrip():
    numpy.testing.assert_array_equal(
        payment_scoring.saint3_jade_south(
            [35100, 25000, 24900, -1000], [1, 2, 3, 4]
        ),
        [136, 60, -5, -281],
    )
    events = json.loads(
        pathlib.Path(__file__)
        .parent.joinpath("fixtures/model")
        .joinpath("payment_dealer_90fu.json")
        .read_text()
    )
    rows = list(
        replay.Replay(
            "st3-targets", afk.retained_hands(events)[0]
        ).observations()
    )[:8]
    inputs, labels = records.parse_batch(
        [records.serialize_observation(row) for row in rows]
    )
    assert {
        "final_score",
        "final_placement",
        "round_placement",
        "dealership_return",
        "discard_origin",
    }.isdisjoint(labels)
    numpy.testing.assert_array_equal(
        labels["terminal_payment"], [row.terminal_payment for row in rows]
    )
    numpy.testing.assert_array_equal(
        labels["round_end_kind"], [row.round_end_kind for row in rows]
    )
    numpy.testing.assert_array_equal(
        labels["round_end_tenpai"], [row.round_end_tenpai for row in rows]
    )
    numpy.testing.assert_array_equal(
        labels["round_end_source"], [row.round_end_source for row in rows]
    )
    source = replay_outcomes.terminal_ending(afk.retained_hands(events)[0])[
        "round_end_source"
    ]
    numpy.testing.assert_array_equal(
        labels["round_end_source"],
        [(source - row.actor) % 4 if source >= 0 else -1 for row in rows],
    )
    assert {
        "round_end_kind",
        "round_end_source",
        "round_end_tenpai",
    }.isdisjoint(inputs)
    assert {"final_score", "final_placement"}.isdisjoint(inputs)
    assert set(inputs) == set(call_states.PREPARED_INPUTS)


def test_ron_ending_preserves_common_source_for_single_and_multiple_claims():
    for source in (-1, 0, 1, 2, 3):
        assert records.encode("label/round_end_source", source) == (
            numpy.int8(source).tobytes().rstrip(b"\0")
        )
    events = [{"type": "hora", "actor": 1, "target": 3}]
    assert replay_outcomes.terminal_ending(events)["round_end_source"] == 3
    events.append({"type": "hora", "actor": 2, "target": 3})
    assert replay_outcomes.terminal_ending(events)["round_end_source"] == 3
    assert replay_outcomes.terminal_ending(events)["round_end_kind"] == 0
    events[-1]["target"] = 0
    with pytest.raises(AssertionError, match="share the actual discarder"):
        replay_outcomes.terminal_ending(events)
    assert (
        replay_outcomes.terminal_ending(
            [{"type": "hora", "actor": 2, "target": 2}]
        )["round_end_source"]
        == -1
    )


def test_zero_payment_endings_keep_readiness_and_abort_separate():
    tenpai = [
        "1m",
        "2m",
        "3m",
        "1p",
        "2p",
        "3p",
        "1s",
        "2s",
        "3s",
        "7s",
        "8s",
        "9s",
        "E",
    ]
    noten = [
        "1m",
        "4m",
        "7m",
        "1p",
        "4p",
        "7p",
        "1s",
        "4s",
        "7s",
        "E",
        "S",
        "W",
        "N",
    ]
    for ready, draws, deltas, kind in (
        ([0, 0, 0, 0], 70, [0, 0, 0, 0], 2),
        ([1, 1, 1, 1], 70, [0, 0, 0, 0], 2),
        ([1, 0, 1, 0], 70, [1500, -1500, 1500, -1500], 2),
        ([1, 1, 1, 1], 4, [0, 0, 0, 0], 3),
        ([1, 1, 1, 1], 70, [0, 0, 0, 0], 3),
    ):
        events = [
            {
                "type": "start_kyoku",
                "honba": 0,
                "oya": 0,
                "tehais": [tenpai if value else noten for value in ready],
            }
        ]
        for draw in range(draws):
            events.extend(
                [
                    {"type": "tsumo", "actor": draw % 4, "pai": "5m"},
                    {"type": "dahai", "actor": draw % 4, "pai": "5m"},
                ]
            )
        if kind == 3 and draws == 70:
            events.extend(
                {"type": "reach_accepted", "actor": seat} for seat in range(4)
            )
        events.append({"type": "ryukyoku", "deltas": deltas})
        ending = replay_outcomes.terminal_ending(events)
        assert ending["round_end_kind"] == kind
        assert ending["round_end_source"] == -1
        numpy.testing.assert_array_equal(
            ending["round_end_tenpai"], ready if kind == 2 else [0] * 4
        )


def test_nagashi_readiness_matches_replayed_final_hands():
    events = json.loads(
        pathlib.Path(__file__)
        .parent.joinpath("fixtures/model/nagashi_deposit.json")
        .read_text()
    )
    events = events["events"]
    replay_outcomes.normalize_draw_payments(events)
    hand = afk.retained_hands(events)[0]
    ending = replay_outcomes.terminal_ending(hand)
    assert ending["round_end_kind"] == 4
    state = replay.Replay.from_start("nagashi-ending", hand[0])
    for event in hand[1:]:
        state.apply(event)
    numpy.testing.assert_array_equal(
        ending["round_end_tenpai"],
        [
            shanten.calculate_shanten(state.concealed_counts(seat)) == 0
            for seat in range(4)
        ],
    )


def test_recorded_four_kan_aborts_take_precedence_at_the_last_wall_draw():
    fixtures = json.loads(
        pathlib.Path(__file__)
        .parent.joinpath("fixtures/model/last_wall_four_kan_aborts.json")
        .read_text()
    )
    for fixture in fixtures:
        assert (
            sum(event["type"] == "tsumo" for event in fixture["events"]) == 70
        )
        kan_actors = [
            event["actor"]
            for event in fixture["events"]
            if event["type"] in ("ankan", "kakan", "daiminkan")
        ]
        assert len(kan_actors) == 4 and len(set(kan_actors)) > 1
        assert fixture["next_hand"]["oya"] == fixture["events"][0]["oya"]
        assert (
            fixture["next_hand"]["honba"] == fixture["events"][0]["honba"] + 1
        )
        ending = replay_outcomes.terminal_ending(fixture["events"])
        assert ending["round_end_kind"] == 3
        numpy.testing.assert_array_equal(ending["round_end_tenpai"], 0)


def test_missing_fourth_riichi_acceptance_uses_next_round_accounting():
    # 2024042922gm-00a9-0000-b8c0ed7e E2-0, source archive 2024.zip.
    # The fourth reach_accepted event is absent, but next scores/pot prove it.
    events = [
        {
            "type": "start_kyoku",
            "scores": [20800, 32400, 23400, 23400],
            "kyotaku": 0,
            "honba": 0,
        },
        *[
            row
            for actor in (0, 2, 3)
            for row in (
                {"type": "reach", "actor": actor},
                {"type": "reach_accepted", "actor": actor},
            )
        ],
        {"type": "reach", "actor": 1},
        {"type": "dahai", "actor": 1, "pai": "1m"},
        {"type": "ryukyoku", "deltas": [0, 0, 0, 0]},
        {"type": "end_kyoku"},
        {
            "type": "start_kyoku",
            "scores": [19800, 31400, 22400, 22400],
            "kyotaku": 4,
        },
    ]
    original = json.loads(json.dumps(events))
    replay_outcomes.normalize_recorded_endings(events)
    assert len(events) == len(original)
    assert events[-3]["reason"] == "suucha_riichi"
    payment = replay_outcomes.terminal_payments(events[:-1])
    numpy.testing.assert_array_equal(payment[3], -1000 * numpy.eye(4))
    numpy.testing.assert_array_equal(payment[:3], 0)
    assert replay_outcomes.terminal_ending(events[:-1])["round_end_kind"] == 3
    replay_outcomes.normalize_recorded_endings(events)
    numpy.testing.assert_array_equal(
        replay_outcomes.terminal_payments(events[:-1]), payment
    )
    # Native logs already record the fourth acceptance: no double payment.
    events.insert(-3, {"type": "reach_accepted", "actor": 1})
    replay_outcomes.normalize_recorded_endings(events)
    numpy.testing.assert_array_equal(
        replay_outcomes.terminal_payments(events[:-1]), payment
    )
    # Triple ron before acceptance leaves only the three paid sticks.
    original[-1]["scores"][1] += 1000
    original[-1]["kyotaku"] = 3
    replay_outcomes.normalize_recorded_endings(original)
    assert "reason" not in original[-3]
    assert replay_outcomes.terminal_payments(original[:-1])[3, 1, 1] == 0
    original[-1] = {"type": "end_game"}
    with pytest.raises(ValueError, match="score evidence"):
        replay_outcomes.normalize_recorded_endings(original)


def test_missing_riichi_before_four_kan_abort_uses_paid_stick():
    # 2024092919gm-00a9-0000-ea664129 E4-2: actual failed training hand.
    events = [
        {
            "type": "start_kyoku",
            "scores": [23800, 19000, 31700, 24500],
            "kyotaku": 1,
            "honba": 2,
        },
        *[{"type": "ankan", "actor": seat} for seat in (0, 3, 3, 1)],
        {"type": "reach", "actor": 1},
        {"type": "dahai", "actor": 1, "pai": "1p"},
        {"type": "ryukyoku", "deltas": [0, 0, 0, 0]},
        {"type": "end_kyoku"},
        {
            "type": "start_kyoku",
            "scores": [23800, 18000, 31700, 24500],
            "kyotaku": 2,
        },
    ]
    original = json.loads(json.dumps(events))
    replay_outcomes.normalize_recorded_endings(events)
    assert len(events) == len(original)
    assert events[:-3] == original[:-3]
    assert events[-3]["missing_riichi_acceptances"] == [1]
    assert "reason" not in events[-3]
    payment = replay_outcomes.terminal_payments(events[:-1])
    numpy.testing.assert_array_equal(
        replay_outcomes.net_payments(payment), [0, -1000, 0, 0, 1000]
    )
    assert replay_outcomes.terminal_ending(events[:-1])["round_end_kind"] == 3
    replay_outcomes.normalize_recorded_endings(events)
    numpy.testing.assert_array_equal(
        replay_outcomes.terminal_payments(events[:-1]), payment
    )
    events[-1]["scores"][0] -= 1000
    with pytest.raises(ValueError, match="Inconsistent riichi accounting"):
        replay_outcomes.normalize_recorded_endings(events)
