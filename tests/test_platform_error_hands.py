import json
import pathlib

import numpy
import pytest

from log_dataset import afk, scoring
from model import outcomes


def test_platform_error_hand_is_excluded_without_relabeling_its_penalty():
    events = json.loads(
        pathlib.Path(__file__)
        .parent.joinpath("fixtures/model/payment_dealer_90fu.json")
        .read_text()
    )
    valid = afk.retained_hands(events)
    expected = scoring.round_labels(events)
    error = [
        {"type": "start_kyoku", "bakaze": "S", "kyoku": 4, "honba": 99},
        {
            "type": "ryukyoku",
            "reason": "Error: Illegal Action by Player 0",
            "deltas": [-8000, 4000, 2000, 2000],
        },
        {"type": "end_kyoku"},
    ]
    combined = [
        *[event for event in events if event["type"] != "end_game"],
        *error,
        {"type": "end_game"},
    ]
    assert afk.retained_hands(combined) == valid
    actual = scoring.round_labels(combined)
    assert actual.keys() == expected.keys()
    for hand in expected:
        for field in expected[hand]:
            numpy.testing.assert_array_equal(
                actual[hand][field], expected[hand][field]
            )
    with pytest.raises(ValueError, match="Invalid non-nagashi"):
        outcomes.terminal_payments(error)


@pytest.mark.parametrize("reason", [None, "exhaustive_draw", "nagashimangan"])
def test_normal_endings_are_not_platform_errors(reason):
    assert not outcomes.platform_error([{"type": "ryukyoku", "reason": reason}])
