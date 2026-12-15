"""Public focus categories and balanced sampling of eligible decisions."""

import numpy
import tensorflow as tf

from log_dataset import call_states, focus_sampling
from training import focus_categories


def test_closed_kan_does_not_count_as_an_open_threat():
    features = numpy.zeros((), call_states.ROW_DTYPE)
    features["meld_tiles"][:] = 37
    features["seat_wind"][:] = [0, 1, 2, 3]
    features["meld_type"][1, :3] = [1, 1, 4]
    features["meld_tiles"][1, :3] = [
        [0, 1, 2, 37],
        [9, 10, 11, 37],
        [18, 18, 18, 18],
    ]
    assert not focus_sampling.visible_threat(features, 1)
    features["meld_type"][1, 2] = 3
    assert focus_sampling.visible_threat(features, 1)
    features["meld_type"][1, 2] = 4
    features["opponent_discard_count"][1] = 9
    assert focus_sampling.visible_threat(features, 1)
    features["riichi_state"][2] = 1
    assert focus_sampling.visible_threat(features, 2)


def test_improving_calls_compare_unclipped_shanten_and_legal_choices():
    features = numpy.zeros((), call_states.ROW_DTYPE)
    features["self_efficiency"][0] = 4 / 8
    features["call_discard_legal"][:, :2] = 1
    features["call_discard_shanten"][:, :2] = [4, 5]
    improving, _ = focus_sampling.improving_call_choices(features)
    numpy.testing.assert_array_equal(
        numpy.flatnonzero(improving), [1, 38, 75, 112]
    )


def test_categories_follow_public_options_including_calls_and_south_four():
    rows = numpy.zeros(12, call_states.ROW_DTYPE)
    rows["meld_tiles"] = 37
    rows["live_wall_count"] = 40
    for name in (
        "normal_self_shanten",
        "chiitoitsu_self_shanten",
        "kokushi_self_shanten",
    ):
        rows[name] = 5
    legal = numpy.zeros((12, 150), bool)
    legal[:, :2] = True
    rows["riichi_state"][0, 1] = 1  # Equal-shanten threat choices count.
    for row in (1, 9, 10):
        rows["live_wall_count"][row] = 16
        rows["chiitoitsu_self_shanten"][row] = 2
        rows["discard_action_all_shanten"][row, :2] = [1, 2]
    rows["live_wall_count"][9] = 17
    rows["chiitoitsu_self_shanten"][10] = 3
    legal[2] = False
    legal[2, [0, 37]] = True
    rows["self_efficiency"][3:5, 0] = 4 / 8
    rows["call_discard_legal"][3, 0, :2] = 1
    rows["call_discard_shanten"][3, 0, :2] = [4, 5]
    legal[3, 2] = True  # A non-improving option must not hide the good call.
    rows["kan_legal_mask"][4, 1] = 1
    rows["kan_efficiency"][4, 0, 0] = 3 / 8
    legal[7, 1] = False
    batch = {
        "features": {
            name: tf.constant(rows[name]) for name in rows.dtype.names
        },
        "head": tf.constant([0, 0, 1, 2, 3, 4, 0, 0, 0, 0, 0, 1]),
        "legal": tf.constant(legal),
        "metadata": {
            "kyoku_id": tf.constant(
                [
                    b"E1-0",
                    b"E1-0",
                    b"E1-0",
                    b"E1-0",
                    b"E1-0",
                    b"S4",
                    b"S4-12",
                    b"S4-1",
                    b"W1-0",
                    b"E1-0",
                    b"E1-0",
                    b"E1-0",
                ]
            )
        },
    }
    expected = numpy.zeros((12, 5), bool)
    expected[[0, 1, 2, 3, 4, 5, 6], [0, 1, 3, 2, 2, 4, 4]] = True
    numpy.testing.assert_array_equal(focus_categories.classify(batch), expected)
    batch["stored_visible_threat"] = tf.constant([0] + [-1] * 11)
    expected[0, 0] = False
    numpy.testing.assert_array_equal(focus_categories.classify(batch), expected)


def test_priority_selection_balances_shortages_and_reproduces_seeded_rows():
    categories = numpy.repeat(numpy.eye(5, dtype=bool), 4, axis=0)
    rows, owners = focus_categories.choose(categories, 10, 941)
    assert len(set(rows)) == 10
    numpy.testing.assert_array_equal(numpy.bincount(owners), [2] * 5)
    assert categories[rows, owners].all()
    categories[:, 4] = False
    rows, owners = focus_categories.choose(categories, 10, 941)
    assert len(set(rows)) == 10
    assert set(numpy.bincount(owners)) == {2, 3}
    categories[:] = True
    rows, owners = focus_categories.choose(categories, 10, 941)
    assert (owners == focus_categories.CATEGORIES.index("calls")).all()
    numpy.testing.assert_array_equal(
        rows, focus_categories.choose(categories, 10, 941)[0]
    )
    assert not numpy.array_equal(
        rows, focus_categories.choose(categories, 10, 942)[0]
    )
    assert focus_categories.choose(categories, 0, 941)[0].size == 0
    assert (
        focus_categories.choose(numpy.zeros_like(categories), 10, 941)[0].size
        == 0
    )
