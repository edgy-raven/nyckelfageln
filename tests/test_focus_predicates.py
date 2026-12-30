"""Batched public threats preserve riichi, meld, value and flush rules."""

import numpy
import tensorflow as tf

from log_dataset import focus_sampling


def test_batched_threats_match_scalar_rules():
    n = 8
    f = {
        "meld_type": numpy.zeros((n, 4, 4), numpy.int32),
        "meld_tiles": numpy.full((n, 4, 4, 4), 37, numpy.int32),
        "riichi_state": numpy.zeros((n, 4), numpy.int32),
        "opponent_discard_count": numpy.zeros((n, 4), numpy.int32),
        "seat_wind": numpy.tile(numpy.arange(4), (n, 1)),
        "prevailing_wind": numpy.zeros(n, numpy.int32),
        "dora_multiplicity": numpy.zeros((n, 34), numpy.int32),
    }
    for segment in ("pre", "post"):
        f[f"river_{segment}_tile_id"] = numpy.full((n, 3, 24), 37)
        f[f"river_{segment}_valid"] = numpy.zeros((n, 3, 24), bool)
    f["riichi_state"][1, 2] = 1
    for row, count in ((2, 3), (3, 2), (5, 2), (6, 2), (7, 2)):
        f["meld_type"][row, 1, :count] = 1
        f["meld_tiles"][row, 1, :count, :3] = 0
    f["opponent_discard_count"][3, 1] = 9
    f["meld_type"][4, 3, 0] = 4
    f["meld_tiles"][4, 3, 0] = 31
    f["dora_multiplicity"][4, 31] = 2
    f["meld_tiles"][5, 1, 1, :3] = 9
    for row in (6, 7):
        f["meld_tiles"][row, 1, 0, 0] = 34
        f["river_pre_tile_id"][row, 0, 0] = 12
        f["river_pre_valid"][row, 0, 0] = True
    f["river_post_tile_id"][6, 0, 0] = 21
    f["river_post_valid"][6, 0, 0] = True
    expected = [False, True, True, True, True, False, True, False]
    scalar = [
        focus_sampling.any_visible_threat({k: v[i] for k, v in f.items()})
        for i in range(n)
    ]
    numpy.testing.assert_array_equal(scalar, expected)
    numpy.testing.assert_array_equal(
        focus_sampling.any_visible_threat_batch(f), expected
    )
    numpy.testing.assert_array_equal(
        focus_sampling.visible_threat_tensor(
            {name: tf.convert_to_tensor(value) for name, value in f.items()}
        ),
        expected,
    )
