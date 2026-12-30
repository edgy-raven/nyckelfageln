"""Training retains exact action resolution through replay and batch routing."""

import numpy
import pytest
import tensorflow as tf

from log_dataset import boundary_outcomes
from training import recorded_sampling, self_play


def test_simulated_boundaries_use_each_hands_offset_and_resolved_action():
    first = [
        {"type": "start_kyoku"},
        {"type": "tsumo", "actor": 0},
        {"type": "dahai", "actor": 0},
        {"type": "chi", "actor": 1},
        {"type": "dahai", "actor": 1},
        {"type": "tsumo", "actor": 2},
        {"type": "dahai", "actor": 2},
        {"type": "hora", "actor": 0, "target": 2},
        {"type": "end_kyoku"},
    ]
    second = [
        {"type": "start_kyoku"},
        {"type": "tsumo", "actor": 1},
        {"type": "dahai", "actor": 1},
        {"type": "hora", "actor": 3, "target": 1},
        {"type": "end_kyoku"},
    ]
    indices = numpy.array(
        [
            [0, 0, 0, 2],  # A safe cut before this hand's eventual ron.
            [0, 0, 1, 3],  # Chi includes the accepted follow-up cut.
            [0, 0, 2, 6],  # Kan pass ends before the subsequent losing cut.
            [0, 0, 2, 6],  # The cut itself ends immediately.
            [0, 0, 0, 7],  # Accept ron.
            [0, 0, 3, 7],  # Pass cannot prevent another player's ron.
            [0, 1, 1, len(first) + 2],
        ]
    )
    labels = self_play.boundary_events(
        [first + second],
        indices,
        {
            "decision_phase": numpy.array([0, 1, 2, 0, 4, 1, 0]),
            "trigger_tile_id": numpy.zeros(7, numpy.int32),
        },
        numpy.array([0, 1, 0, 0, 1, 0, 0]),
    )
    numpy.testing.assert_array_equal(
        labels,
        [
            0,
            0,
            0,
            boundary_outcomes.EVENT_INDEX[0, 0, 4, 0],
            boundary_outcomes.EVENT_INDEX[0, 2, 1, 0],
            boundary_outcomes.EVENT_INDEX[0, 3, 2, 0],
            boundary_outcomes.EVENT_INDEX[0, 0, 4, 0],
        ],
    )


def test_expert_decoder_requires_boundary_labels_and_padding_has_zero_mass():
    from training import recorded_data

    raw = recorded_sampling.padding_record()
    batch = recorded_data.decode_records(tf.constant([raw]))
    numpy.testing.assert_array_equal(batch["boundary_event"], [0])
    example = tf.train.Example.FromString(raw)
    del example.features.feature["label/boundary_event"]
    with pytest.raises(tf.errors.InvalidArgumentError, match="boundary"):
        recorded_data.decode_records(tf.constant([example.SerializeToString()]))
