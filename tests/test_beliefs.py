"""Opponent counts obey public hand sizes and physical tile limits."""

import numpy
import tensorflow as tf

from model import beliefs


def test_bimodal_count_logits_converge_to_physical_hand_sizes():
    # The old clipped Newton update oscillated between almost empty and
    # overfull hands when the count head preferred zero or four copies.
    features = {
        "meld_tiles": tf.fill((1, 4, 4, 4), tf.constant(37, tf.int8)),
        "known_unavailable_counts": tf.constant([[1] * 14 + [0] * 20], tf.int8),
        "candidate_hand_red": tf.zeros((1, 16, 3), tf.int8),
        "public_visible_red_counts": tf.zeros((1, 3), tf.int8),
        "seat_wind": tf.constant([[0, 1, 2, 3]], tf.int8),
        "prevailing_wind": tf.constant([0], tf.int8),
        "dora_multiplicity": tf.one_hot([8], 34, dtype=tf.int8),
    }
    logits = tf.broadcast_to([0.0, -20.0, -20.0, -20.0, -5.0], (1, 3, 37, 5))
    logits = beliefs.HeldCountMask()([logits, features])
    projected = beliefs.CountProjection()([logits, features])
    counts = tf.reduce_sum(
        tf.nn.softmax(projected) * tf.range(5, dtype=tf.float32), -1
    )
    numpy.testing.assert_allclose(
        tf.reduce_sum(counts, -1), [[13] * 3], atol=1e-4
    )
    _, available, _ = beliefs.held_count_context(features)
    assert tf.reduce_max(tf.reduce_sum(counts, 1) - available) <= 1e-4


def test_count_projection_when_preferred_tiles_exactly_fill_three_hands():
    # The preferred ten types have 39 available ordinary copies. The
    # separate hand/tile sweeps stall as their dual updates cancel.
    features = {
        "meld_tiles": tf.fill((1, 4, 4, 4), tf.constant(37, tf.int8)),
        "known_unavailable_counts": tf.constant(
            [[0] * 10 + [1] * 14 + [0] * 10], tf.int8
        ),
        "candidate_hand_red": tf.zeros((1, 16, 3), tf.int8),
        "public_visible_red_counts": tf.zeros((1, 3), tf.int8),
        "seat_wind": tf.constant([[0, 1, 2, 3]], tf.int8),
        "prevailing_wind": tf.constant([0], tf.int8),
        "dora_multiplicity": tf.one_hot([15], 34, dtype=tf.int8),
    }
    preference = tf.where(tf.range(37) < 10, 8.0, -8.0)
    logits = tf.Variable(
        tf.broadcast_to(
            preference[:, None] * tf.range(5, dtype=tf.float32), (1, 3, 37, 5)
        )
    )
    with tf.GradientTape() as tape:
        masked = beliefs.HeldCountMask()([logits, features])
        projected = beliefs.CountProjection()([masked, features])
        probability = tf.nn.softmax(projected)
        loss = -tf.math.log(probability[0, 1, 0, 1])
    counts = tf.reduce_sum(probability * tf.range(5, dtype=tf.float32), -1)
    _, available, size = beliefs.held_count_context(features)
    numpy.testing.assert_allclose(tf.reduce_sum(counts, -1), size, atol=1e-4)
    assert tf.reduce_max(tf.reduce_sum(counts, 1) - available) <= 1e-4
    gradient = tape.gradient(loss, logits)
    assert numpy.isfinite(gradient).all()
    assert float(tf.linalg.norm(gradient)) > 0.1
