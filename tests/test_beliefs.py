"""Expected concealed counts sum to each opponent's known hand size."""

import numpy
import tensorflow as tf

from model import beliefs


def test_expected_counts_allocate_concealed_hand_sizes_with_gradients():
    melds = tf.tensor_scatter_nd_update(
        tf.fill((1, 4, 4, 4), tf.constant(37, tf.int8)),
        [[0, 1, 0, tile] for tile in range(3)],
        tf.constant([2, 2, 2], tf.int8),
    )
    features = {
        "meld_tiles": melds,
        "known_unavailable_counts": tf.constant(
            [[4, 3, 3] + [0] * 31], tf.int8
        ),
        "candidate_hand_red": tf.zeros((1, 16, 3), tf.int8),
        "public_visible_red_counts": tf.zeros((1, 3), tf.int8),
    }
    scores = tf.Variable(tf.zeros((1, 3, 37)))
    with tf.GradientTape() as tape:
        counts = beliefs.ExpectedCounts()([scores, features])
        loss = tf.square(counts[0, 0, 1] - 1)
    assert counts.shape == (1, 3, 37)
    numpy.testing.assert_array_equal(counts[0, :, 0], 0)
    numpy.testing.assert_allclose(
        tf.reduce_sum(counts, -1), [[10, 13, 13]], atol=1e-5
    )
    assert numpy.all(counts >= 0)
    # Fractional expectations, not categorical probabilities or rounded hands.
    numpy.testing.assert_allclose(counts[0, :, 1], [10 / 36, 13 / 36, 13 / 36])
    gradient = tape.gradient(loss, scores)
    assert numpy.isfinite(gradient).all()
    assert float(tf.linalg.norm(gradient)) > 0.1
