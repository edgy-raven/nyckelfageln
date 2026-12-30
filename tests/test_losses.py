"""Masked reductions preserve weighted values and gradient normalization."""

import numpy
import tensorflow as tf

from model import losses


def test_weighted_masked_means_and_packed_means_have_identical_gradients():
    values = tf.Variable([2.0, 100.0, 8.0])
    mask = tf.constant([True, False, True])
    weights = tf.constant([3.0, 9.0, 1.0])
    with tf.GradientTape(persistent=True) as tape:
        mean = losses.mean_valid(values, mask, weights)
        packed = losses.packed_means(
            tf.stack(
                [
                    losses.masked_totals(values, mask, weights),
                    losses.masked_totals(values, tf.zeros(3, tf.bool)),
                ]
            )
        )
        packed_mean = packed[0]
        empty_mean = packed[1]
    numpy.testing.assert_allclose(mean, 3.5)
    numpy.testing.assert_allclose(packed, [3.5, 0.0])
    numpy.testing.assert_allclose(tape.gradient(mean, values), [0.75, 0, 0.25])
    numpy.testing.assert_array_equal(
        tape.gradient(packed_mean, values), tape.gradient(mean, values)
    )
    numpy.testing.assert_array_equal(tape.gradient(empty_mean, values), 0)
