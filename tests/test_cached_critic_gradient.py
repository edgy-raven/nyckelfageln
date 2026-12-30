"""One-pass critic gradients retain masks, normalization and all weights."""

import numpy
import pytest
import tensorflow as tf

from log_dataset import scoring
from model import critic, joint_settlement
from tests.test_split_q import example
from training import auxiliary


def test_cached_critic_gradient_matches_recomputation_with_padding():
    tf.keras.utils.set_random_seed(2253301)
    layer, inputs = example()
    size = critic.STATISTICS_CHUNK + 1
    inputs = {
        name: tf.repeat(value, size, axis=0) for name, value in inputs.items()
    }
    points = numpy.zeros((size, 40), numpy.int32)
    points[:, scoring.CELLS.index((0, 0, 1))] = 1000
    labels = joint_settlement.payment_labels(
        points=points,
        public=inputs,
        ending_kind=tf.zeros(size, tf.int32),
        ending_source=tf.zeros(size, tf.int32),
        ending_tenpai=tf.zeros((size, 4), tf.int32),
        boundary_event=tf.where(tf.range(size) % 2 == 0, 1, 0),
    )
    valid = tf.range(size) % 3 != 0
    coefficients = {
        "payment_nll": auxiliary.BELIEF_WEIGHT,
        "conditional_q_mse": auxiliary.Q_MSE_WEIGHT,
    }

    @tf.function
    def evaluate(cached, q_scale=1.0, diagnostics=True):
        with tf.GradientTape() as tape:
            tape.watch(inputs["state"])
            statistics = layer.supervised_statistics(
                inputs,
                labels,
                valid=valid,
                diagnostics=diagnostics,
                gradient_metrics=tuple(coefficients),
                gradient_weights=coefficients if cached else None,
            )
            means = critic.metrics_from_statistics(statistics)
            loss = 3.0 * (
                auxiliary.BELIEF_WEIGHT * means["payment_nll"]
                + q_scale * auxiliary.Q_MSE_WEIGHT * means["conditional_q_mse"]
            )
        gradients = tape.gradient(
            loss, [inputs["state"], *layer.trainable_variables]
        )
        return statistics, gradients

    expected, expected_gradients = evaluate(False)
    actual, actual_gradients = evaluate(True)
    numpy.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
    for value, reference in zip(actual_gradients, expected_gradients):
        value = tf.convert_to_tensor(value)
        reference = tf.convert_to_tensor(reference)
        assert numpy.isfinite(value).all()
        numpy.testing.assert_allclose(value, reference, rtol=2e-4, atol=2e-5)
    numpy.testing.assert_array_equal(
        tf.boolean_mask(tf.convert_to_tensor(actual_gradients[0]), ~valid), 0
    )
    sampled, sampled_gradients = evaluate(True, diagnostics=False)
    for name in coefficients:
        index = critic.CRITIC_METRICS.index(name)
        numpy.testing.assert_allclose(sampled[index], actual[index], rtol=2e-5)
    for value, reference in zip(sampled_gradients, actual_gradients):
        numpy.testing.assert_allclose(
            tf.convert_to_tensor(value),
            tf.convert_to_tensor(reference),
            rtol=2e-4,
            atol=2e-5,
        )
    with pytest.raises(tf.errors.InvalidArgumentError, match="fixed objective"):
        evaluate(True, q_scale=1.001)
