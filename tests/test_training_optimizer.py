"""Compiled local AdamW preserves dense embedding and skipped-weight updates."""

import numpy
import pytest
import tensorflow as tf

from training import trainer


def test_compiled_adamw_matches_reference_and_rejects_nonfinite_gradients():
    parameters = [
        tf.keras.Variable([[0.1, -0.3], [0.2, 0.5], [-0.4, 0.6]]),
        tf.keras.Variable([0.7, -0.8]),
        tf.keras.Variable([0.9]),
    ]
    reference = [tf.Variable(value) for value in parameters]
    options = {"learning_rate": 0.01, "weight_decay": 1e-4, "clipnorm": 1.0}
    optimizer = trainer.AdamW(**options)
    ordinary = tf.keras.optimizers.AdamW(**options)
    optimizer.build(parameters)
    ordinary.build(reference)
    actual_state = [*parameters, *optimizer.variables]
    reference_state = [*reference, *ordinary.variables]

    @tf.function
    def update(scale):
        with tf.GradientTape() as tape:
            loss = scale * tf.reduce_sum(
                tf.gather(parameters[0], [0, 0, 2]) * parameters[1]
            )
        return trainer.apply_gradients(optimizer, tape, loss, parameters)

    for scale in (10.0, -2.0, 0.25):
        update(tf.constant(scale))
        with tf.GradientTape() as tape:
            loss = scale * tf.reduce_sum(
                tf.gather(reference[0], [0, 0, 2]) * reference[1]
            )
        ordinary.apply_gradients(
            [
                (tf.convert_to_tensor(value), variable)
                for value, variable in zip(
                    tape.gradient(loss, reference), reference
                )
                if value is not None
            ]
        )
        for actual, expected in zip(actual_state, reference_state, strict=True):
            numpy.testing.assert_allclose(
                actual, expected, rtol=1e-5, atol=1e-7
            )

    before = [value.numpy() for value in actual_state]
    with pytest.raises(tf.errors.InvalidArgumentError, match="Non-finite"):
        update(tf.constant(float("nan")))
    for actual, expected in zip(actual_state, before, strict=True):
        numpy.testing.assert_array_equal(actual, expected)
