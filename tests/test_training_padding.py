"""Removing called-state padding preserves policy values and gradients."""

import numpy
import tensorflow as tf

from log_dataset import call_states
from model import actions, network
from training import self_play


def test_exact_called_rows_preserve_policy_and_gradients():
    tf.keras.utils.set_random_seed(2254101)
    base = {
        name: value[:1]
        for name, value in call_states.base(
            self_play.initial_features(37714)
        ).items()
    }
    model = network.JointPolicyPayment()
    for count in (0, 3):
        features = call_states.combine(
            base,
            {
                name: numpy.repeat(value, count, axis=0)
                for name, value in base.items()
            },
            numpy.zeros(count, numpy.int32),
            numpy.arange(count, dtype=numpy.int32),
        )

        def evaluate(bucket):
            model.actor.bucket_calls = bucket
            with tf.GradientTape() as tape:
                outputs = model.actor(features, training=False)
                value = tf.add_n(
                    [
                        tf.reduce_sum(outputs[name])
                        for name in actions.TRAIN_POLICY_HEADS
                    ]
                )
            return outputs, tape.gradient(value, model.trainable_variables)

        expected, gradients = evaluate(True)
        actual, exact_gradients = evaluate(False)
        for name in actions.TRAIN_POLICY_HEADS:
            numpy.testing.assert_allclose(
                actual[name], expected[name], rtol=3e-4, atol=3e-4
            )
        for value, reference in zip(exact_gradients, gradients):
            assert (value is None) == (reference is None)
            if reference is not None:
                numpy.testing.assert_allclose(
                    tf.convert_to_tensor(value),
                    tf.convert_to_tensor(reference),
                    rtol=5e-4,
                    atol=5e-4,
                )
