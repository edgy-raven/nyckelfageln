"""Reuse deterministic belief features without changing dropout or gradients."""

import numpy
import tensorflow as tf

from log_dataset import call_states
from model import beliefs, input_features, losses
from training import self_play


def test_reused_belief_features_preserve_outputs_and_shared_gradients(
    monkeypatch,
):
    tf.keras.utils.set_random_seed(2253901)
    features = call_states.base(
        call_states.with_completion(
            {
                name: tf.convert_to_tensor(value[:2])
                for name, value in self_play.initial_features(37714).items()
            }
        )
    )
    features["tile_embedding"] = tf.zeros((2, 34, input_features.TILE_WIDTH))
    hidden = tf.Variable(tf.random.stateless_normal((2, 512), [31, 4]))
    opponent_rows = tf.Variable(
        tf.random.stateless_normal((2, 3, 256), [31, 5])
    )
    layer = beliefs.Beliefs()

    # Fix each readout's dropout mask so only deterministic reuse differs.
    def dropout(value, training=False):
        if not training:
            return value
        mask = tf.cast(tf.range(tf.shape(value)[-1]) % 5 != 0, value.dtype)
        return value * mask / tf.cast(0.8, value.dtype)

    monkeypatch.setattr(losses, "head_dropout", dropout)

    def evaluate(reuse):
        with tf.GradientTape() as tape:
            evidence = layer(
                inputs=features, hidden=hidden, opponent_rows=opponent_rows
            )
            if not reuse:
                evidence = {
                    name: value
                    for name, value in evidence.items()
                    if name not in ("belief_hidden", "opponent_yaku_hidden")
                }
            outputs = layer(
                inputs=features,
                hidden=hidden,
                opponent_rows=opponent_rows,
                training=True,
                evidence=evidence,
            )
            value = tf.add_n(
                [
                    tf.reduce_sum(tf.square(outputs[name]))
                    for name in beliefs.BELIEF_HEADS + beliefs.COMPLETION_HEADS
                ]
            )
        variables = [hidden, opponent_rows, *layer.trainable_variables]
        gradients = tape.gradient(value, variables)
        return outputs, gradients

    reference, reference_gradients = evaluate(False)
    actual, actual_gradients = evaluate(True)
    for name in beliefs.BELIEF_HEADS + beliefs.COMPLETION_HEADS:
        numpy.testing.assert_allclose(
            actual[name], reference[name], rtol=2e-5, atol=2e-5
        )
    for actual, reference in zip(actual_gradients, reference_gradients):
        assert (actual is None) == (reference is None)
        if reference is not None:
            numpy.testing.assert_allclose(
                tf.convert_to_tensor(actual),
                tf.convert_to_tensor(reference),
                rtol=3e-4,
                atol=3e-4,
            )
