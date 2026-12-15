"""Scalar readout folding preserves policy, gradients and checkpoints."""

import numpy
import tensorflow as tf

from model import actions, network
from training import self_play


def test_folded_readout_preserves_policy_gradients_and_weights(tmp_path):
    tf.keras.utils.set_random_seed(2253101)
    features = self_play.initial_features(2253101)
    model = network.JointPolicyPayment()
    model.actor(features, training=False)
    capacity = model.actor.policy.get_layer("study_capacity")
    readout = model.actor.policy.get_layer("final_scores")
    capacity.output_layer.kernel.assign(
        tf.random.normal(capacity.output_layer.kernel.shape, stddev=0.02)
    )
    values = tf.random.normal((73, 512))
    upstream = tf.random.normal((73, 1))
    variables = [
        values,
        *capacity.trainable_variables,
        *readout.trainable_variables,
    ]

    def evaluate(folded):
        with tf.GradientTape() as tape:
            tape.watch(values)
            result = (
                capacity.scalar_score(values, readout)
                if folded
                else readout(capacity(values))
            )
            loss = tf.reduce_sum(result * upstream)
        return result, tape.gradient(loss, variables)

    expected, gradients = evaluate(False)
    actual, folded_gradients = evaluate(True)
    numpy.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
    for actual, expected in zip(folded_gradients, gradients):
        numpy.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
    scorer_variables = [
        *capacity.trainable_variables,
        *readout.trainable_variables,
    ]

    def policy():
        with tf.GradientTape() as tape:
            outputs = model.actor(features, training=False)
            loss = tf.reduce_sum(outputs["discard_policy_logits"])
        return outputs, tape.gradient(loss, scorer_variables)

    before, policy_gradients = policy()
    weights = [v.numpy().copy() for v in model.weights]
    model.built = True
    model.save_weights(tmp_path / "before.weights.h5")
    model.actor.fold_candidate_readout(lambda operation: tf.function(operation))
    after, folded_policy_gradients = policy()
    for name in actions.TRAIN_POLICY_HEADS:
        numpy.testing.assert_allclose(
            after[name], before[name], rtol=2e-4, atol=2e-5
        )
    for actual, expected in zip(folded_policy_gradients, policy_gradients):
        numpy.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
    model.save_weights(tmp_path / "after.weights.h5")
    model.load_weights(tmp_path / "before.weights.h5")
    model.load_weights(tmp_path / "after.weights.h5")
    for value, expected in zip(model.weights, weights):
        numpy.testing.assert_array_equal(value, expected)
    restored = network.JointPolicyPayment()
    restored.actor(features, training=False)
    restored.built = True
    restored.load_weights(tmp_path / "after.weights.h5")
    restored_outputs = restored.actor(features, training=False)
    for name in actions.TRAIN_POLICY_HEADS:
        numpy.testing.assert_allclose(
            restored_outputs[name], before[name], rtol=2e-4, atol=2e-5
        )
