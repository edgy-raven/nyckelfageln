"""Supervised head dropout preserves deterministic policy/value evidence."""

import numpy
import tensorflow as tf

from model import actions, beliefs, export
from training import self_play


def test_supervised_private_dropout_preserves_learned_bias_offsets():
    features = self_play.initial_features(37714)
    model = export.build_network(features)
    names = (*beliefs.BELIEF_HEADS[1:], *beliefs.COMPLETION_HEADS)
    layers = [
        (model.beliefs.private_hidden[name], model.beliefs.heads[name])
        for name in names
    ] + [
        (
            model.actor.policy.get_layer("route_hidden"),
            model.actor.policy.get_layer("route_affinity"),
        )
    ]
    # Calibrating a GELU layer can pair a large hidden bias with a
    # cancelling output bias. The supervised mask acts on input evidence.
    for hidden, readout in layers:
        hidden.kernel.assign(tf.zeros_like(hidden.kernel))
        hidden.bias.assign(tf.fill(hidden.bias.shape, 6.0))
        readout.kernel.assign(
            tf.random.stateless_normal(
                readout.kernel.shape, [17, 43], stddev=0.02
            )
        )
        readout.bias.assign(
            -tf.linalg.matvec(
                readout.kernel, tf.nn.gelu(hidden.bias), transpose_a=True
            )
        )
    clean = model.actor(features, training=False)
    reference = model.supervised_heads(features, clean, training=False)
    state = model.candidate_context(features, clean)
    q = model.critic.action_q(state)
    with tf.GradientTape() as tape:
        supervised = model.supervised_heads(features, clean, training=True)
        terms = []
        for name in (*names, "route_affinity_logits"):
            logits = supervised[name]
            if name == beliefs.BELIEF_HEADS[2]:
                logits = logits * tf.range(37, dtype=tf.float32)
            terms.append(tf.reduce_sum(tf.where(logits > -100.0, logits, 0.0)))
        loss = tf.add_n(terms)
    for name in (*names, "route_affinity_logits", *actions.TRAIN_POLICY_HEADS):
        numpy.testing.assert_array_equal(supervised[name], reference[name])
    for gradient in tape.gradient(
        loss, [hidden.kernel for hidden, _ in layers]
    ):
        assert gradient is not None and bool(
            tf.reduce_all(tf.math.is_finite(gradient))
        )
        assert float(tf.linalg.norm(gradient)) > 0
    after = model.actor(features, training=False)
    numpy.testing.assert_array_equal(
        model.candidate_context(features, after), state
    )
    numpy.testing.assert_array_equal(model.critic.action_q(state), q)
