"""Legal candidate pooling belongs to policy, not predictive supervision."""

import numpy
import tensorflow as tf

from model import actor


def test_pool_symmetry_empty_decisions_and_move_gradients():
    tf.keras.utils.set_random_seed(221122)
    layer = actor.CandidatePool()
    tokens = tf.Variable(tf.random.normal([5, 24]))
    owners = tf.constant([0, 0, 0, 1, 1])
    context = tf.random.normal([3, 768])
    numpy.testing.assert_array_equal(layer([tokens, owners, context]), 0)
    with tf.GradientTape(persistent=True) as tape:
        loss = tf.square(layer([tokens, owners, context])[0, 0] - 2.0)
    assert tape.gradient(loss, tokens) is not None
    optimizer = tf.keras.optimizers.SGD(0.03)
    optimizer.apply_gradients(
        zip(
            tape.gradient(loss, layer.trainable_variables),
            layer.trainable_variables,
            strict=True,
        )
    )
    del tape
    with tf.GradientTape() as tape:
        score = layer([tokens, owners, context])[0, 0]
    assert float(tf.norm(tape.gradient(score, tokens))) > 0
    result = layer([tokens, owners, context])
    assert result.shape == context.shape
    assert result[0, 0] > 0
    numpy.testing.assert_array_equal(result[2], 0)
    changed_context = layer([tokens, owners, -context])
    assert numpy.max(numpy.abs(changed_context[:2] - result[:2])) > 1e-6
    order = [4, 2, 0, 3, 1]
    numpy.testing.assert_allclose(
        layer([tf.gather(tokens, order), tf.gather(owners, order), context]),
        result,
        atol=1e-6,
    )
    numpy.testing.assert_allclose(
        layer(
            [
                tf.concat([tokens, tf.fill([9, 24], 10000.0)], axis=0),
                tf.concat([owners, tf.fill([9], 2)], axis=0),
                context,
            ]
        )[:2],
        result[:2],
        atol=1e-6,
    )
    numpy.testing.assert_array_equal(
        layer([tf.zeros([0, 24]), tf.zeros([0], tf.int32), context]), 0
    )
    clone = tf.keras.layers.deserialize(tf.keras.layers.serialize(layer))
    clone([tokens, owners, context])
    clone.set_weights(layer.get_weights())
    numpy.testing.assert_array_equal(clone([tokens, owners, context]), result)
