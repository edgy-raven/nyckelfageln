"""MMD loss matches its analytic optimum and detaches value targets."""

import numpy
import tensorflow as tf

from training.corrections import trainer


def test_mmd_has_the_closed_form_optimum_and_detached_value_targets():
    features = {
        "decision_phase": tf.constant([0, 0, 0]),
        "trigger_tile_id": tf.constant([0, 0, 0]),
    }
    values = tf.Variable([[0.0, 0.2], [0.2, 0.0], [0.0, 1000.0]])
    mirror = tf.Variable(tf.math.log([[0.4, 0.6]] * 3))
    magnet = tf.Variable(tf.math.log([[0.8, 0.2]] * 3))
    # Exact statewise optimum of -E[Q] + .3 KL(p||old) + .3 KL(p||magnet).
    logits = tf.Variable(
        tf.concat(
            [
                (values[:2] + 0.3 * mirror[:2] + 0.3 * magnet[:2]) / 0.6,
                tf.zeros([1, 2]),
            ],
            axis=0,
        )
    )
    with tf.GradientTape(persistent=True) as tape:
        metrics = trainer.mmd_terms(
            features=features,
            current=tf.pad(
                tf.nn.log_softmax(logits),
                [[0, 0], [0, 148]],
                constant_values=-1e9,
            ),
            mirror=tf.pad(mirror, [[0, 0], [0, 148]], constant_values=-1e9),
            magnet=tf.pad(magnet, [[0, 0], [0, 148]], constant_values=-1e9),
            values=tf.pad(values, [[0, 0], [0, 293]]),
            valid=tf.constant([True, True, False]),
        )
    numpy.testing.assert_allclose(
        tape.gradient(metrics["mmd_loss"], logits), 0, atol=1e-7
    )
    for reference in (values, mirror, magnet):
        assert tape.gradient(metrics["mmd_loss"], reference) is None
