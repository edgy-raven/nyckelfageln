"""Direct route and ron supervision stays separate from policy gradients."""

import numpy
import tensorflow as tf

from log_dataset import _native_collection
from model import candidate_predictions, losses


def test_partial_route_labels_keep_equal_decision_weight():
    # Decision 0 has one known and one unknown candidate; decision 1 has
    # one known candidate; decision 2 is wholly unknown and must not dilute.
    loss_values = tf.Variable(
        [[1.0, 1.0, 1.0], [9.0, 9.0, 9.0], [3.0, 3.0, 3.0], [7.0, 7.0, 7.0]]
    )
    valid = tf.constant([[True] * 3, [False] * 3, [True] * 3, [False] * 3])
    rows = tf.constant([0, 0, 1, 2])
    with tf.GradientTape() as tape:
        loss = losses.candidate_mean(loss_values, valid, rows)
    numpy.testing.assert_allclose(loss, 2)
    numpy.testing.assert_allclose(
        tf.reduce_sum(tape.gradient(loss, loss_values), axis=-1),
        [0.5, 0, 0.5, 0],
    )
    # Duplicating a known candidate changes neither the decision's weight
    # nor the mean.
    duplicated = tf.constant([0, 0, 1, 2, 3])
    numpy.testing.assert_allclose(
        losses.candidate_mean(
            tf.gather(loss_values, duplicated),
            tf.gather(valid, duplicated),
            tf.gather(rows, duplicated),
        ),
        2,
    )
    assert losses.candidate_mean(loss_values, tf.zeros_like(valid), rows) == 0


def test_ron_risk_factors_wait_and_eligibility_and_masks_safe_discards():
    # Red/regular five and dama/riichi query the same tile-wise posterior.
    # Opponent two discarded it. A response pass or kan offers no discard.
    wait = tf.Variable(tf.zeros((4, 3, 34)))
    eligibility = tf.Variable(tf.zeros((4, 3, 34)))
    inputs = {
        name: tf.zeros([4, *spec["shape"]], spec["dtype"])
        for name, spec in _native_collection.INPUTS.items()
    }
    inputs.update(
        {
            "decision_phase": tf.constant([0, 3, 1, 2]),
            "known_unavailable_counts": tf.zeros((4, 34), tf.int8),
            "meld_tiles": tf.fill((4, 4, 4, 4), tf.constant(37, tf.int8)),
            "genbutsu_to_seat": tf.scatter_nd(
                [[0, 2, 4], [1, 2, 4]], [1, 1], (4, 4, 34)
            ),
        }
    )
    selected = tf.constant(
        [[0, 4], [0, 34], [1, 41], [1, 78], [2, 111], [3, 261]]
    )
    with tf.GradientTape() as tape:
        logits = candidate_predictions.RonRisk()(
            [eligibility, wait, inputs, selected]
        )
        probability = tf.sigmoid(logits)
        total = tf.reduce_sum(probability)
    numpy.testing.assert_allclose(
        probability, [[0.25, 0, 0.25]] * 4 + [[0, 0, 0]] * 2, atol=1e-7
    )
    eligibility_grad, wait_grad = tape.gradient(total, [eligibility, wait])
    numpy.testing.assert_allclose(
        eligibility_grad,
        tf.scatter_nd(
            [[0, 0, 4], [0, 2, 4], [1, 0, 4], [1, 2, 4]],
            [0.25] * 4,
            (4, 3, 34),
        ),
        atol=1e-7,
    )
    assert wait_grad is None
