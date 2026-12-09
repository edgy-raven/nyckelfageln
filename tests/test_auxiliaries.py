"""Direct route and ron supervision stays separate from policy gradients."""

import numpy
import tensorflow as tf

from model import candidate_predictions


def test_candidate_labels_have_equal_weight_across_valid_decisions():
    # Two candidates from the first decision, one from the second, and
    # one from a padded decision. The second candidate has three labels.
    selected = tf.constant([[0, 0], [0, 1], [1, 0], [2, 0]])
    logits = tf.Variable(tf.zeros((4, 3)))
    features = {
        "discard_candidate_hand": tf.scatter_nd([[0, 1]], [1], (3, 37)),
        "kan_candidate_hand": tf.zeros((3, 34), tf.int32),
        "decision_phase": tf.zeros(3, tf.int32),
    }
    labels = {
        "candidate_yaku_affinity": tf.broadcast_to(
            [[[1, -1, -1], [1, 0, 1]]], (3, 2, 3)
        ),
        "ron_legal": tf.tensor_scatter_nd_update(
            tf.broadcast_to([[[1], [-1], [-1]]], (3, 3, 37)),
            [[0, 1, 1], [0, 2, 1]],
            [0, 1],
        ),
    }
    outputs = {
        "selected": selected,
        "structure": selected[:, 1:],
        "route_affinity_logits": logits,
        "candidate_ron_logits": logits,
    }
    with tf.GradientTape(persistent=True) as tape:
        terms = candidate_predictions.loss_terms(
            features=features,
            labels=labels,
            outputs=outputs,
            valid=tf.constant([True, True, False]),
        )
    for value in terms.values():
        numpy.testing.assert_allclose(value, numpy.log(2))
        numpy.testing.assert_allclose(
            tape.gradient(value, logits),
            [[-0.1, 0, 0], [-0.1, 0.1, -0.1], [-0.1, 0, 0], [0, 0, 0]],
        )


def test_ron_risk_factors_wait_and_eligibility_and_masks_safe_discards():
    # Red/regular five and dama/riichi query the same tile-wise posterior.
    # Opponent two discarded it. A response pass or kan offers no discard.
    wait = tf.Variable(tf.zeros((4, 3, 34)))
    eligibility = tf.Variable(tf.zeros((4, 3, 34)))
    inputs = {
        "decision_phase": tf.constant([0, 3, 1, 2]),
        "known_unavailable_counts": tf.zeros((4, 34), tf.int8),
        "meld_tiles": tf.fill((4, 4, 4, 4), tf.constant(37, tf.int8)),
        "genbutsu_to_seat": tf.scatter_nd(
            [[0, 2, 4], [1, 2, 4]], [1, 1], (4, 4, 34)
        ),
    }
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
