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


def test_eligibility_supervision_uses_actual_waits_and_discard_codes():
    # The first discard is a red five. A pon child offers a different tile.
    selected = tf.constant(
        [[0, 34], [1, 112 + 37 + 7], [2, 41], [3, 5], [4, 111]]
    )
    features = {"decision_phase": tf.constant([0, 1, 3, 0, 1])}
    legal = numpy.full((5, 3, 37), -1, numpy.int8)
    legal[0, :, 34] = [1, 0, 0]
    legal[1, :, 7] = [0, -1, 1]
    legal[2, :, 4] = [1, 1, 1]
    legal[3, :, 5] = [0, 0, 0]
    legal[4, :, 3] = [1, 0, 0]
    improving = numpy.ones((5, 3, 34), numpy.int8)
    improving[0, 2, 4] = 0
    improving[3, 1, 5] = -1
    distance = numpy.zeros((5, 3), numpy.int8)
    distance[1, 2] = 1
    distance[3, 2] = -1
    labels = dict(
        ron_legal=legal, opponent_ukeire=improving, opponent_shanten=distance
    )
    raw = tf.Variable(tf.zeros((5, 3, 34)))
    joint = tf.Variable(tf.scatter_nd([[3, 0]], [-1e4], (5, 3)))
    outputs = dict(
        selected=selected,
        structure=tf.constant([[34], [7], [4], [5], [3]]),
        ron_eligibility_logits=raw,
        candidate_ron_logits=joint,
    )
    with tf.GradientTape() as tape:
        terms = candidate_predictions.ron_terms(features, labels, outputs)
        loss = tf.add_n(list(terms.values()))
    gradient, diagnostic = tape.gradient(loss, [raw, joint])
    assert diagnostic is None
    numpy.testing.assert_allclose(
        gradient,
        tf.scatter_nd(
            [[0, 0, 4], [0, 1, 4], [1, 0, 7]],
            [-1 / 24, 1 / 24, 1 / 16],
            (5, 3, 34),
        ),
    )
    numpy.testing.assert_allclose(
        terms["ron_eligibility_loss"], numpy.log(2) * (2 / 3 + 1 / 2) / 4
    )
    numpy.testing.assert_allclose(
        terms["candidate_ron_loss"], numpy.log(2) * (3 + 2 / 3) / 4
    )
    labels["opponent_shanten"] = tf.ones((5, 3), tf.int8)
    assert (
        candidate_predictions.ron_terms(features, labels, outputs)[
            "ron_eligibility_loss"
        ]
        == 0
    )
