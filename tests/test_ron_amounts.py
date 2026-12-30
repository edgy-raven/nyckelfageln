"""Alternative payments supervise severity separately from observed claims."""

import numpy
import tensorflow as tf

from model import critic
from tests import settlement_reference
from training import imitation


def test_only_unplayed_known_cuts_with_nontriple_claims():
    points = numpy.zeros([4, 3, 37], numpy.int32)
    points[:, :, 34] = [8300, -1, 0]
    legal = numpy.zeros_like(points)
    legal[:, :2, 34] = 1
    legal[3, 2, 34] = 1
    batch = dict(
        chosen=tf.constant([1, 34, 111, 3]),
        features=dict(
            honba=tf.ones(4, tf.int16),
            decision_phase=tf.constant([0, 0, 1, 0]),
        ),
        labels=dict(ron_legal=legal, ron_payments=points),
    )
    selected = tf.constant([[0, 34], [1, 34], [2, 146], [3, 34]])
    numpy.testing.assert_array_equal(
        imitation.counterfactual_amounts(batch, selected),
        [[8000, 0, 0], [0, 0, 0], [8000, 0, 0], [0, 0, 0]],
    )


def test_discard_scores_share_immediate_distribution_and_only_fit_amount():
    layer, public = settlement_reference.critic_example()
    state, _, _ = layer.split_state(public["state"])
    _, players = layer.context(state)
    with tf.GradientTape() as tape:
        logits = layer.discard_scores(players, public)
        points = critic.ron_points(public["dealer"])
        known = tf.reduce_max(tf.where(logits > -1e8, points, 0.0), -1)
        nll, weight = imitation.amount_loss(logits, known, public["dealer"])
        loss = tf.reduce_sum(nll)
    gradients = tape.gradient(
        loss, [layer.immediate_score.kernel, layer.boundary_gate.kernel]
    )
    assert tf.linalg.norm(gradients[0]) > 0
    assert gradients[1] is None
    numpy.testing.assert_array_equal(weight, [[1, 1, 1]])
    full = layer.distributions(public)["immediate_score_logits"]
    numpy.testing.assert_allclose(logits, full[:, :3], atol=1e-5)
    nll, weight = imitation.amount_loss(
        logits, tf.zeros_like(known), public["dealer"]
    )
    assert tf.reduce_sum(nll + weight) == 0


def test_joint_ron_severity_counts_honba_once_and_groups_equal_payments():
    public = dict(
        dealer=tf.constant([1]),
        honba=tf.constant([2]),
        pao_payer=tf.fill([1, 4], -1),
    )
    points = critic.ron_points(public["dealer"])
    amounts = tf.constant([[12000, 8000, 8000]])
    match = points == tf.cast(amounts[..., None], tf.float32)
    logits = tf.where(match, 0.0, -1e9)
    loss, _ = imitation.amount_loss(logits, amounts, public["dealer"])
    numpy.testing.assert_allclose(loss, 0.0)
    claims = tf.constant([[0.0, 0.0, 0.5, 0.0, 0.0, 0.0]])
    numpy.testing.assert_allclose(critic.ron_cost(logits, claims, public), 1.03)
    public["pao_payer"] = tf.constant([[-1, 3, -1, -1]])
    numpy.testing.assert_array_equal(critic.ron_cost(logits, claims, public), 0)
