"""Critic and beliefs learn shared features; actor objectives stay private."""

import numpy
import tensorflow as tf

from tests import settlement_reference
from training import auxiliary


def test_settlement_and_beliefs_balance_against_q_without_constraints():
    values = tf.Variable([4.0, 2.0, 0.2, 100.0])
    with tf.GradientTape() as tape:
        groups = auxiliary.objective_terms(
            {
                "payment_nll": values[0],
                "conditional_q_mse": values[2],
                "critic_constraint_loss": values[3],
            },
            {"belief": values[1]},
        )
        objective = groups["supervised_loss"]
    numpy.testing.assert_allclose(groups["belief_loss"], 6.0)
    numpy.testing.assert_allclose(
        objective, 6 * auxiliary.BELIEF_WEIGHT + 0.2 * auxiliary.Q_MSE_WEIGHT
    )
    numpy.testing.assert_allclose(
        tape.gradient(objective, values),
        [
            auxiliary.BELIEF_WEIGHT,
            auxiliary.BELIEF_WEIGHT,
            auxiliary.Q_MSE_WEIGHT,
            0,
        ],
    )


def test_q_and_outcome_beliefs_share_attention_but_not_readouts():
    layer, inputs = settlement_reference.critic_example()
    with tf.GradientTape(persistent=True) as tape:
        outputs = layer.distributions(inputs)
        q_loss = tf.reduce_sum(tf.square(outputs["action_q"] - 1.0))
        belief_loss = tf.reduce_sum(outputs["event_logits"])
    variables = [
        layer.q_head.layers[-1].kernel,
        layer.event.kernel,
        layer.total_score.kernel,
        layer.deposit.kernel,
        layer.pao.kernel,
        layer.result_attention.correction.kernel,
        layer.state.kernel,
    ]
    q_gradients = tape.gradient(q_loss, variables)
    belief_gradients = tape.gradient(belief_loss, variables)
    assert all(value is None for value in q_gradients[1:5])
    assert belief_gradients[0] is None
    for gradient in [q_gradients[0], *q_gradients[5:]]:
        assert numpy.isfinite(gradient).all()
        assert tf.linalg.norm(gradient) > 0
    for gradient in [belief_gradients[1], *belief_gradients[5:]]:
        assert numpy.isfinite(gradient).all()
        assert tf.linalg.norm(gradient) > 0
    numpy.testing.assert_allclose(
        outputs["action_q"], layer.action_q(inputs["state"]), atol=1e-6
    )
