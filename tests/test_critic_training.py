"""Critic and beliefs learn shared features; actor objectives stay private."""

import numpy
import tensorflow as tf

from tests import settlement_reference
from training import auxiliary


def test_settlement_and_beliefs_balance_against_q():
    values = tf.Variable([4.0, 2.0, 0.2])
    with tf.GradientTape() as tape:
        groups = auxiliary.objective_terms(
            {
                "payment_nll": values[0],
                "conditional_q_mse": values[2],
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
    assert q_gradients[6] is None
    for gradient in [q_gradients[0], q_gradients[5]]:
        assert numpy.isfinite(gradient).all()
        assert tf.linalg.norm(gradient) > 0
    for gradient in [belief_gradients[1], *belief_gradients[5:]]:
        assert numpy.isfinite(gradient).all()
        assert tf.linalg.norm(gradient) > 0
    numpy.testing.assert_allclose(
        outputs["action_q"], layer.action_q(inputs["state"]), atol=1e-6
    )


def test_scaled_collective_preserves_small_contributions(monkeypatch):
    from training import trainer

    class Replica:
        num_replicas_in_sync = 2

        def all_reduce(self, operation, values):
            assert operation == tf.distribute.ReduceOp.SUM
            assert values[0].dtype == tf.float16
            return [value + value for value in values]

    monkeypatch.setattr(tf.distribute, "get_replica_context", Replica)
    monkeypatch.setenv("NYCK_FP16_REDUCE", "1")
    variable = tf.Variable([0.0, 0.0])
    local = tf.constant([0.02, 1e-6])

    class Optimizer:
        def apply_gradients(self, pairs):
            ((gradient, value),) = list(pairs)
            assert value is variable
            assert gradient.dtype == tf.float32
            numpy.testing.assert_allclose(gradient, local * 2, rtol=0.001)

    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(variable * local)
    trainer.apply_gradients(Optimizer(), tape, loss, [variable])
