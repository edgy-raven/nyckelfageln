"""Critic and beliefs learn shared features; actor objectives stay private."""

import numpy
import tensorflow as tf

from model import critic
from tests import settlement_reference


def test_q_and_outcome_beliefs_share_attention_but_not_readouts():
    inputs = settlement_reference.inputs()
    inputs.update(
        state=tf.concat(
            [
                tf.fill((1, 12), 0.25),
                tf.fill((1, 408), 0.5),
                tf.fill((1, 555), 0.2),
                tf.ones((1, 60)),
                tf.zeros((1, critic.PREDICTED_TAIL_WIDTH)),
                tf.ones((1, 32)),
            ],
            -1,
        ),
        opened=tf.zeros((1, 4), tf.bool),
        public_fu=tf.zeros((1, 4), tf.int32),
        public_bonus=tf.zeros((1, 4), tf.int32),
        yakuman_allowed=tf.ones((1, 4), tf.bool),
    )
    layer = critic.PaymentCritic(
        engineered_width=0, belief_offset=0, player_width=8
    )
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
