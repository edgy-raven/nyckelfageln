"""Expanded-settlement payoff oracle for the chunked critic implementation."""

import tensorflow as tf

from model import critic, joint_settlement, losses, payment_scoring


def complete_mean(values, valid):
    """Require every supplied target to be represented before averaging."""
    tf.debugging.assert_equal(valid, tf.ones_like(valid))
    return losses.mean_valid(values, valid)


def projected_st3(outputs, inputs):
    """Fixed continuation retains each draw's distinct dealer-repeat state."""
    return joint_settlement.expectation(
        outputs["joint_probability"],
        joint_settlement.continuation_forecast(
            scores=outputs["joint_scores"],
            ranks=outputs["joint_ranks"],
            support=outputs["joint_support"],
            dealer=inputs["dealer"],
            hand_number=inputs["hand_number"],
            pot=inputs["pot"],
            deposit_count=tf.reduce_sum(
                tf.constant(joint_settlement.DEPOSITS), -1
            )[None, None],
        )[0],
    )


def expanded_terms(labels, outputs, mean=losses.mean_valid):
    """Exact observed-payment likelihood over expanded settlement support.

    Responsibility and joint nagashi allocations share the scored law.
    Unknown monetary amounts are marginalized over compatible transfers.
    """
    same_transfer = tf.reduce_all(
        (
            outputs["joint_classes"]
            == tf.cast(labels["payment"][:, None, :36], tf.int64)
        )
        | (
            (labels["payment"][:, None, :36] < 0)
            & (outputs["joint_classes"] != 1)
        ),
        -1,
    )
    kind = outputs["joint_support"][:, :, 1]
    readiness = tf.reduce_sum(
        tf.cast(labels["round_end_tenpai"], tf.int64)
        * tf.bitwise.left_shift(
            tf.ones(4, tf.int64), tf.range(4, dtype=tf.int64)
        ),
        -1,
    )
    repeat = tf.gather(
        labels["round_end_tenpai"],
        outputs["joint_support"][:, 0, 0],
        axis=1,
        batch_dims=1,
    )
    same_transfer &= kind == tf.cast(
        labels["round_end_kind"][:, None], tf.int64
    )
    same_transfer &= (kind != 0) | (
        tf.gather(
            tf.constant([event[1] for event in joint_settlement.EVENTS]),
            outputs["joint_support"][:, :, 5],
        )
        == tf.cast(labels["round_end_source"][:, None], tf.int32)
    )
    same_transfer &= (kind != 2) | (
        outputs["joint_support"][:, :, 3] == readiness[:, None]
    )
    same_transfer &= (kind != 4) | (
        outputs["joint_support"][:, :, 3] == tf.cast(repeat[:, None], tf.int64)
    )
    actual_bank = tf.gather(
        joint_settlement.payment_values(labels),
        labels["payment"][:, 36:],
        axis=1,
        batch_dims=1,
    )
    matches = same_transfer[:, :, None] & tf.reduce_all(
        outputs["joint_bank"] == actual_bank[:, None, None], -1
    )
    matches &= outputs["joint_probability"] > 0
    supported = tf.reduce_any(matches, axis=(1, 2))
    log_likelihood = tf.reduce_logsumexp(
        tf.where(
            matches,
            tf.math.log(tf.maximum(outputs["joint_probability"], 1e-30)),
            -1e30,
        ),
        axis=(1, 2),
    )
    return {"payment_nll": mean(-log_likelihood, supported)}


def inputs():
    return {
        "dealer": tf.constant([0]),
        "score_probability": tf.ones((1, 24, len(payment_scoring.SCORES)))
        / len(payment_scoring.SCORES),
        "event_logits": tf.zeros((1, len(joint_settlement.EVENTS))),
        "pao_logits": tf.zeros((1, 16, 4)),
        "pao_payer": tf.fill((1, 4), -1),
        "pao_trigger": tf.zeros((1, 4), tf.bool),
        "nagashi_allowed": tf.ones((1, 4), tf.bool),
        "ending_draw_kind": tf.zeros(1, tf.int32),
        "ending_tenpai": tf.fill((1, 4), -1),
        "ending_safe": tf.zeros((1, 3), tf.bool),
        "deposit_required": tf.constant([[False] * 4]),
        "riichi_required": tf.zeros((1, 4), tf.bool),
        "tenpai_required": tf.zeros((1, 4), tf.bool),
        "action_tile": tf.fill((1,), 37),
        "pot": tf.constant([14000.0]),
        "honba": tf.constant([2.0]),
        "scores": tf.constant([[24000.0, 24000, 19000, 19000]]),
        "first_dealer": tf.constant([2]),
        "hand_number": tf.constant([7]),
        "deposit_allowed": tf.constant([[True, True, False, True]]),
        "deposit_logits": tf.zeros((1, len(joint_settlement.EVENTS), 16)),
    }


def critic_example():
    public = inputs()
    state = tf.concat(
        [
            tf.fill((1, 12), 0.25),
            tf.fill((1, 408), 0.5),
            tf.fill((1, 111), 0.2),
            tf.ones((1, 60)),
            tf.zeros((1, critic.PREDICTED_TAIL_WIDTH)),
            tf.ones((1, 32)),
            tf.ones((1, 512)),
            tf.zeros((1, 3)),
            tf.constant([[1.0, 1.0] + [0.0] * 59]),
        ],
        -1,
    )
    public.update(
        state=state,
        opened=tf.zeros((1, 4), tf.bool),
        public_fu=tf.zeros((1, 4), tf.int32),
        public_bonus=tf.zeros((1, 4), tf.int32),
        yakuman_allowed=tf.ones((1, 4), tf.bool),
        immediate_event_legal=tf.ones((1, 60), tf.bool),
        resolved_deposits=tf.zeros((1, 4), tf.bool),
        immediate_bank_legal=tf.broadcast_to(
            tf.range(16)[None, None] == 0, [1, 60, 16]
        ),
        scores=tf.fill((1, 4), 25000.0),
        pot=tf.zeros(1),
        honba=tf.zeros(1),
    )
    layer = critic.PaymentCritic(
        belief_offset=0,
        player_width=8,
        engineered_width=0,
    )
    layer.distributions(public)
    return layer, public
