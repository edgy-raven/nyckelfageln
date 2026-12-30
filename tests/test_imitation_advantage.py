"""Policy-V weighting uses joint legal actions and detached advantages."""

import numpy
import pytest
import tensorflow as tf

from training import imitation


def test_policy_expectation_maps_heads_and_detaches_and_checks_coverage():
    # Two supported actions per phase; response's last action is daiminkan.
    local = [(0, 1), (0, 37), (0, 149), (0, 4), (0, 1)]
    global_ids = [(0, 1), (37, 74), (111, 264), (260, 264), (111, 260)]
    logits = numpy.full((5, 150), -1e9, numpy.float32)
    values = numpy.zeros((5, 295), numpy.float32)
    available = numpy.zeros((5, 295), bool)
    chosen = []
    for row, (head, candidates) in enumerate(zip(local, global_ids)):
        logits[row, list(head)] = numpy.log([0.25, 0.75])
        values[row, list(candidates)] = [1.0, 3.0]
        available[row, list(candidates)] = True
        chosen.append(candidates[0])
    current = tf.Variable(logits)
    q = tf.Variable(values)
    features = {
        "decision_phase": tf.constant([0, 3, 1, 2, 4]),
        "trigger_tile_id": tf.constant([3] * 5),
    }
    with tf.GradientTape(persistent=True) as tape:
        gaps, supported = imitation.policy_advantages(
            features=features,
            current=current,
            values=q,
            available=tf.constant(available),
            chosen=tf.constant(chosen),
        )
        total = tf.reduce_sum(gaps)
    numpy.testing.assert_allclose(gaps, [-1.5] * 5, atol=1e-6)
    assert numpy.all(supported)
    assert tape.gradient(total, current) is None
    assert tape.gradient(total, q) is None
    shifted, _ = imitation.policy_advantages(
        features=features,
        current=current,
        values=q + 100,
        available=tf.constant(available),
        chosen=tf.constant(chosen),
    )
    numpy.testing.assert_allclose(shifted, gaps, atol=2e-5)
    available[4, 260] = False
    missing, supported = imitation.policy_advantages(
        features=features,
        current=current,
        values=q,
        available=tf.constant(available),
        chosen=tf.constant(chosen),
    )
    assert not supported[4] and missing[4] == 0
    numpy.testing.assert_allclose(missing[:4], gaps[:4])


@pytest.mark.parametrize("gather_size", [None, 8])
def test_negative_gaps_decay_and_nonnegative_gaps_have_equal_weight(
    gather_size,
):
    gaps = tf.constant([-0.025, -0.005, 0.0, 0.06, 0.07, 2.0])
    weights, stats = imitation.imitation_weights(
        gaps, tf.constant([True] * 5 + [False]), gather_size=gather_size
    )
    raw = numpy.exp([-5, -1, 0, 0, 0])
    numpy.testing.assert_allclose(weights[:5], raw / raw.mean(), rtol=1e-5)
    assert weights[5] == 0
    assert float(stats["imitation_beta"]) == pytest.approx(0.005)
    fraction = raw.sum() ** 2 / (len(raw) * (raw @ raw))
    assert float(stats["hinge_ess_fraction"]) == pytest.approx(fraction)


def test_all_negative_gaps_remain_finite_after_normalization():
    weights, stats = imitation.imitation_weights(
        tf.constant([-2.0, -1.0]), tf.constant([True, True])
    )
    numpy.testing.assert_allclose(weights, [0, 2], atol=1e-6)
    assert stats["hinge_ess_fraction"] == 0.5


def test_empty_weight_batch_has_zero_ess():
    weights, stats = imitation.imitation_weights(
        tf.zeros(3), tf.zeros(3, tf.bool)
    )
    assert not numpy.any(weights)
    assert stats["hinge_ess_fraction"] == 0
    assert float(stats["imitation_beta"]) == pytest.approx(0.005)


def test_nonfinite_gap_is_rejected():
    with pytest.raises(
        tf.errors.InvalidArgumentError, match="Non-finite Q gap"
    ):
        imitation.imitation_weights(
            tf.constant([numpy.nan]), tf.constant([True])
        )


def test_frozen_gain_moves_live_policy_even_at_zero_initial_gain():
    features = {
        "decision_phase": tf.constant([0, 0]),
        "trigger_tile_id": tf.constant([3, 3]),
    }
    logits = tf.Variable([[0.0, 0.0] + [-1e9] * 148] * 2)
    q = tf.Variable([[1.0, 3.0] + [0.0] * 293] * 2)
    with tf.GradientTape(persistent=True) as tape:
        actions, covered = imitation.policy_advantages(
            features=features,
            current=logits,
            values=q,
            available=tf.constant(
                [[True, True] + [False] * 293, [True] + [False] * 294]
            ),
            chosen=tf.constant([0, 0]),
            all_actions=True,
        )
        gain = imitation.policy_gain(features, logits, actions)
        loss = -tf.reduce_sum(gain)
    numpy.testing.assert_array_equal(covered, [True, False])
    numpy.testing.assert_allclose(gain, [0.0, 0.0])
    numpy.testing.assert_allclose(
        tape.gradient(loss, logits)[:, :2], [[0.5, -0.5], [0.0, 0.0]]
    )
    assert tape.gradient(loss, q) is None
