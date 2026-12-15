"""Policy-V weighting uses joint legal actions and detached advantages."""

import numpy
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
