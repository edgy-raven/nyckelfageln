"""Conditional marginals and moments retain their distributional meaning."""

import numpy
import tensorflow as tf

from model import beliefs, critic


def test_moments_combine_conditional_probabilities_and_expected_counts():
    probability = tf.Variable(
        tf.concat(
            [
                tf.reshape(tf.tile([[1.0, 0.0, 0.0, 0.0]], [3, 1]), [1, 12]),
                tf.reshape(
                    tf.concat(
                        [tf.zeros((1, 3, 1, 34)), tf.ones((1, 3, 3, 34))], 2
                    ),
                    [1, 408],
                ),
                tf.fill((1, 111), 0.5),
            ],
            -1,
        )
    )
    layer = critic.BeliefContext(384)
    with tf.GradientTape() as tape:
        features = layer.moments(probability)
        total = tf.reduce_sum(features)
    shanten, wait, improve, mean, entropy = tf.split(
        features, [4, 34, 34, 37, 1], -1
    )
    numpy.testing.assert_array_equal(shanten, [[[1, 0, 0, 0]] * 3])
    numpy.testing.assert_array_equal(wait, 0)
    numpy.testing.assert_array_equal(improve, 0)
    numpy.testing.assert_array_equal(mean, 0.5)
    numpy.testing.assert_array_equal(entropy, 0)
    assert numpy.isfinite(tape.gradient(total, probability)).all()
    probability.assign(
        tf.concat(
            [
                tf.fill((1, 12), 0.25),
                probability[:, 12:420],
                tf.fill((1, 111), 0.2),
            ],
            -1,
        )
    )
    _, wait, improve, mean, entropy = tf.split(
        layer.moments(probability), [4, 34, 34, 37, 1], -1
    )
    numpy.testing.assert_array_equal(wait, 0)
    numpy.testing.assert_allclose(improve, 0.75)
    numpy.testing.assert_allclose(mean, 0.2)
    numpy.testing.assert_allclose(entropy, 1)


def test_shanten_readout_shares_weights_across_opponents():

    features = {
        "meld_tiles": tf.fill((2, 4, 4, 4), tf.constant(37, tf.int8)),
        "dealer_relative_seat": tf.zeros(2, tf.int8),
        "riichi_state": tf.constant([[0, 0, 0, 2]] * 2, tf.int8),
        "opponent_discard_count": tf.constant([[0, 3, 3, 8]] * 2, tf.int8),
        "live_wall_count": tf.constant([50, 20], tf.int8),
        "last_tedashi_tile_id": tf.constant([[37, 4, 4, 27]] * 2, tf.int8),
    }
    hidden = tf.random.stateless_normal((2, 512), [7, 8])
    opponent_rows = tf.zeros((2, 3, 256))
    layer = beliefs.OpponentShanten()
    numpy.testing.assert_array_equal(
        layer([hidden, features, opponent_rows]), 0
    )
    optimizer = tf.keras.optimizers.SGD(0.1)
    for _ in range(2):
        with tf.GradientTape() as tape:
            logits = layer([hidden, features, opponent_rows])
            loss = tf.reduce_mean(
                tf.nn.sparse_softmax_cross_entropy_with_logits(
                    labels=[[1, 1, 0], [1, 1, 0]], logits=logits
                )
            )
        gradients = tape.gradient(loss, layer.trainable_variables)
        optimizer.apply_gradients(zip(gradients, layer.trainable_variables))
    assert all(numpy.isfinite(value).all() for value in gradients)
    assert all(numpy.any(value) for value in gradients)
    logits = layer([hidden, features, opponent_rows]).numpy()
    numpy.testing.assert_array_equal(logits[:, 0], logits[:, 1])
    assert not numpy.array_equal(logits[:, 0], logits[:, 2])

    # Identical coarse observations can still have different river histories.
    changed = tf.tensor_scatter_nd_update(opponent_rows, [[0, 1, 0]], [1.0])
    different = layer([hidden, features, changed]).numpy()
    numpy.testing.assert_array_equal(different[:, 0], logits[:, 0])
    assert not numpy.array_equal(different[0, 0], different[0, 1])


def test_critic_moment_residual_starts_inert_under_mixed_global_policy():
    previous = tf.keras.mixed_precision.global_policy()
    tf.keras.mixed_precision.set_global_policy("mixed_bfloat16")
    try:
        model = critic.PaymentCritic(
            engineered_width=0,
            belief_offset=384,
            player_width=465,
        )
    finally:
        tf.keras.mixed_precision.set_global_policy(previous)
    state = tf.Variable(
        tf.concat(
            [
                tf.random.stateless_normal((2, 384), [8, 1]),
                tf.fill((2, 12), 0.25),
                tf.fill((2, 408), 0.5),
                tf.fill((2, 111), 0.2),
                tf.random.stateless_normal(
                    (2, 4356 + 512 - 384 - critic.BELIEF_WIDTH), [8, 2]
                ),
            ],
            -1,
        )
    )
    hidden, players = model.context(state)
    assert hidden.dtype == players.dtype == tf.float32
    assert len(model.refinement) == 2
    assert model.refinement[0].layers[1].units == 1920
    for layer in model.refinement:
        assert layer.compute_dtype == "float32"
        numpy.testing.assert_array_equal(layer(hidden), 0)
    base = model.state(state[:, : -512 - 4 * model.player_width])
    numpy.testing.assert_array_equal(hidden, base)
    assert model.self_player.compute_dtype == "float32"
    assert model.opponent_players.compute_dtype == "float32"
    assert model.event_context.compute_dtype == "float32"
    numpy.testing.assert_array_equal(
        model.belief_context([state, players[:, 1:]]), 0
    )
    model.belief_context.projection.kernel.assign(
        tf.random.stateless_normal(
            model.belief_context.projection.kernel.shape, [8, 3]
        )
        * 0.01
    )
    updated_hidden, updated_players = model.context(state)
    numpy.testing.assert_array_equal(updated_hidden, hidden)
    numpy.testing.assert_array_equal(updated_players[:, 0], players[:, 0])
    assert numpy.any(updated_players[:, 1:] != players[:, 1:])
    with tf.GradientTape() as tape:
        total = tf.reduce_sum(
            model.event_logits(
                tf.concat([state, tf.zeros((2, 3)), tf.ones((2, 61))], -1)
            )
        )
    gradient = tape.gradient(total, state)
    assert numpy.isfinite(gradient).all()
    assert numpy.any(gradient[:, 384 : 384 + critic.BELIEF_WIDTH])


def test_structural_wait_and_ukeire_loss_use_conditional_probabilities():

    outputs = {
        "opponent_shanten_logits": tf.constant(
            [
                [
                    [10000.0, -10000.0, -10000.0, -10000.0],
                    [-10000.0, 0.0, 1.0, 2.0],
                    [1.0, 2.0, 3.0, 4.0],
                ]
            ]
        ),
        "opponent_ukeire_by_shanten_logits": tf.random.stateless_normal(
            (1, 3, 4, 34), [91, 17]
        ),
    }
    outputs["opponent_wait_logits"] = beliefs.StructuralWait()(outputs)
    joint = tf.nn.softmax(outputs["opponent_shanten_logits"])[
        ..., None
    ] * tf.nn.sigmoid(outputs["opponent_ukeire_by_shanten_logits"])
    numpy.testing.assert_allclose(
        tf.nn.sigmoid(outputs["opponent_wait_logits"]),
        joint[..., 0, :],
        atol=1e-7,
    )
    labels = {
        "opponent_shanten": tf.constant([[0, 2, 3]]),
        "opponent_ukeire": tf.cast(
            tf.random.stateless_uniform((1, 3, 34), [91, 18]) > 0.5,
            tf.float32,
        ),
    }
    conditional_loss = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=labels["opponent_ukeire"],
        logits=tf.gather(
            outputs["opponent_ukeire_by_shanten_logits"],
            labels["opponent_shanten"],
            axis=2,
            batch_dims=2,
        ),
    )
    numpy.testing.assert_allclose(
        beliefs.ukeire_loss(labels, outputs),
        (
            beliefs.TENPAI_UKEIRE_WEIGHT
            * tf.reduce_mean(conditional_loss[:, :1])
            + tf.reduce_mean(conditional_loss[:, 1:])
        )
        / (beliefs.TENPAI_UKEIRE_WEIGHT + 1),
        atol=1e-7,
    )


def test_ukeire_updates_only_known_tiles_at_observed_shanten():
    logits = tf.Variable(tf.zeros((1, 3, 4, 2)))
    shanten = tf.Variable(tf.zeros((1, 3, 4)))
    labels = dict(
        opponent_shanten=tf.constant([[0, 2, -1]]),
        opponent_ukeire=tf.constant([[[1, 0], [1, -1], [1, 0]]]),
    )
    outputs = dict(
        opponent_shanten_logits=shanten,
        opponent_ukeire_by_shanten_logits=logits,
    )
    with tf.GradientTape() as tape:
        loss = beliefs.ukeire_loss(labels, outputs)
    distance, tiles = tape.gradient(loss, (shanten, logits))
    assert distance is None
    expected = numpy.zeros(logits.shape)
    expected[0, 0, 0] = [-0.225, 0.225]
    expected[0, 1, 2, 0] = -0.05
    numpy.testing.assert_allclose(tiles, expected)
    labels["opponent_shanten"] = tf.fill((1, 3), -1)
    assert beliefs.ukeire_loss(labels, outputs) == 0


def test_tenpai_preserves_posterior_and_calibrates_only_waits():
    layer = beliefs.Tenpai()
    residual = beliefs.WaitResidual()
    hidden = tf.random.stateless_normal((1, 759), [3, 8])
    numpy.testing.assert_array_equal(residual(hidden), 0.0)
    tiles = tf.random.stateless_normal((1, 3, 34, 128), [9, 2])
    distances = tf.Variable(tf.random.stateless_normal((1, 3, 4), [1, 3]))
    waits = tf.random.stateless_normal((1, 3, 4, 34), [7, 3]) - 3
    with tf.GradientTape() as tape:
        logits, conditional, counts, _ = layer(
            distances, waits, tiles, residual(hidden)
        )
        ready = -tf.reduce_sum(tf.nn.log_softmax(logits)[..., 0])
    gradient = tape.gradient(ready, distances)
    numpy.testing.assert_allclose(gradient[..., 1:], 0, atol=1e-6)
    numpy.testing.assert_allclose(
        tf.nn.softmax(logits), tf.nn.softmax(distances), atol=1e-6
    )
    numpy.testing.assert_array_equal(conditional[..., 1:, :], waits[..., 1:, :])
    layer.kernel.assign(tf.random.stateless_normal(layer.kernel.shape, [3, 5]))
    with tf.GradientTape() as tape:
        _, conditional, counts, _ = layer(
            distances, waits, tiles, residual(hidden)
        )
        p = tf.sigmoid(conditional[..., 0, :])
        loss = tf.reduce_sum(p[..., :5])
    g, update = tape.gradient(loss, [layer.kernel, residual.output_kernel])
    assert numpy.isfinite(g).all()
    assert 0 < float(tf.linalg.norm(update)) < numpy.inf
    residual.output_kernel.assign_sub(0.001 * update)
    _, changed, fixed, _ = layer(distances, waits, tiles, residual(hidden))
    numpy.testing.assert_array_equal(counts, fixed)
    numpy.testing.assert_array_equal(changed[..., 1:, :], waits[..., 1:, :])
    assert not numpy.allclose(changed[..., 0, :], conditional[..., 0, :])
    numpy.testing.assert_allclose(
        tf.reduce_sum(tf.sigmoid(changed[..., 0, :]), -1),
        tf.reduce_sum(p, -1),
        atol=1e-5,
    )
    numpy.testing.assert_allclose(
        tf.reduce_sum(p, -1),
        tf.reduce_sum(
            tf.nn.softmax(counts) * [1.0, 2.0, 3.0, 4.0, 7.0, 13.0], -1
        ),
        atol=1e-5,
    )


def test_wait_count_supervises_only_complete_tenpai_labels():
    sizes = [1, 2, 3, 4, 5, 9, 13, 0, 2, 1]
    tiles = tf.sequence_mask(sizes, 34, dtype=tf.int32).numpy()
    tiles[-1, -1] = -1
    labels = dict(
        opponent_shanten=tf.constant([[0] * 8 + [1, 0]]),
        opponent_ukeire=tf.constant(tiles[None]),
    )
    logits = tf.Variable(tf.zeros((1, 10, 6)))
    with tf.GradientTape() as tape:
        loss = beliefs.wait_count_loss(labels, logits)
    gradient = tape.gradient(loss, logits)[0]
    numpy.testing.assert_array_equal(
        tf.argmin(gradient[:7], -1), [0, 1, 2, 3, 4, 4, 5]
    )
    numpy.testing.assert_array_equal(gradient[7:], 0)
