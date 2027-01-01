"""Causal event memory, viewer boundaries and decision gradients."""

import json
import pathlib

import numpy
import pytest
import tensorflow as tf

from log_dataset import _native_collection
from model import export, network, temporal
from training import self_play


def test_live_and_recorded_history_hide_opponent_draws():
    fixture = pathlib.Path(__file__).parent / "fixtures/model/passed_7m.json"
    events = json.loads(fixture.read_text())[:98]
    raw = json.dumps(events)
    native = _native_collection.FeatureReplay()
    native.apply(raw)
    frames = numpy.frombuffer(
        _native_collection.hand_frames(raw.encode()), numpy.int8
    ).reshape(4, -1)
    # This log shows only seat two’s private tiles.
    viewer = 2
    packed = native.pack(viewer, 0)
    initial = frames[viewer, :37]
    assert initial.sum() == 13
    assert initial.tobytes() == packed["initial_hand"]
    history = frames[viewer, 37:].reshape(-1, 8)
    assert history.tobytes() == packed["public_events"][: history.size]
    for event, frame in zip(events, history, strict=True):
        if event["type"] == "tsumo":
            assert (frame[3] > 0) == (event["actor"] == viewer)
            assert frame[1] == 1 + (event["actor"] - viewer) % 4
    hidden = json.loads(raw)
    hidden[0]["tehais"][1] = ["5mr"] * 13
    for event in hidden:
        if event["type"] == "tsumo" and event["actor"] == 1:
            event["pai"] = "1m"
    masked = _native_collection.hand_frames(json.dumps(hidden).encode())
    assert (
        masked[2 * frames.shape[1] : 3 * frames.shape[1]] == frames[2].tobytes()
    )


def test_memory_is_causal_ordered_and_padding_safe():
    tf.keras.utils.set_random_seed(1277)
    events = numpy.zeros((2, 192, 8), numpy.int8)
    events[:, :155, 0] = 2
    events[:, 0, 0] = 1
    events[0, 136, :4] = [4, 2, 0, 18]
    events[1, 137, :4] = [4, 2, 0, 18]
    memory = temporal.EventMemory()
    initial = tf.zeros([2, 37], tf.int8)
    outputs = tf.cast(memory(tf.constant(events), initial), tf.float32).numpy()
    numpy.testing.assert_allclose(outputs[0, :136], outputs[1, :136], atol=1e-5)
    assert numpy.linalg.norm(outputs[0, 136:155] - outputs[1, 136:155]) > 0.1
    numpy.testing.assert_array_equal(outputs[:, 155:], 0)
    events[:, 155:, 3] = 27
    changed = memory(tf.constant(events), initial)
    numpy.testing.assert_allclose(
        outputs, tf.cast(changed, tf.float32), atol=1e-5
    )


def test_decision_queries_and_gradient_ownership():
    tf.keras.utils.set_random_seed(5467)
    features = self_play.initial_features(5467)
    net = export.build_network(features)
    assert net.count_params() == 22601713
    policy = net.actor.policy
    assert policy.get_layer("predictive_reader").expand.units == 2048
    assert policy.get_layer("decision_reader").expand.units == 1792
    assert policy.get_layer("study_capacity").hidden.units == 1472
    assert {
        name: layer.units
        for name, layer in net.actor.beliefs.private_hidden.items()
    } == {
        "opponent_shanten_logits": 128,
        "opponent_ukeire_by_shanten_logits": 96,
        "opponent_concealed_counts": 96,
        "round_completion_yaku_logits": 128,
        "round_completion_score_logits": 128,
    }
    gate = net.critic.boundary_gate.kernel
    gate.assign(tf.random.normal(gate.shape, stddev=0.01))
    layers = net.actor.policy
    variables = [
        layers.get_layer(name).trainable_variables
        for name in (
            "event_memory",
            "predictive_reader",
            "decision_reader",
            "decision_move",
        )
    ]
    with tf.GradientTape(persistent=True) as tape:
        out = net.actor(features, include_q=False)
        value = net.critic.action_components(
            net.candidate_context(features, out)
        )
        q = tf.reduce_sum(value["conditional_q"])
        payment = tf.reduce_sum(value["boundary_logits"])
        policy = tf.reduce_sum(out["discard_policy_logits"])

    def paths(loss):
        return [
            any(g is not None and tf.reduce_any(g != 0) for g in gradients)
            for gradients in tape.gradient(loss, variables)
        ]

    assert paths(q) == [False, False, True, True]
    assert paths(policy) == [False, False, True, True]
    assert paths(payment) == [True] * 4
    reader = layers.get_layer("predictive_reader")
    for branch in (reader.history, reader.opponents, reader.board):
        numpy.testing.assert_array_equal(branch.project.numpy(), 0)
        gradient = tape.gradient(payment, branch.project).numpy()
        assert numpy.isfinite(gradient).all() and numpy.any(gradient)

    changed = dict(features)
    for name in (
        "last_tedashi_tile_id",
        "riichi_push_count",
        "sotogawa_earliest_turn_to_seat",
    ):
        changed[name] = tf.ones_like(changed[name])
    prediction = net.actor(changed, score_policy=False)
    assert "discard_policy_logits" not in prediction
    numpy.testing.assert_array_equal(prediction["board"], out["board"])
    numpy.testing.assert_array_equal(
        net.candidate_context(changed, prediction),
        net.candidate_context(features, out),
    )


def test_seat_rows_resolve_wind_order():
    from model import input_features

    inputs = dict(self_play.initial_features(51))
    batch = tf.shape(inputs["scores"])[0]
    for key, values in (
        ("scores", [31000, 11000, 30000, 28000]),
        ("ranks", [1, 4, 2, 3]),
        ("seat_wind", [2, 3, 0, 1]),
    ):
        inputs[key] = tf.tile(
            tf.constant([values], dtype=inputs[key].dtype), [batch, 1]
        )
    fields = temporal.BoardFields()(input_features.neural_features(inputs))
    numpy.testing.assert_allclose(fields[1][0, :, 4], [0.30, 0.28, 0.31, 0.11])
    numpy.testing.assert_allclose(fields[1][0, :, 5], [0.5, 0.75, 0.25, 1.0])


def test_draw_prefix_includes_public_dora_before_action():
    from log_dataset import temporal_records

    hand = [
        {"type": name}
        for name in ("kakan", "tsumo", "dora", "dora", "dahai", "dora")
    ]
    assert temporal_records.visible_end(hand, 1) == 1
    assert temporal_records.visible_end(hand, 2) == 4
    assert temporal_records.visible_end(hand, 5) == 5
    assert temporal_records.visible_end(hand[:2], 2) == 2


def test_reject_missing_hand_start():
    with pytest.raises(ValueError, match="start_kyoku"):
        _native_collection.hand_frames(b"[]")


def test_compiled_reader_accepts_partial_chunks_and_optional_prior():
    tf.keras.utils.set_random_seed(3752)
    reader = temporal.BoardReader("reader")
    fields = (
        tf.random.normal((3, 34, 65)),
        tf.random.normal((3, 4, 104)),
        tf.random.normal((3, 35)),
        tf.ones((3, 34)),
        tf.sequence_mask([4, 2, 1], 4),
    )
    memory = tf.random.normal((3, 4, 256))
    rows, summary = reader(fields, memory)
    _, prior_summary = reader(fields, memory, rows)
    reader.call = network.fixed_chunk_compile(reader.call, 2)
    with tf.GradientTape() as tape:
        actual_rows, actual_summary = reader(fields, memory)
        _, actual_prior = reader(fields, memory, actual_rows)
        loss = tf.reduce_sum(tf.square(actual_prior - 1.0))
    gradients = tape.gradient(loss, reader.trainable_variables)
    assert all(g is not None and numpy.isfinite(g).all() for g in gradients)
    for expected, actual in (
        (summary, actual_summary),
        (prior_summary, actual_prior),
    ):
        assert actual.shape == (3, 512)
        assert (
            numpy.linalg.norm(actual - expected) / numpy.linalg.norm(expected)
            < 0.05
        )


@pytest.mark.parametrize("overflow", [False, True])
def test_compiled_prefixes_preserve_order_and_gradients(overflow):
    # The final valid token, including after an internal gap, sets the bound.
    lengths = numpy.repeat([64, 128, 192], [96, 128, 32])
    if overflow:
        lengths[0] = 192
    numpy.random.default_rng(247).shuffle(lengths)
    events = numpy.zeros((256, 192, 8), numpy.int8)
    events[numpy.arange(256), lengths - 1, 0] = 3
    events = tf.constant(events)
    initial = tf.Variable(tf.range(256, dtype=tf.float32)[:, None])

    def encode(frames, start):
        return tf.cast(frames[:, :, :1], tf.float32) * start[:, None]

    grouped = network.compile_event_memory(encode)

    @tf.function
    def compare():
        with tf.GradientTape() as tape:
            output = grouped(events, initial)
            loss = tf.reduce_sum(output)
        return output, tf.convert_to_tensor(tape.gradient(loss, initial))

    output, gradient = compare()
    numpy.testing.assert_array_equal(output, encode(events, initial))
    numpy.testing.assert_array_equal(gradient, 3.0)


def test_fixed_reader_avoids_padding_static_batches():
    traced = []

    def operation(x):
        traced.append(x.shape[0])
        return 2 * x

    reader = network.fixed_chunk_compile(operation, 256)
    rows = tf.range(832, dtype=tf.float32)[:, None]
    numpy.testing.assert_array_equal(reader(rows), 2 * rows)
    assert traced == [832]
    dynamic = tf.function(reader, input_signature=[tf.TensorSpec([None, 1])])
    numpy.testing.assert_array_equal(dynamic(rows), 2 * rows)
    assert traced == [832, 256]
