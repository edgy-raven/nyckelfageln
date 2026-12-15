"""Private safety evidence preserves seat, action and gradient ownership."""

import json
import pathlib

import numpy
import tensorflow as tf

from log_dataset import _native_collection
from model import head_features, input_features


def test_local_safety_tracks_red_cuts_riichi_and_kan_without_fake_discards():
    inputs = {
        name: numpy.zeros([1, *spec["shape"]], dtype=spec["dtype"])
        for name, spec in _native_collection.INPUTS.items()
    }
    inputs["meld_tiles"][:] = 37
    inputs["genbutsu_to_seat"][0, 2, 4] = 1
    inputs["passed_unchanged_to_seat"][0, 3, 4] = 1
    inputs["sotogawa_earliest_turn_to_seat"][0, 1, 4] = 5
    inputs["discard_retained_genbutsu"][0, [4, 34], 2] = 2
    inputs["known_unavailable_counts"][0, 4] = 2
    inputs["meld_type"][0, 0, 0] = 2
    inputs["meld_tiles"][0, 0, 0] = [4, 4, 34, 37]
    inputs = tf.nest.map_structure(tf.constant, inputs)
    actions = [4, 34, 41, 78, 111, 260, 265, 266]
    selected = tf.constant([[0, action] for action in actions])
    neural = input_features.NeuralFeatures()(inputs)
    evidence = head_features.candidate_evidence(neural, selected).numpy()
    assert evidence.shape == (8, input_features.TILE_WIDTH + 7)
    numpy.testing.assert_array_equal(
        evidence[:4, :32], numpy.tile(evidence[:1, :32], [4, 1])
    )
    numpy.testing.assert_array_equal(
        evidence[0, :32], neural["tile_embedding"][0, 4]
    )
    numpy.testing.assert_array_equal(
        input_features.genbutsu_flags(inputs)[0, 4], [0, 1, 0, 0, 0, 1]
    )
    numpy.testing.assert_array_equal(evidence[4:6, :32], 0)
    numpy.testing.assert_array_equal(evidence[6, :32], evidence[0, :32])
    numpy.testing.assert_array_equal(
        evidence[:, 32:].argmax(1), [0, 0, 1, 2, 3, 4, 6, 5]
    )
    # Permanent safety absorbs duplicate temporary evidence; own-seat flags
    # never enter the tile representation.
    changed = {
        **inputs,
        "passed_unchanged_to_seat": tf.ones_like(
            inputs["passed_unchanged_to_seat"]
        ),
    }
    numpy.testing.assert_array_equal(
        input_features.genbutsu_flags(changed)[0, 4], [0, 1, 0, 1, 0, 1]
    )


def test_temporary_genbutsu_survives_draw_and_tsumogiri_until_tedashi():
    events = json.loads(
        (
            pathlib.Path(__file__).parent / "fixtures/model/passed_7m.json"
        ).read_text()
    )
    # Seat 0 passes seat 3's 7m, draws, then tsumogiris South. Seat 2 observes.
    for end, tedashi, temporary in (
        (98, False, 1),
        (99, False, 1),
        (99, True, 0),
    ):
        history = [dict(event) for event in events[:end]]
        if tedashi:
            history[-1]["tsumogiri"] = False
        native = _native_collection.FeatureReplay()
        native.apply(json.dumps(history))
        packed = native.pack(2, 0)
        inputs = {
            name: tf.constant(
                numpy.frombuffer(packed[name], spec["dtype"]).reshape(
                    [1, *spec["shape"]]
                )
            )
            for name, spec in _native_collection.INPUTS.items()
        }
        flags = input_features.genbutsu_flags(inputs)
        assert flags[0, 6, 1] == 0
        assert flags[0, 6, 4] == temporary
        if end == 99:
            assert flags[0, 28, 1] == 1
            assert flags[0, 28, 4] == 0


def test_shared_tile_embedding_learns_identity_and_public_state():
    inputs = {
        name: numpy.zeros([4, *spec["shape"]], dtype=spec["dtype"])
        for name, spec in _native_collection.INPUTS.items()
    }
    inputs["meld_tiles"][:] = 37
    inputs["dora_multiplicity"][1, 4] = 1
    inputs["genbutsu_to_seat"][2, 1, 4] = 1
    inputs["known_unavailable_counts"][3, 4] = 2
    inputs = tf.nest.map_structure(tf.constant, inputs)
    layer = input_features.NeuralFeatures()
    with tf.GradientTape() as tape:
        neural = layer(inputs)
        gathered = input_features.tile_features(
            tf.constant([[4, 34, 37]] * 4), neural["tile_embedding"]
        )
        loss = tf.reduce_sum(gathered)
    assert neural["tile_embedding"].shape == (4, 34, 32)
    assert not numpy.array_equal(
        neural["tile_embedding"][0, 4], neural["tile_embedding"][0, 5]
    )
    for state in range(1, 4):
        assert not numpy.array_equal(gathered[0, 0], gathered[state, 0])
        numpy.testing.assert_array_equal(
            neural["tile_embedding"][0, 5], neural["tile_embedding"][state, 5]
        )
    numpy.testing.assert_array_equal(gathered[:, 0], gathered[:, 1])
    numpy.testing.assert_array_equal(gathered[:, 2], 0)
    gradients = tape.gradient(loss, layer.trainable_variables)
    assert all(gradient is not None for gradient in gradients)
    assert all(numpy.isfinite(gradient).all() for gradient in gradients)
    assert all(float(tf.norm(gradient)) > 0 for gradient in gradients)
