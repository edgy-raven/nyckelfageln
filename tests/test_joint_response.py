"""A shared call/discard score competes directly with pass."""

import json
import pathlib

import numpy
import tensorflow as tf

from log_dataset import _native_collection, call_states
from model import actions, export


def test_call_scores_retain_absolute_mass_against_pass():
    native = _native_collection.FeatureReplay()
    fixture = pathlib.Path(__file__).parent / "fixtures/model/payment_pao.json"
    found = None
    for event in json.loads(fixture.read_text()):
        native.apply(json.dumps([event]))
        if event["type"] != "dahai":
            continue
        for seat in range(4):
            if seat == event["actor"]:
                continue
            buffers = native.pack(seat, 1)
            calls = numpy.frombuffer(
                buffers["post_call"], call_states.CALL_DTYPE
            )
            if not len(calls):
                continue
            base = {
                name: numpy.frombuffer(buffers[name], spec["dtype"])
                .reshape([1, *spec["shape"]])
                .copy()
                for name, spec in _native_collection.INPUTS.items()
            }
            found = call_states.combine(
                base,
                {
                    name: calls["features"][name].copy()
                    for name in _native_collection.INPUTS
                },
                numpy.zeros(len(calls), numpy.int32),
                calls["option"].astype(numpy.int32),
            )
            break
        if found is not None:
            break
    assert found is not None
    for field in ("public_events", "initial_hand"):
        for child in found["post_call_" + field]:
            numpy.testing.assert_array_equal(child, found[field][0])
    features = {name: tf.constant(value) for name, value in found.items()}
    model = export.build_network(features)
    original = model.actor(features, training=False)["response_policy_logits"]
    bias = model.actor.policy.get_layer("final_scores").bias
    bias.assign_add(tf.ones_like(bias) * 2)
    changed = model.actor(features, training=False)["response_policy_logits"]
    legal = actions.legal_choices(features)["response_policy_logits"].numpy()
    assert legal[0, 0] and legal[0, 1:149].any()
    numpy.testing.assert_allclose(
        (changed - original).numpy()[0, 1:149][legal[0, 1:149]],
        2,
        atol=1e-4,
    )
    numpy.testing.assert_allclose(changed[:, 0], original[:, 0], atol=1e-5)
    before = tf.nn.softmax(original).numpy()[0, 0]
    after = tf.nn.softmax(changed).numpy()[0, 0]
    assert after < before
