"""Policy masks, opening symmetry and optional-win learning contracts."""

import json
import pathlib

import numpy
import pytest
import tensorflow as tf

from log_dataset import _native_collection, shanten
from model import actions
from model import actor as actor_layers


def test_last_discard_safety_on_native_replay():
    path = pathlib.Path(__file__).parent / "fixtures/model"
    samples, expected = [], []
    for fixture in ("payment_dealer_90fu.json", "own_kakan_win_pass.json"):
        events = json.loads((path / fixture).read_text())
        native = _native_collection.FeatureReplay()
        last_cut, since = None, []
        for event in events:
            native.apply(json.dumps([event]))
            kind = event["type"]
            if kind == "start_kyoku":
                last_cut, since = None, []
            elif kind == "dahai":
                last_cut, since = event, []
            elif kind in {"tsumo", "chi", "pon"} and last_cut:
                since.append(event)
                actor = event["actor"]
                packed = native.pack(actor, 0)
                samples.append(
                    {
                        name: numpy.frombuffer(
                            packed[name], spec["dtype"]
                        ).reshape(spec["shape"])
                        for name, spec in _native_collection.INPUTS.items()
                    }
                )
                unchanged = all(
                    item.get("actor", actor) == actor
                    for item in since
                    if item["type"]
                    in {"tsumo", "chi", "pon", "daiminkan", "ankan", "kakan"}
                )
                one_draw = sum(item["type"] == "tsumo" for item in since) <= 1
                tile = shanten.base_id(shanten.mjai_tile_code(last_cut["pai"]))
                expected.append((unchanged and one_draw, tile))
            else:
                since.append(event)
    inputs = {
        name: numpy.stack([sample[name] for sample in samples])
        for name in samples[0]
    }
    safe = actions.last_discard_safe_tiles(inputs).numpy()
    assert len(samples) > 100
    for row, (applies, tile) in zip(safe, expected):
        assert row[tile] == applies
        assert row.sum() == int(applies)


@pytest.mark.parametrize("part", ["pre", "post"])
def test_last_discard_safety_requires_resolved_unchanged_opponents(part):
    inputs = {
        name: numpy.zeros((12, *spec["shape"]), spec["dtype"])
        for name, spec in _native_collection.INPUTS.items()
    }
    inputs["meld_tiles"][...] = 37
    inputs["live_wall_count"][...] = 40
    inputs["current_draw_valid"][...] = 1
    prefix = f"river_{part}_"
    for name, value in {
        "valid": 1,
        "tile_id": 4,
        "event_age": 0.02,
        "live_wall": 41 / 70,
        "call_resolution": 2,
    }.items():
        inputs[prefix + name][:, 2, -1] = value
    # Ordinary draw, riichi selection, and a harmless older opponent meld.
    inputs["decision_phase"][1] = 3
    inputs["meld_tiles"][2, 1, 0, :3] = 12
    inputs["meld_type"][2, 1, 0] = 2
    inputs["meld_call_age"][2, 1, 0] = 0.1
    # Accepted own call, with no draw yet.
    inputs["current_draw_valid"][3] = 0
    inputs[prefix + "live_wall"][3, 2, -1] = 40 / 70
    inputs[prefix + "call_resolution"][3, 2, -1] = 3
    inputs[prefix + "caller"][3, 2, -1] = 2
    # Unresolved discard, intervening draw, our later discard, and padding.
    inputs[prefix + "call_resolution"][4, 2, -1] = 1
    inputs[prefix + "live_wall"][5, 2, -1] = 42 / 70
    inputs[prefix + "own_gap"][6, 2, -1] = 1 / 24
    inputs[prefix + "valid"][7, 2, -1] = 0
    # An opponent call or added kan changes the hand without a normal draw.
    inputs["meld_tiles"][8:10, 1, 0, :3] = 12
    inputs["meld_type"][8, 1, 0] = 2
    inputs["meld_call_age"][8, 1, 0] = 0.01
    inputs["meld_type"][9, 1, 0] = 5
    inputs["meld_call_age"][9, 1, 0] = 0.1
    inputs["meld_upgrade_age"][9, 1, 0] = 0.01
    # An unresolved reaction cannot use safety conditional on passing.
    inputs["decision_phase"][10] = 1
    inputs["decision_phase"][11] = 4
    safe = actions.guaranteed_safe_tiles(inputs).numpy()
    numpy.testing.assert_array_equal(safe[:4, :, 4], True)
    assert not safe[4:].any()
    assert safe.sum() == 12
    traced = tf.function(actions.guaranteed_safe_tiles)(inputs)
    numpy.testing.assert_array_equal(traced, safe)


def test_dealer_opening_symmetry_and_legal_branch_masks():
    inputs = {
        name: tf.zeros([1, *spec["shape"]], spec["dtype"])
        for name, spec in _native_collection.INPUTS.items()
    }
    inputs["meld_tiles"] = tf.fill((1, 4, 4, 4), tf.constant(37, tf.int8))
    inputs["pao_payer"] = -tf.ones_like(inputs["pao_payer"])
    inputs["nagashi_possible"] = tf.ones_like(inputs["nagashi_possible"])
    inputs["candidate_hand_counts"] = tf.tensor_scatter_nd_update(
        inputs["candidate_hand_counts"], [[0, 0, 0], [0, 0, 9]], [1, 1]
    )
    inputs["discard_action_legal"] = tf.constant(
        [[1] + [0] * 8 + [1] + [0] * 27], tf.int8
    )
    inputs["riichi_discard_legal_mask"] = inputs["discard_action_legal"]
    inputs["live_wall_count"] = tf.constant([69], tf.int8)
    logits = tf.one_hot([9], 37) * 2
    discard = actor_layers.PolicyMask("discard_policy_logits")
    output = discard([logits, inputs])
    numpy.testing.assert_allclose(output[0, 0], output[0, 9])
    numpy.testing.assert_allclose(
        tf.reduce_sum(tf.exp(tf.gather(output[0], [0, 9]))),
        tf.reduce_sum(tf.exp(tf.gather(logits[0], [0, 9]))),
        rtol=1e-6,
    )
    for dealer, counts in ((3, [0, 1, 0, 0]), (0, [1, 1, 1, 1])):
        inputs["dealer_relative_seat"] = tf.constant([dealer], tf.int8)
        inputs["opponent_discard_count"] = tf.constant([counts], tf.int8)
        numpy.testing.assert_array_equal(
            tf.gather(discard([logits, inputs])[0], [0, 9]), [0, 2]
        )
    inputs["opponent_discard_count"] = tf.zeros((1, 4), tf.int8)
    inputs["dora_multiplicity"] = tf.one_hot([0], 34, dtype=tf.int8)
    assert discard([logits, inputs])[0, 9] > discard([logits, inputs])[0, 0]
    inputs["dora_multiplicity"] = tf.zeros((1, 34), tf.int8)
    inputs["riichi_discard_legal_mask"] = tf.one_hot([0], 37, dtype=tf.int8)
    output = actor_layers.PolicyMask("riichi_policy_logits")(
        [tf.concat([logits, logits + 0.7], axis=-1), inputs]
    )
    assert output[0, 46] == -1e4
    traced = tf.function(lambda x: discard([x, inputs]))(logits)
    numpy.testing.assert_allclose(traced, discard([logits, inputs]), atol=1e-6)


def test_fourth_honor_requires_an_independent_kokushi_blocker():
    inputs = {
        name: numpy.zeros((4, *spec["shape"]), spec["dtype"])
        for name, spec in _native_collection.INPUTS.items()
    }
    inputs["known_unavailable_counts"][:, 29] = 4
    inputs["known_unavailable_counts"][1, 0] = 4
    inputs["known_unavailable_counts"][2, 28] = 4
    inputs["known_unavailable_counts"][3, 4] = 4  # Middle tiles do not block.
    inputs["meld_tiles"][...] = 37
    inputs["pao_payer"][...] = -1
    inputs["nagashi_possible"][...] = 1
    inputs["meld_tiles"][0, 2, 0, :3] = 8
    inputs["genbutsu_to_seat"][:, 1, 16] = 1
    safe = actions.guaranteed_safe_tiles(inputs).numpy()
    numpy.testing.assert_array_equal(
        safe[:, :, 29],
        [[False, True, False], [True] * 3, [True] * 3, [False] * 3],
    )
    assert safe[:, 0, 16].all()
    # Four accounted-for 1m still permits a 23m sequence wait.
    assert not safe[1, :, 0].any()
    assert not safe[3, :, 4].any()
    inputs["known_unavailable_counts"][1, 29] = 3
    assert not actions.guaranteed_safe_tiles(inputs)[1, :, 29].numpy().any()
