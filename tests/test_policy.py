"""Policy masks, opening symmetry and optional-win learning contracts."""

import numpy
import tensorflow as tf

from log_dataset import _native_collection
from model import actions
from model import actor as actor_layers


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
