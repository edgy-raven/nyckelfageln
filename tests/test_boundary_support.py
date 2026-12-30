"""Immediate action support keeps terminal and surviving branches distinct."""

import json
import pathlib

import numpy
import tensorflow as tf

from log_dataset import _native_collection
from model import boundary, joint_settlement


def features(count):
    result = {
        name: numpy.zeros((count, *spec["shape"]), spec["dtype"])
        for name, spec in _native_collection.INPUTS.items()
    }
    result["meld_tiles"][...] = 37
    result["pao_payer"][...] = -1
    result["live_wall_count"][...] = 30
    result["opponent_discard_count"][...] = 5
    result["nagashi_possible"][...] = 1
    return result


def event(kind, payer, winners, ready=0):
    return 1 + joint_settlement.EVENTS.index((kind, payer, winners, ready))


def test_chankan_uses_the_added_tile_and_kan_declarer():
    path = pathlib.Path(__file__).parent / "fixtures/model"
    events = json.loads((path / "payment_chankan_ippatsu.json").read_text())
    replay = _native_collection.FeatureReplay()
    replay.apply(json.dumps(events[:-2]))
    row = replay.pack(3, 4)
    inputs = features(1)
    for name, array in inputs.items():
        array[:] = numpy.frombuffer(row[name], array.dtype).reshape(array.shape)
    assert inputs["trigger_valid"][0]
    assert inputs["trigger_tile_id"][0] == 1
    assert inputs["trigger_source"][0] == 3
    mask = boundary.legal(inputs, tf.constant([[0, 260], [0, 111]])).numpy()
    assert mask[0, event(0, 3, 1)]
    assert not mask[0, event(0, 1, 1)]
    assert not mask[1, event(0, 3, 1)]


def test_cut_support_is_joint_and_safety_is_local_to_this_cut():
    inputs = features(3)
    inputs["genbutsu_to_seat"][0, 1, 4] = 1
    inputs["genbutsu_to_seat"][1, 1:, 4] = 1
    selected = tf.constant([[0, 34], [1, 4], [2, 4]])
    mask = boundary.legal(inputs, selected).numpy()
    assert mask.shape == (3, 61)
    assert mask[:, 0].all()
    assert not mask[0, event(0, 0, 2)]
    assert not mask[0, event(0, 0, 6)]
    assert mask[0, event(0, 0, 12)]
    assert not mask[0, event(3, -1, 0, 16)]
    assert not mask[1, 1:].any()
    assert mask[2, event(3, -1, 0, 16)]
    assert not mask[:, event(0, 1, 1)].any()
    assert not mask[:, event(1, 0, 1)].any()
    traced = tf.function(boundary.legal)(inputs, selected)
    numpy.testing.assert_array_equal(traced, mask)


def test_call_intent_can_be_preempted_before_its_own_cut():
    inputs = features(1)
    inputs["decision_phase"][0] = 1
    inputs["trigger_tile_id"][0] = 12
    inputs["trigger_source"][0] = 3
    inputs["genbutsu_to_seat"][0, 1, 12] = 1
    inputs["genbutsu_to_seat"][0, 2, 4] = 1
    mask = boundary.legal(inputs, tf.constant([[0, 112 + 4]])).numpy()[0]
    assert mask[0]
    assert mask[event(0, 3, 4)]
    assert not mask[event(0, 3, 2)]
    assert not mask[event(0, 3, 1)]
    assert mask[event(0, 0, 2)]
    assert not mask[event(0, 0, 4)]


def test_censored_triple_ron_is_not_an_observed_call_pass():
    # 2025052309gm-00a9-0000-7dff4c59, S3-4, decision 32, actor 1.
    # The archive ends in triple ron without explicit claims. The legacy
    # producer invented a RESPONSE pass despite all three legal ron claims.
    # Its initiating discard is valid supervision; the call-pass row is not.
    inputs = features(2)
    inputs["decision_phase"][0] = 1
    inputs["normal_self_shanten"][0] = 1
    inputs["trigger_tile_id"][0] = 22
    inputs["trigger_source"][0] = 3
    inputs["opponent_discard_count"][0] = [4, 7, 7, 5]
    mask = boundary.legal(inputs, tf.constant([[0, 111], [1, 22]])).numpy()
    assert not mask[0, event(3, -1, 0, 16)]
    assert mask[1, event(3, -1, 0, 16)]
    assert mask[:, 0].all()


def test_abort_draw_and_optional_win_have_different_boundaries():
    inputs = features(8)
    inputs["decision_phase"][:] = [3, 0, 0, 4, 4, 4, 4, 2]
    inputs["discard_abort"][0, 1, 27] = 1
    inputs["genbutsu_to_seat"][0, 1:, 27] = 1
    inputs["live_wall_count"][1:3] = 0
    inputs["riichi_state"][1, 1:] = 2
    inputs["discard_action_all_shanten"][1:3, 4] = 1
    inputs["win_kind"][3:7] = [2, 2, 1, 1]
    inputs["trigger_source"][5:7] = 3
    inputs["trigger_tile_id"][5:7] = 12
    selected = tf.constant(
        [
            [0, 74 + 27],
            [1, 4],
            [2, 4],
            [3, 260],
            [4, 111],
            [5, 260],
            [6, 111],
            [7, 260],
        ]
    )
    mask = boundary.legal(inputs, selected).numpy()
    assert numpy.flatnonzero(mask[0]).tolist() == [event(3, -1, 0, 16)]
    assert not mask[1, 0]
    assert mask[1, event(2, -1, 0, 15)]
    assert not mask[1, event(2, -1, 0, 14)]
    assert mask[2, 0]  # Public information does not rule out a call.
    assert numpy.flatnonzero(mask[3]).tolist() == [event(1, 0, 1)]
    assert numpy.flatnonzero(mask[4]).tolist() == [0]
    assert not mask[5, 0]
    assert mask[5, event(0, 3, 1)]
    assert mask[5, event(0, 3, 3)]
    assert not mask[5, event(0, 3, 2)]
    assert mask[5, event(3, -1, 0, 16)]
    assert mask[6, 0]
    assert not mask[6, event(0, 3, 1)]
    assert mask[6, event(0, 3, 2)]
    assert numpy.flatnonzero(mask[7]).tolist() == [0]
    all_candidates = tf.stack(
        [tf.repeat(tf.range(8), 295), tf.tile(tf.range(295), [8])], axis=1
    )
    assert tf.reduce_all(
        tf.reduce_any(boundary.legal(inputs, all_candidates), axis=1)
    )


def test_riichi_bank_moves_once_and_only_if_the_declaration_survives():
    inputs = features(3)
    inputs["decision_phase"][:] = [3, 1, 2]
    inputs["riichi_state"][1, 3] = 1
    inputs["riichi_state"][2, 0] = 1
    selected = tf.constant([[0, 74 + 4], [1, 111], [2, 260]])
    resolved = boundary.resolved_deposits(inputs, selected).numpy()
    numpy.testing.assert_array_equal(
        resolved, [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]]
    )
    legal = boundary.immediate_deposit_legal(inputs, selected).numpy()
    deposits = numpy.asarray(joint_settlement.DEPOSITS)
    none = numpy.flatnonzero(~deposits.any(-1))[0]
    own = numpy.flatnonzero((deposits == [1, 0, 0, 0]).all(-1))[0]
    assert legal[0, event(0, 0, 2) - 1, none]
    assert not legal[0, event(0, 0, 2) - 1, own]
    assert legal[0, event(2, -1, 0, 0) - 1, own]
    assert not legal[0, event(2, -1, 0, 0) - 1, none]
    assert legal[0, event(3, -1, 0, 16) - 1, none]
    assert legal[0, event(3, -1, 0, 16) - 1, own]
    inputs["genbutsu_to_seat"][0, 1, 4] = 1
    safe_bank = boundary.immediate_deposit_legal(inputs, selected).numpy()
    assert not safe_bank[0, event(3, -1, 0, 16) - 1, none]
    assert safe_bank[0, event(3, -1, 0, 16) - 1, own]
