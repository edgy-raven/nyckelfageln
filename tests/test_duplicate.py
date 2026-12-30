"""Seed separation, exact branch matching and learner batch invariants."""

import gzip
import io
import json
import types

import numpy as np
import pytest
import tensorflow as tf

from model import critic
from training import (
    duplicate,
    evaluate,
    frozen_policy,
    match_trace,
    q_boost,
    replay_mix,
    sampling,
)


def test_policy_streams_keep_independent_offsets_and_absolute_seeds(
    tmp_path, monkeypatch
):
    source = tmp_path / "source/training"
    source.mkdir(parents=True)
    (source / "frozen_policy.py").touch()
    pipe = io.StringIO()
    monkeypatch.setattr(
        frozen_policy.subprocess,
        "Popen",
        lambda *args, **kwargs: types.SimpleNamespace(stdin=pipe),
    )
    events = ["start", "draw"]
    env = types.SimpleNamespace(mjai_log_since=lambda start: events[start:])
    view = types.SimpleNamespace(serialize_to_base64=lambda: "observation")
    policy = frozen_policy.FrozenPolicy(
        tmp_path / "saved_model", stochastic=True
    )
    policy.reset([91])
    policy.send_requests([(0, env, view)])
    events.append("discard")
    policy.send_requests([(0, env, view), (1, env, view)])
    policy.reset([92])
    policy.send_requests([(0, env, view)])

    first, second, new = map(json.loads, pipe.getvalue().splitlines())
    assert first["reset"] and not second["reset"] and new["reset"]
    a, b = second["items"]
    assert (a["offset"], a["events"], a["random_seed"]) == (
        2,
        ["discard"],
        [91, 0, 3],
    )
    assert (b["offset"], b["events"], b["random_seed"]) == (
        0,
        events,
        [91, 1, 3],
    )
    assert new["items"][0]["events"] == events
    assert new["items"][0]["random_seed"] == [92, 0, 3]


def test_holdout_rotates_as_groups():
    one = evaluate.scheduled_games(100, 10000, 800)
    two = evaluate.scheduled_games(100, 10000, 2800)
    assert len(one) == len(two) == 10000
    assert one & two == evaluate.scheduled_games(100, 2000)
    with pytest.raises(ValueError):
        evaluate.scheduled_games(100, 10000, 599)


@pytest.mark.parametrize(
    "head,left,right",
    [(0, 1, 2), (1, 1, 38), (2, 0, 113), (3, 0, 1), (4, 0, 1)],
)
def test_pair_requires_same_actor_and_state_before_divergence(
    head, left, right
):
    logs = [[{}, {"type": "a"}], [{}, {"type": "b"}]]
    a = (1, 0, 1, bytes([head, left, 99]))
    b = (1, 0, 1, bytes([head, right, 99]))
    assert duplicate.branch_indices(logs, [[a], [b]]) == (0, 0)
    for different in ((1, 0, 2, b[3]), (1, 0, 1, bytes([head, right, 88])), a):
        assert duplicate.branch_indices(logs, [[a], [different]]) == (
            None,
            None,
        )
    logs[0][0] = {"type": "tsumo", "pai": "1s"}
    assert duplicate.branch_indices(logs, [[a], [b]]) == (None, None)


def test_joint_moves_retain_declarations_and_followup_discards():
    assert duplicate.targets(1, 40) == dict(
        riichi_action=1, continuation_discard=3
    )
    assert duplicate.targets(2, 76) == dict(
        response_action=1, chi_pattern=2, continuation_discard=1
    )
    assert duplicate.targets(2, 115) == dict(
        response_action=2, chi_pattern=-1, continuation_discard=3
    )
    assert duplicate.targets(2, 149) == dict(response_action=3)
    assert duplicate.targets(2, 0) == dict(response_action=0)
    assert duplicate.targets(3, 14) == dict(kan_action=14)
    assert duplicate.targets(4, 1) == dict(win_action=1)


def test_units_stay_together(tmp_path):
    path = tmp_path / "records.gz"
    with gzip.open(path, "wb") as stream:
        for flag, row in zip([0, 1, 1, 0], b"abcd"):
            stream.write(bytes([flag, 1, 0, 0, 0, row]))
    seen = []
    for rank in range(2):
        local = [
            tuple((row, 0.0) for row in unit)
            for i, unit in enumerate(replay_mix.units(path))
            if i % 2 == rank
        ]
        for rows, paired in replay_mix.schedule(local, 2, 3, 42):
            if paired:
                assert [r[0] for r in rows[:paired]] == [b"b", b"c"]
            seen.extend(r[0] for r in rows)
    with pytest.raises(ValueError, match="even"):
        list(replay_mix.schedule(local, 3, 3, 2))
    assert sorted(seen) == [b"a", b"b", b"c", b"d"]


def test_relative_q_uses_one_difference_and_no_singletons():
    values = tf.Variable([2.0, 0.0, -3.0, 1.0])
    labels = dict(
        paired=tf.constant([True, True, False, False]),
        q_identified=tf.ones(4, tf.bool),
        valid=tf.ones(4),
        q_target=tf.constant([1.0, 0.0, 0.0, 0.0]),
    )
    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(critic.paired_errors(values, labels))
    assert loss == 1.0
    np.testing.assert_array_equal(tape.gradient(loss, values), [2, -2, 0, 0])
    labels["valid"] = tf.constant([1.0, 0.0, 1.0, 1.0])
    assert tf.reduce_sum(critic.paired_errors(values, labels)) == 0


def test_frozen_weight_gap_is_separate_from_the_future_trace():
    table = q_boost.Corrections(2, weighted=True)
    metadata = dict(
        game_id=[b"a"] * 2,
        kyoku_id=[b"b"] * 2,
        actor=[0, 0],
        decision_index=[1, 0],
    )
    table.append(metadata, np.array([[1.0, 0.75, 1.0], [0.0, 0.0, 0.0]]))
    table.finish()
    adjusted, frozen = table.lookup(metadata, 2)
    np.testing.assert_array_equal(adjusted, [0.0, -1.0])
    np.testing.assert_array_equal(frozen, [[0.75, 1.0], [0.0, 0.0]])
    _, padded = table.lookup(metadata, 1)
    np.testing.assert_array_equal(padded[1], 0.0)


def test_all_seats_use_later_own_moves_once_even_when_pairs_come_first(
    tmp_path, monkeypatch
):
    import zlib

    from training import distributed, match_learning

    path = tmp_path / "game.gz"
    # Both sides of the fork arrive before the earlier decisions. A
    # different actor, rotation or hand must not contribute to a trace.
    cases = [
        (0, 0, 0, 2),
        (1, 0, 0, 2),
        (0, 0, 0, 1),
        (0, 0, 1, 1),
        (0, 1, 0, 1),
        (1, 0, 0, 1),
        (0, 0, 0, 3),
    ]
    with gzip.open(path, "wb") as stream:
        for n, (seat, hand, actor, order) in enumerate(cases):
            row = match_trace.pack(
                bytes([n + 1]),
                seed=44,
                seat=seat,
                hand=hand,
                actor=actor,
                order=order,
                policy=(
                    b"\x00" + np.array([1], "<f4").tobytes()
                    if hand == 0
                    else None
                ),
            )
            stream.write(bytes([n < 2]) + len(row).to_bytes(4, "little") + row)

    def decode(raw):
        return dict(
            features=None,
            head=None,
            legal=tf.ones([len(raw), 150], tf.bool),
            chosen=None,
            expert=tf.io.decode_raw(raw, tf.uint8)[:, 0],
        )

    monkeypatch.setattr(match_learning, "decode", decode)
    units = match_trace.prepare(
        path,
        group=distributed.LearnerGroup(),
        root=tmp_path,
        predict=lambda **b: tf.cast(b["expert"], tf.float32),
        sizes=np.array([2]),
    )
    rows = [r for unit in units for r in unit]
    assert len(units[0]) == 2
    assert [zlib.decompress(x)[0] for x, _ in rows] == list(range(1, 8))
    np.testing.assert_array_equal(
        [g for _, g in rows], [-7, 0, -8, 0, 0, -2, 0]
    )
    with pytest.raises(ValueError):
        match_trace.split(b"QT2" + row[3:])


def test_replay_barrier_requires_all_ranks_and_allows_stop(
    tmp_path, monkeypatch
):
    from training import recorded

    path = tmp_path / "incoming.gz"
    calls = []

    def control(root, ready):
        calls.append(ready)
        return False, len(calls)

    group = types.SimpleNamespace(replicas=2, control=control)
    monkeypatch.setattr(recorded.time, "sleep", lambda _: path.touch())
    assert recorded.await_replay(group, tmp_path, path)
    assert calls == [0, 1]
    group.control = lambda *args: (True, 2)
    assert not recorded.await_replay(group, tmp_path, path)


def test_all_rotations_find_distinct_forks_without_reusing_rows():
    logs = [
        [{"type": "dahai", "pai": a}, {"type": "dahai", "pai": b}]
        for a, b in [("1p", "2p"), ("3p", "2p"), ("3p", "1p"), ("3p", "3p")]
    ]
    streams = [
        [(0, 0, 0, bytes([0, a])), (1, 0, 1, bytes([0, b]))]
        for a, b in [(1, 2), (3, 2), (3, 1), (3, 3)]
    ]
    assert duplicate.matched_branches(logs, streams) == {
        (0, 0): 0,
        (1, 0): 1,
        (1, 1): 2,
        (2, 1): 3,
    }


def test_match_choice_preemption_and_declaration():
    events = [dict(type="pon", actor=2), dict(type="dahai", actor=2, pai="1m")]
    assert match_trace.recorded_choice(events, 0, 1, 2) is None
    assert match_trace.recorded_choice(events, 0, 2, 2) == 112
    events[0]["type"] = "reach"
    assert match_trace.recorded_choice(events, 0, 2, 1) == 37


def test_fresh_full_match_has_no_repeated_walls():
    first = evaluate.scheduled_games(100, 10000)
    second = evaluate.scheduled_games(2600, 10000)
    assert len(first) == len(second) == 10000
    assert not first & second


def test_sample_and_replay_exact_behavior_for_joint_moves():
    outputs = {"response": np.zeros((1, 150))}
    outputs["response"][0, 114] = np.log(2)
    choices = [
        ("response", 114, "pon", dict(discard_action=2)),
        ("response", 0, "pass", {}),
    ]
    api = types.SimpleNamespace(
        policy_candidates=lambda request: choices,
        TRAIN_POLICY_HEADS=["d", "r", "response"],
    )
    seed = [415, 2, 11]

    def pick():
        return sampling.choose({}, outputs, 0, actions=api, seed=seed)

    action, meta, (event, actor, head, code, encoded) = pick()
    assert (event, actor, head) == (11, 2, 2)
    choices.reverse()
    assert pick()[:2] == (action, meta)
    mask = bytes(int(i in [0, 114]) for i in range(150))
    record = {(event, actor, head): (code, encoded)}
    with pytest.raises(ValueError, match="Wrong action"):
        duplicate.recorded_policy(
            record.copy(), event, actor, (head, 114 - code, mask)
        )
    raw = duplicate.recorded_policy(record, event, actor, (head, code, mask))
    p = match_trace.behavior([raw])[0]
    np.testing.assert_allclose(p[[0, 114]], [0.2, 0.8])
    assert p.sum() == 1
    with pytest.raises(ValueError, match="Missing behavior"):
        duplicate.recorded_policy(record, event, actor, (head, code, mask))
