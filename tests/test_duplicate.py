"""Seed separation, exact branch matching and learner batch invariants."""

import gzip
import io
import json
import types

import numpy as np
import pytest
import tensorflow as tf

from model import actions
from model import actor as actor_model
from model import critic
from training import (
    duplicate,
    evaluate,
    forecast,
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
            features={
                "discard_action_all_shanten": tf.zeros((len(raw), 37), tf.int8),
                "call_discard_shanten": tf.zeros((len(raw), 4, 37), tf.int8),
            },
            labels={"opponent_shanten": tf.ones((len(raw), 3), tf.int8)},
            head=None,
            legal=tf.ones([len(raw), 150], tf.bool),
            chosen=tf.zeros(len(raw), tf.int32),
            expert=tf.io.decode_raw(raw, tf.uint8)[:, 0],
        )

    monkeypatch.setattr(match_learning, "decode", decode)
    units = match_trace.prepare(
        path,
        group=distributed.LearnerGroup(),
        root=tmp_path,
        predict=lambda **b: tf.repeat(
            tf.cast(b["expert"][:, None], tf.float32), forecast.WIDTH, axis=1
        ),
        sizes=np.array([2]),
    )
    rows = [r for unit in units for r in unit]
    assert len(units[0]) == 2
    assert [zlib.decompress(x)[0] for x, _ in rows] == list(range(1, 8))
    np.testing.assert_array_equal(
        [g[0] for _, g in rows], [-7, 0, -8, 0, 0, -2, 0]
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
    np.testing.assert_allclose(p[[0, 114]], [1 / 3, 2 / 3])
    assert p.sum() == 1
    with pytest.raises(ValueError, match="Missing behavior"):
        duplicate.recorded_policy(record, event, actor, (head, code, mask))


def test_q_greedy_uses_best_joint_move_without_call_mass(monkeypatch):
    head = "response_policy_logits"
    choices = [
        (head, 0, "pass", {}),
        (head, 1, "chi", {"discard_action": 0}),
        (head, 2, "chi", {"discard_action": 1}),
    ]
    monkeypatch.setattr(actions, "policy_candidates", lambda request: choices)
    values = {head: np.array([[0.1, 0.09, 0.08]])}
    pick = actions.select_policy_action
    assert pick({}, values, 0, q_greedy=True) == ("pass", {})
    values[head][0, 2] = 0.11
    assert pick({}, values, 0, q_greedy=True) == ("chi", {"discard_action": 1})
    values[head][0, 2] = -1e9
    with pytest.raises(ValueError, match="Missing legal Q"):
        pick({}, values, 0, q_greedy=True)


def test_q_projection_includes_trigger_kan_and_win_branches():
    heads = actor_model.candidate_heads(
        {"trigger_tile_id": tf.constant([5])}, tf.range(295)[None, :]
    )
    for name, expected in zip(
        actions.TRAIN_POLICY_HEADS,
        [
            range(37),
            range(37, 111),
            [*range(111, 260), 266],
            range(260, 295),
            [111, 260],
        ],
        strict=True,
    ):
        np.testing.assert_array_equal(heads[name][0], expected)


def test_stop_only_on_planned_complete_wall_and_strict_exclusion():
    rule = dict(looks=[8, 16, 24, 32, 40], threshold=1)
    assert not evaluate.excludes([1.0, 4.0], 1)
    assert not evaluate.excludes([-3.0, 1.0], 1)
    assert evaluate.excludes([-3.0, 0.9], 1)
    assert evaluate.excludes([1.1, 4.0], 1)
    rows = []
    for i in range(40):
        seat = i % 4
        ranks = [1 + (j - seat) % 4 for j in range(4)]
        rows.append(
            dict(
                format=evaluate.MATCH_FORMAT,
                seed=i // 4,
                new_seats=[seat],
                ranks=ranks,
                scores=[25000] * 4,
                behavior=[dict.fromkeys(evaluate.BEHAVIOR_COUNTS, 1)] * 4,
            )
        )
    assert "stopped_early" not in evaluate.summarize(rows[:7], stopping=rule)
    result = evaluate.summarize(rows[:8], stopping=rule)
    assert result["stopped_early"] and result["seed_groups"] == 2
    assert not evaluate.summarize(rows, stopping=rule)["stopped_early"]


def test_forecast_trace_stops_at_tenpai_but_settlement_continues():
    # Seat 0, seat 1, seat 0 (ready), seat 0 (after tenpai).
    chain = [(0, 0, 0), (1, 1, 1), (2, 0, 2), (3, 0, 3)]
    gaps = np.repeat(
        np.array([[1.0], [2.0], [3.0], [4.0]]), forecast.WIDTH, axis=1
    )
    result = np.zeros((4, forecast.PACKED))
    stops = np.zeros((4, 4), bool)
    stops[2, 0] = True
    forecast.backward(chain, gaps, stops, result)
    np.testing.assert_array_equal(result[:, 0], [-7, 0, -4, 0])
    np.testing.assert_array_equal(
        result[:, forecast.EVENT.start], [-7, 0, -4, 0]
    )
    np.testing.assert_array_equal(
        result[:, forecast.ROUTE.start], [-3, 0, 0, 0]
    )
    np.testing.assert_array_equal(
        result[:, forecast.REACH.start], [-3, 0, 0, 0]
    )
    np.testing.assert_array_equal(
        result[:, forecast.YAKU.start], [-4, -2, -3, -4]
    )
    assert result[0, forecast.WIDTH] == -2
    assert result[1, forecast.WIDTH + 96] == -3


def test_outcome_controls_center_on_logged_policy_and_skip_missing_support():
    p = tf.constant([[0.25, 0.75], [0.25, 0.75]])
    out = dict(
        selected=tf.constant([[0, 0], [0, 1], [1, 0], [1, 1]]),
        boundary_probability=tf.one_hot([1, 2, 1, 2], 61),
        survival_event_probability=tf.zeros((4, 60)),
        route_affinity_logits=tf.zeros((4, 3)),
        completion_available=tf.constant([[0.0, 1.0], [1.0, 0.0]] * 2),
        candidate_completion=tf.ones((4, 260)) * 0.25,
    )

    def gap(action):
        return forecast.action_gaps(
            out, p, tf.constant([action, action]), tf.constant([True, False])
        ).numpy()

    a, b = gap(0), gap(1)
    np.testing.assert_allclose(0.25 * a + 0.75 * b, 0, atol=1e-7)
    np.testing.assert_array_equal(a[1], 0)
    np.testing.assert_allclose(a[0, :2], [0.75, -0.75])
    np.testing.assert_allclose(a[0, 63:65], [-0.75, 0.75])
    np.testing.assert_allclose(a[0, 65:88], -0.75 * 0.25)


def test_forecast_controls_preserve_zero_trace_and_correct_missing_witness():
    from model import beliefs, losses

    labels = {
        "round_completion_yaku": tf.concat(
            [
                tf.zeros((1, 4, 2, 23), tf.int8),
                -tf.ones((1, 4, 2, 23), tf.int8),
            ],
            0,
        ),
        "round_completion_score": tf.constant([[[0, 1]] * 4, [[-1, -1]] * 4]),
    }
    outputs = {
        "round_completion_yaku_logits": tf.ones((2, 4, 2, 23)),
        "round_completion_score_logits": tf.reshape(
            tf.range(152, dtype=tf.float32), (2, 1, 2, 38)
        )
        * 0.1,
    }
    raw = beliefs.completion_loss_terms(labels, outputs)
    trace = np.zeros((2, forecast.PACKED), np.float32)

    def terms():
        return forecast.completion_terms(
            labels, outputs, tf.constant(trace), losses.mean_valid
        )

    for key, value in terms().items():
        np.testing.assert_allclose(value, raw[key], rtol=1e-6)
    # An unobserved witness contributes a signed control, never a made-up class.
    trace[1, forecast.YAKU.start] = 0.25
    trace[1, forecast.SCORE.start] = 0.5
    trace[1, forecast.SCORE.start + 2] = -0.5
    adjusted = terms()
    np.testing.assert_allclose(
        adjusted["completion_yaku_loss"],
        raw["completion_yaku_loss"] - 0.25 / 184,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        adjusted["completion_score_loss"],
        raw["completion_score_loss"] + 0.05,
        rtol=1e-6,
    )


def test_route_forecast_uses_first_witness_in_either_mode():
    yaku = np.full((4, 4, 2, 23), -1, np.int8)
    yaku[0, 0, 1, 1] = 1
    yaku[1, 0, 0, 21] = 1
    yaku[2, 0, 1, 19] = 1
    yaku[3, 1, 0, 1] = 1
    np.testing.assert_array_equal(
        forecast.route_target(tf.constant(yaku)), np.eye(4, 3)
    )
