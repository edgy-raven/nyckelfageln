"""Action-boundary labels distinguish immediate endings from later play."""

import hashlib
import json
import pathlib
import types

import numpy
import pytest
import tensorflow as tf

from log_dataset import (
    _native_collection,
    boundary_outcomes,
    records,
    replay,
    scoring,
    training_data,
)
from model import joint_settlement, payment_scoring


def test_joint_boundary_contract_and_cut_call_resolution():
    assert boundary_outcomes.EVENTS == joint_settlement.EVENTS
    cut = {"type": "dahai", "actor": 0}
    ron = {"type": "hora", "actor": 1, "target": 0}
    other_ron = {"type": "hora", "actor": 2, "target": 0}
    resolve = boundary_outcomes.resolve
    expected = boundary_outcomes.EVENT_INDEX[0, 0, 6, 0]
    assert (
        resolve([cut, ron, other_ron], actor=0, start_index=0, phase=0)
        == expected
    )
    assert (
        resolve(
            [cut, {"type": "tsumo", "actor": 1}, ron],
            actor=0,
            start_index=0,
            phase=0,
        )
        == 0
    )
    assert (
        resolve(
            [{"type": "reach", "actor": 0}, cut, ron, other_ron],
            actor=0,
            start_index=0,
            phase=3,
        )
        == expected
    )
    # The same actor's accepted call includes its follow-up discard.
    assert (
        resolve(
            [{"type": "pon", "actor": 0}, cut, ron, other_ron],
            actor=0,
            start_index=0,
            phase=1,
            action=223,
        )
        == expected
    )
    # A competing ron can prevent that intended call entirely.
    preempted = [{"type": "hora", "actor": 2, "target": 3}]
    assert (
        resolve(preempted, actor=0, start_index=0, phase=1, action=223)
        == boundary_outcomes.EVENT_INDEX[0, 3, 4, 0]
    )
    assert (
        resolve(
            [{"type": "pon", "actor": 3}, cut, ron],
            actor=0,
            start_index=0,
            phase=1,
            action=223,
        )
        == 0
    )


def test_pass_boundaries_and_draw_types():
    resolve = boundary_outcomes.resolve
    cut = {"type": "dahai", "actor": 0}
    ron = {"type": "hora", "actor": 1, "target": 0}
    for phase in (2, 4):
        assert (
            resolve(
                [cut, ron],
                actor=0,
                start_index=0,
                phase=phase,
                action=260,
                win_action=0,
            )
            == 0
        )
    assert (
        resolve(
            [{"type": "kakan", "actor": 0}, ron],
            actor=0,
            start_index=0,
            phase=2,
            action=261,
        )
        == boundary_outcomes.EVENT_INDEX[0, 0, 2, 0]
    )
    abort = [cut, {"type": "reach_accepted", "actor": 0}, {"type": "ryukyoku"}]
    assert (
        resolve(
            abort,
            actor=0,
            start_index=0,
            phase=0,
            ending={"round_end_kind": 3},
        )
        == boundary_outcomes.EVENT_INDEX[3, -1, 0, 16]
    )
    assert (
        resolve(
            abort,
            actor=0,
            start_index=0,
            phase=0,
            ending={"round_end_kind": 2, "round_end_tenpai": [0, 1, 0, 1]},
        )
        == boundary_outcomes.EVENT_INDEX[2, -1, 0, 10]
    )
    with pytest.raises(ValueError, match="Incomplete action resolution"):
        resolve([cut], actor=0, start_index=0, phase=0)


def test_replayed_boundaries_are_labels_only_and_roundtrip():
    events = json.loads(
        pathlib.Path(__file__)
        .parent.joinpath("fixtures/model/payment_dealer_90fu.json")
        .read_text()
    )
    rows = list(replay.Replay("boundary-labels", events).observations())
    raw = [records.serialize_observation(row) for row in rows]
    features, labels = records.parse_batch(raw)
    numpy.testing.assert_array_equal(
        labels["boundary_event"], [row.boundary_event for row in rows]
    )
    assert "boundary_event" not in features
    assert any(row.boundary_event > 0 for row in rows)
    assert any(row.boundary_event == 0 for row in rows)
    # Legacy records stay distinguishable from explicitly observed survival.
    example = tf.train.Example.FromString(raw[0])
    del example.features.feature[records.BOUNDARY_FIELD]
    _, missing = records.parse_batch([example.SerializeToString()])
    assert missing["boundary_event"].numpy().tolist() == [-1]
    parsed = tf.io.parse_example(
        raw[:1],
        {
            name: field
            for name, field in records.parse_fields().items()
            if name != records.BOUNDARY_FIELD
        },
    )
    _, manual = records.decode_batch(parsed)
    assert manual["boundary_event"].numpy().tolist() == [-1]


def test_aligned_sidecar_attaches_before_partition_selection(
    tmp_path, monkeypatch
):
    data = tmp_path / "data"
    sidecar = tmp_path / "boundary"
    data.mkdir()
    sidecar.mkdir()
    path = "train-00000.tfrecord.gz"
    with tf.io.TFRecordWriter(str(data / path), options="GZIP") as writer:
        for partition in (0, 7, 1):
            example = tf.train.Example()
            example.features.feature[
                "critic/partition"
            ].int64_list.value.append(partition)
            writer.write(example.SerializeToString())
    summary = {
        "critic_scoring_states": [list(s) for s in payment_scoring.SCORES],
        "critic_auxiliary": training_data.AUXILIARY,
        "critic_bonus_han": list(scoring.BONUS_HAN),
        "input_schema": _native_collection.INPUTS,
        "label_schema": records.LABELS,
        "reference_schema": records.REFERENCE_INPUTS,
        "validation_sample": training_data.VALIDATION_SAMPLE,
        "shard_manifest": [{"path": path}],
    }
    serialized = json.dumps(summary).encode()
    (data / "dataset_summary.json").write_bytes(serialized)
    label_path = "train-00000.boundary.bin"
    (sidecar / label_path).write_bytes(bytes([0, 45, 6]))
    (sidecar / "complete.json").write_text(
        json.dumps(
            {
                "dataset_summary_sha256": hashlib.sha256(
                    serialized
                ).hexdigest(),
                "events": boundary_outcomes.EVENTS,
                "files": [{"path": label_path, "records": 3}],
            }
        )
    )
    monkeypatch.setenv("NYCK_BOUNDARY_LABELS", str(sidecar))
    batch = next(iter(training_data.dataset(data, "train", 8)))
    parsed = tf.io.parse_example(
        batch,
        {
            records.BOUNDARY_FIELD: tf.io.FixedLenFeature([], tf.int64),
        },
    )
    assert parsed[records.BOUNDARY_FIELD].numpy().tolist() == [0, 6]
    censoring = tmp_path / "censoring"
    censoring.mkdir()
    (censoring / "complete.json").write_text(
        json.dumps(
            {
                "dataset_summary_sha256": hashlib.sha256(
                    serialized
                ).hexdigest(),
                "boundary_complete_sha256": hashlib.sha256(
                    (sidecar / "complete.json").read_bytes()
                ).hexdigest(),
                "files": [{"path": path, "excluded_offsets": [2]}],
            }
        )
    )
    monkeypatch.setenv("NYCK_BOUNDARY_CENSORING", str(censoring))
    batch = next(iter(training_data.dataset(data, "train", 8)))
    parsed = tf.io.parse_example(
        batch, {records.BOUNDARY_FIELD: tf.io.FixedLenFeature([], tf.int64)}
    )
    assert parsed[records.BOUNDARY_FIELD].numpy().tolist() == [0]
    counted = training_data.dataset(data, "train", 1, with_censor_counts=True)
    assert [(len(raw), int(n)) for raw, n in counted] == [(1, 0), (0, 1)]

    # An embedded exclusion in the validation partition must not be counted.
    monkeypatch.delenv("NYCK_BOUNDARY_LABELS")
    monkeypatch.delenv("NYCK_BOUNDARY_CENSORING")
    with tf.io.TFRecordWriter(str(data / path), options="GZIP") as writer:
        for partition, excluded in [(1, 0), (7, 1), (2, 1), (0, 0)]:
            example = tf.train.Example()
            fields = example.features.feature
            fields["critic/partition"].int64_list.value.append(partition)
            fields["meta/censored"].int64_list.value.append(excluded)
            writer.write(example.SerializeToString())
    counted = training_data.dataset(data, "train", 2, with_censor_counts=True)
    pairs = list(counted)
    assert [(len(raw), int(n)) for raw, n in pairs] == [(1, 1), (1, 0)]
    natural = next(iter(training_data.dataset(data, "train", 8)))
    numpy.testing.assert_array_equal(
        tf.concat([raw for raw, _ in pairs], axis=0), natural
    )


def test_proven_triple_ron_emits_wins_without_invented_call_passes():
    events = json.loads(
        pathlib.Path(__file__)
        .parent.joinpath("fixtures/model/triple_ron_abort.json")
        .read_text()
    )
    state = replay.Replay("triple-ron", events)
    for index, event in state.replay_events():
        if index == 46:
            break
    assert event["type"] == "dahai"
    assert replay.triple_ron_claims(state, 46, 47) == (1, 2, 3)
    assert replay.recorded_win_choices(state, 46, 47) == {
        actor: (1, 47) for actor in (1, 2, 3)
    }
    decisions = list(replay.Replay("triple-ron", events).policy_decisions())
    assert [
        (actor, phase) for index, actor, phase, _, _ in decisions if index == 46
    ] == [(1, "WIN"), (2, "WIN"), (3, "WIN")]
    observations = list(replay.Replay("triple-ron", events).observations())
    winners = [row for row in observations if row.win_action == 1]
    assert len(winners) == 3
    assert all(row.boundary_event == 45 for row in winners)
    assert any(
        row.actor == 0 and row.discard_action >= 0 and row.boundary_event == 45
        for row in observations
    )

    # All three opponents remain legally able to ron. A competing public
    # ending makes the unannotated abort ambiguous, so no claims are inferred.
    public = {
        name: getattr(state, name)
        for name in (
            "events",
            "rivers",
            "declared",
            "live_wall",
            "meld_events",
            "legal_observation",
        )
    }
    for changed in (
        {"live_wall": 0},
        {"declared": [True] * 4},
        {
            "meld_events": [
                [{"type": "ankan"}] * 2,
                [{"type": "ankan"}] * 2,
                [],
                [],
            ]
        },
        {"rivers": [[{"pai": "E"}]] * 4, "meld_events": [[], [], [], []]},
    ):
        ambiguous = types.SimpleNamespace(**(public | changed))
        assert replay.triple_ron_claims(ambiguous, 46, 47) == ()
    last_wall = types.SimpleNamespace(**(public | {"live_wall": 0}))
    assert replay.recorded_win_choices(last_wall, 46, 47) == {}
    events[47]["reason"] = "exhaustive_draw"
    assert replay.recorded_win_choices(last_wall, 46, 47) == {
        actor: (0, 46) for actor in (1, 2, 3)
    }
    events[47]["reason"] = "sancha_hou"
    explicit = types.SimpleNamespace(**(public | {"live_wall": 0}))
    assert replay.triple_ron_claims(explicit, 46, 47) == (1, 2, 3)
