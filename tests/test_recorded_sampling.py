"""Recorded sampling preserves real decoding, focus and replica tail mass."""

import contextlib
import json
import types

import numpy
import pytest
import tensorflow as tf

from training import recorded_data, recorded_sampling


def test_initial_board_padding_preserves_real_calls_at_replica_tail(
    tmp_path, monkeypatch
):
    from log_dataset import call_states, records

    padding = recorded_sampling.padding_record()
    initial, _ = records.parse_batch(tf.constant([padding]))
    base = {
        name: value.numpy()[0]
        for name, value in call_states.base(initial).items()
    }
    calls = {
        name: numpy.repeat(value[None], 4, axis=0)
        for name, value in base.items()
    }
    features = call_states.combine(
        base,
        calls,
        numpy.zeros(4, numpy.int32),
        numpy.arange(4, dtype=numpy.int32),
    )
    example = tf.train.Example.FromString(padding)
    for name, value in (
        ("feature/post_call", call_states.serialize(features)),
        (records.COMPLETION_FIELD, records.encode_completion(features)),
    ):
        example.features.feature[name].bytes_list.value[:] = [value]
    real = example.SerializeToString()
    (tmp_path / "dataset_summary.json").write_text(
        json.dumps({"shard_manifest": [{"counts": [1]}, {"counts": [5]}]})
    )
    monkeypatch.setattr(
        recorded_sampling.training_data,
        "dataset",
        lambda **kwargs: tf.data.Dataset.from_tensor_slices([real]).batch(1),
    )
    batches = list(
        recorded_sampling.batches(
            data=tmp_path,
            group=types.SimpleNamespace(rank=0, replicas=2),
            batch_size=4,
            seed=941,
            decode=recorded_data.decode_records,
        )
    )
    assert [int(batch["local_count"]) for batch in batches] == [1, 0, 0]
    assert [int(batch["global_count"]) for batch in batches] == [3, 2, 1]
    assert [len(batch["features"]["post_call_owner"]) for batch in batches] == [
        4,
        0,
        0,
    ]
    for batch in batches:
        count = int(batch["local_count"])
        for name, value in call_states.base(initial).items():
            numpy.testing.assert_array_equal(
                batch["features"][name][count:],
                numpy.repeat(value.numpy(), 2 - count, axis=0),
            )
    numpy.testing.assert_array_equal(
        batches[0]["features"]["post_call_owner"], [0] * 4
    )


def focused_records(count):
    """Real initial-board records with South-4 metadata and exact labels."""
    rows = []
    for index in range(count):
        row = tf.train.Example.FromString(recorded_sampling.padding_record())
        row.features.feature["meta/kyoku_id"].bytes_list.value[:] = [b"S4-3"]
        row.features.feature["meta/decision_index"].int64_list.value[:] = [
            index
        ]
        rows.append(row.SerializeToString())
    return rows


@pytest.mark.parametrize("budget", [3, 6])
def test_half_focus_and_uneven_replica_tails_keep_exact_budget(
    tmp_path, monkeypatch, budget
):
    rows = focused_records(6)
    (tmp_path / "dataset_summary.json").write_text(
        json.dumps(
            {
                "shard_manifest": [{"counts": [5]}, {"counts": [1]}],
            }
        )
    )
    monkeypatch.setattr(
        recorded_sampling.training_data,
        "dataset",
        lambda **kw: tf.data.Dataset.from_tensor_slices(
            rows[:5] if kw["rank"] == 0 else rows[5:]
        ).batch(kw["batch_size"]),
    )
    trained = 0
    for rank in (0, 1):
        total = focused = 0
        for batch in recorded_data.input_batches(
            data=tmp_path,
            group=types.SimpleNamespace(rank=rank, replicas=2),
            batch_size=5,
            seed=941,
            exposure_budget=budget,
        ):
            count = int(batch["local_count"])
            trained += count
            total += int(batch["global_count"])
            natural = batch["natural"].numpy()
            categories = batch["focus_categories"].numpy()
            assert not categories[natural].any()
            assert not categories[count:].any()
            assert categories[:count][~natural[:count], 4].all()
            focused += int((~natural[:count]).sum())
        assert total == budget
        # The alternating stream's odd positions belong to focus.
        local_budget = (budget * (5 if rank == 0 else 1)) // 6
        if rank == 0:
            local_budget += budget - (budget * 5 // 6 + budget // 6)
        assert focused == local_budget // 2
    assert trained == budget


def test_prefetch_propagates_missing_focus_and_closes_early(
    tmp_path, monkeypatch
):
    (tmp_path / "dataset_summary.json").write_text(
        json.dumps(
            {
                "shard_manifest": [{"counts": [20]}],
            }
        )
    )
    raw = recorded_sampling.padding_record()
    # A natural opening has no threat, riichi, late-hand or South-4 focus.
    rows = [raw]
    monkeypatch.setattr(
        recorded_sampling.training_data,
        "dataset",
        lambda **kw: tf.data.Dataset.from_tensor_slices(rows).batch(
            kw["batch_size"]
        ),
    )
    args = dict(
        data=tmp_path,
        group=types.SimpleNamespace(rank=0, replicas=1),
        batch_size=4,
        seed=941,
    )
    with pytest.raises(ValueError, match="No public-category focused records"):
        list(recorded_data.input_batches(**args))
    rows[:] = focused_records(1)
    with contextlib.closing(recorded_data.input_batches(**args)) as stream:
        batch = next(stream)
        assert int(batch["global_count"]) == 4
        numpy.testing.assert_array_equal(
            batch["natural"], [True, False, True, False]
        )
    assert stream.gi_frame is None
