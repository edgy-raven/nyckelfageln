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
        row.features.feature["feature/hands_remaining"].bytes_list.value[:] = [
            bytes(1)
        ]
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


def test_unequal_batches_use_only_assigned_shards(tmp_path, monkeypatch):
    monkeypatch.setenv("NYCK_LEARNER_BATCHES", "[4, 2]")
    rows = focused_records(8)
    manifest = [{"counts": [n]} for n in [2, 7, 1]]
    (tmp_path / "dataset_summary.json").write_text(
        json.dumps({"shard_manifest": manifest})
    )
    seen = []

    def dataset(**kw):
        seen.append((kw["rank"], kw["shard_indices"]))
        return tf.data.Dataset.from_tensor_slices(rows).batch(8)

    monkeypatch.setattr(recorded_sampling.training_data, "dataset", dataset)
    for rank, width, counts in [(0, 4, [4, 3]), (1, 2, [2, 1])]:
        batches = list(
            recorded_data.input_batches(
                data=tmp_path,
                group=types.SimpleNamespace(rank=rank, replicas=2),
                batch_size=6,
                seed=941,
            )
        )
        assert [int(b["local_count"]) for b in batches] == counts
        assert [int(b["global_count"]) for b in batches] == [6, 4]
        assert all(len(b["natural"]) == width for b in batches)
    assert seen == [(0, [1])] * 2 + [(1, [0, 2])] * 2


@pytest.mark.parametrize("sizes", ["[3]", "[2, 3]", "[0, 6]", "[true, 5]"])
def test_unequal_batch_validation(monkeypatch, sizes):
    from training import partitioning

    monkeypatch.setenv("NYCK_LEARNER_BATCHES", sizes)
    with pytest.raises(ValueError, match="global batch"):
        partitioning.configured_sizes(6, 2)


def test_excluded_seat_only_censors_its_own_training_decisions(
    tmp_path, monkeypatch
):
    from log_dataset import training_data

    manifest = [{"path": "games.gz", "validation_path": "games.gz"}]
    summary = dict(
        shard_manifest=manifest,
        critic_scoring_states=[
            list(s) for s in training_data.payment_scoring.SCORES
        ],
        critic_auxiliary=training_data.AUXILIARY,
        critic_bonus_han=list(training_data.scoring.BONUS_HAN),
        validation_sample=training_data.VALIDATION_SAMPLE,
    )
    (tmp_path / "dataset_summary.json").write_text(json.dumps(summary))
    monkeypatch.setattr(
        training_data.records, "validate_summary", lambda _: None
    )
    excluded = tmp_path / "excluded.txt"
    excluded.write_text("g:1\n")
    monkeypatch.setenv("NYCK_EXCLUDED_SEATS", str(excluded))
    rows = []
    with tf.io.TFRecordWriter(
        str(tmp_path / "games.gz"), options="GZIP"
    ) as writer:
        for game, seat, split, censored in [
            (b"g", 1, 0, 0),
            (b"g", 2, 0, 0),
            (b"h", 1, 0, 0),
            (b"h", 0, 0, 1),
            (b"g", 1, 7, 0),
        ]:
            record = tf.train.Example()
            f = record.features.feature
            f["meta/game_id"].bytes_list.value.append(game)
            f["meta/actor"].int64_list.value.append(seat)
            f["critic/partition"].int64_list.value.append(split)
            f["meta/censored"].int64_list.value.append(censored)
            rows.append(record.SerializeToString())
            writer.write(rows[-1])
    train = training_data.dataset(tmp_path, "train", 4)
    assert list(train.unbatch().as_numpy_iterator()) == rows[1:3]
    scan = training_data.dataset(tmp_path, "train", 4, with_censor_counts=True)
    [(batch, removed)] = list(scan.as_numpy_iterator())
    assert list(batch) == rows[1:3] and removed == 2
    valid = training_data.dataset(tmp_path, "validation", 4)
    assert list(valid.unbatch().as_numpy_iterator()) == rows[4:]


def test_filtered_cycle_checks_full_partition():
    from training import recorded

    args = dict(partition_size=100, eligible_positions=57)
    recorded.verify_cycle(counts=(57, 43), **args)
    with pytest.raises(ValueError, match="Incomplete"):
        recorded.verify_cycle(counts=(57, 42), **args)
    with pytest.raises(ValueError, match="Eligible count"):
        recorded.verify_cycle(counts=(58, 42), **args)
    args.update(eligible_positions=None)
    recorded.verify_cycle(counts=(57, 43), **args)


@pytest.mark.parametrize("size", [1, 2, 3, 4, 8])
def test_scan_dataset_packs_across_exclusions_and_pads_only_tail(size):
    from log_dataset import training_data

    rows = [b"a", None, None, b"b", None, b"c", b"d", b"e", None]
    source = []
    for start in range(0, len(rows), size):
        block = rows[start : start + size]
        raw = tf.constant([r for r in block if r], tf.string)
        source.append((raw, block.count(None)))
    packed = list(training_data.scan_batches(source, size, len(rows)))
    assert len(packed) == len(source)
    assert sum(n for _, n in packed) == rows.count(None)
    batches = [(x.numpy().tolist(), n) for ready, _ in packed for x, n in ready]
    assert all(len(x) == size and all(x) for x, _ in batches)
    assert all(n == size for _, n in batches[:-1])
    assert [r for x, n in batches for r in x[:n]] == [r for r in rows if r]
    with pytest.raises(ValueError, match="Incomplete"):
        list(training_data.scan_batches(source, size, len(rows) + 1))


def test_weighted_cycle_visits_each_assigned_shard_once(monkeypatch):
    from training import MATCHES_PER_CYCLE, PASSES

    assert PASSES * MATCHES_PER_CYCLE == 36
    manifest = [{"counts": [1] * 7} for _ in range(32)]
    monkeypatch.setattr(
        recorded_sampling.dataset_archive,
        "summary",
        lambda _: {"shard_manifest": manifest},
    )
    monkeypatch.delenv("NYCK_LEARNER_BATCHES", raising=False)
    group = types.SimpleNamespace(replicas=5, rank=0)
    shards = []
    for stripe in range(MATCHES_PER_CYCLE):
        assigned, _, _, counts = recorded_sampling.layout(
            None, group, 5120, stripe=stripe
        )
        assert all(counts > 0)
        shards.extend(i for rank in assigned for i in rank)
    assert sorted(shards) == list(range(len(manifest)))
