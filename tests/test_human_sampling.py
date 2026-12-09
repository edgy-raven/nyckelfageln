"""Live human focus preserves natural reporting and replica budgets."""

import json
import types

import numpy
import pytest
import tensorflow as tf

from training import human_sampling


def serialized_records(count):
    rows = []
    for value in range(count):
        rows.append(
            tf.train.Example(
                features=tf.train.Features(
                    feature={
                        "meta/game_id": tf.train.Feature(
                            bytes_list=tf.train.BytesList(
                                value=[str(value).encode()]
                            )
                        ),
                        "meta/kyoku_id": tf.train.Feature(
                            bytes_list=tf.train.BytesList(value=[b"E1-0"])
                        ),
                        "meta/decision_index": tf.train.Feature(
                            int64_list=tf.train.Int64List(value=[value])
                        ),
                        "meta/actor": tf.train.Feature(
                            int64_list=tf.train.Int64List(value=[0])
                        ),
                    }
                )
            ).SerializeToString()
        )
    return rows


def decode(raw):
    return {
        "id": tf.io.parse_example(
            raw,
            {
                "meta/decision_index": tf.io.FixedLenFeature([], tf.int64),
            },
        )["meta/decision_index"]
    }


def test_live_focus_refresh_and_uneven_replica_tail(tmp_path, monkeypatch):
    rows = serialized_records(8)
    (tmp_path / "dataset_summary.json").write_text(
        json.dumps(
            {
                "shard_manifest": [
                    {"counts": [5, 0, 0, 0, 0, 0, 0]},
                    {"counts": [3, 0, 0, 0, 0, 0, 0]},
                ]
            }
        )
    )

    def dataset(**kwargs):
        return tf.data.Dataset.from_tensor_slices(
            rows[:5] if kwargs["rank"] == 0 else rows[5:]
        ).batch(kwargs["batch_size"])

    focus_parity = 0

    def classify(batch, source, score):
        categories = numpy.zeros((len(batch["id"]), 6), bool)
        categories[:, 0] = batch["id"].numpy() % 2 == focus_parity
        actions = numpy.zeros((len(batch["id"]), 150), bool)
        actions[:, 0] = categories[:, 0]
        gaps = numpy.where(categories, batch["id"].numpy()[:, None], -numpy.inf)
        return categories, actions, gaps

    monkeypatch.setattr(human_sampling.training_data, "dataset", dataset)
    monkeypatch.setattr(human_sampling.root_selection, "classify", classify)
    for rank in (0, 1):
        stream = human_sampling.batches(
            data=tmp_path,
            group=types.SimpleNamespace(rank=rank, replicas=2),
            batch_size=4,
            seed=941,
            decode=decode,
            source=None,
            score=None,
        )
        count = natural_count = 0
        for batch in stream:
            local_count = int(batch["local_count"])
            ids = batch["id"].numpy()[:local_count]
            natural = batch["natural"].numpy()[:local_count]
            numpy.testing.assert_array_equal(
                natural, (count + numpy.arange(local_count)) % 2 == 0
            )
            assert ((ids < 5) if rank == 0 else (ids >= 5)).all()
            assert (ids[~natural] % 2 == focus_parity).all()
            numpy.testing.assert_array_equal(
                batch["focus_categories"].numpy()[:local_count, 0],
                ids % 2 == focus_parity,
            )
            assert not batch["focus_categories"].numpy()[local_count:].any()
            assert not batch["natural"].numpy()[local_count:].any()
            assert (
                batch["focus_assignment"].numpy()[:local_count][~natural] == 0
            ).all()
            assert (batch["focus_assignment"].numpy()[local_count:] == -1).all()
            assert numpy.isneginf(
                batch["focus_gaps"].numpy()[local_count:]
            ).all()
            count += local_count
            natural_count += int(natural.sum())
            focus_parity = 1 - focus_parity
        assert count == (5, 3)[rank]
        assert natural_count == (3, 2)[rank]
    focus_parity = 2
    stream = human_sampling.batches(
        data=tmp_path,
        group=types.SimpleNamespace(rank=0, replicas=2),
        batch_size=4,
        seed=941,
        decode=decode,
        source=None,
        score=None,
    )
    with pytest.raises(ValueError, match="No collector-category focused"):
        next(stream)


def test_focused_half_balances_categories_and_chooses_largest_q(
    tmp_path, monkeypatch
):
    (tmp_path / "dataset_summary.json").write_text(
        json.dumps(
            {
                "shard_manifest": [{"counts": [12, 0, 0, 0, 0, 0, 0]}],
            }
        )
    )
    rows = serialized_records(12)

    def dataset(**kwargs):
        return tf.data.Dataset.from_tensor_slices(rows).batch(
            kwargs["batch_size"]
        )

    def classify(batch, source, score):
        ids = batch["id"].numpy()
        categories = numpy.arange(6)[None, :] == ids[:, None] % 6
        actions = numpy.zeros((len(ids), 150), bool)
        actions[:, 0] = True
        gaps = numpy.where(categories, ids[:, None], -numpy.inf)
        return categories, actions, gaps

    monkeypatch.setattr(human_sampling.training_data, "dataset", dataset)
    monkeypatch.setattr(human_sampling.root_selection, "classify", classify)
    (batch,) = human_sampling.batches(
        data=tmp_path,
        group=types.SimpleNamespace(rank=0, replicas=1),
        batch_size=12,
        seed=941,
        decode=decode,
        source=None,
        score=None,
    )
    focused = ~batch["natural"].numpy()
    assert set(batch["id"].numpy()[focused]) == set(range(6, 12))
    assert sorted(batch["focus_assignment"].numpy()[focused]) == list(range(6))
    assert int(batch["global_count"]) == 12
