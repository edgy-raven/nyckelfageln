"""Current-hand critic records from completed evaluation match logs."""

import argparse
import concurrent.futures
import functools
import gzip
import json
import multiprocessing
import os
import pathlib

import numpy
import tensorflow as tf

from log_dataset import (
    records,
    replay,
    replay_outcomes,
    scoring,
    training_data,
)
from model import critic
from training import auxiliary, evaluate, fixed_reference, restoration


def game_records(path, reference_policy):
    """Label all recoverable choices in a completed four-seat match."""
    path = pathlib.Path(path)
    with gzip.open(path, "rt") as stream:
        events = [json.loads(line) for line in stream]
    replay_outcomes.normalize_draw_payments(events)
    replay_outcomes.normalize_recorded_endings(events)
    starts = [
        index
        for index, event in enumerate(events)
        if event["type"] == "start_kyoku"
    ]
    raw = []
    requests = []
    for start, end in zip(starts, starts[1:] + [len(events)]):
        state = replay.Replay(path.stem, events[start:end])
        target = {
            "payment": replay_outcomes.terminal_payments(state.events),
            "bonus": numpy.full((4, 4, 4), -1, numpy.int16),
            "score": numpy.full(
                (4, 4, 4, len(scoring.BONUS_HAN)), -1, numpy.int16
            ),
        }
        for observation in state.observations():
            raw.append(training_data.serialize(observation, target))
            requests.append(
                (
                    start + state.event_index,
                    observation.actor,
                    observation.features["decision_phase"],
                )
            )
    packed, labels = records.parse_batch(raw)
    heads, _, legal = restoration.policy_choices(packed, labels)
    probabilities = reference_policy.distribution(
        events, requests, heads.numpy(), legal.numpy()
    )
    for value, probability in zip(raw, probabilities, strict=True):
        example = tf.train.Example.FromString(value)
        example.features.feature[
            "reference_log_probability"
        ].bytes_list.value.append(probability.astype(numpy.float32).tobytes())
        yield example.SerializeToString()


@functools.cache
def load_reference(directory):
    tf.config.set_visible_devices([], "GPU")
    return fixed_reference.Policy(directory)


def write_shard(task):
    path, games, reference = task
    reference_policy = load_reference(reference)
    positions = 0
    with tf.io.TFRecordWriter(str(path) + ".partial", options="GZIP") as writer:
        for game in games:
            for raw in game_records(game, reference_policy):
                writer.write(raw)
                positions += 1
    pathlib.Path(str(path) + ".partial").replace(path)
    return {
        "path": path.name,
        "games": len(games),
        "positions": positions,
        "reference_policy": reference_policy.provenance,
    }


def decode_records(raw):
    """Chosen critic action, observed payments and supervised belief labels."""
    parsed = tf.io.parse_example(
        raw,
        {
            **records.parse_fields(),
            "reference_log_probability": tf.io.FixedLenFeature([], tf.string),
        },
    )
    features, labels = records.decode_batch(parsed)
    head, _, legal = restoration.policy_choices(features, labels)
    return {
        "head": head,
        "legal": legal,
        "features": features,
        "labels": {name: labels[name] for name in auxiliary.LABELS},
        "reference_log_probability": tf.reshape(
            tf.io.decode_raw(
                parsed["reference_log_probability"],
                tf.float32,
            ),
            [-1, 150],
        ),
        "chosen": critic.chosen_actions(features, labels),
        "ending_kind": labels["round_end_kind"],
        "ending_source": labels["round_end_source"],
        "ending_tenpai": labels["round_end_tenpai"],
        "payment_points": tf.gather(
            tf.reshape(labels["terminal_payment"], [-1, 64]),
            numpy.ravel_multi_index(numpy.asarray(scoring.CELLS).T, (4, 4, 4)),
            axis=1,
        ),
    }


def batches(output, batch_size, seed, decode=decode_records):
    """One finite shuffled pass, including every row in the final batch."""
    output = pathlib.Path(output)
    manifest = json.loads((output / "dataset.json").read_text())
    if manifest["auxiliary_labels"] != list(auxiliary.LABELS):
        raise ValueError("Rebuild match records with supervised belief labels")
    return (
        tf.data.Dataset.from_tensor_slices(
            [str(output / row["path"]) for row in manifest["shards"]]
        )
        .shuffle(len(manifest["shards"]), seed=seed)
        .interleave(
            lambda path: tf.data.TFRecordDataset(path, compression_type="GZIP"),
            cycle_length=8,
            block_length=64,
            num_parallel_calls=4,
            deterministic=True,
        )
        .shuffle(8192, seed=seed)
        .batch(batch_size)
        .map(decode, num_parallel_calls=2)
        .prefetch(2)
    )


def build(matches, output, workers, reference):
    """Convert the completed evaluator manifest in isolated CPU workers."""
    matches = pathlib.Path(matches)
    output = pathlib.Path(output)
    manifest = evaluate.match_manifest(matches)
    paths = [
        matches / game["replay"]
        for game in evaluate.indexed_games(matches, manifest)
    ]
    output.mkdir(parents=True)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        shards = list(
            pool.map(
                write_shard,
                [
                    (
                        output / f"train-{start // 100:04d}.tfrecord.gz",
                        paths[start : start + 100],
                        reference,
                    )
                    for start in range(0, len(paths), 100)
                ],
            )
        )
    reference_policy = shards[0].pop("reference_policy")
    assert all(
        row.pop("reference_policy") == reference_policy for row in shards[1:]
    )
    result = {
        "games": len(paths),
        "positions": sum(row["positions"] for row in shards),
        "auxiliary_labels": list(auxiliary.LABELS),
        "reference_policy": reference_policy,
        "reference_log_probability": {"dtype": "float32", "shape": [150]},
        "shards": shards,
    }
    (output / "dataset.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=os.process_cpu_count())
    parser.add_argument("--reference", required=True)
    arguments = parser.parse_args()
    print(
        json.dumps(
            build(
                arguments.matches,
                arguments.output,
                arguments.workers,
                arguments.reference,
            )
        )
    )
