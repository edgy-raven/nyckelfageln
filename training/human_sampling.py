"""Live collector-category sampling for human imitation examples."""

import json
import pathlib

import numpy
import tensorflow as tf

from log_dataset import training_data
from training import root_selection


def decode_batch(raw, decode):
    batch = decode(raw)
    metadata = tf.io.parse_example(
        raw,
        {
            "meta/" + name: tf.io.FixedLenFeature([], dtype)
            for name, dtype in (
                ("game_id", tf.string),
                ("kyoku_id", tf.string),
                ("decision_index", tf.int64),
                ("actor", tf.int64),
            )
        },
    )
    batch["metadata"] = {
        name.removeprefix("meta/"): value for name, value in metadata.items()
    }
    return batch


def batches(*, data, group, batch_size, seed, decode, source, score):
    """Alternate natural and live-focused rows without stale eligibility."""
    if batch_size < group.replicas:
        raise ValueError("Expert batch size must cover every replica")
    summary = json.loads(
        (pathlib.Path(data) / "dataset_summary.json").read_text()
    )
    counts = numpy.array(
        [
            sum(
                sum(row["counts"][:7])
                for row in summary["shard_manifest"][rank :: group.replicas]
            )
            for rank in range(group.replicas)
        ]
    )
    if min(counts) == 0:
        raise ValueError("Each replica needs at least one training record")
    sizes = numpy.array(
        [
            batch_size // group.replicas + (rank < batch_size % group.replicas)
            for rank in range(group.replicas)
        ]
    )
    steps = max((counts + sizes - 1) // sizes)
    streams = []
    with tf.device("/CPU:0"):
        for category in range(2):
            stream = training_data.dataset(
                root=data,
                partition="train",
                batch_size=1024,
                rank=group.rank,
                replicas=group.replicas,
                seed=seed + category,
            )
            stream = (
                stream.unbatch()
                .shuffle(
                    8192,
                    seed=seed + category,
                    reshuffle_each_iteration=category == 0,
                )
                .repeat()
            )
            streams.append(
                iter(
                    (
                        stream if category == 0 else stream.batch(max(sizes))
                    ).as_numpy_iterator()
                )
            )
    for step in range(steps):
        valid_counts = numpy.clip(counts - step * sizes, 0, sizes)
        count = int(valid_counts[group.rank])
        natural = (numpy.arange(max(sizes)) < count) & (
            (step * sizes[group.rank] + numpy.arange(max(sizes))) % 2 == 0
        )
        raw = [None] * max(sizes)
        category_masks = numpy.zeros(
            (max(sizes), len(root_selection.CATEGORIES)), bool
        )
        action_masks = numpy.zeros((max(sizes), 150), bool)
        category_gaps = numpy.full(
            (max(sizes), len(root_selection.CATEGORIES)), -numpy.inf
        )
        assignments = numpy.full(max(sizes), -1, numpy.int32)
        positions = numpy.flatnonzero(natural)
        if len(positions):
            selected = [next(streams[0]) for _ in positions]
            with tf.device("/CPU:0"):
                batch = decode_batch(selected, decode)
            categories, actions, gaps = root_selection.classify(
                batch, source, score
            )
            category_masks[positions] = categories
            action_masks[positions] = actions
            category_gaps[positions] = gaps
            for position, record in zip(positions, selected):
                raw[position] = record
        positions = numpy.flatnonzero(~natural[:count])
        pool = []
        scanned = 0
        while sum(len(part[0]) for part in pool) < len(positions):
            candidates = next(streams[1])
            with tf.device("/CPU:0"):
                batch = decode_batch(candidates, decode)
            categories, actions, gaps = root_selection.classify(
                batch, source, score
            )
            eligible = numpy.flatnonzero(categories.any(axis=1))
            scanned = 0 if len(eligible) else scanned + len(candidates)
            if scanned >= counts[group.rank]:
                raise ValueError(
                    "No collector-category focused records in learner shard"
                )
            pool.append(
                (
                    candidates[eligible],
                    categories[eligible],
                    actions[eligible],
                    gaps[eligible],
                )
            )
        if len(positions):
            candidates, categories, actions, gaps = [
                numpy.concatenate(parts) for parts in zip(*pool)
            ]
            selected, assigned = root_selection.choose(
                gaps, len(positions), seed + step * group.replicas + group.rank
            )
            category_masks[positions] = categories[selected]
            action_masks[positions] = actions[selected]
            category_gaps[positions] = gaps[selected]
            assignments[positions] = assigned
            for position, record in zip(positions, candidates[selected]):
                raw[position] = record
        # Exhausted replicas still execute collective updates with zero mass.
        if not count:
            raw[0] = next(streams[0])
        raw[count:] = [raw[max(count - 1, 0)]] * (max(sizes) - count)
        with tf.device("/CPU:0"):
            batch = {
                **decode_batch(raw, decode),
                "local_count": tf.constant(count, tf.int32),
                "global_count": tf.constant(valid_counts.sum(), tf.int64),
                "natural": tf.constant(natural),
                "focus_categories": tf.constant(category_masks),
                "focus_actions": tf.constant(action_masks),
                "focus_gaps": tf.constant(category_gaps, tf.float32),
                "focus_assignment": tf.constant(assignments),
            }
        yield batch
