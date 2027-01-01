"""Natural and focused recorded sampling with exact replica budgets."""

import concurrent.futures
import contextlib
import queue
import threading
import types

import numpy
import tensorflow as tf

from log_dataset import dataset_archive, records, training_data
from training import (
    MATCHES_PER_CYCLE,
    focus_categories,
    partitioning,
    self_play,
)


def padding_record():
    """A legal fresh-game discard with no hypothetical accepted calls."""
    initial = self_play.initial_features(0)
    features = {
        name: value[:0] if name.startswith("post_call_") else value[0]
        for name, value in initial.items()
    }
    labels = {
        name: numpy.zeros(spec["shape"], spec["dtype"])
        for name, spec in records.LABELS.items()
    }
    for name in (
        "win_action",
        "riichi_action",
        "response_action",
        "kan_action",
    ):
        labels[name] = -1
    discard = int(numpy.flatnonzero(features["discard_action_legal"])[0])
    labels["discard_action"] = discard
    example = tf.train.Example.FromString(
        records.serialize_observation(
            types.SimpleNamespace(
                features=features,
                reference_inputs={
                    name: numpy.zeros(spec["shape"], spec["dtype"])
                    for name, spec in records.REFERENCE_INPUTS.items()
                },
                game_id="padding",
                kyoku_id="E1-0",
                decision_index=0,
                actor=0,
                **labels,
            )
        )
    )
    # Padding carries no training mass, but must satisfy the label schema.
    example.features.feature["label/boundary_event"].int64_list.value.append(0)
    return example.SerializeToString()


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


def category_pools(stream):
    for candidates, batch in stream:
        yield candidates.numpy(), focus_categories.classify(batch)


def layout(data, group, batch_size, shard_limit=None, *, stripe=None):
    if batch_size < group.replicas:
        raise ValueError("Recorded batch size must cover every replica")
    summary = dataset_archive.summary(data)
    manifest = summary["shard_manifest"]
    configured = partitioning.configured_sizes(batch_size, group.replicas)
    if configured is None:
        base, extra = divmod(batch_size, group.replicas)
        sizes = base + (numpy.arange(group.replicas) < extra)
        local_size = int(sizes.max())
        assigned = [
            range(rank, len(manifest), group.replicas)
            for rank in range(group.replicas)
        ]
    else:
        sizes = numpy.array(configured)
        local_size = configured[group.rank]
        assigned = partitioning.assign_shards(manifest, configured)
    if stripe is not None:
        assigned = [indices[stripe::MATCHES_PER_CYCLE] for indices in assigned]
    if shard_limit:
        assigned = [indices[:shard_limit] for indices in assigned]
    counts = numpy.array(
        [
            sum(sum(manifest[i]["counts"][:7]) for i in indices)
            for indices in assigned
        ]
    )
    return assigned, sizes, local_size, counts


def _batches(
    *,
    data,
    group,
    batch_size,
    seed,
    decode,
    exposure_budget=None,
    shard_limit=None,
    stripe=None,
):
    """Alternate natural and focused rows without stale eligibility."""
    assigned, sizes, local_size, counts = layout(
        data, group, batch_size, shard_limit, stripe=stripe
    )
    if min(counts) == 0:
        raise ValueError("Each replica needs at least one training record")
    if exposure_budget is not None:
        assert 0 < exposure_budget <= counts.sum()
        counts = counts * exposure_budget // counts.sum()
        counts[: exposure_budget - counts.sum()] += 1
    steps = max((counts + sizes - 1) // sizes)
    decode_records = tf.function(
        lambda raw: decode_batch(raw, decode),
        input_signature=[tf.TensorSpec([None], tf.string)],
    )
    streams = []
    padding = padding_record()
    with tf.device("/CPU:0"):
        for category in range(2):
            stream = training_data.dataset(
                root=data,
                partition="train",
                batch_size=1024,
                rank=group.rank,
                replicas=group.replicas,
                shard_indices=assigned[group.rank],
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
            if category == 0:
                stream = stream.batch(local_size).prefetch(2)
            else:
                stream = (
                    stream.batch(2 * local_size)
                    .map(
                        lambda raw: (raw, decode_records(raw)),
                        num_parallel_calls=2,
                    )
                    .prefetch(2)
                )
            streams.append(iter(stream))
    pools = category_pools(streams[1])
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:

        def request(step):
            count = int(
                numpy.clip(
                    counts[group.rank] - step * sizes[group.rank],
                    0,
                    sizes[group.rank],
                )
            )
            focused = int(
                numpy.sum((step * sizes[group.rank] + numpy.arange(count)) % 2)
            )
            if not focused:
                return None
            return executor.submit(next, pools)

        pending = request(0)
        try:
            natural_records = numpy.empty(0, dtype=object)
            for step in range(steps):
                valid_counts = numpy.clip(counts - step * sizes, 0, sizes)
                count = int(valid_counts[group.rank])
                natural = (numpy.arange(local_size) < count) & (
                    (step * sizes[group.rank] + numpy.arange(local_size)) % 2
                    == 0
                )
                raw = [None] * local_size
                category_masks = numpy.zeros(
                    (local_size, len(focus_categories.CATEGORIES)), bool
                )
                assignments = numpy.full(local_size, -1, numpy.int32)
                positions = numpy.flatnonzero(natural)
                if len(positions):
                    if len(natural_records) < len(positions):
                        natural_records = numpy.concatenate(
                            [natural_records, next(streams[0]).numpy()]
                        )
                    selected = natural_records[: len(positions)]
                    natural_records = natural_records[len(positions) :]
                    for position, record in zip(positions, selected):
                        raw[position] = record
                positions = numpy.flatnonzero(~natural[:count])
                pool = []
                scanned = 0
                while sum(len(part[0]) for part in pool) < len(positions):
                    if pending is None:
                        pending = request(step)
                    candidates, categories = pending.result()
                    pending = None
                    eligible = numpy.flatnonzero(categories.any(axis=1))
                    scanned = 0 if len(eligible) else scanned + len(candidates)
                    if scanned >= counts[group.rank]:
                        raise ValueError(
                            "No public-category focused records "
                            "in learner shard"
                        )
                    pool.append((candidates[eligible], categories[eligible]))
                if step + 1 < steps:
                    pending = request(step + 1)
                if len(positions):
                    candidates, categories = [
                        numpy.concatenate(parts) for parts in zip(*pool)
                    ]
                    selected, assigned = focus_categories.choose(
                        categories,
                        len(positions),
                        seed + step * group.replicas + group.rank,
                    )
                    category_masks[positions] = categories[selected]
                    assignments[positions] = assigned
                    for position, record in zip(
                        positions, candidates[selected]
                    ):
                        raw[position] = record
                # Zero-mass rows keep a fixed board and no accepted-call work.
                raw[count:] = [padding] * (local_size - count)
                with tf.device("/CPU:0"):
                    batch = {
                        **decode_records(raw),
                        "local_count": tf.constant(count, tf.int32),
                        "global_count": tf.constant(
                            valid_counts.sum(), tf.int64
                        ),
                        "natural": tf.constant(natural),
                        "focus_categories": tf.constant(category_masks),
                        "focus_assignment": tf.constant(assignments),
                    }
                yield batch
        finally:
            executor.submit(pools.close).result()


def batches(**arguments):
    """Keep at most two completed batches ahead of the learner."""
    ready = queue.Queue(maxsize=2)
    stopped = threading.Event()

    def put(value):
        while not stopped.is_set():
            try:
                ready.put(value, timeout=0.1)
                return
            except queue.Full:
                pass

    def produce():
        try:
            with contextlib.closing(_batches(**arguments)) as stream:
                for batch in stream:
                    put((batch, None))
                    if stopped.is_set():
                        break
            put((None, None))
        except BaseException as error:
            put((None, error))

    worker = threading.Thread(
        target=produce, name="recorded-batch-prefetch", daemon=True
    )
    worker.start()
    try:
        while True:
            batch, error = ready.get()
            if error is not None:
                raise error
            if batch is None:
                break
            yield batch
    finally:
        stopped.set()
        worker.join(timeout=1)
        if worker.is_alive():
            worker.join(timeout=30)
        assert not worker.is_alive(), "Focus preparation failed to stop"
