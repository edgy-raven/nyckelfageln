"""Fit every match before spending remaining exposures on human updates."""

import time
import zlib

import numpy as np
import tensorflow as tf

from training import (
    focus_categories,
    forecast,
    imitation,
    match_trace,
    monitor,
    partitioning,
    recorded_data,
    recorded_sampling,
    replay_mix,
)


@tf.function(input_signature=[tf.TensorSpec([None], tf.string)])
def decode(raw):
    return recorded_data.decode_records(raw)


def batch_rows(rows, paired, size, padding):
    count = len(rows)
    raw = [zlib.decompress(row[0]) for row in rows] + [padding] * (size - count)
    with tf.device("/CPU:0"):
        batch = decode(tf.constant(raw))
    trace = np.zeros((size, forecast.PACKED), np.float32)
    if count:
        trace[:count] = [row[1] for row in rows]
    batch.update(
        local_count=tf.constant(count, tf.int32),
        paired=np.arange(size) < paired,
        critic=np.arange(size) < count,
        q_adjustment=trace[:, 0],
        forecast=trace,
    )
    return batch


def fit(
    *,
    path,
    group,
    root,
    predict,
    learner,
    batch_size,
    seed,
    warmup_steps,
    exposure_budget=None,
):
    started = time.monotonic()
    configured = partitioning.configured_sizes(batch_size, group.replicas)
    sizes = np.array(
        configured or [batch_size // group.replicas] * group.replicas
    )
    size = int(sizes[group.rank])
    local = match_trace.prepare(
        path, group=group, root=root, predict=predict, sizes=sizes
    )
    if local is None:
        return
    n = sum(map(len, local))
    counts = group.sum_counts(
        tf.constant(
            [n, n - len(local), n],
            tf.int32,
        )
    ).numpy()
    steps = int(group.maximum(tf.constant((n + size - 1) // size, tf.int32)))
    if exposure_budget is not None and counts[0] >= exposure_budget:
        raise ValueError("Match would exhaust the human pass")
    padding = recorded_sampling.padding_record()
    scan_seconds = time.monotonic() - started
    optimizer = learner.match_optimizer
    first = int(optimizer.iterations.numpy())
    totals = {}
    focused = set()
    updates = 0

    def sweep(units, length, index):
        nonlocal updates
        shuffle = seed + group.rank + index * group.replicas
        for rows, paired in replay_mix.schedule(units, size, length, shuffle):
            batch = batch_rows(rows, paired, size, padding)
            if index == 0:
                eligible = focus_categories.classify(batch).any(axis=1)
                focused.update(id(r) for r, ok in zip(rows, eligible) if ok)
            optimizer.learning_rate.assign(
                imitation.MATCH_LEARNING_RATE
                * min((first + updates + 1) / warmup_steps, 1.0)
            )
            metrics = group.update("match", batch, root)
            if metrics is None:
                return False
            updates += 1
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + float(value)
        return True

    if not sweep(local, steps, 0):
        return
    # Keep a pair together if either side qualified on the first sweep.
    focus = [unit for unit in local if any(id(row) in focused for row in unit)]
    nf = sum(map(len, focus))
    focus_counts = group.sum_counts(
        tf.constant(
            [
                nf,
                nf - len(focus),
                nf,
            ],
            tf.int32,
        )
    ).numpy()
    # Confirmation and R1 games take priority over repeating any row.
    plan = ["all", "focus", "focus", "all"]
    if exposure_budget is not None:
        if 2 * (counts[0] + focus_counts[0]) >= exposure_budget:
            plan = ["all", "focus"]
        if counts[0] + focus_counts[0] >= exposure_budget:
            plan = ["all"]
    exposures = plan.count("all") * counts + plan.count("focus") * focus_counts
    focus_steps = int(
        group.maximum(tf.constant((nf + size - 1) // size, tf.int32))
    )
    if not focus_steps:
        raise ValueError("No focused replay decisions")

    for index, mode in enumerate(plan[1:], 1):
        units, length = (
            (focus, focus_steps) if mode == "focus" else (local, steps)
        )
        if not sweep(units, length, index):
            return
    trained = int(totals.pop("trained_positions"))
    if (
        trained != exposures[0]
        or not trained
        or not np.isfinite(list(totals.values())).all()
    ):
        raise ValueError("Invalid match updates or missing training rows")
    result = dict(
        rows=trained,
        sweeps=plan,
        pairs=int(exposures[1]),
        critic=int(exposures[2]),
        source=dict(zip(("rows", "pairs", "critic"), map(int, counts))),
        focus=dict(zip(("rows", "pairs", "critic"), map(int, focus_counts))),
        steps=updates,
        seed=seed,
        seconds=time.monotonic() - started,
        scan_seconds=scan_seconds,
        means={k: v / updates for k, v in totals.items()},
    )
    if group.chief:
        monitor.write_json(root / f"fit-{path.stem}.json", result)
    return result
