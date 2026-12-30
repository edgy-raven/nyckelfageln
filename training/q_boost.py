"""Own-seat Expected SARSA(1) corrections for recorded hands."""

import time

import numpy
import scipy.sparse
import tensorflow as tf

from log_dataset import call_states, training_data
from model import actor
from training import (
    imitation,
    monitor,
    recorded_data,
    recorded_sampling,
    restoration,
)

TRACE_BLOCK = 262144


class Corrections:
    """Compact sorted index for exact joins after sampling with replacement."""

    def __init__(self, count, *, weighted=False):
        self.groups = {}
        self.keys = numpy.empty(count, numpy.int64)
        self.values = numpy.empty(count, numpy.float32)
        self.weights = [] if weighted else None
        self.size = 0
        self.censored = 0

    def keys_for(self, metadata, count, *, insert):
        game, hand, seat, decision = (
            numpy.asarray(metadata[name])[:count]
            for name in ("game_id", "kyoku_id", "actor", "decision_index")
        )
        if numpy.any((decision < 0) | (decision >= 2**32)):
            raise ValueError("Invalid recorded decision index")
        groups = zip(game, hand, seat)
        ids = numpy.fromiter(
            (
                (self.groups.setdefault(g, len(self.groups)) for g in groups)
                if insert
                else (self.groups[g] for g in groups)
            ),
            dtype=numpy.int64,
            count=count,
        )
        return (ids << 32) | decision.astype(numpy.int64)

    def append(self, metadata, advantages):
        end = self.size + len(advantages)
        if self.weights is not None:
            # Keep only active actions. Dense Q would cost over 1 KB per row.
            self.weights.append(scipy.sparse.csr_matrix(advantages[:, 1:]))
            advantages = advantages[:, 0]
        self.keys[self.size : end] = self.keys_for(
            metadata, len(advantages), insert=True
        )
        self.values[self.size : end] = advantages
        self.size = end

    def finish(self):
        """Exclude this decision from its own adjustment to observed J."""
        if self.size + self.censored != len(self.keys) or not self.size:
            raise ValueError(
                f"Incomplete recorded Q scan: {self.size} eligible + "
                f"{self.censored} censored, expected {len(self.keys)}"
            )
        self.keys = self.keys[: self.size]
        self.values = self.values[: self.size]
        if not numpy.isfinite(self.values).all():
            raise ValueError("Nonfinite frozen advantages")
        order = numpy.argsort(self.keys)
        self.keys = self.keys[order]
        if self.weights is not None:
            self.weights = scipy.sparse.vstack(self.weights, format="csr")
            self.rows = order.astype(numpy.int32)
            if not numpy.isfinite(self.weights.data).all():
                raise ValueError("Nonfinite imitation advantages")
        if numpy.any(self.keys[1:] == self.keys[:-1]):
            raise ValueError("Duplicate recorded decision")
        self.values = self.values[order]
        del order
        # Finish whole seat-hands together. Limit the float64 prefix sums
        # and group boundaries to one block instead of the entire replica.
        start = 0
        while start < self.size:
            last = min(start + TRACE_BLOCK, self.size) - 1
            upper = self.keys[last] | 0xFFFFFFFF
            stop = numpy.searchsorted(self.keys, upper, side="right")
            groups = self.keys[start:stop] >> 32
            ends = numpy.r_[
                numpy.flatnonzero(groups[1:] != groups[:-1]), len(groups) - 1
            ]
            values = self.values[start:stop]
            cumulative = numpy.cumsum(values, dtype=numpy.float64)
            values[:] = cumulative - cumulative[ends[groups - groups[0]]]
            start = stop

    def lookup(self, metadata, count):
        keys = self.keys_for(metadata, count, insert=False)
        indices = numpy.searchsorted(self.keys, keys)
        if numpy.any(indices == self.size) or not numpy.array_equal(
            self.keys[indices], keys
        ):
            raise ValueError("Missing recorded decision")
        size = len(metadata["actor"])
        result = numpy.zeros(size, numpy.float32)
        result[:count] = self.values[indices]
        if self.weights is None:
            return result
        weights = numpy.zeros((size, self.weights.shape[1]), numpy.float32)
        weights[:count] = self.weights[self.rows[indices]].toarray()
        return result, weights


def refresh(teacher, network):
    """Refresh the entire frozen network, including shared representations."""
    for frozen, live in zip(teacher.weights, network.weights, strict=True):
        frozen.assign(live)


def sampled_teacher(teacher):
    @tf.function(reduce_retracing=True)
    def predict(features, head, legal, chosen):
        features = call_states.with_completion(features)
        outputs = teacher.actor(features, training=False, include_q=True)
        advantages, supported = imitation.action_gaps(
            features=features,
            outputs=outputs,
            current=actor.distribution(outputs, head, legal),
            chosen=chosen,
            all_actions=True,
        )
        gaps = tf.gather(advantages, chosen, batch_dims=1)
        return tf.concat(
            [
                gaps[:, None],
                tf.cast(supported[:, None], tf.float32),
                advantages,
            ],
            axis=1,
        )

    return predict


def predictor(network, behavior=None):
    """Read pass-start weights only while optimizer updates are suspended."""

    @tf.function(reduce_retracing=True)
    def predict(features, head, legal, chosen, expert, logged=None):
        outputs = network.actor(features, training=False, include_q=True)
        policy = (
            outputs
            if behavior is None
            else behavior.actor(features, training=False, include_q=False)
        )
        current = (
            actor.distribution(policy, head, legal)
            if logged is None
            else tf.where(logged > 0, tf.math.log(logged), -1e9)
        )
        gaps, supported = imitation.action_gaps(
            features=features, outputs=outputs, current=current, chosen=chosen
        )
        valid = restoration.trainable_decisions(features, head, legal)
        valid &= restoration.policy_target_supported(features, head, expert)
        adjustment = tf.where(valid & supported, gaps, 0.0)
        if behavior is None:
            return adjustment
        # The trace uses estimated behavior. Imitation uses the learner at
        # the same frozen instant, including its own legal-action baseline.
        advantages, supported = imitation.action_gaps(
            features=features,
            outputs=outputs,
            current=actor.distribution(outputs, head, legal),
            chosen=chosen,
            all_actions=True,
        )
        gaps = tf.gather(advantages, chosen, batch_dims=1)
        weights = tf.stack(
            [adjustment, gaps, tf.cast(supported, tf.float32)], axis=1
        )
        return tf.concat([weights, advantages], axis=1)

    return predict


@tf.function(input_signature=[tf.TensorSpec([None], tf.string)])
def decode(raw):
    batch = recorded_sampling.decode_batch(raw, recorded_data.decode_records)
    return batch["metadata"], dict(
        features=call_states.with_completion(batch["features"]),
        **{k: batch[k] for k in ("head", "legal", "chosen", "expert")},
    )


def scan(
    *,
    data,
    batch_size,
    predict,
    group,
    root,
    shard_limit=None,
    weighted=False,
    quarter=None,
):
    """Read every rank-local training row once before either sampler starts."""
    assigned, _, size, counts = recorded_sampling.layout(
        data, group, batch_size, shard_limit, quarter=quarter
    )
    shards = assigned[group.rank]
    count = int(counts[group.rank])
    stream = training_data.dataset(
        root=data,
        partition="train",
        batch_size=size,
        shard_indices=shards,
        with_censor_counts=True,
    )
    batches = training_data.scan_batches(stream, size, count)
    corrections = Corrections(count, weighted=weighted)
    steps = (count + size - 1) // size
    maximum = int(group.maximum(tf.constant(steps, tf.int32)))
    started = time.monotonic()
    for start in range(0, maximum, 128):
        if group.control(root, 0)[0]:
            return None
        before = corrections.size
        tick = time.monotonic()
        for _ in range(start, min(start + 128, steps)):
            with tf.device("/CPU:0"):
                ready, excluded = next(batches)
            corrections.censored += excluded
            for raw, valid in ready:
                with tf.device("/CPU:0"):
                    metadata, inputs = decode(raw)
                predictions = predict(**inputs).numpy()
                corrections.append(metadata, predictions[:valid])
        if group.chief:
            now = time.monotonic()
            monitor.write_json(
                root / "scan-progress.json",
                dict(
                    step=min(start + 128, maximum),
                    steps=maximum,
                    window_start=start,
                    window_seconds=now - tick,
                    chief_rows=corrections.size - before,
                    elapsed=now - started,
                    updated_at=time.time(),
                ),
            )
    if next(batches, None) is not None:
        raise ValueError("Unexpected extra training rows")
    del batches, stream
    corrections.finish()
    return corrections
