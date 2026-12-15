"""Masked loss reductions shared across components and replicas."""

import tensorflow as tf


def head_dropout(values, training=False):
    """Drop only supervised belief readout inputs."""
    if isinstance(training, bool) and not training:
        return values
    return tf.cond(
        tf.convert_to_tensor(training),
        lambda: tf.nn.dropout(values, rate=0.2),
        lambda: values,
    )


def constraint_divergence(raw, constrained, binary=False):
    """Teach raw predictions the projection, without moving its target."""
    constrained = tf.stop_gradient(tf.cast(constrained, tf.float32))
    raw = tf.cast(raw, tf.float32)
    if binary:
        target = tf.sigmoid(constrained)
        divergence = tf.nn.sigmoid_cross_entropy_with_logits(
            labels=target, logits=raw
        ) - tf.nn.sigmoid_cross_entropy_with_logits(
            labels=target, logits=constrained
        )
        return tf.reduce_mean(divergence, -1)
    target = tf.nn.log_softmax(constrained)
    return tf.reduce_sum(tf.exp(target) * (target - tf.nn.log_softmax(raw)), -1)


@tf.keras.utils.register_keras_serializable(package="nejimakidori")
class ConstraintLoss(tf.keras.layers.Layer):
    def __init__(self, binary=False, **kwargs):
        super().__init__(**kwargs)
        self.binary = binary

    def get_config(self):
        return {**super().get_config(), "binary": self.binary}

    def call(self, values):
        penalty = constraint_divergence(*values[:2], binary=self.binary)
        penalty = tf.reduce_mean(
            penalty, axis=tuple(range(1, penalty.shape.rank))
        )
        if len(values) == 3:
            # Sparse candidate outputs contribute equal mass per decision.
            return tf.math.divide_no_nan(
                tf.math.segment_sum(penalty, values[2]),
                tf.math.segment_sum(tf.ones_like(penalty), values[2]),
            )
        return penalty


def masked_totals(loss, mask, weight=None):
    mask = tf.cast(mask, tf.float32)
    if weight is not None:
        mask *= tf.cast(weight, tf.float32)
    return tf.stack(
        [tf.reduce_sum(tf.cast(loss, tf.float32) * mask), tf.reduce_sum(mask)]
    )


def mean_valid(loss, mask, weight=None):
    return packed_means(masked_totals(loss, mask, weight)[None])[0]


def candidate_mean(loss, mask, rows, mean=mean_valid):
    """Equal decision mass over valid candidate/head entries.

    Rows are the sorted decision IDs returned by DecisionCandidates. Unknown
    candidates contribute neither loss nor normalization mass.
    """
    mask = tf.cast(mask, tf.float32)
    totals = tf.math.segment_sum(
        tf.stack(
            [
                tf.reduce_sum(tf.cast(loss, tf.float32) * mask, axis=-1),
                tf.reduce_sum(mask, axis=-1),
            ],
            axis=-1,
        ),
        rows,
    )
    return mean(
        tf.math.divide_no_nan(totals[:, 0], totals[:, 1]), totals[:, 1] > 0
    )


@tf.custom_gradient
def _sum_with_local_gradient(statistics):
    # All replicas evaluate the same global objective. Each differentiates
    # its own statistics, then the optimizer sums the parameter gradients.
    total = tf.distribute.get_replica_context().all_reduce(
        tf.distribute.ReduceOp.SUM, statistics
    )
    return total, lambda upstream: upstream


def packed_means(statistics, *, local_gradient=False):
    """Reduce masked statistics using TensorFlow's distributed autodiff."""
    replica = tf.distribute.get_replica_context()
    if replica is not None:
        if local_gradient:
            statistics = _sum_with_local_gradient(statistics)
        else:
            statistics = replica.all_reduce(
                tf.distribute.ReduceOp.SUM, statistics
            )
    return tf.math.divide_no_nan(statistics[:, 0], statistics[:, 1])


class MaskedMeans:
    """Collect independent masked means into one replica reduction."""

    def __init__(self):
        self.statistics = []

    def collect(self, loss, mask, weight=None):
        self.statistics.append(masked_totals(loss, mask, weight))
        return tf.constant(0.0)

    def reduce(self, prefix=None):
        statistics = tf.stack(self.statistics)
        if prefix is None:
            self.values = iter(tf.unstack(packed_means(statistics)))
            return None
        combined = packed_means(
            tf.concat([prefix, statistics], axis=0), local_gradient=True
        )
        count = prefix.shape[0]
        self.values = iter(tf.unstack(combined[count:]))
        return combined[:count]

    def read(self, loss, mask, weight=None):
        return next(self.values)


def classification(labels, logits, weight=None, mean=mean_valid):
    labels = tf.cast(labels, tf.int32)
    return mean(
        tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=tf.maximum(labels, 0), logits=tf.cast(logits, tf.float32)
        ),
        labels >= 0,
        weight,
    )
