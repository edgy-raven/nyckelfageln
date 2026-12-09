"""Masked loss reductions shared across components and replicas."""

import tensorflow as tf


def head_dropout(values, training=False, seed=None):
    """Drop only private readout inputs; seeded calls replay in backprop."""
    if isinstance(training, bool) and not training:
        return values
    return tf.cond(
        tf.convert_to_tensor(training),
        lambda: (
            tf.nn.dropout(values, rate=0.2)
            if seed is None
            else tf.nn.experimental.stateless_dropout(
                values, rate=0.2, seed=seed
            )
        ),
        lambda: values,
    )


def masked_totals(loss, mask, weight=None):
    mask = tf.cast(mask, tf.float32)
    if weight is not None:
        mask *= tf.cast(weight, tf.float32)
    return tf.stack(
        [tf.reduce_sum(tf.cast(loss, tf.float32) * mask), tf.reduce_sum(mask)]
    )


def mean_valid(loss, mask, weight=None):
    return packed_means(masked_totals(loss, mask, weight)[None])[0]


def packed_means(statistics):
    """Reduce masked statistics using TensorFlow's distributed autodiff."""
    replica = tf.distribute.get_replica_context()
    if replica is not None:
        statistics = replica.all_reduce(tf.distribute.ReduceOp.SUM, statistics)
    return tf.math.divide_no_nan(statistics[:, 0], statistics[:, 1])


class MaskedMeans:
    """Collect independent masked means into one replica reduction."""

    def __init__(self):
        self.statistics = []

    def collect(self, loss, mask, weight=None):
        self.statistics.append(masked_totals(loss, mask, weight))
        return tf.constant(0.0)

    def reduce(self):
        self.values = iter(tf.unstack(packed_means(tf.stack(self.statistics))))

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
