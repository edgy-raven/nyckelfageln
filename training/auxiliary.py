"""Supervise learned predictions on eligible decisions and known targets."""

import tensorflow as tf

from log_dataset import call_states, records
from model import actions, beliefs, candidate_predictions, losses

LABELS = records.BELIEF_LABELS


def evaluate(
    *, features, labels, outputs, valid, terms, reduce_mean, presence=False
):
    def mean(value, mask, weight=None):
        row_mask = tf.reshape(
            tf.cast(valid, tf.float32), [-1] + [1] * (mask.shape.rank - 1)
        )
        return reduce_mean(value, row_mask * tf.cast(mask, tf.float32), weight)

    metrics = {name: mean(value, mask) for name, (value, mask) in terms.items()}
    supervised = beliefs.belief_loss_terms(
        features,
        labels,
        outputs,
        mean=mean,
        presence=((lambda mask: mean(None, mask)) if presence else None),
    )
    supervised.update(beliefs.completion_loss_terms(labels, outputs, mean))
    supervised.update(
        candidate_predictions.loss_terms(
            features=features,
            labels=labels,
            outputs=outputs,
            valid=valid,
            mean=reduce_mean,
        )
    )
    return metrics, supervised


@tf.function(reduce_retracing=True)
def normalizers(features, labels, valid, policy_masks):
    """Compute exact mask masses on the input side without running the model."""
    local = tf.cast(
        tf.where(actions.local_candidate_mask(call_states.base(features))),
        tf.int32,
    )
    local = tf.stack(
        [local[:, 0], tf.gather(actions.LOCAL_ACTION_IDS, local[:, 1])], axis=1
    )
    child = tf.cast(
        tf.where(tf.cast(features["post_call_discard_action_legal"], tf.bool)),
        tf.int32,
    )
    selected = tf.concat(
        [
            local,
            tf.stack(
                [
                    tf.gather(features["post_call_owner"], child[:, 0]),
                    112
                    + 37 * tf.gather(features["post_call_option"], child[:, 0])
                    + child[:, 1],
                ],
                axis=1,
            ),
        ],
        axis=0,
    )
    tiles = tf.concat(
        [tf.where(local[:, 1] < 111, local[:, 1] % 37, 36), child[:, 1]], axis=0
    )
    rows = tf.shape(valid)[0]
    outputs = {
        name: tf.zeros([rows, *actions.ACTOR_OUTPUTS[name]])
        for name in (*beliefs.BELIEF_HEADS, *beliefs.COMPLETION_HEADS)
    }
    # Loss values are unused in this graph. The shared loss definitions still
    # supply their exact masks and weights, including the sparse call labels.
    outputs.update(
        selected=selected,
        structure=tiles[:, None],
        route_affinity_logits=tf.zeros([tf.size(tiles), 3]),
        candidate_ron_logits=tf.zeros([tf.size(tiles), 3]),
    )
    masses = []

    def collect(value, mask, weight=None):
        if weight is not None:
            mask *= tf.cast(weight, tf.float32)
        masses.append(tf.reduce_sum(tf.cast(mask, tf.float32)))
        return tf.constant(0.0)

    evaluate(
        features=features,
        labels=labels,
        outputs=outputs,
        valid=valid,
        terms={str(i): (None, mask) for i, mask in enumerate(policy_masks)},
        reduce_mean=collect,
        presence=True,
    )
    return tf.stack(masses)


def reduce_terms(*, features, labels, outputs, valid, terms, counts=None):
    """Normalize local contributions with prepared global label counts."""
    args = dict(
        features=features,
        labels=labels,
        outputs=outputs,
        valid=valid,
        terms=terms,
    )
    if (
        counts is None
        and tf.distribute.get_strategy().num_replicas_in_sync == 1
    ):
        return evaluate(**args, reduce_mean=losses.mean_valid)
    if counts is None:
        means = losses.MaskedMeans()
        evaluate(**args, reduce_mean=means.collect)
        means.reduce()
        return evaluate(**args, reduce_mean=means.read)

    counts = iter(tf.unstack(tf.cast(counts, tf.float32)))
    replicas = tf.distribute.get_strategy().num_replicas_in_sync

    def reduce_mean(value, mask, weight=None):
        count = next(counts)
        if value is None:
            return tf.cast(count > 0, tf.float32)
        total = losses.masked_totals(value, mask, weight)[0]
        return tf.math.divide_no_nan(replicas * total, count)

    return evaluate(**args, reduce_mean=reduce_mean, presence=True)
