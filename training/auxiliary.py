"""Supervise learned predictions on eligible decisions and known targets."""

import tensorflow as tf

from log_dataset import records
from model import beliefs, candidate_predictions, critic, losses

LABELS = records.BELIEF_LABELS

# Fixed training-only shared-gradient calibration; not adapted during fitting.
BELIEF_WEIGHT = 1.1923115968276727
Q_MSE_WEIGHT = 3.769169696847093


def objective_terms(metrics, supervised):
    """Settlement and other beliefs form one group, separate from raw Q."""
    belief = metrics["payment_nll"] + tf.add_n(list(supervised.values()))
    belief_component = BELIEF_WEIGHT * belief
    q_component = Q_MSE_WEIGHT * metrics["conditional_q_mse"]
    return {
        "belief_loss": belief,
        "belief_component": belief_component,
        "q_component": q_component,
        "supervised_loss": belief_component + q_component,
    }


def reduce_terms(
    *, features, labels, outputs, valid, terms, critic_statistics=None
):
    """Reduce row metrics and the seven supervised heads in one collective."""
    means = losses.MaskedMeans()

    def evaluate(reduce_mean):
        def mean(value, mask, weight=None):
            row_mask = tf.reshape(
                tf.cast(valid, tf.float32), [-1] + [1] * (mask.shape.rank - 1)
            )
            return reduce_mean(
                value, row_mask * tf.cast(mask, tf.float32), weight
            )

        metrics = {
            name: mean(value, mask) for name, (value, mask) in terms.items()
        }
        supervised = beliefs.belief_loss_terms(
            features, labels, outputs, mean=mean
        )
        supervised.update(beliefs.completion_loss_terms(labels, outputs, mean))
        supervised.update(
            candidate_predictions.loss_terms(features, labels, outputs, mean)
        )
        return metrics, supervised

    evaluate(means.collect)
    critic_means = means.reduce(critic_statistics)
    metrics, supervised = evaluate(means.read)
    if critic_means is not None:
        metrics.update(critic.metrics_from_means(critic_means))
    return metrics, supervised
