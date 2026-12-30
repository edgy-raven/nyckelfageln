"""Recorded batches and atomic checkpoints for supervised training."""

import tensorflow as tf

from log_dataset import records, scoring
from model import critic
from training import auxiliary, recorded_sampling, restoration


def decode_records(raw):
    parsed = tf.io.parse_example(raw, records.parse_fields())
    features, labels = records.decode_batch(parsed)
    tf.debugging.assert_non_negative(
        labels["boundary_event"],
        message="Exact action-boundary labels are required for training",
    )
    head, expert, legal = restoration.policy_choices(features, labels)
    return {
        "features": features,
        "head": head,
        "expert": expert,
        "legal": legal,
        "chosen": critic.chosen_actions(features, labels),
        "boundary_event": labels["boundary_event"],
        "stored_visible_threat": labels["stored_visible_threat"],
        "ending_kind": labels["round_end_kind"],
        "ending_source": labels["round_end_source"],
        "ending_tenpai": labels["round_end_tenpai"],
        "payment_points": tf.gather(
            tf.reshape(labels["terminal_payment"], [-1, 64]),
            [
                kind * 16 + payer * 4 + winner
                for kind, payer, winner in scoring.CELLS
            ],
            axis=1,
        ),
        "labels": {name: labels[name] for name in auxiliary.LABELS},
    }


def input_batches(
    *,
    data,
    group,
    batch_size,
    seed,
    exposure_budget=None,
    shard_limit=None,
    quarter=None,
):
    """Equal natural and public-category focused exposures per learner."""
    return recorded_sampling.batches(
        data=data,
        group=group,
        batch_size=batch_size,
        seed=seed,
        decode=decode_records,
        exposure_budget=exposure_budget,
        shard_limit=shard_limit,
        quarter=quarter,
    )


def save_weights(network, path):
    pending = path.with_name("pending." + path.name)
    network.save_weights(pending)
    pending.replace(path)
