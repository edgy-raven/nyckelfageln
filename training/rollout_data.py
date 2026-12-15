"""Lossless labeled self-play rows."""

import numpy
import tensorflow as tf

from log_dataset import call_states
from model import actions, critic


def select(rows, indices):
    return {
        "features": call_states.packed_select(rows["features"], indices),
        **{
            name: tf.nest.map_structure(lambda array: array[indices], value)
            for name, value in rows.items()
            if name != "features"
        },
    }


def concatenate(rows, concatenate_features=call_states.packed_concatenate):
    return {
        "features": concatenate_features([row["features"] for row in rows]),
        **{
            name: tf.nest.map_structure(
                lambda *arrays: numpy.concatenate(arrays),
                *[row[name] for row in rows],
            )
            for name in rows[0]
            if name != "features"
        },
    }


def pack_rows(batch, packing):
    """Pack learner features and map head-local choices to critic actions."""
    with tf.device("/CPU:0"):
        chosen = critic.chosen_actions(
            batch["features"],
            {
                name: numpy.where(batch["head"] == head, batch["chosen"], -1)
                for head, name in enumerate(actions.TRAIN_POLICY_HEADS)
            },
        ).numpy()
    return {
        **batch,
        "features": call_states.pack_numpy(batch["features"], packing),
        "chosen": chosen,
    }


def write_rows(path, rows):
    """Atomically publish a packed shard of labeled continuation outcomes."""
    pending = path.with_suffix(".partial.npz")
    numpy.savez_compressed(
        file=pending,
        **{
            "features/" + name: value
            for name, value in call_states.flatten(rows["features"]).items()
        },
        **{"label/" + name: value for name, value in rows["labels"].items()},
        **{
            name: value
            for name, value in rows.items()
            if name not in ("features", "labels")
        },
    )
    pending.replace(path)
