"""Magnetic mirror descent at every sampled rollout decision."""

import tensorflow as tf

from model import actions
from model import actor as actor_layers
from model import critic, losses
from training import auxiliary, trainer


def mmd_terms(
    *, features, current, mirror, magnet, values, valid, mean=losses.mean_valid
):
    """Expected action value with proximal and fixed-magnet KL penalties."""
    values = tf.stop_gradient(values)
    mirror = tf.stop_gradient(mirror)
    magnet = tf.stop_gradient(magnet)
    probabilities = [
        critic.candidate_probabilities(
            features,
            {
                name: distribution[:, : actions.ACTOR_OUTPUTS[name][0]]
                for name in actions.TRAIN_POLICY_HEADS
            },
        )
        for distribution in (current, mirror)
    ]
    metrics = {
        "policy_gain_objective": mean(
            tf.reduce_sum(
                (probabilities[0] - probabilities[1]) * values, axis=-1
            ),
            valid,
        ),
        **{
            name: mean(
                tf.reduce_sum(tf.exp(current) * (current - reference), axis=-1),
                valid,
            )
            for name, reference in (
                ("mirror_kl", mirror),
                ("magnet_kl", magnet),
            )
        },
    }
    metrics["mmd_loss"] = (
        -metrics["policy_gain_objective"]
        + 0.3 * metrics["mirror_kl"]
        + 0.3 * metrics["magnet_kl"]
    )
    return metrics


class MMDTrainer:
    """One MMD objective for discovery, forced roots and descendants."""

    def __init__(self, *, network, mirror, learning_rate):
        self.network = network
        self.mirror = mirror
        self.optimizer = trainer.AdamW(
            learning_rate=learning_rate, weight_decay=1e-4, clipnorm=1.0
        )
        self.optimizer.build(network.actor.trainable_variables)

    @tf.function(reduce_retracing=True)
    def update(self, batch, valid):
        mirror = actor_layers.distribution(
            self.mirror(batch["features"], training=False),
            batch["head"],
            batch["legal"],
        )
        mean = losses.mean_valid
        if "valid_decisions" in batch:
            replicas = tf.distribute.get_strategy().num_replicas_in_sync

            def prepared_mean(value, mask):
                total = losses.masked_totals(value, mask)[0]
                return tf.math.divide_no_nan(
                    replicas * total,
                    tf.cast(batch["valid_decisions"], tf.float32),
                )

            mean = prepared_mean

        with tf.GradientTape() as tape:
            outputs = self.network.actor(batch["features"], training=False)
            state = self.network.candidate_context(batch["features"], outputs)
            selected = critic.active_candidates(
                batch["features"], outputs["selected"]
            ) & tf.gather(valid, outputs["selected"][:, 0])
            values = trainer.action_values(
                network=self.network,
                features=batch["features"],
                selected=tf.boolean_mask(outputs["selected"], selected),
                state=tf.boolean_mask(state, selected),
            )
            metrics = mmd_terms(
                features=batch["features"],
                current=actor_layers.distribution(
                    outputs, batch["head"], batch["legal"]
                ),
                mirror=mirror,
                magnet=batch["reference_log_probability"],
                values=values,
                valid=valid,
                mean=mean,
            )
            _, supervised = auxiliary.reduce_terms(
                features=batch["features"],
                labels=batch["labels"],
                outputs=self.network.supervised_heads(
                    batch["features"], outputs, training=True
                ),
                valid=valid,
                terms={},
                counts=batch.get("loss_normalizers"),
            )
            loss = metrics["mmd_loss"] + tf.add_n(list(supervised.values()))
            scaled = loss / tf.distribute.get_strategy().num_replicas_in_sync
        updates = trainer.apply_gradients(
            self.optimizer,
            tape,
            scaled,
            self.network.actor.trainable_variables,
            report=(
                {**metrics, **supervised}
                if "loss_normalizers" in batch
                else None
            ),
        )
        return {
            **metrics,
            **supervised,
            **updates,
            "joint_loss": updates.get("mmd_loss", metrics["mmd_loss"])
            + tf.add_n(
                [updates.get(name, value) for name, value in supervised.items()]
            ),
        }
