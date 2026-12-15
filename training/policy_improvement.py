"""Mirror descent at every sampled rollout decision."""

import tensorflow as tf

from model import actions
from model import actor as actor_layers
from model import critic, losses
from training import auxiliary, trainer


def mirror_terms(*, features, current, mirror, values, valid):
    """Expected action value with a proximal KL to the previous own policy."""
    values = tf.stop_gradient(values)
    mirror = tf.stop_gradient(mirror)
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
        "policy_gain_objective": losses.mean_valid(
            tf.reduce_sum(
                (probabilities[0] - probabilities[1]) * values, axis=-1
            ),
            valid,
        ),
        **{
            name: losses.mean_valid(
                tf.reduce_sum(tf.exp(current) * (current - reference), axis=-1),
                valid,
            )
            for name, reference in (("mirror_kl", mirror),)
        },
    }
    metrics["mmd_loss"] = (
        -metrics["policy_gain_objective"] + 0.3 * metrics["mirror_kl"]
    )
    return metrics


class MirrorTrainer:
    """Fit own-policy improvement and beliefs on collected decisions."""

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
            self.mirror.actor(
                batch["features"], training=False, include_q=False
            ),
            batch["head"],
            batch["legal"],
        )
        with tf.GradientTape() as tape:
            outputs = self.network.actor(batch["features"], training=False)
            selected = critic.active_candidates(
                batch["features"], outputs["selected"]
            ) & tf.gather(valid, outputs["selected"][:, 0])
            values = trainer.actor_action_values(
                batch["features"], outputs, selected
            )
            metrics = mirror_terms(
                features=batch["features"],
                current=actor_layers.distribution(
                    outputs, batch["head"], batch["legal"]
                ),
                mirror=mirror,
                values=values,
                valid=valid,
            )
            constraints, supervised = auxiliary.reduce_terms(
                features=batch["features"],
                labels=batch["labels"],
                outputs=self.network.supervised_heads(
                    batch["features"], outputs, training=True
                ),
                valid=valid,
                terms={"constraint_loss": (outputs["constraint_loss"], valid)},
            )
            loss = metrics["mmd_loss"] + auxiliary.BELIEF_WEIGHT * tf.add_n(
                list(supervised.values())
            )
            scaled = loss / tf.distribute.get_strategy().num_replicas_in_sync
        return {
            **metrics,
            **constraints,
            **supervised,
            **trainer.apply_gradients(
                self.optimizer,
                tape,
                scaled,
                self.network.actor.trainable_variables,
            ),
            "joint_loss": loss,
        }
