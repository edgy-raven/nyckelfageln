"""Q-weighted expert imitation with settlement fitting."""

import tensorflow as tf

from model import actor as actor_layers
from model import critic, joint_settlement
from training import auxiliary, restoration, trainer

ESS_TARGET = 0.75


def effective_fraction(gaps, beta):
    log_weights = tf.minimum(gaps / beta, tf.math.log(20.0))
    weights = tf.exp(log_weights - tf.reduce_max(log_weights, axis=0))
    return tf.square(tf.reduce_mean(weights, axis=0)) / tf.reduce_mean(
        tf.square(weights), axis=0
    )


def calibrate_beta(gaps):
    """Choose the least aggressive crossing of 75% ESS within J bounds."""
    grid = tf.exp(tf.linspace(tf.math.log(0.0001), tf.math.log(1.28), 65))
    curve = effective_fraction(gaps[:, None], grid)
    crossings = tf.where(
        (curve[:-1] - ESS_TARGET) * (curve[1:] - ESS_TARGET) <= 0
    )[:, 0]

    def crossing():
        index = crossings[-1]
        lower, upper = grid[index], grid[index + 1]
        lower_value = curve[index] - ESS_TARGET
        for _ in tf.range(20):
            middle = tf.sqrt(lower * upper)
            same_side = (
                effective_fraction(gaps, middle) - ESS_TARGET
            ) * lower_value > 0
            lower = tf.where(same_side, middle, lower)
            upper = tf.where(same_side, upper, middle)
        return upper

    closest = 64 - tf.argmin(
        tf.reverse(tf.abs(curve - ESS_TARGET), [0]), output_type=tf.int32
    )
    beta = tf.cond(tf.size(crossings) > 0, crossing, lambda: grid[closest])
    return beta


def imitation_weights(gaps, valid):
    """Global ESS and mean-one weights; padded replicas carry no mass."""
    gaps = tf.debugging.check_numerics(gaps, "Non-finite Q gap")
    gathered = tf.distribute.get_replica_context().all_gather(
        tf.stack([tf.stop_gradient(gaps), tf.cast(valid, tf.float32)], axis=1),
        axis=0,
    )
    global_gaps = tf.boolean_mask(gathered[:, 0], gathered[:, 1] > 0)
    beta = calibrate_beta(global_gaps)
    global_logs = tf.minimum(global_gaps / beta, tf.math.log(20.0))
    offset = tf.reduce_max(global_logs)
    weights = tf.exp(
        tf.where(
            valid, tf.minimum(gaps / beta, tf.math.log(20.0)) - offset, 0.0
        )
    )
    weights /= tf.reduce_mean(tf.exp(global_logs - offset))
    return tf.stop_gradient(tf.where(valid, weights, 0.0))


class ImitationTrainer(trainer.CriticTrainer):
    """Fit policy, observed settlements and beliefs with one stage optimizer."""

    @tf.function(reduce_retracing=True)
    def update(self, batch, valid):
        features = batch["features"]
        supported = restoration.policy_target_supported(
            features, batch["head"], batch["expert"]
        )
        with tf.GradientTape() as tape:
            # One live encoding supplies policy, settlement supervision and Q.
            outputs = self.network.actor(features, training=False)
            current = actor_layers.distribution(
                outputs, batch["head"], batch["legal"]
            )
            state = self.network.candidate_context(features, outputs)
            observed = self.network.chosen_inputs(
                features, outputs, state, batch["chosen"]
            )
            statistics = self.network.critic.supervised_statistics(
                observed,
                joint_settlement.payment_labels(
                    points=batch["payment_points"],
                    public=observed,
                    ending_kind=batch["ending_kind"],
                    ending_source=batch["ending_source"],
                    ending_tenpai=batch["ending_tenpai"],
                ),
                valid=valid,
                training=True,
            )
            critic_metrics = critic.metrics_from_statistics(statistics)
            with tape.stop_recording():
                selected = outputs["selected"]
                relevant = (
                    (
                        selected[:, 1]
                        == tf.cast(
                            tf.gather(batch["chosen"], selected[:, 0]),
                            selected.dtype,
                        )
                    )
                    | (
                        selected[:, 1]
                        == tf.cast(
                            tf.gather(
                                batch["reference_action"], selected[:, 0]
                            ),
                            selected.dtype,
                        )
                    )
                ) & tf.gather(valid, selected[:, 0])
                # Identical actions have an exactly zero Q gap. Avoid
                # evaluating their Q heads altogether.
                relevant &= tf.gather(
                    batch["chosen"] != batch["reference_action"],
                    selected[:, 0],
                )
                values = trainer.action_values(
                    network=self.network,
                    features=features,
                    selected=tf.boolean_mask(selected, relevant),
                    state=tf.boolean_mask(state, relevant),
                )
                gaps = tf.gather(
                    values, batch["chosen"], batch_dims=1
                ) - tf.gather(values, batch["reference_action"], batch_dims=1)
                if "root_candidates" in batch:
                    root_scores = tf.stop_gradient(
                        tf.gather(current, batch["root_candidates"])
                    )
                weights = imitation_weights(gaps, valid)
                expert_matches = tf.math.top_k(current, k=3).indices == tf.cast(
                    batch["expert"][:, None], tf.int32
                )
            cross_entropy = -tf.gather(current, batch["expert"], batch_dims=1)
            terms = {
                "expert_top1": (
                    tf.cast(supported & expert_matches[:, 0], tf.float32),
                    batch["natural"],
                ),
                "expert_top3": (
                    tf.cast(
                        supported & tf.reduce_any(expert_matches, -1),
                        tf.float32,
                    ),
                    batch["natural"],
                ),
                "weighted_ce": (cross_entropy * weights, supported),
                "unweighted_ce": (cross_entropy, supported),
            }
            metrics, supervised = auxiliary.reduce_terms(
                features=features,
                labels=batch["labels"],
                outputs=self.network.supervised_heads(
                    features, outputs, training=True
                ),
                valid=valid,
                terms=terms,
                counts=batch.get("loss_normalizers"),
            )
            loss = (
                metrics["weighted_ce"]
                + critic.settlement_objective(critic_metrics)
                + tf.add_n(list(supervised.values()))
            )
            scaled = loss / tf.distribute.get_strategy().num_replicas_in_sync
        updates = trainer.apply_gradients(
            self.optimizer,
            tape,
            scaled,
            self.network.trainable_variables,
            report=(
                {**metrics, **supervised}
                if "loss_normalizers" in batch
                else None
            ),
        )
        return {
            **metrics,
            **critic_metrics,
            **supervised,
            **updates,
            "joint_loss": updates.get("weighted_ce", metrics["weighted_ce"])
            + critic.settlement_objective(critic_metrics)
            + tf.add_n(
                [updates.get(name, value) for name, value in supervised.items()]
            ),
            **(
                {"root_scores": root_scores}
                if "root_candidates" in batch
                else {}
            ),
        }
