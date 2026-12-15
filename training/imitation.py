"""Unweighted or Q-weighted expert imitation with settlement fitting."""

import tensorflow as tf

from model import actions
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


def imitation_weights(gaps, eligible):
    """Detached mean-one weights calibrated on all eligible replica rows."""
    gaps = tf.debugging.check_numerics(
        tf.stop_gradient(gaps), "Non-finite Q gap"
    )
    pairs = tf.stack([gaps, tf.cast(eligible, tf.float32)], axis=1)
    pairs = tf.distribute.get_replica_context().all_gather(pairs, axis=0)
    global_gaps = tf.boolean_mask(pairs[:, 0], pairs[:, 1] > 0)

    def mean_one():
        beta = calibrate_beta(global_gaps)
        global_logs = tf.minimum(global_gaps / beta, tf.math.log(20.0))
        offset = tf.reduce_max(global_logs)
        local_logs = tf.where(
            eligible, tf.minimum(gaps / beta, tf.math.log(20.0)) - offset, 0.0
        )
        weights = tf.exp(local_logs)
        return tf.where(
            eligible, weights / tf.reduce_mean(tf.exp(global_logs - offset)), 0
        )

    return tf.stop_gradient(
        tf.cond(tf.size(global_gaps) > 0, mean_one, lambda: tf.zeros_like(gaps))
    )


def policy_advantages(*, features, current, values, available, chosen):
    """Detached human Q minus the current legal policy's expected Q."""
    probabilities = critic.candidate_probabilities(
        features,
        {
            name: current[:, : actions.ACTOR_OUTPUTS[name][0]]
            for name in actions.TRAIN_POLICY_HEADS
        },
    )
    coverage = tf.reduce_sum(
        probabilities * tf.cast(available, tf.float32), axis=-1
    )
    supported = (coverage >= 1.0 - 1e-6) & tf.gather(
        available, chosen, batch_dims=1
    )
    baseline = tf.reduce_sum(probabilities * values, axis=-1)
    advantage = tf.gather(values, chosen, batch_dims=1) - baseline
    return tf.stop_gradient(tf.where(supported, advantage, 0.0)), supported


class ImitationTrainer(trainer.CriticTrainer):
    """Fit policy, observed settlements and beliefs with one stage optimizer."""

    def __init__(self, *, network, features, learning_rate, weighted=True):
        super().__init__(network, features, learning_rate)
        self.weighted = weighted

    @tf.function(reduce_retracing=True)
    def update(self, batch, valid, diagnostics=True):
        features = batch["features"]
        supported = restoration.policy_target_supported(
            features, batch["head"], batch["expert"]
        )
        with tf.GradientTape() as tape:
            # One live encoding supplies policy, settlement supervision and Q.
            outputs = self.network.actor(
                features, training=False, include_q=self.weighted
            )
            current = actor_layers.distribution(
                outputs, batch["head"], batch["legal"]
            )
            observed = self.network.chosen_inputs(
                features, outputs, batch["chosen"]
            )
            statistics = self.network.critic.supervised_statistics(
                observed,
                joint_settlement.payment_labels(
                    points=batch["payment_points"],
                    public=observed,
                    ending_kind=batch["ending_kind"],
                    ending_source=batch["ending_source"],
                    ending_tenpai=batch["ending_tenpai"],
                    boundary_event=batch["boundary_event"],
                ),
                valid=valid,
                diagnostics=diagnostics,
                gradient_weights={
                    "payment_nll": auxiliary.BELIEF_WEIGHT,
                    "conditional_q_mse": auxiliary.Q_MSE_WEIGHT,
                },
            )
            with tape.stop_recording():
                if self.weighted:
                    selected = outputs["selected"]
                    active = critic.active_candidates(features, selected)
                    available = (
                        tf.scatter_nd(
                            selected,
                            tf.cast(active, tf.int32),
                            [tf.shape(batch["chosen"])[0], 295],
                        )
                        > 0
                    )
                    q = trainer.actor_action_values(features, outputs, active)
                    gaps, baseline_supported = policy_advantages(
                        features=features,
                        current=current,
                        values=q,
                        available=available,
                        chosen=batch["chosen"],
                    )
                    weights = imitation_weights(gaps, valid & supported)
                else:
                    weights = tf.cast(valid & supported, tf.float32)
            cross_entropy = -tf.gather(current, batch["expert"], batch_dims=1)
            terms = {"weighted_ce": (cross_entropy * weights, supported)}
            if diagnostics:
                expert_matches = tf.math.top_k(current, k=3).indices == tf.cast(
                    batch["expert"][:, None], tf.int32
                )
                terms.update(
                    {
                        "expert_top1": (
                            tf.cast(
                                supported & expert_matches[:, 0], tf.float32
                            ),
                            batch["natural"],
                        ),
                        "expert_top3": (
                            tf.cast(
                                supported & tf.reduce_any(expert_matches, -1),
                                tf.float32,
                            ),
                            batch["natural"],
                        ),
                        "unweighted_ce": (cross_entropy, supported),
                    }
                )
                if self.weighted:
                    terms["policy_v_coverage"] = (
                        tf.cast(baseline_supported, tf.float32),
                        supported,
                    )
                    terms["policy_advantage"] = (gaps, supported)
            metrics, supervised = auxiliary.reduce_terms(
                features=features,
                labels=batch["labels"],
                outputs=self.network.supervised_heads(
                    features, outputs, training=True
                ),
                valid=valid,
                terms=terms,
                critic_statistics=statistics,
            )
            groups = auxiliary.objective_terms(metrics, supervised)
            loss = metrics["weighted_ce"] + groups["supervised_loss"]
        if not diagnostics:
            for name in (
                "q_mse",
                "q_rmse",
                "survival_q_mse",
                "immediate_q_mse",
                "boundary_brier",
            ):
                metrics.pop(name)
        return {
            "diagnostics_sampled": tf.constant(float(diagnostics)),
            **metrics,
            **supervised,
            **trainer.apply_gradients(
                self.optimizer,
                tape,
                loss,
                self.network.trainable_variables,
            ),
            **groups,
            "joint_loss": loss,
        }
