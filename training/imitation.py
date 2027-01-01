"""Unweighted or Q-weighted expert imitation between match fits."""

import tensorflow as tf

from model import actions
from model import actor as actor_layers
from model import critic, joint_settlement
from training import auxiliary, forecast, restoration, trainer

REGRESSION_WEIGHT = 0.01
IMITATION_BETA = 0.005
PAIR_WEIGHT = 0.25 * auxiliary.Q_MSE_WEIGHT
MATCH_LEARNING_RATE = 2.5e-6


def imitation_logs(gaps):
    return tf.minimum(gaps, 0.0) / IMITATION_BETA


def imitation_weights(gaps, eligible, gather_size=None):
    """Detached mean-one weights normalized over all eligible replica rows."""
    gaps = tf.debugging.check_numerics(
        tf.stop_gradient(gaps), "Non-finite Q gap"
    )
    pairs = tf.stack([gaps, tf.cast(eligible, tf.float32)], axis=1)
    if gather_size is not None:
        # Only the ESS collective needs a common shape across learners.
        pairs = tf.pad(pairs, [[0, gather_size - tf.shape(pairs)[0]], [0, 0]])
        pairs = tf.ensure_shape(pairs, [gather_size, 2])
    pairs = tf.distribute.get_replica_context().all_gather(pairs, axis=0)
    global_gaps = tf.boolean_mask(pairs[:, 0], pairs[:, 1] > 0)

    def mean_one():
        global_logs = imitation_logs(global_gaps)
        offset = tf.reduce_max(global_logs)
        local_logs = tf.where(eligible, imitation_logs(gaps) - offset, 0.0)
        raw = tf.exp(global_logs - offset)
        mean = tf.reduce_mean(raw)
        weights = tf.where(eligible, tf.exp(local_logs) / mean, 0)
        return weights, {
            "imitation_beta": tf.constant(IMITATION_BETA),
            "hinge_ess_fraction": tf.square(mean)
            / tf.reduce_mean(tf.square(raw)),
        }

    def empty():
        return tf.zeros_like(gaps), {
            "imitation_beta": tf.constant(IMITATION_BETA),
            "hinge_ess_fraction": tf.constant(0.0),
        }

    return tf.cond(tf.size(global_gaps) > 0, mean_one, empty)


def actor_probabilities(features, current):
    return critic.candidate_probabilities(
        features,
        {
            name: current[:, : actions.ACTOR_OUTPUTS[name][0]]
            for name in actions.TRAIN_POLICY_HEADS
        },
    )


def policy_advantages(*, features, current, values, available, chosen):
    """Center on the frozen policy and exclude incomplete Q coverage."""
    probabilities = actor_probabilities(features, current)
    coverage = tf.reduce_sum(
        probabilities * tf.cast(available, tf.float32), axis=-1
    )
    supported = (coverage >= 1.0 - 1e-6) & tf.gather(
        available, chosen, batch_dims=1
    )
    baseline = tf.reduce_sum(probabilities * values, axis=-1)
    advantage = tf.gather(values, chosen, batch_dims=1) - baseline
    return tf.stop_gradient(tf.where(supported, advantage, 0.0)), supported


def action_gaps(*, features, outputs, current, chosen):
    selected = outputs["selected"]
    active = critic.active_candidates(features, selected)
    available = (
        tf.scatter_nd(
            selected,
            tf.cast(active, tf.int32),
            [tf.shape(chosen)[0], 295],
        )
        > 0
    )
    q = trainer.actor_action_values(features, outputs, active)
    return policy_advantages(
        features=features,
        current=current,
        values=q,
        available=available,
        chosen=chosen,
    )


def counterfactual_amounts(batch, selected):
    """Positive ordinary claims on unplayed cuts, including post-call cuts."""
    rows, moves = tf.unstack(selected, axis=1)
    tile = tf.where(moves >= 112, moves - 112, moves) % 37
    index = tf.stack([rows, tile], axis=1)
    labels = batch["labels"]
    legal = (
        tf.gather_nd(tf.transpose(labels["ron_legal"], [0, 2, 1]), index) == 1
    )
    points = tf.gather_nd(
        tf.transpose(labels["ron_payments"], [0, 2, 1]), index
    )
    alternative = actions.discard_decisions(batch["features"], selected) & (
        moves != tf.gather(batch["chosen"], rows)
    )
    ordinary = alternative & ~tf.reduce_all(legal, axis=1)
    # Old replay stored zero in every payment slot. Missing ura and pao
    # use -1. Neither is evidence for a zero-point win.
    honba = tf.cast(tf.gather(batch["features"]["honba"], rows), tf.int32)
    return tf.where(
        ordinary[:, None] & legal & (points > 0),
        points - 300 * honba[:, None],
        0,
    )


def amount_loss(logits, points, dealer):
    """Marginalize score classes that pay the same amount."""
    match = critic.ron_points(dealer) == tf.cast(points[..., None], tf.float32)
    supported = tf.reduce_any(match & (logits > -1e8), axis=-1)
    nll = tf.reduce_logsumexp(logits, -1) - tf.reduce_logsumexp(
        tf.where(match, logits, -1e9), -1
    )
    return tf.where(supported, nll, 0.0), tf.cast(supported, tf.float32)


def alternative_payments(network, batch, outputs, tape):
    """Fit the existing immediate score readout, never the claim gate."""
    f = batch["features"]
    with tape.stop_recording():
        amounts = counterfactual_amounts(batch, outputs["selected"])
        mask = tf.reduce_any(amounts > 0, axis=1)
        selected = tf.boolean_mask(outputs["selected"], mask)
        # Cuts and own declarations leave opponents' public facts intact.
        public = {
            k: tf.gather(v, selected[:, 0])
            for k, v in critic.public_inputs(f).items()
            if k
            in (
                "dealer",
                "public_fu",
                "public_bonus",
                "opened",
                "riichi_required",
                "yakuman_allowed",
                "pao_payer",
            )
        }
        state = network.candidate_context(f, outputs, mask)
        state, _, _ = network.critic.split_state(state)
        _, players = network.critic.context(state)
    logits = network.critic.discard_scores(players, public)
    loss, weight = amount_loss(
        logits, tf.boolean_mask(amounts, mask), public["dealer"]
    )
    # Each decision contributes at most one conditional score term.
    totals = tf.math.unsorted_segment_sum(
        tf.stack([tf.reduce_sum(loss, 1), tf.reduce_sum(weight, 1)], axis=1),
        selected[:, 0],
        tf.shape(batch["chosen"])[0],
    )
    return tf.math.divide_no_nan(totals[:, 0], totals[:, 1]), totals[:, 1] > 0


def candidate_regression(current, reference, legal):
    """Mean squared change in relative scores over legal actions per row."""
    delta = tf.where(legal, current - tf.stop_gradient(reference), 0.0)
    count = tf.reduce_sum(tf.cast(legal, tf.float32), axis=1)
    center = tf.math.divide_no_nan(tf.reduce_sum(delta, axis=1), count)
    error = tf.where(legal, delta - center[:, None], 0.0)
    return tf.math.divide_no_nan(tf.reduce_sum(error**2, axis=1), count)


def private_actor_variables(actor):
    # actor_board and decision_move also feed Q. Only train downstream.
    layers = (
        actor.policy.get_layer("policy_evidence"),
        actor.policy.get_layer("public_threat_context"),
        actor.policy.get_layer("actor_refinement"),
        actor.policy.get_layer("actor_refinement_1"),
        actor.policy.get_layer("win_accept_logit"),
        actor.candidate_pool,
        actor.policy.get_layer("final_pass"),
        actor.policy.get_layer("study_capacity"),
        actor.policy.get_layer("final_scores"),
        actor.response_global_scores,
        actor.boundary_policy,
        actor.completion_policy,
        actor.rb1_sensei_prior,
        actor.rb1_chasing_prior,
    )
    return [actor.ron_price] + [
        weight for layer in layers for weight in layer.trainable_variables
    ]


class ImitationTrainer(trainer.CriticTrainer):
    """Separate match prediction updates from private policy updates."""

    def __init__(self, *, network, features, learning_rate, weighted):
        super().__init__(network, features, learning_rate)
        self.weighted = weighted
        self.human_variables = (
            private_actor_variables(network.actor)
            + network.actor.current.trainable_variables
        )
        self.gather_size = None
        self.match_optimizer = trainer.AdamW(
            learning_rate=MATCH_LEARNING_RATE,
            weight_decay=1e-4,
            clipnorm=1.0,
        )
        self.match_optimizer.build(self.network.trainable_variables)

    @tf.function(reduce_retracing=True)
    def update(self, batch, valid, diagnostics=True):
        features = batch["features"]
        match = "paired" in batch
        if not match:
            supported = restoration.policy_target_supported(
                features, batch["head"], batch["expert"]
            )
        with tf.GradientTape() as tape:
            outputs = self.network.actor(
                features,
                training=False,
                score_policy=not match,
                include_q=False,
            )
            observed = self.network.chosen_inputs(
                features, outputs, batch["chosen"]
            )
            labels = joint_settlement.payment_labels(
                points=batch["payment_points"],
                public=observed,
                ending_kind=batch["ending_kind"],
                ending_source=batch["ending_source"],
                ending_tenpai=batch["ending_tenpai"],
                boundary_event=batch["boundary_event"],
            )
            labels["q_adjustment"] = batch["q_adjustment"]
            critic_valid = valid
            options = dict(
                gradient_weights={"payment_nll": auxiliary.BELIEF_WEIGHT}
            )
            if match:
                critic_valid &= batch["critic"]
                labels["event_adjustment"] = batch["forecast"][
                    :, forecast.EVENT
                ]
                labels["paired"] = batch["paired"]
                labels["replay"] = batch["critic"]
                # The pair mean has its own denominator. Recompute the
                # chunk gradients with the actual global upstream weights.
                options = dict(
                    gradient_metrics=(
                        *auxiliary.CRITIC_WEIGHTS,
                        "paired_q_loss",
                    )
                )
            statistics = self.network.critic.supervised_statistics(
                observed,
                labels,
                valid=critic_valid,
                diagnostics=diagnostics,
                **options,
            )
            terms = {}
            if not match:
                current = actor_layers.distribution(
                    outputs, batch["head"], batch["legal"]
                )
                with tape.stop_recording():
                    if self.weighted:
                        gaps = batch["frozen"][:, 0]
                        baseline_supported = batch["frozen"][:, 1] > 0
                        weights, weight_metrics = imitation_weights(
                            gaps, valid & supported, self.gather_size
                        )
                    else:
                        weights = tf.cast(valid & supported, tf.float32)
                cross_entropy = -tf.gather(
                    current, batch["expert"], batch_dims=1
                )
                terms = {"weighted_ce": (cross_entropy * weights, supported)}
                if self.weighted:
                    terms["candidate_regression"] = (
                        candidate_regression(
                            current, batch["frozen"][:, 2:], batch["legal"]
                        ),
                        supported,
                    )
                if diagnostics:
                    expert_matches = tf.math.top_k(
                        current, k=3
                    ).indices == tf.cast(batch["expert"][:, None], tf.int32)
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
                                    supported
                                    & tf.reduce_any(expert_matches, -1),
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
            cost, known = alternative_payments(
                self.network, batch, outputs, tape
            )
            terms["alternative_ron_nll"] = (cost, known)
            terms["alternative_ron_coverage"] = (
                tf.cast(known, tf.float32),
                valid,
            )
            metrics, supervised = auxiliary.reduce_terms(
                chosen=batch["chosen"],
                features=features,
                labels=batch["labels"],
                outputs=(
                    self.network.supervised_heads(
                        features, outputs, training=True
                    )
                    if match
                    else outputs
                ),
                valid=valid,
                terms=terms,
                critic_statistics=statistics,
                trace=batch.get("forecast"),
            )
            groups = auxiliary.objective_terms(metrics, supervised)
            if match:
                groups["supervised_loss"] += (
                    auxiliary.BELIEF_WEIGHT
                    * metrics["alternative_ron_nll"]
                    * metrics["alternative_ron_coverage"]
                )
                loss = (
                    groups["supervised_loss"]
                    + PAIR_WEIGHT * metrics["paired_q_loss"]
                )
            else:
                current_loss = tf.add_n(
                    [
                        supervised[name]
                        for name in (
                            "opponent_shanten_loss",
                            "opponent_ukeire_loss",
                            "opponent_hand_count_loss",
                            "ron_eligibility_loss",
                        )
                    ]
                )
                groups["q_component"] = tf.constant(0.0)
                groups["belief_loss"] = current_loss
                groups["belief_component"] = (
                    auxiliary.BELIEF_WEIGHT * current_loss
                )
                groups["supervised_loss"] = groups["belief_component"]
                loss = metrics["weighted_ce"] + groups["supervised_loss"]
                if self.weighted:
                    loss += REGRESSION_WEIGHT * metrics["candidate_regression"]
                    metrics.update(weight_metrics)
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
                self.match_optimizer if match else self.optimizer,
                tape,
                loss,
                (
                    self.network.trainable_variables
                    if match
                    else self.human_variables
                ),
            ),
            **groups,
            "joint_loss": loss,
        }
