"""One boundary law routes immediate and surviving values and settlements."""

import numpy
import tensorflow as tf

from log_dataset import scoring
from model import actions, critic, joint_settlement, network
from tests import settlement_reference
from training import self_play


def example():
    return settlement_reference.critic_example()


def test_survival_support_eliminates_bank_enumeration_exactly():
    # Exhaust all allowed/required/resolved deposit combinations, including
    # inconsistent public states and ron/triple-ron preemption. Readiness and
    # nagashi masks vary independently; last-discard facts cannot constrain
    # the later surviving branch.
    masks = numpy.indices((16, 16, 16)).reshape(3, -1).T
    size = len(masks)
    deposits = joint_settlement.DEPOSITS.astype(bool)
    rng = numpy.random.default_rng(651)
    inputs = {
        "deposit_allowed": deposits[masks[:, 0]],
        "deposit_required": deposits[masks[:, 1]],
        "resolved_deposits": deposits[masks[:, 2]],
        "tenpai_required": deposits[rng.integers(16, size=size)],
        "nagashi_allowed": deposits[rng.integers(16, size=size)],
        "ending_draw_kind": rng.integers(3, size=size, dtype=numpy.int32),
        "ending_tenpai": rng.integers(-1, 2, size=(size, 4), dtype=numpy.int32),
        "ending_safe": rng.integers(2, size=(size, 3)).astype(bool),
        "immediate_event_legal": numpy.zeros((size, 60), bool),
        "immediate_bank_legal": numpy.zeros((size, 60, 16), bool),
    }
    inputs = {name: tf.constant(value) for name, value in inputs.items()}
    expected = tf.reduce_any(
        joint_settlement.event_legal(
            joint_settlement.branch_inputs(inputs, tf.zeros(size, tf.bool))
        ),
        axis=-1,
    )
    numpy.testing.assert_array_equal(
        joint_settlement.survival_event_support(inputs), expected
    )


def test_raw_q_is_masked_mixture_and_regression_cannot_move_gate():
    layer, inputs = example()
    layer.q_head.layers[-1].kernel.assign(
        tf.zeros_like(layer.q_head.layers[-1].kernel)
    )
    layer.q_head.layers[-1].bias.assign([3.0, -1.0] + [100.0] * 59)
    layer.boundary_gate.bias.assign([0.0, numpy.log(3.0)] + [0.0] * 59)
    with tf.GradientTape(persistent=True) as tape:
        output = layer.action_components(inputs["state"])
        loss = tf.square(output["conditional_q"][0, 1] - 2.0)
        gate_loss = -tf.math.log(output["boundary_probability"][0, 1])
    numpy.testing.assert_allclose(output["action_q"], 0, atol=1e-6)
    numpy.testing.assert_array_equal(output["boundary_probability"][:, 2:], 0)
    assert tape.gradient(loss, layer.boundary_gate.kernel) is None
    gradient = tape.gradient(loss, layer.q_head.layers[-1].bias).numpy()
    numpy.testing.assert_array_equal(gradient[[0, *range(2, 61)]], 0)
    assert gradient[1] != 0
    assert (
        tf.linalg.norm(tape.gradient(gate_loss, layer.boundary_gate.bias)) > 0
    )
    safe = tf.concat([inputs["state"][:, :-61], tf.one_hot([0], 61)], axis=-1)
    numpy.testing.assert_allclose(layer.action_q(safe), 3.0)

    # Reuse the settlement branch's support, including public tenpai, but
    # never carry this cut's genbutsu exclusion into the later hand ending.
    inputs["tenpai_required"] = tf.constant([[False, True, False, False]])
    factors = joint_settlement.conditional_factors(
        {**inputs, **layer.distributions(inputs)}, tf.constant([False])
    )
    expected, _, legal = joint_settlement.event_probabilities(factors)
    support = tf.reduce_any(legal, -1)
    policy = layer.policy_components(safe, support)
    beliefs_only = layer.policy_components(safe, support, include_q=False)
    assert "conditional_q" not in beliefs_only
    assert "action_q" not in beliefs_only
    for name in ("boundary_probability", "survival_event_probability"):
        numpy.testing.assert_allclose(beliefs_only[name], policy[name])
    future = policy["survival_event_probability"]
    numpy.testing.assert_allclose(future, expected, atol=1e-6)
    numpy.testing.assert_array_equal(tf.boolean_mask(future, ~support), 0)
    assert not support[0, joint_settlement.EVENTS.index((2, -1, 0, 0))]
    assert future[0, joint_settlement.EVENTS.index((0, 0, 2, 0))] > 0
    numpy.testing.assert_allclose(tf.reduce_sum(future), 1.0, atol=1e-6)

    ending = tf.concat([safe[:, :-61], tf.one_hot([1], 61)], -1)
    numpy.testing.assert_array_equal(
        layer.policy_components(ending, support)["survival_event_probability"],
        0,
    )
    layer.boundary_gate.bias.assign([-1000.0] + [0.0] * 60)
    unlikely = layer.policy_components(inputs["state"], support)
    assert unlikely["boundary_probability"][0, 0] == 0
    numpy.testing.assert_allclose(
        tf.reduce_sum(unlikely["survival_event_probability"]), 1.0, atol=1e-6
    )


def test_immediate_ron_trains_immediate_settlement_and_value_only():
    layer, inputs = example()
    points = numpy.zeros((1, 40), numpy.int32)
    points[0, scoring.CELLS.index((0, 0, 1))] = 1000
    labels = joint_settlement.payment_labels(
        points=points,
        public=inputs,
        ending_kind=tf.constant([0]),
        ending_source=tf.constant([0]),
        ending_tenpai=tf.zeros((1, 4), tf.int32),
        boundary_event=tf.constant([1]),
    )
    labels = joint_settlement.prepare_supervision(
        inputs, {**labels, "valid": tf.ones(1)}
    )
    # A legal observed event stays supervised even when its learned
    # probability underflows. Cross-entropy operates on finite logits.
    layer.boundary_gate.bias.assign([0.0, -1000.0] + [0.0] * 59)
    assert (
        layer.action_components(inputs["state"])["boundary_probability"][0, 1]
        == 0
    )

    with tf.GradientTape(persistent=True) as tape:
        statistics = layer.chunk_statistics(inputs, labels)
        metrics = critic.metrics_from_statistics(statistics)
        likelihood = metrics["conditional_payment_nll"]
        value = metrics["conditional_q_mse"]
    assert numpy.isfinite(list(metrics.values())).all()
    assert metrics["q_target_coverage"] == 1
    assert statistics[critic.CRITIC_METRICS.index("boundary_nll"), 1] == 1
    assert metrics["boundary_nll"] > 900
    assert (
        tf.linalg.norm(tape.gradient(likelihood, layer.immediate_score.kernel))
        > 0
    )
    numpy.testing.assert_array_equal(
        tape.gradient(likelihood, layer.total_score.kernel), 0
    )
    numpy.testing.assert_array_equal(
        tape.gradient(value, layer.boundary_gate.kernel), 0
    )
    gradient = tape.gradient(value, layer.q_head.layers[-1].bias).numpy()
    assert gradient[1] != 0
    numpy.testing.assert_array_equal(gradient[[0, *range(2, 61)]], 0)
    # Reporting-only metrics need no backward graph. Restricting the VJP to
    # the actual settlement/Q objective preserves every parameter gradient.
    objective_metrics = ("payment_nll", "conditional_q_mse")
    upstream = numpy.zeros((len(critic.CRITIC_METRICS), 2), numpy.float32)
    upstream[[critic.CRITIC_METRICS.index(x) for x in objective_metrics], 0] = (
        1.2,
        3.8,
    )
    weights = [
        variable.value.read_value() for variable in layer.trainable_variables
    ]
    arguments = {
        "inputs": inputs,
        "labels": labels,
        "weights": weights,
        "upstream": tf.constant(upstream),
        "gradients": [tf.zeros_like(weight) for weight in weights],
    }
    full = layer.chunk_gradients(**arguments)
    restricted = layer.chunk_gradients(
        **arguments, gradient_metrics=objective_metrics
    )
    for expected, actual in zip(
        tf.nest.flatten(full), tf.nest.flatten(restricted)
    ):
        numpy.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
    forecast = layer.joint_distributions(inputs)
    numpy.testing.assert_allclose(
        tf.reduce_sum(forecast["joint_probability"]), 1.0, atol=2e-5
    )


def test_actor_reads_both_detached_beliefs_without_conditional_values():
    features = {
        name: numpy.array(value[:1])
        for name, value in self_play.initial_features(37714).items()
    }
    safe, unsafe = numpy.flatnonzero(features["discard_action_legal"][0])[:2]
    safe_base = safe if safe < 34 else [4, 13, 22][safe - 34]
    features["genbutsu_to_seat"][0, 1:, safe_base] = 1
    model = network.JointPolicyPayment()
    model.actor(features, training=False)
    model.compile_training()
    projection = model.actor.boundary_policy.kernel
    projection.assign(
        tf.reshape(tf.linspace(-2.0, 2.0, projection.shape[0]), [-1, 1])
    )
    gate = model.critic.boundary_gate
    gate.kernel.assign(tf.zeros_like(gate.kernel))
    gate.bias.assign(tf.zeros_like(gate.bias))
    event = model.critic.event
    event.kernel.assign(tf.zeros_like(event.kernel))
    event.bias.assign(tf.zeros_like(event.bias))
    before = model.actor(features, training=False)
    active = critic.active_candidates(features, before["selected"])
    for name in ("boundary_probability", "survival_event_probability"):
        numpy.testing.assert_allclose(
            tf.reduce_sum(tf.boolean_mask(before[name], active), -1),
            1.0,
            atol=1e-6,
        )
        numpy.testing.assert_array_equal(
            tf.boolean_mask(before[name], ~active), 0
        )
    safe_row = numpy.flatnonzero(before["selected"][:, 1] == safe)[0]
    ron = joint_settlement.EVENTS.index((0, 0, 2, 0))
    assert before["boundary_probability"][safe_row, ron + 1] == 0
    assert before["survival_event_probability"][safe_row, ron] > 0

    # Keep the shared Q trunk and boundary gate fixed while replacing every
    # conditional value, including survival. Export/training still need them.
    readout = model.critic.q_head.layers[-1]
    readout.kernel.assign(tf.zeros_like(readout.kernel))
    readout.bias.assign(tf.linspace(-1000.0, 1000.0, 61))
    changed_values = model.actor(features, training=False)
    assert (
        numpy.max(
            numpy.abs(before["conditional_q"] - changed_values["conditional_q"])
        )
        > 900
    )
    for name in ("boundary_probability", "survival_event_probability"):
        numpy.testing.assert_array_equal(before[name], changed_values[name])
    for name in actions.TRAIN_POLICY_HEADS:
        numpy.testing.assert_array_equal(before[name], changed_values[name])

    # A survival-heavy forecast changes the preference between the safe and
    # unsafe cuts. This catches an inert or accidentally disconnected input.
    projection.assign(
        tf.concat([tf.linspace(-2.0, 2.0, 61), tf.zeros(60)], 0)[:, None]
    )
    previous = model.actor(features, training=False)["discard_policy_logits"][0]
    gate.bias.assign([8.0] + [0.0] * 60)
    with tf.GradientTape(persistent=True) as tape:
        changed_beliefs = model.actor(features, training=False)
        logits = changed_beliefs["discard_policy_logits"][0]
        preference = logits[safe] - logits[unsafe]
    assert abs(float(preference - (previous[safe] - previous[unsafe]))) > 0.1
    assert (
        numpy.max(
            numpy.abs(
                changed_beliefs["boundary_probability"]
                - changed_values["boundary_probability"]
            )
        )
        > 0.1
    )
    numpy.testing.assert_array_equal(
        changed_beliefs["conditional_q"], changed_values["conditional_q"]
    )
    assert all(
        gradient is None
        for gradient in tape.gradient(preference, gate.trainable_variables)
    )
    gradient = tape.gradient(preference, projection)
    assert numpy.isfinite(gradient).all()
    assert float(tf.linalg.norm(gradient)) > 0

    # Read only the surviving-hand event distribution. Its shared event
    # readout can shift all cuts together, so inspect a raw policy logit.
    projection.assign(
        tf.concat([tf.zeros(61), 10 * tf.one_hot(ron, 60)], 0)[:, None]
    )
    previous = model.actor(features, training=False)
    event.bias.assign([8.0])
    with tf.GradientTape(persistent=True) as tape:
        changed_future = model.actor(features, training=False)
        logit = changed_future["discard_policy_logits"][0, safe]
    assert abs(float(logit - previous["discard_policy_logits"][0, safe])) > 0.01
    numpy.testing.assert_array_equal(
        changed_future["boundary_probability"], previous["boundary_probability"]
    )
    numpy.testing.assert_array_equal(
        changed_future["conditional_q"], previous["conditional_q"]
    )
    assert all(
        gradient is None
        for gradient in tape.gradient(logit, event.trainable_variables)
    )
    gradient = tape.gradient(logit, projection)
    assert numpy.isfinite(gradient).all()
    assert float(tf.linalg.norm(gradient)) > 0


def test_private_actor_updates_preserve_prediction_inputs():
    from training import imitation

    features = self_play.initial_features(26125610)
    model = network.JointPolicyPayment()
    actor = model.actor
    before = actor(features, training=False)
    private = imitation.private_actor_variables(actor)
    assert len(private) == len({id(w) for w in private})
    for name in (
        "policy_evidence",
        "public_threat_context",
        "actor_refinement",
        "actor_refinement_1",
        "win_accept_logit",
    ):
        for w in actor.policy.get_layer(name).trainable_variables:
            assert any(v is w for v in private)
    for weight in private:
        weight.assign_add(tf.ones_like(weight) * 0.001)
    after = actor(features, training=False)
    assert not numpy.array_equal(
        before["policy_context"], after["policy_context"]
    )
    for key in (
        "actor_board",
        "decision_board",
        "candidate_context",
        "belief_context",
        "conditional_q",
        "boundary_probability",
        "survival_event_probability",
        "candidate_ron_logits",
        "route_affinity_logits",
        "reach_logits",
    ):
        numpy.testing.assert_array_equal(before[key], after[key], err_msg=key)


def test_current_belief_adjustment_is_private_to_actor():
    features = self_play.initial_features(37714)
    net = network.JointPolicyPayment()
    actor = net.actor
    before = actor(features, training=False)
    frozen = net.candidate_context(features, before)
    base = actor(features, training=False, score_policy=False)
    for name in (
        "opponent_shanten_logits",
        "opponent_ukeire_by_shanten_logits",
        "opponent_concealed_counts",
        "ron_eligibility_logits",
        "route_affinity_logits",
        "candidate_ron_logits",
    ):
        numpy.testing.assert_allclose(before[name], base[name], atol=1e-5)
    for weight in actor.current.trainable_variables:
        weight.assign(
            tf.random.stateless_normal(weight.shape, [17, 31], stddev=0.01)
        )
    after = actor(features, training=False)
    for name in (
        "opponent_shanten_logits",
        "opponent_ukeire_by_shanten_logits",
        "opponent_concealed_counts",
        "ron_eligibility_logits",
        "policy_context",
    ):
        assert not numpy.array_equal(before[name], after[name]), name
    for name in (
        "route_affinity_logits",
        "conditional_q",
        "boundary_probability",
        "survival_event_probability",
        "round_completion_yaku_logits",
        "round_completion_score_logits",
        "reach_logits",
    ):
        numpy.testing.assert_array_equal(
            before[name], after[name], err_msg=name
        )
    numpy.testing.assert_array_equal(
        net.candidate_context(features, after), frozen
    )
