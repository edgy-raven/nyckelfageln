"""Assembly of the shared actor, beliefs and payment critic."""

import tensorflow as tf

from log_dataset import call_states, focus_sampling
from model import actor as actor_layers
from model import (
    beliefs,
    boundary,
    candidate_predictions,
    critic,
    encoder,
    head_features,
    joint_settlement,
    losses,
)


def compile_event_memory(operation):
    """Shorten only empty suffixes, with a full-width path for long hands."""
    compiled = tf.function(operation, jit_compile=True)

    def call(events, initial):
        batch, width = events.shape[:2]
        if not batch or batch < 256 or width != 192:
            return compiled(events, initial)
        lengths = tf.reduce_max(
            tf.where(events[:, :, 0] > 0, tf.range(1, width + 1), 0), axis=1
        )
        order = tf.argsort(lengths)
        first = batch * 3 // 8
        second = batch * 7 // 8
        fits = (tf.gather(lengths, order[first - 1]) <= 64) & (
            tf.gather(lengths, order[second - 1]) <= 128
        )

        def grouped():
            parts = []
            for begin, end, size in (
                (0, first, 64),
                (first, second, 128),
                (second, batch, width),
            ):
                ids = order[begin:end]
                keys = compiled(
                    tf.gather(events[:, :size], ids), tf.gather(initial, ids)
                )
                parts.append(tf.pad(keys, [[0, 0], [0, width - size], [0, 0]]))
            return tf.gather(
                tf.concat(parts, 0), tf.math.invert_permutation(order)
            )

        return tf.cond(fits, grouped, lambda: compiled(events, initial))

    return call


def fixed_chunk_compile(operation, chunk_size):
    """Compile static batches directly and chunk only variable-length rows."""
    compiled = tf.function(operation, jit_compile=True)

    def call(*inputs, **kwargs):
        tensor_kwargs = {
            name: value
            for name, value in kwargs.items()
            if any(map(tf.is_tensor, tf.nest.flatten(value)))
        }
        options = {
            name: value
            for name, value in kwargs.items()
            if name not in tensor_kwargs
        }
        arguments = (inputs, tensor_kwargs)
        first = tf.nest.flatten(arguments)[0]
        # The parent board has a static local batch. Only sparse calls and
        # legal candidate rows need the fixed-size loop below.
        if first.shape[0]:
            return compiled(*inputs, **kwargs)
        batch = tf.shape(first)[0]
        chunks = (batch + chunk_size - 1) // chunk_size
        padded = chunks * chunk_size

        def split(value):
            shape = value.shape[1:]
            rows = tf.pad(value, [(0, padded - batch)] + [(0, 0)] * shape.rank)
            rows = tf.reshape(rows, [-1, chunk_size, *shape])
            return tf.ensure_shape(rows, [None, chunk_size, *shape])

        batched = tf.nest.map_structure(split, arguments)
        args, named = tf.nest.map_structure(
            lambda value: tf.TensorSpec(value.shape[1:], value.dtype), batched
        )
        concrete = compiled.get_concrete_function(*args, **named, **options)
        outputs = tf.nest.map_structure(
            lambda value: tf.TensorSpec(value.shape, value.dtype),
            concrete.structured_outputs,
        )
        result = tf.map_fn(
            lambda parts: compiled(*parts[0], **parts[1], **options),
            batched,
            fn_output_signature=outputs,
            parallel_iterations=1,
        )

        def restore(value):
            shape = tf.shape(value)
            rows = tf.reshape(value, tf.concat([[-1], shape[2:]], axis=0))
            return rows[: batch * (shape[1] // chunk_size)]

        return tf.nest.map_structure(restore, result)

    return call


class JointPolicyPayment(tf.keras.Model):
    """Shared policy, beliefs, auxiliaries and payment critic."""

    def __init__(self):
        super().__init__(autocast=False)
        (
            inputs,
            actor_board,
            board,
            candidates,
            selected,
            structure,
            opponent_rows,
            neural,
            memory,
            move,
        ) = encoder.encode_inputs()
        observed = head_features.Observed(
            name="head_features", dtype="float32"
        )(inputs)
        candidate_evidence = head_features.Candidate(
            name="candidate_features", dtype="float32"
        )([neural, selected])
        self.beliefs = beliefs.Beliefs()
        belief_logits = self.beliefs(
            neural,
            hidden=board,
            opponent_rows=opponent_rows,
            observed=observed,
            training=False,
        )
        # Downstream heads read probabilities and scaled counts as evidence. The
        # original logits retain gradients for each head's supervised loss.
        belief_probability = {
            name: tf.keras.ops.stop_gradient(value)
            for name, value in beliefs.Evidence(dtype="float32")(
                {
                    name: belief_logits[name]
                    for name in beliefs.BELIEF_HEADS + beliefs.COMPLETION_HEADS
                }
            ).items()
        }
        wait = beliefs.StructuralWait(dtype="float32")(belief_logits)
        eligibility = tf.keras.layers.Dense(
            34, dtype="float32", name="candidate_ron"
        )(
            tf.keras.layers.Dense(
                128,
                activation="gelu",
                dtype="float32",
                name="ron_eligibility_hidden",
            )(
                tf.keras.layers.Concatenate(dtype="float32")(
                    [
                        tf.keras.layers.RepeatVector(3)(board),
                        tf.keras.layers.RepeatVector(3)(observed),
                        belief_logits["opponent_yaku_hidden"],
                        belief_probability["round_completion_yaku_logits"][
                            :, 1:, 0
                        ],
                    ]
                )
            )
        )
        # Policy evidence weights improving-tile slices by their shanten mass.
        shanten, improving, counts = (
            belief_probability[name] for name in beliefs.BELIEF_HEADS
        )
        flatten = tf.keras.layers.Flatten(dtype="float32")
        concatenate = tf.keras.layers.Concatenate(dtype="float32")
        completion = concatenate(
            [
                flatten(belief_probability[name])
                for name in beliefs.COMPLETION_HEADS
            ]
        )
        # Keep the board forecast as a tie prior, but do not feed a mixed
        # declaration forecast to the policy when both branches are legal.
        choice = tf.keras.ops.equal(inputs["decision_phase"], 3)
        shared = concatenate(
            [
                flatten(belief_probability[beliefs.COMPLETION_HEADS[0]]),
                tf.keras.ops.where(
                    choice[:, None],
                    0.0,
                    flatten(belief_probability[beliefs.COMPLETION_HEADS[1]]),
                ),
            ]
        )
        predicted = tf.keras.layers.Dense(
            256, activation="gelu", dtype="float32", name="policy_evidence"
        )(
            concatenate(
                [
                    actor_board,
                    observed,
                    flatten(shanten),
                    flatten(
                        tf.keras.layers.Multiply(
                            name="shanten_weighted_ukeire", dtype="float32"
                        )([shanten[..., None], improving])
                    ),
                    flatten(counts),
                    shared,
                ]
            )
        )
        threat = tf.keras.layers.Lambda(
            focus_sampling.visible_threat_tensor,
            output_shape=(),
            name="public_threat",
        )(inputs)
        threat_context = tf.keras.layers.Dense(
            256,
            use_bias=False,
            kernel_initializer="zeros",
            name="public_threat_context",
            dtype="float32",
        )(tf.keras.ops.cast(threat[:, None], "float32"))
        predicted = tf.keras.layers.Add(dtype="float32")(
            [predicted, threat_context]
        )
        context = concatenate([actor_board, predicted])
        for block in range(2):
            context = tf.keras.layers.Add(dtype="float32")(
                [
                    context,
                    tf.keras.Sequential(
                        [
                            tf.keras.layers.LayerNormalization(dtype="float32"),
                            tf.keras.layers.Dense(
                                384, activation="gelu", dtype="float32"
                            ),
                            tf.keras.layers.Dense(
                                768, kernel_initializer="zeros", dtype="float32"
                            ),
                        ],
                        name=(
                            "actor_refinement"
                            if block == 0
                            else "actor_refinement_1"
                        ),
                    )(context),
                ]
            )
        # Critic and belief losses retain their direct encoder paths.
        # The private actor stack learns above detached lower encodings.
        encoded = {
            "candidate": candidates,
            "memory": memory,
            "decision_move": move,
            "head_features": observed,
            "candidate_features": candidate_evidence,
            "board": board,
            "actor_board": actor_board,
            "selected": selected,
            "structure": structure,
            "opponent_rows": opponent_rows,
            **belief_logits,
            "opponent_wait_logits": wait,
            "ron_eligibility_logits": eligibility,
            "belief_context": concatenate(
                [flatten(shanten), flatten(improving), flatten(counts)]
            ),
            "completion_context": completion,
            "public_threat": threat,
            "declaration_choice": choice,
            "policy_context": context,
        }
        self.context = critic.HandContext(dtype="float32")
        self.public = critic.PublicContext(dtype="float32")
        self.player_context = critic.PlayerContext(dtype="float32")
        self.critic = critic.PaymentCritic(
            belief_offset=candidates.shape[-1],
            engineered_width=observed.shape[-1] + 89,
            player_width=self.player_context(
                [inputs, opponent_rows, selected]
            ).shape[-1],
        )

        predictions = candidate_predictions.predict(
            inputs=inputs,
            candidates=candidates,
            evidence=candidate_evidence,
            selected=selected,
            wait_logits=wait,
            eligibility_logits=eligibility,
        )
        outputs = {
            **predictions,
            **actor_layers.build_board_heads(inputs, context, observed),
            **actor_layers.build_policy_heads(
                inputs=inputs,
                context=context,
                candidates=move,
                selected=selected,
                predictions=predictions,
                observed=observed,
                evidence=candidate_evidence,
            ),
        }
        # Auxiliary heads have visible-route and hindsight targets.
        # Only predictions enter the actor; labels stay in the trainer.
        self.actor = actor_layers.CallPolicy(
            tf.keras.Model(inputs, {**outputs, **encoded}, autocast=False),
            self.context,
            self.beliefs,
            self.policy_values,
        )
        # Both paths reuse the same local/accepted-call encodings. Unused
        # final policy readouts have no path to the critic objective.
        self.encoder = self.actor

    def load_weights(self, filepath, **kwargs):
        status = super().load_weights(filepath, **kwargs)
        policy = self.actor.policy
        policy.get_layer("study_capacity").convert(
            policy.get_layer("final_scores")
        )
        return status

    def supervised_heads(self, features, outputs, training=False):
        """Reread private heads without perturbing policy or critic evidence."""
        inputs = call_states.base(call_states.with_completion(features))
        supervised = self.beliefs(
            inputs=inputs,
            hidden=outputs["board"],
            opponent_rows=outputs["opponent_rows"],
            training=training,
            evidence=outputs,
            observed=outputs["head_features"],
        )
        eligibility = self.actor.policy.get_layer("candidate_ron")(
            losses.head_dropout(
                self.actor.policy.get_layer("ron_eligibility_hidden")(
                    tf.concat(
                        [
                            tf.repeat(outputs["board"][:, None], 3, axis=1),
                            tf.repeat(
                                outputs["head_features"][:, None], 3, axis=1
                            ),
                            outputs["opponent_yaku_hidden"],
                            tf.stop_gradient(
                                tf.sigmoid(
                                    outputs["round_completion_yaku_logits"][
                                        :, 1:, 0
                                    ]
                                )
                            ),
                        ],
                        axis=-1,
                    )
                ),
                training,
            )
        )
        route = self.actor.policy.get_layer("route_affinity")(
            self.actor.policy.get_layer("route_hidden")(
                losses.head_dropout(
                    tf.concat(
                        [
                            outputs["candidate"],
                            outputs["candidate_features"][:, :89],
                        ],
                        axis=-1,
                    ),
                    training,
                )
            )
        )
        return {
            **outputs,
            **supervised,
            "ron_eligibility_logits": eligibility,
            "route_affinity_logits": tf.where(
                outputs["route_affinity_logits"] > -1e8, route, -1e9
            ),
            "candidate_ron_logits": tf.where(
                (
                    (outputs["selected"][:, 1] >= 112)
                    & (outputs["selected"][:, 1] < 260)
                )[:, None],
                outputs["candidate_ron_logits"],
                candidate_predictions.RonRisk(dtype="float32")(
                    [
                        eligibility,
                        outputs["opponent_wait_logits"],
                        inputs,
                        outputs["selected"],
                    ]
                ),
            ),
        }

    def compile_training(self, *, fixed_chunks=False):
        """Call after initialization so tracing binds live Keras variables."""
        self.actor.bucket_calls = not fixed_chunks
        self.actor.fold_candidate_readout(
            lambda operation: (
                fixed_chunk_compile(operation, 4096)
                if fixed_chunks
                else tf.function(operation, reduce_retracing=True)
            )
        )
        # Keep sparse selection outside of compiled numerical blocks.
        for layer in self.actor.policy.layers:
            if isinstance(layer, tf.keras.Sequential) and layer.name.startswith(
                "actor_refinement"
            ):
                layer.call = (
                    fixed_chunk_compile(layer.call, 256)
                    if fixed_chunks
                    else tf.function(
                        layer.call, jit_compile=True, reduce_retracing=True
                    )
                )
        if fixed_chunks:
            # Event batches are fixed. Hypothetical branches reuse memory.
            memory = self.actor.policy.get_layer("event_memory")
            memory.call = compile_event_memory(memory.call)
            # Both readers also run on a variable number of accepted calls.
            for name in ("predictive_reader", "decision_reader"):
                reader = self.actor.policy.get_layer(name)
                reader.call = fixed_chunk_compile(reader.call, 256)
            self.beliefs.tile_attention.encode = fixed_chunk_compile(
                self.beliefs.tile_attention.encode, 256
            )
        else:
            self.beliefs.tile_attention.encode = tf.function(
                self.beliefs.tile_attention.encode,
                jit_compile=True,
                reduce_retracing=True,
            )
        self.critic.distributions = tf.function(
            self.critic.distributions, jit_compile=True
        )
        self.critic.joint_distributions = tf.function(
            self.critic.joint_distributions, jit_compile=True
        )
        self.critic.chunk_statistics = tf.function(
            self.critic.chunk_statistics, jit_compile=True
        )
        self.critic.chunk_gradients = tf.function(
            self.critic.chunk_gradients, jit_compile=True
        )
        self.critic.action_components = tf.function(
            self.critic.action_components, jit_compile=True
        )
        self.critic.policy_components = tf.function(
            self.critic.policy_components, jit_compile=True
        )
        # Rebuild the detached inference graph with the compiled chunk body.
        self.policy_values = tf.function(
            self.policy_values.python_function, reduce_retracing=True
        )
        self.actor.policy_values = self.policy_values
        self.critic.candidate_chunk = tf.function(
            self.critic.candidate_chunk, jit_compile=True
        )
        self.critic.supervised_statistics = tf.function(
            self.critic.supervised_statistics
        )

    @tf.function(reduce_retracing=True)
    def policy_values(self, features, encoded, include_q=True):
        """Detached outcome beliefs and Q metadata; only beliefs feed policy."""
        active = critic.active_candidates(features, encoded["selected"])
        state = tf.stop_gradient(
            self.candidate_context(features, encoded, active)
        )
        chunk_size = 1024
        rows = tf.shape(state)[0]
        selected = tf.boolean_mask(encoded["selected"], active)
        public = critic.public_inputs(features, selected)
        survival_legal = joint_settlement.survival_event_support(public)
        events = len(joint_settlement.EVENTS)
        names = (
            "boundary_probability",
            "survival_event_probability",
            "ron_cost",
        )
        public["honba"] = tf.gather(features["honba"], selected[:, 0])
        widths = [events + 1, events, 1]
        if include_q:
            names += ("conditional_q",)
            widths += [events + 1]
        chunks = tf.TensorArray(
            tf.float32,
            size=0,
            dynamic_size=True,
            element_shape=[chunk_size, sum(widths)],
        )
        for begin in tf.range(0, rows, chunk_size):
            tf.autograph.experimental.set_loop_options(parallel_iterations=1)
            indices = tf.minimum(begin + tf.range(chunk_size), rows - 1)
            parts = self.critic.policy_components(
                tf.gather(state, indices),
                tf.gather(survival_legal, indices),
                include_q=include_q,
                public={
                    k: tf.gather(public[k], indices)
                    for k in (
                        "dealer",
                        "honba",
                        "public_fu",
                        "public_bonus",
                        "opened",
                        "riichi_required",
                        "yakuman_allowed",
                        "pao_payer",
                    )
                },
            )
            chunks = chunks.write(
                begin // chunk_size,
                tf.concat(
                    [parts[name] for name in names],
                    axis=-1,
                ),
            )
        values = tf.stop_gradient(chunks.concat()[:rows])
        values = tf.scatter_nd(
            tf.where(active),
            values,
            [tf.shape(encoded["selected"])[0], values.shape[-1]],
        )
        return dict(zip(names, tf.split(values, widths, -1)))

    def candidate_context(self, features, encoded, mask=None):
        if mask is not None:
            encoded = {
                name: (
                    tf.boolean_mask(value, mask)
                    if name
                    in (
                        "selected",
                        "structure",
                        "candidate_context",
                        "route_affinity_logits",
                        "candidate_completion",
                        "engineered_context",
                        "decision_board",
                        "critic_ron",
                    )
                    else value
                )
                for name, value in encoded.items()
            }
        state = tf.concat(
            [
                encoded["candidate_context"],
                self.public(
                    [features, encoded["selected"], encoded["structure"]]
                ),
                tf.sigmoid(tf.stop_gradient(encoded["route_affinity_logits"])),
                encoded["candidate_completion"],
                encoded["engineered_context"],
                tf.reshape(
                    self.player_context(
                        [
                            features,
                            encoded["opponent_rows"],
                            encoded["selected"],
                        ]
                    ),
                    (-1, 4 * self.critic.player_width),
                ),
            ],
            axis=-1,
        )

        state = tf.concat([state, encoded["decision_board"]], axis=-1)
        return tf.concat(
            [
                state,
                tf.stop_gradient(tf.sigmoid(encoded["critic_ron"])),
                tf.cast(
                    boundary.legal(features, encoded["selected"]), tf.float32
                ),
            ],
            axis=-1,
        )

    def call(self, inputs):
        outputs = self.actor(inputs[0])
        # Reuse the actor encoder output for critic supervision.
        return {
            **outputs,
            **self.supervised_outputs(inputs, outputs),
        }

    def chosen_inputs(self, features, encoded, chosen):
        """One observed action per row, with the shared transition contract."""
        recorded = (
            tf.gather(chosen, encoded["selected"][:, 0])
            == encoded["selected"][:, 1]
        )
        selected = tf.boolean_mask(encoded["selected"], recorded)
        return {
            **joint_settlement.public_inputs(features),
            "state": self.candidate_context(features, encoded, recorded),
            **critic.public_inputs(features, selected),
        }

    def supervised_outputs(self, inputs, encoded):
        features, labels, _ = inputs
        recorded_inputs = self.chosen_inputs(
            features, encoded, critic.chosen_actions(features, labels)
        )
        if not self.critic.built:
            self.critic(
                {name: value[:1] for name, value in recorded_inputs.items()}
            )
        return {
            "critic_statistics": self.critic.supervised_statistics(
                recorded_inputs, inputs[2]
            )
        }
