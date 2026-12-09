"""Assembly of the shared actor, beliefs and payment critic."""

import tensorflow as tf

from log_dataset import call_states, focus_sampling
from model import actor as actor_layers
from model import (
    beliefs,
    candidate_predictions,
    critic,
    encoder,
    head_features,
    joint_settlement,
    losses,
)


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
            critic_rivers,
            neural,
        ) = encoder.encode_inputs()
        observed = head_features.Observed(
            name="head_features", dtype="float32"
        )(inputs)
        candidate_evidence = head_features.Candidate(
            name="candidate_features", dtype="float32"
        )([neural, selected])
        self.beliefs = beliefs.Beliefs()
        belief_logits = self.beliefs(
            neural, hidden=board, rivers=critic_rivers, training=False
        )
        # Downstream heads read these probabilities as fixed evidence. The
        # original logits retain gradients for each head's supervised loss.
        belief_probability = {
            name: tf.keras.ops.stop_gradient(value)
            for name, value in beliefs.Probabilities(dtype="float32")(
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
                    completion,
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
            "head_features": observed,
            "candidate_features": candidate_evidence,
            "board": board,
            "actor_board": actor_board,
            "selected": selected,
            "structure": structure,
            "critic_rivers": critic_rivers,
            **belief_logits,
            "opponent_wait_logits": wait,
            "ron_eligibility_logits": eligibility,
            "belief_context": concatenate(
                [flatten(shanten), flatten(improving), flatten(counts)]
            ),
            "completion_context": completion,
            "public_threat": threat,
            "policy_context": context,
        }
        self.context = critic.HandContext(dtype="float32")
        self.public = critic.PublicContext(dtype="float32")
        self.player_context = critic.PlayerContext(dtype="float32")
        self.critic = critic.PaymentCritic(
            belief_offset=candidates.shape[-1],
            engineered_width=observed.shape[-1] + candidate_evidence.shape[-1],
            player_width=self.player_context(
                [inputs, critic_rivers, selected]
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
                candidates=tf.keras.ops.stop_gradient(candidates),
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
        )
        # Both paths reuse the same local/accepted-call encodings. Unused
        # final policy readouts have no path to the critic objective.
        self.encoder = self.actor

    def supervised_heads(self, features, outputs, training=False):
        """Reread private heads without perturbing policy or critic evidence."""
        inputs = call_states.base(call_states.with_completion(features))
        supervised = self.beliefs(
            inputs=inputs,
            hidden=outputs["board"],
            rivers=outputs["critic_rivers"],
            training=training,
            evidence=outputs,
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
                        [outputs["candidate"], outputs["candidate_features"]],
                        axis=-1,
                    ),
                    training,
                )
            )
        )
        return {
            **outputs,
            **supervised,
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

    def compile_training(self):
        """Call after initialization so tracing binds live Keras variables."""
        # Fuse fixed numerical blocks; sparse hand deduplication and policy
        # assembly stay outside XLA. Shared layers are compiled only once.
        for layer in self.actor.policy._flatten_layers():
            if isinstance(
                layer, (encoder.SuitResidual, encoder.RiverEncoding)
            ) or (
                isinstance(layer, tf.keras.Sequential)
                and layer.name in ("actor_refinement", "actor_refinement_1")
            ):
                layer.call = tf.function(
                    layer.call, jit_compile=True, reduce_retracing=True
                )
                if isinstance(layer, encoder.SuitResidual):
                    # Retaining every fused intermediate exceeds memory on
                    # call-heavy batches. Replay these deterministic blocks.
                    layer.call = tf.recompute_grad(layer.call)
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
        self.critic.candidate_chunk = tf.function(
            self.critic.candidate_chunk, jit_compile=True
        )
        self.critic.supervised_statistics = tf.function(
            self.critic.supervised_statistics
        )

    def candidate_context(self, features, encoded):
        return tf.concat(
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
                            encoded["critic_rivers"],
                            encoded["selected"],
                        ]
                    ),
                    (-1, 4 * self.critic.player_width),
                ),
            ],
            axis=-1,
        )

    def call(self, inputs):
        outputs = self.actor(inputs[0])
        # Reuse the actor encoder output for critic supervision.
        state = self.candidate_context(inputs[0], outputs)
        return {
            **outputs,
            **self.supervised_outputs(inputs, outputs, state),
        }

    def chosen_inputs(self, features, encoded, state, chosen):
        """One observed action per row, with the shared transition contract."""
        recorded = (
            tf.gather(chosen, encoded["selected"][:, 0])
            == encoded["selected"][:, 1]
        )
        selected = tf.boolean_mask(encoded["selected"], recorded)
        return {
            **joint_settlement.public_inputs(features),
            "state": tf.boolean_mask(state, recorded),
            **critic.public_inputs(features, selected),
        }

    def supervised_outputs(self, inputs, encoded, state):
        features, labels, _ = inputs
        recorded_inputs = self.chosen_inputs(
            features, encoded, state, critic.chosen_actions(features, labels)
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
