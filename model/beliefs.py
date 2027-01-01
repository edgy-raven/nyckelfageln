"""Opponent belief heads, constraints and supervision."""

import math

import tensorflow as tf

from model import (
    actions,
    head_features,
    input_features,
    losses,
    payment_scoring,
)

TENPAI_UKEIRE_WEIGHT = 9.0


def held_count_context(inputs):
    """Known meld copies and unseen physical copies."""
    tile = tf.cast(input_features.meld_tile_ids(inputs)[:, 1:], tf.int32)
    red = tf.cast(input_features.meld_tile_red(inputs)[:, 1:], tf.bool)
    code = tf.where(red, 34 + tile // 9, tile)
    valid = tf.cast(input_features.meld_tile_valid(inputs)[:, 1:], tf.float32)
    lower = tf.reduce_sum(tf.one_hot(code, 37) * valid[..., None], axis=(2, 3))
    unseen = 4 - tf.cast(inputs["known_unavailable_counts"], tf.float32)
    unseen_red = (
        1
        - tf.cast(inputs["candidate_hand_red"][:, 0], tf.float32)
        - tf.cast(inputs["public_visible_red_counts"], tf.float32)
    )
    correction = tf.linalg.matmul(unseen_red, tf.one_hot([4, 13, 22], 34))
    available = tf.concat([unseen - correction, unseen_red], -1)
    return lower, available


@tf.keras.utils.register_keras_serializable(package="nejimakidori")
class ExpectedCounts(tf.keras.layers.Layer):
    """Allocate each opponent's concealed hand size across available tiles."""

    def call(self, values):
        logits, inputs = values
        _, available = held_count_context(inputs)
        size = 13 - 3 * tf.reduce_sum(
            tf.cast(
                input_features.meld_tile_valid(inputs)[:, 1:, :, 0], tf.float32
            ),
            axis=-1,
        )
        logits = tf.where(available[:, None] > 0, logits, -1e9)
        return tf.nn.softmax(logits, axis=-1) * size[..., None]


class StructuralWait(tf.keras.layers.Layer):
    """Joint tenpai-and-improving probability as stable tile-wise logits."""

    def call(self, outputs):
        shanten_log = tf.nn.log_softmax(outputs["opponent_shanten_logits"], -1)
        improving = outputs["opponent_ukeire_by_shanten_logits"][..., 0, :]
        return (
            shanten_log[..., 0, None]
            - tf.nn.softplus(-improving)
            - tf.reduce_logsumexp(
                tf.stack(
                    [
                        shanten_log[..., 0, None] - tf.nn.softplus(improving),
                        tf.broadcast_to(
                            tf.reduce_logsumexp(shanten_log[..., 1:], -1)[
                                ..., None
                            ],
                            tf.shape(improving),
                        ),
                    ],
                    -1,
                ),
                -1,
            )
        )


BELIEF_HEADS = (
    "opponent_shanten_logits",
    "opponent_ukeire_by_shanten_logits",
    "opponent_concealed_counts",
)


COMPLETION_HEADS = (
    "round_completion_yaku_logits",
    "round_completion_score_logits",
)


# Immediate named prediction inputs in the forward graph. Each boundary
# refers to the constrained value at that stage. Public features, learned
# latents and raw logits internal to a belief's own refinement are outside
# this contract. The joint response reads the accepted child's discard.
BELIEF_INPUTS = {
    "opponent_wait_logits": (
        "opponent_shanten_logits",
        "opponent_ukeire_by_shanten_logits",
    ),
    "round_completion_yaku_logits": ("opponent_concealed_counts",),
    "round_completion_score_logits": ("round_completion_yaku_logits",),
    "ron_eligibility_logits": (
        "round_completion_yaku_logits",
        "opponent_concealed_counts",
    ),
    "candidate_ron_logits": ("opponent_wait_logits", "ron_eligibility_logits"),
    "shanten_weighted_ukeire": (
        "opponent_shanten_logits",
        "opponent_ukeire_by_shanten_logits",
    ),
    "policy_context": (
        "opponent_shanten_logits",
        "shanten_weighted_ukeire",
        "opponent_concealed_counts",
        "round_completion_yaku_logits",
        "round_completion_score_logits",
    ),
    "discard_policy_logits": (
        "policy_context",
        "route_affinity_logits",
        "candidate_ron_logits",
    ),
    "riichi_policy_logits": (
        "policy_context",
        "route_affinity_logits",
        "candidate_ron_logits",
    ),
    # The scorer is shared. On kan rows the ron input is fixed to zero by
    # the discard-only mask, so its value cannot distinguish legal kans.
    "kan_action_logits": (
        "policy_context",
        "route_affinity_logits",
        "candidate_ron_logits",
    ),
    "win_decision_logits": ("policy_context",),
    "call_choice": ("policy_context",),
    "response_policy_logits": ("call_choice", "discard_policy_logits"),
    "critic_state": (
        "opponent_shanten_logits",
        "opponent_ukeire_by_shanten_logits",
        "opponent_concealed_counts",
        "round_completion_yaku_logits",
        "round_completion_score_logits",
        "route_affinity_logits",
    ),
}


class Evidence(tf.keras.layers.Layer):
    def call(self, logits):
        return {
            name: (
                logits[name] / 4
                if name == BELIEF_HEADS[2]
                else (
                    tf.sigmoid(logits[name])
                    if name in (BELIEF_HEADS[1], COMPLETION_HEADS[0])
                    else tf.nn.softmax(logits[name], axis=-1)
                )
            )
            for name in BELIEF_HEADS + COMPLETION_HEADS
        }


class TileAttention(tf.keras.layers.Layer):
    """Refine count and wait marginals jointly across all 34 tile types."""

    def __init__(self):
        super().__init__(name="tile_attention", dtype="float32")
        self.context = tf.keras.layers.Dense(3 * 64, dtype="float32")
        # Keep variables and belief readouts in float32; attention activations
        # use BF16 to reduce the training workspace without loss scaling.
        self.tokens = tf.keras.layers.Dense(128, dtype="mixed_bfloat16")
        self.attention = [
            tf.keras.layers.MultiHeadAttention(
                num_heads=4, key_dim=32, dtype="mixed_bfloat16"
            )
            for _ in range(1)
        ]
        self.attention_norm = [
            tf.keras.layers.LayerNormalization(dtype="float32")
            for _ in range(1)
        ]
        self.feedforward_norm = [
            tf.keras.layers.LayerNormalization(dtype="float32")
            for _ in range(1)
        ]
        self.feedforward = [
            tf.keras.Sequential(
                [
                    tf.keras.layers.Dense(
                        256, activation="gelu", dtype="mixed_bfloat16"
                    ),
                    tf.keras.layers.Dense(128, dtype="mixed_bfloat16"),
                ]
            )
            for _ in range(1)
        ]
        for layer in self.feedforward:
            layer.dtype_policy = "mixed_bfloat16"
        # Zero initialization preserves the base belief predictions.
        self.correction = tf.keras.layers.Dense(
            6,
            kernel_initializer="zeros",
            bias_initializer="zeros",
            dtype="float32",
        )

    def encode(self, inputs, hidden, counts, waits, shanten):
        lower, available = held_count_context(inputs)
        red_tiles = tf.one_hot([4, 13, 22], 34)
        # Estimates used by the shared refinement are evidence. The residual
        # paths below still train each base readout from its own labels.
        count = ExpectedCounts()([tf.stop_gradient(counts), inputs]) / 4
        tile_features = tf.concat(
            [
                count[:, :, :34, None],
                tf.einsum("bsr,rt->bst", count[:, :, 34:], red_tiles)[
                    ..., None
                ],
                tf.transpose(
                    tf.sigmoid(tf.stop_gradient(waits)),
                    [0, 1, 3, 2],
                ),
                lower[:, :, :34, None] / 4,
                tf.einsum("bsr,rt->bst", lower[:, :, 34:], red_tiles)[
                    ..., None
                ],
                tf.broadcast_to(
                    available[:, None, :34, None] / 4,
                    tf.shape(lower[:, :, :34, None]),
                ),
                tf.broadcast_to(
                    tf.einsum("br,rt->bt", available[:, 34:], red_tiles)[
                        :, None, :, None
                    ],
                    tf.shape(lower[:, :, :34, None]),
                ),
            ],
            axis=-1,
        )
        values = self.tokens(
            tf.concat(
                [
                    tile_features,
                    tf.broadcast_to(
                        inputs["tile_embedding"][:, None],
                        [tf.shape(counts)[0], 3, 34, input_features.TILE_WIDTH],
                    ),
                    tf.broadcast_to(
                        tf.reshape(self.context(hidden), [-1, 3, 1, 64]),
                        [tf.shape(counts)[0], 3, 34, 64],
                    ),
                    tf.broadcast_to(
                        tf.nn.softmax(tf.stop_gradient(shanten))[:, :, None],
                        [tf.shape(counts)[0], 3, 34, 4],
                    ),
                ],
                axis=-1,
            )
        )
        values = tf.reshape(values, [-1, 34, 128])
        for attention, attention_norm, feedforward, feedforward_norm in zip(
            self.attention,
            self.attention_norm,
            self.feedforward,
            self.feedforward_norm,
        ):
            normalized = attention_norm(values)
            values = values + attention(normalized, normalized)
            values = values + feedforward(feedforward_norm(values))
        return values

    def call(
        self,
        inputs,
        hidden,
        counts,
        waits,
        shanten,
        training=False,
        evidence=None,
    ):
        if evidence is None:
            values = self.encode(
                inputs={
                    name: inputs[name]
                    for name in (
                        "meld_tiles",
                        "known_unavailable_counts",
                        "candidate_hand_red",
                        "public_visible_red_counts",
                        "tile_embedding",
                    )
                },
                hidden=hidden,
                counts=counts,
                waits=waits,
                shanten=shanten,
            )
        else:
            # The layer autocasts evidence to FP32; restore the original
            # activation dtype before applying independent readout dropout.
            values = tf.reshape(
                tf.cast(evidence["belief_tile_hidden"], tf.bfloat16),
                [-1, 34, 128],
            )
        correction = tf.concat(
            [
                tf.reshape(
                    self.correction(losses.head_dropout(values, training)),
                    [-1, 3, 34, 6],
                )[..., :2],
                tf.reshape(
                    self.correction(losses.head_dropout(values, training)),
                    [-1, 3, 34, 6],
                )[..., 2:],
            ],
            axis=-1,
        )
        return (
            counts
            + tf.concat(
                [
                    correction[..., 0],
                    tf.gather(correction[..., 1], [4, 13, 22], axis=2),
                ],
                axis=2,
            ),
            waits + tf.transpose(correction[..., 2:], [0, 1, 3, 2]),
            tf.reshape(values, [-1, 3, 34, 128]),
        )


class WaitResidual(tf.keras.layers.Layer):
    """Nonlinear correction for the three opponents' ready tile logits."""

    def __init__(self):
        super().__init__(name="wait_residual", dtype="float32")
        self.seeded = tf.keras.initializers.GlorotUniform(seed=26123400)
        self.hidden = self.add_weight(
            shape=(759, 64), initializer=self.seeded, name="hidden"
        )
        self.bias = self.add_weight(
            shape=(64,), initializer="zeros", name="bias"
        )
        self.output_kernel = self.add_weight(
            shape=(64, 102), initializer="zeros", name="output_kernel"
        )

    def load_own_variables(self, store):
        self.legacy = len(store) == 0
        if self.legacy:
            self.hidden.assign(self.seeded(self.hidden.shape))
            self.bias.assign(tf.zeros_like(self.bias))
            self.output_kernel.assign(tf.zeros_like(self.output_kernel))
        else:
            super().load_own_variables(store)

    def call(self, hidden, training=False):
        x = losses.head_dropout(hidden, training)
        x = tf.nn.gelu(tf.matmul(x, self.hidden) + self.bias)
        return tf.reshape(tf.matmul(x, self.output_kernel), [-1, 3, 34])


class Tenpai(tf.keras.layers.Layer):
    """Separate readiness, wait cardinality and conditional tile attention."""

    def __init__(self):
        super().__init__(name="tenpai", dtype="float32")
        self.kernel = self.add_weight(
            shape=(128, 13), initializer="zeros", name="kernel"
        )

    def load_own_variables(self, store):
        self.legacy = len(store) == 0
        if self.legacy:
            self.kernel.assign(tf.zeros_like(self.kernel))
        else:
            super().load_own_variables(store)

    def call(self, shanten, waits, tiles, correction):
        # Preserve the four-way posterior at transfer. The binary loss only
        # trains the ready logit, not the relative scores of distances 1..3.
        scores = tf.matmul(tiles, self.kernel)
        pooled = tf.reduce_mean(scores[..., :7], axis=-2)
        other = shanten[..., 1:]
        normalizer = tf.reduce_logsumexp(other, axis=-1, keepdims=True)
        shanten = tf.concat(
            [
                shanten[..., :1]
                - tf.stop_gradient(normalizer)
                + pooled[..., :1],
                other - normalizer,
            ],
            axis=-1,
        )

        # Interpolate adjacent bins around the inherited expected wait size.
        # Small pseudocounts allow learning non-adjacent outcomes immediately.
        base = waits[..., 0, :]
        sizes = tf.constant([1.0, 2.0, 3.0, 4.0, 7.0, 13.0])
        mass = tf.reduce_sum(
            tf.sigmoid(tf.stop_gradient(base)), -1, keepdims=True
        )
        tail = tf.clip_by_value(
            (mass - sizes[:-1]) / (sizes[1:] - sizes[:-1]), 0.0, 1.0
        )
        prior = tf.pad(
            tail, [[0, 0], [0, 0], [1, 0]], constant_values=1.0
        ) - tf.pad(tail, [[0, 0], [0, 0], [0, 1]])
        count = pooled[..., 1:] + tf.math.log(
            prior + [0.005, 0.005, 0.002, 0.0005, 0.0001, 0.00001]
        )
        probability = tf.nn.softmax(count)
        expected = tf.reduce_sum(probability * sizes, -1, keepdims=True)
        attention = tf.nn.softmax(scores[..., 7:], axis=-2)
        residual = tf.reduce_sum(
            probability[..., None, :] * (34 * attention - 1), axis=-1
        )
        raw = base + residual + correction
        ready = calibrated_waits(raw, expected)
        return (
            shanten,
            tf.concat([ready[..., None, :], waits[..., 1:, :]], 2),
            count,
            raw,
        )


def calibrated_waits(logits, expected):
    """Match the count while retaining tile order and bounded probabilities."""
    # Shift log odds first so that low-probability tiles stay unlikely.
    p = tf.sigmoid(logits)
    shift = (expected - tf.reduce_sum(p, -1, keepdims=True)) / tf.maximum(
        tf.reduce_sum(p * (1 - p), -1, keepdims=True), 0.1
    )
    p = tf.sigmoid(logits + tf.clip_by_value(shift, -2.0, 2.0))
    # Remove any remaining excess proportionally, or fill available capacity.
    mass = tf.reduce_sum(p, -1, keepdims=True)
    delta = expected - mass
    p += tf.where(
        delta < 0,
        p * delta / tf.maximum(mass, 1.0),
        (1 - p) * delta / tf.maximum(34 - mass, 1.0),
    )
    p = tf.clip_by_value(p, 1e-7, 1 - 1e-7)
    return tf.math.log(p) - tf.math.log1p(-p)


class OpponentShanten(tf.keras.layers.Layer):
    """One shared four-class readout conditioned on each opponent's evidence."""

    def __init__(self):
        super().__init__(name="opponent_shanten", dtype="float32")
        self.board = tf.keras.layers.Dense(48, use_bias=False, dtype="float32")
        self.observation = tf.keras.layers.Dense(48, dtype="float32")
        self.readout = tf.keras.layers.Dense(
            4, kernel_initializer="zeros", dtype="float32"
        )

    def call(self, values, training=False):
        hidden, inputs, opponent_rows = values
        observed = tf.concat(
            [
                tf.cast(opponent_rows, tf.float32),
                tf.one_hot(
                    tf.reduce_sum(
                        tf.cast(
                            input_features.meld_tile_valid(inputs)[:, 1:, :, 0]
                            > 0,
                            tf.int32,
                        ),
                        -1,
                    ),
                    5,
                ),
                tf.cast(
                    tf.range(1, 4)[None]
                    == tf.cast(
                        inputs["dealer_relative_seat"][:, None], tf.int32
                    ),
                    tf.float32,
                )[..., None],
                tf.one_hot(tf.cast(inputs["riichi_state"][:, 1:], tf.int32), 3),
                tf.cast(
                    inputs["opponent_discard_count"][:, 1:, None], tf.float32
                )
                / 24,
                tf.broadcast_to(
                    tf.cast(
                        inputs["live_wall_count"][:, None, None], tf.float32
                    )
                    / 70,
                    [tf.shape(hidden)[0], 3, 1],
                ),
            ],
            axis=-1,
        )
        return self.readout(
            losses.head_dropout(
                tf.nn.gelu(
                    self.board(hidden)[:, None] + self.observation(observed)
                ),
                training,
            )
        )


class CompletionEvidence(tf.keras.layers.Layer):
    """Shared opponent yaku residual from observed and inferred tiles."""

    def __init__(self):
        super().__init__(dtype="float32", autocast=False)
        self.hidden = tf.keras.layers.Dense(
            64, activation="gelu", dtype="float32"
        )
        self.readout = tf.keras.layers.Dense(
            math.prod(actions.ACTOR_OUTPUTS[COMPLETION_HEADS[0]][1:]),
            kernel_initializer="zeros",
            dtype="float32",
        )

    def evidence(self, inputs, counts):
        # Physical code counts distinguish red fives from ordinary fives.
        red = tf.cast(inputs["candidate_hand_red"][:, 0], tf.float32)
        own = tf.concat(
            [
                tf.cast(inputs["candidate_hand_counts"][:, 0], tf.float32)
                - tf.linalg.matmul(red, tf.one_hot([4, 13, 22], 34)),
                red,
            ],
            -1,
        )
        lower, available = held_count_context(inputs)
        expected = tf.cast(counts, tf.float32) + lower
        physical = tf.concat([own[:, None], available[:, None], expected], 1)
        base = tf.constant(list(range(34)) + [4, 13, 22])
        suit = tf.one_hot(tf.minimum(base // 9, 3), 4)
        summary = tf.concat(
            [
                tf.linalg.matmul(physical, suit) / 14.0,
                tf.linalg.matmul(
                    physical
                    * tf.gather(
                        tf.cast(inputs["dora_multiplicity"], tf.float32),
                        base,
                        axis=-1,
                    )[:, None],
                    suit,
                )
                / 14.0,
                physical[..., 34:],
            ],
            -1,
        )
        return tf.concat(
            [
                tf.broadcast_to(
                    tf.reshape(summary[:, :2], [-1, 1, 22]),
                    [tf.shape(counts)[0], 3, 22],
                ),
                summary[:, 2:],
            ],
            -1,
        )

    def call(self, inputs, counts, opponent_rows, observed, training=False):
        hidden = self.hidden(
            tf.concat(
                [
                    self.evidence(inputs, counts),
                    tf.cast(opponent_rows, tf.float32),
                    tf.repeat(observed[:, None], 3, axis=1),
                ],
                -1,
            )
        )
        return hidden, self.readout(losses.head_dropout(hidden, training))


class Beliefs(tf.keras.Model):
    """Shared opponent and hand-completion beliefs from the board encoder."""

    def __init__(self):
        super().__init__(name="beliefs", autocast=False)
        self.refinement = tf.keras.Sequential(
            [
                tf.keras.layers.LayerNormalization(dtype="float32"),
                tf.keras.layers.Dense(
                    (384), activation="gelu", dtype="float32"
                ),
                tf.keras.layers.Dense(
                    512, kernel_initializer="zeros", dtype="float32"
                ),
            ],
            name="belief_refinement",
        )
        self.refinement.dtype_policy = "float32"
        self.heads = {
            name: (
                OpponentShanten()
                if name == BELIEF_HEADS[0]
                else tf.keras.layers.Dense(
                    math.prod(actions.ACTOR_OUTPUTS[name]),
                    dtype="float32",
                    name=name.removesuffix("_logits") + "_scores",
                )
            )
            for name in BELIEF_HEADS + COMPLETION_HEADS
        }
        self.private_hidden = {
            name: tf.keras.layers.Dense(
                96 if name in BELIEF_HEADS[1:] else 128,
                activation="gelu",
                dtype="float32",
                name=name.removesuffix("_logits") + "_hidden",
            )
            for name in BELIEF_HEADS + COMPLETION_HEADS
        }
        self.tile_attention = TileAttention()
        self.tenpai = Tenpai()
        self.wait_residual = WaitResidual()
        self.completion_evidence = CompletionEvidence()
        self.completion_yaku_mask = payment_scoring.CompletionMask(
            dtype="float32"
        )
        self.completion_score_mask = payment_scoring.CompletionScoreMask(
            dtype="float32"
        )
        self.completion_coupling = payment_scoring.CompletionScoreCoupling(
            dtype="float32"
        )
        self.expected_counts = ExpectedCounts(dtype="float32")

    def call(
        self,
        inputs,
        hidden,
        opponent_rows,
        opponents=None,
        training=False,
        evidence=None,
        observed=None,
    ):
        if observed is None:
            observed = head_features.observed(inputs)
        if evidence is not None and "belief_hidden" in evidence:
            hidden = evidence["belief_hidden"]
        else:
            hidden = tf.concat(
                [
                    hidden + self.refinement(hidden),
                    observed,
                ],
                axis=-1,
            )
        if opponents is None:
            outputs = {
                name: tf.reshape(
                    (
                        self.heads[name](
                            [
                                self.private_hidden[name](hidden),
                                inputs,
                                opponent_rows,
                            ],
                            training=training,
                        )
                        if name == BELIEF_HEADS[0]
                        else self.heads[name](
                            self.private_hidden[name](
                                losses.head_dropout(hidden, training)
                            )
                        )
                    ),
                    [-1, *actions.ACTOR_OUTPUTS[name]],
                )
                for name in BELIEF_HEADS
            }
            (
                outputs[BELIEF_HEADS[2]],
                outputs[BELIEF_HEADS[1]],
                outputs["belief_tile_hidden"],
            ) = self.tile_attention(
                inputs=inputs,
                hidden=hidden,
                counts=outputs[BELIEF_HEADS[2]],
                waits=outputs[BELIEF_HEADS[1]],
                shanten=outputs[BELIEF_HEADS[0]],
                training=training,
                evidence=evidence,
            )
            (
                raw_shanten,
                outputs[BELIEF_HEADS[1]],
                outputs["wait_count_logits"],
                outputs["uncalibrated_wait"],
            ) = self.tenpai(
                outputs[BELIEF_HEADS[0]],
                outputs[BELIEF_HEADS[1]],
                outputs["belief_tile_hidden"],
                self.wait_residual(hidden, training=training),
            )
            outputs[BELIEF_HEADS[0]] = tf.where(
                (
                    (inputs["riichi_state"][:, 1:, None] > 0)
                    | (
                        tf.reduce_sum(
                            tf.cast(
                                input_features.meld_tile_valid(inputs)[
                                    :, 1:, :, 0
                                ]
                                > 0,
                                tf.int32,
                            ),
                            -1,
                        )[..., None]
                        == 4
                    )
                )
                & (tf.range(4)[None, None] != 0),
                -1e4,
                raw_shanten,
            )
            outputs["concealed_scores"] = outputs[BELIEF_HEADS[2]]
            outputs[BELIEF_HEADS[2]] = self.expected_counts(
                [outputs[BELIEF_HEADS[2]], inputs]
            )
        else:
            outputs = dict(opponents)
        outputs.update(
            {
                name: tf.reshape(
                    self.heads[name](
                        self.private_hidden[name](
                            losses.head_dropout(hidden, training)
                        )
                    ),
                    [-1, *actions.ACTOR_OUTPUTS[name]],
                )
                for name in COMPLETION_HEADS
            }
        )
        for name in COMPLETION_HEADS:
            raw = outputs[name]
            if name == COMPLETION_HEADS[0]:
                if evidence is not None and "opponent_yaku_hidden" in evidence:
                    outputs["opponent_yaku_hidden"] = evidence[
                        "opponent_yaku_hidden"
                    ]
                    residual = self.completion_evidence.readout(
                        losses.head_dropout(
                            outputs["opponent_yaku_hidden"], training
                        )
                    )
                else:
                    outputs["opponent_yaku_hidden"], residual = (
                        self.completion_evidence(
                            inputs,
                            tf.stop_gradient(
                                outputs[BELIEF_HEADS[2]]
                                if evidence is None
                                else evidence[BELIEF_HEADS[2]]
                            ),
                            opponent_rows,
                            observed,
                            training=training,
                        )
                    )
                raw = tf.concat(
                    [
                        raw[:, :1],
                        raw[:, 1:]
                        + tf.reshape(
                            residual,
                            [-1, 3, *actions.ACTOR_OUTPUTS[name][1:]],
                        ),
                    ],
                    axis=1,
                )
                values = self.completion_yaku_mask([raw, inputs])
            else:
                values = self.completion_coupling(
                    [
                        self.completion_score_mask([raw, inputs]),
                        tf.stop_gradient(
                            (outputs if evidence is None else evidence)[
                                COMPLETION_HEADS[0]
                            ][:, :1]
                        ),
                        inputs,
                    ]
                )
            outputs[name] = values
        outputs["belief_hidden"] = hidden
        return outputs


def count_weights(features):
    """Strategic weights for direct count supervision."""
    base = tf.constant(list(range(34)) + [4, 13, 22])
    winds = tf.cast(features["seat_wind"][:, 1:], tf.int32) + 27
    prevailing = tf.cast(features["prevailing_wind"], tf.int32) + 27
    yakuhai = (
        (base[None, None] >= 31)
        | (base[None, None] == winds[..., None])
        | (base[None, None] == prevailing[:, None, None])
    )
    return (
        1
        + 9
        * tf.gather(
            tf.cast(features["dora_multiplicity"], tf.float32), base, axis=-1
        )[:, None]
        + 9 * tf.cast(tf.range(37) >= 34, tf.float32)
        + 4 * tf.cast(yakuhai, tf.float32)
    )


def belief_loss_terms(features, labels, outputs, mean=losses.mean_valid):
    """Opponent supervision for joint training."""
    terms = {
        "opponent_shanten_loss": losses.classification(
            labels["opponent_shanten"], outputs[BELIEF_HEADS[0]], mean=mean
        ),
    }
    terms["opponent_ukeire_loss"] = ukeire_loss(
        labels, outputs, mean=mean
    ) + 0.1 * wait_count_loss(labels, outputs["wait_count_logits"], mean)
    known, _ = held_count_context(features)
    target = tf.cast(labels["opponent_hand_counts"], tf.float32) - known
    terms["opponent_hand_count_loss"] = mean(
        tf.square(outputs[BELIEF_HEADS[2]] - target),
        labels["opponent_hand_counts"] >= 0,
        count_weights(features),
    )
    return terms


def wait_count_loss(labels, logits, mean=losses.mean_valid):
    tiles = tf.cast(labels["opponent_ukeire"], tf.int32)
    count = tf.reduce_sum(tiles, axis=-1)
    known = (labels["opponent_shanten"] == 0) & tf.reduce_all(
        tiles >= 0, axis=-1
    )
    valid = ((count >= 1) & (count <= 9)) | (count == 13)
    bucket = tf.where(count == 13, 5, tf.clip_by_value(count - 1, 0, 4))
    return mean(
        tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=bucket, logits=logits
        ),
        known & valid,
    )


def ukeire_loss(labels, outputs, mean=losses.mean_valid):
    target = tf.cast(labels["opponent_ukeire"], tf.float32)
    distance = tf.cast(labels["opponent_shanten"], tf.int32)
    logits = tf.gather(
        outputs["opponent_ukeire_by_shanten_logits"],
        tf.maximum(distance, 0),
        axis=2,
        batch_dims=2,
    )
    valid = (target >= 0) & (distance[..., None] >= 0)
    tenpai = valid & (distance[..., None] == 0)
    other = valid & (distance[..., None] > 0)
    losses = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=tf.maximum(target, 0), logits=logits
    )
    tenpai_loss = mean(losses, tenpai)
    other_loss = mean(losses, other)
    return tf.math.divide_no_nan(
        TENPAI_UKEIRE_WEIGHT * tenpai_loss + other_loss,
        TENPAI_UKEIRE_WEIGHT * mean(tf.ones_like(target), tenpai)
        + mean(tf.ones_like(target), other),
    )


def completion_loss_terms(labels, outputs, mean=losses.mean_valid):
    """Masked supervised yaku and score completion likelihoods."""
    metrics = {}
    metrics["completion_yaku_loss"] = mean(
        tf.nn.sigmoid_cross_entropy_with_logits(
            labels=tf.maximum(
                tf.cast(labels["round_completion_yaku"], tf.float32), 0
            ),
            logits=outputs["round_completion_yaku_logits"],
        ),
        labels["round_completion_yaku"] >= 0,
    )
    metrics["completion_score_loss"] = mean(
        tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=tf.maximum(
                tf.cast(labels["round_completion_score"][:, :1], tf.int32), 0
            ),
            logits=outputs["round_completion_score_logits"],
        ),
        labels["round_completion_score"][:, :1] >= 0,
    )
    return metrics


class CurrentBeliefs(tf.keras.layers.Layer):
    """Policy-side corrections. The critic reads the original posteriors."""

    def __init__(self):
        super().__init__(dtype="float32", name="current_beliefs")
        self.tile = self.add_weight(
            name="tile", shape=(128, 17), initializer="zeros"
        )

    def load_own_variables(self, store):
        if len(store) == 0:
            for w in self.weights:
                w.assign(tf.zeros_like(w))
        else:
            super().load_own_variables(store)

    def call(self, features, outputs):
        hidden = tf.stop_gradient(outputs["belief_tile_hidden"])
        # Per opponent, pool four shanten and six wait-count adjustments.
        # Each tile also predicts four ukeire, ordinary/red count and ron.
        delta = tf.matmul(hidden, self.tile)
        pooled = tf.reduce_mean(delta[..., :10], axis=2)
        shanten = outputs[BELIEF_HEADS[0]]
        shanten = tf.where(shanten > -1e4, shanten + pooled[..., :4], shanten)
        count = outputs["wait_count_logits"] + pooled[..., 4:]
        expected = tf.reduce_sum(
            tf.nn.softmax(count) * [1.0, 2.0, 3.0, 4.0, 7.0, 13.0],
            -1,
            keepdims=True,
        )
        waits = outputs[BELIEF_HEADS[1]][..., 1:, :] + tf.transpose(
            delta[..., 11:14], [0, 1, 3, 2]
        )
        ready = calibrated_waits(
            outputs["uncalibrated_wait"] + delta[..., 10], expected
        )
        counts = outputs["concealed_scores"] + tf.concat(
            [delta[..., 14], tf.gather(delta[..., 15], [4, 13, 22], axis=2)],
            axis=2,
        )
        current = {
            BELIEF_HEADS[0]: shanten,
            BELIEF_HEADS[1]: tf.concat([ready[..., None, :], waits], axis=2),
            BELIEF_HEADS[2]: ExpectedCounts(dtype="float32")(
                [counts, features]
            ),
            "wait_count_logits": count,
            "ron_eligibility_logits": outputs["ron_eligibility_logits"]
            + delta[..., 16],
        }
        current["opponent_wait_logits"] = StructuralWait(dtype="float32")(
            current
        )
        return current
