"""Temporal board, sparse decisions and additive retained-hand evidence."""

import tensorflow as tf

from log_dataset import call_states
from model import actions, input_features, temporal


class HandBank(tf.keras.layers.Layer):
    """Sum contextual tile vectors for all resulting hands in one matmul."""

    def call(self, values):
        inputs, rows = values
        counts = tf.cast(inputs["candidate_hand_counts"], self.compute_dtype)
        tile_sum = tf.matmul(counts, rows[:, :34])
        return tf.concat(
            [
                tile_sum / 4,
                counts,
                tf.cast(inputs["candidate_hand_red"], self.compute_dtype),
                tf.cast(inputs["candidate_yaku_shanten"], self.compute_dtype),
                tf.cast(
                    inputs["candidate_hand_yaku_possibility"],
                    self.compute_dtype,
                ),
                tf.reshape(
                    tf.cast(inputs["candidate_melds"], self.compute_dtype),
                    [-1, 16, 204],
                ),
            ],
            -1,
        )


class DecisionMove(tf.keras.layers.Layer):
    """Share the move correction across policy, settlement and Q."""

    def __init__(self):
        super().__init__(name="decision_move", dtype="mixed_bfloat16")
        self.board = tf.keras.layers.Dense(640, dtype=self.dtype_policy)
        self.move = tf.keras.layers.Dense(
            640, use_bias=False, dtype=self.dtype_policy
        )
        self.project = tf.keras.layers.Dense(384, dtype=self.dtype_policy)

    def call(self, inputs):
        features, rows, board, candidate, selected = inputs
        candidate = tf.stop_gradient(candidate)
        owner = selected[:, 0]
        hands = tf.cast(
            input_features.gather(
                actions.candidate_hand_indices(features), selected, nd=True
            ),
            tf.int32,
        )
        counts = tf.cast(features["candidate_hand_counts"], self.compute_dtype)
        retained = tf.matmul(counts, rows[:, :34])
        cut = tf.where(selected[:, 1] < 111, selected[:, 1] % 37, 37)
        base = tf.gather(list(range(34)) + [4, 13, 22, 38], cut)
        states = tf.concat(
            [
                candidate,
                tf.gather_nd(retained, tf.stack([owner, hands], axis=-1)) / 4,
                tf.gather_nd(rows, tf.stack([owner, base], axis=-1)),
                tf.one_hot(cut, 38, dtype=self.compute_dtype),
            ],
            axis=-1,
        )
        z = self.move(states) + tf.gather(self.board(board), owner)
        return candidate + self.project(tf.nn.gelu(z))


@tf.keras.utils.register_keras_serializable(package="nejimakidori")
class DecisionCandidates(tf.keras.layers.Layer):
    """Local discard/riichi, pass and kan candidates in joint action IDs."""

    def __init__(self, **kwargs):
        super().__init__(**{**kwargs, "autocast": False})
        self.context = tf.keras.layers.Dense(
            192, activation="gelu", dtype=self.dtype_policy
        )
        self.projection = tf.keras.layers.Dense(
            384, activation="gelu", dtype=self.dtype_policy
        )

    def build(self, input_shape):
        self.context.build(input_shape[2])
        self.projection.build(
            (None, input_shape[1][-1] + 205 + input_features.TILE_WIDTH)
        )
        super().build(input_shape)

    def call(self, values):
        inputs, bank, board = values
        batch = tf.shape(board)[0]
        local_ids = tf.constant(list(range(112)) + list(range(260, 295)))
        indices = input_features.gather(
            actions.candidate_hand_indices(inputs), local_ids, axis=1
        )
        cuts = tf.broadcast_to(tf.range(37)[None], (batch, 37))
        tiles = tf.concat(
            [
                cuts,
                cuts,
                cuts,
                tf.fill((batch, 1), 37),
                tf.fill((batch, 1), 37),
                tf.broadcast_to(tf.range(34)[None], (batch, 34)),
            ],
            axis=1,
        )
        discard_progress = tf.stack(
            [
                tf.cast(inputs[name], tf.float32)
                for name in (
                    "discard_action_normal_shanten",
                    "discard_action_normal_ukeire_count",
                    "discard_action_all_shanten",
                    "discard_action_all_ukeire_count",
                )
            ],
            axis=-1,
        )
        # Discard, dama and riichi share the exact cut. Pass and kan have none.
        discard_progress = tf.pad(
            tf.tile(discard_progress, [1, 3, 1]), [[0, 0], [0, 36], [0, 0]]
        )
        # Local action kind and declaration flag; no call-discard slots.
        flags = tf.constant(
            [[0, 0]] * 37
            + [[1, declare] for declare in range(2) for _ in range(37)]
            + [[2, 0]]
            + [[6, 0]]
            + [[5, 0]] * 34,
            dtype=tf.float32,
        )
        scoring_rows = tf.constant(list(range(37)) + list(range(110)))
        local_open = (inputs["candidate_meld_tiles"] < 34) & (
            inputs["candidate_meld_types"] != 3
        )
        opened = tf.gather(
            tf.reduce_any(local_open, axis=-1),
            tf.cast(indices, tf.int32),
            batch_dims=1,
        )
        open_axis = tf.one_hot(tf.cast(opened, tf.int32), 2)
        structural = tf.concat(
            [
                discard_progress[..., 2:],
                tf.reshape(
                    input_features.gather(
                        inputs["action_win_value_range"], scoring_rows, axis=1
                    )[:, :, None]
                    * open_axis[..., None, None],
                    (batch, 147, 8),
                ),
                tf.cast(
                    tf.reshape(
                        input_features.gather(
                            inputs["action_win_value_valid"],
                            scoring_rows,
                            axis=1,
                        )[:, :, None]
                        * tf.cast(open_axis[..., None], tf.int8),
                        (batch, 147, 4),
                    ),
                    tf.float32,
                ),
                tf.cast(
                    input_features.gather(
                        inputs["action_value_eligible"], scoring_rows, axis=1
                    )[..., None],
                    tf.float32,
                ),
                tf.cast(
                    input_features.gather(
                        inputs["action_open_yaku_restricted"],
                        scoring_rows,
                        axis=1,
                    ),
                    tf.float32,
                ),
            ],
            axis=-1,
        )
        masks = actions.legal_choices(inputs)
        local_selected = tf.cast(
            tf.where(
                tf.concat(
                    [
                        masks["discard_policy_logits"],
                        masks["riichi_policy_logits"],
                        masks["response_policy_logits"][:, :1]
                        | (inputs["decision_phase"][:, None] == 4),
                        tf.concat(
                            [
                                masks["kan_action_logits"][:, :1]
                                | (inputs["decision_phase"][:, None] == 4),
                                masks["kan_action_logits"][:, 1:],
                            ],
                            axis=1,
                        ),
                    ],
                    axis=1,
                )
            ),
            tf.int32,
        )
        selected = tf.stack(
            [local_selected[:, 0], tf.gather(local_ids, local_selected[:, 1])],
            axis=1,
        )
        hands = tf.stack(
            [
                selected[:, 0],
                tf.cast(tf.gather_nd(indices, local_selected), tf.int32),
            ],
            axis=1,
        )
        cut_progress = tf.math.asinh(
            tf.gather_nd(discard_progress, local_selected)
        )
        return (
            self.projection(
                tf.concat(
                    [
                        tf.cast(value, self.compute_dtype)
                        for value in [
                            tf.gather_nd(bank, hands),
                            cut_progress[:, :2],
                            input_features.tile_features(
                                tf.gather_nd(tiles, local_selected),
                                input_features.gather(
                                    inputs["tile_embedding"], selected[:, 0]
                                ),
                            ),
                            tf.cast(
                                (tf.gather_nd(tiles, local_selected) >= 34)
                                & (tf.gather_nd(tiles, local_selected) < 37),
                                tf.float32,
                            )[:, None],
                            cut_progress[:, 2:],
                            tf.one_hot(
                                tf.cast(
                                    tf.gather(
                                        flags[:, 0], local_selected[:, 1]
                                    ),
                                    tf.int32,
                                ),
                                7,
                            ),
                            tf.gather(flags[:, 1:2], local_selected[:, 1]),
                            tf.gather(self.context(board), selected[:, 0]),
                        ]
                    ],
                    axis=-1,
                )
            ),
            selected,
            tf.concat(
                [
                    tf.gather_nd(structural, local_selected),
                    tf.cast(tf.gather_nd(tiles, local_selected), tf.float32)[
                        :, None
                    ],
                ],
                axis=-1,
            ),
        )


def encode_inputs():
    inputs = {
        name: tf.keras.Input(
            shape=definition["shape"], dtype=definition["dtype"], name=name
        )
        for name, definition in call_states.BASE_INPUTS.items()
    }
    neural = input_features.NeuralFeatures(
        name="neural_features", dtype="float32"
    )(inputs)
    memory = temporal.EventMemory()(
        inputs["public_events"], inputs["initial_hand"]
    )
    fields = temporal.BoardFields(name="board_fields")(neural)
    rows, hidden = temporal.BoardReader("predictive_reader")(fields, memory)
    decision, actor_board = temporal.BoardReader(
        "decision_reader", summary_width=1792
    )(fields, memory, rows)
    opponent_rows = tf.keras.ops.cast(rows[:, 35:38], "float32")
    bank = HandBank(name="hand_bank", dtype="mixed_bfloat16")([neural, rows])
    candidates, selected, structure = DecisionCandidates(
        name="decision_candidates", dtype="mixed_bfloat16"
    )([neural, bank, hidden])
    candidates = tf.keras.layers.LayerNormalization(
        center=False,
        scale=False,
        epsilon=1e-5,
        dtype="float32",
        name="candidate_state_normalized",
    )(candidates)
    move = DecisionMove()([neural, decision, actor_board, candidates, selected])
    return (
        inputs,
        actor_board,
        hidden,
        candidates,
        selected,
        structure,
        opponent_rows,
        neural,
        memory,
        tf.keras.ops.cast(move, "float32"),
    )
