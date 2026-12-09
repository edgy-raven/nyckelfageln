"""Action-conditioned settlements and policy values."""

import math

import numpy
import tensorflow as tf

from log_dataset import scoring
from model import (
    actions,
    beliefs,
    head_features,
    input_features,
    joint_settlement,
    losses,
    payment_scoring,
)

STATISTICS_CHUNK = 128
# Frozen 2,048-row reference calibration: 5.3469339609 / 0.5389408991.
# Units are nats per squared J, never raw mahjong points squared.
Q_MSE_TO_NLL = 9.921187963468466
EVENT_READOUTS = numpy.array(
    [
        [
            float(
                bool(event[2] & readout[2])
                if event[0] == readout[0] == 4
                else event == readout
            )
            for readout in joint_settlement.READOUT_EVENTS
        ]
        for event in joint_settlement.EVENTS
    ],
    numpy.float32,
)
BELIEF_SHAPES = tuple(
    actions.ACTOR_OUTPUTS[name] for name in beliefs.BELIEF_HEADS
)
BELIEF_WIDTH = sum(math.prod(shape) for shape in BELIEF_SHAPES)
ROUTE_WIDTH = 3
PREDICTED_TAIL_WIDTH = ROUTE_WIDTH + sum(
    math.prod(actions.ACTOR_OUTPUTS[name]) for name in beliefs.COMPLETION_HEADS
)


def meld_tile_counts(melds):
    """Expand chi starts, triplets and kans to their physical tile counts."""
    chi = melds[..., 0]
    return (
        chi
        + tf.roll(chi, 1, axis=-1)
        + tf.roll(chi, 2, axis=-1)
        + 3 * melds[..., 1]
        + 4 * tf.reduce_sum(melds[..., 2:5], axis=-1)
    )


def public_inputs(features, selected=None):
    """Guaranteed scoring constraints given an attempted action.

    Scores and the existing pot remain pre-action: settlement deposits account
    for a declaration only after its discard survives ron.
    """
    opened = tf.reduce_any(
        (input_features.meld_tile_valid(features)[..., 0] > 0)
        & (features["meld_type"] != 4),
        axis=-1,
    )
    public = {
        "opened": opened,
        "nagashi_allowed": tf.cast(features["nagashi_possible"], tf.bool),
        "pao_payer": tf.cast(features["pao_payer"], tf.int32),
        "pao_trigger": tf.zeros_like(features["pao_payer"], tf.bool),
        "deposit_allowed": ~opened
        & (features["riichi_state"] != 2)
        & (
            tf.gather(
                features["scores"],
                tf.cast(features["seat_wind"], tf.int32),
                batch_dims=1,
            )
            >= 1000
        ),
        "deposit_required": features["riichi_state"] == 1,
        "riichi_required": features["riichi_state"] > 0,
        "tenpai_required": (features["riichi_state"] > 0)
        | (
            tf.reduce_sum(
                tf.cast(
                    input_features.meld_tile_valid(features)[..., 0] > 0,
                    tf.int32,
                ),
                -1,
            )
            == 4
        ),
        "action_tile": tf.fill(tf.shape(features["dealer_relative_seat"]), 37),
        "ending_draw_kind": tf.zeros_like(features["dealer_relative_seat"]),
        "ending_tenpai": tf.fill(tf.shape(features["riichi_state"]), -1),
        "ending_safe": tf.zeros_like(features["riichi_state"][:, 1:], tf.bool),
        "dealer": features["dealer_relative_seat"],
        "public_fu": payment_scoring.fixed_meld_fu(features),
        "public_bonus": tf.cast(features["public_bonus"], tf.int32),
        "yakuman_allowed": payment_scoring.support(
            payment_scoring.public_melds(features)
        )[..., -1],
    }
    if selected is None:
        return public
    public = {
        name: tf.gather(value, selected[:, 0]) for name, value in public.items()
    }
    response = tf.gather(features["decision_phase"], selected[:, 0]) == 1
    hands = tf.stack(
        [
            selected[:, 0],
            tf.cast(
                tf.gather_nd(
                    actions.candidate_hand_indices(features), selected
                ),
                tf.int32,
            ),
        ],
        axis=1,
    )
    # Float32 keeps both gathers and slices on device; these small integer
    # counts are exact. TensorFlow's int32 StridedSlice uses host memory.
    melds = tf.gather_nd(
        tf.cast(input_features.candidate_melds(features), tf.float32), hands
    )
    own_opened = tf.reduce_any(
        tf.gather(melds, [0, 1, 2, 4], axis=2) > 0, axis=(1, 2)
    )
    declaration = (selected[:, 1] >= 74) & (selected[:, 1] < 111)
    own = tf.stack(
        [
            tf.range(tf.shape(selected)[0]),
            tf.zeros(tf.shape(selected)[0], tf.int32),
        ],
        axis=1,
    )
    public["opened"] = tf.tensor_scatter_nd_update(
        public["opened"],
        own,
        tf.where(response, public["opened"][:, 0], own_opened),
    )
    candidate_bonus = tf.reduce_sum(
        meld_tile_counts(melds)
        * tf.gather(
            tf.cast(features["dora_multiplicity"], tf.float32), selected[:, 0]
        )
        + melds[..., 5],
        axis=1,
    )
    for name, values in (
        (
            "public_fu",
            tf.gather_nd(tf.cast(features["candidate_fu"], tf.float32), hands),
        ),
        ("public_bonus", candidate_bonus),
    ):
        public[name] = tf.tensor_scatter_nd_update(
            public[name],
            own,
            tf.where(response, public[name][:, 0], tf.cast(values, tf.int32)),
        )
    public["yakuman_allowed"] = tf.tensor_scatter_nd_update(
        public["yakuman_allowed"],
        own,
        tf.where(
            response,
            public["yakuman_allowed"][:, 0],
            payment_scoring.support(melds)[..., -1],
        ),
    )
    trigger = tf.cast(
        tf.gather(features["trigger_tile_id"], selected[:, 0]), tf.int32
    )
    completes_pao = (
        response
        & (selected[:, 1] >= 112)
        & (
            (
                (trigger >= 31)
                & (trigger < 34)
                & (tf.reduce_sum(melds[:, 31:34, 1:5], (1, 2)) == 3)
            )
            | (
                (trigger >= 27)
                & (trigger < 31)
                & (tf.reduce_sum(melds[:, 27:31, 1:5], (1, 2)) == 4)
            )
        )
    )
    public["pao_payer"] = tf.tensor_scatter_nd_update(
        public["pao_payer"],
        own,
        tf.where(
            completes_pao & (public["pao_payer"][:, 0] < 0),
            tf.cast(
                tf.gather(features["trigger_source"], selected[:, 0]),
                tf.int32,
            ),
            public["pao_payer"][:, 0],
        ),
    )
    public["deposit_allowed"] &= ~public["opened"]
    for name in ("deposit_required", "riichi_required"):
        public[name] = tf.tensor_scatter_nd_update(
            public[name], own, public[name][:, 0] | declaration
        )
        # A competing ron can end the hand before a pending declaration
        # is accepted. Hypothetical call features remain in learned context.
        public[name] &= ~(
            response[:, None]
            & (tf.gather(features["riichi_state"], selected[:, 0]) == 1)
        )
    # Only an unconditional own discard can force a draw at this boundary.
    # Response passes still await opponents' claims, including last-tile ron.
    discard = actions.discard_decisions(features, selected) & ~response
    public["tenpai_required"] |= public["riichi_required"]
    public["tenpai_required"] = tf.tensor_scatter_nd_update(
        public["tenpai_required"],
        own,
        public["tenpai_required"][:, 0]
        | (~response & (tf.reduce_sum(melds[:, :, :5], (1, 2)) == 4)),
    )
    public["action_tile"] = tf.where(
        selected[:, 1] < 111,
        selected[:, 1] % 37,
        tf.where(
            (selected[:, 1] >= 112) & (selected[:, 1] < 260),
            (selected[:, 1] - 112) % 37,
            tf.where(selected[:, 1] >= 261, selected[:, 1] - 261, 37),
        ),
    )
    tile = tf.where(selected[:, 1] < 111, selected[:, 1] % 37, 0)
    abort = (
        tf.gather_nd(
            features["discard_abort"],
            tf.stack(
                [selected[:, 0], tf.cast(declaration, tf.int32), tile],
                axis=1,
            ),
        )
        > 0
    )
    public["ending_safe"] = tf.gather_nd(
        tf.transpose(actions.guaranteed_safe_tiles(features), [0, 2, 1]),
        tf.stack(
            [
                selected[:, 0],
                tf.where(tile < 34, tile, 4 + 9 * (tile - 34)),
            ],
            axis=1,
        ),
    )
    fixed_groups = tf.reduce_sum(
        tf.gather(payment_scoring.public_melds(features), selected[:, 0])[
            ..., 1:5
        ],
        axis=-1,
    )
    public["pao_trigger"] = (
        discard[:, None]
        & (tf.range(4)[None] != 0)
        & ~public["riichi_required"]
        & (public["pao_payer"] < 0)
        & (
            tf.gather(fixed_groups, tf.minimum(tile, 33), axis=2, batch_dims=1)
            == 0
        )
        & (
            ((tile >= 31) & (tile < 34))[:, None]
            & (tf.reduce_sum(fixed_groups[..., 31:34], -1) == 2)
            | ((tile >= 27) & (tile < 31))[:, None]
            & (tf.reduce_sum(fixed_groups[..., 27:31], -1) == 3)
        )
    )
    public["nagashi_allowed"] = tf.tensor_scatter_nd_update(
        public["nagashi_allowed"],
        own,
        public["nagashi_allowed"][:, 0]
        & (
            ~discard
            | ((tile < 34) & ((tile >= 27) | (tile % 9 == 0) | (tile % 9 == 8)))
        ),
    )
    called_source = tf.stack(
        [
            tf.range(tf.shape(selected)[0]),
            tf.cast(
                tf.gather(features["trigger_source"], selected[:, 0]),
                tf.int32,
            ),
        ],
        axis=1,
    )
    public["nagashi_allowed"] = tf.tensor_scatter_nd_update(
        public["nagashi_allowed"],
        called_source,
        tf.gather_nd(public["nagashi_allowed"], called_source)
        & ~(response & (selected[:, 1] >= 112)),
    )
    public["ending_draw_kind"] = tf.where(
        discard & abort,
        2,
        tf.where(
            discard
            & (tf.gather(features["live_wall_count"], selected[:, 0]) == 0),
            1,
            0,
        ),
    )
    public["ending_tenpai"] = tf.concat(
        [
            tf.cast(
                tf.gather_nd(
                    features["discard_action_all_shanten"],
                    tf.stack([selected[:, 0], tile], axis=1),
                )
                == 1,
                tf.int32,
            )[:, None],
            tf.where(public["tenpai_required"][:, 1:], 1, -1),
        ],
        axis=1,
    )
    return public


class PublicContext(tf.keras.layers.Layer):
    def call(self, values):
        inputs, selected, structural = values
        tiles = tf.cast(structural[:, -1], tf.int32)
        # Code 37 denotes an action without a tile. Red fives retain their
        # identity in the one-hot feature, but share public safety with fives.
        base = tf.where(
            tiles == 37, 0, tf.where(tiles < 34, tiles, 4 + 9 * (tiles - 34))
        )
        tile_indices = tf.stack([selected[:, 0], base], axis=-1)
        has_tile = tf.cast(tiles != 37, tf.float32)[:, None]
        return tf.concat(
            [
                tf.one_hot(tiles, 38),
                tf.one_hot(
                    tf.searchsorted(
                        [37, 74, 111, 112, 223, 260, 261],
                        selected[:, 1],
                        side="right",
                    ),
                    8,
                ),
                tf.cast(
                    tf.gather(inputs["riichi_state"], selected[:, 0]),
                    tf.float32,
                )
                / 2,
                tf.cast(
                    tf.gather(inputs["ippatsu_alive"], selected[:, 0]),
                    tf.float32,
                ),
                tf.cast(
                    tf.gather(
                        inputs["opponent_called_tile_count"], selected[:, 0]
                    ),
                    tf.float32,
                )
                / 16,
                tf.cast(
                    tf.gather(inputs["opponent_discard_count"], selected[:, 0]),
                    tf.float32,
                )
                / 24,
                tf.one_hot(
                    tf.cast(
                        tf.gather(
                            inputs["dealer_relative_seat"], selected[:, 0]
                        ),
                        tf.int32,
                    ),
                    4,
                ),
                *[
                    tf.cast(
                        tf.gather_nd(inputs[name], tile_indices), tf.float32
                    )[:, None]
                    * has_tile
                    / 4
                    for name in (
                        "known_unavailable_counts",
                        "dora_multiplicity",
                    )
                ],
                tf.reshape(
                    tf.cast(
                        tf.gather(inputs["riichi_push_count"], selected[:, 0]),
                        tf.float32,
                    ),
                    (-1, 16),
                )
                / 24,
            ],
            axis=-1,
        )


class HandContext(tf.keras.layers.Layer):

    def call(self, values):
        inputs, selected, structural = values
        hands = tf.stack(
            [
                selected[:, 0],
                tf.cast(
                    tf.gather_nd(
                        actions.candidate_hand_indices(inputs),
                        selected,
                    ),
                    tf.int32,
                ),
            ],
            axis=1,
        )
        melds = tf.gather_nd(
            tf.cast(input_features.candidate_melds(inputs), tf.float32), hands
        )
        red = tf.reduce_sum(
            tf.gather_nd(
                tf.cast(inputs["candidate_hand_red"], tf.float32), hands
            ),
            axis=-1,
        ) + tf.reduce_sum(melds[:, :, 5], axis=-1)
        counts = tf.gather_nd(
            tf.cast(inputs["candidate_hand_counts"], tf.float32), hands
        ) + meld_tile_counts(melds)
        dora = (
            tf.reduce_sum(
                counts
                * tf.cast(
                    tf.gather(inputs["dora_multiplicity"], selected[:, 0]),
                    tf.float32,
                ),
                axis=-1,
            )
            + red
        )
        return tf.concat(
            [
                tf.stack(
                    [
                        dora,
                        red,
                        tf.cast(
                            tf.gather(
                                inputs["live_wall_count"], selected[:, 0]
                            ),
                            tf.float32,
                        )
                        / 70,
                        tf.reduce_sum(
                            4
                            - tf.cast(
                                tf.gather(
                                    inputs["known_unavailable_counts"],
                                    selected[:, 0],
                                ),
                                tf.float32,
                            ),
                            axis=-1,
                        )
                        / 136,
                    ],
                    axis=-1,
                ),
                tf.math.asinh(tf.cast(structural[:, :-1], tf.float32)),
            ],
            axis=-1,
        )


class PlayerContext(tf.keras.layers.Layer):
    """Public player descriptors, without learned opponent-slot predictions."""

    def call(self, values):
        inputs, rivers, selected = values
        players = tf.concat(
            [
                tf.broadcast_to(
                    tf.constant([1.0, 0.0, 0.0, 0.0])[None, :, None],
                    (tf.shape(rivers)[0], 4, 1),
                ),
                tf.concat(
                    [tf.zeros_like(rivers[:, :1]), tf.cast(rivers, tf.float32)],
                    axis=1,
                ),
                tf.concat(
                    [
                        tf.gather(
                            input_features.field_features(
                                name, inputs[name], inputs
                            ),
                            tf.cast(inputs["seat_wind"], tf.int32),
                            batch_dims=1,
                        )
                        for name in ("scores", "ranks")
                    ],
                    axis=-1,
                ),
                # Wind identity is not a player ID. Expose its scoring and
                # tile-availability consequences instead.
                tf.stack(
                    [
                        tf.cast(inputs["seat_wind"] == 0, tf.float32),
                        tf.cast(
                            inputs["seat_wind"]
                            == inputs["prevailing_wind"][:, None],
                            tf.float32,
                        ),
                        *[
                            tf.cast(
                                tf.gather(
                                    inputs[name],
                                    tf.cast(inputs["seat_wind"], tf.int32) + 27,
                                    axis=1,
                                    batch_dims=1,
                                ),
                                tf.float32,
                            )
                            / scale
                            for name, scale in (
                                ("known_unavailable_counts", 4),
                                ("dora_multiplicity", 5),
                            )
                        ],
                    ],
                    axis=-1,
                ),
                *[
                    tf.cast(inputs[name], tf.float32)[..., None] / scale
                    for name, scale in (
                        ("riichi_state", 2),
                        ("ippatsu_alive", 1),
                        ("opponent_called_tile_count", 16),
                        ("opponent_discard_count", 24),
                    )
                ],
                tf.math.asinh(
                    tf.cast(
                        input_features.last_tedashi_tile(inputs), tf.float32
                    )
                ),
                *[
                    tf.math.asinh(tf.cast(inputs[name], tf.float32))
                    for name in (
                        "open_opponent_yaku_possibility",
                        "meld_type",
                    )
                ],
                tf.reduce_sum(
                    tf.one_hot(
                        tf.cast(input_features.meld_tile_ids(inputs), tf.int32),
                        34,
                    )
                    * tf.cast(
                        input_features.meld_tile_valid(inputs), tf.float32
                    )[..., None],
                    axis=(2, 3),
                )
                / 4,
                tf.reduce_sum(
                    tf.cast(input_features.meld_tile_red(inputs), tf.float32)
                    * tf.cast(
                        input_features.meld_tile_valid(inputs), tf.float32
                    ),
                    axis=(2, 3),
                )[..., None]
                / 3,
            ],
            axis=-1,
        )
        response = tf.gather(inputs["decision_phase"], selected[:, 0]) == 1
        source = tf.where(
            response,
            tf.cast(
                tf.gather(inputs["trigger_source"], selected[:, 0]), tf.int32
            ),
            0,
        )
        active_discard = response | actions.discard_decisions(inputs, selected)
        return tf.concat(
            [
                tf.gather(players, selected[:, 0]),
                head_features.projected_draws(inputs, selected)[..., :1] / 18,
                tf.cast(
                    active_discard[:, None]
                    & (
                        tf.gather(inputs["live_wall_count"], selected[:, 0]) > 0
                    )[:, None]
                    & (tf.range(4)[None] == (source[:, None] + 1) % 4)
                    & (tf.gather(inputs["riichi_state"], selected[:, 0]) == 0),
                    tf.float32,
                )[..., None],
                tf.cast(
                    active_discard[:, None]
                    & (tf.range(4)[None] == source[:, None]),
                    tf.float32,
                )[..., None],
            ],
            axis=-1,
        )


class BeliefContext(tf.keras.layers.Layer):
    """Small shared residual from an opponent token and belief moments."""

    def __init__(self, belief_offset):
        super().__init__(name="belief_context", dtype="float32", autocast=False)
        self.belief_offset = belief_offset
        self.hidden = tf.keras.layers.Dense(
            128, activation="gelu", dtype="float32"
        )
        self.projection = tf.keras.layers.Dense(
            96, kernel_initializer="zeros", dtype="float32"
        )

    def moments(self, probability):
        probability = tf.cast(probability, tf.float32)
        shanten, ukeire, counts = [
            tf.reshape(value, [-1, *shape])
            for value, shape in zip(
                tf.split(
                    probability,
                    [math.prod(shape) for shape in BELIEF_SHAPES],
                    -1,
                ),
                BELIEF_SHAPES,
            )
        ]
        classes = tf.cast(tf.range(BELIEF_SHAPES[2][-1]), tf.float32)
        mean = tf.reduce_sum(counts * classes, -1)
        variance = tf.maximum(
            0.0,
            tf.reduce_sum(counts * tf.square(classes), -1) - tf.square(mean),
        )
        return tf.concat(
            [
                shanten,
                shanten[..., :1] * ukeire[:, :, 0],
                tf.reduce_sum(shanten[..., None] * ukeire, axis=2),
                mean / 4,
                variance / 4,
                -tf.reduce_sum(
                    tf.math.xlogy(shanten, tf.maximum(shanten, 1e-6)),
                    -1,
                    keepdims=True,
                )
                / tf.math.log(float(BELIEF_SHAPES[0][-1])),
            ],
            axis=-1,
        )

    def call(self, values):
        state, tokens = values
        probability = state[
            :, self.belief_offset : self.belief_offset + BELIEF_WIDTH
        ]
        return self.projection(
            self.hidden(
                tf.concat(
                    [tf.cast(tokens, tf.float32), self.moments(probability)], -1
                )
            )
        )


@tf.keras.utils.register_keras_serializable(package="nejimakidori")
class ResultAttention(tf.keras.layers.Layer):
    """Refine whole-event hypotheses within each candidate independently."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.normalization = tf.keras.layers.LayerNormalization(
            dtype=self.dtype_policy
        )
        self.attention = tf.keras.layers.MultiHeadAttention(
            num_heads=4, key_dim=16, dtype=self.dtype_policy
        )
        self.correction = tf.keras.layers.Dense(
            32,
            use_bias=False,
            kernel_initializer="zeros",
            dtype=self.dtype_policy,
        )

    def build(self, input_shape):
        self.normalization.build(input_shape)
        self.attention.build(input_shape, input_shape)
        self.correction.build(input_shape)
        super().build(input_shape)

    def call(self, events):
        tokens = self.normalization(events)
        return events + self.correction(self.attention(tokens, tokens))


class PaymentCritic(tf.keras.Model):
    """Predict action-conditioned hand events, scores and deposits."""

    def __init__(self, belief_offset, player_width, engineered_width):
        super().__init__(dtype="float32", autocast=False)
        self.player_width = player_width
        self.engineered_width = engineered_width
        self.state = tf.keras.layers.Dense(
            384, activation="gelu", dtype="float32"
        )
        self.refinement = [
            tf.keras.Sequential(
                [
                    tf.keras.layers.LayerNormalization(dtype="float32"),
                    tf.keras.layers.Dense(
                        240, activation="gelu", dtype="float32"
                    ),
                    tf.keras.layers.Dense(
                        384, kernel_initializer="zeros", dtype="float32"
                    ),
                ],
                name=f"critic_refinement_{block}",
            )
            for block in range(6)
        ]
        for layer in self.refinement:
            layer.dtype_policy = "float32"
        self.belief_context = BeliefContext(belief_offset)
        self.self_player = tf.keras.layers.Dense(
            96, activation="gelu", dtype="float32"
        )
        self.opponent_players = tf.keras.layers.Dense(
            96, activation="gelu", dtype="float32"
        )
        self.cell_state = tf.keras.layers.Dense(
            96, activation="gelu", dtype="float32"
        )
        self.event_context = tf.keras.layers.Dense(32, dtype="float32")
        self.event_roles = [
            tf.keras.layers.Dense(32, dtype="float32") for _ in range(3)
        ]
        self.event_kind = tf.keras.layers.Embedding(5, 32, dtype="float32")
        self.event_kind.build((len(joint_settlement.READOUT_EVENTS),))
        self.result_attention = ResultAttention(
            name="result_attention", dtype="float32"
        )
        self.q_head = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(
                    128, activation="gelu", name="hidden", dtype="float32"
                ),
                tf.keras.layers.Dense(1, name="value", dtype="float32"),
            ],
            name="action_q",
        )
        self.event = tf.keras.layers.Dense(1, dtype="float32")
        self.deposit_context = tf.keras.layers.Dense(8, dtype="float32")
        self.deposit_players = tf.keras.layers.Dense(8, dtype="float32")
        self.deposit_roles = tf.keras.layers.Dense(8, dtype="float32")
        self.deposit = tf.keras.layers.Dense(1, dtype="float32")
        self.pao_claim = tf.keras.layers.Dense(16, dtype="float32")
        self.pao_players = tf.keras.layers.Dense(16, dtype="float32")
        self.pao_roles = tf.keras.layers.Dense(16, dtype="float32")
        self.pao = tf.keras.layers.Dense(1, dtype="float32")
        self.total_score = tf.keras.layers.Dense(
            len(payment_scoring.SCORES), dtype="float32", name="total_score"
        )

    def context(self, state):
        state = tf.cast(state, tf.float32)
        hidden = self.state(state[:, : -4 * self.player_width])
        for layer in self.refinement:
            hidden = hidden + layer(hidden)
        descriptors = tf.concat(
            [
                tf.reshape(
                    state[:, -4 * self.player_width :],
                    (-1, 4, self.player_width),
                ),
                tf.broadcast_to(
                    hidden[:, None], (tf.shape(state)[0], 4, self.state.units)
                ),
            ],
            axis=-1,
        )
        opponents = self.opponent_players(descriptors[:, 1:])
        players = tf.concat(
            [
                self.self_player(descriptors[:, :1]),
                opponents + self.belief_context([state, opponents]),
            ],
            axis=1,
        )
        return hidden, players

    def event_contexts(self, hidden, players):
        # Joint masks remain whole events. Shared role pooling is followed by
        # a nonlinearity, not a product of independent player probabilities.
        roles = tf.constant(
            [
                [
                    [
                        float(bool(wins & (1 << seat))),
                        float(kind < 2 and source == seat),
                        float(
                            ready if kind == 4 else bool(ready & (1 << seat))
                        ),
                    ]
                    for seat in range(4)
                ]
                for kind, source, wins, ready in joint_settlement.READOUT_EVENTS
            ],
            tf.float32,
        )
        events = tf.nn.gelu(
            self.event_context(hidden)[:, None]
            + tf.linalg.matmul(
                tf.one_hot(
                    [row[0] for row in joint_settlement.READOUT_EVENTS], 5
                ),
                self.event_kind.embeddings,
            )[None]
            + tf.add_n(
                [
                    tf.einsum(
                        "es,nsh->neh",
                        roles[..., role],
                        projection(players),
                    )
                    for role, projection in enumerate(self.event_roles)
                ]
            )
        )
        return self.result_attention(events), roles

    def q_inputs(self, state, events):
        return tf.concat(
            [
                tf.reshape(
                    events, [-1, len(joint_settlement.READOUT_EVENTS) * 32]
                ),
                state[
                    :,
                    -4 * self.player_width
                    - self.engineered_width : -4 * self.player_width,
                ],
            ],
            axis=-1,
        )

    def action_q(self, state):
        """Direct J prediction from the shared post-outcome-attention tokens."""
        hidden, players = self.context(state)
        events, _ = self.event_contexts(hidden, players)
        return self.q_head(self.q_inputs(state, events))[:, 0]

    def event_logits(self, state):
        hidden, players = self.context(state)
        event, _ = self.event_contexts(hidden, players)
        return tf.linalg.matmul(
            self.event(event)[..., 0],
            tf.constant(EVENT_READOUTS),
            transpose_b=True,
        )

    def distributions(self, inputs, training=False, seed=None):
        """Scored ron/tsumo events, exhaustive masks, abort and bank deposits.

        Twelve ron claimant slots plus four tsumo winners. All three tsumo
        payer shares use exactly the same total han/fu distribution.
        """
        hidden, players = self.context(inputs["state"])
        shares = [
            cell if cell < 12 else 12 + row[2]
            for cell, row in enumerate(scoring.CELLS[:24])
        ]
        cells = self.cell_state(
            tf.concat(
                [
                    tf.gather(
                        players,
                        [
                            scoring.CELLS[cell][2]
                            for cell in joint_settlement.SCORE_HEADS
                        ],
                        axis=1,
                    ),
                    tf.gather(
                        players,
                        [
                            scoring.CELLS[cell][1]
                            for cell in joint_settlement.SCORE_HEADS
                        ],
                        axis=1,
                    )
                    * tf.constant(
                        [cell < 12 for cell in joint_settlement.SCORE_HEADS],
                        tf.float32,
                    )[None, :, None],
                    *[
                        tf.gather(
                            tf.cast(inputs[name], tf.float32),
                            [
                                scoring.CELLS[cell][2]
                                for cell in joint_settlement.SCORE_HEADS
                            ],
                            axis=1,
                        )[..., None]
                        / scale
                        for name, scale in (
                            ("public_fu", 128),
                            ("public_bonus", 5),
                            ("opened", 1),
                            ("riichi_required", 1),
                        )
                    ],
                    tf.broadcast_to(
                        tf.one_hot(
                            [
                                scoring.CELLS[cell][0]
                                for cell in joint_settlement.SCORE_HEADS
                            ],
                            2,
                        )[None],
                        (tf.shape(players)[0], 16, 2),
                    ),
                ],
                axis=-1,
            )
        )
        # One total han/fu distribution per claim; tsumo payer shares use
        # the same winning-hand prediction and exact payment conversion.
        raw_score = tf.gather(
            self.total_score(losses.head_dropout(cells, training, seed)),
            shares,
            axis=1,
        )
        score_logits = payment_scoring.masked_score_logits(
            logits=raw_score,
            dealer=inputs["dealer"],
            meld_fu=inputs["public_fu"],
            opened=inputs["opened"],
            riichi_required=inputs["riichi_required"],
            bonus=inputs["public_bonus"],
            yakuman=inputs["yakuman_allowed"],
        )
        score_logits = tf.where(
            (
                tf.gather(
                    inputs["pao_payer"],
                    [cell[2] for cell in scoring.CELLS[:24]],
                    axis=1,
                )
                < 0
            )[..., None]
            | tf.constant(payment_scoring.SCORE_HAN == 0)[None, None],
            score_logits,
            -1e9,
        )
        event, roles = self.event_contexts(hidden, players)
        action_q = self.q_head(self.q_inputs(inputs["state"], event))[:, 0]
        # Four nagashi readouts generate all nonempty qualifier masks.
        # Sum log-odds; pooled contexts only condition the shared bank law.
        event_logits = tf.linalg.matmul(
            self.event(
                losses.head_dropout(
                    event, training, None if seed is None else seed + [0, 1]
                )
            )[..., 0],
            tf.constant(EVENT_READOUTS),
            transpose_b=True,
        )
        event = tf.einsum(
            "er,nrh->neh",
            tf.constant(EVENT_READOUTS / EVENT_READOUTS.sum(-1, keepdims=True)),
            event,
        )
        roles = tf.einsum("er,rsd->esd", tf.constant(EVENT_READOUTS), roles)
        deposit = tf.nn.gelu(
            self.deposit_context(event)[:, :, None]
            + tf.einsum(
                "ds,nsh->ndh",
                tf.constant(joint_settlement.DEPOSITS),
                self.deposit_players(players),
            )[:, None]
            + self.deposit_roles(
                tf.einsum(
                    "ds,esr->edr", tf.constant(joint_settlement.DEPOSITS), roles
                )
            )[None]
        )
        pao_roles = tf.constant(
            [
                [
                    [
                        float(seat == scoring.CELLS[cell][2]),
                        float(cell < 12 and seat == scoring.CELLS[cell][1]),
                    ]
                    for seat in range(4)
                ]
                for cell in joint_settlement.SCORE_HEADS
            ],
            tf.float32,
        )
        pao_hidden = tf.nn.gelu(
            self.pao_claim(cells)[:, :, None]
            + self.pao_players(players)[:, None]
            + self.pao_roles(
                tf.concat(
                    [
                        tf.broadcast_to(
                            pao_roles[None],
                            [tf.shape(cells)[0], 16, 4, 2],
                        ),
                        tf.cast(
                            tf.gather(
                                inputs["pao_trigger"],
                                [
                                    scoring.CELLS[cell][2]
                                    for cell in joint_settlement.SCORE_HEADS
                                ],
                                axis=1,
                            )[..., None]
                            & (tf.range(4)[None, None] == 0),
                            tf.float32,
                        )[..., None],
                    ],
                    axis=-1,
                )
            )
        )
        pao_logits = self.pao(
            losses.head_dropout(
                pao_hidden, training, None if seed is None else seed + [0, 2]
            )
        )[..., 0]
        # Winner-as-payer denotes ordinary allocation. Established public
        # liability is deterministic; only future responsibility is learned.
        known_payer = tf.gather(
            inputs["pao_payer"],
            [scoring.CELLS[cell][2] for cell in joint_settlement.SCORE_HEADS],
            axis=1,
        )
        pao_logits = tf.where(
            tf.where(
                (known_payer >= 0)[..., None],
                known_payer[..., None] == tf.range(4)[None, None],
                (pao_roles[None, ..., 0] > 0)
                | ~tf.gather(
                    inputs["riichi_required"],
                    [
                        scoring.CELLS[cell][2]
                        for cell in joint_settlement.SCORE_HEADS
                    ],
                    axis=1,
                )[..., None],
            ),
            pao_logits,
            -1e9,
        )
        result = {
            "action_q": action_q,
            "pao_logits": pao_logits,
            "score_logits": score_logits,
            "score_probability": tf.nn.softmax(score_logits),
            "event_logits": event_logits,
            "deposit_logits": self.deposit(
                losses.head_dropout(
                    deposit, training, None if seed is None else seed + [0, 3]
                )
            )[..., 0],
        }

        return result

    def joint_distributions(self, inputs):
        factors = self.distributions(inputs)
        result = {**factors, **joint_settlement.decode({**inputs, **factors})}
        result["payment_probability"] = joint_settlement.marginals(result)
        return result

    def candidate_chunk(self, state, weights):
        """Direct Q from explicit weights, without settlement expansion."""
        with tf.keras.StatelessScope(
            state_mapping=zip(self.trainable_variables, weights)
        ):
            values = PaymentCritic.action_q(self, state)
        return values

    def chunk_statistics(self, inputs, labels, weights=None, training=False):
        # Inline the differentiable body into the chunk compilation. Nested
        # compiled gradients can specialize on forward tensor values.
        if weights is None:
            outputs = PaymentCritic.distributions(
                self,
                inputs,
                training=training,
                seed=labels["dropout_seed"][0] if training else None,
            )
        else:
            with tf.keras.StatelessScope(
                state_mapping=zip(self.trainable_variables, weights)
            ):
                outputs = PaymentCritic.distributions(
                    self,
                    inputs,
                    training=training,
                    seed=labels["dropout_seed"][0] if training else None,
                )

        def mean(values, mask):
            return losses.masked_totals(
                values,
                mask,
                tf.reshape(
                    labels["valid"], [-1] + [1] * (values.shape.rank - 1)
                ),
            )

        support = {
            name.removeprefix("support_"): value
            for name, value in labels.items()
            if name.startswith("support_")
        }
        support["selected"] = tf.constant(joint_settlement.EVENT_CLAIMS)
        metrics = joint_settlement.observed_terms(
            labels, {**inputs, **outputs}, mean=mean, support=support
        )
        metrics["q_mse"] = mean(
            tf.square(outputs["action_q"] - labels["q_target"]),
            labels["q_identified"],
        )
        metrics["q_target_coverage"] = mean(
            tf.cast(labels["q_identified"], tf.float32),
            tf.ones_like(labels["q_identified"]),
        )
        return tf.stack([metrics[name] for name in CRITIC_METRICS])

    def chunk_gradients(
        self, inputs, labels, weights, upstream, gradients, training=False
    ):
        """Keep recomputation, differentiation and accumulation together."""
        with tf.GradientTape() as tape:
            tape.watch([inputs["state"], *weights])
            statistics = PaymentCritic.chunk_statistics(
                self, inputs, labels, weights, training=training
            )
        values = tape.gradient(
            statistics,
            [inputs["state"], *weights],
            output_gradients=upstream,
        )
        return (
            values[0],
            [total + value for total, value in zip(gradients, values[1:])],
        )

    def supervised_statistics(self, inputs, labels, valid=None, training=False):
        labels = {
            **labels,
            "valid": (
                tf.ones(tf.shape(inputs["state"])[0])
                if valid is None
                else tf.cast(valid, tf.float32)
            ),
        }

        rows = tf.shape(inputs["state"])[0]
        indices = tf.range(
            (rows + STATISTICS_CHUNK - 1) // STATISTICS_CHUNK * STATISTICS_CHUNK
        )
        inputs = {
            name: tf.gather(value, tf.minimum(indices, rows - 1))
            for name, value in inputs.items()
        }
        labels = {
            **{
                name: tf.gather(value, tf.minimum(indices, rows - 1))
                for name, value in labels.items()
            },
            "valid": tf.gather(labels["valid"], tf.minimum(indices, rows - 1))
            * tf.cast(indices < rows, tf.float32),
        }

        labels = joint_settlement.prepare_supervision(inputs, labels)
        if training:
            # Capture once: custom-gradient recomputation replays these masks.
            labels["dropout_seed"] = tf.random.uniform(
                [tf.shape(inputs["state"])[0], 2],
                maxval=2**30,
                dtype=tf.int32,
            )

        # Retain only loss sufficient statistics. Recompute one chunk at a
        # time in the backward pass instead of retaining every settlement.
        # Explicit weight tensors preserve the local replica's dependency;
        # implicit custom-gradient variable capture can select replica zero.
        @tf.custom_gradient
        def summarize(state, *weights):
            statistics = tf.zeros((len(CRITIC_METRICS), 2))
            for begin in tf.range(0, tf.shape(state)[0], STATISTICS_CHUNK):
                tf.autograph.experimental.set_loop_options(
                    parallel_iterations=1
                )
                statistics += self.chunk_statistics(
                    {
                        **{
                            name: value[begin : begin + STATISTICS_CHUNK]
                            for name, value in inputs.items()
                        },
                        "state": state[begin : begin + STATISTICS_CHUNK],
                    },
                    {
                        name: value[begin : begin + STATISTICS_CHUNK]
                        for name, value in labels.items()
                    },
                    weights,
                    training=training,
                )

            @tf.function
            def backward(upstream):
                state_gradients = tf.TensorArray(
                    tf.float32, size=0, dynamic_size=True
                )
                gradients = [tf.zeros_like(value) for value in weights]
                for begin in tf.range(0, tf.shape(state)[0], STATISTICS_CHUNK):
                    tf.autograph.experimental.set_loop_options(
                        parallel_iterations=1
                    )
                    values = self.chunk_gradients(
                        inputs={
                            **{
                                name: value[begin : begin + STATISTICS_CHUNK]
                                for name, value in inputs.items()
                            },
                            "state": state[begin : begin + STATISTICS_CHUNK],
                        },
                        labels={
                            name: value[begin : begin + STATISTICS_CHUNK]
                            for name, value in labels.items()
                        },
                        weights=weights,
                        upstream=upstream,
                        gradients=gradients,
                        training=training,
                    )
                    state_gradients = state_gradients.write(
                        begin // STATISTICS_CHUNK, values[0]
                    )
                    gradients = values[1]
                return (
                    state_gradients.concat(),
                    *gradients,
                )

            return statistics, backward

        statistics = summarize(
            inputs["state"],
            *[value.value.read_value() for value in self.trainable_variables],
        )
        # XLA ignores Assert ops: verify targets after compiled aggregation.
        # These denominators count supported and Q-identifiable valid rows.
        with tf.control_dependencies(
            [
                tf.debugging.assert_equal(
                    statistics[CRITIC_METRICS.index("payment_nll"), 1],
                    tf.reduce_sum(labels["valid"]),
                    message="Unsupported valid settlement targets",
                ),
                tf.debugging.assert_equal(
                    statistics[CRITIC_METRICS.index("q_mse"), 1],
                    tf.reduce_sum(labels["valid"]),
                    message="Unidentified valid Q targets",
                ),
            ]
        ):
            return tf.identity(statistics)

    def call(self, inputs):
        return self.joint_distributions(inputs)


CRITIC_METRICS = (
    "payment_nll",
    "q_mse",
    "q_target_coverage",
    "nagashi_loss",
)


def metrics_from_statistics(statistics):
    """Reduce globally before deriving RMSE in the original J units."""
    metrics = dict(
        zip(CRITIC_METRICS, tf.unstack(losses.packed_means(statistics)))
    )
    return {
        **metrics,
        "q_rmse": tf.sqrt(metrics["q_mse"]),
    }


def settlement_objective(metrics):
    """Calibrated likelihood and value fit with direct nagashi supervision."""
    return (
        0.5 * metrics["payment_nll"]
        + 0.5 * Q_MSE_TO_NLL * metrics["q_mse"]
        + metrics["nagashi_loss"]
    )


def chosen_actions(features, labels):
    return tf.where(
        features["decision_phase"] == 4,
        260,
        tf.where(
            labels["discard_policy_logits"] >= 0,
            tf.cast(labels["discard_policy_logits"], tf.int32),
            tf.where(
                labels["riichi_policy_logits"] >= 0,
                37 + tf.cast(labels["riichi_policy_logits"], tf.int32),
                tf.where(
                    labels["response_policy_logits"] >= 0,
                    tf.where(
                        labels["response_policy_logits"] == 149,
                        261 + tf.cast(features["trigger_tile_id"], tf.int32),
                        111
                        + tf.cast(labels["response_policy_logits"], tf.int32),
                    ),
                    260 + tf.cast(labels["kan_action_logits"], tf.int32),
                ),
            ),
        ),
    )


def head_local_values(features, selected, values):
    """Map scored global candidates to legal head-local Q, masking others."""
    phase = tf.gather(features["decision_phase"], selected[:, 0])
    local = tf.where(
        phase == 0,
        selected[:, 1],
        tf.where(
            phase == 3,
            selected[:, 1] - 37,
            tf.where(
                phase == 1,
                tf.where(
                    selected[:, 1] >= 261,
                    149,
                    selected[:, 1] - 111,
                ),
                selected[:, 1] - 260,
            ),
        ),
    )
    return tf.tensor_scatter_nd_update(
        tf.fill(
            [tf.shape(features["decision_phase"])[0], 150],
            -float("inf"),
        ),
        tf.stack([selected[:, 0], local], axis=1),
        tf.gather_nd(values, selected),
    )


def active_candidates(features, selected):
    phase = tf.gather(features["decision_phase"], selected[:, 0])
    action = selected[:, 1]
    return (
        ((phase == 0) & (action < 37))
        | ((phase == 3) & (action >= 37) & (action < 111))
        | (
            (phase == 1)
            & (
                ((action >= 111) & (action < 260))
                | (
                    action
                    == 261
                    + tf.cast(
                        tf.gather(features["trigger_tile_id"], selected[:, 0]),
                        tf.int32,
                    )
                )
            )
        )
        | ((phase == 2) & (action >= 260))
        | ((phase == 4) & (action == 260))
    )


def candidate_probabilities(features, outputs):
    probability = {
        name: tf.nn.softmax(outputs[name])
        * tf.cast(features["decision_phase"][:, None] == phase, tf.float32)
        for name, phase in (
            ("discard_policy_logits", 0),
            ("riichi_policy_logits", 3),
            ("response_policy_logits", 1),
            ("kan_action_logits", 2),
        )
    }
    # Response daiminkan shares a candidate with the trigger tile's kan.
    probability = tf.tensor_scatter_nd_add(
        tf.concat(
            [
                probability["discard_policy_logits"],
                probability["riichi_policy_logits"],
                probability["response_policy_logits"][:, :149],
                probability["kan_action_logits"],
            ],
            axis=1,
        ),
        tf.stack(
            [
                tf.range(tf.shape(features["decision_phase"])[0]),
                261 + tf.cast(features["trigger_tile_id"], tf.int32),
            ],
            axis=1,
        ),
        probability["response_policy_logits"][:, 149],
    )
    # Win/pass exposes a current-hand forecast, not a fabricated
    # action-conditioned forecast.
    return tf.where(
        (features["decision_phase"] == 4)[:, None],
        tf.one_hot(260, 295),
        probability,
    )
